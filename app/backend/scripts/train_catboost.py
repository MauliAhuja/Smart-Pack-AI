"""
Generate pairwise food x packaging training dataset and train a CatBoostRanker (YetiRank).
Evaluates NDCG@3 on unseen commodities (GroupShuffleSplit) and compares against TF-IDF baseline.
Saves:
  - app/backend/data/training_pairs.csv
  - app/backend/models/smartpack_catboost.cbm
  - app/backend/models/metrics.json
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ndcg_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, build_pair_features, to_num

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def determine_otr_req(resp_class: str, storage_type: str):
    if storage_type == "frozen":
        return (1.0, 3000.0, "Frozen")
    mapping = {
        "Very High": (20000.0, 500000.0, "Very High"),
        "High": (5000.0, 100000.0, "High"),
        "Moderate": (500.0, 10000.0, "Moderate"),
        "Low": (10.0, 3000.0, "Low"),
        "Very Low": (1.0, 50000.0, "Very Low"),
    }
    return mapping.get(resp_class, (0.01, 500.0, "Barrier"))


def determine_wvtr_req(moisture: float, storage_type: str, rh_pct: float):
    if storage_type == "frozen":
        return (0.01, 20.0, "Frozen")
    if moisture >= 80:
        return (5.0, 500.0, "High moisture") if rh_pct >= 80 else (1.0, 30.0, "Moisture retention")
    if moisture >= 40:
        return (1.0, 25.0, "Moderate moisture")
    if moisture >= 15:
        return (0.5, 10.0, "Semi-dry")
    return (0.01, 5.0, "Dry")


def determine_co2_req(resp_class: str, storage_type: str):
    if storage_type == "frozen":
        return (1.0, 5000.0, "Frozen")
    if resp_class in ("Very High", "High"):
        return (10000.0, 500000.0, "High CO2 exchange")
    return (0.05, 500.0, "Low CO2TR")


def compute_engineering_label(feat: dict, comm: dict, mat: dict, inputs: dict) -> tuple[int, float]:
    """
    Derive verified food-packaging engineering suitability score (0-100) and ordinal label (0-4)
    from barrier physics, safety constraints, and catalog domain suitability.
    """
    score = 50.0
    score += 22.0 * (feat["otr_fit_score"] - 0.5)
    score += 22.0 * (feat["wvtr_fit_score"] - 0.5)
    score += 8.0 * (feat["co2_fit_score"] - 0.5)

    # Strong domain matches / incompatibilities
    score += min(feat["best_for_hits"] * 8.0, 24.0)
    score -= min(feat["avoid_for_hits"] * 12.0, 36.0)

    # Physics & spoilage penalties
    score -= feat["fat_x_otr_mismatch"] * 18.0
    score -= feat["resp_x_sealed_mismatch"] * 16.0
    score -= feat["moisture_x_wvtr_mismatch"] * 14.0

    # Light / UV protection for fat/pigment-sensitive foods
    if feat["light_uv_match"] > 0:
        score += 7.0
    elif feat["light_uv_match"] < 0:
        score -= 7.0

    # Puncture safety
    if feat["puncture_margin"] < 0:
        score -= abs(feat["puncture_margin"]) * 10.0
    else:
        score += min(feat["puncture_margin"], 2.0) * 2.5

    # Preferences
    score += feat["eco_alignment"] * 10.0
    score += feat["cost_alignment"] * 7.0
    score += feat["map_alignment"] * 8.0

    # Hard safety / functional incompatibilities
    cat = str(comm.get("category", "")).lower()
    mat_name = str(mat.get("name", "")).lower()
    if cat in ("dairy", "beverages") and "liquid" in str(comm.get("subcategory", "")).lower():
        if "jute" in mat_name or "kraft" in mat_name or "corrugated" in mat_name or "micro-perforated" in mat_name:
            score -= 45.0
    if feat["storage_type"] == "frozen" and str(mat.get("short_name", "")) in ("PLA", "Cellophane", "Wax-Paper", "Glass Jar"):
        score -= 25.0
    if feat["ph"] < 4.2 and "tinplate" in mat_name:
        score -= 5.0  # needs lacquer check

    score = max(0.0, min(100.0, score))

    if score >= 76:
        label = 4
    elif score >= 60:
        label = 3
    elif score >= 44:
        label = 2
    elif score >= 28:
        label = 1
    else:
        label = 0
    return label, round(score, 2)


def generate_training_pairs(comm_df: pd.DataFrame, mat_df: pd.DataFrame) -> pd.DataFrame:
    scenarios = [
        {"name": "default", "prefer_eco": False, "cost_priority": "balanced", "has_map_equipment": False, "storage_override": None},
        {"name": "eco_lowcost", "prefer_eco": True, "cost_priority": "low", "has_map_equipment": False, "storage_override": None},
        {"name": "map_premium", "prefer_eco": False, "cost_priority": "premium", "has_map_equipment": True, "storage_override": "chilled"},
    ]

    rows = []
    query_id = 0
    for _, c_row in comm_df.iterrows():
        comm = c_row.to_dict()
        for sc in scenarios:
            query_id += 1
            storage = sc["storage_override"] or str(comm.get("storage_type_default", "ambient")).lower()
            if storage == "chilled" and to_num(comm.get("shelf_life_chilled_days"), 0) == 0:
                storage = str(comm.get("storage_type_default", "ambient")).lower()

            inputs = {
                "commodity": comm["commodity"],
                "storage_type": storage,
                "prefer_eco": sc["prefer_eco"],
                "cost_priority": sc["cost_priority"],
                "has_map_equipment": sc["has_map_equipment"],
                "shelf_life_days": to_num(comm.get(f"shelf_life_{storage}_days"), 14),
                "transport_mode": "sea" if sc["name"] == "map_premium" else "road",
            }
            resp_class = str(comm.get("respiration_rate_class", "NA"))
            moisture = to_num(comm.get("moisture_pct"), 70.0)
            rh = to_num(comm.get("optimal_rh_pct"), 65.0)

            otr_req = determine_otr_req(resp_class, storage)
            wvtr_req = determine_wvtr_req(moisture, storage, rh)
            co2_req = determine_co2_req(resp_class, storage)

            for _, m_row in mat_df.iterrows():
                mat = m_row.to_dict()
                feat = build_pair_features(inputs, comm, mat, otr_req, wvtr_req, co2_req)
                label, eng_score = compute_engineering_label(feat, comm, mat, inputs)
                rows.append({
                    "query_id": query_id,
                    "commodity": comm["commodity"],
                    "scenario": sc["name"],
                    "material_id": int(mat["id"]),
                    "material_name": mat["name"],
                    "suitability_label": label,
                    "engineering_score": eng_score,
                    **feat,
                })

    return pd.DataFrame(rows)


def eval_tfidf_baseline(test_df: pd.DataFrame, comm_df: pd.DataFrame, mat_df: pd.DataFrame) -> float:
    mat_docs = (
        mat_df["name"].fillna("") + " " + mat_df["category"].fillna("") + " " +
        mat_df["best_for"].fillna("") + " " + mat_df["description"].fillna("")
    ).tolist()
    vec = TfidfVectorizer(stop_words="english")
    mat_matrix = vec.fit_transform(mat_docs)
    mat_id_to_idx = {int(mid): idx for idx, mid in enumerate(mat_df["id"])}

    comm_lookup = {str(r["commodity"]): r.to_dict() for _, r in comm_df.iterrows()}
    ndcgs = []
    for _, grp in test_df.groupby("query_id"):
        cname = grp["commodity"].iloc[0]
        c = comm_lookup.get(cname, {})
        query_text = f"{cname} {c.get('category', '')} {c.get('subcategory', '')} {c.get('notes', '')}"
        q_vec = vec.transform([query_text])
        sims = cosine_similarity(q_vec, mat_matrix).flatten()
        y_true = grp["suitability_label"].to_numpy().reshape(1, -1)
        y_pred = np.array([sims[mat_id_to_idx[int(mid)]] for mid in grp["material_id"]]).reshape(1, -1)
        if y_true.max() > 0:
            ndcgs.append(ndcg_score(y_true, y_pred, k=3))
    return float(np.mean(ndcgs)) if ndcgs else 0.0


def main():
    comm_df = pd.read_csv(os.path.join(DATA_DIR, "commodity_data.csv"))
    mat_df = pd.read_csv(os.path.join(DATA_DIR, "packaging_materials.csv"))

    pairs_df = generate_training_pairs(comm_df, mat_df)
    pairs_path = os.path.join(DATA_DIR, "training_pairs.csv")
    pairs_df.to_csv(pairs_path, index=False)
    print(f"Saved {len(pairs_df)} pairwise records ({pairs_df['query_id'].nunique()} queries) -> {pairs_path}")

    # Group split by commodity so test set contains completely unseen foods
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(pairs_df, groups=pairs_df["commodity"]))
    train_df = pairs_df.iloc[train_idx].sort_values("query_id").reset_index(drop=True)
    test_df = pairs_df.iloc[test_idx].sort_values("query_id").reset_index(drop=True)

    train_pool = Pool(
        data=train_df[FEATURE_COLUMNS],
        label=train_df["suitability_label"],
        group_id=train_df["query_id"],
        cat_features=CATEGORICAL_FEATURES,
    )
    test_pool = Pool(
        data=test_df[FEATURE_COLUMNS],
        label=test_df["suitability_label"],
        group_id=test_df["query_id"],
        cat_features=CATEGORICAL_FEATURES,
    )

    model = CatBoostRanker(
        iterations=500,
        learning_rate=0.06,
        depth=6,
        loss_function="YetiRank",
        eval_metric="NDCG:top=3",
        random_seed=42,
        verbose=100,
    )
    model.fit(train_pool, eval_set=test_pool, use_best_model=True)

    preds = model.predict(test_pool)
    test_df = test_df.copy()
    test_df["pred"] = preds

    cb_ndcgs = []
    top1_hits = 0
    total_queries = 0
    for _, grp in test_df.groupby("query_id"):
        y_true = grp["suitability_label"].to_numpy().reshape(1, -1)
        y_pred = grp["pred"].to_numpy().reshape(1, -1)
        if y_true.max() > 0:
            cb_ndcgs.append(ndcg_score(y_true, y_pred, k=3))
            best_pred_label = grp.iloc[int(np.argmax(y_pred))]["suitability_label"]
            if best_pred_label >= grp["suitability_label"].max() - 1:
                top1_hits += 1
            total_queries += 1

    cb_ndcg3 = float(np.mean(cb_ndcgs))
    tfidf_ndcg3 = eval_tfidf_baseline(test_df, comm_df, mat_df)
    top1_acc = round(top1_hits / max(total_queries, 1), 4)

    model_path = os.path.join(MODEL_DIR, "smartpack_catboost.cbm")
    model.save_model(model_path)

    metrics = {
        "model": "CatBoostRanker (YetiRank)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "unseen_test_commodities": int(test_df["commodity"].nunique()),
        "catboost_ndcg_at_3": round(cb_ndcg3, 4),
        "tfidf_baseline_ndcg_at_3": round(tfidf_ndcg3, 4),
        "top1_within_1_grade_accuracy": top1_acc,
        "feature_count": len(FEATURE_COLUMNS),
    }
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Evaluation on Unseen Commodities ===")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model -> {model_path}")


if __name__ == "__main__":
    main()
