"""
Shared feature engineering for Smart Pack AI (training & online inference).
Guarantees zero training-serving skew between train_catboost.py and recommend.py.
"""

from __future__ import annotations

import math
from typing import Any, Optional

UNLIMITED = 1_000_000.0

PUNCTURE_LEVEL = {"Low": 1, "Moderate": 2, "Medium": 2, "High": 3, "Very High": 4}
COST_LEVEL = {"Low": 1, "Medium": 2, "High": 3}
RISK_LEVEL = {"Low": 1, "Moderate": 2, "High": 3}

CATEGORICAL_FEATURES = [
    "storage_type",
    "respiration_rate_class",
    "oxidation_risk",
    "puncture_risk",
    "light_sensitive",
    "odor_sensitive",
    "material_category",
    "map_compatible",
    "heat_sealable",
    "recyclable",
    "biodegradable",
    "uv_barrier",
    "color_barrier",
    "cost_tier",
    "puncture_resistance",
    "cost_priority",
    "transport_mode",
]

FEATURE_COLUMNS = [
    # Numeric commodity features
    "moisture_pct",
    "fat_pct",
    "ph",
    "respiration_ml_co2_kg_hr",
    "shelf_life_days",
    "storage_temp_c",
    "relative_humidity",
    "prefer_eco_num",
    "has_map_num",
    # Numeric material features (log-transformed barrier rates)
    "log_otr_mid",
    "log_wvtr_mid",
    "log_co2_mid",
    "thickness_mid",
    "cost_per_kg_inr",
    "sustainability_score",
    # Domain-engineered interaction features
    "otr_fit_score",
    "wvtr_fit_score",
    "co2_fit_score",
    "fat_x_otr_mismatch",
    "moisture_x_wvtr_mismatch",
    "resp_x_sealed_mismatch",
    "light_uv_match",
    "puncture_margin",
    "eco_alignment",
    "cost_alignment",
    "map_alignment",
    "best_for_hits",
    "avoid_for_hits",
    # Categorical features
    *CATEGORICAL_FEATURES,
]


def to_num(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, float) and math.isnan(val):
        return default
    s = str(val).strip().lower()
    if s in ("", "nan", "na", "none"):
        return default
    if s == "unlimited":
        return UNLIMITED
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _log10_safe(x: float) -> float:
    return math.log10(max(x, 0.005))


def _range_fit(mid_val: float, req_min: float, req_max: float) -> float:
    """Return 1.0 if mid_val is inside [req_min, req_max], decaying smoothly outside."""
    lo = _log10_safe(req_min)
    hi = _log10_safe(req_max)
    v = _log10_safe(mid_val)
    if lo <= v <= hi:
        return 1.0
    dist = (lo - v) if v < lo else (v - hi)
    return max(0.0, 1.0 - dist / 3.0)


def _keyword_hits(text_blob: str, target_phrases: str) -> int:
    if not text_blob or not target_phrases:
        return 0
    blob = text_blob.lower()
    hits = 0
    for phrase in str(target_phrases).lower().split(","):
        p = phrase.strip()
        if not p:
            continue
        if p in blob:
            hits += 2
        else:
            words = [w for w in p.split() if len(w) >= 4]
            if words and any(w in blob for w in words):
                hits += 1
    return hits


def build_pair_features(
    inputs: dict,
    commodity: Optional[dict],
    material: dict,
    otr_req: tuple[float, float, str],
    wvtr_req: tuple[float, float, str],
    co2_req: tuple[float, float, str],
) -> dict[str, Any]:
    """Build the exact feature dictionary for one (commodity_inputs, material) pair."""
    comm_name = str((commodity or {}).get("commodity") or inputs.get("commodity") or "")
    comm_cat = str((commodity or {}).get("category") or "")
    comm_sub = str((commodity or {}).get("subcategory") or "")
    comm_notes = str((commodity or {}).get("notes") or "")

    moisture = to_num(inputs.get("moisture"), to_num((commodity or {}).get("moisture_pct"), 70.0))
    fat = to_num(inputs.get("fat"), to_num((commodity or {}).get("fat_pct"), 1.0))
    ph = to_num(inputs.get("ph"), to_num((commodity or {}).get("ph"), 6.0))
    resp_class = str(inputs.get("respiration_class") or (commodity or {}).get("respiration_rate_class") or "NA")
    if resp_class in ("", "nan", "None"):
        resp_class = "NA"
    resp_ml = to_num((commodity or {}).get("respiration_ml_co2_kg_hr"), 0.0)
    if resp_ml == 0.0 and resp_class in ("Very High", "High", "Moderate", "Low", "Very Low"):
        resp_ml = {"Very High": 150.0, "High": 60.0, "Moderate": 15.0, "Low": 5.0, "Very Low": 2.0}[resp_class]

    storage_type = str(inputs.get("storage_type") or (commodity or {}).get("storage_type_default") or "ambient").lower()
    shelf_life_days = to_num(inputs.get("shelf_life_days"), 14.0)
    temp_c = to_num(inputs.get("storage_temp_c"), to_num((commodity or {}).get("optimal_temp_c"), 20.0 if storage_type == "ambient" else (4.0 if storage_type == "chilled" else -18.0)))
    rh_pct = to_num(inputs.get("relative_humidity"), to_num((commodity or {}).get("optimal_rh_pct"), 65.0))

    light_sens = str((commodity or {}).get("light_sensitive") or ("Yes" if fat >= 15 else "No"))
    odor_sens = str((commodity or {}).get("odor_sensitive") or ("Yes" if comm_cat.lower() in ("spices", "beverages", "dairy") else "No"))
    ox_risk = str((commodity or {}).get("oxidation_risk") or ("High" if fat >= 25 else ("Moderate" if fat >= 5 else "Low")))
    puncture_risk = str((commodity or {}).get("puncture_risk") or ("Moderate" if moisture < 15 else "Low"))

    prefer_eco = bool(inputs.get("prefer_eco", False))
    has_map = bool(inputs.get("has_map_equipment", False))
    cost_priority = str(inputs.get("cost_priority") or "balanced").lower()
    transport_mode = str(inputs.get("transport_mode") or "road").lower()

    otr_mid = (to_num(material.get("otr_min"), 0.0) + to_num(material.get("otr_max"), 0.0)) / 2.0
    wvtr_mid = (to_num(material.get("wvtr_min"), 0.0) + to_num(material.get("wvtr_max"), 0.0)) / 2.0
    co2_mid = (to_num(material.get("co2_tr_min"), 0.0) + to_num(material.get("co2_tr_max"), 0.0)) / 2.0
    thick_mid = (to_num(material.get("thickness_min"), 20.0) + to_num(material.get("thickness_max"), 100.0)) / 2.0

    log_otr = _log10_safe(otr_mid)
    log_wvtr = _log10_safe(wvtr_mid)
    log_co2 = _log10_safe(co2_mid)

    otr_fit = _range_fit(otr_mid, otr_req[0], otr_req[1])
    wvtr_fit = _range_fit(wvtr_mid, wvtr_req[0], wvtr_req[1])
    co2_fit = _range_fit(co2_mid, co2_req[0], co2_req[1])

    # Domain interactions
    fat_x_otr_mismatch = (fat / 100.0) * max(0.0, log_otr - 1.5)
    moisture_x_wvtr_mismatch = ((100.0 - moisture) / 100.0 if moisture < 20 else moisture / 100.0) * (1.0 - wvtr_fit)
    is_high_resp = 1.0 if (resp_class in ("Very High", "High") and storage_type != "frozen") else 0.0
    resp_x_sealed_mismatch = is_high_resp * max(0.0, 2.5 - log_otr)

    uv_or_color = 1.0 if (str(material.get("uv_barrier")) == "Yes" or str(material.get("color_barrier")) == "Yes") else 0.0
    light_uv_match = 1.0 if (light_sens == "Yes" and uv_or_color == 1.0) else (0.0 if light_sens == "No" else -1.0)

    mat_punc_lvl = PUNCTURE_LEVEL.get(str(material.get("puncture_resistance", "Medium")), 2)
    food_punc_lvl = PUNCTURE_LEVEL.get(puncture_risk, 1)
    puncture_margin = float(mat_punc_lvl - food_punc_lvl)

    is_bio = str(material.get("biodegradable", "No")) == "Yes"
    is_rec = str(material.get("recyclable", "No")) == "Yes"
    eco_alignment = (1.0 if is_bio else (0.5 if is_rec else -0.5)) if prefer_eco else 0.0

    mat_cost_lvl = COST_LEVEL.get(str(material.get("cost_tier", "Medium")), 2)
    if cost_priority == "low":
        cost_alignment = float(2 - mat_cost_lvl)
    elif cost_priority == "premium":
        cost_alignment = float(mat_cost_lvl - 1) * 0.5
    else:
        cost_alignment = 0.0

    map_compat = str(material.get("map_compatible", "No")) == "Yes"
    map_alignment = 1.0 if (has_map and map_compat) else (-0.5 if (has_map and not map_compat) else 0.0)

    food_text = f"{comm_name} {comm_cat} {comm_sub} {comm_notes} {storage_type}"
    best_hits = _keyword_hits(food_text, str(material.get("best_for", "")))
    avoid_hits = _keyword_hits(food_text, str(material.get("avoid_for", "")))

    return {
        "moisture_pct": moisture,
        "fat_pct": fat,
        "ph": ph,
        "respiration_ml_co2_kg_hr": resp_ml,
        "shelf_life_days": shelf_life_days,
        "storage_temp_c": temp_c,
        "relative_humidity": rh_pct,
        "prefer_eco_num": 1 if prefer_eco else 0,
        "has_map_num": 1 if has_map else 0,
        "log_otr_mid": log_otr,
        "log_wvtr_mid": log_wvtr,
        "log_co2_mid": log_co2,
        "thickness_mid": thick_mid,
        "cost_per_kg_inr": to_num(material.get("cost_per_kg_inr"), 200.0),
        "sustainability_score": to_num(material.get("sustainability_score"), 5.0),
        "otr_fit_score": otr_fit,
        "wvtr_fit_score": wvtr_fit,
        "co2_fit_score": co2_fit,
        "fat_x_otr_mismatch": fat_x_otr_mismatch,
        "moisture_x_wvtr_mismatch": moisture_x_wvtr_mismatch,
        "resp_x_sealed_mismatch": resp_x_sealed_mismatch,
        "light_uv_match": light_uv_match,
        "puncture_margin": puncture_margin,
        "eco_alignment": eco_alignment,
        "cost_alignment": cost_alignment,
        "map_alignment": map_alignment,
        "best_for_hits": best_hits,
        "avoid_for_hits": avoid_hits,
        "storage_type": storage_type,
        "respiration_rate_class": resp_class,
        "oxidation_risk": ox_risk,
        "puncture_risk": puncture_risk,
        "light_sensitive": light_sens,
        "odor_sensitive": odor_sens,
        "material_category": str(material.get("category", "Synthetic Polymer")),
        "map_compatible": str(material.get("map_compatible", "No")),
        "heat_sealable": str(material.get("heat_sealable", "No")),
        "recyclable": str(material.get("recyclable", "No")),
        "biodegradable": str(material.get("biodegradable", "No")),
        "uv_barrier": str(material.get("uv_barrier", "No")),
        "color_barrier": str(material.get("color_barrier", "No")),
        "cost_tier": str(material.get("cost_tier", "Medium")),
        "puncture_resistance": str(material.get("puncture_resistance", "Medium")),
        "cost_priority": cost_priority,
        "transport_mode": transport_mode,
    }
