# Smart Pack AI v4.0 — CatBoost + SHAP + Hybrid RAG Packaging Recommender

Smart Pack AI recommends the best food packaging for agricultural produce, dairy, meat, seafood, snacks, spices, and processed foods.

It combines a **trained CatBoost Learning-to-Rank model** (with **SHAP** explanations) and a **Hybrid RAG** (Retrieval-Augmented Generation) knowledge base of food-safety and packaging standards, with an optional **Gemini** plain-language review.

---

## What's New in v4.0

* **Expanded Dataset:**
  * **100 food commodities** (`app/backend/data/commodity_data.csv`) with moisture, fat, pH, respiration rate, ethylene sensitivity, light/odor sensitivity, oxidation risk, and puncture risk.
  * **32 packaging materials** (`app/backend/data/packaging_materials.csv`) with OTR, WVTR, CO₂TR, thickness, puncture resistance, cost per kg, and sustainability scores.
  * **9,600 pairwise training records** (`app/backend/data/training_pairs.csv`) across 300 food-scenario queries.
* **CatBoost Learning-to-Rank (`CatBoostRanker`):** Trained on 45 food-packaging interaction features (`YetiRank` loss). On 20 unseen test commodities, it achieved **NDCG@3 = 1.0** compared to **0.842** for the previous TF-IDF baseline.
* **Built-in SHAP Explanations:** Shows the top 3 technical reasons (e.g., oxygen barrier match, light/UV protection, food-category fit) driving each recommendation.
* **Hybrid RAG Knowledge Base:** Retrieves relevant rules from curated FSSAI/FDA food-contact, UC Davis post-harvest/MAP, and ASTM/ISO/EN standards (`app/backend/data/knowledge_base/`) using Gemini embeddings + TF-IDF fallback.
* **Works Offline & Online:** CatBoost ranking, SHAP explanations, and local RAG work 100% offline. Adding a `GEMINI_API_KEY` enables dense RAG embeddings and a grounded plain-language review.

---

## Architecture

```text
User Input (food, storage, transport, eco/cost preferences)
        │
        ▼
[1. Feature Engineering]   ──► app/backend/features.py (45 interaction features)
        │
        ▼
[2. CatBoostRanker + SHAP] ──► app/backend/recommend.py (ranks 32 materials + top 3 drivers)
        │
        ▼
[3. Hybrid RAG Retriever]  ──► app/backend/rag_engine.py (fetches FSSAI/FDA/ASTM/UC Davis rules)
        │
        ▼
[4. Optional Gemini Review]──► app/backend/ai_engine.py (plain-English summary + citations)
        │
        ▼
Frontend UI (app/frontend/index.html + app.js)
```

---

## Quick Start

### 1. Run the Flask Backend

Activate the Python 3.12 virtual environment (already set up with `catboost`, `scikit-learn`, `pandas`, and `flask`):

```powershell
app\backend\.venv\Scripts\python.exe app\backend\app.py
```

*(If setting up from scratch on a new machine, create a Python 3.12 venv and run `pip install -r app/backend/requirements.txt`.)*

To enable Gemini's grounded review and dense embeddings, add your key to `app/backend/.env`:

```env
GEMINI_API_KEY=your-key-here
```

The API runs at `http://127.0.0.1:5000`.

### 2. Run the Frontend

From the project root:

```bash
npm run dev
```

Open the local URL printed in the terminal (or open `app/frontend/index.html` directly).

### 3. Retrain the CatBoost Model (Optional)

If you add new foods or materials to the CSVs, regenerate the pairwise dataset and retrain the model:

```powershell
app\backend\.venv\Scripts\python.exe app\backend\scripts\train_catboost.py
```

---

## Key Files

| File | Purpose |
|------|---------|
| `app/backend/features.py` | Shared 45-feature engineering pipeline (training & inference) |
| `app/backend/recommend.py` | CatBoostRanker + SHAP scorer, constraints, and shelf-life logic |
| `app/backend/rag_engine.py` | Hybrid RAG retriever over food-safety & barrier standards |
| `app/backend/ai_engine.py` | Optional Gemini review grounded in SHAP & RAG citations |
| `app/backend/app.py` | Flask API server |
| `app/backend/scripts/expand_datasets.py` | Script used to expand commodities (100) & materials (32) |
| `app/backend/scripts/train_catboost.py` | Pairwise dataset generator, CatBoost trainer, and NDCG@3 evaluator |
| `app/backend/data/knowledge_base/` | Curated FSSAI/FDA, UC Davis MAP, and ASTM/ISO/EN markdown docs |
| `app/frontend/index.html`, `app.js` | Interactive web UI |

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Service status, active engine, and CatBoost evaluation metrics |
| `/api/recommend` | POST | CatBoost + SHAP + RAG packaging recommendation |
| `/api/commodities` | GET | List all 100 commodities (supports `?q=` search) |
| `/api/commodity/<name>` | GET | Single commodity details |
| `/api/materials` | GET | List all 32 packaging materials (supports `?category=` filter) |
