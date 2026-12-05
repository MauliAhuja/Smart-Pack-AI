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

## Tech Stack

| Layer / Area | Technology Used | Purpose |
|--------------|-----------------|---------|
| **Frontend UI** | HTML5, CSS3, Vanilla JavaScript | Interactive dashboard, recommendation wizard, history, and comparisons |
| **Frontend Dev Server** | Node.js / npm (`package.json`) | Serves the frontend locally during development |
| **Backend API** | Python 3.12, Flask, Flask-CORS | REST API endpoints (`/api/recommend`, `/api/commodities`, `/api/materials`, `/api/health`) |
| **Data Processing** | Pandas, NumPy | Loads CSV catalogs and computes numeric/engineering features |
| **ML Ranking Model** | CatBoost (`CatBoostRanker` with `YetiRank`) | Ranks all 32 packaging materials for a given food and storage condition |
| **Explainable AI (XAI)** | Native CatBoost SHAP (`ShapValues`) | Extracts the top 3 reasons driving each material's score |
| **RAG & Text Retrieval** | scikit-learn (`TfidfVectorizer`, `cosine_similarity`) + Gemini `text-embedding-004` | Retrieves relevant FSSAI, FDA, ASTM, and UC Davis standards |
| **LLM Review (Optional)** | Google Gemini (`google-generativeai`) | Turns ML rankings, SHAP drivers, and RAG citations into plain-English advice |
| **Environment & Deps** | `python-dotenv`, `uv` / Python `.venv` | Manages API keys (`.env`) and isolated Python 3.12 dependencies |

### Why & How Each Technology Is Used (Simple Explanation)

* **HTML5, CSS3 & Vanilla JavaScript:** Used to build a fast, lightweight web interface with zero heavy framework overhead. It collects food and transport details from the user, calls the Flask API, and displays ranked packaging cards, charts, and saved reports.
* **Flask & Flask-CORS:** Used as the backend web server because it is simple, fast, and connects directly to Python ML libraries. `Flask-CORS` allows the frontend to talk to the backend API safely on localhost.
* **Pandas & NumPy:** Used to read the food (`100` items) and packaging (`32` materials) CSV files, clean missing values, and calculate barrier-fit and spoilage features in milliseconds.
* **CatBoost (`CatBoostRanker`):** Chosen because packaging selection is a **ranking problem** on structured tabular data (numbers + categories like storage type). Instead of simple if-else rules, CatBoost learns from 9,600 food-material pairs to rank the best 3 materials for any food.
* **Native SHAP (`ShapValues`):** Used so the AI is not a "black box." For every recommendation, CatBoost calculates how much each factor (like oxygen barrier or moisture protection) helped or hurt the score.
* **scikit-learn TF-IDF + Gemini Embeddings (Hybrid RAG):** Used to search our curated food-safety and engineering markdown docs (`knowledge_base/`). It finds the exact FSSAI, ASTM, or UC Davis rules for the selected food and material—and still works offline using TF-IDF if no API key is present.
* **Google Gemini API (Optional):** Used *only* at the final step to explain the CatBoost shortlist and retrieved standards in everyday, non-technical language.
* **`python-dotenv` & `.venv`:** Keeps the Gemini API key private in `.env` and isolates Python 3.12 + CatBoost packages cleanly.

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
