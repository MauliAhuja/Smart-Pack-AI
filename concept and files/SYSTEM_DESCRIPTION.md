# Smart Pack AI v4.0 — System Concept & Architecture Summary

## 1. Overview
**Smart Pack AI** is an intelligent food-packaging recommendation system designed for agricultural produce, dairy, meat, seafood, snacks, spices, and processed foods. It helps packhouses, food startups, and farmers choose safe, cost-effective, and sustainable packaging.

---

## 2. Dataset Foundation
* **Food Commodities (`app/backend/data/commodity_data.csv`):** 100 food items with 21 attributes including moisture %, fat %, pH, respiration rate, ethylene production/sensitivity, optimal storage temperature/humidity, and risk flags (`light_sensitive`, `odor_sensitive`, `oxidation_risk`, `puncture_risk`).
* **Packaging Materials (`app/backend/data/packaging_materials.csv`):** 32 packaging materials with 25 attributes including Oxygen Transmission Rate (OTR), Water Vapor Transmission Rate (WVTR), CO₂TR, thickness, puncture resistance, cost per kg (INR), sustainability score, and best-for/avoid-for guidance.
* **Pairwise Training Set (`app/backend/data/training_pairs.csv`):** 9,600 labeled food × material pairs across 300 scenario queries.

---

## 3. Core AI/ML Architecture
1. **Feature Engineering (`app/backend/features.py`):** Computes 45 shared interaction features (log-scaled OTR/WVTR/CO₂TR, barrier-fit scores, fat-oxidation mismatch, respiration-breathability mismatch, puncture margin, light/UV match, eco/cost/MAP alignment).
2. **CatBoostRanker (`YetiRank`):** Trained on 80% of commodities and evaluated on 20 unseen commodities (`NDCG@3 = 1.0` vs. `0.842` for the TF-IDF baseline).
3. **Native SHAP Explainability:** Returns the top 3 feature drivers (`shap_reasons`) explaining why a material ranked #1.
4. **Hybrid RAG (`app/backend/rag_engine.py`):** Retrieves relevant rules from curated FSSAI/FDA food-contact, UC Davis post-harvest/MAP, and ASTM/ISO/EN standards (`app/backend/data/knowledge_base/`) using Gemini embeddings + local TF-IDF fallback.
5. **Grounded Gemini Review (`app/backend/ai_engine.py`):** Summarizes the CatBoost shortlist, SHAP drivers, and RAG citations into plain-language guidance.
