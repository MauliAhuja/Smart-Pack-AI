"""
RAG (Retrieval-Augmented Generation) engine for Smart Pack AI.
Indexes curated food-safety, MAP, barrier, and sustainability knowledge chunks
using hybrid retrieval (TF-IDF n-gram + optional Gemini text-embedding-004).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import google.generativeai as genai
except ImportError:
    genai = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_DIR = os.path.join(BASE_DIR, "data", "knowledge_base")


@dataclass
class KnowledgeChunk:
    chunk_id: str
    source_file: str
    doc_title: str
    section: str
    text: str


class PackagingRAG:
    def __init__(self, kb_dir: str = KB_DIR):
        self.kb_dir = kb_dir
        self.chunks: list[KnowledgeChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self._dense_embeddings: Optional[np.ndarray] = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        if not os.path.isdir(self.kb_dir):
            return
        for fname in sorted(os.listdir(self.kb_dir)):
            if not fname.endswith(".md"):
                continue
            fpath = os.path.join(self.kb_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()

            doc_title = fname.replace(".md", "").replace("_", " ").title()
            for line in content.splitlines():
                if line.startswith("# "):
                    doc_title = line[2:].strip()
                    break

            sections = re.split(r"\n##\s+", content)
            for idx, sec in enumerate(sections[1:], start=1):
                lines = sec.strip().splitlines()
                if not lines:
                    continue
                section_title = lines[0].strip()
                body = " ".join(l.strip() for l in lines[1:] if l.strip())
                if body:
                    self.chunks.append(
                        KnowledgeChunk(
                            chunk_id=f"{fname}#sec-{idx}",
                            source_file=fname,
                            doc_title=doc_title,
                            section=section_title,
                            text=body,
                        )
                    )

        if self.chunks:
            docs = [f"{c.doc_title} {c.section} {c.text}" for c in self.chunks]
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self.tfidf_matrix = self.vectorizer.fit_transform(docs)

    def _maybe_dense_scores(self, query: str) -> Optional[np.ndarray]:
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key or genai is None or not self.chunks or getattr(self, "_dense_disabled", False):
            return None
        try:
            genai.configure(api_key=api_key, transport="rest")
            if self._dense_embeddings is None:
                docs = [f"{c.section}: {c.text}" for c in self.chunks]
                res = genai.embed_content(
                    model="models/text-embedding-004",
                    content=docs,
                    request_options={"timeout": 4},
                )
                self._dense_embeddings = np.array(res["embedding"], dtype=float)
            q_res = genai.embed_content(
                model="models/text-embedding-004",
                content=query,
                request_options={"timeout": 4},
            )
            q_vec = np.array(q_res["embedding"], dtype=float).reshape(1, -1)
            return cosine_similarity(q_vec, self._dense_embeddings).flatten()
        except Exception:
            self._dense_disabled = True
            return None

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        q_vec = self.vectorizer.transform([query])
        lexical_scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        dense_scores = self._maybe_dense_scores(query)
        if dense_scores is not None and len(dense_scores) == len(lexical_scores):
            scores = 0.6 * dense_scores + 0.4 * lexical_scores
            mode = "hybrid-dense+tfidf"
        else:
            scores = lexical_scores
            mode = "local-tfidf-rag"

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            c = self.chunks[int(idx)]
            results.append({
                "chunk_id": c.chunk_id,
                "doc_title": c.doc_title,
                "section": c.section,
                "excerpt": c.text,
                "relevance": round(float(scores[int(idx)]), 4),
                "retrieval_mode": mode,
            })
        return results


_RAG_INSTANCE: Optional[PackagingRAG] = None


def get_rag() -> PackagingRAG:
    global _RAG_INSTANCE
    if _RAG_INSTANCE is None:
        _RAG_INSTANCE = PackagingRAG()
    return _RAG_INSTANCE


def retrieve_packaging_context(inputs: dict, top_material: dict, top_k: int = 3) -> list[dict]:
    """Build a domain query from user inputs + top CatBoost material and retrieve relevant standards."""
    parts = [
        str(inputs.get("commodity", "")),
        str(inputs.get("storage_type", "")),
        str(top_material.get("name", "")),
        str(top_material.get("short_name", "")),
        str(top_material.get("category", "")),
    ]
    if float(inputs.get("fat") or 0) >= 15:
        parts.append("high fat oxidation migration OTR")
    if float(inputs.get("moisture") or 0) <= 15:
        parts.append("dry crisp moisture WVTR")
    if float(inputs.get("ph") or 7) < 4.5:
        parts.append("acidic corrosion lacquer")
    if inputs.get("prefer_eco"):
        parts.append("biodegradable compostable recyclable EN 13432")
    if inputs.get("has_map_equipment"):
        parts.append("MAP gas mix CO2 N2")

    query = " ".join(p for p in parts if p)
    return get_rag().retrieve(query, top_k=top_k)
