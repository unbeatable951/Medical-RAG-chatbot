"""Shared helpers for the evaluation scripts (no heavy imports at module level)."""

import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VECTOR_STORE_DIR = ROOT / "data" / "vector_store" / "medical_index"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
QUESTIONS_PATH = Path(__file__).resolve().parent / "eval_questions.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_eval_questions(path=QUESTIONS_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_real_embeddings():
    """Same embedding configuration the chatbot uses (generation/rag_chain.py)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_store(embeddings, store_dir=VECTOR_STORE_DIR):
    from langchain_community.vectorstores import FAISS

    return FAISS.load_local(
        str(store_dir), embeddings, allow_dangerous_deserialization=True
    )


def all_docs(store):
    """Every Document held in a LangChain FAISS store's docstore."""
    return list(store.docstore._dict.values())


def title_matches(title, expected_substrings):
    """True if any expected substring appears in the (lowercased) title."""
    t = (title or "").lower()
    return any(sub.lower() in t for sub in expected_substrings)


def percentile(values, pct):
    """Nearest-rank percentile; returns None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize_latency(values_ms):
    if not values_ms:
        return {"n": 0}
    return {
        "n": len(values_ms),
        "mean_ms": round(statistics.fmean(values_ms), 2),
        "median_ms": round(statistics.median(values_ms), 2),
        "p95_ms": round(percentile(values_ms, 95), 2),
        "max_ms": round(max(values_ms), 2),
    }


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
