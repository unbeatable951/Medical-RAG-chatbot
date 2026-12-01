#!/usr/bin/env python3
"""
Retrieval evaluation for the Medical RAG chatbot.

What it measures (against the FAISS index the app actually serves):
  * hit@k   - fraction of questions where a relevant chunk is in the top-k
  * MRR@k   - mean reciprocal rank of the first relevant chunk
  * latency - end-to-end query time (embed + FAISS search), median / p95
  * per-category breakdown (symptom / disease / medicine / lab_test / prevention)
  * which source (medquad / medlineplus) the top results come from

"Relevant" means: the retrieved chunk's TITLE contains one of the question's
`expected_titles` substrings (see eval_questions.json). This is a topic-level
relevance judgement, not a check that the chunk contains the exact answer
sentence - say so when you quote the numbers.

Two question sets:
  1. curated  - 50 hand-written questions (evaluation/eval_questions.json)
  2. synthetic (--auto N) - "What is <title>?" for N random indexed titles,
     where the gold answer is the same title. Easy-ish, but large.

Usage (from the project root):
  python evaluation/evaluate_retrieval.py --validate-only   # no model needed
  python evaluation/evaluate_retrieval.py                   # curated set
  python evaluation/evaluate_retrieval.py --auto 300        # + synthetic set
"""

import argparse
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS_DIR,
    all_docs,
    load_eval_questions,
    load_real_embeddings,
    load_store,
    summarize_latency,
    title_matches,
    write_json,
)

KS = (1, 3, 5, 10)


# --------------------------------------------------------------------------
# Pure metric helpers (unit-tested in test_metrics.py)
# --------------------------------------------------------------------------
def first_hit_rank(titles, expected_substrings):
    """1-based rank of the first title that matches, or None."""
    for rank, title in enumerate(titles, start=1):
        if title_matches(title, expected_substrings):
            return rank
    return None


def compute_metrics(ranks, ks=KS):
    """ranks: list of (rank or None). Returns hit@k and MRR@max(k)."""
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for k in ks:
        out[f"hit@{k}"] = round(sum(1 for r in ranks if r is not None and r <= k) / n, 4)
    kmax = max(ks)
    out[f"mrr@{kmax}"] = round(
        sum(1.0 / r for r in ranks if r is not None and r <= kmax) / n, 4
    )
    return out


# --------------------------------------------------------------------------
# Evaluation runner (works with any LangChain FAISS-style store)
# --------------------------------------------------------------------------
def run_retrieval_eval(store, questions, k=max(KS)):
    """questions: list of dicts with `question`, `expected_titles`, optional `category`."""
    # warm-up so the first query's model/JIT start-up is not counted as latency
    store.similarity_search_with_score("warm up", k=1)

    per_question, ranks, latencies = [], [], []
    by_cat = defaultdict(list)
    top3_sources = Counter()

    for q in questions:
        start = time.perf_counter()
        results = store.similarity_search_with_score(q["question"], k=k)
        latencies.append((time.perf_counter() - start) * 1000)

        titles = [doc.metadata.get("title", "") for doc, _ in results]
        rank = first_hit_rank(titles, q["expected_titles"])
        ranks.append(rank)
        by_cat[q.get("category", "all")].append(rank)
        for doc, _ in results[:3]:
            top3_sources[doc.metadata.get("source", "unknown")] += 1

        per_question.append({
            "id": q.get("id"),
            "question": q["question"],
            "category": q.get("category"),
            "expected_titles": q["expected_titles"],
            "first_hit_rank": rank,
            "top3": [
                {"title": doc.metadata.get("title"), "source": doc.metadata.get("source"),
                 "l2_distance": round(float(score), 4)}
                for doc, score in results[:3]
            ],
        })

    return {
        "overall": compute_metrics(ranks),
        "by_category": {c: compute_metrics(r) for c, r in sorted(by_cat.items())},
        "latency": summarize_latency(latencies),
        "top3_source_share": {
            s: round(c / max(1, sum(top3_sources.values())), 4)
            for s, c in top3_sources.most_common()
        },
        "misses": [p for p in per_question if p["first_hit_rank"] is None],
        "per_question": per_question,
    }


# --------------------------------------------------------------------------
# Dataset sanity check: do the gold titles even exist in the index?
# --------------------------------------------------------------------------
def validate_question_set(store, questions):
    titles = sorted({d.metadata.get("title", "") for d in all_docs(store)})
    problems = []
    rows = []
    for q in questions:
        # number of DISTINCT titles each expected substring matches
        counts = {sub: sum(1 for t in titles if sub.lower() in t.lower())
                  for sub in q["expected_titles"]}
        rows.append({"id": q["id"], "matches_per_substring": counts})
        if not any(counts.values()):
            problems.append(q)
    return rows, problems


def build_synthetic_questions(store, n, seed):
    """'What is <title>?' for n random distinct titles; gold = that exact title."""
    rng = random.Random(seed)
    titles = sorted({d.metadata.get("title", "") for d in all_docs(store)
                     if d.metadata.get("title")})
    sample = rng.sample(titles, min(n, len(titles)))
    return [{"id": f"auto{i+1:04d}", "question": f"What is {t}?",
             "category": "synthetic_title_lookup", "expected_titles": [t.lower()]}
            for i, t in enumerate(sample)]


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def _fmt_row(name, m):
    return (f"| {name} | {m['n']} | {m.get('hit@1', 0):.2f} | {m.get('hit@3', 0):.2f} | "
            f"{m.get('hit@5', 0):.2f} | {m.get('hit@10', 0):.2f} | {m.get('mrr@10', 0):.3f} |")


def markdown_report(title, res):
    lines = [f"### {title}", "",
             "| Slice | N | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |",
             "|---|---|---|---|---|---|---|",
             _fmt_row("**overall**", res["overall"])]
    for cat, m in res["by_category"].items():
        lines.append(_fmt_row(cat, m))
    lat = res["latency"]
    lines += ["", f"Retrieval latency (embed + FAISS): median {lat['median_ms']} ms, "
                  f"p95 {lat['p95_ms']} ms over {lat['n']} queries (CPU).",
              f"Source share of top-3 results: {res['top3_source_share']}", ""]
    if res["misses"]:
        lines.append(f"Misses ({len(res['misses'])}):")
        for m in res["misses"][:15]:
            got = "; ".join(t["title"] for t in m["top3"])
            lines.append(f"- {m['question']}  → got: {got}")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate-only", action="store_true",
                    help="Only check that every gold title exists in the index (no embedding model needed).")
    ap.add_argument("--auto", type=int, default=0, help="Also run N synthetic title-lookup questions.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=str(RESULTS_DIR))
    args = ap.parse_args()

    data = load_eval_questions()
    questions = data["retrieval_questions"]

    if args.validate_only:
        from langchain_core.embeddings import Embeddings

        class _Dummy(Embeddings):  # index only needs *a* embedder to be loadable
            def embed_documents(self, texts): return [[0.0] * 384 for _ in texts]
            def embed_query(self, text): return [0.0] * 384

        store = load_store(_Dummy())
        rows, problems = validate_question_set(store, questions)
        loose = [r for r in rows if max(r["matches_per_substring"].values()) > 15]
        print(f"Index holds {len(all_docs(store))} chunks.")
        print(f"{len(questions) - len(problems)}/{len(questions)} questions have at least one matching title.")
        for q in problems:
            print(f"  NO MATCH: {q['id']} {q['question']}  expected={q['expected_titles']}")
        for r in loose:
            print(f"  LOOSE (matches >15 distinct titles, so hit@k can be optimistic): {r['id']} {r['matches_per_substring']}")
        sys.exit(1 if problems else 0)

    print("Loading embedding model + FAISS index ...")
    store = load_store(load_real_embeddings())

    sections = {}
    print(f"Evaluating {len(questions)} curated questions ...")
    sections["curated"] = run_retrieval_eval(store, questions)
    if args.auto:
        synth = build_synthetic_questions(store, args.auto, args.seed)
        print(f"Evaluating {len(synth)} synthetic title-lookup questions ...")
        sections["synthetic"] = run_retrieval_eval(store, synth)

    out = Path(args.output_dir)
    write_json(out / "retrieval_results.json", sections)
    md = ["## Retrieval evaluation", "",
          "Relevance = a retrieved chunk's title contains an expected topic substring "
          "(topic-level, not sentence-level).", ""]
    md.append(markdown_report("Curated questions (hand-written)", sections["curated"]))
    if "synthetic" in sections:
        md.append(markdown_report("Synthetic title lookups (\"What is <title>?\")", sections["synthetic"]))
    (out / "retrieval_report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n".join(md))
    print(f"\nSaved: {out/'retrieval_results.json'} and {out/'retrieval_report.md'}")


if __name__ == "__main__":
    main()
