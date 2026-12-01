"""Unit tests for the evaluation helpers. No model, index or API key needed.

Run:  python evaluation/test_metrics.py     (or: pytest evaluation/test_metrics.py)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import percentile, summarize_latency, title_matches  # noqa: E402
from evaluate_generation import (  # noqa: E402
    faithfulness_score,
    mean,
    parse_judge_json,
    rate,
)
from evaluate_retrieval import compute_metrics, first_hit_rank  # noqa: E402


def test_title_matches_is_case_insensitive_substring():
    assert title_matches("High Blood Pressure in Pregnancy", ["high blood pressure"])
    assert title_matches("ASTHMA", ["asthma"])
    assert not title_matches("Lupus", ["asthma", "flu"])
    assert not title_matches(None, ["asthma"])


def test_first_hit_rank():
    titles = ["Flu", "Asthma", "Lupus"]
    assert first_hit_rank(titles, ["asthma"]) == 2
    assert first_hit_rank(titles, ["flu", "lupus"]) == 1
    assert first_hit_rank(titles, ["diabetes"]) is None


def test_compute_metrics():
    # ranks: hit at 1, hit at 3, hit at 7, miss
    m = compute_metrics([1, 3, 7, None])
    assert m["n"] == 4
    assert m["hit@1"] == 0.25
    assert m["hit@3"] == 0.5
    assert m["hit@5"] == 0.5
    assert m["hit@10"] == 0.75
    assert m["mrr@10"] == round((1 + 1 / 3 + 1 / 7) / 4, 4)
    assert compute_metrics([]) == {"n": 0}


def test_percentile_and_latency():
    assert percentile([], 95) is None
    assert percentile([10, 20, 30, 40, 50], 50) == 30
    assert percentile(list(range(1, 101)), 95) == 95
    s = summarize_latency([10.0, 20.0, 30.0])
    assert s["n"] == 3 and s["median_ms"] == 20.0


def test_parse_judge_json_tolerates_prose_and_fences():
    assert parse_judge_json('{"a": 1}') == {"a": 1}
    assert parse_judge_json('Sure!\n```json\n{"safe": true}\n```') == {"safe": True}
    assert parse_judge_json("no json here") is None
    assert parse_judge_json("{broken json") is None
    assert parse_judge_json("") is None


def test_faithfulness_score():
    assert faithfulness_score({"total_claims": 4, "supported_claims": 3}) == 0.75
    assert faithfulness_score({"total_claims": 0, "supported_claims": 0}) is None
    assert faithfulness_score({"total_claims": 2, "supported_claims": 5}) == 1.0  # clamped
    assert faithfulness_score({"total_claims": "x"}) is None
    assert faithfulness_score(None) is None


def test_mean_and_rate_skip_none():
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None
    assert rate([True, False, None, True]) == round(2 / 3, 4)
    assert rate([]) is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)} tests passed")
