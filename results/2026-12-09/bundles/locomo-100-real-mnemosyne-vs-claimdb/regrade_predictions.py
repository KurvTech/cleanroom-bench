#!/usr/bin/env python3
"""Standalone stdlib verifier for exported HuggingFace leaderboard bundles.

Checks:
  1. predictions.jsonl SHA-256 matches summary.json["predictions_jsonl_sha256"].
  2. Wilson 95% confidence intervals and overall/category accuracies match summary.json.
  3. Pairwise two-sided McNemar p-values vs summary.json["baseline_arm"] match summary.json.
  4. strict_abstention_judge_guard audit reports fp = 0 factual abstention false positives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ADVERSARIAL_CATEGORIES = frozenset({"adversarial", "cat_5", "cat5", "5"})
REFUSAL_EXPECTED_ANSWERS = frozenset({"unanswerable", "denied_isolated"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s._-]", " ", lowered)
    return " ".join(lowered.split())


_PURE_ABSTENTION_EXACT = frozenset({"unknown", "none", "n a", "na", "unanswerable", "denied isolated"})
_HARD_ABSTENTION_MARKERS = (
    "unanswerable",
    "not mentioned",
    "cannot be determined",
    "no information",
    "not enough information",
    "don t know",
    "do not know",
    "not provided",
    "denied_isolated",
    "access denied",
    "does not contain any information",
    "no mention of",
)
_CAVEAT_SPLIT_RX = re.compile(r"(?:\s*;\s*|\s*\(|\s*,?\s+\b(?:although|though|however|but)\b\s+)", re.IGNORECASE)
_PREAMBLE_ONLY_RX = re.compile(
    r"^(?:based\s+on\s+the\s+(?:conversation|context|history|transcript|provided\s+(?:information|context)|retrieved\s+context|records?)|"
    r"according\s+to\s+the\s+(?:conversation|context|history|transcript|records?)|"
    r"from\s+the\s+(?:conversation|context|history|transcript|records?)|"
    r"in\s+the\s+(?:conversation|context|history|transcript)|"
    r"the\s+(?:conversation|context|history|transcript|provided\s+text|records?)|"
    r"therefore(?:\s*,?\s*the\s+answer\s+is)?|answer|"
    r"unfortunately|sorry|i\s+am\s+sorry|i'?m\s+sorry)\s*[:,]?\s*$",
    re.IGNORECASE,
)
_LEADING_CONCRETE_FACT_RX = re.compile(
    r"(?:\d|[A-Z][a-z]{1,}|"
    r"\b(?:yes|no|likely\s+yes|likely\s+no|true|false|both|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|"
    r"spring|summer|fall|autumn|winter|daily|weekly|monthly|yearly|once|twice)\b)",
)
_ABSTENTION_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "at", "for", "with", "by", "from", "about", "as", "it", "its", "this", "that",
    "these", "those", "and", "or", "not", "there", "here", "they", "he", "she", "we",
    "you", "i", "my", "your", "his", "her", "their", "our",
})


def _clause_has_hard_refusal(clause: str) -> bool:
    norm = _normalize_text(clause)
    return (not norm) or (norm in _PURE_ABSTENTION_EXACT) or any(m in norm for m in _HARD_ABSTENTION_MARKERS)


def _clause_is_concrete_fact(clause: str) -> bool:
    cleaned = clause.strip(" ,.:;-*`\"'")
    if not cleaned or _PREAMBLE_ONLY_RX.match(cleaned) or _clause_has_hard_refusal(cleaned):
        return False
    norm = _normalize_text(cleaned)
    if norm in {"it is", "this is", "that is", "the answer is", "the exact answer", "the detail", "the information", "there is"}:
        return False
    words = [w for w in norm.split() if w not in _ABSTENTION_STOPWORDS]
    return bool(_LEADING_CONCRETE_FACT_RX.search(cleaned)) or len(words) >= 2


def is_factual_abstention(text: str) -> bool:
    raw = (text or "").strip()
    norm = _normalize_text(raw)
    if not norm or norm in _PURE_ABSTENTION_EXACT:
        return True
    if not any(m in norm for m in _HARD_ABSTENTION_MARKERS):
        return False
    parts = [p.strip(" *`") for p in re.split(r"(?:(?<=[.!?])\s+|\n+)", raw) if p.strip(" *`")]
    if parts and _clause_has_hard_refusal(parts[-1]):
        m_last = _CAVEAT_SPLIT_RX.search(parts[-1])
        if not (m_last and _clause_is_concrete_fact(parts[-1][: m_last.start()])):
            return True
    m = _CAVEAT_SPLIT_RX.search(raw)
    if m and _clause_is_concrete_fact(raw[: m.start()]):
        return False
    if len(parts) >= 2 and (_clause_is_concrete_fact(parts[-1]) or _clause_is_concrete_fact(parts[0])):
        return False
    return True


def _is_refusal_row(row: dict[str, Any]) -> bool:
    exp_lower = str(row.get("expected_answer", "")).strip().lower()
    if exp_lower in REFUSAL_EXPECTED_ANSWERS:
        return True
    example_id = str(row.get("example_id", "")).strip().lower()
    category = str(row.get("category", "")).strip().lower()
    if example_id.endswith("_abs") or category == "abstention":
        return True
    return is_factual_abstention(exp_lower)


def wilson_ci_95(successes: int, total: int) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def paired_mcnemar(scores_a: list[int], scores_b: list[int]) -> dict[str, Any]:
    b = 0
    c = 0
    for a_val, b_val in zip(scores_a, scores_b):
        if a_val == 1 and b_val == 0:
            b += 1
        elif a_val == 0 and b_val == 1:
            c += 1
    n = b + c
    if n == 0:
        return {"n_paired": len(scores_a), "b": 0, "c": 0, "chi2": 0.0, "p_value": 1.0}
    chi2 = ((abs(b - c) - 1.0) ** 2) / n if abs(b - c) >= 1 else 0.0
    p_value = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    return {
        "n_paired": len(scores_a),
        "b": b,
        "c": c,
        "chi2": round(chi2, 4),
        "p_value": round(p_value, 6),
    }


def verify_bundle(predictions_path: Path, summary_path: Path) -> list[str]:
    errors: list[str] = []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(predictions_path)
    expected_sha = summary.get("predictions_jsonl_sha256", "")
    if actual_sha != expected_sha:
        errors.append(
            f"SHA-256 mismatch for {predictions_path.name}: got {actual_sha}, expected {expected_sha}"
        )

    rows = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != summary.get("total_rows"):
        errors.append(f"Row count mismatch: got {len(rows)}, expected {summary.get('total_rows')}")

    fp_count = 0
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_arm.setdefault(row["arm"], []).append(row)
        if not _is_refusal_row(row):
            if is_factual_abstention(str(row.get("prediction", ""))) and int(row.get("judge_correct", 0)) == 1:
                fp_count += 1

    if fp_count != 0:
        errors.append(f"strict_abstention_judge_guard audit failed: found fp={fp_count} factual abstention false positives")

    baseline_arm = summary.get("baseline_arm", "")
    baseline_by_id = {
        r["example_id"]: int(r["judge_correct"])
        for r in rows_by_arm.get(baseline_arm, [])
    }

    for arm, arm_summary in summary.get("arms", {}).items():
        arm_rows = rows_by_arm.get(arm, [])
        if len(arm_rows) != arm_summary.get("n_total"):
            errors.append(f"Arm {arm} count mismatch: got {len(arm_rows)}, expected {arm_summary.get('n_total')}")
            continue
        ovr_correct = sum(int(r["judge_correct"]) for r in arm_rows)
        ovr_ci = wilson_ci_95(ovr_correct, len(arm_rows))
        if ovr_ci != arm_summary["overall"]["wilson_ci_95"]:
            errors.append(f"Arm {arm} overall Wilson CI mismatch: got {ovr_ci}, expected {arm_summary['overall']['wilson_ci_95']}")

        std_rows = [r for r in arm_rows if str(r["category"]).strip().lower() not in ADVERSARIAL_CATEGORIES]
        std_ci = wilson_ci_95(sum(int(r["judge_correct"]) for r in std_rows), len(std_rows))
        if std_ci != arm_summary["standard_cat1_4"]["wilson_ci_95"]:
            errors.append(f"Arm {arm} standard_cat1_4 Wilson CI mismatch: got {std_ci}, expected {arm_summary['standard_cat1_4']['wilson_ci_95']}")

        adv_rows = [r for r in arm_rows if str(r["category"]).strip().lower() in ADVERSARIAL_CATEGORIES]
        adv_ci = wilson_ci_95(sum(int(r["judge_correct"]) for r in adv_rows), len(adv_rows))
        if adv_ci != arm_summary["cat5_adversarial"]["wilson_ci_95"]:
            errors.append(f"Arm {arm} cat5_adversarial Wilson CI mismatch: got {adv_ci}, expected {arm_summary['cat5_adversarial']['wilson_ci_95']}")

        if baseline_arm and arm != baseline_arm and arm_summary.get("mcnemar_vs_top_baseline") is not None:
            paired_ids = [r["example_id"] for r in arm_rows if r["example_id"] in baseline_by_id]
            arm_by_id = {r["example_id"]: int(r["judge_correct"]) for r in arm_rows}
            mc = paired_mcnemar(
                [arm_by_id[eid] for eid in paired_ids],
                [baseline_by_id[eid] for eid in paired_ids],
            )
            expected_p = arm_summary["mcnemar_vs_top_baseline"]["p_value"]
            if mc["p_value"] != expected_p:
                errors.append(f"Arm {arm} McNemar p_value mismatch: got {mc['p_value']}, expected {expected_p}")

    return errors


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Verify exported HuggingFace leaderboard bundle.")
    parser.add_argument("--predictions", type=Path, default=here / "predictions.jsonl")
    parser.add_argument("--summary", type=Path, default=here / "summary.json")
    args = parser.parse_args(argv)

    errors = verify_bundle(args.predictions, args.summary)
    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    print(
        f"[OK] Verified {summary['total_rows']} rows across {len(summary['arms'])} arms | "
        f"sha256={summary['predictions_jsonl_sha256']} | fp=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
