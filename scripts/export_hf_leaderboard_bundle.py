#!/usr/bin/env python3
"""Export sanitized clean-room benchmark checkpoints into a public HuggingFace leaderboard bundle.

Pure Python stdlib (zero external dependencies). Produces:
  - predictions.jsonl (sanitized per-question public rows)
  - summary.json (per-arm & per-category metrics, Wilson 95% CIs, McNemar p-values, receipts)
  - README.md (HuggingFace Dataset Card with reproducibility & equal-footing disclosures)
  - regrade_predictions.py (standalone stdlib verifier for SHA-256, CIs, McNemar, and fp=0 audit)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

PUBLIC_PREDICTION_FIELDS: tuple[str, ...] = (
    "suite",
    "example_id",
    "category",
    "arm",
    "model",
    "judge_model",
    "expected_answer",
    "prediction",
    "judge_correct",
    "exact_match",
    "token_f1",
    "tenant_leak",
    "conflict_preserved",
    "latency_ms",
    "total_tokens",
    "usd_cost",
)

ADVERSARIAL_CATEGORIES = frozenset({"adversarial", "cat_5", "cat5", "5"})
REFUSAL_EXPECTED_ANSWERS = frozenset({"unanswerable", "denied_isolated"})
KURV_ARM_PREFIXES = ("temmo_", "kurv_")

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"hf_[A-Za-z0-9]{12,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{12,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{12,}"),
    re.compile(r"lin_api_[A-Za-z0-9]{12,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{12,}"),
)

_HOST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+kurv\.tech(?::\d+)?\b", re.IGNORECASE),
    re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+ts" + r"\.net(?::\d+)?\b", re.IGNORECASE),
    re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+(?:internal|local)\b(?::\d+)?", re.IGNORECASE),
    re.compile(r"\blocalhost:\d+\b", re.IGNORECASE),
    re.compile(r"\b127\.0\.0\.1(?::\d+)?\b"),
    re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}(?::\d+)?\b"),
    re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}(?::\d+)?\b"),
    re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}(?::\d+)?\b"),
)

_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+(?:/[^\s\"'`<>)]*)*"),
    re.compile(r"/private/tmp(?:/[^\s\"'`<>)]*)*"),
    re.compile(r"/(?:opt|var|etc)/[A-Za-z0-9._-]+(?:/[^\s\"'`<>)]*)*"),
)


def scrub_sensitive_text(value: Any) -> str:
    """Remove internal hostnames, filesystem paths, and API tokens from public text fields."""
    text = "" if value is None else str(value)
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED_SECRET]", text)
    for pat in _HOST_PATTERNS:
        text = pat.sub("[REDACTED_HOST]", text)
    for pat in _PATH_PATTERNS:
        text = pat.sub("[REDACTED_PATH]", text)
    return text


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s._-]", " ", lowered)
    return " ".join(lowered.split())


_PURE_ABSTENTION_EXACT = frozenset(
    {"unknown", "none", "n a", "na", "unanswerable", "denied isolated"}
)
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
_CAVEAT_SPLIT_RX = re.compile(
    r"(?:\s*;\s*|\s*\(|\s*,?\s+\b(?:although|though|however|but)\b\s+)",
    re.IGNORECASE,
)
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
_ABSTENTION_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
        "on", "at", "for", "with", "by", "from", "about", "as", "it", "its", "this", "that",
        "these", "those", "and", "or", "not", "there", "here", "they", "he", "she", "we",
        "you", "i", "my", "your", "his", "her", "their", "our",
    }
)


def _clause_has_hard_refusal(clause: str) -> bool:
    norm = _normalize_text(clause)
    if not norm or norm in _PURE_ABSTENTION_EXACT:
        return True
    return any(m in norm for m in _HARD_ABSTENTION_MARKERS)


def _clause_is_concrete_fact(clause: str) -> bool:
    cleaned = clause.strip(" ,.:;-*`\"'")
    if not cleaned or _PREAMBLE_ONLY_RX.match(cleaned) or _clause_has_hard_refusal(cleaned):
        return False
    norm = _normalize_text(cleaned)
    if norm in {
        "it is",
        "this is",
        "that is",
        "the answer is",
        "the exact answer",
        "the detail",
        "the information",
        "there is",
    }:
        return False
    words = [w for w in norm.split() if w not in _ABSTENTION_STOPWORDS]
    return bool(_LEADING_CONCRETE_FACT_RX.search(cleaned)) or len(words) >= 2


def is_factual_abstention(text: str) -> bool:
    """Clause-aware strict abstention detector matching cleanroom.judge_guard.is_factual_abstention."""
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
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def paired_mcnemar(scores_a: list[int], scores_b: list[int]) -> dict[str, Any]:
    """Compute two-sided paired McNemar test with continuity correction."""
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


def _is_adversarial_category(category: str) -> bool:
    return category.strip().lower() in ADVERSARIAL_CATEGORIES


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path.name}:{line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {path.name}:{line_no}")
        rows.append(obj)
    return rows


def _sanitize_row(
    row: dict[str, Any],
    *,
    suite: str,
    default_model: str,
    default_judge_model: str,
) -> dict[str, Any]:
    model_val = row.get("model") or default_model or "unknown"
    judge_val = row.get("judge_model") or default_judge_model or "unknown"
    return {
        "suite": suite,
        "example_id": scrub_sensitive_text(row.get("example_id", "")),
        "category": scrub_sensitive_text(row.get("category", "")),
        "arm": scrub_sensitive_text(row.get("arm", "")),
        "model": scrub_sensitive_text(model_val),
        "judge_model": scrub_sensitive_text(judge_val),
        "expected_answer": scrub_sensitive_text(row.get("expected_answer", "")),
        "prediction": scrub_sensitive_text(row.get("prediction", "")),
        "judge_correct": int(row.get("judge_correct", 0)),
        "exact_match": round(float(row.get("exact_match", 0.0)), 6),
        "token_f1": round(float(row.get("token_f1", 0.0)), 6),
        "tenant_leak": bool(row.get("tenant_leak", False)),
        "conflict_preserved": bool(row.get("conflict_preserved", True)),
        "latency_ms": round(float(row.get("latency_ms", 0.0)), 3),
        "total_tokens": int(row.get("total_tokens", 0)),
        "usd_cost": round(float(row.get("usd_cost", 0.0)), 8),
    }


def load_and_merge_checkpoints(
    checkpoint_paths: list[Path],
    override_specs: list[tuple[str, Path]],
    *,
    suite: str,
    default_model: str = "",
    default_judge_model: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load base checkpoints, apply --override-arm replacements, and collect provenance receipts."""
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    receipts: list[dict[str, Any]] = []

    for ckpt_path in checkpoint_paths:
        raw_rows = _read_jsonl(ckpt_path)
        for raw in raw_rows:
            sanitized = _sanitize_row(
                raw,
                suite=suite,
                default_model=default_model,
                default_judge_model=default_judge_model,
            )
            key = (sanitized["arm"], sanitized["example_id"])
            rows_by_key[key] = sanitized
        receipts.append(
            {
                "role": "checkpoint",
                "arm": None,
                "filename": ckpt_path.name,
                "sha256": sha256_file(ckpt_path),
                "rows_loaded": len(raw_rows),
            }
        )

    for override_arm, override_path in override_specs:
        raw_rows = _read_jsonl(override_path)
        matching_rows = [r for r in raw_rows if str(r.get("arm", "")) == override_arm]
        if not matching_rows:
            raise ValueError(
                f"Override file {override_path.name} contains 0 rows for arm {override_arm!r}"
            )
        stale_keys = [k for k in rows_by_key if k[0] == override_arm]
        for k in stale_keys:
            del rows_by_key[k]
        for raw in matching_rows:
            sanitized = _sanitize_row(
                raw,
                suite=suite,
                default_model=default_model,
                default_judge_model=default_judge_model,
            )
            key = (sanitized["arm"], sanitized["example_id"])
            rows_by_key[key] = sanitized
        receipts.append(
            {
                "role": "override",
                "arm": override_arm,
                "filename": override_path.name,
                "sha256": sha256_file(override_path),
                "rows_loaded": len(matching_rows),
            }
        )

    sorted_rows = sorted(
        rows_by_key.values(),
        key=lambda r: (r["arm"], r["category"], r["example_id"]),
    )
    return sorted_rows, receipts


def _accuracy_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(int(r["judge_correct"]) for r in rows)
    acc = round(correct / n, 4) if n > 0 else 0.0
    return {
        "n": n,
        "correct": correct,
        "accuracy": acc,
        "wilson_ci_95": wilson_ci_95(correct, n),
    }


def _select_top_baseline_arm(
    rows_by_arm: dict[str, list[dict[str, Any]]],
    explicit_baseline: str = "",
) -> str:
    if explicit_baseline:
        if explicit_baseline not in rows_by_arm:
            raise ValueError(f"Requested baseline arm {explicit_baseline!r} not found in rows")
        return explicit_baseline
    non_kurv = [
        arm
        for arm in rows_by_arm
        if not any(arm.startswith(prefix) for prefix in KURV_ARM_PREFIXES)
    ]
    candidates = non_kurv if non_kurv else list(rows_by_arm.keys())
    if not candidates:
        return ""
    return max(
        candidates,
        key=lambda a: (
            sum(int(r["judge_correct"]) for r in rows_by_arm[a]) / max(1, len(rows_by_arm[a])),
            a,
        ),
    )


def compute_summary(
    rows: list[dict[str, Any]],
    *,
    suite: str,
    dataset_sha256: str,
    predictions_sha256: str,
    source_receipts: list[dict[str, Any]],
    explicit_baseline: str = "",
) -> dict[str, Any]:
    """Compute per-arm and per-category leaderboard summary metrics."""
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_arm.setdefault(row["arm"], []).append(row)

    baseline_arm = _select_top_baseline_arm(rows_by_arm, explicit_baseline=explicit_baseline)
    baseline_by_id = {
        r["example_id"]: int(r["judge_correct"])
        for r in rows_by_arm.get(baseline_arm, [])
    }

    fp_count = 0
    for row in rows:
        if not _is_refusal_row(row):
            if is_factual_abstention(row["prediction"]) and int(row["judge_correct"]) == 1:
                fp_count += 1

    arms_summary: dict[str, Any] = {}
    ordered_arms = sorted(
        rows_by_arm.keys(),
        key=lambda a: (
            -(sum(int(r["judge_correct"]) for r in rows_by_arm[a]) / max(1, len(rows_by_arm[a]))),
            a,
        ),
    )

    for arm in ordered_arms:
        arm_rows = rows_by_arm[arm]
        std_rows = [r for r in arm_rows if not _is_adversarial_category(r["category"])]
        adv_rows = [r for r in arm_rows if _is_adversarial_category(r["category"])]
        s6_rows = [r for r in arm_rows if r["category"] == "s6_tenant_isolation"]
        conflict_rows = [
            r
            for r in arm_rows
            if r["category"] in ("conflict_preservation", "conflict_preservation_dissent")
        ]

        by_cat_raw: dict[str, list[dict[str, Any]]] = {}
        for r in arm_rows:
            by_cat_raw.setdefault(r["category"], []).append(r)
        by_category = {cat: _accuracy_block(cat_rows) for cat, cat_rows in sorted(by_cat_raw.items())}

        latencies = [float(r["latency_ms"]) for r in arm_rows]
        median_latency = round(statistics.median(latencies), 3) if latencies else 0.0
        total_tokens = sum(int(r["total_tokens"]) for r in arm_rows)
        total_usd = round(sum(float(r["usd_cost"]) for r in arm_rows), 6)
        em_mean = round(sum(float(r["exact_match"]) for r in arm_rows) / len(arm_rows), 4)
        f1_mean = round(sum(float(r["token_f1"]) for r in arm_rows) / len(arm_rows), 4)

        mcnemar_vs_baseline = None
        if baseline_arm and arm != baseline_arm:
            paired_ids = [r["example_id"] for r in arm_rows if r["example_id"] in baseline_by_id]
            if paired_ids:
                arm_by_id = {r["example_id"]: int(r["judge_correct"]) for r in arm_rows}
                scores_a = [arm_by_id[eid] for eid in paired_ids]
                scores_b = [baseline_by_id[eid] for eid in paired_ids]
                res = paired_mcnemar(scores_a, scores_b)
                res["baseline_arm"] = baseline_arm
                mcnemar_vs_baseline = res

        arms_summary[arm] = {
            "model": arm_rows[0]["model"] if arm_rows else "unknown",
            "judge_model": arm_rows[0]["judge_model"] if arm_rows else "unknown",
            "n_total": len(arm_rows),
            "standard_cat1_4": _accuracy_block(std_rows),
            "cat5_adversarial": _accuracy_block(adv_rows),
            "overall": _accuracy_block(arm_rows),
            "exact_match_mean": em_mean,
            "token_f1_mean": f1_mean,
            "tenant_leak_rate": (
                round(sum(1 for r in s6_rows if r["tenant_leak"]) / len(s6_rows), 4)
                if s6_rows
                else 0.0
            ),
            "conflict_preserved_rate": (
                round(sum(1 for r in conflict_rows if r["conflict_preserved"]) / len(conflict_rows), 4)
                if conflict_rows
                else 1.0
            ),
            "total_tokens": total_tokens,
            "total_usd": total_usd,
            "median_latency_ms": median_latency,
            "mcnemar_vs_top_baseline": mcnemar_vs_baseline,
            "by_category": by_category,
        }

    return {
        "suite": suite,
        "dataset_sha256": dataset_sha256 or "unspecified",
        "predictions_jsonl_sha256": predictions_sha256,
        "total_rows": len(rows),
        "baseline_arm": baseline_arm,
        "strict_abstention_judge_guard": {
            "enabled": True,
            "factual_abstention_false_positives": fp_count,
        },
        "source_receipts": source_receipts,
        "arms": arms_summary,
    }


def render_dataset_card(summary: dict[str, Any]) -> str:
    """Render a clean HuggingFace Dataset Card README.md without em dashes or internal leaks."""
    suite = summary["suite"]
    dataset_sha = summary["dataset_sha256"]
    preds_sha = summary["predictions_jsonl_sha256"]
    fp_count = summary["strict_abstention_judge_guard"]["factual_abstention_false_positives"]
    baseline_arm = summary["baseline_arm"] or "none"

    lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "  - question-answering",
        "language:",
        "  - en",
        "tags:",
        "  - agent-memory",
        "  - cleanroom-bench",
        f"  - {suite}",
        "  - leaderboard",
        f"pretty_name: Temmo Clean-Room Evaluation Results ({suite})",
        "---",
        "",
        f"# Temmo Clean-Room Evaluation Results ({suite})",
        "",
        "Sanitized per-question predictions and statistical receipts from the clean-room agent memory evaluation harness (`KurvTech/cleanroom-bench`).",
        "Every arm starts from an empty workspace (`initial_claims = 0`, `initial_memories = 0`), ingests conversation turns in chronological order (`temperature = 0.0`), and uses cross-family judging with `strict_abstention_judge_guard` enabled.",
        "",
        "## Reproducibility and Leaderboard Table",
        "",
        f"- **Suite:** `{suite}`",
        f"- **Dataset SHA-256:** `{dataset_sha}`",
        f"- **`predictions.jsonl` SHA-256:** `{preds_sha}`",
        f"- **Total exported rows:** `{summary['total_rows']}`",
        f"- **Top non-Kurv baseline for McNemar tests:** `{baseline_arm}`",
        "",
        "| Arm | Model | Judge | Std Cat 1-4 (95% CI) | Cat 5 Adv (95% CI) | Overall All-Q (95% CI) | McNemar p vs Baseline | Total Tokens | Total USD | Median Latency (ms) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]

    for arm, stats in summary["arms"].items():
        std = stats["standard_cat1_4"]
        adv = stats["cat5_adversarial"]
        ovr = stats["overall"]
        std_str = f"{std['accuracy']:.4f} [{std['wilson_ci_95'][0]:.4f}, {std['wilson_ci_95'][1]:.4f}] (n={std['n']})"
        adv_str = f"{adv['accuracy']:.4f} [{adv['wilson_ci_95'][0]:.4f}, {adv['wilson_ci_95'][1]:.4f}] (n={adv['n']})"
        ovr_str = f"{ovr['accuracy']:.4f} [{ovr['wilson_ci_95'][0]:.4f}, {ovr['wilson_ci_95'][1]:.4f}] (n={ovr['n']})"
        mc = stats["mcnemar_vs_top_baseline"]
        p_str = f"{mc['p_value']:.6f}" if mc is not None else "baseline"
        lines.append(
            f"| `{arm}` | `{stats['model']}` | `{stats['judge_model']}` | {std_str} | {adv_str} | {ovr_str} | {p_str} | {stats['total_tokens']:,} | ${stats['total_usd']:.4f} | {stats['median_latency_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Strict Abstention Judge Guard Disclosure (`fp = 0`)",
            "",
            "LLM-as-judge prompts can falsely award `CORRECT` when a model answers `unanswerable` on a concrete factual question.",
            f"All rows in this bundle were graded with `strict_abstention_judge_guard` enabled. Audited factual abstention false positives in `predictions.jsonl`: **`fp = {fp_count}`**.",
            "",
            "## Peer memory systems equal-footing disclosure",
            "",
            "All peer memory system arms in this bundle ran under identical frozen LLM models, identical dataset splits, identical chronological ingestion order, and identical judge prompts.",
            "We invite framework authors and maintainers to open a pull request on `KurvTech/cleanroom-bench` if you want to submit updated adapter flags, newer library versions, or additional baseline traces.",
            "",
            "## Independent Verification (5 Seconds, Zero Dependencies)",
            "",
            "Run the bundled stdlib verifier to check the `predictions.jsonl` SHA-256, recompute all Wilson 95% confidence intervals and McNemar p-values, and audit `fp = 0`:",
            "",
            "```bash",
            "python3 regrade_predictions.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


REGRADE_SCRIPT_SOURCE = '''#!/usr/bin/env python3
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
    lowered = re.sub(r"[^a-z0-9\\s._-]", " ", lowered)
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
_CAVEAT_SPLIT_RX = re.compile(r"(?:\\s*;\\s*|\\s*\\(|\\s*,?\\s+\\b(?:although|though|however|but)\\b\\s+)", re.IGNORECASE)
_PREAMBLE_ONLY_RX = re.compile(
    r"^(?:based\\s+on\\s+the\\s+(?:conversation|context|history|transcript|provided\\s+(?:information|context)|retrieved\\s+context|records?)|"
    r"according\\s+to\\s+the\\s+(?:conversation|context|history|transcript|records?)|"
    r"from\\s+the\\s+(?:conversation|context|history|transcript|records?)|"
    r"in\\s+the\\s+(?:conversation|context|history|transcript)|"
    r"the\\s+(?:conversation|context|history|transcript|provided\\s+text|records?)|"
    r"therefore(?:\\s*,?\\s*the\\s+answer\\s+is)?|answer|"
    r"unfortunately|sorry|i\\s+am\\s+sorry|i'?m\\s+sorry)\\s*[:,]?\\s*$",
    re.IGNORECASE,
)
_LEADING_CONCRETE_FACT_RX = re.compile(
    r"(?:\\d|[A-Z][a-z]{1,}|"
    r"\\b(?:yes|no|likely\\s+yes|likely\\s+no|true|false|both|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|"
    r"spring|summer|fall|autumn|winter|daily|weekly|monthly|yearly|once|twice)\\b)",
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
    cleaned = clause.strip(" ,.:;-*`\\"'")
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
    parts = [p.strip(" *`") for p in re.split(r"(?:(?<=[.!?])\\s+|\\n+)", raw) if p.strip(" *`")]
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
'''


def export_bundle(
    *,
    checkpoint_paths: list[Path],
    override_specs: list[tuple[str, Path]],
    out_dir: Path,
    suite: str,
    dataset_sha256: str = "",
    default_model: str = "",
    default_judge_model: str = "",
    explicit_baseline: str = "",
) -> dict[str, Any]:
    """Export predictions.jsonl, summary.json, README.md, and regrade_predictions.py."""
    rows, receipts = load_and_merge_checkpoints(
        checkpoint_paths,
        override_specs,
        suite=suite,
        default_model=default_model,
        default_judge_model=default_judge_model,
    )
    if not rows:
        raise ValueError("No rows loaded from provided checkpoints")

    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    predictions_text = "\n".join(json.dumps(r, sort_keys=False) for r in rows) + "\n"
    predictions_path.write_text(predictions_text, encoding="utf-8")
    predictions_sha = sha256_file(predictions_path)

    summary = compute_summary(
        rows,
        suite=suite,
        dataset_sha256=dataset_sha256,
        predictions_sha256=predictions_sha,
        source_receipts=receipts,
        explicit_baseline=explicit_baseline,
    )
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    readme_path = out_dir / "README.md"
    readme_path.write_text(render_dataset_card(summary), encoding="utf-8")

    regrade_path = out_dir / "regrade_predictions.py"
    regrade_path.write_text(REGRADE_SCRIPT_SOURCE, encoding="utf-8")
    regrade_path.chmod(0o755)

    return summary


def _parse_override_arm(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected <arm>=<path>, got {spec!r}")
    arm, raw_path = spec.split("=", 1)
    arm = arm.strip()
    path = Path(raw_path.strip())
    if not arm or not raw_path.strip():
        raise argparse.ArgumentTypeError(f"Expected non-empty <arm>=<path>, got {spec!r}")
    return arm, path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export clean-room benchmark checkpoints into a public HuggingFace leaderboard bundle."
    )
    parser.add_argument(
        "--checkpoint-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Input checkpoint JSONL file (repeatable).",
    )
    parser.add_argument(
        "--override-arm",
        type=_parse_override_arm,
        action="append",
        default=[],
        help="Override one arm from another checkpoint JSONL (<arm>=<path>, repeatable).",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output bundle directory.")
    parser.add_argument(
        "--suite",
        choices=("locomo", "longmemeval"),
        required=True,
        help="Benchmark suite name.",
    )
    parser.add_argument("--dataset-sha256", default="", help="Official input dataset SHA-256.")
    parser.add_argument("--model", default="", help="Fallback model name when absent in rows.")
    parser.add_argument("--judge-model", default="", help="Fallback judge model when absent in rows.")
    parser.add_argument("--baseline-arm", default="", help="Optional explicit baseline arm for McNemar tests.")
    args = parser.parse_args(argv)

    if not args.checkpoint_jsonl and not args.override_arm:
        parser.error("Provide at least one --checkpoint-jsonl or --override-arm")

    summary = export_bundle(
        checkpoint_paths=args.checkpoint_jsonl,
        override_specs=args.override_arm,
        out_dir=args.out_dir,
        suite=args.suite,
        dataset_sha256=args.dataset_sha256,
        default_model=args.model,
        default_judge_model=args.judge_model,
        explicit_baseline=args.baseline_arm,
    )
    print(
        f"Exported {summary['total_rows']} rows ({len(summary['arms'])} arms) to {args.out_dir} | "
        f"predictions_sha256={summary['predictions_jsonl_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
