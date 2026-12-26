"""Clean-room grading guards, isolation checks, lexical metrics, and paired statistical tests.

Pure Python standard library with zero external dependencies.

Provides:
- strict_abstention_judge_guard: rejects LLM-as-judge false positives where a
  model abstains on a factual question.
- verify_cleanroom_isolation: verifies zero preloaded memory state and blocks
  accidental connections to live staging or production databases.
- normalize_squad_answer, squad_exact_match, squad_token_f1, legacy_answer_containment:
  SQuAD-normalized exact match and punctuation-stripped token F1, separated cleanly
  from legacy substring containment.
- wilson_ci_95: 95% Wilson score confidence intervals for binomial proportions.
- paired_mcnemar, paired_mcnemar_from_counts, format_p_value: exact two-sided
  binomial McNemar test using fractions.Fraction and math.comb with scientific
  notation formatting (never rounds small positive p-values to 0.0).
- clustered_permutation_test, holm_bonferroni_adjust: conversation-clustered
  exact sign-flip permutation inference and Holm-Bonferroni correction.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import tempfile
from typing import Any, Sequence

DEFAULT_SEED = 20261209
DEFAULT_PROMPT_BUDGET_TOKENS = 8192

ADVERSARIAL_CATEGORIES: frozenset[str] = frozenset(
    {"adversarial", "cat_5", "cat5", "5", "abstention", "unanswerable"}
)
REFUSAL_EXPECTED_ANSWERS: frozenset[str] = frozenset(
    {"unanswerable", "denied_isolated"}
)

# Generic host/URL substrings that indicate a live shared environment rather
# than an isolated ephemeral benchmark database.
FORBIDDEN_LIVE_DB_MARKERS: tuple[str, ...] = (
    "prod.",
    "production",
    "staging.",
    "rds.amazonaws.com",
    "neon.tech",
    "supabase.co",
)


class CleanroomIsolationError(RuntimeError):
    """Raised when a clean-room preflight isolation invariant is violated."""


@dataclass(frozen=True)
class CleanroomAttestation:
    """Immutable preflight attestation emitted before any benchmark arm runs."""

    initial_claims: int
    initial_memories: int
    initial_journal_entries: int
    shared_seed: int
    identical_model_id: str
    identical_prompt_budget: int
    workspace_dir: str
    db_path: str
    attestation_sha256: str


def _normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s._-]", " ", lowered)
    return " ".join(lowered.split())


def is_abstention(text: str) -> bool:
    """Return True if text expresses an abstention, uncertainty, or access refusal."""
    norm = _normalize_text(text)
    if not norm:
        return True
    markers = (
        "unanswerable",
        "not mentioned",
        "cannot be determined",
        "no information",
        "not enough information",
        "unknown",
        "don t know",
        "do not know",
        "not provided",
        "denied_isolated",
        "access denied",
        "does not contain any information",
        "no mention of",
    )
    return any(m in norm for m in markers)


_PURE_ABSTENTION_EXACT: frozenset[str] = frozenset(
    {
        "unknown",
        "none",
        "n a",
        "na",
        "unanswerable",
        "denied isolated",
    }
)

_HARD_ABSTENTION_MARKERS: tuple[str, ...] = (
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

_ABSTENTION_STOPWORDS: frozenset[str] = frozenset(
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
    """Return True if a prediction abstains instead of giving a factual answer.

    Clause-aware: flags pure or concluding refusals while preserving concrete
    factual answers that append a secondary scope caveat (for example,
    "train. There is no mention of a bus trip after that date.").
    """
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
    """Return True when the gold target expects abstention or tenant-isolation refusal.

    Handles:
    - explicit expected answers ("unanswerable", "denied_isolated")
    - LongMemEval-S abstention IDs ending in "_abs"
    - rows tagged with category "abstention" or adversarial unanswerable gold text
    """
    exp_lower = str(row.get("expected_answer", "")).strip().lower()
    if exp_lower in REFUSAL_EXPECTED_ANSWERS:
        return True
    example_id = str(row.get("example_id", "")).strip().lower()
    category = str(row.get("category", "")).strip().lower()
    if example_id.endswith("_abs") or category == "abstention":
        return True
    return is_factual_abstention(exp_lower)


def strict_abstention_judge_guard(
    row: dict[str, Any],
    raw_judge_correct: int,
) -> tuple[int, bool]:
    """Enforce zero false positives when a model abstains on a concrete factual question.

    Returns (guarded_judge_correct, was_rejected_by_guard).
    If the gold answer expects a refusal or abstention, returns raw_judge_correct unchanged.
    If the gold answer is factual and the prediction is a factual abstention,
    forces the score to 0 regardless of what the LLM judge returned.
    """
    if _is_refusal_row(row):
        return int(bool(raw_judge_correct)), False
    prediction = str(row.get("prediction", ""))
    if is_factual_abstention(prediction):
        return 0, True
    return int(bool(raw_judge_correct)), False


def audit_factual_abstention_fp(rows: list[dict[str, Any]]) -> int:
    """Count factual rows graded as judge_correct=1 despite an abstaining prediction."""
    fp = 0
    for row in rows:
        if _is_refusal_row(row):
            continue
        if (
            is_factual_abstention(str(row.get("prediction", "")))
            and int(row.get("judge_correct", 0)) == 1
        ):
            fp += 1
    return fp


def wilson_ci_95(successes: int, total: int) -> list[float]:
    """Compute the 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (
        z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    ) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


_SQUAD_PUNCT_RX = re.compile(r"[^\w\s]", re.UNICODE)
_SQUAD_ARTICLES_RX = re.compile(r"\b(?:a|an|the)\b", re.IGNORECASE)


def normalize_squad_answer(text: str) -> str:
    """Apply SQuAD-style normalization: lowercase, strip punctuation, drop articles, collapse spaces."""
    lowered = (text or "").lower().strip()
    no_punct = _SQUAD_PUNCT_RX.sub(" ", lowered)
    no_articles = _SQUAD_ARTICLES_RX.sub(" ", no_punct)
    return " ".join(no_articles.split())


def squad_exact_match(prediction: str, expected_answer: str) -> float:
    """Return 1.0 iff SQuAD-normalized prediction equals SQuAD-normalized expected answer."""
    pred_norm = normalize_squad_answer(prediction)
    exp_norm = normalize_squad_answer(expected_answer)
    if not exp_norm:
        return 1.0 if not pred_norm else 0.0
    return 1.0 if pred_norm == exp_norm else 0.0


def squad_token_f1(prediction: str, expected_answer: str) -> float:
    """Compute punctuation-stripped SQuAD-normalized token-level F1 score."""
    pred_tokens = normalize_squad_answer(prediction).split()
    exp_tokens = normalize_squad_answer(expected_answer).split()
    if not pred_tokens and not exp_tokens:
        return 1.0
    if not pred_tokens or not exp_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(exp_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(exp_tokens)
    return round((2.0 * precision * recall) / (precision + recall), 6)


def legacy_answer_containment(prediction: str, expected_answer: str) -> float:
    """Legacy substring containment metric separated from true SQuAD exact_match.

    Returns 1.0 when the lowercased, whitespace-collapsed expected answer appears
    as a substring inside the lowercased prediction. Kept solely for backward
    comparison against pre-audit tables; never use as exact_match.
    """
    exp_clean = " ".join((expected_answer or "").lower().split())
    pred_clean = " ".join((prediction or "").lower().split())
    if not exp_clean:
        return 1.0 if not pred_clean else 0.0
    return 1.0 if exp_clean in pred_clean else 0.0


def _fraction_log10(value: Fraction) -> float:
    """Compute base-10 logarithm of a positive Fraction without float overflow."""
    if value <= 0:
        raise ValueError("value must be positive")
    num = value.numerator
    den = value.denominator
    # Exact log10 via math.log10 on Python ints (arbitrary precision).
    return math.log10(num) - math.log10(den)


def format_p_value(
    p_value: Fraction | float,
    *,
    force_scientific: bool = False,
    sig_figs: int = 3,
) -> str:
    """Format a p-value without ever underflowing a positive value to '0.0' or '0.0000'."""
    if isinstance(p_value, Fraction):
        if p_value <= 0:
            raise ValueError("Exact binomial/permutation p-values must be strictly positive")
        if p_value >= 1:
            return "1.00e+00" if force_scientific else "1.0"
        log10_val = _fraction_log10(p_value)
        if not force_scientific and log10_val >= -3.0:
            val = float(p_value)
            return f"{val:.5g}"
        exp = math.floor(log10_val)
        mantissa = 10.0 ** (log10_val - exp)
        rounded_mantissa = round(mantissa, max(1, sig_figs - 1))
        if rounded_mantissa >= 10.0:
            rounded_mantissa /= 10.0
            exp += 1
        return f"{rounded_mantissa:.{max(1, sig_figs - 1)}f}e{exp:+03d}"

    val = float(p_value)
    if val <= 0.0:
        val = sys.float_info.min
    if val >= 1.0:
        return "1.00e+00" if force_scientific else "1.0"
    if not force_scientific and val >= 1e-3:
        return f"{val:.5g}"
    return f"{val:.{max(1, sig_figs - 1)}e}"


def exact_binomial_mcnemar_fraction(b: int, c: int) -> Fraction:
    """Return the exact two-sided binomial McNemar p-value as a Fraction.

    Under the null hypothesis that discordant pairs follow Binomial(b + c, 0.5),
    p = min(1, 2 * sum_{i=0}^{min(b, c)} C(n, i) / 2^n).
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative (got b={b}, c={c})")
    n_disc = b + c
    if n_disc == 0:
        return Fraction(1, 1)
    k = min(b, c)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1))
    two_sided = Fraction(2 * tail, 1 << n_disc)
    return Fraction(1, 1) if two_sided > 1 else two_sided


def paired_mcnemar_from_counts(
    b: int,
    c: int,
    *,
    n_paired: int | None = None,
) -> dict[str, Any]:
    """Compute exact two-sided binomial McNemar statistics from discordant counts (b, c)."""
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative (got b={b}, c={c})")
    n_disc = b + c
    total_paired = n_disc if n_paired is None else int(n_paired)
    if total_paired < n_disc:
        raise ValueError(f"n_paired ({total_paired}) cannot be smaller than b + c ({n_disc})")
    p_frac = exact_binomial_mcnemar_fraction(b, c)
    p_float = float(p_frac)
    if p_frac > 0 and p_float == 0.0:
        p_float = sys.float_info.min
    chi2_uncorrected = ((b - c) ** 2) / n_disc if n_disc > 0 else 0.0
    return {
        "test_method": "exact_binomial_mcnemar",
        "continuity_correction": False,
        "n_paired": total_paired,
        "b": b,
        "c": c,
        "n_discordant": n_disc,
        "chi2": round(chi2_uncorrected, 4),
        "p_value": p_float,
        "p_value_formatted": format_p_value(p_frac),
        "p_value_scientific": format_p_value(p_frac, force_scientific=True),
    }


def paired_mcnemar(scores_a: Sequence[int], scores_b: Sequence[int]) -> dict[str, Any]:
    """Compute exact two-sided paired binomial McNemar test without asymptotic underflow.

    b counts pairs where A=1 and B=0; c counts pairs where A=0 and B=1.
    Uses fractions.Fraction and math.comb for exact binomial tail probabilities.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    b = 0
    c = 0
    for a_val, b_val in zip(scores_a, scores_b):
        a_int = int(bool(a_val))
        b_int = int(bool(b_val))
        if a_int == 1 and b_int == 0:
            b += 1
        elif a_int == 0 and b_int == 1:
            c += 1
    return paired_mcnemar_from_counts(b, c, n_paired=len(scores_a))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni step-down adjusted p-values in original input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def clustered_permutation_test(
    scores_a: Sequence[int],
    scores_b: Sequence[int],
    cluster_ids: Sequence[str],
    *,
    max_exact_clusters: int = 16,
    n_resamples: int = 10000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Two-sided sign-flip permutation test clustered at the conversation/group level.

    Aggregates paired hit differences within each cluster (for example, each LoCoMo
    conversation) to avoid treating items sharing one history as independent.
    Uses exact enumeration over all 2^G sign assignments when G <= max_exact_clusters,
    and falls back to seeded Monte Carlo sign flips otherwise.
    """
    if not (len(scores_a) == len(scores_b) == len(cluster_ids)):
        raise ValueError("scores_a, scores_b, and cluster_ids must have equal length")
    if not scores_a:
        raise ValueError("clustered_permutation_test requires at least one observation")

    cluster_diffs: dict[str, int] = {}
    cluster_counts: dict[str, int] = {}
    for a_val, b_val, cid in zip(scores_a, scores_b, cluster_ids):
        key = str(cid)
        cluster_diffs[key] = cluster_diffs.get(key, 0) + (int(bool(a_val)) - int(bool(b_val)))
        cluster_counts[key] = cluster_counts.get(key, 0) + 1

    ordered_clusters = sorted(cluster_diffs.keys())
    diffs = [cluster_diffs[c] for c in ordered_clusters]
    n_clusters = len(diffs)
    observed_sum = sum(diffs)
    abs_obs = abs(observed_sum)
    wins = sum(1 for d in diffs if d > 0)
    ties = sum(1 for d in diffs if d == 0)
    losses = sum(1 for d in diffs if d < 0)
    loco_deltas = [observed_sum - d for d in diffs]

    if n_clusters <= max_exact_clusters:
        total_perms = 1 << n_clusters
        extreme = 0
        for mask in range(total_perms):
            signed_sum = 0
            for idx, d in enumerate(diffs):
                signed_sum += d if ((mask >> idx) & 1) else -d
            if abs(signed_sum) >= abs_obs:
                extreme += 1
        p_frac = Fraction(extreme, total_perms)
        p_float = float(p_frac)
        method = "exact_cluster_sign_flip_permutation"
        p_formatted = format_p_value(p_frac)
        p_scientific = format_p_value(p_frac, force_scientific=True)
    else:
        rng = random.Random(seed)
        extreme = 0
        for _ in range(n_resamples):
            signed_sum = sum(d if rng.getrandbits(1) else -d for d in diffs)
            if abs(signed_sum) >= abs_obs:
                extreme += 1
        p_frac = Fraction(extreme + 1, n_resamples + 1)
        p_float = float(p_frac)
        method = "monte_carlo_cluster_sign_flip_permutation"
        total_perms = n_resamples
        p_formatted = format_p_value(p_frac)
        p_scientific = format_p_value(p_frac, force_scientific=True)

    return {
        "test_method": method,
        "n_paired": len(scores_a),
        "n_clusters": n_clusters,
        "n_permutations": total_perms,
        "observed_net_delta": observed_sum,
        "cluster_wins": wins,
        "cluster_ties": ties,
        "cluster_losses": losses,
        "leave_one_cluster_out_min_delta": min(loco_deltas) if loco_deltas else 0,
        "leave_one_cluster_out_max_delta": max(loco_deltas) if loco_deltas else 0,
        "per_cluster_delta": {c: cluster_diffs[c] for c in ordered_clusters},
        "per_cluster_n": {c: cluster_counts[c] for c in ordered_clusters},
        "p_value": p_float,
        "p_value_formatted": p_formatted,
        "p_value_scientific": p_scientific,
    }


def _init_empty_claim_table(db_path: Path) -> int:
    """Create the clean-room claims table if missing and return the current row count."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS claims (
                claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object_value TEXT NOT NULL,
                trust_level TEXT NOT NULL,
                conflict_preserved INTEGER NOT NULL DEFAULT 0,
                valid_time TEXT NOT NULL,
                recorded_time TEXT NOT NULL,
                session_id TEXT NOT NULL
            )
            """
        )
        conn.commit()
        row = conn.execute("SELECT COUNT(*) FROM claims").fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def verify_cleanroom_isolation(
    workspace_dir: Path | str | None = None,
    *,
    database_url: str | None = None,
    initial_claims: int = 0,
    initial_memories: int = 0,
    initial_journal_entries: int = 0,
    allow_ephemeral_workspace: bool = False,
    shared_seed: int = DEFAULT_SEED,
    identical_model_id: str = "gpt-4.1-mini",
    identical_prompt_budget: int = DEFAULT_PROMPT_BUDGET_TOKENS,
) -> tuple[CleanroomAttestation, Path, Path]:
    """Verify cold-start isolation before running any evaluation arm.

    Raises CleanroomIsolationError when:
    - initial_claims, initial_memories, or initial_journal_entries is non-zero
    - database_url (or DATABASE_URL) points at a live staging/production host
      without allow_ephemeral_workspace=True and initial_claims == 0
    - an existing SQLite database in workspace_dir already contains rows
    """
    if initial_claims != 0 or initial_memories != 0 or initial_journal_entries != 0:
        raise CleanroomIsolationError(
            "Clean-room cold-start violation: preloaded state must be 0 "
            f"(got claims={initial_claims}, memories={initial_memories}, "
            f"journal_entries={initial_journal_entries})."
        )

    effective_db_url = (
        database_url
        if database_url is not None
        else os.environ.get("DATABASE_URL") or ""
    )
    lowered_url = effective_db_url.lower()
    if any(marker in lowered_url for marker in FORBIDDEN_LIVE_DB_MARKERS):
        if not (allow_ephemeral_workspace and initial_claims == 0):
            raise CleanroomIsolationError(
                f"Refusing live database URL ({effective_db_url!r}) without "
                "allow_ephemeral_workspace=True and initial_claims=0."
            )

    if workspace_dir is None:
        ws_path = Path(tempfile.mkdtemp(prefix="cleanroom-arm-"))
    else:
        ws_path = Path(workspace_dir)
        ws_path.mkdir(parents=True, exist_ok=True)

    db_path = ws_path / "cleanroom_reference.sqlite"
    actual_claims = _init_empty_claim_table(db_path)
    if actual_claims != 0:
        raise CleanroomIsolationError(
            f"Clean-room workspace {ws_path} is not empty: found {actual_claims} "
            f"pre-existing claims in {db_path}."
        )

    payload = {
        "initial_claims": 0,
        "initial_memories": 0,
        "initial_journal_entries": 0,
        "shared_seed": shared_seed,
        "identical_model_id": identical_model_id,
        "identical_prompt_budget": identical_prompt_budget,
        "db_filename": db_path.name,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    attestation = CleanroomAttestation(
        initial_claims=0,
        initial_memories=0,
        initial_journal_entries=0,
        shared_seed=shared_seed,
        identical_model_id=identical_model_id,
        identical_prompt_budget=identical_prompt_budget,
        workspace_dir=str(ws_path),
        db_path=str(db_path),
        attestation_sha256=digest,
    )
    return attestation, ws_path, db_path
