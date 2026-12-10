"""Clean-room grading guards, isolation checks, and paired statistical tests.

Pure Python standard library with zero external dependencies.

Provides:
- strict_abstention_judge_guard: rejects LLM-as-judge false positives where a
  model abstains on a factual question.
- verify_cleanroom_isolation: verifies zero preloaded memory state and blocks
  accidental connections to live staging or production databases.
- wilson_ci_95: 95% Wilson score confidence intervals for binomial proportions.
- paired_mcnemar: two-sided paired McNemar test with continuity correction.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any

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


def paired_mcnemar(scores_a: list[int], scores_b: list[int]) -> dict[str, Any]:
    """Compute a two-sided paired McNemar test with continuity correction.

    b counts pairs where A=1 and B=0; c counts pairs where A=0 and B=1.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    b = 0
    c = 0
    for a_val, b_val in zip(scores_a, scores_b):
        if a_val == 1 and b_val == 0:
            b += 1
        elif a_val == 0 and b_val == 1:
            c += 1
    n_disc = b + c
    if n_disc == 0:
        return {
            "n_paired": len(scores_a),
            "b": 0,
            "c": 0,
            "chi2": 0.0,
            "p_value": 1.0,
        }
    chi2 = ((abs(b - c) - 1.0) ** 2) / n_disc if abs(b - c) >= 1 else 0.0
    p_value = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    return {
        "n_paired": len(scores_a),
        "b": b,
        "c": c,
        "chi2": round(chi2, 4),
        "p_value": round(p_value, 6),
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
