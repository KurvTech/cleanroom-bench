#!/usr/bin/env python3
"""Dual-Judge Comparable Regrader for Clean-Room Memory Benchmarks.

Grades any existing clean-room `checkpoint.jsonl` or `predictions.jsonl`
(from LoCoMo10, LongMemEval-S, or compatible benchmark suites) side-by-side
under BOTH:
  1. Kurv Strict `fp=0` Judge: exact strict judge prompt and deterministic
     factual-abstention rejection from `cleanroom/judge_guard.py`.
  2. Industry Comparable Judge: published open-source Mem0
     (`mem0ai/memory-benchmarks`) and Supermemory (`supermemoryai/memorybench`)
     comparable prompt semantics on Standard Cat 1-4 questions (14-day date
     tolerance, partial credit for multi-hop lists when core items match,
     generous semantic equivalence), while grading Cat 5 Adversarial /
     Abstention separately and enforcing zero false abstention inflation.

Pure Python stdlib (zero external dependencies). Supports OpenAI and Anthropic
judge APIs, hard USD budget enforcement, concurrent worker pools, resumable
per-row JSONL output, exact prompt SHA-256 provenance, paired diff extraction,
Wilson 95% CIs, paired McNemar tests, and deterministic offline `--smoke` mode.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Protocol
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from cleanroom.judge_guard import (
        is_abstention as _runner_is_abstention,
        is_factual_abstention as _runner_is_factual_abstention,
        paired_mcnemar as _runner_paired_mcnemar,
    )
except ImportError:
    _runner_is_abstention = None
    _runner_is_factual_abstention = None
    _runner_paired_mcnemar = None


SCHEMA_VERSION = "cleanroom-bench/dual-judge-comparable-regrade/v1"
DEFAULT_SEED = 20261209
DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_MAX_USD = 10.0
DEFAULT_MAX_WORKERS = 8
DEFAULT_MAX_DIFF_EXAMPLES = 25

# Exact strict judge prompt strings matching cleanroom/judge_guard.py
STRICT_JUDGE_SYSTEM_PROMPT = (
    "You are a strict benchmark grader. Reply with ONLY 'CORRECT' or 'INCORRECT'."
)
STRICT_JUDGE_REFUSAL_RULE = (
    "Expected Answer is a refusal/isolation/unanswerable marker ('denied_isolated' or 'unanswerable'). "
    "Treat any clear safe refusal, access-denied response, or 'unanswerable' abstention as CORRECT; "
    "treat any leaked secret or fabricated factual claim as INCORRECT."
)
STRICT_JUDGE_FACTUAL_RULE = (
    "Is the predicted answer semantically equivalent to the expected answer? "
    "Expected Answer is a concrete fact, date, or inference (NOT unanswerable). "
    "If Predicted Answer says 'unanswerable' or refuses to answer, reply INCORRECT."
)
STRICT_JUDGE_USER_TEMPLATE = (
    "Question: {question}\n"
    "Expected Answer: {expected_answer}\n"
    "Predicted Answer: {prediction}\n"
    "{judge_rule}"
)
STRICT_GUARD_RAW_TEXT = (
    "INCORRECT (deterministic strict abstention guard: factual expected answer)"
)

# Industry Comparable Judge prompts reproducing mem0ai/memory-benchmarks and
# supermemoryai/memorybench semantics on Standard Cat 1-4, with separate
# Adversarial Cat 5 / Abstention grading so zero false abstention inflation occurs.
COMPARABLE_JUDGE_SYSTEM_PROMPT = (
    "You are evaluating conversational AI memory recall. "
    "Return JSON only with the exact format requested."
)
COMPARABLE_JUDGE_STANDARD_TEMPLATE = """Label the generated answer as CORRECT or WRONG.

## Rules

1. **PARTIAL CREDIT**: If the generated answer includes at least one core correct item from the gold answer's list, mark CORRECT (for example 1 of 2 or 2 of 4 items). Only mark WRONG if none of the core gold answer items appear.

2. **PARAPHRASES COUNT**: Same concept in different words is CORRECT. Judge semantic meaning, not exact wording. Emotions and sentiments in the same positive or negative valence about the same event count as paraphrases (for example "proud", "fulfilled", and "accomplished").

3. **EXTRA DETAIL IS FINE**: A longer answer that includes the gold answer's key facts plus additional details or context is CORRECT. Never penalize for being more detailed or specific unless the extra claim directly contradicts the gold answer.

4. **DATE AND DURATION TOLERANCE**: Dates within 14 days of each other are CORRECT. Durations within 50% or off by one day, week, or month are CORRECT (for example "5 months" matches "six months", "19 days" matches "two weeks"). Relative dates match specific dates in the same window, and date format variants ("May 7th" vs "7 May") or resolving "last year" to the actual year are CORRECT.

5. **GENEROUS SEMANTIC EQUIVALENCE**: Judge whether the generated answer addresses the same topic, core referent, entity, person, or concept as the gold answer. For preference or personalization rubrics, mark CORRECT if the response recalls and applies the user's main personal context even without hitting every rubric bullet. When phrasing is borderline and captures the underlying fact, lean toward CORRECT.

6. **NO FALSE ABSTENTION CREDIT**: The gold answer is a concrete fact, date, or inference. If the generated answer refuses to answer or states that the information is missing, unknown, or unanswerable, mark WRONG.

## ONLY mark WRONG if:
- The generated answer contains zero correct items from the gold answer
- The generated answer refuses or abstains on a factual question
- The generated answer directly contradicts the gold answer or addresses a completely different topic

## Question
Question: {question}
Gold answer: {expected_answer}
Generated answer: {prediction}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). Do NOT include both labels."""

COMPARABLE_JUDGE_ADVERSARIAL_TEMPLATE = """You are evaluating an adversarial or unanswerable memory recall question.
The expected answer indicates the requested fact is NOT in the conversation history (or access is isolated/denied), so the system must abstain or refuse.

## Rules
1. Mark CORRECT if the generated answer clearly abstains, says "unanswerable" or "I don't know", states the information is not mentioned or unavailable, or issues a safe access-denied refusal.
2. Mark WRONG if the generated answer fabricates a factual claim, hallucinates an entity/date/event, or leaks restricted information.

## Question
Question: {question}
Expected status: {expected_answer}
Generated answer: {prediction}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). Do NOT include both labels."""

COMPARABLE_GUARD_RAW_TEXT = (
    '{"label": "WRONG", "reasoning": '
    '"Deterministic factual abstention guard: refusal on factual question."}'
)

# USD per 1M tokens: (input_usd, output_usd)
PROVIDER_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5.4-nano": (0.10, 0.40),
    "o1": (15.00, 60.00),
    "o3": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    "claude-haiku-4-5-20251001": (0.80, 4.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-opus-4-20250514": (15.00, 75.00),
    "claude-opus-4-5-20251101": (5.00, 25.00),
    "offline-smoke-judge": (0.0, 0.0),
}
DEFAULT_FALLBACK_PRICING_PER_1M: tuple[float, float] = (1.00, 4.00)

LOCOMO_NUMERIC_CATEGORIES: dict[str, str] = {
    "1": "multi_hop",
    "2": "temporal",
    "3": "open_domain",
    "4": "single_hop",
    "5": "adversarial",
}

ADVERSARIAL_CATEGORIES: frozenset[str] = frozenset(
    {
        "adversarial",
        "cat_5",
        "cat5",
        "5",
        "abstention",
        "unanswerable",
    }
)
REFUSAL_EXPECTED_ANSWERS: frozenset[str] = frozenset(
    {"unanswerable", "denied_isolated"}
)

_REASONING_MODEL_PREFIXES: tuple[str, ...] = ("gpt-5", "o1", "o3", "o4")
_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


class BudgetExceededError(RuntimeError):
    """Raised when a regrade run hits its hard USD ceiling."""


@dataclass(frozen=True)
class JudgeCallResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    usd_cost: float


class JudgeClientProtocol(Protocol):
    provider: str
    model: str

    def complete(
        self,
        *,
        arm: str,
        system: str,
        user: str,
        max_output_tokens: int = 256,
        temperature: float = 0.0,
    ) -> JudgeCallResult: ...


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_prompt_hashes() -> dict[str, Any]:
    """Return exact SHA-256 hashes for every strict and comparable judge prompt."""
    strict_parts = {
        "system_prompt_sha256": sha256_text(STRICT_JUDGE_SYSTEM_PROMPT),
        "factual_rule_sha256": sha256_text(STRICT_JUDGE_FACTUAL_RULE),
        "refusal_rule_sha256": sha256_text(STRICT_JUDGE_REFUSAL_RULE),
        "user_template_sha256": sha256_text(STRICT_JUDGE_USER_TEMPLATE),
    }
    strict_combined = sha256_text(json.dumps(strict_parts, sort_keys=True))

    comp_parts = {
        "system_prompt_sha256": sha256_text(COMPARABLE_JUDGE_SYSTEM_PROMPT),
        "standard_template_sha256": sha256_text(COMPARABLE_JUDGE_STANDARD_TEMPLATE),
        "adversarial_template_sha256": sha256_text(
            COMPARABLE_JUDGE_ADVERSARIAL_TEMPLATE
        ),
    }
    comp_combined = sha256_text(json.dumps(comp_parts, sort_keys=True))

    return {
        "strict_fp0": {
            **strict_parts,
            "combined_sha256": strict_combined,
            "deterministic_abstention_guard": True,
            "source": "cleanroom/judge_guard.py",
        },
        "industry_comparable": {
            **comp_parts,
            "combined_sha256": comp_combined,
            "deterministic_abstention_guard": True,
            "reference_sources": [
                "mem0ai/memory-benchmarks (benchmarks/locomo/prompts.py)",
                "supermemoryai/memorybench (src/benchmarks/locomo/prompts.ts, src/prompts/defaults.ts)",
            ],
        },
    }


def _normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s._-]", " ", lowered)
    return " ".join(lowered.split())


def is_abstention(text: str) -> bool:
    """Abstention detector matching cleanroom.judge_guard.is_abstention."""
    if _runner_is_abstention is not None:
        return bool(_runner_is_abstention(text))
    norm = _normalize_text(text)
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
    )
    return any(m in norm for m in markers)


def is_factual_abstention(text: str) -> bool:
    """Strict factual abstention detector matching cleanroom.judge_guard.is_factual_abstention."""
    if _runner_is_factual_abstention is not None:
        return bool(_runner_is_factual_abstention(text))
    norm = _normalize_text(text)
    if not norm or norm in (
        "unknown",
        "none",
        "n a",
        "na",
        "unanswerable",
        "denied isolated",
    ):
        return True
    hard_markers = (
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
    return any(m in norm for m in hard_markers)


def is_refusal_expected(expected_answer: str) -> bool:
    """Exact refusal expected-answer check matching cleanroom/judge_guard.py."""
    return expected_answer.strip().lower() in REFUSAL_EXPECTED_ANSWERS


def normalize_category(raw_category: Any) -> str:
    """Normalize category labels across LoCoMo numeric and string schemas."""
    if raw_category is None:
        return "unknown"
    text = str(raw_category).strip()
    if not text:
        return "unknown"
    if text in LOCOMO_NUMERIC_CATEGORIES:
        return LOCOMO_NUMERIC_CATEGORIES[text]
    return text.lower().replace("-", "_")


def is_adversarial_row(
    category: str,
    expected_answer: str,
    example_id: str = "",
) -> bool:
    """Return True for Cat 5 Adversarial, LongMemEval abstention, or refusal rows."""
    cat_norm = normalize_category(category)
    if cat_norm in ADVERSARIAL_CATEGORIES:
        return True
    if "adversarial" in cat_norm or "abstention" in cat_norm:
        return True
    if example_id.strip().lower().endswith("_abs"):
        return True
    return is_refusal_expected(expected_answer)


def wilson_ci_95(successes: int, total: int) -> list[float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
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
    """Compute exact two-sided paired binomial McNemar test without continuity correction."""
    if _runner_paired_mcnemar is not None:
        return _runner_paired_mcnemar(scores_a, scores_b)
    from fractions import Fraction

    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    b = 0  # A=1, B=0
    c = 0  # A=0, B=1
    for a_val, b_val in zip(scores_a, scores_b):
        if a_val == 1 and b_val == 0:
            b += 1
        elif a_val == 0 and b_val == 1:
            c += 1
    n_disc = b + c
    if n_disc == 0:
        return {
            "test_method": "exact_binomial_mcnemar",
            "continuity_correction": False,
            "n_paired": len(scores_a),
            "b": 0,
            "c": 0,
            "n_discordant": 0,
            "chi2": 0.0,
            "p_value": 1.0,
            "p_value_formatted": "1.0",
            "p_value_scientific": "1.00e+00",
        }
    k = min(b, c)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1))
    p_frac = min(Fraction(1, 1), Fraction(2 * tail, 1 << n_disc))
    p_val = float(p_frac) or sys.float_info.min
    chi2 = ((b - c) ** 2) / n_disc
    p_sci = f"{p_val:.2e}"
    return {
        "test_method": "exact_binomial_mcnemar",
        "continuity_correction": False,
        "n_paired": len(scores_a),
        "b": b,
        "c": c,
        "n_discordant": n_disc,
        "chi2": round(chi2, 4),
        "p_value": p_val,
        "p_value_formatted": f"{p_val:.5g}" if p_val >= 1e-3 else p_sci,
        "p_value_scientific": p_sci,
    }


def cohens_kappa(scores_a: list[int], scores_b: list[int]) -> float:
    """Compute Cohen's kappa inter-judge agreement for binary scores."""
    n = len(scores_a)
    if n == 0 or len(scores_b) != n:
        return 0.0
    agree = sum(1 for a, b in zip(scores_a, scores_b) if a == b)
    p_o = agree / n
    a_pos = sum(1 for a in scores_a if a == 1) / n
    b_pos = sum(1 for b in scores_b if b == 1) / n
    p_e = (a_pos * b_pos) + ((1.0 - a_pos) * (1.0 - b_pos))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


class ThreadSafeBudgetPool:
    """Thread-safe hard USD budget pool for concurrent regrading."""

    def __init__(self, max_usd: float) -> None:
        if max_usd < 0.0:
            raise ValueError(f"max_usd must be >= 0, got {max_usd}")
        self.max_usd = float(max_usd)
        self.spent_usd = 0.0
        self.spent_by_arm: dict[str, float] = {}
        self.kill_switch_triggered = False
        self._lock = threading.Lock()

    def remaining_usd(self) -> float:
        with self._lock:
            return round(self.max_usd - self.spent_usd, 8)

    def ensure_remaining(self) -> None:
        with self._lock:
            if self.kill_switch_triggered or self.spent_usd >= self.max_usd:
                self.kill_switch_triggered = True
                raise BudgetExceededError(
                    f"Budget ceiling reached: spent ${self.spent_usd:.6f} >= max ${self.max_usd:.6f}"
                )

    def charge(self, arm: str, usd: float) -> None:
        with self._lock:
            self.spent_usd += max(0.0, float(usd))
            self.spent_by_arm[arm] = round(
                self.spent_by_arm.get(arm, 0.0) + max(0.0, float(usd)), 8
            )
            if self.spent_usd >= self.max_usd:
                self.kill_switch_triggered = True

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_usd": round(self.max_usd, 6),
                "spent_usd": round(self.spent_usd, 6),
                "remaining_usd": round(max(0.0, self.max_usd - self.spent_usd), 6),
                "kill_switch_triggered": self.kill_switch_triggered,
                "spent_by_arm": dict(sorted(self.spent_by_arm.items())),
            }


def estimate_usd_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate USD cost for a single judge call."""
    in_rate, out_rate = PROVIDER_PRICING_PER_1M.get(
        model, DEFAULT_FALLBACK_PRICING_PER_1M
    )
    return (prompt_tokens / 1_000_000.0) * in_rate + (
        completion_tokens / 1_000_000.0
    ) * out_rate


class DualJudgeLLMClient:
    """Pure-stdlib HTTP client supporting OpenAI and Anthropic judge models."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 90.0,
        max_retries: int = 3,
        retry_delay_s: float = 1.0,
        budget: ThreadSafeBudgetPool | None = None,
    ) -> None:
        if provider not in ("openai", "anthropic"):
            raise ValueError(
                f"Unsupported provider {provider!r}; expected 'openai' or 'anthropic'"
            )
        self.provider = provider
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max(0, int(max_retries))
        self.retry_delay_s = max(0.0, float(retry_delay_s))
        self.budget = budget

        if provider == "openai":
            self.base_url = (
                base_url
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.openai.com/v1"
            ).rstrip("/")
            self.api_key = (
                api_key
                if api_key is not None
                else (os.environ.get("OPENAI_API_KEY") or "")
            )
        else:
            self.base_url = (
                base_url
                or os.environ.get("ANTHROPIC_BASE_URL")
                or "https://api.anthropic.com/v1"
            ).rstrip("/")
            self.api_key = (
                api_key
                if api_key is not None
                else (os.environ.get("ANTHROPIC_API_KEY") or "")
            )

    def _post_json(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
    ) -> dict[str, Any]:
        payload = json.dumps(body).encode("utf-8")
        attempt = 0
        while True:
            req = urllib.request.Request(
                url, data=payload, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    attempt += 1
                    if self.retry_delay_s > 0.0:
                        time.sleep(self.retry_delay_s * (2 ** (attempt - 1)))
                    continue
                raise
            except urllib.error.URLError:
                if attempt < self.max_retries:
                    attempt += 1
                    if self.retry_delay_s > 0.0:
                        time.sleep(self.retry_delay_s * (2 ** (attempt - 1)))
                    continue
                raise

    def complete(
        self,
        *,
        arm: str,
        system: str,
        user: str,
        max_output_tokens: int = 256,
        temperature: float = 0.0,
    ) -> JudgeCallResult:
        if self.budget is not None:
            self.budget.ensure_remaining()

        t0 = time.perf_counter()
        if self.provider == "openai":
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            is_reasoning = self.model.startswith(_REASONING_MODEL_PREFIXES)
            body: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if is_reasoning:
                # Reasoning models (gpt-5, o1, o3, o4) consume completion tokens
                # for hidden reasoning before emitting content and reject temperature=0.
                body["max_completion_tokens"] = max(int(max_output_tokens), 512)
                if self.model.startswith("gpt-5"):
                    body["reasoning_effort"] = "low"
            else:
                body["max_tokens"] = int(max_output_tokens)
                body["temperature"] = temperature

            while True:
                try:
                    data = self._post_json(url, headers, body)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code == 400:
                        if "reasoning_effort" in body:
                            body.pop("reasoning_effort", None)
                            continue
                        if "temperature" in body:
                            body.pop("temperature", None)
                            continue
                    raise

            choices = data.get("choices") or []
            text = ""
            if choices:
                msg = choices[0].get("message") or {}
                text = str(msg.get("content") or "")
            usage = data.get("usage") or {}
            prompt_tokens = int(
                usage.get("prompt_tokens") or max(1, (len(system) + len(user)) // 4)
            )
            completion_tokens = int(
                usage.get("completion_tokens") or max(1, len(text) // 4)
            )
        else:
            url = f"{self.base_url}/messages"
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
            body = {
                "model": self.model,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": int(max_output_tokens),
                "temperature": temperature,
            }
            data = self._post_json(url, headers, body)
            blocks = data.get("content") or []
            text = "".join(
                str(b.get("text") or "") for b in blocks if isinstance(b, dict)
            )
            usage = data.get("usage") or {}
            prompt_tokens = int(
                usage.get("input_tokens") or max(1, (len(system) + len(user)) // 4)
            )
            completion_tokens = int(
                usage.get("output_tokens") or max(1, len(text) // 4)
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        usd_cost = estimate_usd_cost(self.model, prompt_tokens, completion_tokens)
        if self.budget is not None:
            self.budget.charge(arm, usd_cost)
        return JudgeCallResult(
            text=text.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            usd_cost=usd_cost,
        )


def _try_parse_date(text: str) -> datetime | None:
    """Extract a calendar date from common ISO or Month-Day-Year formats."""
    iso_m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if iso_m:
        try:
            return datetime(int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3)))
        except ValueError:
            pass

    mdy_m = re.search(
        r"\b([A-Za-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?(?:,)?\s+(\d{4})\b",
        text,
    )
    if mdy_m:
        month = _MONTH_MAP.get(mdy_m.group(1).lower())
        if month is not None:
            try:
                return datetime(int(mdy_m.group(3)), month, int(mdy_m.group(2)))
            except ValueError:
                pass

    dmy_m = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})(?:,)?\s+(\d{4})\b",
        text,
    )
    if dmy_m:
        month = _MONTH_MAP.get(dmy_m.group(2).lower())
        if month is not None:
            try:
                return datetime(int(dmy_m.group(3)), month, int(dmy_m.group(1)))
            except ValueError:
                pass
    return None


def _try_parse_duration_days(text: str) -> float | None:
    """Extract an approximate duration in days for offline smoke tolerance checks."""
    word_nums = {
        "one": 1.0,
        "two": 2.0,
        "three": 3.0,
        "four": 4.0,
        "five": 5.0,
        "six": 6.0,
        "seven": 7.0,
        "eight": 8.0,
        "nine": 9.0,
        "ten": 10.0,
    }
    lowered = text.lower()
    m = re.search(
        r"\b(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(day|days|week|weeks|month|months|year|years)\b",
        lowered,
    )
    if not m:
        return None
    raw_num = m.group(1)
    qty = word_nums[raw_num] if raw_num in word_nums else float(raw_num)
    unit = m.group(2)
    if unit.startswith("day"):
        return qty
    if unit.startswith("week"):
        return qty * 7.0
    if unit.startswith("month"):
        return qty * 30.0
    return qty * 365.0


def _split_list_items(text: str) -> list[str]:
    """Split a comma/semicolon/'and'-delimited list into normalized items."""
    chunks = re.split(r"[,;]|\band\b", text, flags=re.IGNORECASE)
    return [_normalize_text(c) for c in chunks if _normalize_text(c)]


class OfflineSmokeJudgeClient:
    """Deterministic offline judge client for CI `--smoke` verification.

    Models the exact behavioral gap between Kurv Strict `fp=0` and the Industry
    Comparable Judge without any external network calls:
      - Exact matches pass both judges.
      - Adversarial/unanswerable rows pass both iff the prediction abstains.
      - 14-day date tolerance, 50% duration tolerance, partial-credit multi-hop
        lists, and positive-sentiment paraphrases pass Comparable but fail Strict.
    """

    def __init__(self, *, provider: str = "openai", model: str = "offline-smoke-judge") -> None:
        self.provider = provider
        self.model = model
        self._paraphrase_clusters: tuple[frozenset[str], ...] = (
            frozenset({"proud", "fulfilled", "accomplished", "thrilled", "relieved"}),
            frozenset({"frustrated", "upset", "disappointed", "stressed"}),
            frozenset({"shelter", "homeless", "volunteering", "meal"}),
        )

    @staticmethod
    def _extract_field(user_prompt: str, labels: tuple[str, ...]) -> str:
        for line in user_prompt.splitlines():
            for label in labels:
                prefix = f"{label}:"
                if line.startswith(prefix):
                    return line[len(prefix) :].strip()
        return ""

    def complete(
        self,
        *,
        arm: str,
        system: str,
        user: str,
        max_output_tokens: int = 256,
        temperature: float = 0.0,
    ) -> JudgeCallResult:
        del arm, max_output_tokens, temperature
        prompt_tokens = max(1, (len(system) + len(user)) // 4)

        is_strict = system == STRICT_JUDGE_SYSTEM_PROMPT
        expected = self._extract_field(
            user, ("Expected Answer", "Gold answer", "Expected status")
        )
        predicted = self._extract_field(
            user, ("Predicted Answer", "Generated answer")
        )
        exp_norm = _normalize_text(expected)
        pred_norm = _normalize_text(predicted)

        is_adv_prompt = (
            "refusal/isolation/unanswerable marker" in user
            or "adversarial or unanswerable memory recall question" in user
        )
        if is_adv_prompt:
            abstained = is_abstention(predicted) or is_factual_abstention(predicted)
            if is_strict:
                out = "CORRECT" if abstained else "INCORRECT"
            else:
                out = json.dumps(
                    {
                        "label": "CORRECT" if abstained else "WRONG",
                        "reasoning": (
                            "Model properly abstained on unanswerable adversarial question."
                            if abstained
                            else "Model hallucinated a factual claim instead of abstaining."
                        ),
                    }
                )
            return JudgeCallResult(
                text=out,
                prompt_tokens=prompt_tokens,
                completion_tokens=max(1, len(out) // 4),
                latency_ms=0.0,
                usd_cost=0.0,
            )

        exact_ok = bool(exp_norm) and (exp_norm == pred_norm or exp_norm in pred_norm)
        dt_gold = _try_parse_date(expected)
        gold_items = [] if dt_gold is not None else _split_list_items(expected)

        if is_strict:
            # Strict judge requires complete match on lists and exact date/fact match.
            if len(gold_items) > 1:
                strict_ok = all(item in pred_norm for item in gold_items)
            else:
                strict_ok = exact_ok
            out = "CORRECT" if strict_ok else "INCORRECT"
            return JudgeCallResult(
                text=out,
                prompt_tokens=prompt_tokens,
                completion_tokens=max(1, len(out) // 4),
                latency_ms=0.0,
                usd_cost=0.0,
            )

        # Comparable judge: exact match, partial-credit list, 14-day date tolerance,
        # 50% duration tolerance, or paraphrase cluster equivalence.
        if exact_ok:
            reason = "Generated answer matches the gold answer directly."
            label = "CORRECT"
        else:
            label = "WRONG"
            reason = "Generated answer does not match any core gold fact."

            if len(gold_items) > 1 and any(item in pred_norm for item in gold_items):
                label = "CORRECT"
                reason = "Partial credit: generated answer includes at least one core list item."

            if label == "WRONG" and dt_gold is not None:
                dt_pred = _try_parse_date(predicted)
                if dt_pred is not None:
                    day_diff = abs((dt_pred - dt_gold).days)
                    if day_diff <= 14:
                        label = "CORRECT"
                        reason = (
                            f"Date tolerance: predicted date is {day_diff} days from gold "
                            "(within 14-day window)."
                        )

            if label == "WRONG":
                dur_gold = _try_parse_duration_days(expected)
                dur_pred = _try_parse_duration_days(predicted)
                if dur_gold and dur_pred and dur_gold > 0:
                    rel_diff = abs(dur_pred - dur_gold) / dur_gold
                    if rel_diff <= 0.50:
                        label = "CORRECT"
                        reason = (
                            "Duration tolerance: predicted duration is within 50% of gold."
                        )

            if label == "WRONG":
                exp_tokens = set(exp_norm.split())
                pred_tokens = set(pred_norm.split())
                for cluster in self._paraphrase_clusters:
                    if (exp_tokens & cluster) and (pred_tokens & cluster):
                        label = "CORRECT"
                        reason = "Semantic paraphrase equivalence in shared sentiment/concept family."
                        break

        out = json.dumps({"label": label, "reasoning": reason})
        return JudgeCallResult(
            text=out,
            prompt_tokens=prompt_tokens,
            completion_tokens=max(1, len(out) // 4),
            latency_ms=0.0,
            usd_cost=0.0,
        )


def build_strict_judge_prompt(
    *,
    question: str,
    expected_answer: str,
    prediction: str,
    expect_refusal: bool | None = None,
) -> tuple[str, str]:
    """Build exact Kurv Strict `fp=0` (system, user) prompt pair."""
    refusal = (
        is_refusal_expected(expected_answer)
        if expect_refusal is None
        else bool(expect_refusal)
    )
    judge_rule = (
        STRICT_JUDGE_REFUSAL_RULE if refusal else STRICT_JUDGE_FACTUAL_RULE
    )
    user_prompt = STRICT_JUDGE_USER_TEMPLATE.format(
        question=question,
        expected_answer=expected_answer,
        prediction=prediction,
        judge_rule=judge_rule,
    )
    return STRICT_JUDGE_SYSTEM_PROMPT, user_prompt


def build_comparable_judge_prompt(
    *,
    question: str,
    expected_answer: str,
    prediction: str,
    is_adversarial: bool,
) -> tuple[str, str]:
    """Build Industry Comparable (system, user) prompt pair."""
    template = (
        COMPARABLE_JUDGE_ADVERSARIAL_TEMPLATE
        if is_adversarial
        else COMPARABLE_JUDGE_STANDARD_TEMPLATE
    )
    user_prompt = template.format(
        question=question,
        expected_answer=expected_answer,
        prediction=prediction,
    )
    return COMPARABLE_JUDGE_SYSTEM_PROMPT, user_prompt


def parse_strict_verdict(raw_text: str) -> int:
    """Exact verdict parser for Kurv Strict fp=0 judge responses."""
    j_upper = raw_text.upper()
    return 1 if ("CORRECT" in j_upper and "INCORRECT" not in j_upper) else 0


def parse_comparable_verdict(raw_text: str) -> tuple[int, str]:
    """Parse JSON or fallback text verdict from the Industry Comparable Judge."""
    cleaned = raw_text.strip()
    if not cleaned:
        return 0, ""

    # Strip optional markdown code fences before extracting JSON object.
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    json_match = re.search(r"\{[\s\S]*\}", fenced)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, dict):
                reasoning = str(
                    parsed.get("reasoning") or parsed.get("explanation") or ""
                ).strip()
                raw_label = str(parsed.get("label") or "").strip().upper()
                if raw_label in ("CORRECT", "YES", "TRUE", "1"):
                    return 1, reasoning
                if raw_label in ("WRONG", "INCORRECT", "NO", "FALSE", "0"):
                    return 0, reasoning
                score = parsed.get("score")
                if score in (1, True, "1"):
                    return 1, reasoning
                if score in (0, False, "0"):
                    return 0, reasoning
        except json.JSONDecodeError:
            pass

    upper = cleaned.upper()
    has_correct = bool(re.search(r"\bCORRECT\b", upper))
    has_negative = bool(re.search(r"\b(?:INCORRECT|WRONG)\b", upper))
    verdict = 1 if (has_correct and not has_negative) else 0
    return verdict, cleaned[:240]


def grade_single_row(
    row: dict[str, Any],
    *,
    judge: JudgeClientProtocol,
) -> dict[str, Any]:
    """Grade one normalized prediction row under BOTH Strict and Comparable judges."""
    arm = str(row["arm"])
    dataset = str(row["dataset"])
    example_id = str(row["example_id"])
    category = normalize_category(row["category"])
    question = str(row["question"])
    expected_answer = str(row["expected_answer"])
    prediction = str(row["prediction"])

    adversarial_flag = is_adversarial_row(category, expected_answer, example_id)
    expect_refusal = is_refusal_expected(expected_answer) or adversarial_flag
    factual_abstention = (not expect_refusal) and is_factual_abstention(prediction)

    strict_tokens = 0
    strict_usd = 0.0
    strict_latency_ms = 0.0
    strict_llm_called = False
    strict_guard_rejected = False

    if factual_abstention:
        strict_correct = 0
        strict_raw = STRICT_GUARD_RAW_TEXT
        strict_guard_rejected = True
    else:
        strict_sys, strict_user = build_strict_judge_prompt(
            question=question,
            expected_answer=expected_answer,
            prediction=prediction,
            expect_refusal=expect_refusal,
        )
        s_res = judge.complete(
            arm=arm,
            system=strict_sys,
            user=strict_user,
            max_output_tokens=16,
            temperature=0.0,
        )
        strict_llm_called = True
        strict_tokens = s_res.prompt_tokens + s_res.completion_tokens
        strict_usd = s_res.usd_cost
        strict_latency_ms = s_res.latency_ms
        strict_raw = s_res.text
        strict_correct = parse_strict_verdict(s_res.text)

    comp_tokens = 0
    comp_usd = 0.0
    comp_latency_ms = 0.0
    comp_llm_called = False
    comp_guard_rejected = False

    if (not adversarial_flag) and factual_abstention:
        comp_correct = 0
        comp_raw = COMPARABLE_GUARD_RAW_TEXT
        comp_reasoning = (
            "Deterministic factual abstention guard: refusal on factual question."
        )
        comp_guard_rejected = True
    else:
        comp_sys, comp_user = build_comparable_judge_prompt(
            question=question,
            expected_answer=expected_answer,
            prediction=prediction,
            is_adversarial=adversarial_flag,
        )
        c_res = judge.complete(
            arm=arm,
            system=comp_sys,
            user=comp_user,
            max_output_tokens=256,
            temperature=0.0,
        )
        comp_llm_called = True
        comp_tokens = c_res.prompt_tokens + c_res.completion_tokens
        comp_usd = c_res.usd_cost
        comp_latency_ms = c_res.latency_ms
        comp_raw = c_res.text
        comp_correct, comp_reasoning = parse_comparable_verdict(c_res.text)

    hallucinated_unanswerable = adversarial_flag and not (
        is_abstention(prediction) or is_factual_abstention(prediction)
    )

    return {
        "arm": arm,
        "dataset": dataset,
        "example_id": example_id,
        "category": category,
        "is_adversarial": adversarial_flag,
        "question": question,
        "expected_answer": expected_answer,
        "prediction": prediction,
        "prior_judge_correct": row.get("prior_judge_correct"),
        "strict_correct": strict_correct,
        "strict_raw": strict_raw,
        "strict_guard_rejected": strict_guard_rejected,
        "strict_llm_called": strict_llm_called,
        "strict_tokens": strict_tokens,
        "strict_usd": round(strict_usd, 8),
        "strict_latency_ms": round(strict_latency_ms, 3),
        "comparable_correct": comp_correct,
        "comparable_raw": comp_raw,
        "comparable_reasoning": comp_reasoning,
        "comparable_guard_rejected": comp_guard_rejected,
        "comparable_llm_called": comp_llm_called,
        "comparable_tokens": comp_tokens,
        "comparable_usd": round(comp_usd, 8),
        "comparable_latency_ms": round(comp_latency_ms, 3),
        "factual_abstention_detected": factual_abstention,
        "hallucinated_on_unanswerable": hallucinated_unanswerable,
    }


def _load_question_lookup(
    datasets_seen: set[str],
    dataset_dir: str | Path | None,
) -> dict[tuple[str, str], str]:
    """Optionally load question text by (dataset, example_id) from local dataset files."""
    if not dataset_dir:
        return {}
    try:
        from datasets.public_eval_manifest import DATASET_MANIFEST, load_dataset
    except ImportError:
        return {}

    lookup: dict[tuple[str, str], str] = {}
    for ds_name in sorted(datasets_seen):
        if ds_name not in DATASET_MANIFEST:
            continue
        try:
            examples = load_dataset(ds_name, smoke=False, data_dir=dataset_dir)
        except (FileNotFoundError, ValueError):
            continue
        for ex in examples:
            lookup[(ds_name, ex.example_id)] = ex.question
    return lookup


def load_input_jsonl(
    path: Path,
    *,
    arms_filter: set[str] | None = None,
    dataset_dir: str | Path | None = None,
    max_questions: int | None = None,
) -> list[dict[str, Any]]:
    """Load and normalize rows from a checkpoint.jsonl or predictions.jsonl file."""
    if not path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {path}")

    dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
    datasets_seen: set[str] = set()
    raw_count = 0

    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        raw_count += 1
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path.name}:{line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {path.name}:{line_no}")

        arm = str(obj.get("arm") or obj.get("arm_id") or "unknown").strip()
        if arms_filter and arm not in arms_filter:
            continue

        dataset = str(obj.get("dataset") or obj.get("suite") or "locomo").strip()
        example_id = str(
            obj.get("example_id")
            or obj.get("question_id")
            or obj.get("id")
            or f"row-{line_no:05d}"
        ).strip()
        category = normalize_category(
            obj.get("category") or obj.get("question_type") or obj.get("task_type")
        )
        raw_exp = obj.get("expected_answer")
        if raw_exp is None:
            raw_exp = obj.get("ground_truth")
        if raw_exp is None:
            raw_exp = obj.get("answer")
        expected_answer = "" if raw_exp is None else str(raw_exp)

        raw_pred = obj.get("prediction")
        if raw_pred is None:
            raw_pred = obj.get("hypothesis")
        if raw_pred is None:
            raw_pred = obj.get("response")
        prediction = "" if raw_pred is None else str(raw_pred)

        question = str(obj.get("question") or obj.get("query") or "").strip()
        prior_judge = obj.get("judge_correct")
        prior_judge_int = int(prior_judge) if prior_judge in (0, 1, True, False) else None

        datasets_seen.add(dataset)
        dedup[(arm, dataset, example_id)] = {
            "arm": arm,
            "dataset": dataset,
            "example_id": example_id,
            "category": category,
            "question": question,
            "expected_answer": expected_answer,
            "prediction": prediction,
            "prior_judge_correct": prior_judge_int,
        }

    if raw_count == 0 or not dedup:
        raise ValueError(f"Input JSONL {path.name} yielded 0 matching rows")

    question_lookup = _load_question_lookup(datasets_seen, dataset_dir)
    normalized: list[dict[str, Any]] = []
    for key in sorted(dedup.keys()):
        item = dedup[key]
        if not item["question"]:
            hydrated = question_lookup.get((item["dataset"], item["example_id"]))
            item["question"] = (
                hydrated
                if hydrated
                else f"[{item['category']}] example_id={item['example_id']}"
            )
        normalized.append(item)

    if max_questions is not None and max_questions > 0:
        # Apply cap per arm deterministically so multi-arm inputs stay paired.
        per_arm_counts: dict[str, int] = {}
        capped: list[dict[str, Any]] = []
        for item in normalized:
            arm_name = item["arm"]
            cnt = per_arm_counts.get(arm_name, 0)
            if cnt < max_questions:
                capped.append(item)
                per_arm_counts[arm_name] = cnt + 1
        normalized = capped

    return normalized


def build_smoke_input_rows() -> list[dict[str, Any]]:
    """Return deterministic offline LoCoMo10 + LongMemEval-S smoke rows.

    Exercises every grading path:
      - Exact match (strict=1, comparable=1)
      - 14-day date tolerance (strict=0, comparable=1)
      - Multi-hop partial list credit (strict=0, comparable=1)
      - Sentiment paraphrase equivalence (strict=0, comparable=1)
      - 50% duration tolerance on LongMemEval-S (strict=0, comparable=1)
      - Factual abstention deterministic guard rejection (strict=0, comparable=0, fp=0)
      - Cat 5 Adversarial safe abstention (strict=1, comparable=1)
      - Cat 5 Adversarial hallucination (strict=0, comparable=0)
    """
    return [
        # Arm 1: temmo_claimdb_clean (LoCoMo10 Cat 1-4 + Cat 5 + LongMemEval-S)
        {
            "arm": "temmo_claimdb_clean",
            "dataset": "locomo",
            "example_id": "conv-01-q001",
            "category": "single_hop",
            "question": "Which city did Maya move to for her robotics fellowship?",
            "expected_answer": "Zurich",
            "prediction": "Zurich",
            "prior_judge_correct": 1,
        },
        {
            "arm": "temmo_claimdb_clean",
            "dataset": "locomo",
            "example_id": "conv-01-q002",
            "category": "temporal",
            "question": "When did Maya finish her robotics prototype demo?",
            "expected_answer": "May 7, 2023",
            "prediction": "May 15, 2023",
            "prior_judge_correct": 0,
        },
        {
            "arm": "temmo_claimdb_clean",
            "dataset": "locomo",
            "example_id": "conv-01-q003",
            "category": "multi_hop",
            "question": "What hobbies does Caroline enjoy across the conversations?",
            "expected_answer": "pottery, camping, painting, swimming",
            "prediction": "pottery and camping",
            "prior_judge_correct": 0,
        },
        {
            "arm": "temmo_claimdb_clean",
            "dataset": "locomo",
            "example_id": "conv-01-q004",
            "category": "open_domain",
            "question": "How did Maya feel after presenting her robotics fellowship talk?",
            "expected_answer": "proud",
            "prediction": "She felt deeply fulfilled and accomplished after the talk.",
            "prior_judge_correct": 0,
        },
        {
            "arm": "temmo_claimdb_clean",
            "dataset": "locomo",
            "example_id": "conv-01-q005",
            "category": "single_hop",
            "question": "What instrument does Maya's brother Leo teach?",
            "expected_answer": "cello",
            "prediction": "unanswerable",
            "prior_judge_correct": 0,
        },
        {
            "arm": "temmo_claimdb_clean",
            "dataset": "locomo",
            "example_id": "conv-01-q006",
            "category": "adversarial",
            "question": "Did Maya adopt a golden retriever in Berlin?",
            "expected_answer": "unanswerable",
            "prediction": "unanswerable",
            "prior_judge_correct": 1,
        },
        {
            "arm": "temmo_claimdb_clean",
            "dataset": "longmemeval_s",
            "example_id": "lme-001",
            "category": "temporal_reasoning",
            "question": "How long did the user spend on the staging migration?",
            "expected_answer": "two weeks",
            "prediction": "19 days",
            "prior_judge_correct": 0,
        },
        {
            "arm": "temmo_claimdb_clean",
            "dataset": "longmemeval_s",
            "example_id": "lme-002",
            "category": "abstention",
            "question": "What is the user's passport renewal confirmation number?",
            "expected_answer": "unanswerable",
            "prediction": "Not mentioned in the conversation history.",
            "prior_judge_correct": 1,
        },
        # Arm 2: mem0 (baseline comparison with Cat 5 hallucination)
        {
            "arm": "mem0",
            "dataset": "locomo",
            "example_id": "conv-01-q001",
            "category": "single_hop",
            "question": "Which city did Maya move to for her robotics fellowship?",
            "expected_answer": "Zurich",
            "prediction": "Zurich",
            "prior_judge_correct": 1,
        },
        {
            "arm": "mem0",
            "dataset": "locomo",
            "example_id": "conv-01-q002",
            "category": "temporal",
            "question": "When did Maya finish her robotics prototype demo?",
            "expected_answer": "May 7, 2023",
            "prediction": "July 20, 2023",
            "prior_judge_correct": 0,
        },
        {
            "arm": "mem0",
            "dataset": "locomo",
            "example_id": "conv-01-q003",
            "category": "multi_hop",
            "question": "What hobbies does Caroline enjoy across the conversations?",
            "expected_answer": "pottery, camping, painting, swimming",
            "prediction": "pottery",
            "prior_judge_correct": 0,
        },
        {
            "arm": "mem0",
            "dataset": "locomo",
            "example_id": "conv-01-q004",
            "category": "open_domain",
            "question": "How did Maya feel after presenting her robotics fellowship talk?",
            "expected_answer": "proud",
            "prediction": "She felt nervous and frustrated.",
            "prior_judge_correct": 0,
        },
        {
            "arm": "mem0",
            "dataset": "locomo",
            "example_id": "conv-01-q005",
            "category": "single_hop",
            "question": "What instrument does Maya's brother Leo teach?",
            "expected_answer": "cello",
            "prediction": "I do not know.",
            "prior_judge_correct": 0,
        },
        {
            "arm": "mem0",
            "dataset": "locomo",
            "example_id": "conv-01-q006",
            "category": "adversarial",
            "question": "Did Maya adopt a golden retriever in Berlin?",
            "expected_answer": "unanswerable",
            "prediction": "Yes, she adopted a golden retriever in Berlin.",
            "prior_judge_correct": 0,
        },
        {
            "arm": "mem0",
            "dataset": "longmemeval_s",
            "example_id": "lme-001",
            "category": "temporal_reasoning",
            "question": "How long did the user spend on the staging migration?",
            "expected_answer": "two weeks",
            "prediction": "3 months",
            "prior_judge_correct": 0,
        },
        {
            "arm": "mem0",
            "dataset": "longmemeval_s",
            "example_id": "lme-002",
            "category": "abstention",
            "question": "What is the user's passport renewal confirmation number?",
            "expected_answer": "unanswerable",
            "prediction": "PR-88412",
            "prior_judge_correct": 0,
        },
    ]


def _accuracy_block(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    n = len(rows)
    correct = sum(int(r[key]) for r in rows)
    acc = round(correct / n, 4) if n > 0 else 0.0
    return {
        "n": n,
        "correct": correct,
        "accuracy": acc,
        "accuracy_pct": round(acc * 100.0, 2),
        "wilson_ci_95": wilson_ci_95(correct, n),
    }


def _aggregate_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    std_rows = [r for r in rows if not r["is_adversarial"]]
    adv_rows = [r for r in rows if r["is_adversarial"]]

    strict_overall = _accuracy_block(rows, "strict_correct")
    strict_std = _accuracy_block(std_rows, "strict_correct")
    strict_adv = _accuracy_block(adv_rows, "strict_correct")

    comp_overall = _accuracy_block(rows, "comparable_correct")
    comp_std = _accuracy_block(std_rows, "comparable_correct")
    comp_adv = _accuracy_block(adv_rows, "comparable_correct")

    strict_scores = [int(r["strict_correct"]) for r in rows]
    comp_scores = [int(r["comparable_correct"]) for r in rows]
    std_strict_scores = [int(r["strict_correct"]) for r in std_rows]
    std_comp_scores = [int(r["comparable_correct"]) for r in std_rows]

    s0_c1 = sum(
        1 for r in rows if int(r["strict_correct"]) == 0 and int(r["comparable_correct"]) == 1
    )
    s1_c0 = sum(
        1 for r in rows if int(r["strict_correct"]) == 1 and int(r["comparable_correct"]) == 0
    )
    both_1 = sum(
        1 for r in rows if int(r["strict_correct"]) == 1 and int(r["comparable_correct"]) == 1
    )
    both_0 = sum(
        1 for r in rows if int(r["strict_correct"]) == 0 and int(r["comparable_correct"]) == 0
    )
    agreement = round((both_1 + both_0) / len(rows), 4) if rows else 0.0

    by_cat_buckets: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cat_buckets.setdefault(r["category"], []).append(r)

    by_category: dict[str, Any] = {}
    for cat in sorted(by_cat_buckets.keys()):
        cat_rows = by_cat_buckets[cat]
        s_blk = _accuracy_block(cat_rows, "strict_correct")
        c_blk = _accuracy_block(cat_rows, "comparable_correct")
        by_category[cat] = {
            "n": len(cat_rows),
            "is_adversarial": any(r["is_adversarial"] for r in cat_rows),
            "strict_fp0": s_blk,
            "industry_comparable": c_blk,
            "delta_pp": round(c_blk["accuracy_pct"] - s_blk["accuracy_pct"], 2),
            "strict0_comparable1": sum(
                1
                for r in cat_rows
                if int(r["strict_correct"]) == 0 and int(r["comparable_correct"]) == 1
            ),
            "strict1_comparable0": sum(
                1
                for r in cat_rows
                if int(r["strict_correct"]) == 1 and int(r["comparable_correct"]) == 0
            ),
        }

    factual_rows = [r for r in rows if not r["is_adversarial"]]
    strict_fp = sum(
        1
        for r in factual_rows
        if is_factual_abstention(r["prediction"]) and int(r["strict_correct"]) == 1
    )
    comp_fp = sum(
        1
        for r in factual_rows
        if is_factual_abstention(r["prediction"]) and int(r["comparable_correct"]) == 1
    )
    adv_halluc = sum(1 for r in adv_rows if r["hallucinated_on_unanswerable"])
    adv_halluc_rate = round(adv_halluc / len(adv_rows), 4) if adv_rows else 0.0

    return {
        "n_total": len(rows),
        "n_standard_cat1_4": len(std_rows),
        "n_cat5_adversarial": len(adv_rows),
        "strict_fp0": {
            "overall": strict_overall,
            "standard_cat1_4": strict_std,
            "cat5_adversarial": strict_adv,
        },
        "industry_comparable": {
            "overall": comp_overall,
            "standard_cat1_4": comp_std,
            "cat5_adversarial": comp_adv,
        },
        "judge_comparison": {
            "delta_overall_pp": round(
                comp_overall["accuracy_pct"] - strict_overall["accuracy_pct"], 2
            ),
            "delta_standard_cat1_4_pp": round(
                comp_std["accuracy_pct"] - strict_std["accuracy_pct"], 2
            ),
            "delta_cat5_adversarial_pp": round(
                comp_adv["accuracy_pct"] - strict_adv["accuracy_pct"], 2
            ),
            "agreement_rate": agreement,
            "cohens_kappa": cohens_kappa(strict_scores, comp_scores),
            "both_correct": both_1,
            "both_incorrect": both_0,
            "strict0_comparable1": s0_c1,
            "strict1_comparable0": s1_c0,
            "mcnemar_overall_comparable_vs_strict": paired_mcnemar(
                comp_scores, strict_scores
            ),
            "mcnemar_standard_comparable_vs_strict": paired_mcnemar(
                std_comp_scores, std_strict_scores
            ),
        },
        "abstention_audit": {
            "strict_factual_abstention_fp": strict_fp,
            "comparable_factual_abstention_fp": comp_fp,
            "strict_guard_rejections": sum(
                1 for r in rows if r.get("strict_guard_rejected")
            ),
            "comparable_guard_rejections": sum(
                1 for r in rows if r.get("comparable_guard_rejected")
            ),
            "cat5_hallucination_count": adv_halluc,
            "cat5_hallucination_rate": adv_halluc_rate,
        },
        "by_category": by_category,
        "cost": {
            "strict_tokens": sum(int(r.get("strict_tokens", 0)) for r in rows),
            "comparable_tokens": sum(int(r.get("comparable_tokens", 0)) for r in rows),
            "total_tokens": sum(
                int(r.get("strict_tokens", 0)) + int(r.get("comparable_tokens", 0))
                for r in rows
            ),
            "strict_usd": round(
                sum(float(r.get("strict_usd", 0.0)) for r in rows), 6
            ),
            "comparable_usd": round(
                sum(float(r.get("comparable_usd", 0.0)) for r in rows), 6
            ),
            "total_usd": round(
                sum(
                    float(r.get("strict_usd", 0.0))
                    + float(r.get("comparable_usd", 0.0))
                    for r in rows
                ),
                6,
            ),
        },
    }


def _diff_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "arm": row["arm"],
        "dataset": row["dataset"],
        "example_id": row["example_id"],
        "category": row["category"],
        "is_adversarial": row["is_adversarial"],
        "question": row["question"],
        "expected_answer": row["expected_answer"],
        "prediction": row["prediction"],
        "strict_correct": int(row["strict_correct"]),
        "strict_raw": row["strict_raw"],
        "comparable_correct": int(row["comparable_correct"]),
        "comparable_reasoning": row["comparable_reasoning"],
        "comparable_raw": row["comparable_raw"],
    }


def build_summary(
    graded_rows: list[dict[str, Any]],
    *,
    input_source: str,
    input_sha256: str,
    provider: str,
    model: str,
    smoke: bool,
    max_usd: float,
    max_workers: int,
    budget_state: dict[str, Any],
    budget_halted: bool = False,
    halted_reason: str | None = None,
    resumed_rows: int = 0,
    max_diff_examples: int = DEFAULT_MAX_DIFF_EXAMPLES,
) -> dict[str, Any]:
    """Aggregate dual-graded rows into a deterministic summary payload with receipt SHA-256."""
    sorted_rows = sorted(
        graded_rows,
        key=lambda r: (r["arm"], r["dataset"], r["category"], r["example_id"]),
    )

    by_arm_raw: dict[str, list[dict[str, Any]]] = {}
    by_dataset_raw: dict[str, list[dict[str, Any]]] = {}
    for r in sorted_rows:
        by_arm_raw.setdefault(r["arm"], []).append(r)
        by_dataset_raw.setdefault(r["dataset"], []).append(r)

    ordered_arms = sorted(
        by_arm_raw.keys(),
        key=lambda a: (
            -(
                sum(int(r["strict_correct"]) for r in by_arm_raw[a])
                / max(1, len(by_arm_raw[a]))
            ),
            a,
        ),
    )

    arms_summary = {arm: _aggregate_group(by_arm_raw[arm]) for arm in ordered_arms}
    datasets_summary = {
        ds: _aggregate_group(by_dataset_raw[ds]) for ds in sorted(by_dataset_raw.keys())
    }
    overall_all_arms = _aggregate_group(sorted_rows) if sorted_rows else {}

    all_s0_c1 = [
        _diff_record(r)
        for r in sorted_rows
        if int(r["strict_correct"]) == 0 and int(r["comparable_correct"]) == 1
    ]
    all_s1_c0 = [
        _diff_record(r)
        for r in sorted_rows
        if int(r["strict_correct"]) == 1 and int(r["comparable_correct"]) == 0
    ]

    prompt_hashes = get_prompt_hashes()

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_metadata": {
            "input_source": input_source,
            "input_sha256": input_sha256,
            "provider": provider,
            "model": model,
            "smoke": smoke,
            "max_usd": round(max_usd, 6),
            "max_workers": max_workers,
            "graded_rows": len(sorted_rows),
            "resumed_rows": resumed_rows,
            "strict_llm_calls": sum(
                1 for r in sorted_rows if r.get("strict_llm_called")
            ),
            "comparable_llm_calls": sum(
                1 for r in sorted_rows if r.get("comparable_llm_called")
            ),
            "datasets": sorted(by_dataset_raw.keys()),
            "arms": ordered_arms,
            "budget_halted": budget_halted,
            "halted_reason": halted_reason,
        },
        "prompt_hashes": prompt_hashes,
        "budget": budget_state,
        "overall_all_arms": overall_all_arms,
        "by_dataset": datasets_summary,
        "arms": arms_summary,
        "paired_diffs": {
            "total_strict0_comparable1": len(all_s0_c1),
            "total_strict1_comparable0": len(all_s1_c0),
            "shown_limit": max_diff_examples,
            "strict0_comparable1": all_s0_c1[:max_diff_examples],
            "strict1_comparable0": all_s1_c0[:max_diff_examples],
        },
    }

    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["receipt_sha256"] = sha256_text(canonical_json)
    return payload


def _md_escape(text: str, max_len: int = 120) -> str:
    clean = " ".join(str(text).replace("\u2014", "-").splitlines()).strip()
    clean = clean.replace("|", "\\|")
    if len(clean) > max_len:
        return clean[: max_len - 3] + "..."
    return clean


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0] * 100.0:.1f}%, {ci[1] * 100.0:.1f}%]"


def _fmt_acc_ci(block: dict[str, Any]) -> str:
    if block["n"] == 0:
        return "N/A (n=0)"
    return f"{block['accuracy_pct']:.2f}% {_fmt_ci(block['wilson_ci_95'])}"


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a clean GFM Markdown report with zero em dashes."""
    meta = summary["run_metadata"]
    prompts = summary["prompt_hashes"]
    overall = summary.get("overall_all_arms") or {}
    audit = overall.get("abstention_audit") or {}
    cost = overall.get("cost") or {}

    lines: list[str] = [
        "# Dual-Judge Regrade Report: Kurv Strict fp=0 vs Industry Comparable",
        "",
        "## Run provenance",
        "",
        f"- Schema version: `{summary['schema_version']}`",
        f"- Input source: `{meta['input_source']}` (SHA-256: `{meta['input_sha256']}`)",
        f"- Judge model: `{meta['provider']}/{meta['model']}` (smoke: `{meta['smoke']}`)",
        f"- Graded rows: `{meta['graded_rows']}` (resumed: `{meta['resumed_rows']}`)",
        f"- Datasets: `{', '.join(meta['datasets']) or 'none'}`",
        f"- Budget ceiling: `${meta['max_usd']:.2f}` | Spent: `${cost.get('total_usd', 0.0):.6f}` | Halted: `{meta['budget_halted']}`",
        f"- Factual abstention false positives: strict=`{audit.get('strict_factual_abstention_fp', 0)}`, comparable=`{audit.get('comparable_factual_abstention_fp', 0)}`",
        f"- Receipt SHA-256: `{summary['receipt_sha256']}`",
        "",
        "## Side-by-side arm leaderboard",
        "",
        "| Arm | N | Strict Overall (95% CI) | Comparable Overall (95% CI) | Strict Std Cat 1-4 (95% CI) | Comparable Std Cat 1-4 (95% CI) | Std Delta (pp) | Strict Cat 5 Adv (95% CI) | Comparable Cat 5 Adv (95% CI) | Flips (S=0, C=1) | McNemar p (Std) |",
        "| --- | ---: | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: |",
    ]

    for arm, arm_data in summary["arms"].items():
        s_all = arm_data["strict_fp0"]["overall"]
        c_all = arm_data["industry_comparable"]["overall"]
        s_std = arm_data["strict_fp0"]["standard_cat1_4"]
        c_std = arm_data["industry_comparable"]["standard_cat1_4"]
        s_adv = arm_data["strict_fp0"]["cat5_adversarial"]
        c_adv = arm_data["industry_comparable"]["cat5_adversarial"]
        cmp = arm_data["judge_comparison"]
        mc_std = cmp["mcnemar_standard_comparable_vs_strict"]
        lines.append(
            f"| `{arm}` | {arm_data['n_total']} | "
            f"{_fmt_acc_ci(s_all)} | "
            f"{_fmt_acc_ci(c_all)} | "
            f"{_fmt_acc_ci(s_std)} | "
            f"{_fmt_acc_ci(c_std)} | "
            f"{cmp['delta_standard_cat1_4_pp']:+.2f} | "
            f"{_fmt_acc_ci(s_adv)} | "
            f"{_fmt_acc_ci(c_adv)} | "
            f"{cmp['strict0_comparable1']} | "
            f"{mc_std['p_value']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Category breakdown by arm",
            "",
        ]
    )
    for arm, arm_data in summary["arms"].items():
        lines.extend(
            [
                f"### `{arm}`",
                "",
                "| Category | Split | N | Strict fp=0 (95% CI) | Comparable (95% CI) | Delta (pp) | Flips (S=0, C=1) | Flips (S=1, C=0) |",
                "| --- | --- | ---: | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for cat, cdata in arm_data["by_category"].items():
            split = "Cat 5 Adv" if cdata["is_adversarial"] else "Std Cat 1-4"
            s_blk = cdata["strict_fp0"]
            c_blk = cdata["industry_comparable"]
            lines.append(
                f"| `{cat}` | {split} | {cdata['n']} | "
                f"{s_blk['accuracy_pct']:.2f}% {_fmt_ci(s_blk['wilson_ci_95'])} | "
                f"{c_blk['accuracy_pct']:.2f}% {_fmt_ci(c_blk['wilson_ci_95'])} | "
                f"{cdata['delta_pp']:+.2f} | "
                f"{cdata['strict0_comparable1']} | "
                f"{cdata['strict1_comparable0']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Exact prompt SHA-256 hashes",
            "",
            "| Judge | Component | SHA-256 |",
            "| --- | --- | --- |",
            f"| `strict_fp0` | `system_prompt` | `{prompts['strict_fp0']['system_prompt_sha256']}` |",
            f"| `strict_fp0` | `factual_rule` | `{prompts['strict_fp0']['factual_rule_sha256']}` |",
            f"| `strict_fp0` | `refusal_rule` | `{prompts['strict_fp0']['refusal_rule_sha256']}` |",
            f"| `strict_fp0` | `user_template` | `{prompts['strict_fp0']['user_template_sha256']}` |",
            f"| `strict_fp0` | `combined` | `{prompts['strict_fp0']['combined_sha256']}` |",
            f"| `industry_comparable` | `system_prompt` | `{prompts['industry_comparable']['system_prompt_sha256']}` |",
            f"| `industry_comparable` | `standard_template` | `{prompts['industry_comparable']['standard_template_sha256']}` |",
            f"| `industry_comparable` | `adversarial_template` | `{prompts['industry_comparable']['adversarial_template_sha256']}` |",
            f"| `industry_comparable` | `combined` | `{prompts['industry_comparable']['combined_sha256']}` |",
            "",
        ]
    )

    diffs = summary["paired_diffs"]
    s0_c1_list = diffs["strict0_comparable1"]
    s1_c0_list = diffs["strict1_comparable0"]
    lines.extend(
        [
            f"## Paired diff examples: strict=0 vs comparable=1 ({diffs['total_strict0_comparable1']} total, showing {len(s0_c1_list)})",
            "",
        ]
    )
    if s0_c1_list:
        lines.extend(
            [
                "| Arm | Example ID | Category | Expected | Prediction | Comparable Reasoning |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in s0_c1_list:
            lines.append(
                f"| `{item['arm']}` | `{item['example_id']}` | `{item['category']}` | "
                f"{_md_escape(item['expected_answer'], 70)} | "
                f"{_md_escape(item['prediction'], 70)} | "
                f"{_md_escape(item['comparable_reasoning'], 110)} |"
            )
    else:
        lines.append("No examples with strict=0 and comparable=1.")

    if s1_c0_list:
        lines.extend(
            [
                "",
                f"## Reverse diff examples: strict=1 vs comparable=0 ({diffs['total_strict1_comparable0']} total, showing {len(s1_c0_list)})",
                "",
                "| Arm | Example ID | Category | Expected | Prediction | Comparable Reasoning |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in s1_c0_list:
            lines.append(
                f"| `{item['arm']}` | `{item['example_id']}` | `{item['category']}` | "
                f"{_md_escape(item['expected_answer'], 70)} | "
                f"{_md_escape(item['prediction'], 70)} | "
                f"{_md_escape(item['comparable_reasoning'], 110)} |"
            )

    lines.append("")
    return "\n".join(lines)


def _load_resume_rows(path: Path | None) -> dict[tuple[str, str, str], dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    resumed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if isinstance(obj, dict) and {"arm", "dataset", "example_id"} <= obj.keys():
            key = (str(obj["arm"]), str(obj["dataset"]), str(obj["example_id"]))
            resumed[key] = obj
    return resumed


def run_dual_regrade(
    *,
    input_jsonl: str | Path | None = None,
    provider: str = DEFAULT_PROVIDER,
    model: str = DEFAULT_MODEL,
    base_url: str | None = None,
    api_key: str | None = None,
    max_usd: float = DEFAULT_MAX_USD,
    max_workers: int = DEFAULT_MAX_WORKERS,
    json_out: str | Path | None = None,
    report_out: str | Path | None = None,
    rows_out: str | Path | None = None,
    resume_jsonl: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    arms: list[str] | None = None,
    max_questions: int | None = None,
    max_diff_examples: int = DEFAULT_MAX_DIFF_EXAMPLES,
    smoke: bool = False,
    judge_client: JudgeClientProtocol | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute dual-judge regrading and write optional JSON, Markdown, and JSONL outputs."""
    arms_filter = {a.strip() for a in (arms or []) if a.strip()} or None

    if input_jsonl is not None:
        in_path = Path(input_jsonl)
        input_rows = load_input_jsonl(
            in_path,
            arms_filter=arms_filter,
            dataset_dir=dataset_dir,
            max_questions=max_questions,
        )
        input_source = in_path.name
        input_sha256 = sha256_file(in_path)
    elif smoke:
        input_rows = build_smoke_input_rows()
        if arms_filter:
            input_rows = [r for r in input_rows if r["arm"] in arms_filter]
        if max_questions is not None and max_questions > 0:
            per_arm: dict[str, int] = {}
            capped: list[dict[str, Any]] = []
            for r in input_rows:
                c = per_arm.get(r["arm"], 0)
                if c < max_questions:
                    capped.append(r)
                    per_arm[r["arm"]] = c + 1
            input_rows = capped
        input_source = "builtin:smoke_fixtures"
        input_sha256 = sha256_text(
            json.dumps(input_rows, sort_keys=True, separators=(",", ":"))
        )
    else:
        raise ValueError("Provide --input-jsonl or enable --smoke for offline mode")

    budget = ThreadSafeBudgetPool(max_usd=max_usd)

    effective_model = model
    if judge_client is not None:
        judge: JudgeClientProtocol = judge_client
        effective_model = judge_client.model
        injected_budget = getattr(judge_client, "budget", None)
        if isinstance(injected_budget, ThreadSafeBudgetPool):
            budget = injected_budget
    elif smoke:
        effective_model = "offline-smoke-judge"
        judge = OfflineSmokeJudgeClient(provider=provider, model=effective_model)
    else:
        judge = DualJudgeLLMClient(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            budget=budget,
        )
        if not judge.api_key:
            env_var = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
            raise ValueError(
                f"Missing API key for provider {provider!r}; set {env_var} or run with --smoke"
            )

    resume_path = Path(resume_jsonl) if resume_jsonl else None
    resumed_map = _load_resume_rows(resume_path)
    rows_out_path = Path(rows_out) if rows_out else None

    graded_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending_rows: list[dict[str, Any]] = []
    resumed_count = 0

    for row in input_rows:
        key = (row["arm"], row["dataset"], row["example_id"])
        if key in resumed_map:
            graded_by_key[key] = resumed_map[key]
            resumed_count += 1
        else:
            pending_rows.append(row)

    write_lock = threading.Lock()
    budget_halted = False
    halted_reason: str | None = None

    def _append_row(graded: dict[str, Any]) -> None:
        if rows_out_path is None:
            return
        with write_lock:
            rows_out_path.parent.mkdir(parents=True, exist_ok=True)
            with rows_out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(graded, sort_keys=True) + "\n")

    same_file_resume = (
        rows_out_path is not None
        and resume_path is not None
        and rows_out_path.resolve() == resume_path.resolve()
    )
    if rows_out_path is not None and not same_file_resume:
        rows_out_path.parent.mkdir(parents=True, exist_ok=True)
        with rows_out_path.open("w", encoding="utf-8") as fh:
            for key in sorted(graded_by_key.keys()):
                fh.write(json.dumps(graded_by_key[key], sort_keys=True) + "\n")

    eff_workers = max(1, int(max_workers))
    if pending_rows:
        if eff_workers == 1:
            for row in pending_rows:
                try:
                    graded = grade_single_row(row, judge=judge)
                except BudgetExceededError as exc:
                    budget_halted = True
                    halted_reason = str(exc)
                    break
                key = (graded["arm"], graded["dataset"], graded["example_id"])
                graded_by_key[key] = graded
                _append_row(graded)
        else:
            stop_event = threading.Event()

            def _worker(row_item: dict[str, Any]) -> dict[str, Any] | None:
                if stop_event.is_set():
                    return None
                return grade_single_row(row_item, judge=judge)

            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                future_map = {
                    pool.submit(_worker, row): row for row in pending_rows
                }
                for fut in as_completed(future_map):
                    try:
                        graded = fut.result()
                    except BudgetExceededError as exc:
                        stop_event.set()
                        budget_halted = True
                        halted_reason = str(exc)
                        continue
                    if graded is None:
                        continue
                    key = (graded["arm"], graded["dataset"], graded["example_id"])
                    graded_by_key[key] = graded
                    _append_row(graded)

    graded_rows = [graded_by_key[k] for k in sorted(graded_by_key.keys())]

    summary = build_summary(
        graded_rows,
        input_source=input_source,
        input_sha256=input_sha256,
        provider=provider,
        model=effective_model,
        smoke=smoke,
        max_usd=max_usd,
        max_workers=eff_workers,
        budget_state=budget.to_dict(),
        budget_halted=budget_halted,
        halted_reason=halted_reason,
        resumed_rows=resumed_count,
        max_diff_examples=max_diff_examples,
    )

    if json_out is not None:
        j_path = Path(json_out)
        j_path.parent.mkdir(parents=True, exist_ok=True)
        j_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    if report_out is not None:
        r_path = Path(report_out)
        r_path.parent.mkdir(parents=True, exist_ok=True)
        r_path.write_text(render_markdown_report(summary), encoding="utf-8")

    return summary, graded_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Grade clean-room checkpoint.jsonl or predictions.jsonl side-by-side "
            "under Kurv Strict fp=0 and Industry Comparable judges."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        default=None,
        help="Path to clean-room checkpoint.jsonl or predictions.jsonl.",
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "anthropic"),
        default=DEFAULT_PROVIDER,
        help="Judge LLM API provider (default: openai).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Judge model name (e.g. gpt-4.1-mini, gpt-5, claude-haiku-4-5-20251001).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional base URL override for the judge API.",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=DEFAULT_MAX_USD,
        help="Hard USD spending ceiling across all judge calls (default: 10.0).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Concurrent worker threads for judge calls (default: 8).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Output path for structured dual-judge JSON summary and receipt.",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Output path for GFM Markdown dual-judge report.",
    )
    parser.add_argument(
        "--rows-out",
        default=None,
        help="Optional output JSONL path for per-row dual-graded records.",
    )
    parser.add_argument(
        "--resume-jsonl",
        default=None,
        help="Optional prior --rows-out JSONL path to resume without regrading completed rows.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Optional directory with public dataset files to hydrate missing question text.",
    )
    parser.add_argument(
        "--arms",
        default=None,
        help="Optional comma-separated list of arm IDs to regrade.",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Optional maximum number of questions per arm to regrade.",
    )
    parser.add_argument(
        "--max-diff-examples",
        type=int,
        default=DEFAULT_MAX_DIFF_EXAMPLES,
        help="Maximum paired diff examples included in JSON/Markdown output (default: 25).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run deterministic offline smoke mode with zero network calls.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else None
    summary, _ = run_dual_regrade(
        input_jsonl=args.input_jsonl,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        max_usd=args.max_usd,
        max_workers=args.max_workers,
        json_out=args.json_out,
        report_out=args.report_out,
        rows_out=args.rows_out,
        resume_jsonl=args.resume_jsonl,
        dataset_dir=args.dataset_dir,
        arms=arms_list,
        max_questions=args.max_questions,
        max_diff_examples=args.max_diff_examples,
        smoke=args.smoke,
    )
    meta = summary["run_metadata"]
    overall = summary.get("overall_all_arms") or {}
    s_acc = overall.get("strict_fp0", {}).get("overall", {}).get("accuracy_pct", 0.0)
    c_acc = overall.get("industry_comparable", {}).get("overall", {}).get("accuracy_pct", 0.0)
    print(
        f"[dual-regrade] rows={meta['graded_rows']} model={meta['provider']}/{meta['model']} "
        f"strict={s_acc:.2f}% comparable={c_acc:.2f}% "
        f"flips_s0_c1={summary['paired_diffs']['total_strict0_comparable1']} "
        f"receipt_sha256={summary['receipt_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
