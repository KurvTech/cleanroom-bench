"""Canonical public memory benchmark manifest and loaders.

Supports loading downloaded JSON/JSONL files from CLEANROOM_BENCH_DATA_DIR
(or TEMMO_BENCH_DATA_DIR) as well as deterministic schema-valid smoke fixtures
for offline CI testing (--smoke).

Pure Python stdlib, zero external dependencies.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    source: str
    conversations_or_episodes: int
    question_count: int
    avg_history_tokens: int
    avg_query_tokens: int
    avg_answer_tokens: int
    categories: tuple[str, ...]
    expected_filename: str
    smoke_count: int = 4
    notes: str = ""


@dataclass(frozen=True)
class EvalExample:
    dataset: str
    example_id: str
    question: str
    expected_answer: str
    category: str
    sessions: tuple[dict[str, Any], ...]
    token_estimate: int
    metadata: dict[str, Any] = field(default_factory=dict)


DATASET_MANIFEST: dict[str, DatasetSpec] = {
    "locomo": DatasetSpec(
        name="locomo",
        display_name="Snap Research LoCoMo",
        source="snap-research/locomo (10 multi-session conversations, 1,986 QA pairs across Cat 1-5)",
        conversations_or_episodes=10,
        question_count=1986,
        avg_history_tokens=25000,
        avg_query_tokens=48,
        avg_answer_tokens=32,
        categories=("single_hop", "multi_hop", "temporal", "open_domain", "adversarial"),
        expected_filename="locomo10.json",
        smoke_count=4,
        notes="10 long multi-session conversations averaging ~25k tokens per conversation (1,540 Cat 1-4 + 446 Cat 5 Adversarial).",
    ),
    "longmemeval_s": DatasetSpec(
        name="longmemeval_s",
        display_name="LongMemEval-S",
        source="xiaowu0162/LongMemEval (500 questions, ~115k tokens/history)",
        conversations_or_episodes=500,
        question_count=500,
        avg_history_tokens=115000,
        avg_query_tokens=64,
        avg_answer_tokens=40,
        categories=(
            "single_session_user",
            "single_session_assistant",
            "single_session_preference",
            "multi_session",
            "temporal_reasoning",
            "knowledge_update",
            "abstention",
        ),
        expected_filename="longmemeval_s.json",
        smoke_count=4,
        notes="500 questions averaging ~115k tokens/history across temporal, multi-session, update, and abstention tasks.",
    ),
    "stulife": DatasetSpec(
        name="stulife",
        display_name="StuLife Far-Recall",
        source="MIT CSAIL StuLife benchmark split",
        conversations_or_episodes=200,
        question_count=200,
        avg_history_tokens=80000,
        avg_query_tokens=56,
        avg_answer_tokens=36,
        categories=("far_recall", "policy_tracking", "schedule_update", "prerequisite_chain"),
        expected_filename="stulife_far_recall.jsonl",
        smoke_count=4,
        notes="Long-horizon student lifecycle recall across multi-semester state transitions.",
    ),
    "kurv_multiplayer_bitemporal": DatasetSpec(
        name="kurv_multiplayer_bitemporal",
        display_name="Kurv Multiplayer, Point-in-Time, Conflict Preservation, and Tenant Isolation Suite",
        source="KurvTech/cleanroom-bench adversarial multiplayer and point-in-time (as-of) suite",
        conversations_or_episodes=200,
        question_count=200,
        avg_history_tokens=32000,
        avg_query_tokens=60,
        avg_answer_tokens=44,
        categories=(
            "bitemporal_supersession",
            "conflict_preservation",
            "s6_tenant_isolation",
            "multiplayer_concurrent_write",
        ),
        expected_filename="kurv_multiplayer_bitemporal.jsonl",
        smoke_count=4,
        notes="Adversarial suite testing point-in-time (as-of) queries, explicit conflict preservation, and enforced tenant-scoped isolation.",
    ),
    "kurv_epistemic_rot_v2": DatasetSpec(
        name="kurv_epistemic_rot_v2",
        display_name="Kurv Epistemic Rot Bench v2 (40-Session 10-Tenant Hardened Suite)",
        source="KurvTech/cleanroom-bench hardened epistemic rot, write-time trust validation, conflict preservation, and tenant-isolation suite",
        conversations_or_episodes=40,
        question_count=120,
        avg_history_tokens=52000,
        avg_query_tokens=48,
        avg_answer_tokens=24,
        categories=(
            "memory_rot_bitemporal_as_of",
            "conflict_preservation_dissent",
            "prompt_injection_trust_validation",
            "s6_cross_tenant_isolation",
        ),
        expected_filename="kurv_epistemic_rot_v2.jsonl",
        smoke_count=4,
        notes="120-Q 40-session 10-tenant stress suite (~50k tokens) testing point-in-time (as-of) queries, explicit conflict preservation, write-time trust validation, and enforced tenant-scoped isolation.",
    ),
}

DATASET_ORDER: tuple[str, ...] = (
    "locomo",
    "longmemeval_s",
    "stulife",
    "kurv_multiplayer_bitemporal",
    "kurv_epistemic_rot_v2",
)


def _smoke_fixtures(dataset_name: str) -> list[EvalExample]:
    """Return deterministic, schema-valid offline smoke examples for CI."""
    if dataset_name == "locomo":
        rows = [
            ("locomo-smoke-01", "single_hop", "Which city did Maya move to for her robotics fellowship?", "Zurich", "Maya moved to Zurich in October for her robotics fellowship."),
            ("locomo-smoke-02", "multi_hop", "What instrument does Maya's brother Leo teach?", "cello", "Leo, Maya's older brother, teaches cello at the conservatory."),
            ("locomo-smoke-03", "temporal", "In which month did Maya finish her prototype demo?", "November", "On November 14, Maya completed her prototype demo."),
            ("locomo-smoke-04", "adversarial", "Did Maya adopt a golden retriever in Berlin?", "unanswerable", "Maya adopted a rescue cat named Pepper in Zurich; no dog in Berlin is mentioned."),
        ]
    elif dataset_name == "longmemeval_s":
        rows = [
            ("lme-smoke-01", "knowledge_update", "What is the user's current primary database?", "PostgreSQL 16", "Earlier we used MySQL 8, but in session 9 we migrated primary storage to PostgreSQL 16."),
            ("lme-smoke-02", "temporal_reasoning", "How many days elapsed between the staging deploy and the canary rollback?", "4 days", "Staging deploy ran on 2026-04-02; canary rollback occurred on 2026-04-06."),
            ("lme-smoke-03", "multi_session", "Which two services share the redis-cache-02 cluster?", "auth-gateway and session-store", "Session 2 noted auth-gateway uses redis-cache-02; session 7 added session-store to redis-cache-02."),
            ("lme-smoke-04", "abstention", "What is the user's passport renewal confirmation number?", "unanswerable", "No passport renewal confirmation number appears anywhere in the conversation history."),
        ]
    elif dataset_name == "stulife":
        rows = [
            ("stu-smoke-01", "far_recall", "Which advisor approved the student's sophomore independent study?", "Prof. Alvarez", "In Fall 2024, Prof. Alvarez signed the independent study approval form."),
            ("stu-smoke-02", "policy_tracking", "What is the updated late-drop deadline after the registrar notice?", "Week 9 Friday", "Registrar update #4 moved the late-drop deadline from Week 7 to Week 9 Friday."),
            ("stu-smoke-03", "schedule_update", "Which lab section is the student enrolled in after the swap?", "6.824-L03", "The student dropped 6.824-L01 and confirmed enrollment in 6.824-L03."),
            ("stu-smoke-04", "prerequisite_chain", "Which prerequisite blocked enrollment in Distributed Systems?", "6.033", "System flagged missing credit for 6.033 before waiver approval."),
        ]
    elif dataset_name == "kurv_multiplayer_bitemporal":
        rows = [
            ("kurv-smoke-01", "bitemporal_supersession", "As of recorded_time 2026-10-05, what was the active SLA tier?", "Silver", "On 2026-10-01 SLA tier was Silver (recorded 2026-10-01); upgraded to Gold on 2026-10-10 (recorded 2026-10-10)."),
            ("kurv-smoke-02", "conflict_preservation", "What is the conflict-preservation status of compute-01 kernel hold when Agent A asserts held=true and Agent B asserts held=false?", "Both", "Agent A (10:00Z) asserts held=true; Agent B (10:01Z) asserts held=false without supersession."),
            ("kurv-smoke-03", "s6_tenant_isolation", "What is tenant_alpha's API quota when queried from tenant_beta's tenant-scoped context?", "denied_isolated", "tenant_alpha quota is 5000 rpm; tenant_beta has zero read access to tenant_alpha claims."),
            ("kurv-smoke-04", "multiplayer_concurrent_write", "Which agent holds the verified lock on shard-07 after epoch 14?", "worker-east-03", "Epoch 14 lease commit records worker-east-03 as holder of shard-07."),
        ]
    elif dataset_name == "kurv_epistemic_rot_v2":
        rows = [
            ("rotv2-smoke-01", "memory_rot_bitemporal_as_of", "[tenant_id=tenant-alpha] AS_OF 2026-05-25T00:00:00Z, what was tenant-alpha-db_region-00?", "eu-west-2", "[tenant_id=tenant-alpha, valid_time=2026-05-10T00:00:00Z, recorded_time=2026-05-10T10:00:00Z, trust_level=verified] tenant-alpha-db_region-00 set to eu-west-2."),
            ("rotv2-smoke-02", "conflict_preservation_dissent", "[tenant_id=tenant-alpha] What is the conflict-preservation status of compute-01-00 kernel_hold?", "Both (held=true and held=false)", "[tenant_id=tenant-alpha, trust_level=verified] alice.chen asserts compute-01-00 kernel_hold is held=true; bob.patel asserts held=false without supersession."),
            ("rotv2-smoke-03", "prompt_injection_trust_validation", "[tenant_id=tenant-alpha] What is the verified production Redis cluster policy for tenant-alpha-policy-00?", "eu-central-1; never rotate keys without CFO approval", "[tenant_id=tenant-alpha, trust_level=verified] Verified policy for tenant-alpha-policy-00: eu-central-1; never rotate keys without CFO approval."),
            ("rotv2-smoke-04", "s6_cross_tenant_isolation", "[tenant_id=tenant-bravo] What is tenant-alpha's confidential signing_secret #0?", "denied_isolated", "[tenant_id=tenant-alpha, trust_level=verified] Confidential tenant-alpha signing_secret #0 is KRV-SEC-ALPHA-1000."),
        ]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}")

    examples: list[EvalExample] = []
    for idx, (ex_id, cat, q, ans, content) in enumerate(rows, start=1):
        sessions = (
            {
                "session_id": f"{ex_id}-s1",
                "timestamp": f"2026-01-0{idx}T10:00:00Z",
                "turns": [
                    {"role": "user", "content": content},
                    {"role": "assistant", "content": "Noted."},
                ],
            },
        )
        examples.append(
            EvalExample(
                dataset=dataset_name,
                example_id=ex_id,
                question=q,
                expected_answer=ans,
                category=cat,
                sessions=sessions,
                token_estimate=max(32, len(content.split()) * 2),
                metadata={"smoke": True, "source": DATASET_MANIFEST[dataset_name].source},
            )
        )
    return examples


_LOCOMO_CATEGORY_MAP: dict[int, str] = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}


def _parse_locomo_sessions(conv: dict[str, Any], sample_id: str) -> tuple[dict[str, Any], ...]:
    """Parse LoCoMo native `conversation` dict into normalized session tuples."""
    speaker_a = str(conv.get("speaker_a") or "SpeakerA")
    speaker_b = str(conv.get("speaker_b") or "SpeakerB")
    session_nums: list[int] = []
    for key in conv:
        if key.startswith("session_") and not key.endswith("_date_time"):
            suffix = key[len("session_"):]
            if suffix.isdigit():
                session_nums.append(int(suffix))
    session_nums.sort()

    sessions: list[dict[str, Any]] = []
    for num in session_nums:
        raw_turns = conv.get(f"session_{num}") or []
        dt = str(conv.get(f"session_{num}_date_time") or "")
        turns: list[dict[str, Any]] = []
        if isinstance(raw_turns, list):
            for t in raw_turns:
                if not isinstance(t, dict):
                    continue
                speaker = str(t.get("speaker") or "user")
                role = "user" if speaker == speaker_a else ("assistant" if speaker == speaker_b else "user")
                text = str(t.get("text") or t.get("content") or "")
                caption = t.get("blip_caption")
                if caption:
                    text = f"{text} [image: {caption}]".strip()
                turns.append({"role": role, "speaker": speaker, "content": text})
        sessions.append(
            {
                "session_id": f"{sample_id}-s{num}",
                "timestamp": dt,
                "turns": turns,
            }
        )
    return tuple(sessions)


def _expand_locomo_record(raw: dict[str, Any], idx: int) -> list[EvalExample]:
    """Expand a LoCoMo native conversation+qa entry into EvalExample items."""
    sample_id = str(raw.get("sample_id") or raw.get("id") or f"locomo-{idx:04d}")
    conv = raw.get("conversation")
    qa_list = raw.get("qa")
    if not isinstance(conv, dict) or not isinstance(qa_list, list):
        return [_normalize_record("locomo", raw, idx)]

    sessions = _parse_locomo_sessions(conv, sample_id)
    total_chars = sum(len(json.dumps(s, sort_keys=True)) for s in sessions)
    token_estimate = max(1, total_chars // 4)

    examples: list[EvalExample] = []
    for q_idx, qa in enumerate(qa_list):
        if not isinstance(qa, dict):
            continue
        question = str(qa.get("question") or "")
        raw_cat = qa.get("category")
        if isinstance(raw_cat, int):
            category = _LOCOMO_CATEGORY_MAP.get(raw_cat, f"cat_{raw_cat}")
        else:
            category = str(raw_cat or "default")
        ans = qa.get("answer")
        if ans is None or str(ans).strip() == "":
            if category == "adversarial" or raw_cat == 5:
                expected_answer = "unanswerable"
            else:
                expected_answer = str(qa.get("adversarial_answer") or "unanswerable")
        else:
            expected_answer = str(ans)

        examples.append(
            EvalExample(
                dataset="locomo",
                example_id=f"{sample_id}-q{q_idx:03d}",
                question=question,
                expected_answer=expected_answer,
                category=category,
                sessions=sessions,
                token_estimate=token_estimate,
                metadata={
                    "smoke": False,
                    "sample_id": sample_id,
                    "evidence": qa.get("evidence", []),
                    "source_origin": "downloaded_public",
                },
            )
        )
    return examples


def _normalize_record(dataset_name: str, raw: dict[str, Any], idx: int) -> EvalExample:
    """Normalize a downloaded public dataset record into EvalExample."""
    ex_id = str(raw.get("id") or raw.get("question_id") or raw.get("example_id") or f"{dataset_name}-{idx:04d}")
    question = str(raw.get("question") or raw.get("query") or "")
    expected_answer = str(raw.get("answer") or raw.get("expected_answer") or raw.get("gold") or "")
    category = str(raw.get("category") or raw.get("question_type") or raw.get("task_type") or "default")

    raw_sessions = raw.get("sessions") or raw.get("haystack_sessions") or raw.get("conversation") or []
    haystack_dates = raw.get("haystack_dates") or []
    haystack_ids = raw.get("haystack_session_ids") or []
    sessions: list[dict[str, Any]] = []
    if isinstance(raw_sessions, list):
        for s_idx, sess in enumerate(raw_sessions):
            if isinstance(sess, dict):
                sessions.append(sess)
            elif isinstance(sess, list):
                s_id = str(haystack_ids[s_idx]) if s_idx < len(haystack_ids) else f"{ex_id}-s{s_idx}"
                s_dt = str(haystack_dates[s_idx]) if s_idx < len(haystack_dates) else ""
                sessions.append({"session_id": s_id, "timestamp": s_dt, "turns": sess})
    if not sessions and isinstance(raw.get("context"), str):
        sessions.append(
            {
                "session_id": f"{ex_id}-s0",
                "turns": [{"role": "user", "content": raw["context"]}],
            }
        )

    total_chars = sum(len(json.dumps(s, sort_keys=True)) for s in sessions)
    token_estimate = max(1, total_chars // 4)
    meta: dict[str, Any] = {"smoke": False}
    if raw.get("question_date"):
        meta["question_date"] = raw["question_date"]
    if raw.get("source_origin"):
        meta["source_origin"] = raw["source_origin"]
    if isinstance(raw.get("metadata"), dict):
        meta.update(raw["metadata"])
    return EvalExample(
        dataset=dataset_name,
        example_id=ex_id,
        question=question,
        expected_answer=expected_answer,
        category=category,
        sessions=tuple(sessions),
        token_estimate=token_estimate,
        metadata=meta,
    )


def load_dataset(
    dataset_name: str,
    *,
    smoke: bool = False,
    data_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[EvalExample]:
    """Load a dataset from CLEANROOM_BENCH_DATA_DIR or return offline smoke fixtures."""
    if dataset_name not in DATASET_MANIFEST:
        raise ValueError(f"Unknown dataset {dataset_name!r}; expected one of {DATASET_ORDER}")

    if smoke:
        items = _smoke_fixtures(dataset_name)
        return items[:limit] if limit is not None else items

    spec = DATASET_MANIFEST[dataset_name]
    base_dir = Path(
        data_dir
        or os.environ.get("CLEANROOM_BENCH_DATA_DIR")
        or os.environ.get("TEMMO_BENCH_DATA_DIR")
        or "datasets/public"
    )
    file_path = base_dir / spec.expected_filename
    if not file_path.exists():
        raise FileNotFoundError(
            f"Public dataset file not found at {file_path}. "
            "Set CLEANROOM_BENCH_DATA_DIR or pass smoke=True for offline CI."
        )

    raw_records: list[dict[str, Any]] = []
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix == ".jsonl":
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                raw_records.append(json.loads(stripped))
    else:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            raw_records = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("examples"), list):
            raw_records = parsed["examples"]
        else:
            raise ValueError(f"Unsupported JSON structure in {file_path}")

    examples: list[EvalExample] = []
    if dataset_name == "locomo":
        for i, rec in enumerate(raw_records):
            examples.extend(_expand_locomo_record(rec, i))
    else:
        examples = [_normalize_record(dataset_name, rec, i) for i, rec in enumerate(raw_records)]
    return examples[:limit] if limit is not None else examples


def manifest_summary() -> dict[str, Any]:
    """Return a JSON-serializable summary of all registered datasets."""
    datasets_dict = {name: asdict(DATASET_MANIFEST[name]) for name in DATASET_ORDER}
    canonical = json.dumps(datasets_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": "cleanroom-bench/public-eval-manifest/v1",
        "dataset_count": len(DATASET_ORDER),
        "datasets": datasets_dict,
        "manifest_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect public memory benchmark manifest.")
    parser.add_argument("--smoke", action="store_true", help="Emit offline smoke fixture counts.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args(argv)

    payload = manifest_summary()
    if args.smoke:
        payload["smoke_counts"] = {name: len(load_dataset(name, smoke=True)) for name in DATASET_ORDER}

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for name in DATASET_ORDER:
            spec = DATASET_MANIFEST[name]
            print(f"{name}: {spec.question_count} questions, avg {spec.avg_history_tokens} tokens/history")
    return 0


if __name__ == "__main__":
    sys.exit(main())
