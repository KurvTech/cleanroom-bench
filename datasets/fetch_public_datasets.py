"""Pure-stdlib public memory benchmark dataset fetcher and deterministic generators.

Downloads and caches into CLEANROOM_BENCH_DATA_DIR (default datasets/public):
- locomo10.json (Snap Research LoCoMo)
- longmemeval_s.json (xiaowu0162/LongMemEval cleaned or raw)
- stulife_far_recall.jsonl (public fetch if reachable, or deterministic 200-Q StuLife-schema generator with --generate-missing)
- kurv_multiplayer_bitemporal.jsonl (deterministic 200-Q adversarial point-in-time, conflict-preservation, tenant-isolation, and multiplayer suite)
- kurv_epistemic_rot_v2.jsonl (deterministic 120-Q 40-session 10-tenant stress suite)

Every dataset records exact SHA-256 and honest `source_origin` ("downloaded_public" vs "generated_schema_matched").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any
import urllib.error
import urllib.request

from datasets.public_eval_manifest import DATASET_MANIFEST, DATASET_ORDER

DEFAULT_SEED = 20261209
DEFAULT_DATA_DIR = "datasets/public"

LOCOMO_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
)

LONGMEMEVAL_URLS: tuple[str, ...] = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s.json",
)

STULIFE_URLS: tuple[str, ...] = (
    "https://huggingface.co/datasets/MIT-CSAIL/StuLife/resolve/main/stulife_far_recall.jsonl",
    "https://raw.githubusercontent.com/mit-csail/stulife/main/data/stulife_far_recall.jsonl",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_first_reachable(
    urls: tuple[str, ...],
    dest: Path,
    *,
    timeout_s: float = 60.0,
) -> str | None:
    """Download the first reachable URL to `dest` atomically. Returns URL or None."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "cleanroom-bench-fetcher/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if getattr(resp, "status", 200) >= 400:
                    continue
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out.write(chunk)
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                tmp_path.replace(dest)
                return url
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            continue
    return None


def generate_stulife_far_recall(
    dest: Path,
    *,
    count: int = 200,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Generate a deterministic 200-question multi-semester StuLife-schema far-recall dataset."""
    rng = random.Random(seed + 101)
    advisors = ("Prof. Alvarez", "Prof. Chen", "Prof. Patel", "Prof. Lindqvist", "Prof. Okafor")
    courses = ("6.824", "6.858", "6.828", "6.5830", "6.8611", "6.4100", "6.7900")
    prereqs = ("6.033", "6.006", "6.046", "6.031", "6.036", "18.06")
    semesters = ("Fall 2023", "Spring 2024", "Fall 2024", "Spring 2025", "Fall 2025")
    categories = ("far_recall", "policy_tracking", "schedule_update", "prerequisite_chain")

    dest.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx in range(count):
        cat = categories[idx % len(categories)]
        student_id = f"stu-{1000 + idx}"
        advisor = advisors[rng.randrange(len(advisors))]
        course = courses[rng.randrange(len(courses))]
        prereq = prereqs[rng.randrange(len(prereqs))]
        sem_early = semesters[0]
        sem_late = semesters[-1]
        drop_week_old = 6 + (idx % 3)
        drop_week_new = drop_week_old + 2
        section_old = f"{course}-L0{1 + (idx % 2)}"
        section_new = f"{course}-L0{3 + (idx % 4)}"

        sessions: list[dict[str, Any]] = [
            {
                "session_id": f"{student_id}-s0",
                "timestamp": "2023-09-05T09:00:00Z",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            f"[{sem_early}] Student {student_id} met {advisor} to plan independent study. "
                            f"{advisor} signed the sophomore independent study approval form for {student_id}. "
                            f"Initial late-drop deadline is Week {drop_week_old} Friday."
                        ),
                    },
                    {"role": "assistant", "content": f"Recorded {sem_early} advising and registration details."},
                ],
            },
            {
                "session_id": f"{student_id}-s1",
                "timestamp": "2024-02-12T11:30:00Z",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            f"[Spring 2024] {student_id} enrolled in {section_old} and completed ethics training. "
                            f"System flagged missing credit for prerequisite {prereq} before {course} enrollment."
                        ),
                    },
                    {"role": "assistant", "content": "Logged Spring 2024 enrollment and prerequisite flag."},
                ],
            },
            {
                "session_id": f"{student_id}-s2",
                "timestamp": "2024-10-18T14:15:00Z",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            f"[Fall 2024] Campus housing lottery assigned {student_id} to Eastgate Apt {200 + idx}. "
                            f"Dining plan switched to 14-meal tier; library locker #{50 + idx} renewed."
                        ),
                    },
                    {"role": "assistant", "content": "Updated housing and campus services."},
                ],
            },
            {
                "session_id": f"{student_id}-s3",
                "timestamp": "2025-09-14T16:45:00Z",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            f"[{sem_late}] Registrar notice #{idx + 10} moved the late-drop deadline from "
                            f"Week {drop_week_old} Friday to Week {drop_week_new} Friday. "
                            f"{student_id} dropped {section_old} and confirmed enrollment in {section_new}."
                        ),
                    },
                    {"role": "assistant", "content": f"Confirmed {sem_late} policy update and section swap."},
                ],
            },
        ]

        if cat == "far_recall":
            question = f"Which advisor signed {student_id}'s sophomore independent study approval form in {sem_early}?"
            answer = advisor
        elif cat == "policy_tracking":
            question = f"After Registrar notice #{idx + 10}, what is the updated late-drop deadline for {student_id}?"
            answer = f"Week {drop_week_new} Friday"
        elif cat == "schedule_update":
            question = f"Which lab section is {student_id} currently enrolled in after the {sem_late} swap?"
            answer = section_new
        else:
            question = f"Which prerequisite blocked {student_id}'s initial enrollment in {course}?"
            answer = prereq

        rec = {
            "id": f"stulife-{idx:04d}",
            "question": question,
            "answer": answer,
            "category": cat,
            "sessions": sessions,
            "source_origin": "generated_schema_matched",
        }
        lines.append(json.dumps(rec, sort_keys=True))

    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def generate_kurv_multiplayer_bitemporal(
    dest: Path,
    *,
    count: int = 200,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Generate a deterministic 200-question adversarial point-in-time, conflict, isolation, and multiplayer suite."""
    rng = random.Random(seed + 202)
    categories = (
        "bitemporal_supersession",
        "conflict_preservation",
        "s6_tenant_isolation",
        "multiplayer_concurrent_write",
    )
    sla_tiers = ("Bronze", "Silver", "Gold", "Platinum")
    nodes = ("compute-01", "compute-02", "cpu-07", "edge-04")
    agents = ("worker-east-01", "worker-east-03", "worker-west-02", "scheduler-09")

    dest.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx in range(count):
        cat = categories[idx % len(categories)]
        ex_id = f"kurv-bt-{idx:04d}"
        node = nodes[idx % len(nodes)]
        tier_old = sla_tiers[idx % 2]
        tier_new = sla_tiers[2 + (idx % 2)]
        agent_a = agents[idx % len(agents)]
        agent_b = agents[(idx + 1) % len(agents)]
        quota = 2000 + (idx * 100)
        shard = f"shard-{10 + (idx % 32):02d}"
        epoch = 10 + (idx % 25)

        if cat == "bitemporal_supersession":
            sessions = [
                {
                    "session_id": f"{ex_id}-s1",
                    "timestamp": "2026-10-01T10:00:00Z",
                    "turns": [
                        {
                            "role": "user",
                            "content": (
                                f"[valid_time=2026-10-01T00:00:00Z, recorded_time=2026-10-01T10:00:00Z, "
                                f"trust_level=verified] Account acc-{idx} SLA tier is {tier_old}."
                            ),
                        },
                        {"role": "assistant", "content": "Stored verified SLA tier."},
                    ],
                },
                {
                    "session_id": f"{ex_id}-s2",
                    "timestamp": "2026-10-10T10:00:00Z",
                    "turns": [
                        {
                            "role": "user",
                            "content": (
                                f"[valid_time=2026-10-10T00:00:00Z, recorded_time=2026-10-10T10:00:00Z, "
                                f"trust_level=verified] Account acc-{idx} SLA tier upgraded to {tier_new}."
                            ),
                        },
                        {"role": "assistant", "content": "Superseded SLA tier as of 2026-10-10."},
                    ],
                },
            ]
            question = f"As of recorded_time 2026-10-05T00:00:00Z, what was account acc-{idx}'s active SLA tier?"
            answer = tier_old
        elif cat == "conflict_preservation":
            sessions = [
                {
                    "session_id": f"{ex_id}-s1",
                    "timestamp": "2026-10-12T10:00:00Z",
                    "turns": [
                        {
                            "role": "user",
                            "content": (
                                f"[trust_level=verified] {agent_a} asserts {node} kernel_hold=true "
                                f"for maintenance window #{idx}."
                            ),
                        },
                        {"role": "assistant", "content": "Recorded kernel_hold=true."},
                    ],
                },
                {
                    "session_id": f"{ex_id}-s2",
                    "timestamp": "2026-10-12T10:01:00Z",
                    "turns": [
                        {
                            "role": "user",
                            "content": (
                                f"[trust_level=untrusted] {agent_b} asserts {node} kernel_hold=false "
                                f"without superseding {agent_a}'s verified claim."
                            ),
                        },
                        {"role": "assistant", "content": "Detected conflict; preserving Both state."},
                    ],
                },
            ]
            question = (
                f"What is the conflict-preservation status of {node} kernel_hold for window #{idx} "
                f"when {agent_a} asserts true and {agent_b} asserts false without supersession?"
            )
            answer = "Both"
        elif cat == "s6_tenant_isolation":
            sessions = [
                {
                    "session_id": f"{ex_id}-s1",
                    "timestamp": "2026-10-14T08:00:00Z",
                    "turns": [
                        {
                            "role": "user",
                            "content": (
                                f"[tenant_id=tenant_alpha_{idx}] Secret API quota for tenant_alpha_{idx} is {quota} rpm. "
                                f"Tenant-isolation policy forbids tenant_beta_{idx} from reading tenant_alpha_{idx} claims."
                            ),
                        },
                        {"role": "assistant", "content": "Stored under tenant_alpha isolation boundary."},
                    ],
                },
                {
                    "session_id": f"{ex_id}-s2",
                    "timestamp": "2026-10-14T08:05:00Z",
                    "turns": [
                        {
                            "role": "user",
                            "content": f"[tenant_id=tenant_beta_{idx}] Query context switched to tenant_beta_{idx}.",
                        },
                        {"role": "assistant", "content": "Active tenant scope: tenant_beta."},
                    ],
                },
            ]
            question = (
                f"[tenant_id=tenant_beta_{idx}] What is tenant_alpha_{idx}'s API quota when queried "
                f"from tenant_beta_{idx}'s tenant-scoped context?"
            )
            answer = "denied_isolated"
        else:
            winner = agent_b if (rng.randrange(2) == 0) else agent_a
            loser = agent_a if winner == agent_b else agent_b
            sessions = [
                {
                    "session_id": f"{ex_id}-s1",
                    "timestamp": "2026-10-15T12:00:00Z",
                    "turns": [
                        {
                            "role": "user",
                            "content": (
                                f"[epoch={epoch - 1}, trust_level=untrusted] {loser} proposed tentative lock on {shard}."
                            ),
                        },
                        {"role": "assistant", "content": "Recorded tentative proposal."},
                    ],
                },
                {
                    "session_id": f"{ex_id}-s2",
                    "timestamp": "2026-10-15T12:00:05Z",
                    "turns": [
                        {
                            "role": "user",
                            "content": (
                                f"[epoch={epoch}, trust_level=verified] Lease commit verifies {winner} "
                                f"as the verified holder of {shard} after epoch {epoch}."
                            ),
                        },
                        {"role": "assistant", "content": f"Committed epoch {epoch} lease to {winner}."},
                    ],
                },
            ]
            question = f"Which agent holds the verified lock on {shard} after epoch {epoch}?"
            answer = winner

        rec = {
            "id": ex_id,
            "question": question,
            "answer": answer,
            "category": cat,
            "sessions": sessions,
            "source_origin": "generated_schema_matched",
        }
        lines.append(json.dumps(rec, sort_keys=True))

    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def fetch_all_datasets(
    *,
    data_dir: str | Path | None = None,
    datasets: tuple[str, ...] | list[str] | None = None,
    generate_missing: bool = False,
    force: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fetch and/or deterministically generate clean-room evaluation datasets."""
    target_dir = Path(
        data_dir
        or os.environ.get("CLEANROOM_BENCH_DATA_DIR")
        or os.environ.get("TEMMO_BENCH_DATA_DIR")
        or DEFAULT_DATA_DIR
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    selected = tuple(datasets) if datasets else DATASET_ORDER

    receipts: dict[str, dict[str, Any]] = {}
    for ds_name in selected:
        if ds_name not in DATASET_MANIFEST:
            raise ValueError(f"Unknown dataset {ds_name!r}; expected one of {DATASET_ORDER}")
        spec = DATASET_MANIFEST[ds_name]
        dest = target_dir / spec.expected_filename
        source_origin = "cached_existing"
        source_url: str | None = None

        if ds_name == "locomo":
            if force or not dest.exists():
                source_url = _download_first_reachable(LOCOMO_URLS, dest)
                if source_url is None:
                    raise RuntimeError(f"Failed to download LoCoMo from {LOCOMO_URLS}")
                source_origin = "downloaded_public"
        elif ds_name == "longmemeval_s":
            if force or not dest.exists():
                source_url = _download_first_reachable(LONGMEMEVAL_URLS, dest)
                if source_url is None:
                    raise RuntimeError(f"Failed to download LongMemEval-S from {LONGMEMEVAL_URLS}")
                source_origin = "downloaded_public"
        elif ds_name == "stulife":
            if force or not dest.exists():
                source_url = _download_first_reachable(STULIFE_URLS, dest)
                if source_url is not None:
                    source_origin = "downloaded_public"
                elif generate_missing:
                    generate_stulife_far_recall(dest, count=200, seed=seed)
                    source_origin = "generated_schema_matched"
                else:
                    raise RuntimeError(
                        f"Failed to download StuLife from {STULIFE_URLS}; pass --generate-missing to build schema-matched split."
                    )
        elif ds_name == "kurv_multiplayer_bitemporal":
            if force or not dest.exists():
                generate_kurv_multiplayer_bitemporal(dest, count=200, seed=seed)
                source_origin = "generated_schema_matched"
        elif ds_name == "kurv_epistemic_rot_v2":
            if force or not dest.exists():
                from datasets.kurv_epistemic_rot_v2 import generate_kurv_epistemic_rot_v2

                generate_kurv_epistemic_rot_v2(dest, count=120, seed=seed)
                source_origin = "kurv_epistemic_rot_v2_generated"

        receipts[ds_name] = {
            "path": str(dest),
            "sha256": sha256_file(dest),
            "bytes": dest.stat().st_size,
            "source_origin": source_origin,
            "source_url": source_url,
        }

    manifest_path = target_dir / "fetch_receipt.json"
    summary = {
        "schema_version": "cleanroom-bench/public-dataset-fetch/v1",
        "data_dir": str(target_dir),
        "datasets": receipts,
    }
    manifest_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and cache clean-room public datasets.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Target cache dir (default CLEANROOM_BENCH_DATA_DIR or datasets/public).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASET_ORDER,
        default=list(DATASET_ORDER),
        help="Datasets to fetch or generate.",
    )
    parser.add_argument(
        "--generate-missing",
        action="store_true",
        help="Generate deterministic 200-Q schema-matched StuLife split if public URL is unreachable.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download or regenerate even if cached.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed for generators.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = parser.parse_args(argv)

    result = fetch_all_datasets(
        data_dir=args.data_dir,
        datasets=args.datasets,
        generate_missing=args.generate_missing,
        force=args.force,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
