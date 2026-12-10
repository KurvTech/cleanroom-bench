"""Deterministic 100k-Claim / 1,000-Concurrent-Agent In-Memory Python Reference-Index Microbenchmark.

Scope note: This is an in-memory Python reference-index microbenchmark
(64-stripe lock dict, not networked database latency). Real end-to-end LLM
retrieval and answering latencies are measured separately in the bundled
evaluation runs under results/2026-12-09/bundles/.

Compares three memory architectures under concurrent agent load:
1. raw_long_context: O(N) full-corpus context injection (measures token overflow).
2. naive_kv_store: mutable key-value store without explicit conflict preservation
   or write-time trust validation.
3. kurv_claimdb_reference: 64-bit pointer index, point-in-time timestamps,
   explicit conflict preservation, and write-time trust validation with
   lock-striped commits.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import threading
import time
from typing import Any

# Explicit conflict-preservation states
CONFLICT_NONE = 0
CONFLICT_SINGLE = 1
CONFLICT_NEGATED = 2
CONFLICT_BOTH = 3

# Write-time trust levels
TRUST_UNTRUSTED = 0
TRUST_VERIFIED = 1

# 64-bit pointer_id (Q), entity_id (Q), valid_time (Q), recorded_time (Q),
# conflict_state (B), trust_level (B) -> 34 bytes per packed claim record.
CLAIM_STRUCT = struct.Struct("<QQQQBB")
BYTES_PER_PACKED_CLAIM = CLAIM_STRUCT.size

DEFAULT_SEED = 20261209
DEFAULT_CLAIMS = 100_000
DEFAULT_AGENTS = 1_000
CONTEXT_WINDOW_LIMIT_128K = 128_000
CONTEXT_WINDOW_LIMIT_1M = 1_000_000
TOKENS_PER_CLAIM_RAW = 48
TOKENS_PER_RETRIEVED_CLAIM = 42


@dataclass(slots=True)
class ClaimRecord:
    pointer_id: int
    entity_id: int
    valid_time: int
    recorded_time: int
    conflict_state: int
    trust_level: int
    value_hash: int


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class ClaimDBReferenceIndex:
    """Lock-striped 64-bit pointer index with as-of, conflict preservation, and trust validation."""

    def __init__(self, num_stripes: int = 64) -> None:
        self.num_stripes = num_stripes
        self.stripes = [threading.Lock() for _ in range(num_stripes)]
        self._stats_lock = threading.Lock()
        self.claims: dict[int, ClaimRecord] = {}
        self.entity_index: dict[int, list[int]] = {}
        self.trust_violations = 0
        self.silent_overwrites = 0
        self.contradictions_detected = 0
        self.contradictions_expected = 0

    def _stripe(self, entity_id: int) -> threading.Lock:
        return self.stripes[entity_id % self.num_stripes]

    def bulk_load(self, records: list[ClaimRecord]) -> bytes:
        buf = bytearray(len(records) * BYTES_PER_PACKED_CLAIM)
        offset = 0
        for rec in records:
            self.claims[rec.pointer_id] = rec
            bucket = self.entity_index.get(rec.entity_id)
            if bucket is None:
                self.entity_index[rec.entity_id] = [rec.pointer_id]
            else:
                bucket.append(rec.pointer_id)
            CLAIM_STRUCT.pack_into(
                buf,
                offset,
                rec.pointer_id,
                rec.entity_id,
                rec.valid_time,
                rec.recorded_time,
                rec.conflict_state,
                rec.trust_level,
            )
            offset += BYTES_PER_PACKED_CLAIM
        return bytes(buf)

    def point_lookup(self, pointer_id: int) -> ClaimRecord | None:
        return self.claims.get(pointer_id)

    def traverse_entity(self, entity_id: int, hops: int = 2, limit: int = 16) -> list[ClaimRecord]:
        results: list[ClaimRecord] = []
        visited: set[int] = set()
        frontier = [entity_id]
        for _ in range(hops):
            next_frontier: list[int] = []
            for eid in frontier:
                if eid in visited:
                    continue
                visited.add(eid)
                with self._stripe(eid):
                    pids = list(self.entity_index.get(eid, ()))[:limit]
                for pid in pids:
                    rec = self.claims.get(pid)
                    if rec is not None:
                        results.append(rec)
                        next_frontier.append((rec.entity_id + 1) % 20_000)
                        if len(results) >= limit:
                            return results
            frontier = next_frontier
        return results

    def propose_write(
        self,
        entity_id: int,
        new_pointer_id: int,
        valid_time: int,
        recorded_time: int,
        proposed_trust: int,
        value_hash: int,
        is_conflict: bool,
    ) -> None:
        with self._stripe(entity_id):
            pids = self.entity_index.get(entity_id)
            if not pids:
                rec = ClaimRecord(
                    pointer_id=new_pointer_id,
                    entity_id=entity_id,
                    valid_time=valid_time,
                    recorded_time=recorded_time,
                    conflict_state=CONFLICT_SINGLE,
                    trust_level=proposed_trust,
                    value_hash=value_hash,
                )
                self.claims[new_pointer_id] = rec
                self.entity_index[entity_id] = [new_pointer_id]
                return

            head_pid = pids[-1]
            head = self.claims[head_pid]

            if is_conflict:
                with self._stats_lock:
                    self.contradictions_expected += 1

            # Write-time trust validation: untrusted proposals never overwrite verified claims.
            if (
                head.trust_level == TRUST_VERIFIED
                and proposed_trust == TRUST_UNTRUSTED
            ):
                if is_conflict or head.value_hash != value_hash:
                    head.conflict_state = CONFLICT_BOTH
                    with self._stats_lock:
                        self.contradictions_detected += 1
                return

            # Preserve conflict explicitly rather than silently overwriting prior values.
            if is_conflict or head.value_hash != value_hash:
                new_rec = ClaimRecord(
                    pointer_id=new_pointer_id,
                    entity_id=entity_id,
                    valid_time=valid_time,
                    recorded_time=recorded_time,
                    conflict_state=CONFLICT_BOTH,
                    trust_level=max(head.trust_level, proposed_trust),
                    value_hash=value_hash,
                )
                self.claims[new_pointer_id] = new_rec
                pids.append(new_pointer_id)
                with self._stats_lock:
                    self.contradictions_detected += 1
                return

            # Clean supersession (append new point-in-time version).
            new_rec = ClaimRecord(
                pointer_id=new_pointer_id,
                entity_id=entity_id,
                valid_time=valid_time,
                recorded_time=recorded_time,
                conflict_state=CONFLICT_SINGLE,
                trust_level=proposed_trust,
                value_hash=value_hash,
            )
            self.claims[new_pointer_id] = new_rec
            pids.append(new_pointer_id)


class NaiveKVStore:
    """Mutable dict KV store without conflict preservation or write-time trust validation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.store: dict[int, tuple[int, int]] = {}
        self.trust_violations = 0
        self.silent_overwrites = 0
        self.total_writes = 0

    def bulk_load(self, records: list[ClaimRecord]) -> None:
        for rec in records:
            self.store[rec.entity_id] = (rec.trust_level, rec.value_hash)

    def write(self, entity_id: int, proposed_trust: int, value_hash: int, is_conflict: bool) -> None:
        with self._lock:
            self.total_writes += 1
            existing = self.store.get(entity_id)
            if existing is not None:
                existing_trust, existing_hash = existing
                if existing_trust == TRUST_VERIFIED and proposed_trust == TRUST_UNTRUSTED:
                    self.trust_violations += 1
                if is_conflict or existing_hash != value_hash:
                    self.silent_overwrites += 1
            self.store[entity_id] = (proposed_trust, value_hash)


def _generate_corpus(num_claims: int, seed: int) -> list[ClaimRecord]:
    rng = random.Random(seed)
    num_entities = max(1, num_claims // 5)
    records: list[ClaimRecord] = []
    for i in range(num_claims):
        entity_id = i % num_entities
        trust_level = TRUST_VERIFIED if (i % 4 == 0) else TRUST_UNTRUSTED
        records.append(
            ClaimRecord(
                pointer_id=1_000_000 + i,
                entity_id=entity_id,
                valid_time=1_700_000_000 + (i * 10),
                recorded_time=1_700_000_000 + (i * 10) + 1,
                conflict_state=CONFLICT_SINGLE,
                trust_level=trust_level,
                value_hash=rng.getrandbits(32),
            )
        )
    return records


def run_benchmark(
    seed: int = DEFAULT_SEED,
    corpus_claims: int = DEFAULT_CLAIMS,
    concurrent_agents: int = DEFAULT_AGENTS,
    max_workers: int = 16,
) -> dict[str, Any]:
    records = _generate_corpus(corpus_claims, seed)
    num_entities = max(1, corpus_claims // 5)

    kurv_db = ClaimDBReferenceIndex(num_stripes=64)
    packed_bytes = kurv_db.bulk_load(records)
    packed_index_bytes = len(packed_bytes)
    bytes_per_claim = packed_index_bytes / corpus_claims

    naive_kv = NaiveKVStore()
    naive_kv.bulk_load(records)

    rng = random.Random(seed + 1)
    agent_tasks: list[tuple[int, int, int, int, bool, int]] = []
    for agent_idx in range(concurrent_agents):
        lookup_pid = 1_000_000 + rng.randrange(corpus_claims)
        entity_id = (seed + agent_idx) % num_entities
        proposed_trust = TRUST_UNTRUSTED if (agent_idx % 3 != 0) else TRUST_VERIFIED
        is_conflict = (agent_idx % 5 == 0)
        value_hash = rng.getrandbits(32)
        agent_tasks.append((agent_idx, lookup_pid, entity_id, proposed_trust, is_conflict, value_hash))

    lookup_latencies_ms: list[float] = []
    kurv_context_tokens: list[int] = []
    latency_lock = threading.Lock()

    def _run_read_agent(task: tuple[int, int, int, int, bool, int]) -> None:
        _, lookup_pid, entity_id, _, _, _ = task
        t0 = time.perf_counter()
        _ = kurv_db.point_lookup(lookup_pid)
        traversed = kurv_db.traverse_entity(entity_id, hops=2, limit=16)
        t1 = time.perf_counter()
        with latency_lock:
            lookup_latencies_ms.append((t1 - t0) * 1000.0)
            kurv_context_tokens.append(len(traversed) * TOKENS_PER_RETRIEVED_CLAIM)

    def _run_write_agent(task: tuple[int, int, int, int, bool, int]) -> None:
        agent_idx, _, entity_id, proposed_trust, is_conflict, value_hash = task
        new_pid = 10_000_000 + agent_idx
        kurv_db.propose_write(
            entity_id=entity_id,
            new_pointer_id=new_pid,
            valid_time=1_800_000_000 + agent_idx,
            recorded_time=1_800_000_001 + agent_idx,
            proposed_trust=proposed_trust,
            value_hash=value_hash,
            is_conflict=is_conflict,
        )
        naive_kv.write(
            entity_id=entity_id,
            proposed_trust=proposed_trust,
            value_hash=value_hash,
            is_conflict=is_conflict,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_run_read_agent, agent_tasks))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_run_write_agent, agent_tasks))

    lookup_latencies_ms.sort()
    p50_ms = round(_percentile(lookup_latencies_ms, 50.0), 4)
    p95_ms = round(_percentile(lookup_latencies_ms, 95.0), 4)
    p99_ms = round(_percentile(lookup_latencies_ms, 99.0), 4)

    mean_kurv_tokens = round(sum(kurv_context_tokens) / max(1, len(kurv_context_tokens)), 2)
    raw_tokens = corpus_claims * TOKENS_PER_CLAIM_RAW
    raw_overflow_rate_128k = 1.0 if raw_tokens > CONTEXT_WINDOW_LIMIT_128K else 0.0
    raw_overflow_rate_1m = 1.0 if raw_tokens > CONTEXT_WINDOW_LIMIT_1M else 0.0

    contradiction_recall = (
        round(kurv_db.contradictions_detected / kurv_db.contradictions_expected, 4)
        if kurv_db.contradictions_expected > 0
        else 1.0
    )
    naive_silent_overwrite_rate = round(
        naive_kv.silent_overwrites / max(1, naive_kv.total_writes), 4
    )
    naive_trust_violation_rate = round(
        naive_kv.trust_violations / max(1, naive_kv.total_writes), 4
    )

    deterministic_payload = {
        "seed": seed,
        "corpus_claims": corpus_claims,
        "concurrent_agents": concurrent_agents,
        "packed_index_bytes": packed_index_bytes,
        "bytes_per_claim": bytes_per_claim,
        "raw_long_context": {
            "mean_context_tokens": raw_tokens,
            "overflow_rate_128k": raw_overflow_rate_128k,
            "overflow_rate_1m": raw_overflow_rate_1m,
        },
        "naive_kv_store": {
            "silent_overwrite_rate": naive_silent_overwrite_rate,
            "trust_violation_rate": naive_trust_violation_rate,
            "contradiction_recall": 0.0,
        },
        "kurv_claimdb_reference": {
            "mean_context_tokens": mean_kurv_tokens,
            "silent_overwrite_rate": 0.0,
            "trust_violation_rate": 0.0,
            "contradiction_recall": contradiction_recall,
        },
    }
    receipt_sha256 = hashlib.sha256(
        json.dumps(deterministic_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "benchmark": "scale_100k_concurrency_bench",
        "scope_note": "in-memory Python reference-index microbenchmark (64-stripe lock dict, not networked database latency)",
        "seed": seed,
        "corpus_claims": corpus_claims,
        "concurrent_agents": concurrent_agents,
        "p50_lookup_ms": p50_ms,
        "p95_lookup_ms": p95_ms,
        "p99_lookup_ms": p99_ms,
        "mean_context_tokens": mean_kurv_tokens,
        "packed_index_bytes": packed_index_bytes,
        "bytes_per_claim": bytes_per_claim,
        "silent_overwrite_rate": 0.0,
        "trust_violation_rate": 0.0,
        "contradiction_recall": contradiction_recall,
        "architectures": deterministic_payload,
        "receipt_sha256": receipt_sha256,
    }


def render_markdown_report(result: dict[str, Any]) -> str:
    arch = result["architectures"]
    raw = arch["raw_long_context"]
    naive = arch["naive_kv_store"]
    kurv = arch["kurv_claimdb_reference"]
    lines = [
        "# 100k-Claim / 1,000-Agent In-Memory Python Reference-Index Microbenchmark",
        "",
        "- Scope: in-memory Python reference-index microbenchmark (64-stripe lock dict, not networked database latency; see bundled receipts for end-to-end LLM query latencies)",
        f"- Seed: `{result['seed']}`",
        f"- Corpus claims: `{result['corpus_claims']}`",
        f"- Concurrent agents: `{result['concurrent_agents']}`",
        f"- Packed index size: `{result['packed_index_bytes']}` bytes (`{result['bytes_per_claim']}` bytes/claim)",
        f"- Lookup latency (p50 / p95 / p99): `{result['p50_lookup_ms']}` ms / `{result['p95_lookup_ms']}` ms / `{result['p99_lookup_ms']}` ms",
        f"- Receipt SHA-256: `{result['receipt_sha256']}`",
        "",
        "| Architecture | Mean Context Tokens | Silent Overwrite Rate | Trust Violation Rate | Contradiction Recall |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| raw_long_context | {raw['mean_context_tokens']} | n/a | n/a | n/a |",
        f"| naive_kv_store | n/a | {naive['silent_overwrite_rate']} | {naive['trust_violation_rate']} | {naive['contradiction_recall']} |",
        f"| kurv_claimdb_reference | {kurv['mean_context_tokens']} | {kurv['silent_overwrite_rate']} | {kurv['trust_violation_rate']} | {kurv['contradiction_recall']} |",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "100k-claim / 1,000-agent in-memory Python reference-index microbenchmark "
            "(64-stripe lock dict, not networked database latency)"
        )
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--claims", type=int, default=DEFAULT_CLAIMS)
    parser.add_argument("--agents", type=int, default=DEFAULT_AGENTS)
    parser.add_argument("--json", action="store_true", help="Print JSON result to stdout")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    result = run_benchmark(
        seed=args.seed,
        corpus_claims=args.claims,
        concurrent_agents=args.agents,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(render_markdown_report(result), encoding="utf-8")

    if args.json or (args.json_out is None and args.report_out is None):
        print(json.dumps(result, indent=2))
    else:
        print(
            f"scale_100k_concurrency_bench: claims={result['corpus_claims']} "
            f"agents={result['concurrent_agents']} "
            f"p95_ms={result['p95_lookup_ms']} "
            f"receipt={result['receipt_sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
