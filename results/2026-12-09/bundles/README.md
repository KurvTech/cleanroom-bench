---
license: apache-2.0
task_categories:
  - question-answering
language:
  - en
size_categories:
  - 10K<n<100K
tags:
  - agent-memory
  - cleanroom-bench
  - locomo
  - longmemeval
  - qmembench
  - security-injection
  - leaderboard
  - bitemporal
  - evaluation
pretty_name: Temmo ClaimDB Clean-Room Agent Memory Evaluation Results (Dec 2026)
configs:
  - config_name: default
    data_files:
      - split: eval
        path: "*/predictions.jsonl"
---

# Temmo and Temmo ClaimDB Clean-Room Agent Memory Evaluation Results (`KurvTech/temmo-cleanroom-eval-results`)

Sanitized per-question predictions, statistical receipts, and 5-second standalone verifiers for **Temmo** and **Temmo ClaimDB** from our bootstrapped zero-emulator evaluation suite (`KurvTech/cleanroom-bench`).

> **Expanded HuggingFace Hub Dataset Card:** See [`HF_DATASET_CARD.md`](HF_DATASET_CARD.md) for per-bundle YAML `configs:`, full 16-column v1 legacy and 19-column v2 nullable governance schema documentation (`tenant_leak_applicable`, `conflict_preserved_applicable`), Dec 25-27 Modal H100 billing and Symmetric Injection Round 3 summaries, `locomo10.json` (`79fa87e9`) erratum, and dry-run-first `huggingface-cli upload` commands.

- **Live visual dashboard and charts:** https://temmo.run/benchmarks/
- **Full technical benchmark report and interactive `fp=0` auditor:** https://temmo.run/benchmarks/report/
- **Machine-readable verification manifest:** https://temmo.run/benchmarks/receipts/manifest.json
- **Evaluation harness and code repository:** https://github.com/KurvTech/cleanroom-bench
- **Engineering blog posts (`https://kenby.ai/blog/`):**
  - [Why agent memory benchmarks mislead teams](https://kenby.ai/blog/why-agent-memory-benchmarks-mislead-teams/)
  - [Why our benchmark gate rejected our best score](https://kenby.ai/blog/why-our-benchmark-gate-rejected-our-best-score/)
  - [Permissions before ranking](https://kenby.ai/blog/permissions-before-ranking/)
  - [Memory that checks the world](https://kenby.ai/blog/memory-that-checks-the-world/)

## Quick load (Python)

Load any bundle directly with HuggingFace `datasets` or plain Python:

```python
from datasets import load_dataset

# Load all 18 verified bundles (11,413 rows)
ds_all = load_dataset("KurvTech/temmo-cleanroom-eval-results", split="eval")

# Or load a single bundle directly
ds = load_dataset(
    "KurvTech/temmo-cleanroom-eval-results",
    data_files="longmemeval-100-claude-sonnet46/predictions.jsonl",
    split="train",
)
print(len(ds_all), len(ds), ds[0].keys())
```

## Evaluation axes and live-LLM control suites

In addition to public conversational recall (**Axis 1:** `LoCoMo10` and `LongMemEval-S`), the companion report and `manifest.json` record receipts across four governance axes and two live-LLM control suites:

- **Axis 2 -- `Kurv-Epistemic-Rot-Bench v2` (`f4e25d96`, `9b18f4de`, `20042fe6`, `9835f290`, `d6fb4488`, `d36b89e3`, `d6914973`, `914b4599`):** `120`-Q, `40`-session, `10`-tenant synthetic structured-metadata compliance suite testing out-of-order point-in-time (`as-of`) replay, explicit conflict preservation, write-time trust validation, and tenant-scoped isolation (`S6`) across 6 real zero-telemetry OSS peers (`mem0ai 2.2.1`, `graphiti-core 0.32.1`, `cognee 1.6.12`, `neo4j-agent-memory 0.8.0`, `Hindsight v1.3.0`, `mnemosyne-memory 4.0.0`), native cloud baselines, and local RTX 4090 GPU.
- **Axis 5 -- Coding Handoff Control (`ba6124f3`):** Multi-agent release handoff evaluation pairing Temmo ClaimDB against a steelmanned `Scoped Versioned SQL + Search` baseline (`100%` tenant isolation).
- **Live-LLM Cross-Project Taste Transfer (`bb70a1de`) and Memory-Tax / Memory-Trap Control Suite (`d816fd3a`):** `240` + `480` live `gpt-4.1-mini` calls (`$0.1063` total) demonstrating `100.0%` clean cross-project taste transfer (`0/60` secret/detail leaks, `0/60` narrow-rule spillover, exact binomial McNemar `p = 1.73472e-18`, `b=60, c=0`) and `100.0%` (`120/120`, `0/30` unsafe production shortcut spillover, exact binomial McNemar `p <= 6.77626e-21`, `b >= 68, c = 0`) across static, dynamic `as-of`, poisoning, and shortcut-spillover panels.

## Evaluation discipline and zero-tuning disclosure

1. **Cold-start isolation:** Every arm starts from an empty temporary store (`initial_claims = 0`, `initial_memories = 0`), ingests conversation turns sequentially in chronological order (`temperature = 0.0`), and runs with outbound third-party telemetry blocked.
2. **Zero synthetic vendor emulators:** Every peer memory system comparison executes that project's real installed OSS package (`mem0ai 2.2.1`, `graphiti-core 0.32.1`, `cognee 1.6.12`, `neo4j-agent-memory 0.8.0`, `Hindsight v1.3.0`, `mnemosyne-memory 4.0.0`) or unmodified external harness (`supermemoryai/memorybench`, `prompt_overrides=false`).
3. **Self-contained local container scope:** To guarantee deterministic, zero-network reproducibility inside isolated containers (loopback plus pinned LLM provider only), the self-contained local clean-room tier only runs OSS packages that execute end-to-end without external vendor cloud endpoints. Hosted cloud tiers and cloud-coupled pipelines such as `memori 3.3.6` (whose default `AdvancedAugmentation` extraction path sends requests to `api.memorilabs.ai` even with local SQLite) are outside this self-contained container tier; `mnemosyne-memory 4.0.0 + sqlite-vec 0.1.9` was evaluated for the self-contained local SQLite tier.
4. **Zero tuning on benchmark Q&A examples:** We performed zero prompt tuning or example-specific fitting on LoCoMo10 or LongMemEval-S questions. Every result is validated across cloud and local reader tiers (`gpt-5.4-nano`, `gpt-4o-mini`, `gpt-4.1-mini`, `gpt-5`, `claude-haiku-4-5`, `claude-sonnet-4-6`, and local RTX 4090 `Qwen3.5-9B`).
5. **Deterministic abstention verification (`fp = 0` on factual answers):** Every bundle below passed `regrade_predictions.py` with `0` detected factual-abstention false positives under `strict_abstention_judge_guard` (blocking pure refusals from receiving credit on concrete factual questions).

## Included verified bundles (18 bundles, 11,413 sanitized rows, all `[OK] fp = 0`)

| Bundle folder | Suite and scope | Reader model | Rows | `predictions.jsonl` SHA-256 (prefix) | Headline result |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `longmemeval-100-claude-sonnet46/` | Official `LongMemEval-S` 100-Q (`c0dc3529`, `prompt_overrides=false`) | `claude-sonnet-4-6` | 100 | `b34dd8e8` | Temmo ClaimDB `91.00%` (`64/64` single-session-user, `6/6` abstention, `21/30` multi-session, `$5.46`) |
| `longmemeval-500-openai-gpt41-mini/` | Full `500-Q` Official `LongMemEval-S` (`105e08ac`, `prompt_overrides=false`) | `gpt-4.1-mini` | 500 | `cdfd0302` | Temmo ClaimDB `70.00%` Strict `fp=0` (`350/500`; `351/500 = 70.20%` raw external judge, guard caught 1 FP on `73d42213`, `$3.46`) |
| `locomo-497-real-mem0-vs-claimdb/` | Matched 497-Q 3-conv LoCoMo10 (`b29680b7` / `441f6fb6`, `mem0ai 2.2.1`) | `gpt-4.1-mini` | 994 | `15e5f5e8` | Temmo ClaimDB `77.46%` (`385/497`) Strict / `87.73%` Comp (`93.77%` Std) vs `mem0ai 2.2.1` `67.40%` (`335/497` archived; initial `332/497 = 66.80%`) / `80.28%` (`80.52%` Std), exact McNemar `p = 7.67177e-5` (`b=103, c=53`) |
| `locomo-100-real-graphiti-vs-claimdb/` | Equal-footing `conv-26` (`5caecb6c` / `4ae7f2e4`, `graphiti-core 0.32.1`) | `gpt-4.1-mini` | 200 | `47d6ded8` | Temmo ClaimDB `84.0%` (`84/100`) Strict / `94.0%` Comp vs `graphiti-core 0.32.1` `53.0%` (`53/100` archived; initial `52/100 = 52.0%`) / `74.0%` (`p = 1.23313e-7`, `b=34, c=3`) |
| `locomo-100-real-cognee-vs-claimdb/` | Equal-footing `conv-26` (`43507872` / `48285948`, `cognee 1.6.12`) | `gpt-4.1-mini` | 200 | `07170b48` | Temmo ClaimDB `80.0%` (`80/100` archived; `79.0%` live) Strict / `95.0%` Comp vs `cognee 1.6.12` `65.0%` / `82.0%` (`p = 0.00813006`, `b=22, c=7`) |
| `locomo-100-real-neo4j-vs-claimdb/` | Equal-footing `conv-26` (`8ae8a162` / `aedcaae7`, `neo4j-agent-memory 0.8.0`) | `gpt-4.1-mini` | 200 | `31355cfd` | Temmo ClaimDB `84.0%` (`84/100` archived; `82.0%` live) Strict / `94.0%` Comp vs `neo4j-agent-memory 0.8.0` `79.0%` / `91.0%` (`p = 0.404873`, `b=14, c=9`, inconclusive) |
| `locomo-100-real-mnemosyne-vs-claimdb/` | Equal-footing `conv-26` (`bd52f970` / `4c632532`, `mnemosyne-memory 4.0.0`) | `gpt-4.1-mini` | 200 | `7d6f18eb` | Temmo ClaimDB `84.0%` (`84/100`) Strict / `96.0%` Comp vs `mnemosyne-memory 4.0.0` `60.0%` (`60/100` archived; `59.0%` live) / `76.0%` (`$0.056` Mnemosyne spend, `p = 3.85582e-5`, `b=29, c=5`) |
| `locomo-full1986-gpt54nano/` | Official LoCoMo10 uncapped (1,540 Std + 446 Adv; see upstream category-swap erratum) | `gpt-5.4-nano` | 3,972 | `d5402428` | Temmo ClaimDB `66.57%` (`1,322/1,986`, `$2.28`) vs Raw `57.35%` (`1,139/1,986`, `$4.20`), `+9.21 pp` (`p = 2.71048e-13`, `b=406, c=223`; Temporal `73.21%` vs `36.76%`, Multi-Hop `30.50%` vs `37.23%`) |
| `locomo-paired-200-gpt41mini/` | Paired 200-Q frozen dual-judge audit (`64c80917`) | `gpt-4.1-mini` | 400 | `21811ab7` | Archived Temmo ClaimDB `82.0%` (`164/200`) vs Raw `78.5%` (`157/200`, `b=24, c=17`, exact McNemar `p = 0.348889`); dual-regrade `84.0%` Strict / `91.5%` Comp (`87.2%` Adv) vs Raw `77.5%` / `84.0%` (`94.8%` Std / `48.9%` Adv) |
| `locomo-100-real-mem0-vs-claimdb/` | Equal-footing `conv-26` (100 Qs, real `mem0ai 2.2.1` OSS) | `gpt-4.1-mini` | 200 | `becfb6e0` | Temmo ClaimDB `81.0%` (`81/100` archived; `80.0%` live) Strict / `92.0%` Comp vs `mem0ai 2.2.1` `53.0%` (`53/100` archived; `52.0%` live) / `73.0%` (`94.4%` single-hop tie, `p = 8.36458e-6`, `b=34, c=6`) |
| `locomo-200-gpt5/` | Balanced 200-Q flagship frontier parity (`5edfc113`) | `gpt-5` | 200 | `792a2dd5` | Temmo ClaimDB `80.50%` (`161/200` archived; `81.0%` live) Strict / `92.81%` Comp Std (`100%` temporal under 14-day tolerance, `0` empty outputs) |
| `locomo-200-claude-haiku45/` | Paired 200-Q cross-family Anthropic check (`70913194`) | `claude-haiku-4-5` | 400 | `76913bff` | Temmo ClaimDB `80.5%` (`161/200`, `50%` EM, `8.9%` halluc) vs Raw `83.0%` (`166/200`, `39%` EM, `37.8%` halluc, `p = 0.499560`, `b=15, c=20`) |
| `locomo-1726-gpt41mini/` | All-10-conversation sweep (200 Qs/conv cap, `df742a7c`) | `gpt-4.1-mini` | 1,726 | `91e0679a` | Temmo ClaimDB `73.35%` (`1,266/1,726` archived; `73.58%` live) Strict / `87.70%` Comp Std (`84.41%` overall, single-arm bundle) |
| `locomo-1726-gpt4omini/` | All-10-conversation sweep (200 Qs/conv cap, `03050934`) | `gpt-4o-mini` | 1,726 | `ce97b130` | Temmo ClaimDB `70.92%` Strict / `80.65%` Comp All (`$3.85` total) |
| `locomo-100-local-gpu-qwen35-9b/` | Sovereign local RTX 4090 GPU (`$0.00` gen API, `f27ef0e8`) | `Qwen3.5-9B` + `LiquidAI/d1-3B` | 100 | `8a9fb37f` | Temmo ClaimDB `74.0%` latest (`70.0%` vs `59.0%` Raw in paired `2aa9ad62`) |
| `longmemeval-100-openai-gpt41-mini/` | OpenAI `LongMemEval-S` 100-Q (`ee82bcf9`) | `gpt-4.1-mini` | 100 | `7af67fb5` | Temmo ClaimDB `82.0%` Strict (`92.19%` single-session-user, `100.0%` abstention, `$0.49`) |
| `longmemeval-100-openai-gpt5/` | OpenAI `LongMemEval-S` 100-Q (`9a2c3802`) | `gpt-5` | 100 | `0450561a` | Temmo ClaimDB `81.0%` Strict (`93.75%` single-session-user, `100.0%` abstention, `0` empty outputs) |
| `longmemeval-95-claude-haiku45/` | Official `longmemeval_s_cleaned.json` cross-family slice | `claude-haiku-4-5` | 95 | `fff473f2` | Temmo ClaimDB `81.05%` Judge (`66.32%` EM, `0` cross-tenant leak, `0` hallucination, `1.0000` conflict preservation) |

## Additional peer receipts in `manifest.json`

- **Official `Hindsight v1.3.0` (MIT) (`a368440b` / `c99b1e30`, `d36b89e3`):** Matched LoCoMo10 `conv-26` (`84.0%` vs `69.0%` Strict, `93.0%` vs `86.0%` Comp, `p = 0.0056`, `2.6s` vs `5.0s` p50) and Axis 2 (`90.83%` vs `71.67%` Judge, `85.00%` vs `47.50%` Strict, `0/30` vs `25/30` S6 leaks, `0/30` vs `14/30` write poisoning, `p = 0.000794`).

## Verify offline in 5 seconds (zero dependencies)

Each subfolder ships its own standalone Python standard-library verifier (`regrade_predictions.py`) that checks the `predictions.jsonl` SHA-256 digest, recomputes Wilson 95% confidence intervals and paired two-sided McNemar p-values, and audits `fp = 0`:

```bash
for dir in */; do
  if [ -f "${dir}regrade_predictions.py" ]; then
    echo "=== ${dir} ==="
    python3 "${dir}regrade_predictions.py"
  fi
done
```

## Bring your own judge or official adapter

Archived Dec 9-10 v1 bundles preserve the scrubbed 16-column read-only schema (`suite`, `example_id`, `category`, `arm`, `model`, `judge_model`, `expected_answer`, `prediction`, `judge_correct`, `exact_match`, `token_f1`, `tenant_leak`, `conflict_preserved`, `latency_ms`, `total_tokens`, `usd_cost`; `0` leaks on Temmo ClaimDB isolation suites). Newly exported v2 bundles (`cleanroom-prediction-bundle/v2`) add `answer_containment`, `tenant_leak_applicable`, and `conflict_preserved_applicable` with nullable `tenant_leak` and `conflict_preserved` flags so recall-only rows never hardcode unexecuted governance checks. Re-score any bundle with your own judge prompt or open an official adapter PR on `KurvTech/cleanroom-bench` (`Mem0`, `Zep / Graphiti`, `Cognee`, `Neo4j`, `Hindsight`, `Mnemosyne`, `Supermemory`, `Letta`, and any other peer memory system welcome under identical cold-start rules).

## Citation

If you use this dataset or `KurvTech/cleanroom-bench`, cite this repository:

```bibtex
@misc{sharma2026cleanroom,
  title        = {KurvTech Clean-Room Agent Memory Evaluation Suite \& Dataset},
  author       = {Sharma, Archit},
  year         = {2026},
  month        = dec,
  license      = {Apache-2.0},
  url          = {https://github.com/KurvTech/cleanroom-bench},
  howpublished = {Code: \url{https://github.com/KurvTech/cleanroom-bench}; Dataset: \url{https://huggingface.co/datasets/KurvTech/temmo-cleanroom-eval-results}; Dashboard: \url{https://temmo.run/benchmarks/}}
}
```

**Acknowledgments:** This dataset builds on public benchmarks and tooling from [LoCoMo](https://aclanthology.org/2024.acl-long.747/) (Maharana et al., ACL 2024), [LongMemEval](https://arxiv.org/abs/2410.10813) (Wu et al., ICLR 2025), and [supermemoryai/memorybench](https://github.com/supermemoryai/memorybench).
Full upstream citation entries are preserved in [CITATION.cff](https://github.com/KurvTech/cleanroom-bench/blob/main/CITATION.cff).
