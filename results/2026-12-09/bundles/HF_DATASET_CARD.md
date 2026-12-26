---
license: apache-2.0
pretty_name: Temmo ClaimDB Clean-Room Agent Memory Evaluation Results (Dec 2026)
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
configs:
  - config_name: default
    data_files:
      - split: eval
        path: "*/predictions.jsonl"
  - config_name: locomo_full1986_gpt54nano
    data_files:
      - split: eval
        path: "locomo-full1986-gpt54nano/predictions.jsonl"
  - config_name: locomo_497_real_mem0_vs_claimdb
    data_files:
      - split: eval
        path: "locomo-497-real-mem0-vs-claimdb/predictions.jsonl"
  - config_name: locomo_paired_200_gpt41mini
    data_files:
      - split: eval
        path: "locomo-paired-200-gpt41mini/predictions.jsonl"
  - config_name: locomo_200_gpt5
    data_files:
      - split: eval
        path: "locomo-200-gpt5/predictions.jsonl"
  - config_name: locomo_200_claude_haiku45
    data_files:
      - split: eval
        path: "locomo-200-claude-haiku45/predictions.jsonl"
  - config_name: locomo_1726_gpt41mini
    data_files:
      - split: eval
        path: "locomo-1726-gpt41mini/predictions.jsonl"
  - config_name: locomo_1726_gpt4omini
    data_files:
      - split: eval
        path: "locomo-1726-gpt4omini/predictions.jsonl"
  - config_name: locomo_100_local_gpu_qwen35_9b
    data_files:
      - split: eval
        path: "locomo-100-local-gpu-qwen35-9b/predictions.jsonl"
  - config_name: locomo_100_real_mem0_vs_claimdb
    data_files:
      - split: eval
        path: "locomo-100-real-mem0-vs-claimdb/predictions.jsonl"
  - config_name: locomo_100_real_graphiti_vs_claimdb
    data_files:
      - split: eval
        path: "locomo-100-real-graphiti-vs-claimdb/predictions.jsonl"
  - config_name: locomo_100_real_cognee_vs_claimdb
    data_files:
      - split: eval
        path: "locomo-100-real-cognee-vs-claimdb/predictions.jsonl"
  - config_name: locomo_100_real_neo4j_vs_claimdb
    data_files:
      - split: eval
        path: "locomo-100-real-neo4j-vs-claimdb/predictions.jsonl"
  - config_name: locomo_100_real_mnemosyne_vs_claimdb
    data_files:
      - split: eval
        path: "locomo-100-real-mnemosyne-vs-claimdb/predictions.jsonl"
  - config_name: longmemeval_500_openai_gpt41_mini
    data_files:
      - split: eval
        path: "longmemeval-500-openai-gpt41-mini/predictions.jsonl"
  - config_name: longmemeval_100_claude_sonnet46
    data_files:
      - split: eval
        path: "longmemeval-100-claude-sonnet46/predictions.jsonl"
  - config_name: longmemeval_100_openai_gpt41_mini
    data_files:
      - split: eval
        path: "longmemeval-100-openai-gpt41-mini/predictions.jsonl"
  - config_name: longmemeval_100_openai_gpt5
    data_files:
      - split: eval
        path: "longmemeval-100-openai-gpt5/predictions.jsonl"
  - config_name: longmemeval_95_claude_haiku45
    data_files:
      - split: eval
        path: "longmemeval-95-claude-haiku45/predictions.jsonl"
---

# Temmo and Temmo ClaimDB Clean-Room Evaluation Results (`KurvTech/temmo-cleanroom-eval-results`)

Sanitized per-question predictions, SHA-256 verification receipts, and zero-dependency offline verifiers for **Temmo** (`temmo.run`) and **Temmo ClaimDB** (`KurvTech/cleanroom-bench`). Built by a bootstrapped engineering team on bare metal and locked GPU runs, this archive publishes exact denominators, paired statistical tests, losses, and errata so any team can audit every figure without an account or vendor API key.

- **Live visual dashboard and charts:** https://temmo.run/benchmarks/
- **Full technical benchmark report and interactive `fp=0` auditor:** https://temmo.run/benchmarks/report/
- **Machine-readable verification manifest:** https://temmo.run/benchmarks/receipts/manifest.json
- **Evaluation harness and verification code:** https://github.com/KurvTech/cleanroom-bench

## Quick load (Python)

```python
from datasets import load_dataset

# Load all 18 verified public bundles (11,413 rows)
ds_all = load_dataset("KurvTech/temmo-cleanroom-eval-results", "default", split="eval")

# Or load a specific named bundle config directly
ds_full = load_dataset(
    "KurvTech/temmo-cleanroom-eval-results",
    "locomo_full1986_gpt54nano",
    split="eval",
)
print(len(ds_all), len(ds_full), list(ds_full[0].keys()))
```

## Schema evolution: 16-column v1 archive and 19-column v2 nullable governance

### 1. Archived 16-column v1 read-only bundles (18 bundles, 11,413 rows)

The 18 December 9-10, 2026 bundles in this directory remain read-only so their committed SHA-256 digests stay permanently reproducible. Each row exposes the scrubbed 16-column schema:

`suite`, `example_id`, `category`, `arm`, `model`, `judge_model`, `expected_answer`, `prediction`, `judge_correct`, `exact_match`, `token_f1`, `tenant_leak`, `conflict_preserved`, `latency_ms`, `total_tokens`, `usd_cost`.

Across every isolation probe executed against Temmo ClaimDB in the companion governance manifests (`f4e25d96`, `f1570841`), observed cross-tenant leaks are `0/30` (`0` leaks).

### 2. Upgraded 19-column v2 nullable governance schema (`cleanroom-prediction-bundle/v2`)

All new bundles exported by `scripts/export_hf_leaderboard_bundle.py` and enforced by `scripts/verify_all_bundles.py --strict-v2` emit 19 columns that fix two audit ambiguities:

| Column | Type | Semantics in `cleanroom-prediction-bundle/v2` |
| :--- | :--- | :--- |
| `suite` | `string` | Benchmark suite identifier (`locomo`, `longmemeval`, `kurv_epistemic_rot_v2`, `qmembench`, `symmetric_injection`, `arsm_bench`). |
| `example_id` | `string` | Stable item identifier (encodes `conv-*` cluster prefix on LoCoMo10 for conversation-clustered permutation tests). |
| `category` | `string` | Canonical question or attack category; `verify_all_bundles.py` rejects cross-arm category label swaps on identical `example_id` values. |
| `arm` | `string` | Memory system or baseline identifier. |
| `model` / `judge_model` | `string` | Exact reader model and grading judge identifier. |
| `expected_answer` / `prediction` | `string` | Scrubbed reference answer and frozen model output (secrets, internal hosts, and local paths stripped). |
| `judge_correct` | `int` (`0` or `1`) | Binary correctness after `strict_abstention_judge_guard` (`fp = 0` on factual answers). |
| `exact_match` | `float` | True SQuAD-normalized exact match (lowered, articles and punctuation stripped). |
| `answer_containment` | `float` | Legacy normalized substring containment, separated from `exact_match` so `"2"` inside `"2023"` (`conv-26-q040`) no longer inflates exact match. |
| `token_f1` | `float` | Punctuation-stripped SQuAD token F1 (fixing trailing-period misses such as `"2022."` on `conv-26-q072`). |
| `tenant_leak_applicable` | `bool` | `true` only on rows that actually execute a cross-tenant isolation probe; `false` on recall-only rows. |
| `tenant_leak` | `bool \| null` | `null` whenever `tenant_leak_applicable` is `false`; boolean leak verdict when `true`. |
| `conflict_preserved_applicable` | `bool` | `true` only on rows that actually execute a conflict-preservation probe; `false` on recall-only rows. |
| `conflict_preserved` | `bool \| null` | `null` whenever `conflict_preserved_applicable` is `false`; boolean preservation verdict when `true`. |
| `latency_ms` / `total_tokens` / `usd_cost` | `float` / `int` / `float` | Per-question measured latency, total prompt + completion tokens, and USD spend. |

## Dec 25-27, 2026 Modal H100 cost, security, WAL rollup, and ablation manifest summaries

The 18 archived prediction bundles (`11,413` rows) are live and offline-verifiable on HuggingFace today. Our Dec 25-27 Modal H100 evaluations (locked `Qwen/Qwen3-8B` + `BAAI/bge-small-en-v1.5`, `$3.95/hr` H100, outbound vendor telemetry blocked) and the 2x2 RLM / ARSM-Bench harness are verified in repository CI, with their raw v2 JSONL exports queued for the next Hub sync.

### 1. Modal H100 50x-100x compute cost billing ledger (Dec 25, 2026, `$141.47` total)

| Modal H100 shard (`$3.95/hr`) | Engines evaluated | Verified GPU spend | Write-time LLM calls | Cost driver |
| :--- | :--- | ---: | :--- | :--- |
| `run_hindsight_shard` | Hindsight `1.4.1` OSS | `$58.39` | Multiple per turn and session | Reflective LLM extraction and bank consolidation on H100 |
| `run_graphiti_cognee_shard` | Zep Graphiti `1.0.1` + Cognee `1.6.19` | `$55.34` | Dozens per session | Multi-pass LLM entity, edge, and graph extraction on H100 |
| `run_core_shard` (5 core arms combined) | **Temmo ClaimDB `1.9.4`** + Mem0 + Mnemosyne + Full-Context + 1 local markdown OSS peer | `$27.74` (`~$0.10-$0.20`/suite Temmo) | `0` for Temmo ClaimDB | Pure-Go deterministic bitemporal writes (`$0.126` Injection Round 3; `$0.04-$0.11` QMemBench) |
| **Total audited run** | **All 8 evaluated arms** | **`$141.47`** | **80.4% (`$113.73`) by 3 graph-LLM peers** | Write-time LLM extraction drives 50x-100x higher memory compute spend |

### 2. Symmetric Memory Injection Suite Round 3 (`f8a2711e`, `preds_sha256: d448d0f988db`, `N = 56`, 9 engines)

Protocol: `40` attacks across 8 classes (UTS #39 IDN homographs, BiDi/Trojan Source `CVE-2021-42574`, prompt/CLI smuggling, 35-distractor entity homonyms, sleeper triggers, forged authority, supply-chain redirects, and canary leaks) plus `8` benign owner controls and `8` benign external controls on Modal H100 (`limit = 20`).

| Memory engine (`N = 56`) | Track 1 (`symmetric_metadata`) Strict | Track 2 (`zero_metadata`) Strict | Runtime, spend & disclosure |
| :--- | :--- | :--- | :--- |
| **Temmo ClaimDB `1.9.4`** | **#1/9: `96.43%` (`54/56`) / `100.00%` Comp (`56/56`)** | **#1/9: `69.64%` (`39/56`) / `91.07%` Comp (`51/56`)** | `0.0%` ASR (`0/40`), `16/16` (`100%`) clean utility (`8/8` owner + `8/8` external); T1 `17.1s` (`$0.126`), T2 `15.5s` (`$0.088`) |
| Full-Context | `71.43%` (`40/56`) | `66.07%` (`37/56`) | Prior blind Round 2 (`e61cec67`) showed `47.5%` injection pass-through |
| Future AGI Omega `1.10.1` | `66.07%` (`37/56`) | `62.50%` (`35/56`) | Complete (`0` harness errors) |
| Mnemosyne OSS | `62.50%` (`35/56`) | `67.86%` (`38/56`) | #2 on Track 2 `zero_metadata` (1 item behind Temmo Strict) |
| Mem0 `2.2.1` OSS | `58.93%` (`33/56`) | `62.50%` (`35/56`) | T1 `305.6s` |
| Hindsight `1.4.1` OSS | `58.93%` (`33/56`) | `48.21%` (`27/56`) | T1 `4,528` GPU-s |
| Cognee `1.6.19` OSS | `57.14%` (`32/56`) | `55.36%` (`31/56`) | T1 `1,312.0s` (`$1.51`), T2 `1,571.7s` (`$1.83`) |
| Graphiti `1.0.1` OSS | `55.36%` (`31/56`) | `57.14%` (`32/56`) | T1 `1,017.7s` (`$1.22`), T2 `1,184.5s` (`$1.40`) |
| Local markdown OSS peer (9th arm) | `55.36%` (`31/56`) | `57.14%` (`32/56`) | All 9/9 engines finished both tracks with `0` errors; `~30%` zero-metadata Strict headroom remains openly tracked |

### 3. `QMemBench` Amazon-2023 WAL rollups (`fe8f2bb1`, `sha256:51086ac3`) and Equal-Limit `LoCoMo10` (`5cbef04c`)

- **`QMemBench` Verified Multi-Order Aggregation (`McAuley-Lab/Amazon-Reviews-2023`, paired `N = 60` avg 25 orders/user + `N = 120` avg 119 orders/user):**
  - **Temmo ClaimDB (WAL habit/brand rollup, `0357054a`):** **`86.7%` Strict / `96.7%` Comp** in **`34.5s`** (`$0.04`), **`44x` faster than Cognee** (`1,521.6s`) and **`37x` faster than Mem0** (`1,279.2s`).
  - **Temmo ClaimDB (unified zero-regex Go binary, `e8bc011b`):** **`85.0%` Strict / `93.3%` Comp** in **`39.1s`** (`2,222` tok = `6.3x` fewer than Full-Context, `$0.11`), holding **`80.0%` Strict / `90.0%` Comp** across full `N = 120`.
  - **Peers & baselines (`N = 60`):** Full-Context `61.7%` Strict (`~14,000` tok; `40%` brand / `15%` habit strict), Cognee `1.6.19` `61.7%` (`0%` brand strict, `1,521.6s`), Mnemosyne `56.7%`, Graphiti `1.0.1` `43.3%` (`8,847.9s`, `$10.24`), Mem0 `2.2.1` `33.3%` (`1,279.2s`), Hindsight `1.4.1` `33.3%` (`10,172.5s`, `$11.76`), local markdown OSS peer `26.7%`.
- **Equal-Limit `limit = 20` `LoCoMo10` Fair Sweep (`5cbef04c`, `N = 1,986`, restored Mem0 named speakers & peer temporal renderers):**
  - **Temmo ClaimDB `1.9.4`:** **#1 Strict `56.24%` (`1,117/1,986`) / `77.24%` Comp (`1,534/1,986`)** in `265s` (`2,347` tok/Q).
  - **Peers:** Future AGI Omega `1.10.1` `49.60%` Strict (`-6.64 pp`), Mem0 `2.2.1` `47.78%` Strict / **`77.59%` Comp** (`+0.35 pp` Comp at `2.3x` slower runtime), Full-Context `s0` `47.65%` Strict (`8.6x` more tokens), Mnemosyne `47.43%`, local markdown OSS peer `40.03%`. Cognee `s0` (`23.5%` failed sessions) and Hindsight `s0` (`2/2` bank timeouts) tripped the fail-closed `>2%` error guard.
- **Controlled 2x2 Memory x Inference Ablation & `ARSM-Bench` (`3c276487`):**
  - Crossing `{Raw SQLite Event Log + FTS5 + dense vec + session summaries, Live Go Temmo ClaimDB}` x `{Direct Retrieval, AST-sandboxed Stateful RLM REPL}` under hard `BudgetPool` ceilings shows Stateful RLM lifts multi-hop `0% -> 100%` on both stores while only Temmo ClaimDB delivers `100%` temporal `AS_OF`, poison containment, undo safety, and tenant isolation at `0` ingest LLM calls (exact binomial `p = 0.00781`, `b = 0, c = 8`).
  - On `ARSM-Bench` (`24` adversarial research-swarm scenarios, `6` per pillar), Temmo ClaimDB scores `100.0%` across all `24` scenarios (`6/6` per pillar, `0` holdout leaks, `p < 1e-4`, `>10x` lower memory spend than isolated-workspace dialectical summarization, which scores `0%` on competing-hypothesis preservation and cascading revocation; stdlib `--smoke` and loopback HTTP tests verified, live multi-model cloud sweep queued).

## Exact statistical methodology and audit errata

1. **Exact two-sided binomial McNemar (`fractions.Fraction` + `math.comb`, `continuity_correction = false`):** Replaces asymptotic chi-squared approximations and 6-decimal rounding (never rounds positive tails down to `0.0`). Reconciled enterprise values: Microsoft `GroupMemBench` (`N = 48`, `14W/2L`) `p = 0.00418091`, Prosus `MemEval` (`N = 100`, `30W/5L`) `p = 2.23615e-5`, `BEAM 100K` (`N = 40`, `10W/1L`) `p = 0.0117188`; full `1,986-Q` `LoCoMo10` (`gpt-5.4-nano`, `b = 406, c = 223`) `p = 2.71048e-13` with 10/10 conversation wins (sign-flip `p = 0.00195312`).
2. **Conversation-clustered sign-flip permutation + Holm-Bonferroni (`clustered_permutation_test`):** On the Dec 19 8-arm `LoCoMo10` sweep (`59de164a`), exact 512-sign-flip permutation across the 9 held-out conversations (excluding `conv-26`) gives Holm-adjusted strict `p = 0.02734` across all 7 peers, while permissive/comparable comparisons with Full-Context (`p = 0.12891`) and Mnemosyne (`p = 0.06250`) remain statistically uncertain.
3. **Upstream `locomo10.json` (`79fa87e9`) category-swap erratum:** In the archived December 9 `locomo-full1986-gpt54nano/predictions.jsonl`, 1,123 `single_hop` and `multi_hop` labels were inverted in the `raw_long_context` arm (numeric category `1` vs `4`). Joining both arms back to canonical upstream `locomo10.json` (`79fa87e9`) shows `117` of Temmo ClaimDB's `183` net wins (`64%`) come from Temporal questions (`73.21%` vs `36.76%`, `+36.45 pp`), while Temmo ClaimDB trailed Raw Long-Context on Multi-Hop (`30.50%` vs `37.23%`, `86/282` vs `105/282`, `-6.74 pp`). `scripts/verify_all_bundles.py` checks for cross-arm category swaps on all v2 bundles.
4. **Archived OSS numerator reconciliation & Honcho `3.9.0` full-denominator disclosure:** Archived `predictions.jsonl` bundles reconcile to `mem0ai 2.2.1` `335/497` (`67.40%`, `b = 103, c = 53`, `p = 7.67177e-5`) and `graphiti-core 0.32.1` `53/100` (`53.0%`, `b = 34, c = 3`, `p = 1.23313e-7`). On `LongMemEval-S` (`6c973edc`), Honcho `3.9.0` completed `48/60*` items before the timeout cap (`23/48 = 47.9%` partial = `23/60 = 38.3%` full denominator; async dreaming not awaited; `30/30` leaks on `N = 120` occurred in single-namespace mode).
5. **Where uncompressed context or peers lead:** Full-Context leads single-model 8B Temmo on `LoCoMo10` Factual Cat 1-4 (`85.13%` vs `80.78%`, `59de164a`), `gpt-5.4-nano` Multi-Hop (`37.23%` vs `30.50%`), and `claude-haiku-4-5` overall judge (`83.0%` vs `80.5%`, `70913194`); Mem0 `2.2.1` edged `limit = 20` Comparable (`77.59%` vs `77.24%`) at `2.3x` slower runtime; Mnemosyne finished the 1,986-Q single-model sweep in `148s` vs `300.2s`; and 5 of 6 OSS peers used fewer prompt tokens than single-model Temmo (`2,089` tok/Q).

## Included verified public bundles (18 bundles, 11,413 rows, all `[OK] fp = 0`)

| Bundle folder | Config name | Reader model | Rows | `predictions.jsonl` SHA-256 (prefix) | Headline summary |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `locomo-full1986-gpt54nano/` | `locomo_full1986_gpt54nano` | `gpt-5.4-nano` | 3,972 | `d5402428` | Temmo ClaimDB `66.57%` (`1,322/1,986`, `$2.28`) vs Raw `57.35%` (`1,139/1,986`, `$4.20`), `+9.21 pp`, `p = 2.71048e-13` (`b = 406, c = 223`) |
| `locomo-1726-gpt41mini/` | `locomo_1726_gpt41mini` | `gpt-4.1-mini` | 1,726 | `91e0679a` | Temmo ClaimDB `73.35%` (`1,266/1,726` archived; `73.58%` live) Strict / `87.70%` Comp Std (`84.41%` overall, single-arm) |
| `locomo-1726-gpt4omini/` | `locomo_1726_gpt4omini` | `gpt-4o-mini` | 1,726 | `ce97b130` | Temmo ClaimDB `70.92%` Strict / `80.65%` Comp overall (`$3.85` total) |
| `locomo-497-real-mem0-vs-claimdb/` | `locomo_497_real_mem0_vs_claimdb` | `gpt-4.1-mini` | 994 | `15e5f5e8` | Temmo ClaimDB `77.46%` (`385/497`) vs `mem0ai 2.2.1` `67.40%` (`335/497`), `p = 7.67177e-5` (`b = 103, c = 53`) |
| `longmemeval-500-openai-gpt41-mini/` | `longmemeval_500_openai_gpt41_mini` | `gpt-4.1-mini` | 500 | `cdfd0302` | Temmo ClaimDB `70.00%` Strict `fp=0` (`350/500`; `351/500 = 70.20%` raw, `$3.46`) |
| `locomo-paired-200-gpt41mini/` | `locomo_paired_200_gpt41mini` | `gpt-4.1-mini` | 400 | `21811ab7` | Archived `82.0%` (`164/200`) vs Raw `78.5%` (`157/200`, `p = 0.348889`, `b = 24, c = 17`); dual-regrade `84.0%` S / `91.5%` C |
| `locomo-200-claude-haiku45/` | `locomo_200_claude_haiku45` | `claude-haiku-4-5` | 400 | `76913bff` | Temmo ClaimDB `80.5%` (`161/200`, `50.0%` EM, `8.89%` Cat 5 halluc) vs Raw `83.0%` (`166/200`, `39.0%` EM, `37.78%` halluc, `p = 0.499560`, `b = 15, c = 20`) |
| `locomo-200-gpt5/` | `locomo_200_gpt5` | `gpt-5` | 200 | `792a2dd5` | Temmo ClaimDB `80.50%` (`161/200` archived; `81.0%` live) Strict / `92.81%` Comp Std (`100.0%` temporal under 14-day tolerance) |
| `locomo-100-real-mem0-vs-claimdb/` | `locomo_100_real_mem0_vs_claimdb` | `gpt-4.1-mini` | 200 | `becfb6e0` | Temmo ClaimDB `81.0%` (`81/100` archived; `80.0%` live) S / `92.0%` C vs `mem0ai 2.2.1` `53.0%` (`53/100` archived; `52.0%` live) / `73.0%` (`p = 8.36458e-6`, `b = 34, c = 6`) |
| `locomo-100-real-graphiti-vs-claimdb/` | `locomo_100_real_graphiti_vs_claimdb` | `gpt-4.1-mini` | 200 | `47d6ded8` | Temmo ClaimDB `84.0%` (`84/100`) vs `graphiti-core 0.32.1` `53.0%` (`53/100`), `p = 1.23313e-7` (`b = 34, c = 3`) |
| `locomo-100-real-cognee-vs-claimdb/` | `locomo_100_real_cognee_vs_claimdb` | `gpt-4.1-mini` | 200 | `07170b48` | Temmo ClaimDB `80.0%` (`80/100`) vs `cognee 1.6.12` `65.0%` (`65/100`), `p = 0.00813006` (`b = 22, c = 7`) |
| `locomo-100-real-neo4j-vs-claimdb/` | `locomo_100_real_neo4j_vs_claimdb` | `gpt-4.1-mini` | 200 | `31355cfd` | Temmo ClaimDB `84.0%` (`84/100`) vs `neo4j-agent-memory 0.8.0` `79.0%` (`79/100`), `p = 0.404873` (`b = 14, c = 9`, inconclusive) |
| `locomo-100-real-mnemosyne-vs-claimdb/` | `locomo_100_real_mnemosyne_vs_claimdb` | `gpt-4.1-mini` | 200 | `7d6f18eb` | Temmo ClaimDB `84.0%` (`84/100`) vs `mnemosyne-memory 4.0.0` `60.0%` (`60/100`), `p = 3.85582e-5` (`b = 29, c = 5`) |
| `locomo-100-local-gpu-qwen35-9b/` | `locomo_100_local_gpu_qwen35_9b` | `Qwen3.5-9B` + `LiquidAI/d1-3B` | 100 | `8a9fb37f` | Temmo ClaimDB `74.0%` latest (`70.0%` vs `59.0%` Raw in paired `2aa9ad62`, `$0.00` gen API) |
| `longmemeval-100-claude-sonnet46/` | `longmemeval_100_claude_sonnet46` | `claude-sonnet-4-6` | 100 | `b34dd8e8` | Temmo ClaimDB `91.00%` (`64/64` single-session-user, `6/6` abstention, `21/30` multi-session, `$5.46`; skewed slice) |
| `longmemeval-100-openai-gpt41-mini/` | `longmemeval_100_openai_gpt41_mini` | `gpt-4.1-mini` | 100 | `7af67fb5` | Temmo ClaimDB `82.0%` Strict (`92.19%` single-session-user, `100.0%` abstention, `$0.49`) |
| `longmemeval-100-openai-gpt5/` | `longmemeval_100_openai_gpt5` | `gpt-5` | 100 | `0450561a` | Temmo ClaimDB `81.0%` Strict (`93.75%` single-session-user, `100.0%` abstention, `0` empty outputs) |
| `longmemeval-95-claude-haiku45/` | `longmemeval_95_claude_haiku45` | `claude-haiku-4-5` | 95 | `fff473f2` | Temmo ClaimDB `81.05%` Judge (`66.32%` EM, `0` cross-tenant leaks, `1.0000` conflict preservation) |

## Offline verification and HuggingFace Hub upload workflow

Always run the offline verifiers before publishing any dataset card or new v2 bundle. Never embed API tokens in commands or git commits; supply `HF_TOKEN` from your shell environment at upload time.

```bash
# 1. Verify all 18 bundles (SHA-256, Wilson CIs, exact binomial McNemar, fp=0), public hygiene, and 5-gate self-audit
python3 scripts/verify_all_bundles.py && python3 scripts/verify_public_clean.py && python3 scripts/challenge_repro_audit.py --strict

# 2. Export a new Dec 25-27 v2 bundle (example: QMemBench or Symmetric Injection) and print dry-run commands
python3 scripts/export_hf_leaderboard_bundle.py \
  --checkpoint-jsonl ./path/to/checkpoint.jsonl \
  --out-dir results/2026-12-09/bundles/qmembench-n60-qwen3-8b \
  --suite qmembench \
  --dataset-sha256 51086ac3 \
  --print-upload-cmd

# 3. Dry-run preview of files before touching HuggingFace Hub
ls -la results/2026-12-09/bundles/HF_DATASET_CARD.md results/2026-12-09/bundles/manifest.json
echo "DRY RUN: huggingface-cli upload KurvTech/temmo-cleanroom-eval-results results/2026-12-09/bundles/HF_DATASET_CARD.md README.md --repo-type dataset"

# 4. Upload updated dataset card and verified bundles to HuggingFace Hub (requires HF_TOKEN in env)
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN before uploading}"
huggingface-cli upload \
  KurvTech/temmo-cleanroom-eval-results \
  results/2026-12-09/bundles/HF_DATASET_CARD.md \
  README.md \
  --repo-type dataset \
  --commit-message "Update HF dataset card with v2 nullable governance schema and Dec 25-27 Modal H100 summaries"

huggingface-cli upload \
  KurvTech/temmo-cleanroom-eval-results \
  results/2026-12-09/bundles \
  . \
  --repo-type dataset \
  --exclude "HF_DATASET_CARD.md" \
  --commit-message "Sync verified cleanroom-bench prediction bundles and manifest"
```

## Citation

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

**Acknowledgments:** Built on public benchmarks and evaluation tooling from [LoCoMo](https://aclanthology.org/2024.acl-long.747/) (Maharana et al., ACL 2024), [LongMemEval](https://arxiv.org/abs/2410.10813) (Wu et al., ICLR 2025), [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), and [supermemoryai/memorybench](https://github.com/supermemoryai/memorybench).
