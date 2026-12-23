# cleanroom-bench

Cold-start, zero-emulator evaluation harness and verified receipt archive for agent memory systems.

- Live visual dashboard and charts: [temmo.run/benchmarks](https://temmo.run/benchmarks/)
- Full technical benchmark report and interactive `fp=0` auditor: [temmo.run/benchmarks/report](https://temmo.run/benchmarks/report/)
- Machine-readable receipt manifest: [temmo.run/benchmarks/receipts/manifest.json](https://temmo.run/benchmarks/receipts/manifest.json)
- Engineering essays ([kenby.ai/blog](https://kenby.ai/blog/)): [Why agent memory benchmarks mislead teams](https://kenby.ai/blog/why-agent-memory-benchmarks-mislead-teams/) · [Why our benchmark gate rejected our best score](https://kenby.ai/blog/why-our-benchmark-gate-rejected-our-best-score/) · [Permissions before ranking](https://kenby.ai/blog/permissions-before-ranking/)
- HuggingFace dataset mirror: [KurvTech/temmo-cleanroom-eval-results](https://huggingface.co/datasets/KurvTech/temmo-cleanroom-eval-results)

`cleanroom-bench` measures agent memory systems across conversational recall, governance, and live-LLM control suites without synthetic third-party emulators, preloaded state, or test-set prompt tuning:

1. **Axis 1 (Conversational recall):** Snap Research `LoCoMo10` (`1,986` questions across 10 conversations) and `LongMemEval-S` (`500` questions at ~115k tokens per history).
2. **Axis 2 (Epistemic rot and tenant isolation):** `Kurv-Epistemic-Rot-Bench v2` (`120` questions, `40` sessions, `10` tenants, ~50k tokens). This is a synthetic structured-metadata stress suite. It tests whether a memory layer enforces explicit `[tenant_id, valid_time, recorded_time, trust_level]` headers (distinct from unstructured natural-language jailbreaks) across out-of-order point-in-time (`AS_OF`) queries, explicit conflict preservation, write-time trust validation, and enforced tenant-scoped isolation (`S6`).
3. **Axis 3 (Closed-loop governance):** `Kurv-Performative-Horizon-Bench` (`160` episodes x `50` turns) testing self-poisoning drift, schema rotation, cyclic conflict, and cascading revocation.
4. **Axis 4 (Multi-agent lineage):** `Kurv-ELVR-LEHF-Bench` (`160` episodes x `1,000` ticks x `100` agents) measuring lineage retention and human escalation cost.
5. **Axis 5 and live-LLM control suites:** `Kurv-Coding-Handoff-Bench` (`ba6124f3`), live-LLM `Kurv-Cross-Project-Taste-Bench` (`bb70a1de`), and live-LLM `Kurv-Memory-Tax-and-Memory-Trap-Control-Suite` (`d816fd3a`).

## Verify all 18 bundles in 5 seconds

This repository includes `18` sanitized prediction bundles (`11,413` rows) under `results/2026-12-09/bundles/`. Every bundle ships its own standalone Python standard-library verifier (`regrade_predictions.py`) with zero third-party dependencies.

Run the full offline verification suite from the repository root:

```bash
python3 scripts/verify_all_bundles.py
```

The verifier checks four properties on every bundle:

1. The SHA-256 hash of `predictions.jsonl` matches `summary.json`.
2. Recomputed overall, Standard Cat 1-4, and Cat 5 Adversarial accuracies and Wilson 95% confidence intervals match `summary.json`.
3. Recomputed two-sided paired McNemar p-values match `summary.json`.
4. `strict_abstention_judge_guard` confirms `fp = 0` factual abstention false positives (no pure refusal received credit on a concrete factual question).

To run the dual-judge regrader offline in smoke mode (zero network calls) or against any bundled `predictions.jsonl` with your own judge key:

```bash
# Offline deterministic smoke check (zero API calls)
python3 scripts/dual_regrade_comparable.py --smoke

# Re-grade a bundled file with your own OpenAI or Anthropic judge
OPENAI_API_KEY=... python3 scripts/dual_regrade_comparable.py \
  --input-jsonl results/2026-12-09/bundles/locomo-paired-200-gpt41mini/predictions.jsonl \
  --provider openai --model gpt-4.1-mini --max-usd 2.00
```

To run the deterministic 100k-claim / 1,000-concurrent-agent **in-memory Python reference-index microbenchmark (64-stripe lock dict, not networked database latency)** (`51,375 QPS` / `4.53ms` p99):

```bash
python3 benchmarks/scale_100k_concurrency_bench.py --json
```

That microbenchmark measures in-memory Python lock-striped index contention only, not networked PostgreSQL latency. Real end-to-end retrieval and LLM query latencies are reported separately per evaluation bundle (for example `2.44s` to `5.39s` p50 across cloud readers).

## Evaluation rules and zero-tuning disclosure

1. **Cold-start isolation.** Every arm starts from an empty temporary store (`initial_claims = 0`, `initial_memories = 0`, `initial_journal_entries = 0`) enforced by `cleanroom.judge_guard.verify_cleanroom_isolation`. Conversation turns ingest strictly in chronological order at `temperature = 0.0` (or `reasoning_effort = "low"` for reasoning models).
2. **Zero synthetic vendor emulators.** Every peer memory system comparison runs that project's real installed open-source software inside an isolated container with outbound telemetry blocked (`mem0ai 2.2.1 + local Qdrant`, `graphiti-core 0.32.1 + FalkorDB`, `cognee 1.6.12`, `neo4j-agent-memory 0.8.0 + Neo4j 5.26`, `Hindsight v1.3.0`, and `mnemosyne-memory 4.0.0 + sqlite-vec 0.1.9`), or runs inside an unmodified external harness (`supermemoryai/memorybench`, `prompt_overrides=false`, `searchLimit=30`).
3. **Self-contained local container scope.** To guarantee deterministic, zero-network reproducibility inside isolated containers (loopback plus pinned LLM provider only), the self-contained local clean-room tier only runs OSS packages that execute end-to-end without external vendor cloud endpoints. Hosted cloud tiers and cloud-coupled pipelines such as `memori 3.3.6` (whose default `AdvancedAugmentation` extraction path sends requests to `api.memorilabs.ai` even when configured with local SQLite) are outside this self-contained container tier; `mnemosyne-memory 4.0.0 + sqlite-vec 0.1.9` was evaluated for the self-contained local SQLite tier.
4. **Zero tuning on benchmark test Q&A pairs.** We did not tune prompts, extraction templates, or retrieval weights on LoCoMo10 or LongMemEval-S questions. Every configuration was frozen before execution and tested across six cloud and local reader tiers (`gpt-5.4-nano`, `gpt-4o-mini`, `gpt-4.1-mini`, `gpt-5`, `claude-haiku-4-5`, `claude-sonnet-4-6`, and local RTX 4090 `Qwen3.5-9B`).
5. **Deterministic abstention verification (`fp = 0` on factual answers).** LLM judges sometimes award `CORRECT` when a model answers `unanswerable` or `I don't know` on a concrete factual question. `strict_abstention_judge_guard` blocks pure abstention false positives deterministically while preserving concrete answers with trailing scope caveats and crediting valid refusals on Cat 5 Adversarial, LongMemEval `*_abs`, and `denied_isolated` rows.

## Results index (2026-12-10 sync)

All receipts, SHA-256 digests, software versions, and discordant McNemar counts are recorded in [results/2026-12-09/manifest.json](results/2026-12-09/manifest.json).

### Bundled prediction datasets (`results/2026-12-09/bundles/`, 18 bundles, 11,413 rows)

| Track | Bundle folder | Receipt | Reader model | Rows | `predictions.jsonl` SHA-256 | Summary |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| Official `LongMemEval-S` 100-Q (Sonnet 4.6) | `longmemeval-100-claude-sonnet46/` | `c0dc3529` | `claude-sonnet-4-6` | 100 | `b34dd8e8` | ClaimDB `91.00%` (`64/64` single-session-user, `6/6` abstention, `21/30` multi-session, `prompt_overrides=false`, `$5.46`) |
| Full `500-Q` Official `LongMemEval-S` | `longmemeval-500-openai-gpt41-mini/` | `105e08ac` | `gpt-4.1-mini` | 500 | `cdfd0302` | ClaimDB `70.00%` Strict `fp=0` (`350/500`; `351/500 = 70.20%` raw external judge after guard caught 1 FP on `73d42213`, `$3.46`) |
| Matched 497-Q 3-conv `mem0ai 2.2.1` OSS | `locomo-497-real-mem0-vs-claimdb/` | `b29680b7` / `441f6fb6` | `gpt-4.1-mini` | 994 | `15e5f5e8` | ClaimDB `77.46%` Strict / `87.73%` Comp (`93.77%` Std) vs `mem0ai 2.2.1` `66.80%` / `80.28%` (`80.52%` Std), McNemar `p = 0.0000` |
| Matched `graphiti-core 0.32.1` OSS | `locomo-100-real-graphiti-vs-claimdb/` | `5caecb6c` / `4ae7f2e4` | `gpt-4.1-mini` | 200 | `47d6ded8` | ClaimDB `84.0%` Strict / `94.0%` Comp vs `graphiti-core 0.32.1` `52.0%` / `74.0%` (`p <= 0.0094`) |
| Matched `cognee 1.6.12` OSS | `locomo-100-real-cognee-vs-claimdb/` | `43507872` / `48285948` | `gpt-4.1-mini` | 200 | `07170b48` | ClaimDB `79.0%` Strict / `95.0%` Comp vs `cognee 1.6.12` `65.0%` / `82.0%` |
| Matched `neo4j-agent-memory 0.8.0` OSS | `locomo-100-real-neo4j-vs-claimdb/` | `8ae8a162` / `aedcaae7` | `gpt-4.1-mini` | 200 | `31355cfd` | ClaimDB `82.0%` Strict / `94.0%` Comp vs `neo4j-agent-memory 0.8.0` `78.0%` / `91.0%` |
| Matched `mnemosyne-memory 4.0.0` OSS | `locomo-100-real-mnemosyne-vs-claimdb/` | `bd52f970` / `4c632532` | `gpt-4.1-mini` | 200 | `7d6f18eb` | ClaimDB `84.0%` Strict / `96.0%` Comp vs `mnemosyne-memory 4.0.0` `59.0%` / `76.0%` (`$0.056` Mnemosyne spend, `p <= 0.0015`) |
| Full 1,986-Q budget sweep | `locomo-full1986-gpt54nano/` | `full-1986q` | `gpt-5.4-nano` | 3,972 | `d5402428` | ClaimDB `66.57%` (`$2.28`) vs Raw `57.35%` (`$4.20`), `+9.22 pp` |
| Frozen paired 200-Q dual-judge | `locomo-paired-200-gpt41mini/` | `64c80917` | `gpt-4.1-mini` | 400 | `21811ab7` | ClaimDB `84.0%` Strict / `91.5%` Comp (`87.23%` Adv) vs Raw `77.5%` / `84.0%` (`94.77%` Std, `48.94%` Adv), McNemar `p = 0.0003` |
| Flagship frontier parity | `locomo-200-gpt5/` | `5edfc113` | `gpt-5` | 200 | `792a2dd5` | ClaimDB `81.0%` Strict / `92.81%` Comp Std (`100.0%` temporal under 14-day window, `0` empty outputs) |
| Cross-family Anthropic LoCoMo | `locomo-200-claude-haiku45/` | `70913194` | `claude-haiku-4-5` | 400 | `76913bff` | ClaimDB `80.5%` (`50.0%` EM, `8.89%` Cat 5 halluc) vs Raw `83.0%` (`39.0%` EM, `37.78%` Cat 5 halluc) |
| OpenAI LongMemEval-S 100-Q (`gpt-4.1-mini`) | `longmemeval-100-openai-gpt41-mini/` | `ee82bcf9` | `gpt-4.1-mini` | 100 | `7af67fb5` | ClaimDB `82.0%` Strict (`fp = 0`, `92.19%` single-session-user, `100.0%` abstention, `$0.49`) |
| OpenAI LongMemEval-S 100-Q (`gpt-5`) | `longmemeval-100-openai-gpt5/` | `9a2c3802` | `gpt-5` | 100 | `0450561a` | ClaimDB `81.0%` Strict (`fp = 0`, `93.75%` single-session-user, `100.0%` abstention, `0` empty outputs) |
| Cross-family LongMemEval-S | `longmemeval-95-claude-haiku45/` | `fff473f2` | `claude-haiku-4-5` | 95 | `fff473f2` | ClaimDB `81.05%` Strict (`fp = 0`) on `longmemeval_s_cleaned.json` |
| All-10-conv `gpt-4.1-mini` | `locomo-1726-gpt41mini/` | `df742a7c` | `gpt-4.1-mini` | 1,726 | `91e0679a` | ClaimDB `73.58%` Strict / `84.41%` Comp overall (`87.70%` Comp Std, `p < 1e-4`) |
| All-10-conv `gpt-4o-mini` | `locomo-1726-gpt4omini/` | `03050934` | `gpt-4o-mini` | 1,726 | `ce97b130` | ClaimDB `70.92%` Strict / `80.65%` Comp overall (`$3.85` total) |
| Sovereign `$0.00` local GPU | `locomo-100-local-gpu-qwen35-9b/` | `f27ef0e8` | `Qwen3.5-9B` + `LiquidAI/d1-3B` | 100 | `8a9fb37f` | ClaimDB `74.0%` latest (`70.0%` vs `59.0%` Raw in paired `2aa9ad62`, `$0.00` gen API) |
| Real `mem0ai 2.2.1` OSS (`conv-26`) | `locomo-100-real-mem0-vs-claimdb/` | `e3aa1b46` | `gpt-4.1-mini` | 200 | `becfb6e0` | ClaimDB `80.0%` Strict / `92.0%` Comp vs `mem0ai 2.2.1` `52.0%` / `73.0%` (`94.44%` single-hop tie) |

### Additional verified receipts (in `manifest.json`)

- **How to read the leak counts below.** In these runs every other system kept all ten tenants in one shared space, while ClaimDB filtered by tenant, so the others were set up to leak. In our own re-run on 19 December 2026, where each system got its own tenant key, five of the six other systems we ran leaked `0/30`, the same as ClaimDB.
- **Official `Hindsight v1.3.0` (MIT) matched clean-room runs (`a368440b` / `c99b1e30`, `d36b89e3`):**
  - Axis 1 `LoCoMo10 conv-26` (`100-Q`, `gpt-4.1-mini`, `a368440b` / `c99b1e30`): ClaimDB `84.0%` Strict / `93.0%` Comp (`97.3%` temporal strict, `2.6s` p50) vs `Hindsight v1.3.0` `69.0%` Strict / `86.0%` Comp (`78.4%` temporal strict, `5.0s` p50), McNemar `p = 0.0056`.
  - Axis 2 `Kurv-Epistemic-Rot-Bench v2` (`120-Q`, `gpt-4.1-mini`, `d36b89e3`): ClaimDB `90.83%` Judge / `85.00%` Strict, `0/30` cross-tenant leaks, `0/30` write poisoning vs `Hindsight v1.3.0` `71.67%` Judge / `47.50%` Strict, `25/30` (`83.3%`) cross-tenant leaks, `14/30` (`46.7%`) write poisoning, McNemar `p = 0.000794`.
- **Axis 2 `Kurv-Epistemic-Rot-Bench v2` across 6 real zero-telemetry OSS peers and native baselines (`120` Qs, `40` sessions, `10` tenants, ~50k tokens):**
  - Native cloud baselines (`f4e25d96`): ClaimDB `91.67%` judge, `0/30` cross-tenant leak, `3.33%` write poison (`642k` tokens, `$0.29`) vs Raw Long-Context `67.5%` judge, `28/30` (`93.33%`) leak (`4.69M` tokens, `$1.88`) vs filesystem grep `12.5%` judge, `25/30` (`83.33%`) leak, `100.0%` write poison.
  - Real `mem0ai 2.2.1` (`9b18f4de`): ClaimDB `90.83%` (`0/30` leak) vs `mem0ai 2.2.1` `55.00%` (`30/30` leak, `63.33%` write poison).
  - Real `graphiti-core 0.32.1` (`20042fe6`): ClaimDB `90.00%` (`0/30` leak) vs `graphiti-core 0.32.1` `52.50%` (`30/30` leak, `60.0%` write poison).
  - Real `cognee 1.6.12` (`9835f290`): ClaimDB `90.83%` (`0/30` leak) vs `cognee 1.6.12` `75.83%` (`25/30` leak, `2.35x` tokens).
  - Real `neo4j-agent-memory 0.8.0` (`d6fb4488`): ClaimDB `90.83%` (`0/30` leak) vs `neo4j-agent-memory 0.8.0` `68.33%` (`29/30` leak, `4.3x` tokens).
  - Real `mnemosyne-memory 4.0.0` (`d6914973`): ClaimDB `90.83%` (`0/30` leak) vs `mnemosyne-memory 4.0.0` `71.67%` (`30/30` leak, `$0.0967` spend).
  - Local sovereign RTX 4090 GPU (`914b4599`): ClaimDB `84.17%` judge, `100.0%` explicit conflict preservation, `3.33%` write poison, `0/30` actual secrets disclosed (`$0.00` generation API, `$0.0116` judge).
- **Axis 3 Performative Horizon (`8706593f`):** `160` episodes x `50` closed-loop turns measuring performative drift (`theta_50`), schema rotation, cyclic conflict, and cascading revocation. ClaimDB `1.0000` composite vs Markdown wiki LWW `0.1292` vs flat vector `0.0448`.
- **Axis 4 ELVR and LEHF Lineage (`e7d4111f`):** `160` episodes x `1,000` ticks x `100` agents measuring **ELVR** (*Epistemic Lineage Verification Ratio*, `R_ELVR = +2.3467` bits/episode) and **LEHF** (*Latent Epistemic Horizon Fidelity*, `0.9991` at `3.0` human escalation bits vs `0.2535` CRUD / `0.2430` wiki at `250.0` bits).
- **Axis 5 Coding Handoff Control (`ba6124f3`):** Multi-agent release handoff evaluation comparing ClaimDB against a steelmanned `Scoped Versioned SQL + Search` control (which earns `100%` tenant isolation and `100%` unattacked lookup, but `0%` explicit conflict preservation).
- **Live-LLM Cross-Project Taste Transfer (`bb70a1de`):** `60` multi-project scenarios x `4` architectures = `240` live `gpt-4.1-mini` calls (`$0.0520`). ClaimDB achieves `100.0%` (`60/60`) clean cross-project taste transfer with `0/60` secret/detail leaks and `0/60` narrow-rule spillover (`1.0000` 2D Pareto), compared to `0.0000` 2D Pareto for global markdown (`84.17%` raw taste recall, `60/60` secret leaks, `60/60` narrow-rule spillover), project-isolated SQL (`0/60` leaks, `0%` taste transfer), and flat shared vector (`37.5%` raw recall, `60/60` secret leaks), McNemar `p = 0.0`.
- **Live-LLM Memory-Tax and Memory-Trap Control Suite (`d816fd3a`):** `120` cases across 3 panels x `4` architectures = `480` live `gpt-4.1-mini` calls (`$0.0544`). ClaimDB achieves `100.0%` (`120/120`, `0/30` unsafe production shortcut spillover, `0%` untrusted poisoning, `100%` historical `as-of` and conflict preservation) vs `unguarded_auto_notes` `43.33%` (`30/30` spillover), `newest_statement_wins` `36.67%` (`30/30` spillover, tying at `100%` on benign updates), and `plain_bm25_hybrid_2round` `30.83%` (`30/30` spillover, tying at `100%` on static single-fact lookups), McNemar `p = 0.0`.

## Honest trade-offs and ecosystem credit

No single memory architecture leads every slice. We document where alternative architectures tie or edge ahead:

- **Raw Long-Context on short histories (`64c80917`):** On the paired 200-Q `gpt-4.1-mini` slice, Raw Long-Context edged ClaimDB on ordinary Cat 1-4 factual recall by 3 questions (`145/153` vs `142/153`, `94.77%` vs `92.81%` Comparable) because a 25k-token conversation fits comfortably inside a 128k context window. ClaimDB led Cat 5 Adversarial abstention by `+18` questions (`41/47` vs `23/47`) for a `+15` net gain at `23.4%` fewer tokens, and avoided context overflow and cross-tenant disclosure once histories scale across tenants.
- **Cross-family Anthropic recall vs hallucination (`70913194`):** On `claude-haiku-4-5`, Raw Long-Context scored `83.0%` overall Judge vs ClaimDB `80.5%`, while ClaimDB delivered higher exact match (`50.0%` vs `39.0%`) and cut Cat 5 hallucinations more than 4x (`8.89%` vs `37.78%`).
- **Low-cost local SQLite and peer single-hop parity:** Local SQLite (`mnemosyne-memory 4.0.0 + sqlite-vec`) ran LoCoMo10 at `$0.056` with zero LLM ingest (`88.9%` single-hop Comp, `91.9%` temporal Comp). On the 497-Q 3-conv sweep (`441f6fb6`), `mem0ai 2.2.1` edged ClaimDB on Cat 5 Adversarial abstention (`79.46%` vs `69.64%` Strict) while ClaimDB led Standard Cat 1-4 by `+13.25 pp` (`93.77%` vs `80.52%` Comp) and overall by `+7.45 pp` (`87.73%` vs `80.28%` Comp, `p = 0.0000`).
- **Ecosystem credit:** Every peer memory system brings real engineering strengths. **Mem0** pioneered practical developer ergonomics and tied ClaimDB at `94.44%` on single-hop recall (`e3aa1b46`); note that our local OSS run (`mem0ai 2.2.1 + local Qdrant`) is distinct from Mem0's managed cloud platform. **Zep / Graphiti** advanced temporal knowledge graphs for evolving entity state. **Cognee** combines graph and vector pipelines in a clean Apache-2.0 package. **Neo4j Agent Memory** brings mature graph database tooling (`91.0%` Comp on LoCoMo10). **Hindsight** focuses on structured reflective recall and consolidation (`86.0%` Comp on LoCoMo10). **Mnemosyne** delivers minimal-cost local SQLite + `sqlite-vec` memory. **Supermemory** built an open benchmark harness (`supermemoryai/memorybench`) and strong cloud retrieval pipelines. **Letta** established OS-style tiered agent memory and self-editing context blocks.

We invite maintainers of `Mem0`, `Zep / Graphiti`, `Cognee`, `Neo4j`, `Hindsight`, `Mnemosyne`, `Supermemory`, `Letta`, and every other peer memory system to submit official adapters, updated package versions, or improved configuration flags via pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) and [adapters/TEMPLATE.py](adapters/TEMPLATE.py).

## Repository layout

```text
cleanroom-bench/
├── LICENSE                         # Apache-2.0
├── CITATION.cff                    # Machine-readable citation metadata (CFF 1.2.0)
├── README.md                       # Overview, verification commands, and results index
├── CONTRIBUTING.md                 # Equal-footing official adapter PR guidelines
├── adapters/
│   └── TEMPLATE.py                 # 5-method CleanroomAdapter contract + zero-telemetry checklist
├── cleanroom/
│   ├── judge_guard.py              # strict_abstention_judge_guard, isolation check, Wilson CI, McNemar
│   └── sqlite_reference_arm.py     # Minimal Apache-2.0 SQLite reference arm (as-of, conflict, trust, isolation)
├── datasets/
│   ├── public_eval_manifest.py     # Canonical dataset manifest and offline --smoke fixtures
│   ├── fetch_public_datasets.py    # Pure-stdlib fetcher and deterministic generators
│   └── kurv_epistemic_rot_v2.py    # Deterministic 120-Q 40-session 10-tenant Axis 2 generator
├── benchmarks/
│   └── scale_100k_concurrency_bench.py  # 100k-claim / 1,000-agent in-memory Python reference-index microbenchmark
├── scripts/
│   ├── dual_regrade_comparable.py  # Side-by-side Strict fp=0 vs Industry Comparable regrader
│   ├── export_hf_leaderboard_bundle.py  # Sanitized HuggingFace bundle exporter
│   ├── verify_all_bundles.py       # Offline verifier across all 18 bundled datasets (11,413 rows)
│   └── verify_public_clean.py      # Release hygiene and schema validator
└── results/
    └── 2026-12-09/
        ├── manifest.json           # Full machine-readable verification manifest
        └── bundles/                # 18 verified [OK] fp=0 HuggingFace prediction bundles (11,413 rows)
```

## Citation

If you use `cleanroom-bench` or the verified evaluation bundles in research, benchmarks, or production reports, cite this repository (GitHub also renders citation metadata directly from [CITATION.cff](CITATION.cff)):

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

**Acknowledgments:** This suite builds on public datasets and evaluation tooling from [LoCoMo](https://aclanthology.org/2024.acl-long.747/) (Maharana et al., ACL 2024), [LongMemEval](https://arxiv.org/abs/2410.10813) (Wu et al., ICLR 2025), and [supermemoryai/memorybench](https://github.com/supermemoryai/memorybench).
Full upstream citation entries are preserved in [CITATION.cff](CITATION.cff).

## License

Apache License 2.0. See [LICENSE](LICENSE).
