# Public challenge and verification protocol

This document defines the rules for verifying published `cleanroom-bench` receipts offline, challenging any published figure, and submitting new or updated peer memory system evaluations under identical hardware, model, and statistical controls.

## Re-verify all 18 bundles offline in under 30 seconds

Every bundled receipt in `results/2026-12-09/bundles/` (`18` bundles, `11,413` sanitized rows) verifies offline using only the Python 3 standard library. No API keys, network access, or third-party packages are required.

Run the full verification and self-audit suite from the repository root:

```bash
# 1. Run the 5-gate public self-audit and emit a deterministic SHA-256 certificate
python3 scripts/challenge_repro_audit.py --strict

# 2. Run every bundle's standalone SHA-256, Wilson 95% CI, McNemar, and fp=0 verifier
python3 scripts/verify_all_bundles.py

# 3. Verify zero private paths, credentials, or internal strings across the repo
python3 scripts/verify_public_clean.py

# 4. Run offline dual-judge smoke checks and statistical unit tests
python3 scripts/dual_regrade_comparable.py --smoke
python3 -m unittest discover -s tests -v
```

On a standard laptop CPU, all five commands finish in under 15 seconds. To write the deterministic audit certificate to disk for archival or pull-request attachment, pass `--json-out` and `--md-out`:

```bash
python3 scripts/challenge_repro_audit.py --strict \
  --json-out /tmp/cleanroom-audit-certificate.json \
  --md-out /tmp/cleanroom-audit-certificate.md
```

## Locked judge and reader tiers

Every head-to-head comparison must lock both the reader model and the judge model across all compared arms before evaluation starts. Submissions must use one of three canonical tiers:

| Tier | Reader and judge model | Decoding and embedding lock | Scope |
| :--- | :--- | :--- | :--- |
| **Tier A: Open-weight zero-egress GPU** | `Qwen/Qwen3-8B` | `temperature = 0.0`, `enable_thinking = False`, locked `BAAI/bge-small-en-v1.5` embeddings, outbound network blocked | Self-contained local containers on matched GPU hardware (for example NVIDIA H100 or RTX 4090) |
| **Tier B: Standard cloud parity** | `gpt-4.1-mini` | `temperature = 0.0`, shared OpenAI embedding or package-default local embedder disclosed in `metadata()` | Matched API comparison across open-source packages and native baselines |
| **Tier C: External harness cross-family** | `claude-sonnet-4-6` | `temperature = 0.0`, unmodified `supermemoryai/memorybench`, `prompt_overrides = false`, `searchLimit = 30` | External harness validation without custom prompt overrides |

Additional archived reader tiers (`gpt-5.4-nano`, `gpt-4o-mini`, `gpt-5` at `reasoning_effort = "low"`, `claude-haiku-4-5`, and local RTX 4090 `Qwen3.5-9B`) follow the same cold-start and zero-tuning lock when reproducing existing bundles.

### Dual grading (`fp = 0` Strict and Industry Comparable)

LLM judges occasionally mark an answer `CORRECT` when a model replies `I don't know` or `unanswerable` on a concrete factual question. Every submission must report `strict_abstention_judge_guard` (`fp = 0` factual abstention false positives) alongside unmodified Industry Comparable grading (`scripts/dual_regrade_comparable.py`) so readers can inspect both strict factual scoring and permissive industry scoring side by side.

## Hardware, container, and budget parity rules

1. **Cold-start isolation.** Every arm must pass `cleanroom.judge_guard.verify_cleanroom_isolation` before each conversation or evaluation episode (`initial_claims = 0`, `initial_memories = 0`, `initial_journal_entries = 0`). Turns ingest strictly in chronological order without looking ahead at test questions or future sessions.
2. **Zero synthetic emulators and zero outbound telemetry.** Every open-source peer arm must install and execute that project's real published package inside an isolated container with analytics disabled (`MEM0_TELEMETRY=false`, `POSTHOG_DISABLED=true`, `DO_NOT_TRACK=1`) and network egress restricted to loopback plus the shared pinned model endpoint. Managed commercial cloud APIs are welcome in a clearly labeled `managed-cloud` track (`storage_backend = "managed-cloud"`), never mixed silently with self-contained local open-source packages.
3. **Matched token, retrieval, and timeout budgets.** Compared arms must share the same prompt budget (`DEFAULT_PROMPT_BUDGET_TOKENS = 8192` unless a sweep explicitly varies context length), the same retrieval top-k limit where applicable (for example `retrieval_limit = 20` or `searchLimit = 30`), the same random seed (`20261209`), and the same per-question timeout ceiling on identical hardware.
4. **Full-denominator accounting and `2%` failure guard.** If an engine times out, crashes, or skips items before finishing a suite, the report must publish both the completed-subset accuracy (marked `<completed>/<total>*`) and the full-dataset denominator accuracy (counting uncompleted items as `0`). Any arm whose session or task error rate exceeds `2%` must be flagged explicitly rather than filtered down to surviving items.
5. **Exact paired statistics without zero underflow.** Paired comparisons must report discordant counts `(b, c)` and exact two-sided binomial McNemar p-values computed via `cleanroom.judge_guard.paired_mcnemar` (`fractions.Fraction` and `math.comb`, `continuity_correction = False`), formatted in scientific notation without ever rounding positive p-values to `0.0000`. Asymptotic chi-squared approximations are rejected whenever they drift by more than `1e-4` relative error. When multiple questions share a conversation history (such as `LoCoMo10`), reports must also include conversation-clustered exact sign-flip permutation p-values (`clustered_permutation_test`) and Holm-Bonferroni step-down adjustments (`holm_bonferroni_adjust`).
6. **Mandatory cost, latency, and trade-off disclosure.** Every submission must report total prompt and completion tokens, total USD spend (including write-time extraction or consolidation LLM calls), median query latency, total wall-clock runtime, and every category or metric where an alternative baseline or peer system outperforms the submitted arm.

## 7-step reproducible submission format

Peer maintainers, framework authors, and independent researchers can add an engine, update package versions or configuration flags, or challenge an existing result by following these seven steps:

1. **Pin the environment.** Fork `KurvTech/cleanroom-bench` and record the exact OS, container base image, CPU/GPU model, Python version, and pinned package versions (`pip freeze` or lockfile digest).
2. **Implement or update the official adapter.** Add or update `adapters/<engine_name>.py` subclassing `CleanroomAdapter` from [adapters/TEMPLATE.py](../adapters/TEMPLATE.py). Enforce `reset()` cold-start clearing, `telemetry_disabled = True`, and complete `metadata()` provenance.
3. **Run the paired clean-room evaluation.** Execute the evaluation against the canonical dataset SHA-256 (`locomo10.json` `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`, `longmemeval_s.json` `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`, or `datasets/kurv_epistemic_rot_v2.py`) under a locked Tier A, Tier B, or Tier C reader and judge at `temperature = 0.0`.
4. **Export a sanitized schema-v2 bundle.** Run `scripts/export_hf_leaderboard_bundle.py` to generate `predictions.jsonl`, `summary.json`, `README.md`, and standalone `regrade_predictions.py` under `results/<YYYY-MM-DD>/bundles/<bundle-slug>/` with SQuAD-normalized `exact_match`, `token_f1`, `answer_containment`, nullable governance flags, and exact binomial McNemar statistics:

   ```bash
   python3 scripts/export_hf_leaderboard_bundle.py \
     --checkpoint /tmp/paired-run-checkpoint.jsonl \
     --suite locomo \
     --dataset-sha256 79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4 \
     --out-dir results/2026-12-09/bundles/<bundle-slug>
   ```

5. **Update the manifest and trade-off ledger.** Record the bundle SHA-256, discordant `(b, c)` counts, exact binomial McNemar p-value, full-denominator disclosures for any capped runs, and slice-level trade-offs in `README.md`, `results/2026-12-09/manifest.json`, and `results/2026-12-09/bundles/manifest.json`.
6. **Pass all four offline verification gates.** Run `python3 scripts/verify_all_bundles.py`, `python3 scripts/verify_public_clean.py`, `python3 scripts/challenge_repro_audit.py --strict`, and `python3 -m unittest discover -s tests -v`. All four commands must exit `0` with zero findings.
7. **Open a pull request or challenge issue.** Submit your pull request (or open an issue titled `[Challenge] <suite> <engine> <receipt-or-bundle>`) containing:
   - Exact container build and execution command
   - Output and `certificate_sha256` from `python3 scripts/challenge_repro_audit.py --strict`
   - Full cost, token, and wall-clock breakdown (separating write-time ingestion from query-time inference)
   - Explanation of whether the run reflects out-of-the-box package defaults or vendor-tuned configuration flags

## Right of reply and 48-hour public errata SLA

We hold our own published claims to the same fail-closed audit standard we apply to external submissions:

1. **Unrestricted maintainer right of reply.** Maintainers of `Mem0`, `Zep / Graphiti`, `Cognee`, `Neo4j`, `Hindsight`, `Mnemosyne`, `Supermemory`, `Letta`, `Honcho`, `Future AGI`, and any other memory system may submit updated package versions, recommended production configuration flags, or architectural scope notes at any time. When a maintainer-tuned configuration alters default cost or latency trade-offs (for example enabling extra write-time extraction passes or larger retrieval windows), we publish the maintainer-tuned receipt right alongside the default zero-tuning receipt rather than excluding it.
2. **24-hour public acknowledgment.** Every reproducible challenge issue or adapter pull request receives a public acknowledgment on GitHub within **24 hours**, and we trigger an isolated clean-room reproduction under the locked judge.
3. **48-hour public errata commitment.** If an audit or challenger identifies a verified defect in any published figure (including a bundle hash mismatch, a statistical or denominator calculation bug, an unintended adapter misconfiguration, or a reproduced counter-run that changes a headline comparison), we commit to merging a public correction within **48 hours** across:
   - `README.md` (under **Audit errata and reconciliation notes**, preserving both the superseded figure and the corrected figure with commit hashes)
   - `results/2026-12-09/manifest.json` and `results/2026-12-09/bundles/manifest.json`
   - The HuggingFace dataset mirror (`KurvTech/temmo-cleanroom-eval-results`)
   - The public benchmark report (`temmo.run/benchmarks/report/`)

We never rewrite git history or silently delete superseded prediction bundles. Every correction stays permanently auditable in the public errata ledger.
