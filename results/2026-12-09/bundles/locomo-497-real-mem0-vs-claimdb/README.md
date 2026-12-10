---
license: apache-2.0
task_categories:
  - question-answering
language:
  - en
tags:
  - agent-memory
  - cleanroom-bench
  - locomo
  - leaderboard
pretty_name: Temmo Clean-Room Evaluation Results (locomo)
---

# Temmo Clean-Room Evaluation Results (locomo)

Sanitized per-question predictions and statistical receipts from the clean-room agent memory evaluation harness (`KurvTech/cleanroom-bench`).
Every arm starts from an empty workspace (`initial_claims = 0`, `initial_memories = 0`), ingests conversation turns in chronological order (`temperature = 0.0`), and uses cross-family judging with `strict_abstention_judge_guard` enabled.

## Reproducibility and Leaderboard Table

- **Suite:** `locomo`
- **Dataset SHA-256:** `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
- **`predictions.jsonl` SHA-256:** `15e5f5e8bf6a1d6310b8b8b8ddfa00d1bdebe1c56df8c9be0dc42cc14b8c7d41`
- **Total exported rows:** `994`
- **Top non-Kurv baseline for McNemar tests:** `official_mem0_oss`

| Arm | Model | Judge | Std Cat 1-4 (95% CI) | Cat 5 Adv (95% CI) | Overall All-Q (95% CI) | McNemar p vs Baseline | Total Tokens | Total USD | Median Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `temmo_claimdb_clean` | `gpt-4.1-mini` | `gpt-4.1-mini` | 0.7922 [0.7489, 0.8298] (n=385) | 0.7143 [0.6246, 0.7898] (n=112) | 0.7746 [0.7359, 0.8092] (n=497) | 0.000087 | 8,041,988 | $3.2824 | 6291.8 |
| `official_mem0_oss` | `gpt-4.1-mini` | `gpt-4.1-mini` | 0.6338 [0.5845, 0.6803] (n=385) | 0.8125 [0.7303, 0.8740] (n=112) | 0.6740 [0.6316, 0.7138] (n=497) | baseline | 534,293 | $0.2274 | 5195.4 |

## Strict Abstention Judge Guard Disclosure (`fp = 0`)

LLM-as-judge prompts can falsely award `CORRECT` when a model answers `unanswerable` on a concrete factual question.
All rows in this bundle were graded with `strict_abstention_judge_guard` enabled. Audited factual abstention false positives in `predictions.jsonl`: **`fp = 0`**.

## Peer memory systems equal-footing disclosure

All peer memory system arms in this bundle ran under identical frozen LLM models, identical dataset splits, identical chronological ingestion order, and identical judge prompts.
We invite framework authors and maintainers to open a pull request on `KurvTech/cleanroom-bench` if you want to submit updated adapter flags, newer library versions, or additional baseline traces.

## Independent Verification (5 Seconds, Zero Dependencies)

Run the bundled stdlib verifier to check the `predictions.jsonl` SHA-256, recompute all Wilson 95% confidence intervals and McNemar p-values, and audit `fp = 0`:

```bash
python3 regrade_predictions.py
```
