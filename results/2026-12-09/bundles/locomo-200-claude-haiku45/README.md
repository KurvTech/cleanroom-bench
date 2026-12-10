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
- **`predictions.jsonl` SHA-256:** `76913bffcfcbee4b7fa8edf379f8612631430c35978fd725bc86f9929b50ae50`
- **Total exported rows:** `400`
- **Top non-Kurv baseline for McNemar tests:** `raw_long_context`

| Arm | Model | Judge | Std Cat 1-4 (95% CI) | Cat 5 Adv (95% CI) | Overall All-Q (95% CI) | McNemar p vs Baseline | Total Tokens | Total USD | Median Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `raw_long_context` | `claude-haiku-4-5` | `gpt-4.1-mini` | 0.8301 [0.7626, 0.8813] (n=153) | 0.8298 [0.6986, 0.9111] (n=47) | 0.8300 [0.7718, 0.8757] (n=200) | baseline | 3,684,705 | $2.9981 | 4215.4 |
| `temmo_claimdb_clean` | `claude-haiku-4-5` | `gpt-4.1-mini` | 0.7712 [0.6985, 0.8307] (n=153) | 0.9149 [0.8007, 0.9664] (n=47) | 0.8050 [0.7446, 0.8539] (n=200) | 0.498962 | 2,991,210 | $2.5561 | 4337.3 |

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
