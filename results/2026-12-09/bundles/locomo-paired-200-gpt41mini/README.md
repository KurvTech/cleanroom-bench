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
- **`predictions.jsonl` SHA-256:** `21811ab7f12977140cf1c98671a5b7ca132dffe9b80b597ef00b84584a9fc0ca`
- **Total exported rows:** `400`
- **Top non-Kurv baseline for McNemar tests:** `raw_long_context`

| Arm | Model | Judge | Std Cat 1-4 (95% CI) | Cat 5 Adv (95% CI) | Overall All-Q (95% CI) | McNemar p vs Baseline | Total Tokens | Total USD | Median Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `temmo_claimdb_clean` | `gpt-4.1-mini` | `gpt-4.1-mini` | 0.8235 [0.7554, 0.8758] (n=153) | 0.8085 [0.6746, 0.8958] (n=47) | 0.8200 [0.7609, 0.8671] (n=200) | 0.348737 | 2,513,311 | $1.0390 | 6343.1 |
| `raw_long_context` | `gpt-4.1-mini` | `gpt-4.1-mini` | 0.8562 [0.7919, 0.9031] (n=153) | 0.5532 [0.4125, 0.6859] (n=47) | 0.7850 [0.7230, 0.8363] (n=200) | baseline | 3,280,654 | $1.3176 | 3388.2 |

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
