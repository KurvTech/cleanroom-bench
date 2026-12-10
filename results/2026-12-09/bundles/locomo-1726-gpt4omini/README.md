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
- **`predictions.jsonl` SHA-256:** `ce97b1306266b41aec292dcb4559be504d7a191fa8a47376631682ee048b594d`
- **Total exported rows:** `1726`
- **Top non-Kurv baseline for McNemar tests:** `temmo_claimdb_clean`

| Arm | Model | Judge | Std Cat 1-4 (95% CI) | Cat 5 Adv (95% CI) | Overall All-Q (95% CI) | McNemar p vs Baseline | Total Tokens | Total USD | Median Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `temmo_claimdb_clean` | `gpt-4o-mini` | `gpt-4.1-mini` | 0.6734 [0.6478, 0.6980] (n=1341) | 0.8338 [0.7933, 0.8676] (n=385) | 0.7092 [0.6873, 0.7301] (n=1726) | baseline | 21,661,297 | $3.3436 | 6932.7 |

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
