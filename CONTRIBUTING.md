# Contributing an official adapter

`cleanroom-bench` runs every memory framework under the same cold-start, zero-telemetry, zero-tuning rules. We welcome pull requests from framework authors, maintainers, and independent researchers who want to add a new adapter, bump a pinned package version, or improve default configuration flags for an existing system (`Mem0`, `Zep / Graphiti`, `Supermemory`, `Hindsight`, `Letta`, or any custom engine).

## Adapter contract

Implement the five methods defined in [adapters/TEMPLATE.py](adapters/TEMPLATE.py):

1. `reset()` clears all stored memories, indexes, and local files so every conversation or episode starts at `initial_claims = 0` and `initial_memories = 0`.
2. `ingest_session(session)` ingests one session dictionary in chronological order without peeking ahead at future sessions or questions.
3. `query(question, tenant_id=None, as_of=None)` answers one question using only data ingested during the current run.
4. `close()` releases database handles, subprocesses, and temporary directories.
5. `metadata()` returns exact software provenance: `arm_id`, `package_name`, `package_version`, `storage_backend`, `telemetry_disabled`, and `config`.

## Cold-start and equal-footing rules

Before opening a pull request, confirm that your adapter meets all six requirements:

1. **Zero preloaded state.** `verify_cleanroom_isolation()` must pass with `initial_claims = 0`, `initial_memories = 0`, and `initial_journal_entries = 0`.
2. **Telemetry disabled.** Disable outbound vendor analytics in code and environment variables (for example `MEM0_TELEMETRY=false`, `POSTHOG_DISABLED=true`, `DO_NOT_TRACK=1`).
3. **Egress scoped to pinned model endpoints.** Only call the pinned LLM and embedding provider APIs used by the comparison arms. If your arm evaluates a managed cloud memory service rather than a local open-source package, label `storage_backend` and `arm_id` clearly as a managed cloud arm.
4. **Identical reader and judge models.** Use the same pinned reader model, `temperature = 0.0` (or documented `reasoning_effort`), and judge prompt as the compared arms.
5. **Zero tuning on benchmark test Q&A pairs.** Do not branch on dataset question IDs, hardcode benchmark facts, or fit prompts to test-set answers.
6. **Clean public hygiene.** Never commit API keys, local filesystem paths, private hostnames, or raw unredacted logs.

## Submitting your pull request

1. Add your adapter under `adapters/<framework_name>.py`, subclassing `CleanroomAdapter` from `adapters/TEMPLATE.py`.
2. Include exact dependency versions and setup instructions in the module docstring so any reviewer can reproduce the run in a fresh container.
3. If you include exported evaluation bundles under `results/<YYYY-MM-DD>/bundles/<bundle-name>/`, generate them with `scripts/export_hf_leaderboard_bundle.py` so they ship `predictions.jsonl`, `summary.json`, `README.md`, and `regrade_predictions.py`.
4. Run both verification scripts before opening the pull request:

```bash
python3 scripts/verify_all_bundles.py
python3 scripts/verify_public_clean.py
```

Both scripts must exit `0` with zero findings.
