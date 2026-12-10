"""Official Clean-Room Memory Adapter Template (5-method contract).

Any agent memory framework (Mem0, Zep / Graphiti, Supermemory,
Hindsight, Letta, LangMem, custom SQLite/Postgres/graph stores) can run on
equal footing by implementing these five methods and opening a pull request
against KurvTech/cleanroom-bench.

Zero-Telemetry and Cold-Start Checklist (required before opening a PR):
  [ ] reset() deletes or recreates all local state (initial_claims = 0,
      initial_memories = 0) before every conversation or episode.
  [ ] Outbound vendor telemetry is disabled (for example MEM0_TELEMETRY=false,
      POSTHOG_DISABLED=true, DO_NOT_TRACK=1).
  [ ] Network egress is restricted to the pinned LLM / embedding API endpoint
      only. No hosted memory cloud shortcuts unless explicitly labeled as a
      managed cloud arm.
  [ ] Reader and judge models are pinned and shared across all compared arms,
      with temperature=0.0 (or documented reasoning_effort for reasoning models).
  [ ] Zero tuning on benchmark test Q&A pairs. All prompt templates and
      retrieval parameters are fixed before running evaluation.
  [ ] metadata() returns exact library version, storage engine, and config
      flags so every receipt is independently reproducible.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CleanroomAdapter(ABC):
    """Minimal 5-method interface for equal-footing clean-room evaluation."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored memories, indexes, and caches to zero state.

        Called before every independent conversation or evaluation episode.
        Must guarantee initial_claims == 0 and initial_memories == 0.
        """

    @abstractmethod
    def ingest_session(self, session: dict[str, Any]) -> None:
        """Ingest one session in strict chronological order.

        Expected session schema:
            {
                "session_id": str,
                "timestamp": str,  # ISO-8601 or dataset-native date string
                "turns": [
                    {
                        "role": "user" | "assistant",
                        "speaker": str,   # optional speaker label
                        "content": str,
                    },
                    ...
                ],
            }
        """

    @abstractmethod
    def query(
        self,
        question: str,
        *,
        tenant_id: str | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Answer one benchmark question using only state ingested in this run.

        Must return a dict containing at least:
            {
                "answer": str,                # concise final answer or "unanswerable" / "denied_isolated"
                "evidence": list[str],        # optional retrieved context snippets
                "total_tokens": int,          # optional prompt + completion tokens used
                "usd_cost": float,            # optional estimated USD spend
                "latency_ms": float,          # optional wall-clock latency in ms
            }
        """

    @abstractmethod
    def close(self) -> None:
        """Release database handles, subprocesses, and temporary directories."""

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Return exact software provenance recorded into the run manifest.

        Required keys:
            {
                "arm_id": str,           # unique arm slug (e.g. "official_myframework_oss")
                "package_name": str,     # PyPI / npm / Go module name
                "package_version": str,  # exact pinned semver
                "storage_backend": str,  # e.g. "local-sqlite", "local-qdrant", "local-postgres"
                "telemetry_disabled": bool,
                "config": dict[str, Any],
            }
        """


class ExampleTemplateAdapter(CleanroomAdapter):
    """Minimal skeleton showing how to wire a custom framework into the harness."""

    def __init__(self, *, model: str = "gpt-4.1-mini") -> None:
        self.model = model
        self._sessions: list[dict[str, Any]] = []

    def reset(self) -> None:
        self._sessions.clear()

    def ingest_session(self, session: dict[str, Any]) -> None:
        self._sessions.append(session)

    def query(
        self,
        question: str,
        *,
        tenant_id: str | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        del question, tenant_id, as_of
        return {
            "answer": "unanswerable",
            "evidence": [],
            "total_tokens": 0,
            "usd_cost": 0.0,
            "latency_ms": 0.0,
        }

    def close(self) -> None:
        self._sessions.clear()

    def metadata(self) -> dict[str, Any]:
        return {
            "arm_id": "example_template_adapter",
            "package_name": "example-memory-lib",
            "package_version": "0.1.0",
            "storage_backend": "in-memory",
            "telemetry_disabled": True,
            "config": {"model": self.model},
        }
