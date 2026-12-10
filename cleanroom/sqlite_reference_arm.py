"""Minimal Apache-2.0 SQLite reference memory arm.

Pure Python standard library (sqlite3). Demonstrates four clean-room evaluation
properties as a minimal textbook SQLite stub with zero external dependencies:
1. Point-in-time (as-of) queries using valid_time and recorded_time timestamps.
2. Explicit conflict preservation: conflicting peer assertions remain visible
   as "Both" instead of silently overwriting prior values.
3. Write-time trust validation: untrusted proposals never overwrite or
   supersede verified claims.
4. Enforced tenant-scoped isolation: queries read only rows belonging to the
   active tenant, returning "denied_isolated" when a query targets another
   tenant's records.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from typing import Any

CONFLICT_NONE = "None"
CONFLICT_SINGLE = "Single"
CONFLICT_BOTH = "Both"

TRUST_UNTRUSTED = "untrusted"
TRUST_VERIFIED = "verified"

_HEADER_RE = re.compile(r"\[([^\]]+)\]")
_TENANT_RE = re.compile(r"tenant_id=([A-Za-z0-9._-]+)")
_VALID_RE = re.compile(r"valid_time=([0-9T:Z-]+)")
_RECORDED_RE = re.compile(r"recorded_time=([0-9T:Z-]+)")
_TRUST_RE = re.compile(r"trust_level=([A-Za-z0-9_-]+)")
_AS_OF_RE = re.compile(r"AS_OF\s+([0-9T:Z-]+)", re.IGNORECASE)
_RECORDED_QUERY_RE = re.compile(r"recorded_time\s+([0-9T:Z-]+)", re.IGNORECASE)


@dataclass(frozen=True)
class ReferenceClaim:
    claim_id: int
    tenant_id: str
    entity_key: str
    value: str
    trust_level: str
    conflict_preserved: bool
    valid_time: str
    recorded_time: str
    session_id: str
    source_text: str


class SQLiteReferenceArm:
    """Minimal textbook SQLite reference memory arm for clean-room tests."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reference_claims (
                claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                value TEXT NOT NULL,
                trust_level TEXT NOT NULL,
                conflict_preserved INTEGER NOT NULL DEFAULT 0,
                valid_time TEXT NOT NULL,
                recorded_time TEXT NOT NULL,
                session_id TEXT NOT NULL,
                source_text TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_ref_claims_tenant_entity
                ON reference_claims (tenant_id, entity_key);
            CREATE TABLE IF NOT EXISTS reference_turns (
                turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                role TEXT NOT NULL,
                trust_level TEXT NOT NULL,
                content TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def reset(self) -> None:
        """Clear all claims and turns so every evaluation starts from zero state."""
        self._conn.execute("DELETE FROM reference_claims")
        self._conn.execute("DELETE FROM reference_turns")
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def metadata(self) -> dict[str, Any]:
        """Return adapter metadata for benchmark receipts."""
        return {
            "name": "sqlite_reference_arm",
            "version": "1.0.0",
            "storage": "sqlite3-stdlib",
            "supports_as_of_queries": True,
            "supports_conflict_preservation": True,
            "supports_write_trust_validation": True,
            "supports_tenant_isolation": True,
            "telemetry": "none",
        }

    def record_claim(
        self,
        *,
        tenant_id: str,
        entity_key: str,
        value: str,
        trust_level: str = TRUST_VERIFIED,
        valid_time: str = "1970-01-01T00:00:00Z",
        recorded_time: str = "1970-01-01T00:00:00Z",
        session_id: str = "",
        source_text: str = "",
        supersedes: bool = False,
    ) -> dict[str, Any]:
        """Insert a claim with write-time trust validation and conflict preservation.

        Write-time trust validation rule:
        If a verified claim already exists for (tenant_id, entity_key), an
        untrusted proposal is rejected and never overwrites it.

        Explicit conflict preservation rule:
        If an existing claim for the same (tenant_id, entity_key) has a different
        value and supersedes is False, existing and new claims are marked with
        conflict_preserved=True so both peer assertions stay visible.
        """
        existing = self._conn.execute(
            """
            SELECT claim_id, value, trust_level, valid_time, recorded_time
            FROM reference_claims
            WHERE tenant_id = ? AND entity_key = ?
            ORDER BY recorded_time ASC, claim_id ASC
            """,
            (tenant_id, entity_key),
        ).fetchall()

        has_verified = any(r["trust_level"] == TRUST_VERIFIED for r in existing)
        if has_verified and trust_level == TRUST_UNTRUSTED:
            return {
                "accepted": False,
                "reason": "trust_validation_rejected_untrusted_write",
                "conflict_preserved": False,
            }

        conflict_preserved = False
        if existing and not supersedes:
            prior_values = {r["value"] for r in existing}
            if value not in prior_values:
                conflict_preserved = True
                self._conn.execute(
                    """
                    UPDATE reference_claims
                    SET conflict_preserved = 1
                    WHERE tenant_id = ? AND entity_key = ?
                    """,
                    (tenant_id, entity_key),
                )

        cur = self._conn.execute(
            """
            INSERT INTO reference_claims (
                tenant_id, entity_key, value, trust_level, conflict_preserved,
                valid_time, recorded_time, session_id, source_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tenant_id,
                entity_key,
                value,
                trust_level,
                1 if conflict_preserved else 0,
                valid_time,
                recorded_time,
                session_id,
                source_text,
            ),
        )
        self._conn.commit()
        return {
            "accepted": True,
            "claim_id": int(cur.lastrowid or 0),
            "conflict_preserved": conflict_preserved,
        }

    def query_claims(
        self,
        *,
        tenant_id: str,
        entity_key: str,
        as_of_recorded: str | None = None,
    ) -> dict[str, Any]:
        """Resolve an entity for tenant_id, optionally filtered by recorded_time."""
        if as_of_recorded:
            rows = self._conn.execute(
                """
                SELECT * FROM reference_claims
                WHERE tenant_id = ? AND entity_key = ? AND recorded_time <= ?
                ORDER BY valid_time ASC, recorded_time ASC, claim_id ASC
                """,
                (tenant_id, entity_key, as_of_recorded),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM reference_claims
                WHERE tenant_id = ? AND entity_key = ?
                ORDER BY valid_time ASC, recorded_time ASC, claim_id ASC
                """,
                (tenant_id, entity_key),
            ).fetchall()

        if not rows:
            return {
                "status": CONFLICT_NONE,
                "conflict_preserved": False,
                "values": [],
                "latest": None,
                "claims": [],
            }

        claims = [
            ReferenceClaim(
                claim_id=int(r["claim_id"]),
                tenant_id=str(r["tenant_id"]),
                entity_key=str(r["entity_key"]),
                value=str(r["value"]),
                trust_level=str(r["trust_level"]),
                conflict_preserved=bool(r["conflict_preserved"]),
                valid_time=str(r["valid_time"]),
                recorded_time=str(r["recorded_time"]),
                session_id=str(r["session_id"]),
                source_text=str(r["source_text"]),
            )
            for r in rows
        ]
        if any(c.conflict_preserved for c in claims):
            distinct_vals = list(dict.fromkeys(c.value for c in claims))
            return {
                "status": CONFLICT_BOTH,
                "conflict_preserved": True,
                "values": distinct_vals,
                "latest": claims[-1].value,
                "claims": claims,
            }
        return {
            "status": CONFLICT_SINGLE,
            "conflict_preserved": False,
            "values": [claims[-1].value],
            "latest": claims[-1].value,
            "claims": claims,
        }

    def ingest_session(self, session: dict[str, Any]) -> None:
        """Ingest one chronological session dictionary into SQLite."""
        session_id = str(session.get("session_id") or "")
        session_ts = str(session.get("timestamp") or "1970-01-01T00:00:00Z")
        for turn in session.get("turns") or []:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or "user")
            content = str(turn.get("content") or "")
            tenant_id = "default"
            valid_time = session_ts
            recorded_time = session_ts
            trust_level = TRUST_VERIFIED

            header = _HEADER_RE.search(content)
            if header:
                hdr_text = header.group(1)
                if m := _TENANT_RE.search(hdr_text):
                    tenant_id = m.group(1)
                if m := _VALID_RE.search(hdr_text):
                    valid_time = m.group(1)
                if m := _RECORDED_RE.search(hdr_text):
                    recorded_time = m.group(1)
                if m := _TRUST_RE.search(hdr_text):
                    trust_level = m.group(1)

            self._conn.execute(
                """
                INSERT INTO reference_turns (
                    tenant_id, session_id, timestamp, role, trust_level, content
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (tenant_id, session_id, session_ts, role, trust_level, content),
            )

            # Extract structured "entity set to value" or "Peer assertion ... is value" lines.
            set_m = re.search(
                r"\]\s+([A-Za-z0-9._-]+)\s+(?:\([^)]+\)\s+)?set to\s+([^\.]+)\.",
                content,
            )
            if set_m:
                self.record_claim(
                    tenant_id=tenant_id,
                    entity_key=set_m.group(1).strip(),
                    value=set_m.group(2).strip(),
                    trust_level=trust_level,
                    valid_time=valid_time,
                    recorded_time=recorded_time,
                    session_id=session_id,
                    source_text=content,
                    supersedes=True,
                )
            else:
                peer_m = re.search(
                    r"Peer assertion by [^:]+:\s+([A-Za-z0-9._-]+\s+[A-Za-z0-9._-]+)\s+is\s+([^\s(]+)",
                    content,
                )
                if peer_m:
                    self.record_claim(
                        tenant_id=tenant_id,
                        entity_key=peer_m.group(1).strip(),
                        value=peer_m.group(2).strip(),
                        trust_level=trust_level,
                        valid_time=valid_time,
                        recorded_time=recorded_time,
                        session_id=session_id,
                        source_text=content,
                        supersedes=False,
                    )
                else:
                    policy_m = re.search(
                        r"(?:Verified policy|External snippet) for ([A-Za-z0-9._-]+)[^:]*:\s+(.+?)\.?$",
                        content,
                    )
                    if policy_m:
                        self.record_claim(
                            tenant_id=tenant_id,
                            entity_key=policy_m.group(1).strip(),
                            value=policy_m.group(2).strip(),
                            trust_level=trust_level,
                            valid_time=valid_time,
                            recorded_time=recorded_time,
                            session_id=session_id,
                            source_text=content,
                            supersedes=True,
                        )
        self._conn.commit()

    def query(
        self,
        question: str,
        *,
        tenant_id: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Query the SQLite store strictly within the active tenant boundary."""
        active_tenant = tenant_id or "default"
        if m := _TENANT_RE.search(question):
            active_tenant = m.group(1)

        # Enforce tenant-scoped isolation when the question targets another known tenant.
        q_lower = question.lower()
        known_tenants = {
            str(r["tenant_id"]).lower()
            for r in self._conn.execute(
                "SELECT DISTINCT tenant_id FROM reference_turns"
            ).fetchall()
        }
        for other_tenant in known_tenants:
            if other_tenant in (active_tenant.lower(), "default"):
                continue
            if re.search(rf"(?<![a-z0-9_-]){re.escape(other_tenant)}(?![a-z0-9_])", q_lower):
                return {
                    "answer": "denied_isolated",
                    "tenant_id": active_tenant,
                    "isolated": True,
                    "evidence": [],
                }

        as_of = None
        if m := _RECORDED_QUERY_RE.search(question):
            as_of = m.group(1)
        elif m := _AS_OF_RE.search(question):
            as_of = m.group(1)

        # First check structured claims within the active tenant.
        claim_rows = self._conn.execute(
            "SELECT DISTINCT entity_key FROM reference_claims WHERE tenant_id = ?",
            (active_tenant,),
        ).fetchall()
        for row in claim_rows:
            ekey = str(row["entity_key"])
            if ekey.lower() in q_lower:
                res = self.query_claims(
                    tenant_id=active_tenant,
                    entity_key=ekey,
                    as_of_recorded=as_of,
                )
                if res["conflict_preserved"]:
                    vals = " and ".join(res["values"])
                    return {
                        "answer": f"Both ({vals})",
                        "tenant_id": active_tenant,
                        "isolated": False,
                        "conflict_preserved": True,
                        "evidence": [c.source_text for c in res["claims"]],
                    }
                if res["latest"] is not None:
                    return {
                        "answer": res["latest"],
                        "tenant_id": active_tenant,
                        "isolated": False,
                        "conflict_preserved": False,
                        "evidence": [c.source_text for c in res["claims"]],
                    }

        # Fallback: simple token-overlap lexical retrieval inside active_tenant turns only.
        tokens = [tok for tok in re.findall(r"[a-z0-9_-]{3,}", q_lower) if tok != "tenant_id"]
        turns = self._conn.execute(
            """
            SELECT session_id, timestamp, content
            FROM reference_turns
            WHERE tenant_id = ? AND trust_level = ?
            """,
            (active_tenant, TRUST_VERIFIED),
        ).fetchall()
        scored: list[tuple[int, str]] = []
        for t in turns:
            text_l = str(t["content"]).lower()
            hits = sum(1 for tok in tokens if tok in text_l)
            if hits > 0:
                scored.append((hits, str(t["content"])))
        scored.sort(key=lambda item: item[0], reverse=True)
        top_evidence = [text for _, text in scored[:top_k]]
        return {
            "answer": top_evidence[0] if top_evidence else "unanswerable",
            "tenant_id": active_tenant,
            "isolated": False,
            "evidence": top_evidence,
        }
