#!/usr/bin/env python3
"""Exhaustive OSS public release hygiene scanner for cleanroom-bench.

Scans EVERY file in the repository (including results/2026-12-09/bundles/**) for:
- API keys, tokens, and credentials
- Private ticket IDs (MOAR-*)
- Internal hostnames, Tailnet domains, private cluster node names, and local paths
- Proprietary internal architecture codenames, version tags (v5..v15), and files
- Internal implementation mechanics (secret-sauce terms) and adversarial phrasing
- Internal journal / doc UUIDs and private recordkeeping paths
- Synthetic vendor emulator references
- Em dashes (U+2014) and internal agent instruction files (AGENTS.md / CLAUDE.md)

Exits 0 only when findings == 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        "AGENTS.md",
        "CLAUDE.md",
        ".env",
        "claimdb_v14_submodular.py",
        "cleanroom_live_runner.py",
        "cleanroom_protocol_reference.py",
    }
)

FORBIDDEN_PATH_PARTS: frozenset[str] = frozenset({".project"})

# Rules checked across all text files (except this scanner's own pattern definitions).
LEAK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{12,}")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{12,}")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{12,})")),
    ("linear_api_key", re.compile(r"\blin_api_[A-Za-z0-9]{12,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}")),
    ("private_ticket_id", re.compile(r"\bMOAR-\d+\b", re.IGNORECASE)),
    ("staging_hostname", re.compile(r"staging\.kurv\.tech", re.IGNORECASE)),
    ("tailnet_hostname", re.compile(r"\.ts\.net\b", re.IGNORECASE)),
    ("internal_infra_host", re.compile(r"\b(?:ragdb|gpu-01|mega-01|kurv-home-lab|kurv-cs-lab|tail0d6baf)\b", re.IGNORECASE)),
    ("private_rfc1918_ip", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b")),
    ("personal_path", re.compile(r"(?:/Users/|/home/)")),
    (
        "proprietary_codename",
        re.compile(
            r"(?:5-" + r"Lobe|Scout\+Referee|kurv_jaz_hybrid_clean|Kurv\+JAZ|OmissionManifest|\bFJD1\b|\bcogops\b|claimdb_v14_submodular|\bSh" + r"eaf\b|\bConf" + r"ormal\b|E-ME" + r"SI|PG" + r"K-1)",
            re.IGNORECASE,
        ),
    ),
    (
        "internal_claimdb_version",
        re.compile(r"ClaimDB\s+v(?:5|6|7|8|9|10|11|12|13|14|15|16)\b", re.IGNORECASE),
    ),
    (
        "internal_version_tag",
        re.compile(r"\bv(?:5|6|7|8|9|10|11|12|13|14|15|16)\b"),
    ),
    ("secret_sauce_belnap", re.compile(r"belnap", re.IGNORECASE)),
    ("internal_column_s6_leak", re.compile(r"s6_leak", re.IGNORECASE)),
    (
        "secret_sauce_four_valued",
        re.compile(r"(?:four-valued|\(T/F/B/N\)|both_preserved)", re.IGNORECASE),
    ),
    ("secret_sauce_authority_tier", re.compile(r"authority[_ ]tier", re.IGNORECASE)),
    ("secret_sauce_generated_inference", re.compile(r"generatedinference", re.IGNORECASE)),
    ("secret_sauce_authoritative_enum", re.compile(r"\bAuthoritative\b")),
    ("secret_sauce_write_gate", re.compile(r"\bWrite Gate\b")),
    (
        "secret_sauce_rls_internals",
        re.compile(
            r"(?:bypassrls|force\s+row\s+level(?:\s+security)?|force\s+rls|app\.tenant_id)",
            re.IGNORECASE,
        ),
    ),
    ("secret_sauce_rls_acronym", re.compile(r"\bRLS\b")),
    (
        "adversarial_phrasing",
        re.compile(r"\bcompeti" + r"tors?\b", re.IGNORECASE),
    ),
    (
        "meta_prompt_leak",
        re.compile(
            r"(?:abstract\s+" + r"internal|peer-" + r"respectful)",
            re.IGNORECASE,
        ),
    ),
    (
        "excluded_project_ref",
        re.compile(r"(?:gbra" + r"in|garry\s*" + r"tan)", re.IGNORECASE),
    ),
    (
        "excluded_receipt_hash",
        re.compile(
            r"(?:6ad4" + r"03cc|7edd" + r"1b57|8105" + r"7f7f|5a67" + r"ae2d)",
            re.IGNORECASE,
        ),
    ),
    ("synthetic_emulator_ref", re.compile(r"cleanroom_protocol_reference", re.IGNORECASE)),
    ("internal_journal_uuid", re.compile(r"\bentry-[0-9a-f]{8}\b", re.IGNORECASE)),
    ("internal_doc_id", re.compile(r"\bdoc_01[0-9A-Za-z]*\b")),
    ("private_project_dir_ref", re.compile(r"\.project/")),
    ("internal_runner_ref", re.compile(r"cleanroom_live_runner")),
    ("old_repo_slug", re.compile(r"temmo-bench-public")),
)

FORBIDDEN_PATH_PATTERN: re.Pattern[str] = re.compile(
    r"(?:gbra" + r"in|garry" + r"tan)",
    re.IGNORECASE,
)

UNIVERSAL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("em_dash", re.compile("\u2014")),
)


def is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            sample = fh.read(4096)
        return b"\x00" in sample
    except OSError:
        return True


def scan_repo(repo_root: Path) -> tuple[int, list[str]]:
    findings: list[str] = []
    files_scanned = 0
    self_path = Path(__file__).resolve()

    for path in sorted(repo_root.rglob("*")):
        rel = path.relative_to(repo_root)
        if any(part == ".git" for part in rel.parts):
            continue
        if any(part == "__pycache__" for part in rel.parts):
            continue

        if any(part in FORBIDDEN_PATH_PARTS for part in rel.parts):
            findings.append(f"[PATH] {rel}: forbidden directory component")
            continue

        path_match = FORBIDDEN_PATH_PATTERN.search(rel.as_posix())
        if path_match:
            findings.append(
                f"[PATH] {rel}: forbidden path token {path_match.group(0)!r}"
            )
            if path.is_dir():
                continue

        if path.is_dir():
            continue

        if path.name in FORBIDDEN_FILENAMES:
            findings.append(f"[FILE] {rel}: forbidden filename")

        if is_binary_file(path):
            continue

        files_scanned += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        is_self = path.resolve() == self_path

        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in UNIVERSAL_RULES:
                if pattern.search(line):
                    findings.append(
                        f"[{rule_name}] {rel}:{line_no}: {line.strip()[:120]}"
                    )
            if is_self:
                continue
            for rule_name, pattern in LEAK_RULES:
                m = pattern.search(line)
                if m:
                    findings.append(
                        f"[{rule_name}] {rel}:{line_no}: matched {m.group(0)!r} in {line.strip()[:120]}"
                    )

    return files_scanned, findings


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run OSS public release hygiene scan across cleanroom-bench."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=repo_root,
        help="Repository root to scan (default: repo root).",
    )
    args = parser.parse_args(argv)

    files_scanned, findings = scan_repo(args.root.resolve())
    if findings:
        print(
            f"[FAIL] Found {len(findings)} public-release hygiene violation(s) "
            f"across {files_scanned} scanned files:",
            file=sys.stderr,
        )
        for item in findings:
            print(f"  {item}", file=sys.stderr)
        return 1

    print(
        f"[PASS] Public-release hygiene clean: 0 findings across {files_scanned} scanned files."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
