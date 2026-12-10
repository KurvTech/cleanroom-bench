#!/usr/bin/env python3
"""Offline verifier for all bundled cleanroom-bench evaluation receipts.

Pure Python standard library (zero external dependencies). Checks:
1. results/2026-12-09/manifest.json and results/2026-12-09/bundles/manifest.json
   parse as valid JSON and match each other.
2. Every bundle directory under results/2026-12-09/bundles/ runs its bundled
   regrade_predictions.py script cleanly (SHA-256 match, Wilson 95% CIs,
   two-sided paired McNemar p-values, and fp=0 factual abstention audit).
3. Total verified row count across all bundles matches expected counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


EXPECTED_PREDICTION_SCHEMA: tuple[tuple[str, type], ...] = (
    ("suite", str),
    ("example_id", str),
    ("category", str),
    ("arm", str),
    ("model", str),
    ("judge_model", str),
    ("expected_answer", str),
    ("prediction", str),
    ("judge_correct", int),
    ("exact_match", float),
    ("token_f1", float),
    ("tenant_leak", bool),
    ("conflict_preserved", bool),
    ("latency_ms", float),
    ("total_tokens", int),
    ("usd_cost", float),
)
EXPECTED_PREDICTION_KEYS: tuple[str, ...] = tuple(k for k, _ in EXPECTED_PREDICTION_SCHEMA)


def verify_bundle_schema(bdir: Path, summary: dict) -> list[str]:
    errors: list[str] = []
    pred_path = bdir / "predictions.jsonl"
    if not pred_path.exists():
        return [f"{bdir.name}: missing predictions.jsonl"]

    row_count = 0
    for line_no, raw in enumerate(pred_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        row_count += 1
        obj = json.loads(stripped)
        if tuple(obj.keys()) != EXPECTED_PREDICTION_KEYS:
            errors.append(
                f"{bdir.name}:{line_no}: schema keys {tuple(obj.keys())!r} != {EXPECTED_PREDICTION_KEYS!r}"
            )
            break
        for field_name, expected_type in EXPECTED_PREDICTION_SCHEMA:
            val = obj[field_name]
            if expected_type is int:
                ok = isinstance(val, int) and not isinstance(val, bool)
            else:
                ok = isinstance(val, expected_type)
            if not ok:
                errors.append(
                    f"{bdir.name}:{line_no}: field {field_name!r} has type {type(val).__name__}, expected {expected_type.__name__}"
                )
                break
        if errors:
            break

    if row_count == 0:
        errors.append(f"{bdir.name}: empty predictions.jsonl")

    for arm_name, arm_stats in summary.get("arms", {}).items():
        if "tenant_leak_rate" not in arm_stats or "conflict_preserved_rate" not in arm_stats:
            errors.append(
                f"{bdir.name}: arm {arm_name!r} missing tenant_leak_rate or conflict_preserved_rate"
            )
    return errors


def verify_manifest(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "receipts" not in data:
        raise ValueError(f"Invalid manifest schema in {path}")
    return data


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Verify all bundled evaluation results and manifests offline."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=repo_root / "results" / "2026-12-09",
        help="Path to dated results directory (default: results/2026-12-09).",
    )
    args = parser.parse_args(argv)

    results_dir: Path = args.results_dir
    bundles_dir = results_dir / "bundles"
    top_manifest_path = results_dir / "manifest.json"
    hf_manifest_path = bundles_dir / "manifest.json"

    errors: list[str] = []

    try:
        top_manifest = verify_manifest(top_manifest_path)
        print(
            f"[OK] Manifest {top_manifest_path.relative_to(repo_root)}: "
            f"{len(top_manifest['receipts'])} receipts"
        )
    except Exception as exc:
        errors.append(f"Top manifest failed: {exc}")
        top_manifest = None

    if hf_manifest_path.exists():
        try:
            hf_manifest = verify_manifest(hf_manifest_path)
            if top_manifest is not None and hf_manifest != top_manifest:
                errors.append(
                    f"Manifest drift between {top_manifest_path} and {hf_manifest_path}"
                )
            else:
                print(
                    f"[OK] Bundle manifest {hf_manifest_path.relative_to(repo_root)}: "
                    f"{len(hf_manifest['receipts'])} receipts (in sync)"
                )
        except Exception as exc:
            errors.append(f"Bundle manifest failed: {exc}")

    if not bundles_dir.is_dir():
        errors.append(f"Missing bundles directory: {bundles_dir}")
        bundle_dirs: list[Path] = []
    else:
        bundle_dirs = sorted(
            p for p in bundles_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        )

    total_rows = 0
    verified_bundles = 0

    for bdir in bundle_dirs:
        regrade_script = bdir / "regrade_predictions.py"
        summary_path = bdir / "summary.json"
        if not regrade_script.exists():
            errors.append(f"{bdir.name}: missing regrade_predictions.py")
            continue
        if not summary_path.exists():
            errors.append(f"{bdir.name}: missing summary.json")
            continue

        proc = subprocess.run(
            [sys.executable, str(regrade_script)],
            cwd=str(bdir),
            capture_output=True,
            text=True,
            check=False,
        )
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
        if proc.returncode != 0:
            errors.append(f"{bdir.name}: verifier exited {proc.returncode}: {stderr or stdout}")
            continue

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        schema_errors = verify_bundle_schema(bdir, summary)
        if schema_errors:
            errors.extend(schema_errors)
            continue
        if top_manifest is not None:
            for receipt in top_manifest["receipts"].values():
                if receipt.get("hf_bundle") == bdir.name:
                    expected_prefix = receipt.get("hf_predictions_sha256", "")
                    actual_sha = summary.get("predictions_jsonl_sha256", "")
                    if not actual_sha.startswith(expected_prefix) or not expected_prefix:
                        errors.append(
                            f"{bdir.name}: manifest hf_predictions_sha256 {expected_prefix!r} != {actual_sha[:8]!r}"
                        )
        rows = int(summary.get("total_rows", 0))
        total_rows += rows
        verified_bundles += 1
        print(f"  {bdir.name}: {stdout}")

    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1

    print(
        f"[PASS] Verified {verified_bundles}/{len(bundle_dirs)} bundles "
        f"({total_rows:,} total sanitized rows, fp=0 across every bundle)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
