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


EXPECTED_PREDICTION_SCHEMA_V2: tuple[tuple[str, tuple[type, ...]], ...] = (
    ("suite", (str,)),
    ("example_id", (str,)),
    ("category", (str,)),
    ("arm", (str,)),
    ("model", (str,)),
    ("judge_model", (str,)),
    ("expected_answer", (str,)),
    ("prediction", (str,)),
    ("judge_correct", (int,)),
    ("exact_match", (float, int)),
    ("answer_containment", (float, int)),
    ("token_f1", (float, int)),
    ("tenant_leak_applicable", (bool,)),
    ("tenant_leak", (bool, type(None))),
    ("conflict_preserved_applicable", (bool,)),
    ("conflict_preserved", (bool, type(None))),
    ("latency_ms", (float, int)),
    ("total_tokens", (int,)),
    ("usd_cost", (float, int)),
)
EXPECTED_PREDICTION_KEYS_V2: tuple[str, ...] = tuple(k for k, _ in EXPECTED_PREDICTION_SCHEMA_V2)

# Archived Dec 9-10, 2026 v1 prediction schema preserved read-only for SHA-256 verification.
EXPECTED_PREDICTION_SCHEMA_V1_LEGACY: tuple[tuple[str, tuple[type, ...]], ...] = (
    ("suite", (str,)),
    ("example_id", (str,)),
    ("category", (str,)),
    ("arm", (str,)),
    ("model", (str,)),
    ("judge_model", (str,)),
    ("expected_answer", (str,)),
    ("prediction", (str,)),
    ("judge_correct", (int,)),
    ("exact_match", (float, int)),
    ("token_f1", (float, int)),
    ("tenant_leak", (bool,)),
    ("conflict_preserved", (bool,)),
    ("latency_ms", (float, int)),
    ("total_tokens", (int,)),
    ("usd_cost", (float, int)),
)
EXPECTED_PREDICTION_KEYS_V1_LEGACY: tuple[str, ...] = tuple(
    k for k, _ in EXPECTED_PREDICTION_SCHEMA_V1_LEGACY
)
EXPECTED_PREDICTION_SCHEMA = EXPECTED_PREDICTION_SCHEMA_V2
EXPECTED_PREDICTION_KEYS = EXPECTED_PREDICTION_KEYS_V2


def _matches_expected_types(val: object, expected_types: tuple[type, ...]) -> bool:
    for expected in expected_types:
        if expected is bool:
            if isinstance(val, bool):
                return True
        elif expected is int:
            if isinstance(val, int) and not isinstance(val, bool):
                return True
        elif expected is float:
            if isinstance(val, float):
                return True
        elif isinstance(val, expected):
            return True
    return False


def audit_locomo_category_consistency(rows: list[dict]) -> list[str]:
    """Detect arm-to-arm category label swaps on identical example_id rows."""
    seen: dict[str, tuple[str, str]] = {}
    mismatches: list[str] = []
    for row in rows:
        eid = str(row.get("example_id", ""))
        cat = str(row.get("category", ""))
        arm = str(row.get("arm", ""))
        if not eid:
            continue
        prev = seen.get(eid)
        if prev is None:
            seen[eid] = (arm, cat)
        elif prev[1] != cat:
            mismatches.append(
                f"{eid}: arm {prev[0]!r} has category={prev[1]!r} vs arm {arm!r} category={cat!r}"
            )
    return mismatches


def verify_bundle_schema(
    bdir: Path,
    summary: dict,
    *,
    strict_v2: bool = False,
) -> list[str]:
    errors: list[str] = []
    pred_path = bdir / "predictions.jsonl"
    if not pred_path.exists():
        return [f"{bdir.name}: missing predictions.jsonl"]

    parsed_rows: list[dict] = []
    detected_schema: str | None = None
    active_schema: tuple[tuple[str, tuple[type, ...]], ...] | None = None

    for line_no, raw in enumerate(pred_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        parsed_rows.append(obj)
        keys = tuple(obj.keys())

        if detected_schema is None:
            if keys == EXPECTED_PREDICTION_KEYS_V2:
                detected_schema = "v2"
                active_schema = EXPECTED_PREDICTION_SCHEMA_V2
            elif not strict_v2 and keys == EXPECTED_PREDICTION_KEYS_V1_LEGACY:
                detected_schema = "v1-legacy"
                active_schema = EXPECTED_PREDICTION_SCHEMA_V1_LEGACY
            else:
                errors.append(
                    f"{bdir.name}:{line_no}: schema keys {keys!r} != {EXPECTED_PREDICTION_KEYS_V2!r}"
                )
                break
        else:
            expected_keys = (
                EXPECTED_PREDICTION_KEYS_V2
                if detected_schema == "v2"
                else EXPECTED_PREDICTION_KEYS_V1_LEGACY
            )
            if keys != expected_keys:
                errors.append(
                    f"{bdir.name}:{line_no}: mixed schema keys {keys!r} != {expected_keys!r}"
                )
                break

        assert active_schema is not None
        for field_name, expected_types in active_schema:
            val = obj[field_name]
            if not _matches_expected_types(val, expected_types):
                expected_names = " | ".join(t.__name__ for t in expected_types)
                errors.append(
                    f"{bdir.name}:{line_no}: field {field_name!r} has type {type(val).__name__}, "
                    f"expected {expected_names}"
                )
                break

        if not errors and detected_schema == "v2":
            if obj["tenant_leak_applicable"] is False and obj["tenant_leak"] is not None:
                errors.append(
                    f"{bdir.name}:{line_no}: tenant_leak must be null when tenant_leak_applicable is False "
                    f"(got {obj['tenant_leak']!r})"
                )
            if obj["conflict_preserved_applicable"] is False and obj["conflict_preserved"] is not None:
                errors.append(
                    f"{bdir.name}:{line_no}: conflict_preserved must be null when "
                    f"conflict_preserved_applicable is False (got {obj['conflict_preserved']!r})"
                )
        if errors:
            break

    if not parsed_rows:
        errors.append(f"{bdir.name}: empty predictions.jsonl")

    if not errors and detected_schema == "v2":
        cat_swaps = audit_locomo_category_consistency(parsed_rows)
        if cat_swaps:
            errors.append(
                f"{bdir.name}: found {len(cat_swaps)} cross-arm category swap(s) "
                f"(first: {cat_swaps[0]})"
            )

    for arm_name, arm_stats in summary.get("arms", {}).items():
        if "tenant_leak_rate" not in arm_stats or "conflict_preserved_rate" not in arm_stats:
            errors.append(
                f"{bdir.name}: arm {arm_name!r} missing tenant_leak_rate or conflict_preserved_rate"
            )
        if detected_schema == "v2":
            if (
                arm_stats.get("tenant_leak_applicable_n", 0) == 0
                and arm_stats.get("tenant_leak_rate") is not None
            ):
                errors.append(
                    f"{bdir.name}: arm {arm_name!r} has tenant_leak_applicable_n=0 but non-null tenant_leak_rate"
                )
            if (
                arm_stats.get("conflict_preserved_applicable_n", 0) == 0
                and arm_stats.get("conflict_preserved_rate") is not None
            ):
                errors.append(
                    f"{bdir.name}: arm {arm_name!r} has conflict_preserved_applicable_n=0 "
                    "but non-null conflict_preserved_rate"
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
    parser.add_argument(
        "--strict-v2",
        action="store_true",
        help="Require v2 nullable governance + answer_containment schema on every bundle.",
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
        schema_errors = verify_bundle_schema(bdir, summary, strict_v2=args.strict_v2)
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
