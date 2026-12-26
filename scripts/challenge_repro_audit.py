#!/usr/bin/env python3
"""Public reproducible verification and self-audit gate for cleanroom-bench.

Pure Python standard library (zero third-party dependencies). Any peer maintainer,
researcher, or evaluator can run:

    python3 scripts/challenge_repro_audit.py --strict

Verifies five fail-closed gates:
1. Headline counts and per-bundle rows, SHA-256 prefixes, and accuracies in
   README.md match results/2026-12-09/manifest.json and all 18 prediction bundles
   on disk (18/18 bundles, 11,413 rows, fp = 0).
2. Every published McNemar p-value in README.md and manifest.json carries explicit
   discordant counts (b, c), never underflows to p = 0.0000, and matches exact
   two-sided binomial calculation within 1e-4 relative tolerance (auto-rejecting
   asymptotic chi-squared approximations).
3. Every partial or timeout-capped peer run (including Honcho 48/60*) discloses
   its full-denominator score (23/60 = 38.3%) in the same entry.
4. Every verified slice where a baseline or peer system outperforms Temmo ClaimDB
   (Full-Context 85.13% vs 80.78% on Factual Cat 1-4, Raw Long-Context 37.23% vs
   30.50% on Multi-Hop, 94.77% vs 92.81% on paired 200-Q Cat 1-4, 83.0% vs 80.5%
   on Claude Haiku 4.5, Mnemosyne 148s vs 300.2s wall time, mem0ai 81.25% vs
   71.43% on 497-Q Cat 5 Adversarial, and lower prompt/total token counts across
   five of six OSS peers) is explicitly disclosed in README.md.
5. Zero public-release hygiene findings across the repository (verify_public_clean).

Emits a deterministic JSON and Markdown audit certificate with a canonical
SHA-256 digest and exits 0 only when all five gates pass.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cleanroom.judge_guard import (
    audit_factual_abstention_fp,
    exact_binomial_mcnemar_fraction,
    format_p_value,
    paired_mcnemar,
)
from scripts.verify_all_bundles import verify_bundle_schema
from scripts.verify_public_clean import scan_repo

AUDIT_SCHEMA_VERSION = "cleanroom-challenge-repro-audit/v1"
EXPECTED_BUNDLE_COUNT = 18
EXPECTED_TOTAL_ROWS = 11413
EXPECTED_FACTUAL_ABSTENTION_FP = 0
MCNEMAR_REL_TOL = Fraction(1, 10000)  # Strict 1e-4 relative tolerance
KURV_ARM_PREFIXES = ("temmo_", "kurv_")


def sha256_bytes(payload: bytes) -> str:
    """Return hex SHA-256 digest of bytes."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_fraction_strict(raw_num: str) -> Fraction:
    cleaned = raw_num.strip().strip("`")
    if not cleaned:
        raise ValueError("empty numeric token")
    return Fraction(cleaned)


def _format_rel_error(rel_err: Fraction) -> str:
    if rel_err <= 0:
        return "0.00e+00"
    log10_val = math.log10(rel_err.numerator) - math.log10(rel_err.denominator)
    exp = math.floor(log10_val)
    mantissa = round(10.0 ** (log10_val - exp), 2)
    if mantissa >= 10.0:
        mantissa /= 10.0
        exp += 1
    return f"{mantissa:.2f}e{exp:+03d}"


def _parse_readme_bundle_table(readme_text: str) -> dict[str, dict[str, Any]]:
    """Extract rows from the Bundled prediction datasets Markdown table in README.md."""
    in_bundle_section = False
    rows: dict[str, dict[str, Any]] = {}
    for line_no, raw_line in enumerate(readme_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith("### Bundled prediction datasets"):
            in_bundle_section = True
            continue
        if in_bundle_section and stripped.startswith("#"):
            break
        if not in_bundle_section or not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 7:
            continue
        folder_cell = cells[1].strip("` ").rstrip("/")
        if folder_cell in ("Bundle folder", ":---", "---", ""):
            continue
        if set(folder_cell) <= {":", "-"}:
            continue
        rows_str = cells[4].strip("` ").replace(",", "")
        sha_str = cells[5].strip("` ")
        try:
            row_count = int(rows_str)
        except ValueError:
            row_count = -1
        if folder_cell in rows:
            rows[folder_cell]["duplicate"] = True
        else:
            rows[folder_cell] = {
                "line_no": line_no,
                "track": cells[0],
                "bundle": folder_cell,
                "receipt": cells[2],
                "reader_model": cells[3].strip("` "),
                "rows": row_count,
                "sha256_prefix": sha_str,
                "summary": cells[6],
                "duplicate": False,
            }
    return rows


def _summary_mentions_arm_score(
    summary_cell: str,
    correct: int,
    n_total: int,
    *,
    require_counts: bool,
) -> tuple[bool, str]:
    """Verify that a README summary cell states both exact accuracy % and correct/n count."""
    if n_total <= 0:
        return False, "invalid zero denominator"
    expected_pct = (100.0 * correct) / n_total
    pct_tokens = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)%", summary_cell)]
    pct_ok = any(abs(val - expected_pct) <= 0.015 for val in pct_tokens)
    if not pct_ok:
        return (
            False,
            f"missing accuracy {expected_pct:.2f}% (found percentages {pct_tokens})",
        )
    if require_counts:
        plain_count = f"{correct}/{n_total}"
        comma_count = f"{correct:,}/{n_total:,}"
        if plain_count not in summary_cell and comma_count not in summary_cell:
            return (
                False,
                f"missing exact numerator/denominator '{comma_count}' in summary cell",
            )
    return True, ""


def _audit_gate_1_manifest_and_bundles(
    repo_root: Path,
    readme_text: str,
    top_manifest_path: Path,
    results_dir: Path,
    *,
    strict: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Gate 1: headline numbers, cryptographic SHA-256 manifests, and 18/18 bundles."""
    errors: list[str] = []
    bundles_dir = results_dir / "bundles"
    hf_manifest_path = bundles_dir / "manifest.json"
    top_manifest: dict[str, Any] = {}
    disk_bundles: dict[str, dict[str, Any]] = {}

    if not top_manifest_path.exists():
        errors.append(f"Missing top manifest: {top_manifest_path.name}")
    else:
        try:
            top_manifest = json.loads(top_manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Failed to parse top manifest: {exc}")

    if not hf_manifest_path.exists():
        errors.append("Missing bundles/manifest.json mirror")
    else:
        try:
            hf_manifest = json.loads(hf_manifest_path.read_text(encoding="utf-8"))
            if top_manifest and hf_manifest != top_manifest:
                errors.append("Manifest drift between results manifest.json and bundles/manifest.json")
        except Exception as exc:
            errors.append(f"Failed to parse bundles/manifest.json: {exc}")

    totals = top_manifest.get("bundle_totals", {}) if isinstance(top_manifest, dict) else {}
    if totals.get("bundle_count") != EXPECTED_BUNDLE_COUNT:
        errors.append(
            f"manifest bundle_totals.bundle_count={totals.get('bundle_count')!r} != {EXPECTED_BUNDLE_COUNT}"
        )
    if totals.get("total_sanitized_rows") != EXPECTED_TOTAL_ROWS:
        errors.append(
            f"manifest bundle_totals.total_sanitized_rows={totals.get('total_sanitized_rows')!r} != {EXPECTED_TOTAL_ROWS}"
        )
    if totals.get("factual_abstention_fp") != EXPECTED_FACTUAL_ABSTENTION_FP:
        errors.append(
            f"manifest bundle_totals.factual_abstention_fp={totals.get('factual_abstention_fp')!r} != 0"
        )

    if not bundles_dir.is_dir():
        errors.append("Missing results bundles directory")
        bundle_dirs: list[Path] = []
    else:
        bundle_dirs = sorted(
            p for p in bundles_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        )

    if len(bundle_dirs) != EXPECTED_BUNDLE_COUNT:
        errors.append(
            f"Expected {EXPECTED_BUNDLE_COUNT} bundle directories on disk, found {len(bundle_dirs)}"
        )

    total_rows_disk = 0
    total_fp_disk = 0
    verified_bundle_count = 0

    for bdir in bundle_dirs:
        pred_path = bdir / "predictions.jsonl"
        sum_path = bdir / "summary.json"
        regrade_path = bdir / "regrade_predictions.py"
        if not pred_path.exists() or not sum_path.exists() or not regrade_path.exists():
            errors.append(
                f"{bdir.name}: missing required bundle file (predictions.jsonl, summary.json, or regrade_predictions.py)"
            )
            continue

        actual_sha = sha256_file(pred_path)
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        expected_sha = str(summary.get("predictions_jsonl_sha256", ""))
        if actual_sha != expected_sha:
            errors.append(
                f"{bdir.name}: predictions.jsonl SHA-256 {actual_sha[:12]} != summary.json {expected_sha[:12]}"
            )

        schema_errs = verify_bundle_schema(bdir, summary, strict_v2=False)
        if schema_errs:
            errors.extend(schema_errs)

        rows = [
            json.loads(line)
            for line in pred_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != int(summary.get("total_rows", -1)):
            errors.append(
                f"{bdir.name}: predictions.jsonl row count {len(rows)} != summary.json {summary.get('total_rows')}"
            )

        fp_bundle = audit_factual_abstention_fp(rows)
        summary_fp = (
            summary.get("strict_abstention_judge_guard", {}).get(
                "factual_abstention_false_positives"
            )
        )
        if fp_bundle != 0 or summary_fp != 0:
            errors.append(
                f"{bdir.name}: factual abstention FP must be 0 (recomputed={fp_bundle}, summary={summary_fp})"
            )

        rows_by_arm: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            rows_by_arm.setdefault(str(row["arm"]), []).append(row)

        arm_metrics: dict[str, dict[str, Any]] = {}
        for arm_name, arm_rows in sorted(rows_by_arm.items()):
            correct = sum(int(r["judge_correct"]) for r in arm_rows)
            n_arm = len(arm_rows)
            total_tokens = sum(int(r.get("total_tokens", 0)) for r in arm_rows)
            summary_arm = summary.get("arms", {}).get(arm_name, {})
            if n_arm != summary_arm.get("overall", {}).get("n") or correct != summary_arm.get(
                "overall", {}
            ).get("correct"):
                errors.append(
                    f"{bdir.name}: arm {arm_name} recomputed {correct}/{n_arm} != summary.json "
                    f"{summary_arm.get('overall')}"
                )
            arm_metrics[arm_name] = {
                "correct": correct,
                "n": n_arm,
                "accuracy": round(correct / n_arm, 6) if n_arm else 0.0,
                "total_tokens": total_tokens,
            }

        kurv_arms = [
            a for a in arm_metrics if any(a.startswith(pfx) for pfx in KURV_ARM_PREFIXES)
        ]
        peer_arms = [a for a in arm_metrics if a not in kurv_arms]
        paired_counts: dict[str, int] | None = None
        if len(kurv_arms) == 1 and len(peer_arms) == 1:
            k_arm = kurv_arms[0]
            p_arm = peer_arms[0]
            k_by_id = {str(r["example_id"]): int(r["judge_correct"]) for r in rows_by_arm[k_arm]}
            p_by_id = {str(r["example_id"]): int(r["judge_correct"]) for r in rows_by_arm[p_arm]}
            shared_ids = sorted(eid for eid in k_by_id if eid in p_by_id)
            mc = paired_mcnemar(
                [k_by_id[eid] for eid in shared_ids],
                [p_by_id[eid] for eid in shared_ids],
            )
            paired_counts = {
                "b": int(mc["b"]),
                "c": int(mc["c"]),
                "n_paired": int(mc["n_paired"]),
            }

        for receipt_id, receipt in top_manifest.get("receipts", {}).items():
            if receipt.get("hf_bundle") == bdir.name:
                manifest_prefix = str(receipt.get("hf_predictions_sha256", ""))
                if len(manifest_prefix) < 8 or not actual_sha.startswith(manifest_prefix):
                    errors.append(
                        f"{bdir.name}: manifest receipt {receipt_id} hf_predictions_sha256 "
                        f"{manifest_prefix!r} does not match {actual_sha[:12]}"
                    )

        total_rows_disk += len(rows)
        total_fp_disk += fp_bundle
        verified_bundle_count += 1
        disk_bundles[bdir.name] = {
            "predictions_sha256": actual_sha,
            "summary_sha256": sha256_file(sum_path),
            "total_rows": len(rows),
            "fp": fp_bundle,
            "arms": arm_metrics,
            "kurv_arm": kurv_arms[0] if len(kurv_arms) == 1 else "",
            "peer_arm": peer_arms[0] if len(peer_arms) == 1 else "",
            "paired_mcnemar_counts": paired_counts,
        }

    if total_rows_disk != EXPECTED_TOTAL_ROWS:
        errors.append(
            f"Total rows across disk bundles is {total_rows_disk}, expected {EXPECTED_TOTAL_ROWS}"
        )
    if total_fp_disk != EXPECTED_FACTUAL_ABSTENTION_FP:
        errors.append(f"Total factual abstention FP is {total_fp_disk}, expected 0")

    # Check README headline statements and 18-row bundle table
    intro_match = re.search(
        r"includes\s+`?(\d+)`?\s+sanitized prediction bundles\s+\(`?([\d,]+)`?\s+rows\)",
        readme_text,
        re.IGNORECASE,
    )
    if not intro_match:
        errors.append(
            "README.md missing intro headline 'includes `18` sanitized prediction bundles (`11,413` rows)'"
        )
    else:
        intro_bundles = int(intro_match.group(1))
        intro_rows = int(intro_match.group(2).replace(",", ""))
        if intro_bundles != EXPECTED_BUNDLE_COUNT or intro_rows != EXPECTED_TOTAL_ROWS:
            errors.append(
                f"README.md intro headline states {intro_bundles} bundles / {intro_rows} rows, "
                f"expected {EXPECTED_BUNDLE_COUNT} / {EXPECTED_TOTAL_ROWS}"
            )

    heading_match = re.search(
        r"###\s+Bundled prediction datasets[^\n]*?\b(\d+)\s+bundles,\s*([\d,]+)\s+rows",
        readme_text,
        re.IGNORECASE,
    )
    if not heading_match:
        errors.append(
            "README.md missing section heading '### Bundled prediction datasets (..., 18 bundles, 11,413 rows)'"
        )
    else:
        h_bundles = int(heading_match.group(1))
        h_rows = int(heading_match.group(2).replace(",", ""))
        if h_bundles != EXPECTED_BUNDLE_COUNT or h_rows != EXPECTED_TOTAL_ROWS:
            errors.append(
                f"README.md bundle table heading states {h_bundles} bundles / {h_rows} rows, "
                f"expected {EXPECTED_BUNDLE_COUNT} / {EXPECTED_TOTAL_ROWS}"
            )

    if not re.search(r"\bfp\s*=\s*0\b", readme_text):
        errors.append("README.md missing explicit 'fp = 0' / 'fp=0' abstention guard disclosure")

    # Enforce 'Temmo ClaimDB' product qualification across README.md (no bare 'ClaimDB')
    if strict:
        for line_no, line in enumerate(readme_text.splitlines(), start=1):
            if re.search(r"(?<!Temmo )\bClaimDB\b", line):
                errors.append(
                    f"README.md:{line_no}: bare 'ClaimDB' must be qualified as 'Temmo ClaimDB'"
                )

    table_rows = _parse_readme_bundle_table(readme_text)
    if len(table_rows) != EXPECTED_BUNDLE_COUNT:
        errors.append(
            f"README.md bundle table has {len(table_rows)} rows, expected {EXPECTED_BUNDLE_COUNT}"
        )

    missing_in_readme = sorted(set(disk_bundles) - set(table_rows))
    extra_in_readme = sorted(set(table_rows) - set(disk_bundles))
    if missing_in_readme:
        errors.append(f"README.md bundle table missing bundles: {missing_in_readme}")
    if extra_in_readme:
        errors.append(f"README.md bundle table lists unknown bundles: {extra_in_readme}")

    sum_readme_table_rows = 0
    for bname, trow in sorted(table_rows.items()):
        if trow.get("duplicate"):
            errors.append(f"README.md bundle table contains duplicate entry for {bname}")
        sum_readme_table_rows += max(0, int(trow["rows"]))
        disk_info = disk_bundles.get(bname)
        if disk_info is None:
            continue
        if trow["rows"] != disk_info["total_rows"]:
            errors.append(
                f"README.md row {bname} states {trow['rows']} rows, disk bundle has {disk_info['total_rows']}"
            )
        prefix = trow["sha256_prefix"]
        if len(prefix) < 8 or not disk_info["predictions_sha256"].startswith(prefix):
            errors.append(
                f"README.md row {bname} SHA-256 prefix {prefix!r} != disk {disk_info['predictions_sha256'][:12]}"
            )

        k_arm = disk_info["kurv_arm"]
        if k_arm:
            k_stats = disk_info["arms"][k_arm]
            ok, reason = _summary_mentions_arm_score(
                trow["summary"],
                k_stats["correct"],
                k_stats["n"],
                require_counts=strict,
            )
            if not ok:
                errors.append(f"README.md row {bname} Temmo ClaimDB score mismatch: {reason}")

        p_arm = disk_info["peer_arm"]
        if p_arm:
            p_stats = disk_info["arms"][p_arm]
            ok, reason = _summary_mentions_arm_score(
                trow["summary"],
                p_stats["correct"],
                p_stats["n"],
                require_counts=strict,
            )
            if not ok:
                errors.append(f"README.md row {bname} baseline ({p_arm}) score mismatch: {reason}")

    if sum_readme_table_rows != EXPECTED_TOTAL_ROWS:
        errors.append(
            f"README.md bundle table Rows column sums to {sum_readme_table_rows}, expected {EXPECTED_TOTAL_ROWS}"
        )

    gate_result = {
        "gate_id": "gate_1_manifest_and_bundle_integrity",
        "status": "PASS" if not errors else "FAIL",
        "verified_bundles": verified_bundle_count,
        "expected_bundles": EXPECTED_BUNDLE_COUNT,
        "verified_rows": total_rows_disk,
        "expected_rows": EXPECTED_TOTAL_ROWS,
        "factual_abstention_fp": total_fp_disk,
        "errors": errors,
    }
    return gate_result, top_manifest, disk_bundles, table_rows


_ZERO_P_VALUE_RX = re.compile(
    r"\bp\s*(?:<=|<|=)\s*`?0(?:\.0+)?(?:e[+-]?\d+)?`?(?![.\dA-Za-z_])",
    re.IGNORECASE,
)
_MCNEMAR_P_CLAIM_RX = re.compile(
    r"(?:McNemar|exact\s+binomial(?:\s+McNemar)?)\s*`?p`?\s*(<=|<|=)\s*`?([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)`?",
    re.IGNORECASE,
)
_DISCORDANT_BC_RX = re.compile(
    r"`?b`?\s*(>=|=)\s*`?(\d+)`?\s*,\s*`?c`?\s*=\s*`?(\d+)`?",
    re.IGNORECASE,
)
_SIGN_FLIP_CLAIM_RX = re.compile(
    r"(\d+)/(\d+)\s+conv\s+wins,\s*(?:exact\s+)?sign-flip\s+`?p`?\s*=\s*`?([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)`?",
    re.IGNORECASE,
)


def _audit_gate_2_exact_mcnemar(
    readme_text: str,
    top_manifest: dict[str, Any],
    disk_bundles: dict[str, dict[str, Any]],
    table_rows: dict[str, dict[str, Any]],
    *,
    strict: bool,
) -> dict[str, Any]:
    """Gate 2: exact two-sided binomial McNemar verification within 1e-4 relative tolerance."""
    errors: list[str] = []
    verified_claims: list[dict[str, Any]] = []
    max_rel_error = Fraction(0, 1)

    for line_no, line in enumerate(readme_text.splitlines(), start=1):
        zero_match = _ZERO_P_VALUE_RX.search(line)
        if zero_match:
            errors.append(
                f"README.md:{line_no}: zero-underflowed p-value {zero_match.group(0)!r} is forbidden"
            )

        p_matches = list(_MCNEMAR_P_CLAIM_RX.finditer(line))
        if not p_matches:
            continue

        bc_matches = list(_DISCORDANT_BC_RX.finditer(line))
        if len(bc_matches) != len(p_matches):
            if strict or bc_matches:
                errors.append(
                    f"README.md:{line_no}: found {len(p_matches)} McNemar p-value claim(s) but "
                    f"{len(bc_matches)} explicit (b, c) discordant pair(s)"
                )
            continue

        for p_m, bc_m in zip(p_matches, bc_matches):
            op = p_m.group(1)
            p_raw = p_m.group(2)
            b_op = bc_m.group(1)
            b_val = int(bc_m.group(2))
            c_val = int(bc_m.group(3))

            if op == "<":
                errors.append(
                    f"README.md:{line_no}: non-exact strict-inequality McNemar bound 'p < {p_raw}' is rejected"
                )
                continue
            if op == "<=" and b_op != ">=":
                errors.append(
                    f"README.md:{line_no}: 'p <= {p_raw}' is allowed only when paired with 'b >= {b_val}'"
                )

            try:
                p_pub = _parse_fraction_strict(p_raw)
            except ValueError as exc:
                errors.append(f"README.md:{line_no}: invalid p-value {p_raw!r}: {exc}")
                continue

            if p_pub <= 0 or p_pub > 1:
                errors.append(
                    f"README.md:{line_no}: McNemar p-value {p_raw} out of valid (0, 1] range"
                )
                continue

            p_exact = exact_binomial_mcnemar_fraction(b_val, c_val)
            rel_err = abs(p_pub - p_exact) / p_exact
            if rel_err > max_rel_error:
                max_rel_error = rel_err

            if rel_err > MCNEMAR_REL_TOL:
                errors.append(
                    f"README.md:{line_no}: published McNemar p={p_raw} for (b={b_val}, c={c_val}) "
                    f"drifts from exact two-sided binomial {format_p_value(p_exact, sig_figs=6)} "
                    f"(rel_err={_format_rel_error(rel_err)} > 1.00e-04)"
                )
            else:
                verified_claims.append(
                    {
                        "source": f"README.md:{line_no}",
                        "b": b_val,
                        "c": c_val,
                        "published_p": p_raw,
                        "exact_p": format_p_value(p_exact, force_scientific=True, sig_figs=6),
                        "rel_error": _format_rel_error(rel_err),
                    }
                )

        for sf_m in _SIGN_FLIP_CLAIM_RX.finditer(line):
            wins_n = int(sf_m.group(1))
            clusters_n = int(sf_m.group(2))
            sf_raw = sf_m.group(3)
            if wins_n == clusters_n and clusters_n >= 2:
                sf_exact = Fraction(2, 1 << clusters_n)
                sf_pub = _parse_fraction_strict(sf_raw)
                sf_rel_err = abs(sf_pub - sf_exact) / sf_exact
                if sf_rel_err > MCNEMAR_REL_TOL:
                    errors.append(
                        f"README.md:{line_no}: sign-flip p={sf_raw} for {wins_n}/{clusters_n} clusters "
                        f"drifts from exact {format_p_value(sf_exact, sig_figs=6)} "
                        f"(rel_err={_format_rel_error(sf_rel_err)} > 1.00e-04)"
                    )

    if not verified_claims:
        errors.append("README.md contains 0 verified exact binomial McNemar claims")

    # Cross-check all 9 paired bundles on disk against their README table rows
    for bname, disk_info in sorted(disk_bundles.items()):
        paired = disk_info.get("paired_mcnemar_counts")
        if paired is None:
            continue
        trow = table_rows.get(bname)
        if trow is None:
            continue
        row_bc = list(_DISCORDANT_BC_RX.finditer(trow["summary"]))
        row_p = list(_MCNEMAR_P_CLAIM_RX.finditer(trow["summary"]))
        if not row_bc or not row_p:
            if strict:
                errors.append(
                    f"README.md table row for paired bundle {bname} must disclose exact binomial McNemar p and (b, c)"
                )
            continue
        pub_b = int(row_bc[0].group(2))
        pub_c = int(row_bc[0].group(3))
        if pub_b != paired["b"] or pub_c != paired["c"]:
            errors.append(
                f"README.md table row {bname} states (b={pub_b}, c={pub_c}), "
                f"recomputed from predictions.jsonl is (b={paired['b']}, c={paired['c']})"
            )

    # Cross-check manifest.json exact binomial McNemar entries
    for receipt_id, receipt in sorted(top_manifest.get("receipts", {}).items()):
        res = receipt.get("results", {})
        if not isinstance(res, dict):
            continue
        for key, val in res.items():
            if (
                "mcnemar" in key
                and key.endswith(("_p", "_p_upper"))
                and isinstance(val, (int, float))
                and not isinstance(val, bool)
            ):
                if float(val) <= 0.0:
                    errors.append(f"manifest.json receipt {receipt_id}.{key}={val} underflows to zero")

        b_manifest: int | None = None
        c_manifest: int | None = None
        p_manifest_val: Any = None
        if "mcnemar_b" in res and "mcnemar_c" in res:
            b_manifest = int(res["mcnemar_b"])
            c_manifest = int(res["mcnemar_c"])
            p_manifest_val = res.get("mcnemar_p", res.get("mcnemar_vs_all_baselines_p"))
        elif "mcnemar_min_b" in res and "mcnemar_c" in res:
            b_manifest = int(res["mcnemar_min_b"])
            c_manifest = int(res["mcnemar_c"])
            p_manifest_val = res.get("mcnemar_vs_all_baselines_p_upper")
        elif "archived_bundle_temmo_vs_raw_counts" in res and "mcnemar_temmo_vs_raw_p" in res:
            bc_m = _DISCORDANT_BC_RX.search(str(res["archived_bundle_temmo_vs_raw_counts"]))
            if bc_m:
                b_manifest = int(bc_m.group(2))
                c_manifest = int(bc_m.group(3))
                p_manifest_val = res.get("mcnemar_temmo_vs_raw_p")

        if (
            b_manifest is not None
            and c_manifest is not None
            and isinstance(p_manifest_val, (int, float))
            and not isinstance(p_manifest_val, bool)
        ):
            p_pub = _parse_fraction_strict(repr(p_manifest_val))
            p_exact = exact_binomial_mcnemar_fraction(b_manifest, c_manifest)
            rel_err = abs(p_pub - p_exact) / p_exact
            if rel_err > max_rel_error:
                max_rel_error = rel_err
            if rel_err > MCNEMAR_REL_TOL:
                errors.append(
                    f"manifest.json receipt {receipt_id}: mcnemar p={p_manifest_val} for "
                    f"(b={b_manifest}, c={c_manifest}) exceeds 1e-4 relative tolerance "
                    f"(rel_err={_format_rel_error(rel_err)})"
                )

    return {
        "gate_id": "gate_2_exact_binomial_mcnemar",
        "status": "PASS" if not errors else "FAIL",
        "relative_tolerance": "1.00e-04",
        "verified_readme_claims_count": len(verified_claims),
        "max_observed_relative_error": _format_rel_error(max_rel_error),
        "verified_claims": verified_claims,
        "errors": errors,
    }


_STARRED_PARTIAL_RX = re.compile(r"\b(\d+)/(\d+)\*")


def _audit_gate_3_full_denominator(
    readme_text: str,
    *,
    strict: bool,
) -> dict[str, Any]:
    """Gate 3: every partial or timeout-capped peer run discloses its full-denominator score."""
    errors: list[str] = []
    disclosures_verified: list[str] = []

    honcho_lines = [
        (idx, line)
        for idx, line in enumerate(readme_text.splitlines(), start=1)
        if "honcho" in line.lower() and ("48/60" in line or "23/48" in line or "timeout" in line.lower() or "partial" in line.lower())
    ]
    if not honcho_lines:
        if strict:
            errors.append(
                "README.md missing Honcho partial/capped run disclosure (48/60* completed alongside 23/60 = 38.3% full denominator)"
            )
    else:
        for line_no, line in honcho_lines:
            has_partial = "48/60*" in line or ("48" in line and "60" in line and "23/48" in line)
            has_full_frac = "23/60" in line
            has_full_pct = "38.3%" in line or "38.33%" in line
            if not (has_partial and has_full_frac and has_full_pct):
                errors.append(
                    f"README.md:{line_no}: Honcho partial/capped run must disclose both 48/60* (23/48) "
                    "and full-denominator 23/60 = 38.3%"
                )
            else:
                disclosures_verified.append(f"README.md:{line_no}: Honcho 48/60* -> 23/60 = 38.3%")

    # Universal anti-denominator-inflation scan across all starred partial fractions (e.g. 48/60*)
    for line_no, line in enumerate(readme_text.splitlines(), start=1):
        for match in _STARRED_PARTIAL_RX.finditer(line):
            completed_n = int(match.group(1))
            total_n = int(match.group(2))
            if completed_n >= total_n or total_n <= 0:
                continue
            full_frac_rx = re.compile(rf"\b(\d+)/{total_n}(?!\*)")
            candidates = [
                int(m.group(1))
                for m in full_frac_rx.finditer(line)
                if int(m.group(1)) <= completed_n and int(m.group(1)) != completed_n
            ]
            if not candidates:
                errors.append(
                    f"README.md:{line_no}: partial/capped run '{completed_n}/{total_n}*' lacks "
                    f"full-denominator '<hits>/{total_n}' disclosure on the same entry"
                )
                continue
            pct_tokens = [float(p) for p in re.findall(r"(\d+(?:\.\d+)?)%", line)]
            matched_any = False
            for hits in candidates:
                expected_full_pct = (100.0 * hits) / total_n
                if any(abs(p - expected_full_pct) <= 0.15 for p in pct_tokens):
                    matched_any = True
                    tag = f"README.md:{line_no}: {completed_n}/{total_n}* -> {hits}/{total_n} ({expected_full_pct:.1f}%)"
                    if tag not in disclosures_verified:
                        disclosures_verified.append(tag)
                    break
            if not matched_any:
                errors.append(
                    f"README.md:{line_no}: partial/capped run '{completed_n}/{total_n}*' has full fraction "
                    f"{candidates[0]}/{total_n} but lacks matching full-denominator percentage "
                    f"{(100.0 * candidates[0]) / total_n:.1f}%"
                )

    return {
        "gate_id": "gate_3_full_denominator_disclosure",
        "status": "PASS" if not errors else "FAIL",
        "verified_disclosures": disclosures_verified,
        "errors": errors,
    }


def _audit_gate_4_peer_advantages(
    readme_text: str,
    disk_bundles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Gate 4: anti-cherry-picking check requiring disclosure of every peer/baseline lead."""
    errors: list[str] = []
    verified_advantages: list[str] = []

    if "## Honest trade-offs" not in readme_text:
        errors.append("README.md missing '## Honest trade-offs' section")

    required_checks: tuple[tuple[str, re.Pattern[str], str], ...] = (
        (
            "full_context_cat1_4_85_13",
            re.compile(
                r"Full-Context[^\n]*?(?:Factual\s+)?Cat\s*1-4[^\n]*?85\.13%[^\n]*?80\.78%",
                re.IGNORECASE,
            ),
            "Full-Context lead on LoCoMo10 Factual Cat 1-4 (85.13% vs 80.78%)",
        ),
        (
            "raw_long_context_multihop_37_23",
            re.compile(
                r"Multi-Hop[^\n]*?(?:30\.50%[^\n]*?37\.23%|37\.23%[^\n]*?30\.50%)",
                re.IGNORECASE,
            ),
            "Raw Long-Context lead on gpt-5.4-nano Multi-Hop (37.23% vs 30.50%)",
        ),
        (
            "raw_long_context_paired200_cat1_4_94_77",
            re.compile(
                r"(?:94\.77%[^\n]*?92\.81%|145/153[^\n]*?142/153)",
                re.IGNORECASE,
            ),
            "Raw Long-Context lead on paired 200-Q Cat 1-4 (94.77% vs 92.81%, 145/153 vs 142/153)",
        ),
        (
            "claude_haiku45_raw_overall_83_0",
            re.compile(
                r"claude-haiku-4-5[^\n]*?(?:83\.0%[^\n]*?80\.5%|80\.5%[^\n]*?83\.0%)",
                re.IGNORECASE,
            ),
            "Raw Long-Context overall Judge lead on claude-haiku-4-5 (83.0% vs 80.5%)",
        ),
        (
            "mnemosyne_wall_time_148s",
            re.compile(
                r"mnemosyne[^\n]*?148s[^\n]*?300\.2s",
                re.IGNORECASE,
            ),
            "Mnemosyne local SQLite wall-clock runtime lead (148s vs 300.2s)",
        ),
        (
            "oss_peers_lower_token_count",
            re.compile(
                r"OSS\s+peers\s+used\s+fewer(?:\s+prompt)?\s+tokens[^\n]*?2,089",
                re.IGNORECASE,
            ),
            "Five of six OSS peers using fewer tokens than single-model Temmo ClaimDB (2,089 tok/Q and archived bundles)",
        ),
        (
            "mem0_497q_cat5_adversarial_81_25",
            re.compile(
                r"mem0ai\s+2\.2\.1[^\n]*?81\.25%[^\n]*?71\.43%",
                re.IGNORECASE,
            ),
            "mem0ai 2.2.1 Cat 5 Adversarial abstention lead on 497-Q sweep (81.25% vs 71.43%)",
        ),
        (
            "longmemeval_500q_70_00_scope",
            re.compile(
                r"500-Q[^\n]*?70\.00%[^\n]*?350/500",
                re.IGNORECASE,
            ),
            "Full 500-Q LongMemEval-S 70.00% (350/500) score disclosed alongside 100-Q slice",
        ),
    )

    for check_id, pattern, label in required_checks:
        if pattern.search(readme_text):
            verified_advantages.append(check_id)
        else:
            errors.append(f"README.md missing mandatory peer-advantage disclosure: {label}")

    # Dynamic check over all 2-arm archived bundles on disk: ensure no bundle where
    # the baseline beats Temmo ClaimDB on overall accuracy or token efficiency goes undisclosed.
    oss_lower_token_bundles: list[str] = []
    for bname, info in sorted(disk_bundles.items()):
        k_arm = info["kurv_arm"]
        p_arm = info["peer_arm"]
        if not k_arm or not p_arm:
            continue
        k_stats = info["arms"][k_arm]
        p_stats = info["arms"][p_arm]
        if p_stats["accuracy"] > k_stats["accuracy"]:
            lead_pct = f"{p_stats['accuracy'] * 100.0:.1f}%"
            if lead_pct not in readme_text:
                errors.append(
                    f"Archived bundle {bname} baseline {p_arm} leads overall ({lead_pct}) "
                    "but score is omitted from README.md"
                )
        if p_arm.startswith("official_") and p_stats["total_tokens"] < k_stats["total_tokens"]:
            oss_lower_token_bundles.append(bname)

    if oss_lower_token_bundles and "oss_peers_lower_token_count" not in verified_advantages:
        errors.append(
            f"OSS baselines used fewer tokens in {len(oss_lower_token_bundles)} archived bundles "
            f"({oss_lower_token_bundles}) without README disclosure"
        )

    return {
        "gate_id": "gate_4_peer_advantage_anti_cherry_pick",
        "status": "PASS" if not errors else "FAIL",
        "verified_disclosures": verified_advantages,
        "archived_oss_lower_token_bundles": oss_lower_token_bundles,
        "errors": errors,
    }


def _audit_gate_5_public_hygiene(hygiene_root: Path) -> dict[str, Any]:
    """Gate 5: zero public-release hygiene findings via verify_public_clean.scan_repo."""
    files_scanned, findings = scan_repo(hygiene_root)
    errors = list(findings)
    if files_scanned == 0:
        errors.append("Public hygiene scanner inspected 0 files")
    return {
        "gate_id": "gate_5_public_hygiene",
        "status": "PASS" if not errors else "FAIL",
        "files_scanned": files_scanned,
        "finding_count": len(findings),
        "errors": errors,
    }


def render_markdown_certificate(cert: dict[str, Any]) -> str:
    """Render a deterministic Markdown audit certificate (zero timestamps or local paths)."""
    lines = [
        "# Clean-room public verification audit certificate",
        "",
        f"- **Schema:** `{cert['schema_version']}`",
        f"- **Strict mode:** `{str(cert['strict']).lower()}`",
        f"- **Overall verdict:** `{cert['overall_status']}`",
        f"- **Certificate SHA-256:** `{cert['certificate_sha256']}`",
        f"- **`README.md` SHA-256:** `{cert['inputs']['readme_sha256']}`",
        f"- **`manifest.json` SHA-256:** `{cert['inputs']['manifest_sha256']}`",
        "",
        "## Gate summary",
        "",
        "| Gate | Status | Key receipt |",
        "| :--- | :--- | :--- |",
    ]

    g1 = cert["gates"]["gate_1_manifest_and_bundle_integrity"]
    g2 = cert["gates"]["gate_2_exact_binomial_mcnemar"]
    g3 = cert["gates"]["gate_3_full_denominator_disclosure"]
    g4 = cert["gates"]["gate_4_peer_advantage_anti_cherry_pick"]
    g5 = cert["gates"]["gate_5_public_hygiene"]

    lines.extend(
        [
            f"| `1. Manifest and bundle integrity` | `{g1['status']}` | `{g1['verified_bundles']}/{g1['expected_bundles']}` bundles, `{g1['verified_rows']:,}` rows, `fp={g1['factual_abstention_fp']}` |",
            f"| `2. Exact two-sided binomial McNemar` | `{g2['status']}` | `{g2['verified_readme_claims_count']}` claims verified, max rel error `{g2['max_observed_relative_error']}` <= `{g2['relative_tolerance']}` |",
            f"| `3. Full-denominator disclosure` | `{g3['status']}` | `{len(g3['verified_disclosures'])}` partial/capped disclosure(s) verified |",
            f"| `4. Peer-advantage anti-cherry-pick` | `{g4['status']}` | `{len(g4['verified_disclosures'])}/8` mandatory trade-off disclosures verified |",
            f"| `5. Public release hygiene` | `{g5['status']}` | `{g5['finding_count']}` findings across `{g5['files_scanned']}` scanned files |",
        ]
    )

    all_errors: list[str] = []
    for gate in cert["gates"].values():
        for err in gate.get("errors", []):
            all_errors.append(f"[{gate['gate_id']}] {err}")

    if all_errors:
        lines.extend(["", "## Audit failures", ""])
        for item in all_errors:
            lines.append(f"- {item}")

    lines.append("")
    return "\n".join(lines)


def run_challenge_audit(
    repo_root: Path = _REPO_ROOT,
    *,
    readme_path: Path | None = None,
    manifest_path: Path | None = None,
    results_dir: Path | None = None,
    hygiene_root: Path | None = None,
    strict: bool = True,
) -> tuple[bool, dict[str, Any], str]:
    """Execute all five public self-audit gates and return (passed, cert_dict, cert_markdown)."""
    resolved_root = repo_root.resolve()
    effective_readme = (readme_path or (resolved_root / "README.md")).resolve()
    effective_results_dir = (
        results_dir or (resolved_root / "results" / "2026-12-09")
    ).resolve()
    effective_manifest = (
        manifest_path or (effective_results_dir / "manifest.json")
    ).resolve()
    effective_hygiene_root = (hygiene_root or resolved_root).resolve()

    if not effective_readme.exists():
        raise FileNotFoundError(f"Missing README file: {effective_readme.name}")
    readme_bytes = effective_readme.read_bytes()
    readme_text = readme_bytes.decode("utf-8")

    g1, top_manifest, disk_bundles, table_rows = _audit_gate_1_manifest_and_bundles(
        resolved_root,
        readme_text,
        effective_manifest,
        effective_results_dir,
        strict=strict,
    )
    g2 = _audit_gate_2_exact_mcnemar(
        readme_text,
        top_manifest,
        disk_bundles,
        table_rows,
        strict=strict,
    )
    g3 = _audit_gate_3_full_denominator(readme_text, strict=strict)
    g4 = _audit_gate_4_peer_advantages(readme_text, disk_bundles)
    g5 = _audit_gate_5_public_hygiene(effective_hygiene_root)

    gates = {
        g1["gate_id"]: g1,
        g2["gate_id"]: g2,
        g3["gate_id"]: g3,
        g4["gate_id"]: g4,
        g5["gate_id"]: g5,
    }
    passed = all(g["status"] == "PASS" for g in gates.values())

    protocol_path = resolved_root / "docs" / "CHALLENGE_PROTOCOL.md"
    protocol_sha = sha256_file(protocol_path) if protocol_path.exists() else "missing"
    if strict and not protocol_path.exists():
        passed = False
        g1["status"] = "FAIL"
        g1["errors"].append("Missing docs/CHALLENGE_PROTOCOL.md")

    bundle_digests = {
        bname: {
            "predictions_jsonl_sha256": info["predictions_sha256"],
            "summary_json_sha256": info["summary_sha256"],
            "total_rows": info["total_rows"],
        }
        for bname, info in sorted(disk_bundles.items())
    }

    canonical_body: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "strict": bool(strict),
        "overall_status": "PASS" if passed else "FAIL",
        "inputs": {
            "readme_sha256": sha256_bytes(readme_bytes),
            "manifest_sha256": (
                sha256_file(effective_manifest) if effective_manifest.exists() else "missing"
            ),
            "challenge_protocol_sha256": protocol_sha,
            "bundle_digests": bundle_digests,
        },
        "gates": gates,
    }
    canonical_bytes = json.dumps(
        canonical_body,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    cert_sha = sha256_bytes(canonical_bytes)
    certificate = dict(canonical_body)
    certificate["certificate_sha256"] = cert_sha
    markdown_cert = render_markdown_certificate(certificate)
    return passed, certificate, markdown_cert


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 5-gate public verification and anti-cherry-picking self-audit."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=None,
        help="Optional override path to README.md (for testing synthetic tampering).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional override path to manifest.json.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Optional override path to dated results directory.",
    )
    parser.add_argument(
        "--hygiene-root",
        type=Path,
        default=None,
        help="Optional override directory for Gate 5 public-hygiene scan.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enforce strict exact-count, orphan-p-value, protocol-doc, and full-denominator checks.",
    )
    parser.add_argument(
        "--format",
        choices=("both", "markdown", "json"),
        default="both",
        help="Stdout output format (default: both Markdown and JSON certificate).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to write the deterministic JSON audit certificate.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional file path to write the deterministic Markdown audit certificate.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout certificate output (still writes --json-out / --md-out).",
    )
    args = parser.parse_args(argv)

    passed, cert, md_cert = run_challenge_audit(
        args.repo_root,
        readme_path=args.readme,
        manifest_path=args.manifest,
        results_dir=args.results_dir,
        hygiene_root=args.hygiene_root,
        strict=args.strict,
    )
    json_text = json.dumps(cert, indent=2, sort_keys=True) + "\n"

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text, encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_cert, encoding="utf-8")

    if not args.quiet:
        out_stream = sys.stdout if passed else sys.stderr
        if args.format == "json":
            out_stream.write(json_text)
        elif args.format == "markdown":
            out_stream.write(md_cert)
        else:
            out_stream.write(md_cert)
            out_stream.write("\n```json\n")
            out_stream.write(json_text)
            out_stream.write("```\n")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
