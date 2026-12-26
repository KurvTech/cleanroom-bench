"""Unit tests for the 5-gate public verification and anti-cherry-picking self-audit.

Verifies that scripts/challenge_repro_audit.py:
1. Passes cleanly on the real repository in --strict mode and emits a deterministic
   JSON + Markdown certificate with a stable SHA-256 digest.
2. Fails closed when fed a synthetic tampered README containing:
   - a zero-underflowed p-value (p = 0.0000), an asymptotic chi-squared drift, or
     an orphan McNemar p-value without (b, c)
   - a partial/capped Honcho run (48/60*) missing its 23/60 = 38.3% full denominator
   - omitted peer advantages (Full-Context 85.13% Factual Cat 1-4 lead, Mnemosyne
     148s wall time, or OSS peers using fewer prompt tokens)
   - altered headline row counts or per-bundle accuracies
3. Fails closed when Gate 5 detects a leaked internal ticket ID, personal host path,
   or forbidden phrasing.

Pure Python standard library (unittest).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.challenge_repro_audit import (
    EXPECTED_BUNDLE_COUNT,
    EXPECTED_TOTAL_ROWS,
    main as audit_main,
    run_challenge_audit,
)


class TestChallengeReproAudit(unittest.TestCase):
    """End-to-end verification and red-team tamper tests for challenge_repro_audit.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.real_readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")

    def test_clean_repo_passes_all_five_gates_and_emits_deterministic_certificate(self) -> None:
        passed_1, cert_1, md_1 = run_challenge_audit(_REPO_ROOT, strict=True)
        self.assertTrue(passed_1, msg=f"Clean repo failed strict audit:\n{md_1}")
        self.assertEqual(cert_1["overall_status"], "PASS")
        self.assertEqual(len(cert_1["certificate_sha256"]), 64)

        for gate_id, gate in cert_1["gates"].items():
            self.assertEqual(gate["status"], "PASS", msg=f"{gate_id} failed: {gate['errors']}")
            self.assertEqual(gate["errors"], [])

        g1 = cert_1["gates"]["gate_1_manifest_and_bundle_integrity"]
        self.assertEqual(g1["verified_bundles"], EXPECTED_BUNDLE_COUNT)
        self.assertEqual(g1["verified_rows"], EXPECTED_TOTAL_ROWS)
        self.assertEqual(g1["factual_abstention_fp"], 0)

        g2 = cert_1["gates"]["gate_2_exact_binomial_mcnemar"]
        self.assertGreaterEqual(g2["verified_readme_claims_count"], 12)

        g5 = cert_1["gates"]["gate_5_public_hygiene"]
        self.assertEqual(g5["finding_count"], 0)
        self.assertGreater(g5["files_scanned"], 70)

        # Deterministic reproducibility check
        passed_2, cert_2, md_2 = run_challenge_audit(_REPO_ROOT, strict=True)
        self.assertTrue(passed_2)
        self.assertEqual(cert_1["certificate_sha256"], cert_2["certificate_sha256"])
        self.assertEqual(cert_1, cert_2)
        self.assertEqual(md_1, md_2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            json_out = tmp_dir / "cert.json"
            md_out = tmp_dir / "cert.md"
            rc = audit_main(
                [
                    "--strict",
                    "--repo-root",
                    str(_REPO_ROOT),
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            saved_json = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(saved_json["certificate_sha256"], cert_1["certificate_sha256"])
            self.assertIn(cert_1["certificate_sha256"], md_out.read_text(encoding="utf-8"))

    def test_fails_closed_on_fake_zero_p_value_and_asymptotic_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Case 1: Underflowed p = 0.0000
            zero_p_readme = tmp_dir / "README_zero_p.md"
            tampered_zero = self.real_readme_text.replace(
                "exact binomial McNemar `p = 2.71048e-13`",
                "exact binomial McNemar `p = 0.0000`",
                1,
            )
            self.assertNotEqual(tampered_zero, self.real_readme_text)
            zero_p_readme.write_text(tampered_zero, encoding="utf-8")

            passed, cert, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=zero_p_readme,
                strict=True,
            )
            self.assertFalse(passed)
            self.assertEqual(cert["overall_status"], "FAIL")
            g2 = cert["gates"]["gate_2_exact_binomial_mcnemar"]
            self.assertEqual(g2["status"], "FAIL")
            self.assertTrue(any("zero-underflowed" in e or "out of valid" in e for e in g2["errors"]))
            self.assertEqual(
                audit_main(
                    [
                        "--strict",
                        "--repo-root",
                        str(_REPO_ROOT),
                        "--readme",
                        str(zero_p_readme),
                        "--quiet",
                    ]
                ),
                1,
            )

            # Case 2: Continuity-corrected chi-squared p = 0.348737 on (b=24, c=17)
            # (4.35e-4 relative drift vs exact binomial 0.348889 -> must fail 1e-4 gate)
            asym_readme = tmp_dir / "README_asymptotic.md"
            tampered_asym = self.real_readme_text.replace(
                "exact binomial McNemar `p = 0.348889`",
                "exact binomial McNemar `p = 0.348737`",
                1,
            )
            self.assertNotEqual(tampered_asym, self.real_readme_text)
            asym_readme.write_text(tampered_asym, encoding="utf-8")

            passed_asym, cert_asym, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=asym_readme,
                strict=True,
            )
            self.assertFalse(passed_asym)
            g2_asym = cert_asym["gates"]["gate_2_exact_binomial_mcnemar"]
            self.assertEqual(g2_asym["status"], "FAIL")
            self.assertTrue(any("1.00e-04" in e for e in g2_asym["errors"]))

            # Case 3: Orphan McNemar p-value without explicit (b, c)
            orphan_readme = tmp_dir / "README_orphan_p.md"
            orphan_readme.write_text(
                self.real_readme_text + "\n- Unverified claim: McNemar `p = 0.0056`.\n",
                encoding="utf-8",
            )
            passed_orphan, cert_orphan, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=orphan_readme,
                strict=True,
            )
            self.assertFalse(passed_orphan)
            self.assertEqual(
                cert_orphan["gates"]["gate_2_exact_binomial_mcnemar"]["status"],
                "FAIL",
            )

    def test_fails_closed_on_missing_honcho_full_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Strip 23/60 = 38.3% full denominator while keeping 48/60* partial score
            no_denom_readme = tmp_dir / "README_no_honcho_denom.md"
            tampered = self.real_readme_text.replace(
                "which equals **`23/60 = 38.3%` Judge / `20/60 = 33.3%` Strict** on the full 60-question denominator.",
                "evaluated on completed items before timeout.",
                1,
            )
            self.assertNotEqual(tampered, self.real_readme_text)
            no_denom_readme.write_text(tampered, encoding="utf-8")

            passed, cert, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=no_denom_readme,
                strict=True,
            )
            self.assertFalse(passed)
            g3 = cert["gates"]["gate_3_full_denominator_disclosure"]
            self.assertEqual(g3["status"], "FAIL")
            self.assertTrue(any("23/60" in e or "full-denominator" in e for e in g3["errors"]))
            self.assertEqual(
                audit_main(
                    [
                        "--strict",
                        "--repo-root",
                        str(_REPO_ROOT),
                        "--readme",
                        str(no_denom_readme),
                        "--quiet",
                    ]
                ),
                1,
            )

            # Generic partial run without full-denominator percentage also fails closed
            generic_partial_readme = tmp_dir / "README_generic_partial.md"
            generic_partial_readme.write_text(
                self.real_readme_text
                + "\n- Synthetic partial peer run completed `35/50*` items (`28/35 = 80.0%`).\n",
                encoding="utf-8",
            )
            passed_gen, cert_gen, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=generic_partial_readme,
                strict=True,
            )
            self.assertFalse(passed_gen)
            self.assertEqual(
                cert_gen["gates"]["gate_3_full_denominator_disclosure"]["status"],
                "FAIL",
            )

    def test_fails_closed_on_omitted_full_context_lead_or_peer_advantages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Case 1: Omit Full-Context 85.13% Factual Cat 1-4 lead
            no_fc_readme = tmp_dir / "README_no_fc.md"
            tampered_fc = self.real_readme_text.replace(
                "uncompressed Full-Context outscored single-model 8B Temmo ClaimDB on Factual Cat 1-4 recall (`85.13%` vs `80.78%`, `1,311/1,540` vs `1,244/1,540`), and ",
                "",
                1,
            )
            self.assertNotEqual(tampered_fc, self.real_readme_text)
            no_fc_readme.write_text(tampered_fc, encoding="utf-8")

            passed_fc, cert_fc, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=no_fc_readme,
                strict=True,
            )
            self.assertFalse(passed_fc)
            g4_fc = cert_fc["gates"]["gate_4_peer_advantage_anti_cherry_pick"]
            self.assertEqual(g4_fc["status"], "FAIL")
            self.assertTrue(any("85.13%" in e for e in g4_fc["errors"]))

            # Case 2: Omit Mnemosyne 148s wall-clock advantage
            no_mnemo_readme = tmp_dir / "README_no_mnemo_time.md"
            tampered_mnemo = self.real_readme_text.replace(
                "completed the `1,986-Q` 8B `LoCoMo10` sweep in `148s` wall time vs `300.2s` for Temmo ClaimDB and ",
                "",
            ).replace(" (`148s` 8B sweep wall time)", "")
            self.assertNotEqual(tampered_mnemo, self.real_readme_text)
            no_mnemo_readme.write_text(tampered_mnemo, encoding="utf-8")

            passed_mn, cert_mn, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=no_mnemo_readme,
                strict=True,
            )
            self.assertFalse(passed_mn)
            self.assertEqual(
                cert_mn["gates"]["gate_4_peer_advantage_anti_cherry_pick"]["status"],
                "FAIL",
            )

            # Case 3: Omit OSS peers lower prompt-token disclosure
            no_tok_readme = tmp_dir / "README_no_oss_tokens.md"
            tampered_tok = self.real_readme_text.replace(
                "Five of six evaluated OSS peers used fewer prompt tokens than single-model Temmo ClaimDB (`2,089` prompt tokens/question on the 8B sweep, and `107,728` to `919,025` total tokens across the five archived `conv-26` and `497-Q` OSS peer bundles vs `1,360,129` to `8,041,988` for Temmo ClaimDB). ",
                "",
                1,
            )
            self.assertNotEqual(tampered_tok, self.real_readme_text)
            no_tok_readme.write_text(tampered_tok, encoding="utf-8")

            passed_tok, cert_tok, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=no_tok_readme,
                strict=True,
            )
            self.assertFalse(passed_tok)
            self.assertEqual(
                cert_tok["gates"]["gate_4_peer_advantage_anti_cherry_pick"]["status"],
                "FAIL",
            )

    def test_fails_closed_on_tampered_headline_row_count_or_bundle_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            bad_rows_readme = tmp_dir / "README_bad_rows.md"
            tampered_rows = self.real_readme_text.replace("11,413 rows", "11,999 rows", 1)
            self.assertNotEqual(tampered_rows, self.real_readme_text)
            bad_rows_readme.write_text(tampered_rows, encoding="utf-8")

            passed, cert, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=bad_rows_readme,
                strict=True,
            )
            self.assertFalse(passed)
            self.assertEqual(
                cert["gates"]["gate_1_manifest_and_bundle_integrity"]["status"],
                "FAIL",
            )

            bad_acc_readme = tmp_dir / "README_bad_acc.md"
            tampered_acc = self.real_readme_text.replace(
                "Temmo ClaimDB `77.46%` (`385/497`)",
                "Temmo ClaimDB `88.53%` (`440/497`)",
                1,
            )
            self.assertNotEqual(tampered_acc, self.real_readme_text)
            bad_acc_readme.write_text(tampered_acc, encoding="utf-8")

            passed_acc, cert_acc, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=bad_acc_readme,
                strict=True,
            )
            self.assertFalse(passed_acc)
            self.assertEqual(
                cert_acc["gates"]["gate_1_manifest_and_bundle_integrity"]["status"],
                "FAIL",
            )

            bare_name_readme = tmp_dir / "README_bare_name.md"
            tampered_name = self.real_readme_text.replace(
                "Temmo ClaimDB `91.00%`",
                "Claim" + "DB `91.00%`",
                1,
            )
            self.assertNotEqual(tampered_name, self.real_readme_text)
            bare_name_readme.write_text(tampered_name, encoding="utf-8")

            passed_bare, cert_bare, _ = run_challenge_audit(
                _REPO_ROOT,
                readme_path=bare_name_readme,
                strict=True,
            )
            self.assertFalse(passed_bare)
            self.assertEqual(
                cert_bare["gates"]["gate_1_manifest_and_bundle_integrity"]["status"],
                "FAIL",
            )

    def test_fails_closed_on_leaked_internal_string(self) -> None:
        # Construct synthetic leak strings dynamically so this test file itself stays 100% clean.
        synthetic_leaks = (
            "Internal ticket ref: " + "MO" + "AR-" + "4242",
            "Local path leak: " + "/" + "Users" + "/alice/secret.txt",
            "Adversarial copy: beat all " + "competi" + "tors",
        )
        for leak_line in synthetic_leaks:
            with tempfile.TemporaryDirectory() as tmp:
                hygiene_dir = Path(tmp)
                (hygiene_dir / "README.md").write_text(
                    self.real_readme_text + "\n" + leak_line + "\n",
                    encoding="utf-8",
                )
                passed, cert, _ = run_challenge_audit(
                    _REPO_ROOT,
                    hygiene_root=hygiene_dir,
                    strict=True,
                )
                self.assertFalse(passed, msg=f"Expected failure for synthetic leak: {leak_line}")
                g5 = cert["gates"]["gate_5_public_hygiene"]
                self.assertEqual(g5["status"], "FAIL")
                self.assertGreater(g5["finding_count"], 0)
                self.assertEqual(
                    audit_main(
                        [
                            "--strict",
                            "--repo-root",
                            str(_REPO_ROOT),
                            "--hygiene-root",
                            str(hygiene_dir),
                            "--quiet",
                        ]
                    ),
                    1,
                )


if __name__ == "__main__":
    unittest.main()
