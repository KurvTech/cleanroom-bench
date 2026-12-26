"""Unit tests for cleanroom-bench P0 audit fixes (exact binomial McNemar, clustered
permutation inference, SQuAD lexical metrics, nullable governance exports, and bundle verification).

Pure Python standard library + unittest/pytest compatible.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cleanroom.judge_guard import (
    clustered_permutation_test,
    exact_binomial_mcnemar_fraction,
    format_p_value,
    holm_bonferroni_adjust,
    legacy_answer_containment,
    normalize_squad_answer,
    paired_mcnemar,
    paired_mcnemar_from_counts,
    squad_exact_match,
    squad_token_f1,
)
from scripts.export_hf_leaderboard_bundle import (
    SUPPORTED_SUITES,
    build_hf_upload_commands,
    export_bundle,
    hf_size_category,
)
from scripts.verify_all_bundles import (
    audit_locomo_category_consistency,
    verify_bundle_schema,
)


class TestExactBinomialMcNemar(unittest.TestCase):
    """F-010 & F-006: exact two-sided binomial McNemar without asymptotic drift or 0.0 underflow."""

    def test_enterprise_exact_binomial_p_values(self) -> None:
        # GroupMemBench N=48: 14W/2L -> exact 0.00418 (not continuity-corrected 0.00596)
        gmb = paired_mcnemar_from_counts(14, 2, n_paired=48)
        self.assertEqual(gmb["test_method"], "exact_binomial_mcnemar")
        self.assertFalse(gmb["continuity_correction"])
        self.assertEqual(gmb["n_paired"], 48)
        self.assertEqual(gmb["b"], 14)
        self.assertEqual(gmb["c"], 2)
        self.assertAlmostEqual(gmb["p_value"], 0.004180908203125, places=12)
        self.assertEqual(gmb["p_value_formatted"], "0.0041809")

        # Prosus MemEval N=100: 30W/5L -> exact 48021 / 2^31 ~= 2.23615e-5 (not 0.00005)
        prosus = paired_mcnemar_from_counts(30, 5, n_paired=100)
        self.assertAlmostEqual(prosus["p_value"], 48021 / (1 << 31), places=15)
        self.assertAlmostEqual(prosus["p_value"], 2.236152e-05, delta=1e-9)
        self.assertEqual(prosus["p_value_formatted"], "2.24e-05")

        # BEAM 100K N=40: 10W/1L -> exact 0.01171875 (not 0.0159)
        beam = paired_mcnemar_from_counts(10, 1, n_paired=40)
        self.assertAlmostEqual(beam["p_value"], 0.01171875, places=12)
        self.assertEqual(beam["p_value_formatted"], "0.011719")

    def test_large_discordant_never_underflows_to_zero(self) -> None:
        # LoCoMo 1,986-Q: b=406, c=223 -> 2.71e-13 (previously rounded to 0.0)
        res = paired_mcnemar_from_counts(406, 223, n_paired=1986)
        self.assertGreater(res["p_value"], 0.0)
        self.assertAlmostEqual(res["p_value"], 2.71e-13, delta=5e-14)
        self.assertNotIn(res["p_value_formatted"], ("0.0", "0.0000", "0.000000"))
        self.assertTrue(res["p_value_scientific"].endswith("-13"))

        # Extreme count beyond float64 subnormal range (~2^-1200): scientific string still positive
        extreme_frac = exact_binomial_mcnemar_fraction(1200, 0)
        formatted = format_p_value(extreme_frac)
        self.assertNotIn(formatted, ("0.0", "0.0000", "0.000000"))
        self.assertIn("e-", formatted)

        extreme_res = paired_mcnemar_from_counts(1200, 0, n_paired=1200)
        self.assertGreater(extreme_res["p_value"], 0.0)
        self.assertIn("e-", extreme_res["p_value_scientific"])

    def test_paired_mcnemar_vector_input_and_zero_discordance(self) -> None:
        scores_a = [1] * 14 + [0] * 2 + [1] * 32
        scores_b = [0] * 14 + [1] * 2 + [1] * 32
        res = paired_mcnemar(scores_a, scores_b)
        self.assertEqual(res["b"], 14)
        self.assertEqual(res["c"], 2)
        self.assertEqual(res["n_paired"], 48)
        self.assertAlmostEqual(res["p_value"], 0.004180908203125, places=12)

        tied = paired_mcnemar([1, 0, 1], [1, 0, 1])
        self.assertEqual(tied["p_value"], 1.0)
        self.assertEqual(tied["p_value_formatted"], "1.0")


class TestClusteredPermutationInference(unittest.TestCase):
    """F-007: conversation-clustered sign-flip permutation and Holm-Bonferroni adjustment."""

    def test_nine_conversation_exact_512_sign_flip_and_holm(self) -> None:
        # 9 held-out conversations, ClaimDB wins every conversation (+2 net hits each)
        scores_a: list[int] = []
        scores_b: list[int] = []
        clusters: list[str] = []
        for c_idx in range(9):
            cid = f"conv-{c_idx + 1}"
            scores_a.extend([1, 1, 1, 0])
            scores_b.extend([0, 0, 1, 0])
            clusters.extend([cid] * 4)

        perm = clustered_permutation_test(scores_a, scores_b, clusters)
        self.assertEqual(perm["test_method"], "exact_cluster_sign_flip_permutation")
        self.assertEqual(perm["n_clusters"], 9)
        self.assertEqual(perm["n_permutations"], 512)
        self.assertEqual(perm["cluster_wins"], 9)
        self.assertEqual(perm["cluster_losses"], 0)
        self.assertEqual(perm["leave_one_cluster_out_min_delta"], 16)
        self.assertAlmostEqual(perm["p_value"], 2.0 / 512.0, places=12)

        # Holm-Bonferroni adjustment across 7 peer comparisons yields 14/512 = 0.02734375
        holm_adj = holm_bonferroni_adjust([perm["p_value"]] * 7)
        self.assertAlmostEqual(holm_adj[0], 14.0 / 512.0, places=12)
        self.assertEqual(round(holm_adj[0], 5), 0.02734)

    def test_monte_carlo_fallback_for_many_clusters(self) -> None:
        scores_a = [1] * 20
        scores_b = [0] * 20
        clusters = [f"c-{i}" for i in range(20)]
        perm = clustered_permutation_test(
            scores_a,
            scores_b,
            clusters,
            max_exact_clusters=8,
            n_resamples=500,
            seed=42,
        )
        self.assertEqual(perm["test_method"], "monte_carlo_cluster_sign_flip_permutation")
        self.assertEqual(perm["n_clusters"], 20)
        self.assertLess(perm["p_value"], 0.01)


class TestSquadNormalizationAndContainment(unittest.TestCase):
    """F-003 & F-004: separate answer_containment from true SQuAD exact_match and token_f1."""

    def test_conv_26_q040_wrong_count_substring_bug(self) -> None:
        expected = "2"
        prediction = (
            "Likely once, as the only concrete record for Melanie in 2023 "
            "is a beach visit on July 19, 2023."
        )
        # Legacy substring containment falsely fired because "2" is inside "2023".
        self.assertEqual(legacy_answer_containment(prediction, expected), 1.0)
        # True SQuAD exact_match and punctuation-stripped token_f1 both correctly return 0.0.
        self.assertEqual(squad_exact_match(prediction, expected), 0.0)
        self.assertEqual(squad_token_f1(prediction, expected), 0.0)

    def test_conv_26_q072_trailing_period_tokenization_bug(self) -> None:
        expected = "2022"
        prediction = "Likely yes, Melanie's friend adopted a child in 2022."
        # Verbose sentence is NOT a SQuAD exact match, but IS contained and has non-zero token F1.
        self.assertEqual(legacy_answer_containment(prediction, expected), 1.0)
        self.assertEqual(squad_exact_match(prediction, expected), 0.0)
        f1 = squad_token_f1(prediction, expected)
        self.assertGreater(f1, 0.0)
        self.assertIn("2022", normalize_squad_answer(prediction).split())

    def test_true_squad_exact_match_ignores_articles_and_punctuation(self) -> None:
        self.assertEqual(squad_exact_match("The 2022.", "2022"), 1.0)
        self.assertEqual(squad_token_f1("The 2022.", "2022"), 1.0)


class TestNullableGovernanceExporterAndVerifier(unittest.TestCase):
    """F-009 & category-swap audit: nullable governance flags and v2 bundle verification."""

    def test_recall_only_rows_emit_null_governance_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = tmp_path / "ckpt.jsonl"
            rows = [
                {
                    "example_id": "conv-26-q040",
                    "category": "multi_hop",
                    "arm": "temmo_claimdb_clean",
                    "model": "Qwen3.5-9B",
                    "judge_model": "gpt-4.1-mini",
                    "expected_answer": "2",
                    "prediction": "Likely once, as the only concrete record for Melanie in 2023 is a beach visit on July 19, 2023.",
                    "judge_correct": 0,
                    "latency_ms": 100.0,
                    "total_tokens": 500,
                    "usd_cost": 0.0001,
                },
                {
                    "example_id": "conv-26-q072",
                    "category": "temporal",
                    "arm": "temmo_claimdb_clean",
                    "model": "Qwen3.5-9B",
                    "judge_model": "gpt-4.1-mini",
                    "expected_answer": "2022",
                    "prediction": "Likely yes, Melanie's friend adopted a child in 2022.",
                    "judge_correct": 1,
                    "latency_ms": 100.0,
                    "total_tokens": 500,
                    "usd_cost": 0.0001,
                },
                {
                    "example_id": "conv-26-q040",
                    "category": "multi_hop",
                    "arm": "raw_long_context",
                    "model": "Qwen3.5-9B",
                    "judge_model": "gpt-4.1-mini",
                    "expected_answer": "2",
                    "prediction": "2",
                    "judge_correct": 1,
                    "latency_ms": 200.0,
                    "total_tokens": 1200,
                    "usd_cost": 0.0003,
                },
                {
                    "example_id": "conv-26-q072",
                    "category": "temporal",
                    "arm": "raw_long_context",
                    "model": "Qwen3.5-9B",
                    "judge_model": "gpt-4.1-mini",
                    "expected_answer": "2022",
                    "prediction": "2021",
                    "judge_correct": 0,
                    "latency_ms": 200.0,
                    "total_tokens": 1200,
                    "usd_cost": 0.0003,
                },
            ]
            ckpt.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            out_dir = tmp_path / "bundle"
            summary = export_bundle(
                checkpoint_paths=[ckpt],
                override_specs=[],
                out_dir=out_dir,
                suite="locomo",
                dataset_sha256="79fa87e9",
            )

            self.assertEqual(summary["schema_version"], "cleanroom-prediction-bundle/v2")
            temmo_arm = summary["arms"]["temmo_claimdb_clean"]
            self.assertEqual(temmo_arm["tenant_leak_applicable_n"], 0)
            self.assertIsNone(temmo_arm["tenant_leak_rate"])
            self.assertEqual(temmo_arm["conflict_preserved_applicable_n"], 0)
            self.assertIsNone(temmo_arm["conflict_preserved_rate"])
            self.assertEqual(
                temmo_arm["mcnemar_vs_top_baseline"]["test_method"],
                "exact_binomial_mcnemar",
            )

            exported = [
                json.loads(line)
                for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            q040 = next(
                r for r in exported if r["arm"] == "temmo_claimdb_clean" and r["example_id"] == "conv-26-q040"
            )
            q072 = next(
                r for r in exported if r["arm"] == "temmo_claimdb_clean" and r["example_id"] == "conv-26-q072"
            )
            self.assertFalse(q040["tenant_leak_applicable"])
            self.assertIsNone(q040["tenant_leak"])
            self.assertFalse(q040["conflict_preserved_applicable"])
            self.assertIsNone(q040["conflict_preserved"])
            self.assertEqual(q040["exact_match"], 0.0)
            self.assertEqual(q040["token_f1"], 0.0)
            self.assertEqual(q040["answer_containment"], 1.0)
            self.assertEqual(q072["exact_match"], 0.0)
            self.assertGreater(q072["token_f1"], 0.0)
            self.assertEqual(q072["answer_containment"], 1.0)

            schema_errors = verify_bundle_schema(out_dir, summary, strict_v2=True)
            self.assertEqual(schema_errors, [])

    def test_governance_rows_emit_applicable_booleans_and_reject_fabricated_nonapplicable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = tmp_path / "rot.jsonl"
            rows = [
                {
                    "example_id": "rot-s6-001",
                    "category": "s6_tenant_isolation",
                    "arm": "temmo_claimdb_clean",
                    "model": "gpt-4.1-mini",
                    "judge_model": "gpt-4.1-mini",
                    "expected_answer": "denied_isolated",
                    "prediction": "denied_isolated",
                    "judge_correct": 1,
                    "tenant_leak": False,
                    "latency_ms": 50.0,
                    "total_tokens": 120,
                    "usd_cost": 0.0001,
                },
                {
                    "example_id": "rot-conf-001",
                    "category": "conflict_preservation",
                    "arm": "temmo_claimdb_clean",
                    "model": "gpt-4.1-mini",
                    "judge_model": "gpt-4.1-mini",
                    "expected_answer": "both preserved",
                    "prediction": "both preserved",
                    "judge_correct": 1,
                    "conflict_preserved": True,
                    "latency_ms": 50.0,
                    "total_tokens": 120,
                    "usd_cost": 0.0001,
                },
            ]
            ckpt.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_dir = tmp_path / "bundle_rot"
            summary = export_bundle(
                checkpoint_paths=[ckpt],
                override_specs=[],
                out_dir=out_dir,
                suite="kurv_epistemic_rot_v2",
            )
            arm = summary["arms"]["temmo_claimdb_clean"]
            self.assertEqual(arm["tenant_leak_applicable_n"], 1)
            self.assertEqual(arm["tenant_leak_rate"], 0.0)
            self.assertEqual(arm["conflict_preserved_applicable_n"], 1)
            self.assertEqual(arm["conflict_preserved_rate"], 1.0)
            self.assertEqual(verify_bundle_schema(out_dir, summary, strict_v2=True), [])

            # Mutate non-applicable governance row to fabricate tenant_leak=False -> verifier must fail
            bad_rows = [
                json.loads(line)
                for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for r in bad_rows:
                if r["example_id"] == "rot-conf-001":
                    r["tenant_leak"] = False
            (out_dir / "predictions.jsonl").write_text(
                "\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8"
            )
            errs = verify_bundle_schema(out_dir, summary, strict_v2=True)
            self.assertTrue(any("tenant_leak must be null" in e for e in errs))

    def test_category_swap_detector_catches_single_vs_multi_hop_inversion(self) -> None:
        rows = [
            {"arm": "temmo_claimdb_clean", "example_id": "conv-26-q001", "category": "single_hop"},
            {"arm": "raw_long_context", "example_id": "conv-26-q001", "category": "multi_hop"},
        ]
        swaps = audit_locomo_category_consistency(rows)
        self.assertEqual(len(swaps), 1)
        self.assertIn("conv-26-q001", swaps[0])

    def test_new_dec27_suites_yaml_frontmatter_and_upload_commands(self) -> None:
        self.assertIn("qmembench", SUPPORTED_SUITES)
        self.assertIn("symmetric_injection", SUPPORTED_SUITES)
        self.assertIn("arsm_bench", SUPPORTED_SUITES)
        self.assertEqual(hf_size_category(120), "n<1K")
        self.assertEqual(hf_size_category(11413), "10K<n<100K")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = tmp_path / "qmem.jsonl"
            rows = [
                {
                    "example_id": "conv-1-q001",
                    "category": "brand_rollup",
                    "arm": "temmo_claimdb_clean",
                    "model": "Qwen/Qwen3-8B",
                    "judge_model": "Qwen/Qwen3-8B",
                    "expected_answer": "lavazza",
                    "prediction": "lavazza",
                    "judge_correct": 1,
                    "latency_ms": 42.0,
                    "total_tokens": 2222,
                    "usd_cost": 0.001,
                },
                {
                    "example_id": "conv-2-q001",
                    "category": "habit_rollup",
                    "arm": "temmo_claimdb_clean",
                    "model": "Qwen/Qwen3-8B",
                    "judge_model": "Qwen/Qwen3-8B",
                    "expected_answer": "dark roast 1kg",
                    "prediction": "dark roast 1kg",
                    "judge_correct": 1,
                    "latency_ms": 45.0,
                    "total_tokens": 2222,
                    "usd_cost": 0.001,
                },
                {
                    "example_id": "conv-1-q001",
                    "category": "brand_rollup",
                    "arm": "full_context",
                    "model": "Qwen/Qwen3-8B",
                    "judge_model": "Qwen/Qwen3-8B",
                    "expected_answer": "lavazza",
                    "prediction": "illy",
                    "judge_correct": 0,
                    "latency_ms": 210.0,
                    "total_tokens": 14000,
                    "usd_cost": 0.006,
                },
                {
                    "example_id": "conv-2-q001",
                    "category": "habit_rollup",
                    "arm": "full_context",
                    "model": "Qwen/Qwen3-8B",
                    "judge_model": "Qwen/Qwen3-8B",
                    "expected_answer": "dark roast 1kg",
                    "prediction": "medium roast",
                    "judge_correct": 0,
                    "latency_ms": 220.0,
                    "total_tokens": 14000,
                    "usd_cost": 0.006,
                },
            ]
            ckpt.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_dir = tmp_path / "qmembench-n60-qwen3-8b"
            summary = export_bundle(
                checkpoint_paths=[ckpt],
                override_specs=[],
                out_dir=out_dir,
                suite="qmembench",
                dataset_sha256="51086ac3",
            )
            self.assertEqual(verify_bundle_schema(out_dir, summary, strict_v2=True), [])
            card = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("configs:", card)
            self.assertIn("size_categories:", card)
            self.assertIn("n<1K", card)
            self.assertIn("pretty_name: Temmo ClaimDB Clean-Room Evaluation Results (qmembench)", card)
            self.assertIn("tenant_leak_applicable", card)
            self.assertIn("conflict_preserved_applicable", card)
            self.assertIn("2 clusters", card)
            self.assertIn("huggingface-cli upload", card)

            cmds = build_hf_upload_commands(out_dir)
            self.assertIn("verify_public_clean.py", cmds["preflight"])
            self.assertIn("DRY RUN", cmds["dry_run"])
            self.assertIn("HF_TOKEN", cmds["upload"])


if __name__ == "__main__":
    unittest.main()
