"""Comprehensive scientific chemical validation unit tests for scientific_guard.py."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from scientific_guard import (
    EMPTY_INCHIKEY14,
    EMPTY_INCHIKEY_FULL,
    GuardRetryRanker,
    ScientificGuard,
    audit_submission_records,
    canonical_ik14,
    check_opensmiles_syntax,
    validate_smiles,
)


class TestScientificGuard(unittest.TestCase):
    def test_01_valid_natural_products_and_stereo(self):
        """Standard bioactive NPs with stereocenters pass hard checks and 3D ETKDGv3."""
        cases = [
            "CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2",  # (1R)-(+)-camphor
            "CC[C@H](O)C",
            "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
            "COc1ccc2c(c1O)CCC1C2CCC2(C)C(O)CCC12",
        ]
        for smi in cases:
            vr = validate_smiles(smi, run_3d=True)
            self.assertTrue(vr.is_valid_hard, f"{smi} failed unexpectedly: {vr.hard_failures}")
            self.assertTrue(vr.ik14_competition and len(vr.ik14_competition) == 14)
            self.assertTrue(vr.embed_3d and vr.embed_3d["success"])
            self.assertGreater(vr.embed_3d["min_interatomic_dist"], 0.7)

    def test_02_syntax_and_smarts_rejection(self):
        """Reject empty strings, malformed brackets, SMARTS operators, unbalanced parens/rings."""
        bad = [
            "",
            "   ",
            "C!C",
            "C[C,N]C",
            "C= ",
            "(CC",
            "c1cccc",
            "C[C+H3]",  # charge before H in bracket grammar
            "C-1CC=1",  # conflicting ring bond specification (- vs =)
            "C/C=C\\C(",
            12345,  # non-string
        ]
        for s in bad:
            vr = validate_smiles(s)  # type: ignore[arg-type]
            self.assertFalse(vr.is_valid_hard, f"{s!r} should have failed syntax/type validation")
            self.assertTrue(len(vr.hard_failures) >= 1)

    def test_03_rdkit_valence_and_kekulization(self):
        """Diagnose pentavalent C and bad pyrrole kekulization cleanly without crash."""
        bad_pentavalent = validate_smiles("CC(C)(C)(C)C")
        self.assertFalse(bad_pentavalent.is_valid_hard)
        self.assertTrue(any("sanitize_failed" in h for h in bad_pentavalent.hard_failures))

        bad_pyrrole = validate_smiles("c1ccnc1")
        self.assertFalse(bad_pyrrole.is_valid_hard)
        self.assertTrue(any("KEKULIZE" in h or "sanitize_failed" in h for h in bad_pyrrole.hard_failures))

    def test_04_radicals_and_carbenes(self):
        """Catch sulfoxide protonation radical artifact from v12 and bare carbenes."""
        v12_rank9_radical = "C[SH+]([O-])C=CC#CC=C1C=CC2(CCCO2)O1"
        vr = validate_smiles(v12_rank9_radical)
        self.assertFalse(vr.is_valid_hard)
        self.assertGreaterEqual(vr.n_radicals, 1)
        self.assertTrue(any("radical" in h for h in vr.hard_failures))

        vr_carbene = validate_smiles("[CH2]CC")
        self.assertFalse(vr_carbene.is_valid_hard)
        self.assertTrue(any("radical" in h for h in vr_carbene.hard_failures))

        # With allow_radicals=True, demotes to soft warning instead of hard fail
        vr_allowed = validate_smiles(v12_rank9_radical, allow_radicals=True)
        self.assertTrue(vr_allowed.is_valid_hard)
        self.assertTrue(any("radical" in w for w in vr_allowed.soft_warnings))

    def test_05_disconnected_salts_vs_legitimate_quats_and_zwitterions(self):
        """Reject salts/mixtures (.) by default; allow quaternary ammonium & betaines."""
        salt = validate_smiles("CC(=O)O.[Na+]")
        self.assertFalse(salt.is_valid_hard)
        self.assertGreater(salt.n_frags, 1)
        self.assertTrue(any("disconnected_fragments" in h for h in salt.hard_failures))

        # Permanent quaternary cation (valid MS [M]+ species observed in real candidates)
        berberine_like = validate_smiles("COc1cc2cc3c4cc(OC)c(OC)cc4cc[n+]3c(C)c2cc1OC")
        self.assertTrue(berberine_like.is_valid_hard, berberine_like.hard_failures)
        self.assertEqual(berberine_like.formal_charge, 1)
        self.assertTrue(any("nonzero_formal_charge" in w for w in berberine_like.soft_warnings))

        choline = validate_smiles("OCC[N+](C)(C)C")
        self.assertTrue(choline.is_valid_hard)

        betaine = validate_smiles("C[N+](C)(C)CC(=O)[O-]")
        self.assertTrue(betaine.is_valid_hard)
        self.assertEqual(betaine.formal_charge, 0)
        self.assertFalse(any("nonzero_formal_charge" in w for w in betaine.soft_warnings))

    def test_06_tautomer_stereo_preservation_and_fixed_h_inchi(self):
        """Verify custom stereo-preserving TautomerEnumerator vs competition ik14 & FixedH InChI."""
        # 2-hydroxypyridine vs 2-pyridone: same competition IK14 and std IK, different Fixed-H InChI
        enol = validate_smiles("Oc1ccccn1")
        keto = validate_smiles("O=c1cccc[nH]1")
        self.assertTrue(enol.is_valid_hard and keto.is_valid_hard)
        self.assertEqual(enol.ik14_competition, keto.ik14_competition)
        self.assertEqual(enol.standard_inchikey[:14], keto.standard_inchikey[:14])
        self.assertNotEqual(enol.fixed_h_inchi, keto.fixed_h_inchi)

        # Achiral symmetric center annotated with spurious '@' should clean cleanly (soft warn, valid)
        spurious = validate_smiles("CC(=O)[C@@H](C)C(=O)C")
        self.assertTrue(spurious.is_valid_hard, spurious.hard_failures)
        self.assertTrue(any("spurious_achiral_flag_cleaned" in w for w in spurious.soft_warnings))

        # Small ring (<8) directional double-bond stereo flag caught as soft warning
        ring6_dir = validate_smiles("C/1=C\\CCCC1")
        self.assertTrue(ring6_dir.is_valid_hard)
        self.assertTrue(
            any("small_ring_double_bond_stereo_flag" in w or "directional_bond_silently_stripped" in w for w in ring6_dir.soft_warnings)
        )

    def test_07_canonical_idempotency_and_degenerate_empty_hashes(self):
        """Verify 2x canonicalization idempotency and explicit empty-InChI rejection."""
        self.assertEqual(canonical_ik14(""), "")
        m_empty = Chem.MolFromSmiles("")
        self.assertEqual(canonical_ik14(m_empty), "")
        self.assertNotEqual(canonical_ik14("CCO"), EMPTY_INCHIKEY14)
        self.assertTrue(EMPTY_INCHIKEY_FULL.startswith(EMPTY_INCHIKEY14))

        vr = validate_smiles("c1ccc(cc1)C(=O)O")
        self.assertTrue(vr.is_valid_hard)
        vr2 = validate_smiles(vr.canonical_smiles)
        self.assertEqual(vr.canonical_smiles, vr2.canonical_smiles)
        self.assertEqual(vr.ik14_competition, vr2.ik14_competition)

    def test_08_etkdg3d_bridgehead_impossibility(self):
        """Physically impossible inverted bridgehead geometries fail ETKDGv3 with cause tracking."""
        impossible = [
            "[C@@H]12CC[C@@H]3C[C@@H]1C[C@H](C2)C3",
            "[C@@H]12CC[C@H](C1)CC2",
        ]
        for smi in impossible:
            vr = validate_smiles(smi, run_3d=True)
            self.assertFalse(vr.is_valid_hard, f"Impossible 3D cage {smi} unexpectedly passed!")
            self.assertIsNotNone(vr.embed_3d)
            self.assertTrue(vr.embed_3d["hard_3d_fail"])
            self.assertTrue(
                any(k in ("CHECK_TETRAHEDRAL_CENTERS", "CHECK_CHIRAL_CENTERS2", "FINAL_CENTER_IN_VOLUME", "CHECK_CHIRAL_CENTERS")
                    for k in vr.embed_3d["failure_causes"])
            )

    def test_09_prediction_context_timstof_drift(self):
        """Verify timsTOF applies -1.5 ppm calibration shift whereas Orbitrap does not."""
        # Aspirin monoisotopic mass = 180.0422587 Da
        mol_mass = validate_smiles("CC(=O)Oc1ccccc1C(=O)O").exact_mass
        # Simulate measured neutral mass shifted +1.5 ppm on timsTOF
        meas_timstof = mol_mass / (1.0 - 1.5e-6)
        vr_t = validate_smiles(
            "CC(=O)Oc1ccccc1C(=O)O",
            context={"target_mass": meas_timstof, "instrument": "timsTOF", "adducts": ["[M+H]+"]},
        )
        self.assertAlmostEqual(vr_t.context_info["mass_error_ppm"], 0.0, places=1)

        vr_o = validate_smiles(
            "CC(=O)Oc1ccccc1C(=O)O",
            context={"target_mass": meas_timstof, "instrument": "Orbitrap", "adducts": ["[M+H]+"]},
        )
        self.assertLess(vr_o.context_info["mass_error_ppm"], -1.0)

        vr_hard_ppm = validate_smiles(
            "CC(=O)Oc1ccccc1C(=O)O",
            context={"target_mass": mol_mass + 0.5, "instrument": "timsTOF", "hard_ppm": 25.0},
        )
        self.assertFalse(vr_hard_ppm.is_valid_hard)
        self.assertTrue(any("mass_error_exceeds_hard_limit" in h for h in vr_hard_ppm.hard_failures))

    def test_10_controlled_retry_fallback_and_dedup(self):
        """GuardRetryRanker rejects hard failures & 3D impossibles, promotes overflow, deduplicates tautomers."""
        ranker = GuardRetryRanker(ScientificGuard())
        primary = [
            {"smiles": "C[SH+]([O-])C=CC#CC=C1C=CC2(CCCO2)O1", "score": 9.9},  # hard fail: radical
            {"smiles": "CC(=O)O.[Na+]", "score": 9.5},  # hard fail: salt
            {"smiles": "[C@@H]12CC[C@H](C1)CC2", "score": 9.2},  # hard fail: 3D bridgehead impossible
            {"smiles": "Oc1ccccn1", "score": 8.0},  # valid -> should promote to Rank 1
            {"smiles": "O=c1cccc[nH]1", "score": 7.9},  # duplicate IK14 tautomer -> deduped
            {"smiles": "c1ccnc1", "score": 7.5},  # hard fail: kekulize
        ]
        overflow = [
            {"smiles": "CC(C)(C)(C)C", "score": 5.0},  # hard fail: valence
            {"smiles": "CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2", "score": 4.5},  # valid camphor -> rescued
        ]
        fallback = [
            "CC(=O)Oc1ccccc1C(=O)O",
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        ]
        out, events = ranker.filter_and_rank(
            "m_test_01",
            primary,
            overflow_cands=overflow,
            fallback_cands=fallback,
            target_k=3,
            top_k_3d=2,
            max_retries=10,
        )
        out_smis = [c["smiles"] for c in out]
        self.assertEqual(out_smis, [
            "Oc1ccccn1",
            "CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2",
            "CC(=O)Oc1ccccc1C(=O)O",
        ])
        actions = [e.action for e in events]
        self.assertEqual(actions.count("REJECT"), 5)  # radical, salt, 3d, kekulize, valence
        self.assertIn("PROMOTE_RETRY", actions)

        # Audit clean output -> 0 hard failures, 0 duplicate IK14s
        audit = audit_submission_records(
            [("m_test_01", ";".join(out_smis))],
            sample_ids=["m_test_01"],
            top_k_3d=2,
        )
        self.assertEqual(audit["hard_failures"], 0)
        self.assertEqual(audit["duplicate_ik14_rows"], 0)
        self.assertTrue(audit["sample_alignment_ok"])

    def test_11_stereo_erasing_vs_preserving_tautomer_enumerator(self):
        """Demonstrate RDKit default TautomerEnumerator erases stereo while _STEREO_TAUT_ENUM preserves it."""
        from scientific_guard import _STEREO_TAUT_ENUM

        mol = Chem.MolFromSmiles("O=C1CC[C@H](C)C(=O)C1")
        def_m = rdMolStandardize.TautomerEnumerator().Canonicalize(Chem.Mol(mol))
        keep_m = _STEREO_TAUT_ENUM.Canonicalize(Chem.Mol(mol))
        def_spec = sum(1 for s in Chem.FindPotentialStereo(def_m) if s.specified == Chem.StereoSpecified.Specified)
        keep_spec = sum(1 for s in Chem.FindPotentialStereo(keep_m) if s.specified == Chem.StereoSpecified.Specified)
        self.assertEqual(def_spec, 0)
        self.assertEqual(keep_spec, 1)

    def test_12_v12_kaggle_failure_regressions(self):
        """Ensure all 4 real failure patterns found in v12 0.391 submission are rejected & replaced by GuardRetryRanker."""
        bad_v12 = [
            "C[SH+]([O-])C=CC#CC=C1C=CC2(CCCO2)O1",
            "CCCC[Ge]1(NCC(S1)C)CCCC",
            "CCCC[Sn](OC(=O)C)(OC(=O)C)OC(=O)C",
            "[2H]C(=CC(=O)C(=O)C(O)C(O)C(O)C(O)CO)c1ccc(O)c(O)c1",
        ]
        for s in bad_v12:
            vr = validate_smiles(s)
            self.assertFalse(vr.is_valid_hard, f"v12 defect {s} was not rejected!")

        ranker = GuardRetryRanker(ScientificGuard())
        accepted, events = ranker.filter_and_rank(
            "m_v12_reg",
            [{"smiles": s, "score": 10.0 - i} for i, s in enumerate(bad_v12)],
            overflow_cands=[{"smiles": "CC(=O)Oc1ccccc1C(=O)O", "score": 2.0}],
            fallback_cands=["CN1C=NC2=C1C(=O)N(C(=O)N2C)C"],
            target_k=2,
            top_k_3d=2,
        )
        self.assertEqual([c["smiles"] for c in accepted], [
            "CC(=O)Oc1ccccc1C(=O)O",
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        ])
        self.assertEqual(sum(1 for e in events if e.action == "REJECT"), 4)
        self.assertEqual(sum(1 for e in events if e.action == "PROMOTE_RETRY"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
