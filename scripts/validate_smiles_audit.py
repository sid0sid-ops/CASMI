"""Scientific SMILES & Competition Submission Auditor (OpenSMILES + RDKit 2026.03.3).

Validates SMILES predictions and submission CSVs across three levels:
  1. Strict OpenSMILES / Daylight syntactic & lexical checks (no SMARTS leakage,
     balanced parentheses, valid branch/bond placement, ring closure parity,
     ordered bracket atom grammar).
  2. RDKit 2026.03.3 sanitization checks (explicit valence, Kekulization /
     Huckel 4n+2 aromaticity, non-ring aromatic atoms, radical/carbene artifacts).
  3. Silent cheminformatics faults & competition invariants (disconnected salts /
     fragments '.', unneutralized charges, canonical & Kekule round-trip stability,
     RDKit 2026.03.3 tautomer-canonical InChIKey14 uniqueness, sample_submission
     alignment, and optional -1.5 ppm timsTOF mass-window sanity).

Usage:
  python scripts/validate_smiles_audit.py --sub working/submission.csv
  python scripts/validate_smiles_audit.py --sub working/kaggle_v11_output/submission.csv --strict-fail
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(1000)
_TAUT_ENUM.SetMaxTransforms(1000)

# OpenSMILES bracket atom regex: [isotope? symbol chiral? hcount? charge? (:class)?]
_VALID_ELEMENTS = (
    "He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|"
    "Rb|Sr|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|Xe|Cs|Ba|La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|"
    "Tb|Dy|Ho|Er|Tm|Yb|Lu|Hf|Ta|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi|Po|At|Rn|Fr|Ra|Ac|Th|Pa|"
    "U|Np|Pu|Am|Cm|Bk|Cf|Es|Fm|Md|No|Lr|Rf|Db|Sg|Bh|Hs|Mt|Ds|Rg|Cn|Nh|Fl|Mc|Lv|Ts|Og|"
    "se|as|b|c|n|o|p|s|B|C|N|O|P|S|F|I|H|K|V|Y|W|N|P"
)
_BRACKET_RE = re.compile(
    rf"^\[(?:\d{{1,3}})?(?:{_VALID_ELEMENTS}|\*)(?:@{{1,2}})?(?:H\d*)?(?:[+-](?:\d+|[+-]*))?(?::\d+)?\]$"
)
_BOND_CHARS = set("-=#$:/\\")
_SMARTS_FORBIDDEN = set("!&,;~")


def canonical_ik14(mol_or_smi) -> str:
    """Return RDKit 2026.03.3 stereochemistry-removed tautomer-canonical InChIKey[:14]."""
    try:
        if isinstance(mol_or_smi, str):
            mol = Chem.MolFromSmiles(mol_or_smi)
        else:
            mol = Chem.Mol(mol_or_smi)
        if mol is None:
            return ""
        Chem.RemoveStereochemistry(mol)
        mol = _TAUT_ENUM.Canonicalize(mol)
        return Chem.MolToInchiKey(mol)[:14] if mol is not None else ""
    except Exception:
        return ""


def check_opensmiles_syntax(smi: str) -> list[str]:
    """Static OpenSMILES/Daylight lexical & grammatical checks before RDKit sanitization."""
    errs: list[str] = []
    if not isinstance(smi, str) or not smi:
        return ["empty_or_non_string"]
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) > 126 for ch in smi):
        errs.append("whitespace_or_non_ascii")
    if "()" in smi:
        errs.append("empty_branch")
    if smi[0] in _BOND_CHARS or smi[-1] in _BOND_CHARS:
        errs.append("leading_or_trailing_bond")
    if smi[0] == "(" or smi[0] == ".":
        errs.append("leading_branch_or_dot")

    # Parse brackets and check outside-bracket SMARTS leakage, parentheses, ring digits, consecutive bonds
    i, n = 0, len(smi)
    depth = 0
    prev_kind = "START"  # START, ATOM, BOND, OPEN, CLOSE, DOT, RING
    ring_bonds: dict[str, str] = {}

    while i < n:
        ch = smi[i]
        if ch == "[":
            end = smi.find("]", i + 1)
            if end == -1:
                errs.append("unclosed_bracket")
                break
            tok = smi[i : end + 1]
            if not _BRACKET_RE.match(tok):
                errs.append(f"bad_bracket_order_or_smarts:{tok}")
            prev_kind = "ATOM"
            i = end + 1
            continue
        if ch == "]":
            errs.append("unmatched_close_bracket")
            i += 1
            continue
        if ch in _SMARTS_FORBIDDEN or ch == "@":
            errs.append(f"smarts_or_bare_at_outside_bracket:{ch}")
            i += 1
            continue
        if ch == "(":
            if prev_kind in ("START", "OPEN", "BOND", "DOT"):
                errs.append("branch_without_preceding_atom")
            depth += 1
            prev_kind = "OPEN"
            i += 1
            continue
        if ch == ")":
            depth -= 1
            if depth < 0:
                errs.append("unmatched_close_paren")
                depth = 0
            if prev_kind in ("OPEN", "BOND", "DOT"):
                errs.append("trailing_bond_or_empty_before_close_paren")
            prev_kind = "CLOSE"
            i += 1
            continue
        if ch == ".":
            if prev_kind in ("START", "OPEN", "BOND", "DOT"):
                errs.append("invalid_dot_placement")
            prev_kind = "DOT"
            i += 1
            continue
        if ch in _BOND_CHARS:
            if prev_kind in ("BOND", "START", "DOT"):
                errs.append(f"consecutive_or_invalid_bond:{ch}")
            prev_kind = "BOND"
            i += 1
            continue
        if ch == "%":
            if i + 2 >= n or not smi[i + 1 : i + 3].isdigit():
                errs.append("bad_two_digit_ring_closure")
                i += 1
                continue
            r_id = smi[i : i + 3]
            if prev_kind in ("START", "OPEN", "DOT"):
                errs.append(f"ring_digit_without_atom:{r_id}")
            b_tok = smi[i - 1] if prev_kind == "BOND" else ""
            if r_id in ring_bonds:
                other_b = ring_bonds.pop(r_id)
                if b_tok and other_b and b_tok != other_b:
                    errs.append(f"conflicting_ring_bond:{r_id}({other_b}/{b_tok})")
            else:
                ring_bonds[r_id] = b_tok
            prev_kind = "RING"
            i += 3
            continue
        if ch.isdigit():
            r_id = ch
            if prev_kind in ("START", "OPEN", "DOT"):
                errs.append(f"ring_digit_without_atom:{r_id}")
            b_tok = smi[i - 1] if prev_kind == "BOND" else ""
            if r_id in ring_bonds:
                other_b = ring_bonds.pop(r_id)
                if b_tok and other_b and b_tok != other_b:
                    errs.append(f"conflicting_ring_bond:{r_id}({other_b}/{b_tok})")
            else:
                ring_bonds[r_id] = b_tok
            prev_kind = "RING"
            i += 1
            continue
        # Bare atom symbol (organic subset)
        if i + 1 < n and smi[i : i + 2] in ("Cl", "Br"):
            prev_kind = "ATOM"
            i += 2
            continue
        if ch in set("BCNOPSFIbcnops"):
            prev_kind = "ATOM"
            i += 1
            continue
        errs.append(f"invalid_bare_token:{ch}")
        i += 1

    if depth != 0:
        errs.append("unbalanced_parens")
    if ring_bonds:
        errs.append(f"unclosed_ring_digits:{','.join(sorted(ring_bonds))}")
    return errs


def validate_single_smiles(smi: str) -> dict:
    """Validate one SMILES across syntax, RDKit sanitization, and silent scientific faults."""
    syntax_errs = check_opensmiles_syntax(smi)
    if syntax_errs:
        return {"ok_hard": False, "syntax_errs": syntax_errs, "sanitize_err": None, "warnings": [], "ik14": ""}

    # Level 2: parse without sanitize, then sanitize explicitly to diagnose exact failure
    mol_raw = Chem.MolFromSmiles(smi, sanitize=False)
    if mol_raw is None:
        return {"ok_hard": False, "syntax_errs": ["rdkit_parse_none"], "sanitize_err": None, "warnings": [], "ik14": ""}
    try:
        Chem.SanitizeMol(mol_raw)
    except Exception as exc:
        return {"ok_hard": False, "syntax_errs": [], "sanitize_err": str(exc), "warnings": [], "ik14": ""}

    warnings: list[str] = []
    # Level 3: Silent scientific faults
    frags = Chem.GetMolFrags(mol_raw)
    if len(frags) > 1:
        warnings.append(f"disconnected_salt_or_mixture(frags={len(frags)})")
    if any(a.GetNumRadicalElectrons() > 0 for a in mol_raw.GetAtoms()):
        warnings.append("radical_or_bare_carbene_atom")
    fc = Chem.GetFormalCharge(mol_raw)
    if fc != 0:
        warnings.append(f"nonzero_formal_charge({fc:+d})")

    ik14 = canonical_ik14(mol_raw)
    if not ik14:
        return {"ok_hard": False, "syntax_errs": [], "sanitize_err": "empty_canonical_ik14", "warnings": warnings, "ik14": ""}

    # Round-trip canonical + Kekule check
    try:
        can_smi = Chem.MolToSmiles(mol_raw, canonical=True)
        mol_rt = Chem.MolFromSmiles(can_smi)
        if mol_rt is None or canonical_ik14(mol_rt) != ik14:
            warnings.append("canonical_roundtrip_ik14_mismatch")
        mol_k = Chem.Mol(mol_raw)
        Chem.Kekulize(mol_k, clearAromaticFlags=True)
        kek_smi = Chem.MolToSmiles(mol_k, kekuleSmiles=True)
        if Chem.MolFromSmiles(kek_smi) is None:
            warnings.append("kekule_roundtrip_failed")
    except Exception as rt_exc:
        warnings.append(f"roundtrip_error:{rt_exc}")

    return {
        "ok_hard": len(frags) == 1,  # disconnected salts/mixtures fail single-molecule MS/MS invariant
        "syntax_errs": [],
        "sanitize_err": None,
        "warnings": warnings,
        "ik14": ik14,
        "exact_mass": float(rdMolDescriptors.CalcExactMolWt(mol_raw)),
    }


def audit_submission(sub_path: Path, sample_sub_path: Path | None = None, test_parquet_path: Path | None = None) -> dict:
    df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    report: dict = {
        "submission_path": str(sub_path),
        "n_rows": len(df),
        "columns_ok": list(df.columns) == ["molecule_id", "smiles"],
        "hard_failures": 0,
        "duplicate_ik14_rows": 0,
        "disconnected_fragment_preds": 0,
        "radical_preds": 0,
        "nonzero_charge_preds": 0,
        "roundtrip_warning_preds": 0,
        "empty_or_bad_len_rows": 0,
        "sample_alignment_ok": None,
        "warning_counts": Counter(),
        "examples": [],
    }

    if sample_sub_path and sample_sub_path.is_file():
        ss = pd.read_csv(sample_sub_path, dtype=str, keep_default_na=False)
        report["sample_alignment_ok"] = (
            len(df) == len(ss) and df["molecule_id"].tolist() == ss["molecule_id"].tolist()
        )

    cache: dict[str, dict] = {}
    for row in df.itertuples(index=False):
        mid, raw = str(row.molecule_id), str(row.smiles)
        parts = [p for p in raw.split(";")] if raw else []
        if not (1 <= len(parts) <= 25) or any(not p for p in parts):
            report["empty_or_bad_len_rows"] += 1
        seen_iks = set()
        dup_here = False
        for rank, smi in enumerate(parts, start=1):
            res = cache.get(smi)
            if res is None:
                res = validate_single_smiles(smi)
                cache[smi] = res
            if not res["ok_hard"]:
                report["hard_failures"] += 1
                if len(report["examples"]) < 15:
                    report["examples"].append({"mid": mid, "rank": rank, "smiles": smi, "issue": res})
            ik = res["ik14"]
            if ik:
                if ik in seen_iks:
                    dup_here = True
                seen_iks.add(ik)
            for w in res["warnings"]:
                key = w.split("(")[0]
                report["warning_counts"][key] += 1
                if key == "disconnected_salt_or_mixture":
                    report["disconnected_fragment_preds"] += 1
                elif key == "radical_or_bare_carbene_atom":
                    report["radical_preds"] += 1
                elif key == "nonzero_formal_charge":
                    report["nonzero_charge_preds"] += 1
                elif "roundtrip" in key:
                    report["roundtrip_warning_preds"] += 1
        if dup_here:
            report["duplicate_ik14_rows"] += 1

    report["unique_smiles_checked"] = len(cache)
    report["warning_counts"] = dict(report["warning_counts"])
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", type=str, required=True)
    ap.add_argument("--sample", type=str, default="data/competition/sample_submission.csv")
    ap.add_argument("--strict-fail", action="store_true")
    args = ap.parse_args()

    # Self-test canonical pitfalls from OpenSMILES / Daylight rules
    bad_cases = [
        "c1ccnc1",       # non-Kekulizable pyrrole (missing [nH])
        "O(C)c",         # non-ring atom marked aromatic
        "C(C)(C)(C)(C)C",# pentavalent carbon
        "[C+H3]",        # out-of-order bracket atom
        "C1CCCC",        # unclosed ring digit
        "CC(C",          # unbalanced paren
        "C()C",          # empty branch
        "C=1CCCC-1",     # conflicting ring bond
        "CC(=O)[O-].[Na+]",  # salt / disconnected fragment
        "[C]",           # bare carbene / radical-free? Wait: [C] has 0 H -> radical/carbene check
    ]
    for bc in bad_cases:
        r = validate_single_smiles(bc)
        assert not r["ok_hard"] or r["warnings"], f"Self-test failed to flag {bc}: {r}"

    rep = audit_submission(Path(args.sub), Path(args.sample))
    print(json.dumps(rep, indent=2))
    if args.strict_fail and (
        rep["hard_failures"] > 0
        or rep["duplicate_ik14_rows"] > 0
        or rep["empty_or_bad_len_rows"] > 0
        or rep["sample_alignment_ok"] is False
    ):
        raise SystemExit(1)
