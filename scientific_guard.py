"""Executable Scientific Chemical Validation, 3D Sanity & Bounded Retry Guard.

Implements the multi-level validation specification grounded in RDKit 2026.03.3
and OpenSMILES semantics for CASMI 2026 MS/MS molecular identification:

  Level A: Strict OpenSMILES lexical/syntactic check, SMARTS-token guard,
           allowlisted biological/MS elements, staged MolFromSmiles(sanitize=False)
           -> SanitizeMol diagnostics, Kekule round-trip stability.
  Level B: Radical & bare-carbene protection (detecting malformed [SH+]([O-]),
           unpaired valence electrons, suspect formal-charge states).
  Level C: Disconnected fragments / salt / counterion detection (hard rejection
           for single-molecule MS/MS predictions; diagnostic FragmentParent),
           plus permanent-cation vs unneutralized formal-charge classification.
  Level D: Stereochemistry integrity & tautomer safeguards:
           - FindPotentialStereo analysis (specified vs unspecified tetrahedral/EZ)
           - Ring-size < 8 double-bond stereo impossibility / silent-strip check
           - Custom TautomerEnumerator preserving Sp3Stereo / BondStereo / IsotopicHs
             versus explicit competition-metric canonical_ik14 (stereo stripped)
           - Isomeric & canonical 2x SMILES idempotency checks
  Level E: Standard InChI / InChIKey + Non-standard Fixed-H InChI (/FixedH),
           rejecting empty hashes ("" or MOSFIJXAXDLOML-UHFFFAOYSA-N).
  Level F: Bounded selective 3D physical plausibility via AddHs + ETKDGv3
           (trackFailures=True), separating impossible tetrahedral/double-bond
           3D constraints (FINAL_CENTER_IN_VOLUME, CHECK_CHIRAL_CENTERS,
           BAD_DOUBLE_BOND_STEREO) from flexible-macrocycle timeouts, plus
           non-bonded interatomic clash checking.
  Level G: Prediction-context checks (instrument-gated timsTOF -1.5 ppm drift
           correction, precursor/formula mass error ppm, charge/adduct sanity).

Also provides GuardRetryRanker for deterministic candidate filtering, bounded
retry/overflow/fallback substitution, and auditable per-molecule decision logs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import re
from typing import Any, Callable, Iterable, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

EMPTY_INCHIKEY_FULL = "MOSFIJXAXDLOML-UHFFFAOYSA-N"
EMPTY_INCHIKEY14 = "MOSFIJXAXDLOML"

# Elements valid in biological/MS/MS candidate spaces (rejects exotic heavy/radioactive noise by default)
DEFAULT_ALLOWED_ELEMENTS = frozenset({
    "H", "B", "C", "N", "O", "F", "Na", "Mg", "Si", "P", "S", "Cl",
    "K", "Ca", "Fe", "Cu", "Zn", "As", "Se", "Br", "I",
})

# Two-letter symbols ordered longest-first before single-letter symbols
_BRACKET_ELEMENTS = (
    "He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|"
    "Rb|Sr|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|Xe|Cs|Ba|La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|"
    "Tb|Dy|Ho|Er|Tm|Yb|Lu|Hf|Ta|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi|Po|At|Rn|Fr|Ra|Ac|Th|Pa|"
    "U|Np|Pu|Am|Cm|Bk|Cf|Es|Fm|Md|No|Lr|Rf|Db|Sg|Bh|Hs|Mt|Ds|Rg|Cn|Nh|Fl|Mc|Lv|Ts|Og|"
    "se|as|b|c|n|o|p|s|B|C|N|O|P|S|F|I|H|K|V|Y|W"
)
# OpenSMILES order: [isotope? symbol chiral? hcount? charge? (:class)?]
_BRACKET_RE = re.compile(
    rf"^\[(?:\d{{1,3}})?(?:{_BRACKET_ELEMENTS}|\*)(?:@{{1,2}})?(?:H\d*)?(?:[+-](?:\d+|[+-]*))?(?::\d+)?\]$"
)
_BOND_CHARS = frozenset("-=#$:/\\")
_SMARTS_FORBIDDEN = frozenset("!&,;~")

# ETKDGv3 failure enums indicative of physically impossible tetrahedral/double-bond stereogeometry
_HARD_3D_FAILURE_CAUSES = frozenset({
    "FINAL_CENTER_IN_VOLUME",
    "CHECK_CHIRAL_CENTERS",
    "CHECK_CHIRAL_CENTERS2",
    "BAD_DOUBLE_BOND_STEREO",
    "CHECK_TETRAHEDRAL_CENTERS",
    "FINAL_CHIRAL_BOUNDS",
})

# Staged sanitization steps for pinpointing failure cause
_SANITIZE_STAGES = (
    ("CLEANUP", Chem.SanitizeFlags.SANITIZE_CLEANUP),
    ("PROPERTIES", Chem.SanitizeFlags.SANITIZE_PROPERTIES),
    ("SYMMRINGS", Chem.SanitizeFlags.SANITIZE_SYMMRINGS),
    ("KEKULIZE", Chem.SanitizeFlags.SANITIZE_KEKULIZE),
    ("FINDRADICALS", Chem.SanitizeFlags.SANITIZE_FINDRADICALS),
    ("SETAROMATICITY", Chem.SanitizeFlags.SANITIZE_SETAROMATICITY),
    ("SETCONJUGATION", Chem.SanitizeFlags.SANITIZE_SETCONJUGATION),
    ("SETHYBRIDIZATION", Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION),
    ("ADJUSTHS", Chem.SanitizeFlags.SANITIZE_ADJUSTHS),
    ("CLEANUPCHIRALITY", Chem.SanitizeFlags.SANITIZE_CLEANUPCHIRALITY),
)


def _build_competition_tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    """Exact competition-metric enumerator matching RDKit 2026.03.3 default."""
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(1000)
    te.SetMaxTransforms(1000)
    return te


def _build_stereo_preserving_tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    """Stereo- and isotope-preserving enumerator (avoids default stereo erasure)."""
    params = rdMolStandardize.CleanupParameters()
    params.tautomerRemoveSp3Stereo = False
    params.tautomerRemoveBondStereo = False
    params.tautomerRemoveIsotopicHs = False
    params.tautomerReassignStereo = True
    params.maxTautomers = 128
    params.maxTransforms = 256
    return rdMolStandardize.TautomerEnumerator(params)


_COMPETITION_TAUT_ENUM = _build_competition_tautomer_enumerator()
_STEREO_TAUT_ENUM = _build_stereo_preserving_tautomer_enumerator()


@dataclass
class ValidationResult:
    smiles: str
    is_valid_hard: bool
    hard_failures: list[str] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)
    canonical_smiles: str = ""
    canonical_smiles_no_stereo: str = ""
    ik14_competition: str = ""
    standard_inchi: str = ""
    standard_inchikey: str = ""
    fixed_h_inchi: str = ""
    fixed_h_inchikey: str = ""
    formula: str = ""
    exact_mass: float = 0.0
    n_atoms: int = 0
    n_heavy: int = 0
    n_frags: int = 0
    formal_charge: int = 0
    n_radicals: int = 0
    stereo_info: dict[str, Any] = field(default_factory=dict)
    embed_3d: dict[str, Any] | None = None
    context_info: dict[str, Any] = field(default_factory=dict)

    @property
    def has_warnings(self) -> bool:
        return bool(self.soft_warnings)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_opensmiles_syntax(smi: str) -> list[str]:
    """Static OpenSMILES / Daylight lexical & grammatical validation before RDKit parsing."""
    errs: list[str] = []
    if not isinstance(smi, str) or not smi:
        return ["empty_or_non_string"]
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) > 126 for ch in smi):
        errs.append("whitespace_or_non_ascii")
    if "()" in smi:
        errs.append("empty_branch")
    if smi[0] in _BOND_CHARS or smi[-1] in _BOND_CHARS:
        errs.append("leading_or_trailing_bond")
    if smi[0] in (".", "(") or smi[-1] == ".":
        errs.append("leading_or_trailing_dot_or_open")

    i, n = 0, len(smi)
    depth = 0
    prev_kind = "START"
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
                errs.append(f"bad_bracket_grammar:{tok}")
            prev_kind = "ATOM"
            i = end + 1
            continue
        if ch == "]":
            errs.append("unmatched_close_bracket")
            i += 1
            continue
        if ch in _SMARTS_FORBIDDEN or ch == "@":
            errs.append(f"smarts_or_bare_at:{ch}")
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
                errs.append("empty_or_trailing_bond_before_close_paren")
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
        if i + 1 < n and smi[i : i + 2] in ("Cl", "Br"):
            prev_kind = "ATOM"
            i += 2
            continue
        if ch in "BCNOPSFIbcnops":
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


def canonical_ik14(mol_or_smi: Chem.Mol | str) -> str:
    """Return RDKit 2026.03.3 stereochemistry-removed tautomer-canonical InChIKey[:14]."""
    try:
        if isinstance(mol_or_smi, str):
            if not mol_or_smi:
                return ""
            mol = Chem.MolFromSmiles(mol_or_smi)
        else:
            mol = Chem.Mol(mol_or_smi)
        if mol is None or mol.GetNumAtoms() == 0:
            return ""
        Chem.RemoveStereochemistry(mol)
        mol = _COMPETITION_TAUT_ENUM.Canonicalize(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return ""
        ik = Chem.MolToInchiKey(mol)
        if not ik or ik == EMPTY_INCHIKEY_FULL or ik.startswith(EMPTY_INCHIKEY14):
            return ""
        return ik[:14]
    except Exception:
        return ""


def smiles_formula(smi: str) -> str:
    """Return molecular formula of valid single-component SMILES or ''."""
    try:
        m = Chem.MolFromSmiles(str(smi)) if smi else None
        if m is None or m.GetNumAtoms() == 0:
            return ""
        return rdMolDescriptors.CalcMolFormula(m)
    except Exception:
        return ""


def _diagnose_sanitize_failure(raw_smi: str) -> str:
    """Run staged SanitizeMol to isolate exact sanitization failure mode."""
    m = Chem.MolFromSmiles(raw_smi, sanitize=False)
    if m is None:
        return "parse_none"
    for stage_name, flag in _SANITIZE_STAGES:
        try:
            Chem.SanitizeMol(m, sanitizeOps=flag)
        except Exception as exc:
            return f"stage_{stage_name}:{exc}"
    return "unknown_sanitize_error"


def _analyze_stereo_and_tautomers(
    mol: Chem.Mol,
    raw_smi: str,
    *,
    check_tautomer_stereo: bool = True,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Inspect tetrahedral/EZ stereo, small-ring double bonds, and stereo-preserving tautomers."""
    hard: list[str] = []
    soft: list[str] = []
    info: dict[str, Any] = {}

    raw_chiral_tags = [int(a.GetChiralTag()) for a in mol.GetAtoms()]
    try:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    except Exception:
        pass
    cleaned_chiral_tags = [int(a.GetChiralTag()) for a in mol.GetAtoms()]
    if raw_chiral_tags != cleaned_chiral_tags:
        soft.append("spurious_achiral_flag_cleaned")

    potential = Chem.FindPotentialStereo(mol)
    tet_spec = tet_unspec = bond_spec = bond_unspec = 0
    for si in potential:
        is_spec = si.specified == Chem.StereoSpecified.Specified
        if si.type == Chem.StereoType.Atom_Tetrahedral:
            if is_spec:
                tet_spec += 1
            else:
                tet_unspec += 1
        elif si.type == Chem.StereoType.Bond_Double:
            if is_spec:
                bond_spec += 1
            else:
                bond_unspec += 1

    # Small-ring (<8 atoms) directional double-bond stereo check (catches RDKit silent stripping / strain)
    small_ring_ez_bonds: list[int] = []
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or not b.IsInRing():
            continue
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ring_sizes = [len(r) for r in atom_rings if a1 in r and a2 in r]
        if not ring_sizes:
            continue
        min_rs = min(ring_sizes)
        if min_rs < 8:
            has_stereo = b.GetStereo() in (
                Chem.BondStereo.STEREOCIS,
                Chem.BondStereo.STEREOTRANS,
                Chem.BondStereo.STEREOE,
                Chem.BondStereo.STEREOZ,
            )
            adj_dir = any(
                nb.GetBondDir() in (Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT)
                for a_idx in (a1, a2)
                for nb in mol.GetAtomWithIdx(a_idx).GetBonds()
                if nb.GetIdx() != b.GetIdx()
            )
            if has_stereo or adj_dir:
                small_ring_ez_bonds.append(b.GetIdx())
                if b.GetStereo() == Chem.BondStereo.STEREOTRANS:
                    hard.append(f"trans_double_bond_in_small_ring(size={min_rs})")
                else:
                    soft.append(f"small_ring_double_bond_stereo_flag(size={min_rs})")

    # Check if raw SMILES had '/' or '\' around rings that RDKit silently dropped (<8 ring pitfall)
    raw_dir = ("/" in raw_smi) or ("\\" in raw_smi)
    can_iso = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    if raw_dir and ("/" not in can_iso and "\\" not in can_iso):
        soft.append("directional_bond_silently_stripped_by_rdkit")

    # Double canonicalization idempotency (both isomeric and non-isomeric)
    mol_rt = Chem.MolFromSmiles(can_iso)
    if mol_rt is None:
        hard.append("canonical_roundtrip_unparseable")
    else:
        can_iso_2 = Chem.MolToSmiles(mol_rt, isomericSmiles=True, canonical=True)
        if can_iso_2 != can_iso:
            hard.append("canonical_isomeric_not_idempotent")
        can_flat_1 = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        mol_f = Chem.MolFromSmiles(can_flat_1)
        if mol_f is None or Chem.MolToSmiles(mol_f, isomericSmiles=False, canonical=True) != can_flat_1:
            hard.append("canonical_flat_not_idempotent")

    # Stereo-preserving tautomer vs competition tautomer verification (only needed when sp3 centers exist)
    if check_tautomer_stereo and tet_spec > 0:
        try:
            st_canon = _STEREO_TAUT_ENUM.Canonicalize(Chem.Mol(mol))
            st_pot = Chem.FindPotentialStereo(st_canon) if st_canon is not None else []
            st_tet_spec = sum(1 for si in st_pot if si.type == Chem.StereoType.Atom_Tetrahedral and si.specified == Chem.StereoSpecified.Specified)
            if st_tet_spec < tet_spec:
                soft.append(f"tautomer_erased_sp3_stereo({tet_spec}->{st_tet_spec})")
        except Exception:
            pass

    info.update({
        "tet_specified": tet_spec,
        "tet_unspecified": tet_unspec,
        "bond_specified": bond_spec,
        "bond_unspecified": bond_unspec,
        "small_ring_ez_bonds": small_ring_ez_bonds,
        "can_iso": can_iso,
    })
    return info, hard, soft


def inspect_3d_etkdg(
    mol: Chem.Mol,
    max_iters: int = 50,
    seed: int = 42,
    min_dist_clash: float = 0.55,
) -> dict[str, Any]:
    """Run bounded ETKDGv3 conformer generation with failure tracking & clash check."""
    res: dict[str, Any] = {
        "attempted": True,
        "success": False,
        "failure_causes": {},
        "hard_3d_fail": False,
        "soft_3d_warn": False,
        "min_interatomic_dist": None,
        "severe_clash": False,
    }
    try:
        mh = Chem.AddHs(Chem.Mol(mol))
        ps = AllChem.ETKDGv3()
        ps.trackFailures = True
        ps.randomSeed = int(seed)
        ps.maxIterations = int(max_iters)
        ps.useRandomCoords = False
        cid = AllChem.EmbedMolecule(mh, ps)
        counts = ps.GetFailureCounts()
        cause_names = AllChem.EmbedFailureCauses.values
        causes: dict[str, int] = {}
        for idx_c, cnt in enumerate(counts):
            if cnt > 0:
                name_obj = cause_names.get(idx_c)
                name_s = str(name_obj) if name_obj is not None else f"CAUSE_{idx_c}"
                causes[name_s] = int(cnt)
        res["failure_causes"] = causes

        if cid < 0:
            hard_hits = [k for k in causes if k in _HARD_3D_FAILURE_CAUSES]
            if hard_hits:
                res["hard_3d_fail"] = True
            else:
                # Try one random-coords retry strictly for flexible macrocycles that hit EXCEEDED_TIMEOUT/INITIAL_COORDS
                ps2 = AllChem.ETKDGv3()
                ps2.trackFailures = True
                ps2.randomSeed = int(seed)
                ps2.maxIterations = max(80, int(max_iters))
                ps2.useRandomCoords = True
                cid2 = AllChem.EmbedMolecule(mh, ps2)
                if cid2 >= 0:
                    cid = cid2
                    res["soft_3d_warn"] = True
                    res["used_random_coords_retry"] = True
                else:
                    causes2 = {}
                    for idx_c, cnt in enumerate(ps2.GetFailureCounts()):
                        if cnt > 0:
                            nm = str(cause_names.get(idx_c) or f"CAUSE_{idx_c}")
                            causes2[nm] = int(cnt)
                    res["retry_failure_causes"] = causes2
                    if any(k in _HARD_3D_FAILURE_CAUSES for k in causes2):
                        res["hard_3d_fail"] = True
                    else:
                        res["soft_3d_warn"] = True

        if cid >= 0:
            res["success"] = True
            try:
                dmat = Chem.Get3DDistanceMatrix(mh, confId=cid)
                n = mh.GetNumAtoms()
                if n >= 2:
                    # Mask diagonal self-distances
                    min_d = float("inf")
                    for i in range(n):
                        row = dmat[i]
                        for j in range(i + 1, n):
                            if row[j] < min_d:
                                min_d = float(row[j])
                    res["min_interatomic_dist"] = round(min_d, 4)
                    if min_d < min_dist_clash:
                        res["severe_clash"] = True
                        res["hard_3d_fail"] = True
            except Exception:
                pass
    except Exception as exc:
        res["error"] = repr(exc)
        res["soft_3d_warn"] = True
    return res


def check_prediction_context(mol: Chem.Mol, exact_mass: float, formal_charge: int, context: dict[str, Any] | None) -> tuple[list[str], list[str], dict[str, Any]]:
    """Evaluate MS/MS precursor mass, timsTOF -1.5 ppm drift calibration, and adduct plausibility."""
    if not context:
        return [], [], {}
    hard: list[str] = []
    soft: list[str] = []
    info: dict[str, Any] = {}

    target_mass = context.get("target_mass")
    instrument = str(context.get("instrument", "")).lower()
    if target_mass is not None and float(target_mass) > 0:
        tm = float(target_mass)
        if "timstof" in instrument:
            tm_cal = tm * (1.0 - 1.5e-6)
            info["timstof_ppm_shift"] = -1.5
        else:
            tm_cal = tm
            info["timstof_ppm_shift"] = 0.0
        ppm_err = (exact_mass - tm_cal) / max(1e-9, tm_cal) * 1e6
        info["calibrated_target_mass"] = round(tm_cal, 6)
        info["mass_error_ppm"] = round(ppm_err, 3)

        soft_ppm = float(context.get("soft_ppm", 15.0))
        hard_ppm = float(context.get("hard_ppm", 0.0))  # 0 = off unless explicitly requested
        if hard_ppm > 0.0 and abs(ppm_err) > hard_ppm:
            hard.append(f"mass_error_exceeds_hard_limit({ppm_err:+.1f}ppm>{hard_ppm:.1f}ppm)")
        elif abs(ppm_err) > soft_ppm:
            soft.append(f"mass_error_above_{soft_ppm:.0f}ppm({ppm_err:+.1f}ppm)")

    req_formula = context.get("expected_formula")
    if req_formula:
        cand_f = rdMolDescriptors.CalcMolFormula(mol)
        if cand_f != str(req_formula):
            if context.get("enforce_formula", False):
                hard.append(f"formula_mismatch({cand_f}!={req_formula})")
            else:
                soft.append(f"formula_differs_from_anchor({cand_f}!={req_formula})")

    adducts = [str(a) for a in (context.get("adducts") or ())]
    if formal_charge != 0:
        has_m_plus = any(a in ("[M]+", "[M-H2O]+") for a in adducts)
        if formal_charge < 0 and adducts and not any(a.endswith("-") for a in adducts):
            soft.append(f"negative_formal_charge_in_pos_mode({formal_charge:+d})")
        elif formal_charge > 0 and adducts and not has_m_plus:
            # Quaternary ammonium/phosphonium compounds still appear in positive ESI (e.g., choline/berberine), so keep soft
            soft.append(f"permanent_cation_under_adducts({adducts[0]})")

    return hard, soft, info


def validate_smiles(
    smiles: str,
    *,
    run_3d: bool = False,
    check_tautomer_stereo: bool = True,
    et_max_iters: int = 50,
    allow_radicals: bool = False,
    allow_disconnected: bool = False,
    allowed_elements: frozenset[str] = DEFAULT_ALLOWED_ELEMENTS,
    context: dict[str, Any] | None = None,
) -> ValidationResult:
    """Validate one SMILES end-to-end across Levels A–G, separating hard failures from soft warnings."""
    if not isinstance(smiles, str):
        return ValidationResult(smiles=str(smiles), is_valid_hard=False, hard_failures=["non_string_smiles"])

    syntax_errs = check_opensmiles_syntax(smiles)
    if syntax_errs:
        return ValidationResult(smiles=smiles, is_valid_hard=False, hard_failures=[f"syntax:{e}" for e in syntax_errs])

    # Level A: Explicit sanitize=False parse followed by full sanitization + failure isolation
    mol_raw = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol_raw is None or mol_raw.GetNumAtoms() == 0:
        return ValidationResult(smiles=smiles, is_valid_hard=False, hard_failures=["rdkit_parse_none_or_empty"])

    mol = Chem.Mol(mol_raw)
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        diag = _diagnose_sanitize_failure(smiles)
        return ValidationResult(
            smiles=smiles,
            is_valid_hard=False,
            hard_failures=[f"sanitize_failed:{diag} ({exc})"],
        )

    hard: list[str] = []
    soft: list[str] = []

    # Level A.2: Element allowlist & Kekule round-trip
    bad_elems = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() not in allowed_elements})
    if bad_elems:
        hard.append(f"disallowed_elements:{','.join(bad_elems)}")

    try:
        mol_k = Chem.Mol(mol)
        Chem.Kekulize(mol_k, clearAromaticFlags=True)
        kek_s = Chem.MolToSmiles(mol_k, kekuleSmiles=True)
        if Chem.MolFromSmiles(kek_s) is None:
            hard.append("kekule_roundtrip_failed")
    except Exception as k_exc:
        hard.append(f"kekulize_failed:{k_exc}")

    # Level B: Radicals & bare-carbene protection
    rad_details = []
    for a in mol.GetAtoms():
        nr = int(a.GetNumRadicalElectrons())
        if nr > 0:
            rad_details.append(f"{a.GetSymbol()}@{a.GetIdx()}(fc={a.GetFormalCharge():+d},rad={nr},h={a.GetTotalNumHs()})")
    n_rad = len(rad_details)
    if n_rad > 0:
        msg = f"radical_or_bare_carbene:{','.join(rad_details[:4])}"
        if allow_radicals:
            soft.append(msg)
        else:
            hard.append(msg)

    # Level C: Disconnected fragments / salts + formal charge checks
    frags = Chem.GetMolFrags(mol)
    n_frags = len(frags)
    if n_frags > 1:
        msg_frag = f"disconnected_fragments(n={n_frags})"
        if allow_disconnected:
            soft.append(msg_frag)
        else:
            hard.append(msg_frag)

    fc = int(Chem.GetFormalCharge(mol))
    if fc != 0:
        soft.append(f"nonzero_formal_charge({fc:+d})")

    # Level D: Stereochemistry + tautomer preservation + idempotency
    stereo_info, st_hard, st_soft = _analyze_stereo_and_tautomers(mol, smiles, check_tautomer_stereo=check_tautomer_stereo)
    hard.extend(st_hard)
    soft.extend(st_soft)

    can_iso = stereo_info.get("can_iso") or Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    can_no_st = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)

    # Level E: Standard InChI + Non-standard Fixed-H InChI + Competition IK14
    ik14 = canonical_ik14(mol)
    if not ik14 or ik14 == EMPTY_INCHIKEY14:
        hard.append("empty_or_degenerate_ik14")

    std_inchi = std_ik = fixed_inchi = fixed_ik = ""
    try:
        std_inchi = Chem.MolToInchi(mol) or ""
        std_ik = Chem.MolToInchiKey(mol) or ""
        if not std_ik or std_ik == EMPTY_INCHIKEY_FULL or std_ik.startswith(EMPTY_INCHIKEY14):
            hard.append("empty_or_degenerate_standard_inchi")
        else:
            # Track stereo layers in InChI for auditability
            stereo_info["inchi_has_stereo"] = any(tok in std_inchi for tok in ("/t", "/m", "/b"))
        fixed_inchi = Chem.MolToInchi(mol, options="/FixedH") or ""
        fixed_ik = Chem.InchiToInchiKey(fixed_inchi) if fixed_inchi else ""
        if std_ik and fixed_ik and std_ik[:14] != fixed_ik[:14]:
            soft.append("fixed_h_connectivity_differs_from_standard_inchi")
    except Exception as inc_exc:
        hard.append(f"inchi_generation_error:{inc_exc}")

    formula = rdMolDescriptors.CalcMolFormula(mol)
    exact_mass = float(rdMolDescriptors.CalcExactMolWt(mol))

    # Level F: Selective bounded 3D plausibility via ETKDGv3
    embed_info = None
    if run_3d and not hard:
        embed_info = inspect_3d_etkdg(mol, max_iters=et_max_iters)
        if embed_info.get("hard_3d_fail"):
            causes_s = ",".join(sorted((embed_info.get("failure_causes") or {}).keys()))
            if embed_info.get("severe_clash"):
                hard.append(f"3d_severe_interatomic_clash(min_dist={embed_info.get('min_interatomic_dist')})")
            else:
                hard.append(f"3d_etkdg_impossible_geometry({causes_s})")
        elif embed_info.get("soft_3d_warn"):
            soft.append("3d_etkdg_conformer_warning")

    # Level G: Prediction-context checks (mass ppm, timsTOF drift, adducts, formula)
    ctx_hard, ctx_soft, ctx_info = check_prediction_context(mol, exact_mass, fc, context)
    hard.extend(ctx_hard)
    soft.extend(ctx_soft)

    return ValidationResult(
        smiles=smiles,
        is_valid_hard=(len(hard) == 0),
        hard_failures=hard,
        soft_warnings=soft,
        canonical_smiles=can_iso,
        canonical_smiles_no_stereo=can_no_st,
        ik14_competition=ik14,
        standard_inchi=std_inchi,
        standard_inchikey=std_ik,
        fixed_h_inchi=fixed_inchi,
        fixed_h_inchikey=fixed_ik,
        formula=formula,
        exact_mass=exact_mass,
        n_atoms=int(mol.GetNumAtoms()),
        n_heavy=int(mol.GetNumHeavyAtoms()),
        n_frags=int(n_frags),
        formal_charge=fc,
        n_radicals=n_rad,
        stereo_info=stereo_info,
        embed_3d=embed_info,
        context_info=ctx_info,
    )


class ScientificGuard:
    """Cached, thread/call-reusable validator for CASMI 2026 pipelines."""

    def __init__(
        self,
        *,
        allow_radicals: bool = False,
        allow_disconnected: bool = False,
        allowed_elements: frozenset[str] = DEFAULT_ALLOWED_ELEMENTS,
        et_max_iters: int = 50,
    ) -> None:
        self.allow_radicals = allow_radicals
        self.allow_disconnected = allow_disconnected
        self.allowed_elements = allowed_elements
        self.et_max_iters = et_max_iters
        self._fast_cache: dict[str, ValidationResult] = {}
        self._3d_cache: dict[str, dict[str, Any]] = {}

    def validate(
        self,
        smiles: str,
        *,
        run_3d: bool = False,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate SMILES with caching on intrinsic checks (Levels A–F) + fresh Level G context."""
        s = str(smiles) if smiles is not None else ""
        base = self._fast_cache.get(s)
        if base is None:
            base = validate_smiles(
                s,
                run_3d=False,
                et_max_iters=self.et_max_iters,
                allow_radicals=self.allow_radicals,
                allow_disconnected=self.allow_disconnected,
                allowed_elements=self.allowed_elements,
                context=None,
            )
            self._fast_cache[s] = base

        hard = list(base.hard_failures)
        soft = list(base.soft_warnings)
        embed_info = base.embed_3d

        if run_3d and not base.hard_failures:
            e3 = self._3d_cache.get(base.canonical_smiles or s)
            if e3 is None:
                mol = Chem.MolFromSmiles(base.canonical_smiles or s)
                e3 = inspect_3d_etkdg(mol, max_iters=self.et_max_iters) if mol is not None else {"attempted": True, "hard_3d_fail": True}
                self._3d_cache[base.canonical_smiles or s] = e3
            embed_info = e3
            if e3.get("hard_3d_fail"):
                causes_s = ",".join(sorted((e3.get("failure_causes") or {}).keys()))
                if e3.get("severe_clash"):
                    hard.append(f"3d_severe_interatomic_clash(min_dist={e3.get('min_interatomic_dist')})")
                else:
                    hard.append(f"3d_etkdg_impossible_geometry({causes_s})")
            elif e3.get("soft_3d_warn"):
                soft.append("3d_etkdg_conformer_warning")

        ctx_info: dict[str, Any] = {}
        if context and base.is_valid_hard:
            mol_c = Chem.MolFromSmiles(base.canonical_smiles or s)
            if mol_c is not None:
                c_hard, c_soft, ctx_info = check_prediction_context(mol_c, base.exact_mass, base.formal_charge, context)
                hard.extend(c_hard)
                soft.extend(c_soft)

        return ValidationResult(
            smiles=base.smiles,
            is_valid_hard=(len(hard) == 0),
            hard_failures=hard,
            soft_warnings=soft,
            canonical_smiles=base.canonical_smiles,
            canonical_smiles_no_stereo=base.canonical_smiles_no_stereo,
            ik14_competition=base.ik14_competition,
            standard_inchi=base.standard_inchi,
            standard_inchikey=base.standard_inchikey,
            fixed_h_inchi=base.fixed_h_inchi,
            fixed_h_inchikey=base.fixed_h_inchikey,
            formula=base.formula,
            exact_mass=base.exact_mass,
            n_atoms=base.n_atoms,
            n_heavy=base.n_heavy,
            n_frags=base.n_frags,
            formal_charge=base.formal_charge,
            n_radicals=base.n_radicals,
            stereo_info=dict(base.stereo_info),
            embed_3d=embed_info,
            context_info=ctx_info,
        )

    def is_hard_valid(self, smiles: str) -> bool:
        return self.validate(smiles, run_3d=False).is_valid_hard

    def canonical_ik14(self, smiles: str) -> str:
        res = self.validate(smiles, run_3d=False)
        return res.ik14_competition if res.is_valid_hard else ""


@dataclass
class RetryRecord:
    mol_id: str
    original_rank: int
    smiles: str
    action: str  # REJECT, SOFT_WARN, PROMOTE_RETRY, FALLBACK_FILL
    reasons: list[str]
    source: str = "primary"


class GuardRetryRanker:
    """Bounded retry & fallback manager separating candidate generation from selection."""

    def __init__(self, guard: ScientificGuard | None = None) -> None:
        self.guard = guard or ScientificGuard()
        self.records: list[RetryRecord] = []
        self.stats: Counter[str] = Counter()

    def filter_and_rank(
        self,
        mol_id: str,
        primary_cands: Sequence[dict[str, Any] | str],
        *,
        overflow_cands: Sequence[dict[str, Any] | str] = (),
        fallback_cands: Sequence[str] = (),
        context: dict[str, Any] | None = None,
        target_k: int = 25,
        top_k_3d: int = 5,
        max_retries: int = 40,
    ) -> tuple[list[dict[str, Any]], list[RetryRecord]]:
        """Validate primary -> overflow -> fallback cleanly with bounded 3D retries and IK14 dedup."""
        seen_ik: set[str] = set()
        accepted: list[dict[str, Any]] = []
        local_events: list[RetryRecord] = []
        retries_used = 0
        saw_primary_reject = False

        streams: list[tuple[str, Sequence[Any]]] = [
            ("primary", primary_cands),
            ("overflow", overflow_cands),
            ("fallback", fallback_cands),
        ]

        for src_name, stream in streams:
            for orig_idx, item in enumerate(stream, start=1):
                if len(accepted) >= target_k:
                    break
                if src_name != "primary" and retries_used >= max_retries:
                    # Guarantee minimum 1..target_k valid structures from fallback only if accepted < target_k
                    if src_name != "fallback":
                        break

                if isinstance(item, dict):
                    cand = dict(item)
                    smi = str(cand.get("smiles", ""))
                else:
                    smi = str(item)
                    cand = {"smiles": smi, "score": -100.0 - orig_idx, "src": src_name}

                # First run fast intrinsic check (Levels A-E + G; skip context mass check for global fallback)
                eff_ctx = context if src_name != "fallback" else None
                want_3d = len(accepted) < top_k_3d and src_name != "fallback"
                vr = self.guard.validate(smi, run_3d=want_3d, context=eff_ctx)

                if not vr.is_valid_hard:
                    if src_name == "primary":
                        saw_primary_reject = True
                    retries_used += 1
                    ev = RetryRecord(
                        mol_id=str(mol_id),
                        original_rank=orig_idx,
                        smiles=smi,
                        action="REJECT",
                        reasons=list(vr.hard_failures),
                        source=src_name,
                    )
                    local_events.append(ev)
                    self.stats["rejected_total"] += 1
                    for r_str in vr.hard_failures:
                        self.stats[f"reject:{r_str.split('(')[0].split(':')[0]}"] += 1
                    continue

                if vr.ik14_competition in seen_ik:
                    self.stats["dedup_ik14"] += 1
                    continue

                seen_ik.add(vr.ik14_competition)
                if vr.soft_warnings:
                    self.stats["soft_warnings"] += 1
                    local_events.append(
                        RetryRecord(
                            mol_id=str(mol_id),
                            original_rank=orig_idx,
                            smiles=smi,
                            action="SOFT_WARN",
                            reasons=list(vr.soft_warnings),
                            source=src_name,
                        )
                    )

                if src_name == "overflow" and saw_primary_reject:
                    self.stats["overflow_retry_promoted"] += 1
                    local_events.append(
                        RetryRecord(
                            mol_id=str(mol_id),
                            original_rank=orig_idx,
                            smiles=smi,
                            action="PROMOTE_RETRY",
                            reasons=["replaced_rejected_primary_candidate"],
                            source=src_name,
                        )
                    )
                elif src_name == "fallback" and len(accepted) == 0:
                    self.stats["emergency_fallback_top1"] += 1
                    local_events.append(
                        RetryRecord(
                            mol_id=str(mol_id),
                            original_rank=orig_idx,
                            smiles=smi,
                            action="FALLBACK_FILL",
                            reasons=["no_valid_primary_or_overflow"],
                            source=src_name,
                        )
                    )

                cand["smiles"] = smi
                cand["key"] = vr.ik14_competition
                if not cand.get("formula"):
                    cand["formula"] = vr.formula
                cand["guard_warnings"] = list(vr.soft_warnings)
                accepted.append(cand)

        self.records.extend(local_events)
        return accepted[:target_k], local_events

    def summary(self) -> dict[str, Any]:
        return {
            "stats": dict(self.stats),
            "n_events": len(self.records),
            "sample_rejects": [asdict(r) for r in self.records if r.action == "REJECT"][:25],
            "sample_retries": [asdict(r) for r in self.records if r.action in ("PROMOTE_RETRY", "FALLBACK_FILL")][:25],
        }


def audit_submission_records(
    rows: Iterable[tuple[str, str]],
    *,
    sample_ids: Sequence[str] | None = None,
    context_by_mid: dict[str, dict[str, Any]] | None = None,
    top_k_3d: int = 3,
    guard: ScientificGuard | None = None,
) -> dict[str, Any]:
    """Comprehensive audit over (molecule_id, semicolon_smiles) rows."""
    g = guard or ScientificGuard()
    row_list = list(rows)
    report: dict[str, Any] = {
        "n_rows": len(row_list),
        "sample_alignment_ok": None,
        "empty_or_bad_len_rows": 0,
        "duplicate_ik14_rows": 0,
        "hard_failures": 0,
        "soft_warnings": 0,
        "radical_preds": 0,
        "disconnected_preds": 0,
        "etkdg_3d_checked": 0,
        "etkdg_3d_hard_failures": 0,
        "hard_failure_reasons": Counter(),
        "soft_warning_reasons": Counter(),
        "examples": [],
    }
    if sample_ids is not None:
        report["sample_alignment_ok"] = [m for m, _ in row_list] == list(sample_ids)

    for mid, raw_s in row_list:
        parts = [p for p in str(raw_s).split(";")] if raw_s else []
        if not (1 <= len(parts) <= 25) or any(not p for p in parts):
            report["empty_or_bad_len_rows"] += 1
        ctx = (context_by_mid or {}).get(str(mid))
        seen_ik: set[str] = set()
        dup_here = False
        for rank, smi in enumerate(parts, start=1):
            run_3d = rank <= top_k_3d
            vr = g.validate(smi, run_3d=run_3d, context=ctx)
            if run_3d and vr.embed_3d and vr.embed_3d.get("attempted"):
                report["etkdg_3d_checked"] += 1
                if vr.embed_3d.get("hard_3d_fail"):
                    report["etkdg_3d_hard_failures"] += 1
            if not vr.is_valid_hard:
                report["hard_failures"] += 1
                for hf in vr.hard_failures:
                    tag = hf.split("(")[0].split(":")[0]
                    report["hard_failure_reasons"][tag] += 1
                    if "radical" in tag:
                        report["radical_preds"] += 1
                    if "disconnected" in tag:
                        report["disconnected_preds"] += 1
                if len(report["examples"]) < 20:
                    report["examples"].append({"mid": mid, "rank": rank, "smiles": smi, "hard": vr.hard_failures, "soft": vr.soft_warnings})
            if vr.soft_warnings:
                report["soft_warnings"] += len(vr.soft_warnings)
                for sw in vr.soft_warnings:
                    report["soft_warning_reasons"][sw.split("(")[0]] += 1
            if not vr.ik14_competition or vr.ik14_competition in seen_ik:
                dup_here = True
            seen_ik.add(vr.ik14_competition)
        if dup_here:
            report["duplicate_ik14_rows"] += 1

    report["hard_failure_reasons"] = dict(report["hard_failure_reasons"])
    report["soft_warning_reasons"] = dict(report["soft_warning_reasons"])
    return report
