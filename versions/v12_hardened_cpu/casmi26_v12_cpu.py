# %% [markdown]
# # Enveda CASMI 2026 — v12 Full-Capacity Hardened CPU Pipeline
# Complete multi-engine CPU-saturated architecture (`OMP`/`MKL`/`OPENBLAS`/`NUMBA`/`PyTorch` threading) combining every verified public & physical breakthrough with stage-wise atomic `submission.csv` checkpoints:
# 1. **Pinned `RDKit 2026.03.3`** tautomer-canonical `InChIKey14` matching the competition judge + schema-safe Parquet inspection.
# 2. **Stage 1 (`Engine 1 V1FE`)**: `casmi26-v4b-models` (`fpnet_full1.pt` + `fe_A/B/D` + `derivation` + `analog_struct` + `frag2` + `fragnet` + `ranker_v4b.pkl`) + `+751` NIST-clean `external_reference_spectra` + `POOLPOP_MU=0.15` prior.
# 3. **Stage 2 (`Engine 2 BIO + AFIX`)**: `COCONUT + ChEBI/LMSD + PubChemLite CC0` (`~1.1M` structures) + `casmi26-fp-models-v2` + `MetFrag-lite` + 12-GBM HistGradientBoosting blend.
# 4. **Stage 3 (`PubChem 105.9M` Channel)**: `fpnet_0 + fpnet_1 + fold-safe fpnet_fold0` across `105.9M` PubChem (+ `delta/growth` union) with calibrated `pop + src + np + lotus + synonyms` prior.
# 5. **Stage 4 (`GLACIER [M+H]+ + N1A_MCE` + `ICEBERG`)**: Subprocess isolation using exact pinned `RDKit 2025.3.6 cp313` wheel (with `--any-rdkit` fallback), prioritized `lib_max` ascending + `Gated PubChem Promotion` (`S > 6, pop >= 5`) + Two-Engine Fusion (`alpha=0.6`).
# 6. **Stage 5 (Vectorized External Spectral Overlay)**: Fast `MassBank + GNPS Full` high-confidence `cos >= 0.86` confirmation.
# 7. **Stage 6 (Quad Neural `V2` Leader-Safe Consensus)**: `spec_v1 + x1full + scorer-v2 + casmi26-spec2mol` + true two-pass `leader_safe_order` (`w_top=0.25, w_mid=0.50`) + `outsiders` tail rescue.
# 8. **Stage 7 (`Parallax Physical Frag Rescore` + `FRNet` Ranks 4–25)**: Numba `frag_rescore` (`w2=0.6, tol=0.005, linear`) multi-energy voting overlay + `FRNet` tail refinement.
# 9. **Stage 8 (`N-1c` Ranks 2–25 + `47.7M VT0` + `UNIQ 1.1` + Cleanup)**.

# %%
import os
import sys
import time

SESSION_T0 = time.time()
N_CPU = max(1, os.cpu_count() or 4)
HARD_LIMIT_S = 8.15 * 3600.0  # Safe margin below Kaggle's 9h ceiling

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_k] = str(N_CPU)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONHASHSEED"] = "0"

import gc
import glob
import hashlib
import importlib.util
import json
import math
import pickle
import re
import shutil
import subprocess
import tempfile
import traceback
import types
from collections import defaultdict
from pathlib import Path

# Install exact offline RDKit 2026.3.3 wheel matching runtime Python
_py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
_whls = sorted(glob.glob(f"/kaggle/input/**/rdkit*2026*3*3*{_py_tag}*.whl", recursive=True))
if not _whls:
    _whls = sorted(glob.glob(f"/kaggle/input/**/rdkit*{_py_tag}*.whl", recursive=True))
if not _whls:
    _whls = sorted(glob.glob(f"{Path.home() / '.cache/kagglehub'}/**/rdkit*2026*3*3*{_py_tag}*.whl", recursive=True))
if not _whls:
    _whls = sorted(glob.glob(f"./wheels/rdkit*{_py_tag}*.whl"))
# Never accidentally install a 2025.3.6 wheel into the main environment
_whls = [w for w in _whls if "2025.3.6" not in Path(w).name]
if _whls:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _whls[0]])
    print(f"[Init] Installed offline RDKit wheel: {Path(_whls[0]).name}")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy import sparse
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(N_CPU)
try:
    torch.set_num_interop_threads(max(1, min(4, N_CPU // 2)))
except Exception:
    pass

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Init] Device={DEVICE} | CPU_THREADS={N_CPU} | PyTorch={torch.__version__} | RDKit={__import__('rdkit').__version__}")


def elapsed_s() -> float:
    return time.time() - SESSION_T0


def time_left_s() -> float:
    return max(0.0, HARD_LIMIT_S - elapsed_s())


# %%
# Dynamic asset discovery, Hardened I/O & Official Canonical Helpers
SEARCH_ROOTS = ("/kaggle/input", str(Path.home() / ".cache/kagglehub"), "./data", "./checkpoints", ".")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./working")
WORK.mkdir(parents=True, exist_ok=True)
TMP_CACHE = WORK / "_cache"
TMP_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(TMP_CACHE / "numba_cache")
(TMP_CACHE / "numba_cache").mkdir(parents=True, exist_ok=True)
SUB_PATH = WORK / "submission.csv"


def find_file(pattern: str, roots=SEARCH_ROOTS) -> Path | None:
    hits = []
    for root in roots:
        if not Path(root).exists():
            continue
        hits.extend(glob.glob(f"{root}/**/{pattern}", recursive=True))
    if not hits:
        return None
    hits.sort(key=lambda x: (len(x), x))
    return Path(hits[0])


def find_files(pattern: str, roots=SEARCH_ROOTS) -> list[Path]:
    out, seen = [], set()
    for root in roots:
        if not Path(root).exists():
            continue
        for h in sorted(glob.glob(f"{root}/**/{pattern}", recursive=True), key=lambda x: (len(x), x)):
            rp = str(Path(h).resolve())
            if rp not in seen:
                seen.add(rp)
                out.append(Path(h))
    return out


def _arrow_col_names(p: Path) -> set[str]:
    try:
        return set(pq.read_schema(p).names)
    except Exception:
        pf_tmp = pq.ParquetFile(p)
        if hasattr(pf_tmp, "schema_arrow"):
            return set(pf_tmp.schema_arrow.names)
        return set(pf_tmp.schema.to_arrow_schema().names)


def _has_ms2_schema(p: Path) -> bool:
    try:
        cols = _arrow_col_names(p)
        return "ms2_mzs" in cols
    except Exception:
        return False


_EXPLICIT_COMP = [
    Path("/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra"),
    Path("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra"),
    Path("/kaggle/input/enveda-casmi26-molecule-id-mass-spectra"),
    Path("./data/competition"),
]
_GLOB_COMP = [p.parent for p in find_files("test.parquet")]
COMP_CANDS = [
    p for p in (_EXPLICIT_COMP + _GLOB_COMP)
    if (p / "test.parquet").is_file()
    and (p / "sample_submission.csv").is_file()
    and (p / "train.parquet").is_file()
    and _has_ms2_schema(p / "train.parquet")
]
if not COMP_CANDS:
    _tp = next((p for p in _EXPLICIT_COMP if (p / "test.parquet").is_file()), None) or find_file("test.parquet")
    assert _tp is not None, "test.parquet not found!"
    COMP_DIR = _tp if _tp.is_dir() else _tp.parent
    TEST_PATH = COMP_DIR / "test.parquet"
    SAMPLE_SUB_PATH = COMP_DIR / "sample_submission.csv"
    _trains = [p for p in find_files("train.parquet") if _has_ms2_schema(p)]
    assert _trains, "No train.parquet containing ms2_mzs found!"
    TRAIN_PATH = _trains[0]
else:
    COMP_DIR = COMP_CANDS[0]
    TEST_PATH = COMP_DIR / "test.parquet"
    TRAIN_PATH = COMP_DIR / "train.parquet"
    SAMPLE_SUB_PATH = COMP_DIR / "sample_submission.csv"

SAMPLE_SUB = pd.read_csv(SAMPLE_SUB_PATH, dtype=str)
SAMPLE_IDS = [str(m) for m in SAMPLE_SUB["molecule_id"].tolist()]
_spec_ids = pd.read_parquet(TEST_PATH, columns=["spectrum_id"])["spectrum_id"].astype(str)
TEST_SIG = hashlib.md5(",".join(sorted(_spec_ids)).encode()).hexdigest()
VISIBLE_TEST_MD5 = "654e030e4173780e945252b4a5adf70b"
IS_RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or (TEST_SIG != VISIBLE_TEST_MD5)

# Optional smoke cap ONLY when explicitly requested (e.g. Colab validation)
_TEST_LIMIT = int(os.environ.get("CASMI_TEST_LIMIT", "0"))
if _TEST_LIMIT > 0 and not IS_RERUN:
    _smoke_dir = TMP_CACHE / "smoke_comp"
    _smoke_dir.mkdir(parents=True, exist_ok=True)
    _full_te = pd.read_parquet(TEST_PATH)
    _keep_mids = SAMPLE_IDS[:_TEST_LIMIT]
    _full_te[_full_te["molecule_id"].astype(str).isin(set(_keep_mids))].to_parquet(_smoke_dir / "test.parquet", index=False)
    _smoke_sample = SAMPLE_SUB[SAMPLE_SUB["molecule_id"].astype(str).isin(set(_keep_mids))].copy()
    _smoke_sample.to_csv(_smoke_dir / "sample_submission.csv", index=False)
    for _fn, _src_p in [("train.parquet", TRAIN_PATH)]:
        _dst_p = _smoke_dir / _fn
        if not _dst_p.exists():
            os.symlink(_src_p.resolve(), _dst_p)
    TEST_PATH = _smoke_dir / "test.parquet"
    ACTIVE_IDS = [str(m) for m in _smoke_sample["molecule_id"].tolist()]
    print(f"[Smoke] CASMI_TEST_LIMIT={_TEST_LIMIT}: active_mols={len(ACTIVE_IDS)} / sample_sub={len(SAMPLE_IDS)}")
else:
    ACTIVE_IDS = SAMPLE_IDS

print(f"[Paths] COMP_DIR={COMP_DIR} | IS_RERUN={IS_RERUN} | n_test_mols={len(ACTIVE_IDS)} | sig={TEST_SIG}")

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(1000)
_TAUT_ENUM.SetMaxTransforms(1000)
_IK14_CACHE: dict[str, str] = {}
_FORMULA_CACHE: dict[str, str] = {}
_VALID_SMILES_CACHE: dict[str, bool] = {}


def is_scientifically_valid_smiles(smiles: str) -> bool:
    """Enforce OpenSMILES syntax, RDKit sanitization, single-component (no '.' salts), and zero radical/carbene artifacts."""
    if not isinstance(smiles, str) or not smiles:
        return False
    if smiles in _VALID_SMILES_CACHE:
        return _VALID_SMILES_CACHE[smiles]
    ok = False
    try:
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) > 126 for ch in smiles):
            raise ValueError("whitespace_or_non_ascii")
        if "." in smiles or "()" in smiles or any(ch in "!&,;~" for ch in smiles):
            raise ValueError("salt_empty_branch_or_smarts")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError("rdkit_parse_failed")
        if len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError("disconnected_fragments")
        if any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
            raise ValueError("radical_or_carbene_atom")
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        if Chem.MolFromSmiles(can_smi) is None:
            raise ValueError("canonical_roundtrip_failed")
        ok = True
    except Exception:
        ok = False
    _VALID_SMILES_CACHE[smiles] = ok
    return ok


def canonical_ik14(smiles: str) -> str:
    if smiles in _IK14_CACHE:
        return _IK14_CACHE[smiles]
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            _IK14_CACHE[smiles] = ""
            return ""
        Chem.RemoveStereochemistry(mol)
        mol = _TAUT_ENUM.Canonicalize(mol)
        ik = Chem.MolToInchiKey(mol)[:14] if mol is not None else ""
    except Exception:
        ik = ""
    _IK14_CACHE[smiles] = ik
    return ik


def smiles_formula(smiles: str) -> str:
    if smiles in _FORMULA_CACHE:
        return _FORMULA_CACHE[smiles]
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        f = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
    except Exception:
        f = ""
    _FORMULA_CACHE[smiles] = f
    return f


FALLBACK_SMIS = [
    "O=C(O)c1ccccc1O",
    "COc1cc(C=O)ccc1O",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
]


def dedup_top25(smis: list[str], extra_fallback: list[str] = ()) -> list[str]:
    seen, out = set(), []
    for s in list(smis) + list(extra_fallback) + FALLBACK_SMIS:
        if not s or not isinstance(s, str):
            continue
        if not is_scientifically_valid_smiles(s):
            continue
        ik = canonical_ik14(s)
        if not ik or ik in seen:
            continue
        seen.add(ik)
        out.append(s)
        if len(out) == 25:
            break
    if not out:
        out = ["CCO"]
    return out


def atomic_write_submission(preds: dict[str, list[str]], stage_tag: str, extra_fallback: list[str] = ()) -> None:
    rows = []
    for mid in SAMPLE_IDS:
        smis = dedup_top25(preds.get(mid, []), extra_fallback=extra_fallback)
        rows.append((mid, ";".join(smis[:25])))
    df_out = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    assert len(df_out) == len(SAMPLE_IDS)
    assert df_out["molecule_id"].tolist() == SAMPLE_IDS
    assert df_out["smiles"].notna().all()
    tmp_p = WORK / f".sub_{stage_tag}.tmp.csv"
    df_out.to_csv(tmp_p, index=False)
    os.replace(tmp_p, SUB_PATH)
    print(f"[Checkpoint:{stage_tag}] Atomic submission saved ({len(df_out)} rows) | elapsed={elapsed_s():.1f}s", flush=True)


# Adduct mass math (timsTOF calibration helper)
_AM = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163, S=31.97207100, Cl=34.96885268, Na=22.9897692809, K=38.96370668)
_EM = 0.00054857990
_PR = _AM["H"] - _EM
_H2O = 2 * _AM["H"] + _AM["O"]
_NH4 = _AM["N"] + 4 * _AM["H"]
_FA = _AM["C"] + 2 * _AM["H"] + 2 * _AM["O"]
_AC = 2 * _AM["C"] + 4 * _AM["H"] + 2 * _AM["O"]
ADDUCT_MAP = {
    "[M+H]+": (1, 1, _PR, 1), "[M+NH4]+": (1, 1, _NH4 - _EM, 1), "[M+Na]+": (1, 1, _AM["Na"] - _EM, 1),
    "[M+K]+": (1, 1, _AM["K"] - _EM, 1), "[M-H2O+H]+": (1, 1, _PR - _H2O, 1), "[M-2H2O+H]+": (1, 1, _PR - 2 * _H2O, 1),
    "[M+2H]2+": (1, 2, 2 * _PR, 1), "[M]+": (1, 1, -_EM, 1), "[M-H2O]+": (1, 1, -_EM - _H2O, 1),
    "[M+CH3OH+H]+": (1, 1, _PR + _AM["C"] + 4 * _AM["H"] + _AM["O"], 1),
    "[M+CH3CN+H]+": (1, 1, _PR + 2 * _AM["C"] + 3 * _AM["H"] + _AM["N"], 1),
    "[M-H]-": (1, 1, -_PR, -1), "[M-H2O-H]-": (1, 1, -_PR - _H2O, -1),
    "[M+CH2O2-H]-": (1, 1, _FA - _PR, -1), "[M+FA-H]-": (1, 1, _FA - _PR, -1),
    "[M+C2H4O2-H]-": (1, 1, _AC - _PR, -1), "[M+Cl]-": (1, 1, _AM["Cl"] + _EM, -1), "[M]-": (1, 1, _EM, -1),
    "[M-2H]-": (1, 2, -2 * _PR, -1), "[M-2H]2-": (1, 2, -2 * _PR, -1),
    "[M+Na-2H]-": (1, 1, _AM["Na"] - 2 * _PR, -1),
    "[2M+H]+": (2, 1, _PR, 1), "[2M+Na]+": (2, 1, _AM["Na"] - _EM, 1), "[2M+NH4]+": (2, 1, _NH4 - _EM, 1),
    "[2M+K]+": (2, 1, _AM["K"] - _EM, 1), "[2M-H]-": (2, 1, -_PR, -1), "[2M+CH2O2-H]-": (2, 1, _FA - _PR, -1),
    "[2M+C2H4O2-H]-": (2, 1, _AC - _PR, -1), "[2M+Na-2H]-": (2, 1, _AM["Na"] - 2 * _PR, -1),
    "[3M+H]+": (3, 1, _PR, 1), "[3M-H]-": (3, 1, -_PR, -1),
}


def compute_neutral_mass(pmz: float, adduct: str, ppm_cal: float = 0.0) -> tuple[float, int]:
    pmz_c = float(pmz) * (1.0 + ppm_cal * 1e-6)
    n_m, z, d, pol = ADDUCT_MAP.get(str(adduct), (1, 1, -_PR if str(adduct).endswith("-") else _PR, -1 if str(adduct).endswith("-") else 1))
    return (pmz_c * z - d) / n_m, pol


def vec_neutral_mass(pmzs: np.ndarray, adds: list[str]) -> tuple[np.ndarray, np.ndarray]:
    pmz = np.asarray(pmzs, dtype=np.float64)
    nm = np.empty(len(pmz), dtype=np.float64)
    pol = np.ones(len(pmz), dtype=np.int8)
    ad_arr = np.asarray(adds, dtype=object)
    handled = np.zeros(len(pmz), dtype=bool)
    for a, (n_m, z, d, p) in ADDUCT_MAP.items():
        m = ad_arr == a
        if m.any():
            nm[m] = (pmz[m] * z - d) / n_m
            pol[m] = p
            handled |= m
    if not handled.all():
        rem = ~handled
        is_neg = np.array([str(x).endswith("-") for x in ad_arr[rem]], dtype=bool)
        d = np.where(is_neg, -_PR, _PR)
        nm[rem] = pmz[rem] - d
        pol[rem] = np.where(is_neg, -1, 1)
    return nm, pol


def extract_ce_mean(v) -> float:
    if v is None:
        return 25.0
    try:
        arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
        arr = arr[np.isfinite(arr)]
        return float(arr.mean()) if arr.size else 25.0
    except Exception:
        return 25.0


def ce_count(v) -> int:
    if v is None:
        return 1
    try:
        arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
        arr = arr[np.isfinite(arr)]
        return max(1, int(arr.size))
    except Exception:
        return 1


test_df = pd.read_parquet(TEST_PATH)
test_df["molecule_id"] = test_df["molecule_id"].astype(str)
STATE: dict[str, list[dict]] = {}
LIB_MAX: dict[str, float] = {}
TARGET_MASS: dict[str, float] = {}
BASE_TAIL: dict[str, list[str]] = {}
FUSION_OVERFLOW: dict[str, list[str]] = {}
ENG_LISTS: dict[str, dict] = {}
PC_LISTS: dict[str, dict] = {}
ICE_SCORES: dict[str, dict] = {}
GL_SCORES: dict[str, dict] = {}
PC_PROMOTED: set[str] = set()
NP_FALLBACK_SMIS: list[str] = []

# Immediate fallback seed from train.parquet frequencies
try:
    _tr_sub = pd.read_parquet(TRAIN_PATH, columns=["normalized_smiles", "inchikey14"]).dropna()
    _top_tr = _tr_sub.groupby("inchikey14")["normalized_smiles"].agg(["first", "count"]).sort_values("count", ascending=False)
    NP_FALLBACK_SMIS = _top_tr["first"].head(40).tolist()
    del _tr_sub, _top_tr
except Exception:
    pass

for _mid in SAMPLE_IDS:
    STATE[_mid] = [{"smiles": s, "key": canonical_ik14(s), "formula": smiles_formula(s), "score": -float(i)} for i, s in enumerate((NP_FALLBACK_SMIS or FALLBACK_SMIS)[:25])]
    LIB_MAX[_mid] = 0.0

atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "00_init")

# %% [markdown]
# ## Stage 1: Engine 1 (`V1FE` `casmi26-v4b-models` + `fpnet_full1` + `external_reference_spectra` + `POOL_POP`)

# %%
try:
    v4_man_p = find_file("casmi26-v4b-models/**/MANIFEST.json")
    v4_eng_p = find_file("casmi26-v4b-models/**/casmi/engine.py")
    pool_meta_p = find_file("casmi26-v2-pool/**/pool_meta.parquet") or find_file("pool_meta.parquet")
    v3_eng_p = find_file("casmi26-v3-models/**/casmi/engine.py") or find_file("casmi/engine.py")
    assert pool_meta_p is not None, "pool_meta.parquet not found"
    POOL_DIR = pool_meta_p.parent
    eng_work = TMP_CACHE / "engine_work"
    eng_work.mkdir(parents=True, exist_ok=True)
    for fn in ("pool_meta.parquet", "pool_fp.npy", "pool_frag_off.npy", "pool_frag_mass.npy", "fp_bits.npy", "train_structs.parquet", "train_fp_sel.npy"):
        src = POOL_DIR / fn
        dst = eng_work / fn
        if src.exists() and not dst.exists():
            os.symlink(src.resolve(), dst)

    use_v1fe = (v4_man_p is not None) and (v4_eng_p is not None)
    if use_v1fe:
        V4MOD = v4_man_p.parent
        V4CODE_ORIG = v4_eng_p.parent.parent
        # Apply v43 deterministic adduct tie-break patch in TMP_CACHE
        V4CODE_WORK = TMP_CACHE / "v43_v4code"
        if V4CODE_WORK.exists():
            shutil.rmtree(V4CODE_WORK)
        shutil.copytree(V4CODE_ORIG, V4CODE_WORK)
        _eng_file = V4CODE_WORK / "casmi" / "engine.py"
        _eng_txt = _eng_file.read_text(encoding="utf-8")
        if "ad = max(set(adducts), key=adducts.count)" in _eng_txt:
            _eng_file.write_text(_eng_txt.replace("ad = max(set(adducts), key=adducts.count)", "ad = max(adducts, key=adducts.count)", 1), encoding="utf-8")
        sys.path.insert(0, str(V4CODE_WORK))
        if (V4CODE_WORK / "fe_v4").is_dir():
            sys.path.insert(1, str(V4CODE_WORK / "fe_v4"))
    else:
        assert v3_eng_p is not None, "Neither casmi26-v4b-models nor casmi26-v3-models found"
        sys.path.insert(0, str(v3_eng_p.parent.parent))

    from casmi import build as casmi_build
    from casmi import chem as casmi_chem
    from casmi import engine as casmi_engine
    from casmi import fpnet as casmi_fpnet
    from casmi import library as casmi_library
    from casmi import pool as casmi_pool

    if not (eng_work / "spec_meta.parquet").is_file():
        t_b = time.time()
        casmi_build.build_spec_cache(str(TRAIN_PATH), str(eng_work))
        print(f"[Stage1] Built spec_cache in {time.time() - t_b:.1f}s")

    # External reference cache (+751 NIST-clean linked spectra from Knowledge Table)
    lib_dir_use = str(eng_work)
    ext_delta_p = find_file("external_delta.parquet")
    if use_v1fe and ext_delta_p is not None:
        try:
            ext_src = ext_delta_p.parent
            links = pq.read_table(ext_src / "external_scorer_sid_links.parquet").to_pylist()
            k2link = {r["scorer_key"]: r for r in links}
            quality = pq.read_table(ext_src / "external_record_quality.parquet").to_pylist()
            pf_ext = pq.ParquetFile(ext_src / "external_delta.parquet")
            off = np.load(eng_work / "spec_off.npy", mmap_mode="r")
            mz = np.load(eng_work / "spec_mz.npy", mmap_mode="r")
            it = np.load(eng_work / "spec_it.npy", mmap_mode="r")
            meta_pf = pq.ParquetFile(eng_work / "spec_meta.parquet")
            n_base = meta_pf.metadata.num_rows
            from casmi.build import LIB_IX, instr_family
            from casmi.spectra import clean_peaks
            sources_map = {"MassBank": "massbank", "MoNA": "mona", "GNPS": "gnps", "MSnLib": "pluskal_ms2"}
            extra_meta, extra_mz, extra_it = [], [], []
            row_i = 0
            for batch in pf_ext.iter_batches(batch_size=128):
                for r in batch.to_pylist():
                    q_row = quality[row_i]
                    row_i += 1
                    link = k2link.get(r["scorer_key"])
                    if not link or link["sid"] is None or not r["in_train_structure"] or q_row["mass_check_status"] != "within_diagnostic_threshold":
                        continue
                    mode_v = 1 if r["ionization_mode"] == "positive" else -1
                    if casmi_chem.ADDUCTS.get(r["adduct"], (0, 0, 0, 0))[3] != mode_v:
                        continue
                    x, y = clean_peaks(np.asarray(r["ms2_mzs"], np.float64), np.asarray(r["ms2_normalized_intensities"], np.float64), float(r["precursor_mz"]), 0.001, 512, 2.0)
                    if not len(x):
                        continue
                    ce = r["collision_energy_ev"]
                    known_ce = ce is not None and np.isfinite(ce) and r["collision_energy_units"] == "eV"
                    ce_v = float(ce) if known_ce else None
                    extra_meta.append(dict(
                        adduct=r["adduct"], precursor_mz=float(r["precursor_mz"]), precursor_error_ppm=None,
                        collision_energy_orig_units=r["collision_energy_units"], base_peak_intensity=None,
                        num_peaks=len(r["ms2_mzs"]), ce_mean=ce_v, ce_min=ce_v, ce_max=ce_v,
                        ce_n=1 if known_ce else 0, sid=int(link["sid"]), lib=LIB_IX[sources_map[r["source"]]],
                        instr=instr_family(r["instrument_type"]), adduct_ix=casmi_chem.adduct_index(r["adduct"]),
                        mode=mode_v, nm=float(casmi_chem.neutral_mass([float(r["precursor_mz"])], [r["adduct"]])[0]), n_clean=len(x)
                    ))
                    extra_mz.append(x)
                    extra_it.append(y)
            if extra_meta:
                import pyarrow as pa
                ext_dir = TMP_CACHE / "external_ref_lib"
                ext_dir.mkdir(parents=True, exist_ok=True)
                os.symlink((eng_work / "train_structs.parquet").resolve(), ext_dir / "train_structs.parquet")
                counts = np.array([len(x) for x in extra_mz], np.int64)
                eo = np.r_[0, np.cumsum(counts)]
                for nm_f, orig_arr, adds in [("spec_mz.npy", mz, extra_mz), ("spec_it.npy", it, extra_it)]:
                    out_mm = np.lib.format.open_memmap(ext_dir / nm_f, mode="w+", dtype=np.float32, shape=(len(orig_arr) + int(eo[-1]),))
                    for st in range(0, len(orig_arr), 1 << 20):
                        en = min(len(orig_arr), st + (1 << 20))
                        out_mm[st:en] = orig_arr[st:en]
                    for j, vals in enumerate(adds):
                        out_mm[len(orig_arr) + eo[j]:len(orig_arr) + eo[j + 1]] = vals
                    out_mm.flush()
                    del out_mm
                out_off = np.lib.format.open_memmap(ext_dir / "spec_off.npy", mode="w+", dtype=np.int64, shape=(n_base + len(extra_meta) + 1,))
                for st in range(0, len(off), 1 << 20):
                    en = min(len(off), st + (1 << 20))
                    out_off[st:en] = off[st:en]
                out_off[n_base + 1:] = eo[1:] + off[-1]
                out_off.flush()
                del out_off
                with pq.ParquetWriter(ext_dir / "spec_meta.parquet", meta_pf.schema_arrow) as writer:
                    for b in meta_pf.iter_batches(batch_size=65536):
                        writer.write_batch(b)
                    writer.write_table(pa.Table.from_pylist(extra_meta, schema=meta_pf.schema_arrow))
                lib_dir_use = str(ext_dir)
                print(f"[Stage1] Extended Library with +{len(extra_meta)} external reference spectra cleanly.")
        except Exception as ext_exc:
            print(f"[Warn] External ref extension skipped: {ext_exc!r}")

    LIB_OBJ = casmi_library.Library(lib_dir_use)
    POOL_OBJ = casmi_pool.Pool(str(eng_work))
    TRAIN_FP = np.load(eng_work / "train_fp_sel.npy", mmap_mode="r")

    # Select calibrated FPNet checkpoint for Engine 1
    full1_pt = find_file("casmi26-fpnet-full1/**/fpnet_full1.pt") or find_file("fpnet_full1.pt")
    fp0_pt = find_file("casmi26-v4b-models/**/fpnet_0.pt") or find_file("fpnet_0.pt")
    if use_v1fe:
        eng_ckpts = [str(full1_pt)] if full1_pt is not None else [str(fp0_pt)]
    else:
        seen_names, eng_ckpts = set(), []
        for pat in ("fpnet_full1.pt", "fpnet_0.pt", "fpnet_1.pt", "fpnet_fold*.pt"):
            for p in find_files(pat):
                if p.name in seen_names:
                    continue
                try:
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    if isinstance(ck, dict) and ck.get("nbits") == POOL_OBJ.nbits and "model" in ck:
                        seen_names.add(p.name)
                        eng_ckpts.append(str(p))
                except Exception:
                    pass
        eng_ckpts = eng_ckpts[:5]

    print(f"[Stage1] Engine 1 FPNet bank on {DEVICE}: {[Path(c).name for c in eng_ckpts]}")
    bank = casmi_fpnet.ModelBank(eng_ckpts, device=DEVICE)
    ENGINE_OBJ = casmi_engine.Engine(LIB_OBJ, POOL_OBJ, TRAIN_FP, casmi_engine.EngineCfg(generate=True), bank)

    import lightgbm as lgb
    if use_v1fe:
        import v1engine
        MAN = json.loads(v4_man_p.read_text())
        V1FE_OBJ = v1engine.V1FE(ENGINE_OBJ, [str(V4MOD / m["file"]) for m in MAN["fe_models"]], MAN["families"], device=DEVICE)
        if "derivation" in MAN["families"] and hasattr(V1FE_OBJ.mods["derivation"], "self_test"):
            n_bad = V1FE_OBJ.mods["derivation"].self_test()
            print(f"[Stage1] V1FE derivation parity check mismatches={n_bad} (RDKit {__import__('rdkit').__version__})")
        RK_PKL = pickle.load(open(V4MOD / MAN["ranker"]["file"], "rb"))
        RK_FEATS = list(RK_PKL["features"])
        RK_B = [lgb.Booster(model_str=s) for s in RK_PKL["boosters"]]
        print(f"[Stage1] Loaded V1FE + ranker_v4b ({len(RK_FEATS)} features, {len(RK_B)} boosters)")
    else:
        from casmi import ranker as casmi_ranker
        rk_p = find_file("ranker_0.pkl")
        RANKER_OBJ = casmi_ranker.RankerBag(str(rk_p))
        print(f"[Stage1] Loaded fallback RankerBag ({len(RANKER_OBJ.features)} features)")

    # Pool Popularity Prior (mu=0.15)
    POOL_POP = None
    pool_lsid_p = find_file("pool_lsid.npy")
    pool_lpmid_p = find_file("pool_lpmid.npy")
    if pool_lsid_p and pool_lpmid_p:
        _pp = np.load(pool_lsid_p).astype(np.float64) + np.load(pool_lpmid_p).astype(np.float64)
        if len(_pp) == len(POOL_OBJ.key):
            POOL_POP = _pp
            print(f"[Stage1] Loaded POOL_POP ({len(POOL_POP):,} rows, mu=0.15)")

    # Run Engine 1 across test molecules
    t_eng = time.time()
    test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
    for mi, mid in enumerate(ACTIVE_IDS):
        if time_left_s() < 4200.0:
            print(f"[Stage1] Budget guard stopped Engine 1 at {mi}/{len(ACTIVE_IDS)}.")
            break
        if mi > 0 and mi % 50 == 0:
            print(f"[Stage1] Engine 1 scored {mi}/{len(ACTIVE_IDS)} | elapsed={time.time() - t_eng:.1f}s", flush=True)
        grp = test_groups.get(mid)
        if grp is None or len(grp) == 0:
            continue
        specs, masses = [], []
        for r in grp.itertuples(index=False):
            nm, pol = compute_neutral_mass(r.precursor_mz, r.adduct, ppm_cal=0.0)
            if np.isfinite(nm):
                masses.append(nm)
            specs.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=int(pol),
                adduct=str(r.adduct),
                prec=float(r.precursor_mz),
                ce=extract_ce_mean(getattr(r, "collision_energy_ev", None)),
                ce_n=ce_count(getattr(r, "collision_energy_ev", None)),
            ))
        if not masses:
            continue
        target = float(np.median(masses))
        TARGET_MASS[mid] = target
        try:
            if use_v1fe:
                C, X, F, names, info = V1FE_OBJ.run(specs, target)
                LIB_MAX[mid] = float(info.get("lib_max", 0.0))
                if len(C.pid) > 0:
                    all_names = list(casmi_engine.FEATURES) + list(names)
                    pos_m = {n: i for i, n in enumerate(all_names)}
                    mat = np.concatenate([X, F], axis=1)
                    X_in = np.ascontiguousarray(mat[:, [pos_m[f] for f in RK_FEATS]], dtype=np.float32)
                    scores = np.mean([b.predict(X_in, num_threads=N_CPU) for b in RK_B], axis=0)
            else:
                C, X, info = ENGINE_OBJ.run(specs, target)
                LIB_MAX[mid] = float(info.get("lib_max", 0.0))
                if len(C.smiles) > 0:
                    X_df = pd.DataFrame(X, columns=casmi_engine.FEATURES)
                    X_in = X_df[RANKER_OBJ.features].to_numpy(np.float32)
                    scores = np.mean([b.predict(X_in, num_threads=N_CPU) for b in RANKER_OBJ.boosters], axis=0)
                else:
                    scores = np.zeros(0)

            if len(scores) > 0:
                ord_i = np.argsort(-scores, kind="stable")[:60]
                seen_k, cands, pids_ = set(), [], []
                for idx_c in ord_i:
                    smi = str(C.smiles[idx_c])
                    ck = str(C.key[idx_c]) if C.key[idx_c] else canonical_ik14(smi)
                    if ck and ck not in seen_k:
                        seen_k.add(ck)
                        cands.append({
                            "smiles": smi,
                            "key": ck,
                            "formula": str(C.formula[idx_c]) or smiles_formula(smi),
                            "score": float(scores[idx_c]),
                            "pid": int(C.pid[idx_c]),
                        })
                        pids_.append(int(C.pid[idx_c]))
                # Apply POOL_POP mu=0.15 strictly to pool structures (generated keep slots)
                if POOL_POP is not None and len(cands) > 1:
                    s_arr = np.array([c["score"] for c in cands], np.float64)
                    z_arr = (s_arr - s_arr.mean()) / (s_arr.std() + 1e-9)
                    p_arr = np.asarray(pids_, np.int64)
                    is_gen = p_arr < 0
                    f_arr = z_arr + 0.15 * np.where(is_gen, 0.0, POOL_POP[np.maximum(p_arr, 0)])
                    pool_i = np.where(~is_gen)[0]
                    new_ord = np.empty(len(cands), np.int64)
                    new_ord[is_gen] = np.where(is_gen)[0]
                    new_ord[~is_gen] = pool_i[np.argsort(-f_arr[pool_i], kind="stable")]
                    re_c = []
                    for pos_j in new_ord:
                        item = dict(cands[pos_j])
                        item["score"] = float(f_arr[pos_j])
                        if item["pid"] < 0:
                            item["formula"] = item["formula"] + "|gen"
                        re_c.append(item)
                    cands = re_c
                STATE[mid] = cands
                BASE_TAIL[mid] = [c["smiles"] for c in cands]
        except Exception as row_exc:
            if mi < 5:
                print(f"[Warn] Engine 1 failed for {mid}: {row_exc!r}")

    # Release Engine 1 heavy RAM before Engine 2 / PubChem subprocesses
    del LIB_OBJ, POOL_OBJ, TRAIN_FP, bank, ENGINE_OBJ
    if use_v1fe:
        del V1FE_OBJ, RK_B, RK_PKL
    else:
        del RANKER_OBJ
    gc.collect()
    atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "01_v1fe_poolpop", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st1_exc:
    print(f"[CRITICAL WARN] Stage 1 encountered error, keeping fallback: {st1_exc!r}")
    traceback.print_exc()

# %% [markdown]
# ## Stage 2: Engine 2 (`BIO + PubChemLite CC0 + fp_models_v2 + 12-GBM Blend`)

# %%
try:
    st2_budget = min(5400.0, time_left_s() - 4800.0)
    coco_fp_p = find_file("coco_fp.npy")
    bio_fp_p = find_file("casmi-chebi-lmsd-structures/**/bio_fp.npy") or find_file("bio_fp.npy")
    rank_pv_p = find_file("rank_train.npz")
    rank_our_p = find_file("sim_rank_rows_nofp.npz")
    fp_v2_pts = [str(p) for p in find_files("casmi26-fp-models-v2/**/fp_*.pt")]
    if not fp_v2_pts:
        fp_v2_pts = [str(p) for p in find_files("fp_merged_m1.pt") + find_files("fp_single_s2.pt")]

    if st2_budget > 240.0 and coco_fp_p and bio_fp_p and rank_pv_p and rank_our_p and fp_v2_pts:
        t2 = time.time()
        eng2_dir = TMP_CACHE / "eng2"
        eng2_dir.mkdir(parents=True, exist_ok=True)
        # Clean helper writing pv.py, pv_fp.py, casmi_engine.py, eng_runner.py using universal search roots
        PV_SRC = '''import math
import numpy as np
from numba import njit, prange

class CFG:
    PPM_WIN = 10.0
    PPM_FALLBACK = 30.0
    INT_FLOOR = 0.002
    MAX_PEAKS = 256
    MZ_TOL = 0.01
    INT_POWER = 1.0
    ENT_WEIGHT = True
    ANALOG_WIN = 200.0
    N_ANALOG = 200
    SIM_POWER = 3.0
    W1_PRIORS = (0.30, 0.60)
    SEEDS = (0, 1)
    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)
    TOPN = 25

@njit(cache=True, fastmath=True)
def _clean(mz, it, floor, topk, power, ent_weight):
    n = len(mz)
    if n == 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if it[i] > mx: mx = it[i]
    if mx <= 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx; c = 0
    for i in range(n):
        if it[i] >= thr: c += 1
    idx = np.empty(c, np.int64); j = 0
    for i in range(n):
        if it[i] >= thr: idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float32)
        for i in range(c): v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk): k2[i] = idx[o[i]]
        k2.sort(); idx = k2; c = topk
    om = np.empty(c, np.float32); oi = np.empty(c, np.float32)
    s = 0.0
    for i in range(c):
        om[i] = mz[idx[i]]; v = it[idx[i]] ** power; oi[i] = v; s += v
    if s > 0:
        for i in range(c): oi[i] /= s
    if ent_weight:
        S = 0.0
        for i in range(c):
            if oi[i] > 0: S -= oi[i] * np.log(oi[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S; s2 = 0.0
            for i in range(c): oi[i] = oi[i] ** w; s2 += oi[i]
            if s2 > 0:
                for i in range(c): oi[i] /= s2
    return om, oi

@njit(cache=True, fastmath=True)
def entropy_sim(qmz, qp, cmz, cp, tol):
    i = 0; j = 0; n = len(qmz); m = len(cmz)
    SA = 0.0
    for x in range(n):
        if qp[x] > 0: SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0: SB -= cp[x] * np.log(cp[x])
    SAB = 0.0; tot = 0.0
    buf = np.empty(n + m, np.float64); b = 0
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol: buf[b] = qp[i]; i += 1; b += 1
        elif d > tol: buf[b] = cp[j]; j += 1; b += 1
        else: buf[b] = qp[i] + cp[j]; i += 1; j += 1; b += 1
    while i < n: buf[b] = qp[i]; i += 1; b += 1
    while j < m: buf[b] = cp[j]; j += 1; b += 1
    for x in range(b): tot += buf[x]
    if tot <= 0: return 0.0
    for x in range(b):
        v = buf[x] / tot
        if v > 0: SAB -= v * np.log(v)
    return 1.0 - (2.0 * SAB - SA - SB) / np.log(4.0)

@njit(cache=True, fastmath=True, parallel=True)
def search(qmz, qp, cand, off, allmz, allin, tol, floor, topk, power, ent_weight):
    out = np.zeros(len(cand), np.float32)
    for k in prange(len(cand)):
        c = cand[k]; a = off[c]; b = off[c + 1]
        if b <= a: continue
        cm, cp = _clean(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0: continue
        out[k] = entropy_sim(qmz, qp, cm, cp, tol)
    return out

@njit(cache=True, fastmath=True)
def entropy_sim_shift(qmz, qp, cmz, cp, tol, shift):
    a = entropy_sim(qmz, qp, cmz, cp, tol)
    if shift > -0.001 and shift < 0.001: return a
    sm = np.empty(len(cmz), np.float32)
    for i in range(len(cmz)): sm[i] = cmz[i] + shift
    b = entropy_sim(qmz, qp, sm, cp, tol)
    return a if a > b else b

@njit(cache=True, fastmath=True, parallel=True)
def search_shift_pre(qmz, qp, lo, hi, roff, rmz, rit, tol, shift):
    out = np.zeros(hi - lo, np.float32)
    for k in prange(hi - lo):
        a = roff[lo + k]; b = roff[lo + k + 1]
        if b <= a: continue
        out[k] = entropy_sim_shift(qmz, qp, rmz[a:b], rit[a:b], tol, shift[k])
    return out

@njit(cache=True, fastmath=True, parallel=True)
def search_shift_rows(qmz, qp, cand, off, allmz, allin, tol, floor, topk, power, ent_weight, shift):
    out = np.zeros(len(cand), np.float32)
    for k in prange(len(cand)):
        c = cand[k]; a = off[c]; b = off[c + 1]
        if b <= a: continue
        cm, cp = _clean(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0: continue
        out[k] = entropy_sim_shift(qmz, qp, cm, cp, tol, shift[k])
    return out

@njit(cache=True)
def clean_store(rows, off, allmz, allin, floor, topk, power, ent_weight):
    n = len(rows)
    lens = np.zeros(n + 1, np.int64)
    tmp_m = []
    tmp_i = []
    for k in range(n):
        r = rows[k]
        cm, cp = _clean(allmz[off[r]:off[r + 1]], allin[off[r]:off[r + 1]], floor, topk, power, ent_weight)
        tmp_m.append(cm); tmp_i.append(cp)
        lens[k + 1] = lens[k] + len(cm)
    om = np.empty(lens[n], np.float32); oi = np.empty(lens[n], np.float32)
    for k in range(n):
        om[lens[k]:lens[k + 1]] = tmp_m[k]; oi[lens[k]:lens[k + 1]] = tmp_i[k]
    return lens, om, oi

MASS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163, S=31.97207100, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473, Na=22.9897692809, K=38.96370668, Si=27.9769265325, B=11.0093054, Se=79.9165213)
E = 0.00054857990; PROTON = MASS["H"] - E; H2O = 2 * MASS["H"] + MASS["O"]
NH4 = MASS["N"] + 4 * MASS["H"]; FORMATE = MASS["C"] + 2 * MASS["H"] + 2 * MASS["O"]
ACETATE = 2 * MASS["C"] + 4 * MASS["H"] + 2 * MASS["O"]
ADDUCTS = {
    "[M+H]+": (1, 1, PROTON), "[M+NH4]+": (1, 1, NH4 - E), "[M+Na]+": (1, 1, MASS["Na"] - E),
    "[M+K]+": (1, 1, MASS["K"] - E), "[M-H2O+H]+": (1, 1, PROTON - H2O), "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),
    "[M+2H]2+": (1, 2, 2 * PROTON), "[M]+": (1, 1, -E), "[M-H2O]+": (1, 1, -E - H2O),
    "[M+CH3OH+H]+": (1, 1, PROTON + MASS["C"] + 4 * MASS["H"] + MASS["O"]),
    "[M+CH3CN+H]+": (1, 1, PROTON + 2 * MASS["C"] + 3 * MASS["H"] + MASS["N"]),
    "[M-H]-": (1, 1, -PROTON), "[M-H2O-H]-": (1, 1, -PROTON - H2O), "[M+CH2O2-H]-": (1, 1, FORMATE - PROTON),
    "[M+C2H4O2-H]-": (1, 1, ACETATE - PROTON), "[M+Cl]-": (1, 1, MASS["Cl"] + E), "[M]-": (1, 1, E),
    "[M-2H]-": (1, 2, -2 * PROTON), "[M+Na-2H]-": (1, 1, MASS["Na"] - 2 * PROTON),
    "[2M+H]+": (2, 1, PROTON), "[2M+Na]+": (2, 1, MASS["Na"] - E), "[2M+NH4]+": (2, 1, NH4 - E),
    "[2M+K]+": (2, 1, MASS["K"] - E), "[2M-H]-": (2, 1, -PROTON), "[2M+CH2O2-H]-": (2, 1, FORMATE - PROTON),
    "[2M+C2H4O2-H]-": (2, 1, ACETATE - PROTON), "[2M+Na-2H]-": (2, 1, MASS["Na"] - 2 * PROTON),
    "[3M+H]+": (3, 1, PROTON), "[3M-H]-": (3, 1, -PROTON),
}

def neutral_mass(mz, adduct):
    out = np.full(len(mz), np.nan); ad = np.asarray(adduct, dtype=object)
    for a, (n, z, d) in ADDUCTS.items():
        m = (ad == a)
        if m.any(): out[m] = (mz[m] * z - d) / n
    return out

def _rank_norm(x):
    o = np.argsort(-x); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r / max(1, len(x) - 1)

def _z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)

def rank_features(cand_fp, cand_lib, analog_fp, analog_sim, model_logits=None, frag=None):
    nc = cand_fp.shape[0]
    cf = cand_fp.astype(np.float32); cs = cf.sum(1)
    lv = np.asarray(cand_lib, np.float32)
    lvmax = float(lv.max()) if nc else 0.0
    if analog_fp is not None and len(analog_sim):
        af = analog_fp.astype(np.float32); asum = af.sum(1)
        inter = cf @ af.T
        tan = inter / (cs[:, None] + asum[None, :] - inter + 1e-9)
        w = np.clip(np.asarray(analog_sim, np.float32), 0, None)
        ap = (tan * (w ** 3.0)[None, :]).max(1)
        a1 = (tan * w[None, :]).max(1)
        best_tan = tan.max(1); top_tan = tan[:, 0]; top_sim = float(w[0])
        mean_tan = (tan * (w ** 3.0)[None, :]).sum(1) / ((w ** 3.0).sum() + 1e-9)
    else:
        ap = a1 = best_tan = top_tan = mean_tan = np.zeros(nc, np.float32); top_sim = 0.0
    apmax = float(ap.max()) if nc else 0.0
    if model_logits is not None:
        raw = cf @ np.asarray(model_logits, np.float32)
        nrm = raw / np.sqrt(np.maximum(cs, 1.0))
        mfeat = [_z(raw), _rank_norm(raw), raw - raw.max(), _z(nrm), _rank_norm(nrm), (raw == raw.max()).astype(np.float32)]
    else:
        mfeat = [np.zeros(nc, np.float32)] * 6
    if model_logits is not None and nc:
        mr = _rank_norm(cf @ np.asarray(model_logits, np.float32))
        lbest = int(np.argmax(lv)) if lvmax > 0 else -1
        agree = float(1.0 - mr[lbest]) if lbest >= 0 else 0.0
        abest = int(np.argmax(ap)) if apmax > 0 else -1
        agree_a = float(1.0 - mr[abest]) if abest >= 0 else 0.0
        xfeat = [lv * (1.0 - mr), ap * (1.0 - mr), np.full(nc, agree), np.full(nc, agree_a), np.full(nc, agree * lvmax), np.full(nc, float(np.corrcoef(lv, -mr)[0, 1]) if lv.std() > 1e-9 else 0.0)]
    else:
        xfeat = [np.zeros(nc, np.float32)] * 6
    if frag is not None:
        fr = np.asarray(frag, np.float32)
        ffeat = [fr, _rank_norm(fr), fr - fr.max() if nc else fr, _z(fr)]
    else:
        ffeat = [np.zeros(nc, np.float32)] * 4
    return np.column_stack([
        lv, _rank_norm(lv), np.full(nc, lvmax), lv - lvmax, (lv > 0).astype(float),
        ap, _rank_norm(ap), np.full(nc, apmax), ap - apmax,
        a1, best_tan, top_tan, mean_tan, np.full(nc, top_sim),
        np.full(nc, np.log(max(nc, 1))),
        *mfeat, *ffeat, *xfeat,
    ]).astype(np.float32)

AMU = MASS
H = AMU["H"]

def mol_graph(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    n = m.GetNumAtoms(); w = np.zeros(n)
    for a in m.GetAtoms(): w[a.GetIdx()] = AMU.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * H
    if (w == 0).any(): return None
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    return w, bonds, n

def _components(n, bonds, drop):
    adj = [[] for _ in range(n)]
    for i, (a, b) in enumerate(bonds):
        if i in drop: continue
        adj[a].append(b); adj[b].append(a)
    seen = np.zeros(n, bool); comps = []
    for s in range(n):
        if seen[s]: continue
        stack = [s]; seen[s] = True; cur = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not seen[v]: seen[v] = True; stack.append(v); cur.append(v)
        comps.append(cur)
    return comps

def fragment_masses(smi, max_breaks=2, max_bonds=34):
    g = mol_graph(smi)
    if g is None: return np.zeros(0)
    w, bonds, n = g; nb = len(bonds)
    if nb == 0 or nb > max_bonds: return np.array([w.sum()])
    out = {w.sum()}
    for i in range(nb):
        for c in _components(n, bonds, {i}): out.add(float(w[c].sum()))
    if max_breaks >= 2:
        for i in range(nb):
            for j in range(i + 1, nb):
                for c in _components(n, bonds, {i, j}): out.add(float(w[c].sum()))
    return np.array(sorted(out))

def frag_masses_safe(smi):
    try: return fragment_masses(smi)
    except Exception: return np.zeros(0)

CARRIERS = {
    "[M+H]+": (PROTON,), "[M-H2O+H]+": (PROTON,), "[M-2H2O+H]+": (PROTON,),
    "[M+NH4]+": (PROTON, NH4 - E), "[M+Na]+": (PROTON, MASS["Na"] - E), "[M+K]+": (PROTON, MASS["K"] - E),
    "[M-H]-": (-PROTON,), "[M-H2O-H]-": (-PROTON,), "[M+CH2O2-H]-": (-PROTON, FORMATE - PROTON),
    "[M+Cl]-": (-PROTON, MASS["Cl"] + E),
}

def explain_score_adduct(frag_mass, peak_mz, peak_int, adduct, tol=0.01, h_shifts=(-2, -1, 0, 1, 2)):
    if len(frag_mass) == 0 or len(peak_mz) == 0: return 0.0
    car = CARRIERS.get(adduct, (PROTON,) if "+" in adduct[-2:] else (-PROTON,))
    ion = np.sort(np.concatenate([frag_mass + dh * H + c for dh in h_shifts for c in car]))
    w = np.sqrt(np.asarray(peak_int, float)); tot = w.sum()
    if tot <= 0: return 0.0
    idx = np.searchsorted(ion, peak_mz); ok = np.zeros(len(peak_mz), bool)
    for off in (-1, 0):
        k = np.clip(idx + off, 0, len(ion) - 1); ok |= np.abs(ion[k] - peak_mz) <= tol
    return float(w[ok].sum() / tot)

def explain_score(frag_mass, peak_mz, peak_int, mode=1.0, tol=0.01, h_shifts=(-2, -1, 0, 1, 2)):
    if len(frag_mass) == 0 or len(peak_mz) == 0: return 0.0
    ion = np.sort(np.concatenate([frag_mass + dh * H + (PROTON if mode > 0 else -PROTON) for dh in h_shifts]))
    w = np.sqrt(np.asarray(peak_int, float)); tot = w.sum()
    if tot <= 0: return 0.0
    idx = np.searchsorted(ion, peak_mz); ok = np.zeros(len(peak_mz), bool)
    for off in (-1, 0):
        k = np.clip(idx + off, 0, len(ion) - 1); ok |= np.abs(ion[k] - peak_mz) <= tol
    return float(w[ok].sum() / tot)
'''
        PV_FP_SRC = '''import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

FP_MAX_PEAKS = 128
ADDUCT_LIST = ["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
               "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
               "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
               "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>"]
ADDUCT_IX = {a: i for i, a in enumerate(ADDUCT_LIST)}
INSTR_LIST = ["timsTOF", "Orbitrap", "QTOF", "IT", "other"]

def instr_family(s):
    if s is None: return 4
    t = str(s).lower()
    if "timstof" in t: return 0
    if any(x in t for x in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive")): return 1
    if "tof" in t: return 2
    if "trap" in t or "qq" in t: return 3
    return 4

def prep_peaks(mz, inten, prec_mz, max_peaks=FP_MAX_PEAKS, floor=1e-3, win=50.0, per_win=8):
    mz = np.asarray(mz, np.float64); it = np.asarray(inten, np.float64)
    if len(mz) == 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = (mz <= prec_mz + 1.5)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mx = it.max()
    if mx <= 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = it >= floor * mx; mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        order = np.argsort(-it); bucket = (mz // win).astype(np.int64); cnt = {}; sel = []
        for i in order:
            b = bucket[i]; c = cnt.get(b, 0)
            if c < per_win: cnt[b] = c + 1; sel.append(i)
        sel = np.array(sel)
        if len(sel) > max_peaks: sel = sel[np.argsort(-it[sel])[:max_peaks]]
        elif len(sel) < max_peaks:
            rest = np.array([i for i in order if i not in set(sel.tolist())])
            need = max_peaks - len(sel)
            if len(rest): sel = np.concatenate([sel, rest[:need]])
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz); mz, it = mz[o], it[o]
    return mz.astype(np.float32), np.sqrt(it / it.max()).astype(np.float32)

class SinEmb(nn.Module):
    def __init__(self, dim, lo=-2.0, hi=3.2, power=1.0):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
        self.register_buffer("inv", (2 * math.pi) / wav)
    def forward(self, x):
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__(); self.h = h
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)
    def forward(self, x, pad):
        B, N, D = x.shape; y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :])
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))

class FPNet(nn.Module):
    def __init__(self, nbits, d=512, layers=6, heads=8, drop=0.1):
        super().__init__()
        self.d = d; self.mz_emb = SinEmb(d); self.nl_emb = SinEmb(d); self.pk = nn.Linear(2 * d + 1, d)
        self.prec_emb = SinEmb(d); self.ad = nn.Embedding(len(ADDUCT_LIST), d); self.ins = nn.Embedding(len(INSTR_LIST), d)
        self.gl = nn.Linear(d + 3, d); self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d); self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))
    def forward(self, mz, it, pad, prec, ad, ins, ce, mode):
        B, N = mz.shape; nl = (prec[:, None] - mz).clamp(min=0)
        p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))
        g = self.gl(torch.cat([self.prec_emb(prec), (ce / 100.0).unsqueeze(-1), mode.unsqueeze(-1), torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) + self.ad(ad) + self.ins(ins)
        x = torch.cat([g.unsqueeze(1), p], 1); pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        for b in self.blocks: x = b(x, pad)
        x = self.norm(x); cls = x[:, 0]; msk = (~pad[:, 1:]).float().unsqueeze(-1)
        return self.head(torch.cat([cls, (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1)], -1))

def load_fp_models(paths, dev):
    single, merged = [], []
    for pth in paths:
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        net = FPNet(ck["nbits"], d=ck["d"], layers=ck["layers"]).to(dev).eval()
        net.load_state_dict(ck["model"])
        (merged if "merged" in str(pth).replace("\\\\", "/").split("/")[-1] else single).append(net)
    return single, merged

def merge_peaks(specs):
    specs = [(a, b) for a, b in specs if len(a)]
    if not specs: return np.zeros(0), np.zeros(0)
    mz = np.concatenate([np.asarray(a, float) for a, _ in specs])
    it = np.concatenate([np.asarray(b, float) / max(float(np.asarray(b, float).max()), 1e-9) for _, b in specs])
    o = np.argsort(mz); mz, it = mz[o], it[o]; keep = np.ones(len(mz), bool)
    for j in range(1, len(mz)):
        if mz[j] - mz[j - 1] < 0.005:
            if it[j] >= it[j - 1]: keep[j - 1] = False
            else: keep[j] = False
    return mz[keep], it[keep]

@torch.no_grad()
def logits_batch(P, nets, dev, prec, adduct, instr, ce, mode):
    keep = [i for i, (a, _) in enumerate(P) if len(a)]
    if not keep: return None
    P = [P[i] for i in keep]; B = len(P); N = max(len(a) for a, _ in P)
    mz = np.zeros((B, N), np.float32); it = np.zeros((B, N), np.float32); pad = np.ones((B, N), bool)
    for i, (a, b) in enumerate(P): mz[i, :len(a)] = a; it[i, :len(b)] = b; pad[i, :len(a)] = False
    T = lambda x: torch.as_tensor(x, device=dev)
    args = (T(mz), T(it), T(pad), T(np.asarray(prec, np.float32)[keep]),
            T(np.array([ADDUCT_IX.get(a, ADDUCT_IX["<unk>"]) for a in np.asarray(adduct, object)[keep]])),
            T(np.array([instr_family(s) for s in np.asarray(instr, object)[keep]])),
            T(np.asarray(ce, np.float32)[keep]), T(np.asarray(mode, np.float32)[keep]))
    return np.mean([n(*args).float().mean(0).cpu().numpy() for n in nets], axis=0)

def molecule_logits(models, specs, prec, adduct, instr, ce, mode):
    single, merged, dev = models; out = []
    if single:
        za = logits_batch([prep_peaks(a, b, p) for (a, b), p in zip(specs, prec)], single, dev, prec, adduct, instr, ce, mode)
        if za is not None: out.append(za)
    if merged:
        mz, it = merge_peaks(specs); pm = float(np.median(prec))
        zb = logits_batch([prep_peaks(mz, it, pm)], merged, dev, [pm], [adduct[0]], [instr[0]], [25.0], [float(np.mean(mode))])
        if zb is not None: out.append(zb)
    return np.mean(out, axis=0) if out else None
'''
        ENG_RUNNER_SRC = '''import os, sys, glob, time, json, pickle, math, re
from pathlib import Path
from multiprocessing import Pool as MPool
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

N_CPU = max(1, os.cpu_count() or 4)
torch.set_num_threads(N_CPU)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pv, pv_fp
from pv import CFG

SEARCH_ROOTS = ("/kaggle/input", str(Path.home() / ".cache/kagglehub"), "./data", "./checkpoints", ".")
def find_path(pat):
    for r in SEARCH_ROOTS:
        if not Path(r).exists(): continue
        hits = sorted(glob.glob(f"{r}/**/{pat}", recursive=True), key=lambda x: (len(x), x))
        if hits: return hits[0]
    return None

_MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163, Cl=34.96885268, Br=78.9183371, F=18.99840322, I=126.904473, Si=27.9769265325, Se=79.9165213, Na=22.9897692809, K=38.96370668, B=11.0093054, As=74.9215965, Fe=55.9349375, D=2.0141017778)
_TOK = re.compile(r"([A-Z][a-z]?)(\\d*)")
def formula_mass(f):
    if not isinstance(f, str) or not f: return np.nan
    m = 0.0
    for el, n in _TOK.findall(f):
        if el not in _MONO: return np.nan
        m += _MONO[el] * (int(n) if n else 1)
    return m

def load_library(path):
    f = pq.ParquetFile(path); n_rows = f.metadata.num_rows; npk = 0
    for i in range(f.num_row_groups):
        npk += len(f.read_row_group(i, columns=["ms2_mzs"]).column(0).combine_chunks().values)
    off = np.zeros(n_rows + 1, np.int64); allmz = np.empty(npk, np.float32); allin = np.empty(npk, np.float32)
    prec, add, pol, ik, smi, fo, tims = [], [], [], [], [], [], []
    r0 = p0 = 0
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities", "molecular_formula", "instrument_type"])
        mzc = t.column("ms2_mzs").combine_chunks(); itc = t.column("ms2_normalized_intensities").combine_chunks()
        o = mzc.offsets.to_numpy().astype(np.int64); n = len(o) - 1; k = int(o[-1] - o[0])
        allmz[p0:p0 + k] = mzc.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]]
        allin[p0:p0 + k] = itc.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]]
        off[r0 + 1:r0 + n + 1] = p0 + (o[1:] - o[0])
        prec.append(t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64))
        add += t.column("adduct").cast(pa.string()).to_pylist()
        pol.append(np.array(t.column("ionization_mode").cast(pa.string()).to_pylist(), dtype=object) == "positive")
        ik += t.column("inchikey14").cast(pa.string()).to_pylist()
        smi += t.column("normalized_smiles").cast(pa.string()).to_pylist()
        fo += t.column("molecular_formula").cast(pa.string()).to_pylist()
        tims.append(np.array([isinstance(x, str) and x.lower().replace("-", "").replace(" ", "") == "timstof" for x in t.column("instrument_type").cast(pa.string()).to_pylist()]))
        r0 += n; p0 += k
        del t, mzc, itc
    prec = np.concatenate(prec); add = np.asarray(add, dtype=object); pol = np.where(np.concatenate(pol), 1, -1).astype(np.int8)
    nmp = pv.neutral_mass(prec, add); _fm = {x: formula_mass(x) for x in set(v for v in fo if isinstance(v, str))}
    nmf = np.array([_fm.get(x, np.nan) if isinstance(x, str) else np.nan for x in fo])
    return dict(off=off, mz=allmz, it=allin, prec=prec, nm=np.where(np.isfinite(nmf), nmf, nmp), pol=pol, tims=np.concatenate(tims), ik=np.asarray(ik, dtype=object), smi=np.asarray(smi, dtype=object))

_g = {}
def _fp_init():
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _g["bits"] = np.load(os.path.join(os.path.dirname(find_path("coco_fp.npy")), "fp_bits.npy"))
    _g["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _g["m3"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _g["rk"] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)

def fp_and_mass(smi):
    from rdkit import Chem; from rdkit.Chem import MACCSkeys; from rdkit.Chem.Descriptors import ExactMolWt
    if not _g: _fp_init()
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    try:
        fp = np.concatenate([_g["m2"].GetFingerprintAsNumPy(m).astype(np.uint8), _g["m3"].GetFingerprintAsNumPy(m).astype(np.uint8), _g["rk"].GetFingerprintAsNumPy(m).astype(np.uint8), np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])[_g["bits"]]
        return np.packbits(fp), float(ExactMolWt(m))
    except Exception: return None

def canon_key(smi):
    from rdkit import Chem, RDLogger; from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    if "te" not in _g: _g["te"] = rdMolStandardize.TautomerEnumerator()
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(_g["te"].Canonicalize(m))[:14] if m is not None else None
    except Exception: return None

POOL = None
def build_pool(L):
    d = os.path.dirname(find_path("coco_fp.npy")); cm = pickle.load(open(os.path.join(d, "coco_meta.pkl"), "rb"))
    co_fp = np.load(os.path.join(d, "coco_fp.npy")); co_mass = np.load(os.path.join(d, "coco_mass.npy"))
    co_keys = np.asarray(cm["keys"], dtype=object); co_smi = np.asarray(cm["smiles"], dtype=object)
    bd = os.path.dirname(find_path("casmi-chebi-lmsd-structures/**/bio_fp.npy") or find_path("bio_fp.npy"))
    bm = pickle.load(open(os.path.join(bd, "bio_meta.pkl"), "rb"))
    bkeys = np.asarray(bm["keys"], dtype=object); bnew = ~pd.Series(bkeys).isin(set(co_keys)).values
    co_fp = np.vstack([co_fp, np.load(os.path.join(bd, "bio_fp.npy"))[bnew]])
    co_mass = np.concatenate([co_mass, np.load(os.path.join(bd, "bio_mass.npy"))[bnew]])
    co_keys = np.concatenate([co_keys, bkeys[bnew]]); co_smi = np.concatenate([co_smi, np.asarray(bm["smiles"], dtype=object)[bnew]])
    pcl = find_path("pubchemlite_fp.npy")
    if pcl:
        pcd = os.path.dirname(pcl); pcm = pickle.load(open(os.path.join(pcd, "pubchemlite_meta.pkl"), "rb"))
        pckeys = np.asarray(pcm["keys"], dtype=object); pcnew = ~pd.Series(pckeys).isin(set(co_keys)).values
        co_fp = np.vstack([co_fp, np.load(os.path.join(pcd, "pubchemlite_fp.npy"))[pcnew]])
        co_mass = np.concatenate([co_mass, np.load(os.path.join(pcd, "pubchemlite_mass.npy"))[pcnew]])
        co_keys = np.concatenate([co_keys, pckeys[pcnew]]); co_smi = np.concatenate([co_smi, np.asarray(pcm["smiles"], dtype=object)[pcnew]])
    tr = pd.DataFrame({"ik": L["ik"], "smi": L["smi"]}).dropna().drop_duplicates("ik")
    tr = tr[~tr.ik.isin(set(co_keys))]
    with MPool(N_CPU) as mp: res = mp.map(fp_and_mass, list(tr.smi), chunksize=500)
    ok = np.array([r is not None for r in res])
    fp = np.vstack([co_fp, np.stack([r[0] for r in res if r is not None])])
    mass = np.concatenate([co_mass, np.array([r[1] for r in res if r is not None])])
    keys = np.concatenate([co_keys, tr.ik.values[ok]]); smis = np.concatenate([co_smi, tr.smi.values[ok]])
    good = np.isfinite(mass); o = np.argsort(np.where(good, mass, 1e18), kind="mergesort")[:good.sum()]
    P = dict(fp=fp[o], mass=mass[o], keys=keys[o], smiles=smis[o])
    P["k2i"] = pd.Series(np.arange(len(o)), index=P["keys"]); P["k2i"] = P["k2i"][~P["k2i"].index.duplicated()]
    return P

def pool_fps(idx): return np.unpackbits(np.asarray(POOL["fp"][np.asarray(idx, np.int64)]), axis=1)[:, :6930]
def pool_window(t, ppm): return np.arange(np.searchsorted(POOL["mass"], t * (1 - ppm / 1e6), "left"), np.searchsorted(POOL["mass"], t * (1 + ppm / 1e6), "right"))

def _reps(L, rows):
    df = pd.DataFrame({"row": rows, "p": L["row_p"][rows], "npk": np.diff(L["off"])[rows], "tims": L["tims"][rows]})
    df = df.sort_values(["p", "tims", "npk", "row"], ascending=[True, False, False, True]).drop_duplicates("p")
    rep = df.row.values; o = np.argsort(L["nm"][rep], kind="mergesort"); rep = rep[o]
    roff, rmz, rit = pv.clean_store(rep, L["off"], L["mz"], L["it"], CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
    return dict(rep=rep, rep_p=L["row_p"][rep], rep_nm=L["nm"][rep], roff=roff, rmz=rmz, rit=rit)

def build_index(L):
    rows = np.where(np.isfinite(L["nm"]) & (L["row_p"] >= 0))[0]
    o = np.argsort(L["nm"][rows], kind="mergesort")
    return {"lib_rows": rows[o], "lib_nm": L["nm"][rows[o]], "all": _reps(L, rows), "pos": _reps(L, rows[L["pol"][rows] == 1]), "neg": _reps(L, rows[L["pol"][rows] == -1])}

def analog_search(R, Q, target):
    lo = np.searchsorted(R["rep_nm"], target - CFG.ANALOG_WIN, "left"); hi = np.searchsorted(R["rep_nm"], target + CFG.ANALOG_WIN, "right")
    asim = np.zeros(hi - lo, np.float32)
    if hi > lo and Q:
        shift = (target - R["rep_nm"][lo:hi]).astype(np.float32)
        for qm, qp in Q: asim = np.maximum(asim, pv.search_shift_pre(qm, qp, lo, hi, R["roff"], R["rmz"], R["rit"], CFG.MZ_TOL, shift))
    return R["rep_p"][lo:hi], asim

def top_analogs(p, s):
    if len(p) == 0: return []
    df = pd.DataFrame({"p": p, "s": s}).groupby("p", sort=False).s.max().sort_values(ascending=False, kind="mergesort")
    return list(zip(df.index[:CFG.N_ANALOG].astype(int), df.values[:CFG.N_ANALOG].astype(float)))

def _rel(v): v = np.asarray(v, np.float32); return [v, pv._rank_norm(v).astype(np.float32), v - (v.max() if len(v) else 0.0)]
def blk_base(r, cfp):
    ana = r["ana"]; afp = pool_fps([p for p, _ in ana]) if ana else None
    return pv.rank_features(cfp, r["lib"], afp, np.array([s for _, s in ana], np.float32), r["zlog"], r["frag"])
def blk_mass(r, cfp): ppm = (POOL["mass"][r["cand"]] - r["target"]) / r["target"] * 1e6; return np.column_stack([ppm, np.abs(ppm), np.abs(ppm + 1.5)]).astype(np.float32)
def blk_libx(r, cfp): cnt = np.log1p(r["lib_cnt"]); return np.column_stack(_rel(r["lib_mean"]) + _rel(r["libsh"]) + [cnt, cnt - cnt.max()]).astype(np.float32)
def blk_anapol(r, cfp):
    nc = len(cfp); ana = r["anapol"]
    if not ana: return np.zeros((nc, 5), np.float32)
    afp = pool_fps([p for p, _ in ana]).astype(np.float32); cf = cfp.astype(np.float32); inter = cf @ afp.T
    tan = inter / (cf.sum(1)[:, None] + afp.sum(1)[None, :] - inter + 1e-9); w = np.clip(np.array([s for _, s in ana], np.float32), 0, None)
    return np.column_stack(_rel((tan * (w ** 3)[None, :]).max(1)) + [(tan * (w ** 6)[None, :]).max(1), np.full(nc, w[0])]).astype(np.float32)
def blk_fragx(r, cfp): return np.column_stack(_rel(r["frag_ad"]) + _rel(r["frag_mean"]) + [r["frag_pol"]]).astype(np.float32)
BLOCKS = {"base": blk_base, "mass": blk_mass, "libx": blk_libx, "anapol": blk_anapol, "fragx": blk_fragx}

if __name__ == "__main__":
    test_p, train_p, out_p = sys.argv[1:4]
    fp_pts = sys.argv[4:]
    T0 = time.time()
    L = load_library(train_p)
    POOL = build_pool(L)
    L["row_p"] = POOL["k2i"].reindex(L["ik"]).fillna(-1).values.astype(np.int64)
    del L["ik"], L["smi"]
    I = build_index(L)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    single, merged = pv_fp.load_fp_models(fp_pts, dev)
    te = pq.read_table(test_p).to_pandas()
    te["molecule_id"] = te["molecule_id"].astype(str)
    mols = list(te.groupby("molecule_id", sort=False))
    recs = []
    for gi, (mid, sub) in enumerate(mols):
        specs = []
        for r in sub.itertuples():
            a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
            k_ = a_ <= float(r.precursor_mz) + 2.0; a_, b_ = a_[k_], b_[k_]
            specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
        nms = pv.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.astype(str).values); nms = nms[np.isfinite(nms)]
        rec = dict(mid=mid, cand=np.zeros(0, np.int64))
        if len(nms):
            target = float(np.median(nms)); modes = np.where(sub.ionization_mode.astype(str).values == "positive", 1.0, -1.0)
            Q = [pv._clean(a, b, CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT) for a, b in specs]
            keep = [i for i, (a, _) in enumerate(Q) if len(a)]; Q = [Q[i] for i in keep]
            precs_k = sub.precursor_mz.values.astype(np.float64)[keep]; pols_k = modes[keep]
            tol = target * CFG.PPM_WIN / 1e6; lo = np.searchsorted(I["lib_nm"], target - tol, "left"); hi = np.searchsorted(I["lib_nm"], target + tol, "right")
            crow = I["lib_rows"][lo:hi]; u, inv = np.unique(L["row_p"][crow], return_inverse=True)
            M = np.zeros((max(len(Q), 1), len(u)), np.float32); MS = np.zeros_like(M)
            for j, (qm, qp) in enumerate(Q):
                if len(crow) == 0: break
                np.maximum.at(M[j], inv, pv.search(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT))
                sh = (precs_k[j] - L["prec"][crow]).astype(np.float32)
                np.maximum.at(MS[j], inv, pv.search_shift_rows(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT, sh))
            cnt = np.bincount(inv, minlength=len(u)).astype(np.float32); z_0 = np.zeros(0, np.float32)
            lmax, lmean, lsh = (M.max(0), M.mean(0), MS.max(0)) if len(u) else (z_0, z_0, z_0)
            p_a, s_a = analog_search(I["all"], Q, target); ana = top_analogs(p_a, s_a)
            ps, ss = [], []
            for sign, nm_k in ((1, "pos"), (-1, "neg")):
                QQ = [q for q, pl in zip(Q, pols_k) if pl == sign]
                if QQ: p_s, s_s = analog_search(I[nm_k], QQ, target); ps.append(p_s); ss.append(s_s)
            anapol = top_analogs(np.concatenate(ps), np.concatenate(ss)) if ps else []
            cand = pool_window(target, CFG.PPM_WIN)
            if len(cand) == 0: cand = pool_window(target, CFG.PPM_FALLBACK)
            def _pce(v):
                try: a = np.abs(np.atleast_1d(np.asarray(v, float))); return float(a.mean()) if len(a) else 25.0
                except Exception: return 25.0
            ces = np.array([_pce(v) for v in sub.collision_energy_ev.values], np.float32)
            zlog = pv_fp.molecule_logits((single, merged, dev), specs, sub.precursor_mz.values.astype(np.float32), list(sub.adduct.astype(str).values), list(sub.instrument_type.astype(str).values), ces, modes)
            pos = {int(x): i for i, x in enumerate(u)}; ci = np.array([pos.get(int(c), -1) for c in cand], np.int64); has = ci >= 0
            rec.update(target=target, cand=cand, zlog=None if zlog is None else zlog.astype(np.float32), specs=specs, mode=float(np.mean(modes)), modes=modes, adducts=list(sub.adduct.astype(str).values), ana=ana, anapol=anapol)
            for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", cnt)):
                v = np.zeros(len(cand), np.float32); v[has] = arr[ci[has]]; rec[nm_] = v
        recs.append(rec)
    del L, I
    uc = np.unique(np.concatenate([r["cand"] for r in recs if len(r["cand"])])) if any(len(r["cand"]) for r in recs) else np.zeros(0, np.int64)
    if len(uc):
        with MPool(N_CPU) as mp: fr = mp.map(pv.frag_masses_safe, list(POOL["smiles"][uc]), chunksize=16)
        fmap = dict(zip(uc.tolist(), fr))
        for r in recs:
            if not len(r["cand"]): continue
            peaks = [(np.asarray(m2, float), np.asarray(i2, float)) for a_, b_ in r.pop("specs") for m2, i2 in [pv._clean(a_, b_, CFG.INT_FLOOR, CFG.MAX_PEAKS, 1.0, False)]]
            F1 = np.zeros((len(r["cand"]), max(len(peaks), 1)), np.float32); F2 = np.zeros_like(F1); F3 = np.zeros_like(F1)
            for j, c in enumerate(r["cand"]):
                fm = fmap[int(c)]
                for k, (x, y) in enumerate(peaks):
                    F1[j, k] = pv.explain_score(fm, x, y, mode=r["mode"], tol=CFG.MZ_TOL)
                    F2[j, k] = pv.explain_score_adduct(fm, x, y, r["adducts"][k], tol=CFG.MZ_TOL)
                    F3[j, k] = pv.explain_score(fm, x, y, mode=r["modes"][k], tol=CFG.MZ_TOL)
            r["frag"] = F1.max(1); r["frag_ad"] = F2.max(1); r["frag_mean"] = F3.mean(1); r["frag_pol"] = F3.max(1)

    z_our = np.load(find_path("sim_rank_rows_nofp.npz"), allow_pickle=True)
    ours_rk = [HistGradientBoostingClassifier(random_state=sd, **CFG.GBM).fit(z_our["X"], z_our["Y"], sample_weight=np.where(z_our["S"] == 0, wA, 1.0 - wA)) for wA in (0.35, 0.55) for sd in (0, 1)]
    our_blocks = [str(b) for b in z_our["blocks"]]
    z_pv = np.load(find_path("rank_train.npz"))
    pv_rk = [HistGradientBoostingClassifier(random_state=sd, **CFG.GBM).fit(z_pv["X"], z_pv["Y"], sample_weight=np.where(z_pv["M"] == 0, w1, 1.0 - w1)) for w1 in (0.30, 0.60) for sd in (0, 1, 2, 3)]

    def _score_r(rankers, blocks, use_fp):
        o = {}
        for r in recs:
            if not len(r["cand"]): continue
            rr = r if use_fp else dict(r, zlog=None)
            cfp = pool_fps(r["cand"])
            Xm = np.hstack([BLOCKS[b](rr, cfp) for b in blocks]).astype(np.float32)
            o[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0)
        return o

    s_our = _score_r(ours_rk, our_blocks, False); s_pv = _score_r(pv_rk, ["base"], True)
    res = {}
    for r in recs:
        mid = r["mid"]
        if mid not in s_pv: continue
        bl = 0.88 * (1.0 - pv._rank_norm(s_pv[mid])) + 0.12 * (1.0 - pv._rank_norm(s_our[mid])) + 1e-6 * s_pv[mid]
        order = np.argsort(-bl, kind="mergesort")[:80]
        smis, keys, seen = [], [], set()
        for c in r["cand"][order]:
            s = POOL["smiles"][c]; k = canon_key(s)
            if k is None or k in seen: continue
            seen.add(k); smis.append(s); keys.append(k)
            if len(smis) >= 40: break
        res[str(mid)] = dict(smiles=smis, keys=keys)
    json.dump(res, open(out_p, "w"))
    print(f"[Engine2] Done {len(res)} mols in {time.time() - T0:.1f}s", flush=True)
'''
        (eng2_dir / "pv.py").write_text(PV_SRC, encoding="utf-8")
        (eng2_dir / "pv_fp.py").write_text(PV_FP_SRC, encoding="utf-8")
        (eng2_dir / "eng_runner.py").write_text(ENG_RUNNER_SRC, encoding="utf-8")
        eng_out_p = TMP_CACHE / "eng_lists.json"
        cmd_e2 = [sys.executable, str((eng2_dir / "eng_runner.py").resolve()), str(TEST_PATH.resolve()), str(TRAIN_PATH.resolve()), str(eng_out_p.resolve())] + [str(Path(p).resolve()) for p in fp_v2_pts[:4]]
        rr_e2 = subprocess.run(cmd_e2, capture_output=True, text=True, timeout=int(st2_budget))
        print(rr_e2.stdout[-1500:])
        if rr_e2.returncode != 0:
            print("[Warn] Engine 2 stderr:", rr_e2.stderr[-1200:])
        if eng_out_p.is_file():
            ENG_LISTS = json.loads(eng_out_p.read_text())
            print(f"[Stage2] Loaded Engine 2 lists for {len(ENG_LISTS)} mols in {time.time() - t2:.1f}s")
    else:
        print("[Stage2] Skipped Engine 2 (missing assets or tight budget).")
except Exception as st2_exc:
    print(f"[Warn] Stage 2 Engine 2 failed safely: {st2_exc!r}")

# %% [markdown]
# ## Stage 3: PubChem 105.9M Channel + Popularity/Source/NP/LOTUS/Synonyms Prior

# %%
try:
    st3_budget = min(3600.0, time_left_s() - 4200.0)
    pc_smi_p = find_file("pc_smiles.npy")
    pc_lsid_p = find_file("pc_lsid.npy")
    fold0_p = find_file("casmi26-fold-safe-fpnet/**/fpnet_fold0.pt") or find_file("fpnet_fold0.pt")
    v3_eng_dir_p = find_file("casmi26-v3-models/**/casmi/engine.py")
    pool_dir_p = find_file("casmi26-v2-pool/**/pool_meta.parquet") or find_file("pool_meta.parquet")
    v3_fp_pts = []
    seen_v3 = set()
    for p in find_files("casmi26-v3-models/**/fpnet_*.pt"):
        if p.name not in seen_v3:
            seen_v3.add(p.name)
            v3_fp_pts.append(str(p))

    if st3_budget > 240.0 and pc_smi_p and pc_lsid_p and fold0_p and v3_eng_dir_p and pool_dir_p and len(v3_fp_pts) >= 1:
        t3 = time.time()
        pc_work = TMP_CACHE / "pc_run"
        pc_work.mkdir(parents=True, exist_ok=True)
        V3CODE = str(v3_eng_dir_p.parent.parent)
        PC_DIR = str(pc_smi_p.parent)
        POP_DIR = str(pc_lsid_p.parent)
        POOL_DIR_PC = str(pool_dir_p.parent)
        pc_out_p = TMP_CACHE / "pc_lists.json"

        PC_CORE_SRC = '''import os, time
import numpy as np
PC_N1 = 5000
PPM = 10.0
K = 25
_W = {}

def molecule_logits(bank, spectra):
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra
    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
        ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
        items_s.append(dict(mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
                            ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                            n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"])))
    items_m = []
    for md in (1, -1):
        grp = [s for s in spectra if s["mode"] == md]
        if not grp: continue
        mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
        prec = float(np.median([s["prec"] for s in grp]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
        adducts = [s["adduct"] for s in grp]
        ad = max(adducts, key=adducts.count)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md)))
    if not items_s: return None
    zs, _ = bank.logits_el(items_s); zm, _ = bank.logits_el(items_m)
    scale = 1.5 if len(bank.models) >= 3 else 1.0
    return (scale * 0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)

def init_worker(pc_dir, bits_path, pool_meta_path, pop_dir, code_dir):
    import sys
    if code_dir and code_dir not in sys.path: sys.path.insert(0, code_dir)
    import pandas as pd
    from casmi import chem
    _W["chem"] = chem
    _W["mass"] = np.load(os.path.join(pc_dir, "pc_mass.npy"), mmap_mode="r")
    _W["off"] = np.load(os.path.join(pc_dir, "pc_off.npy"), mmap_mode="r")
    _W["buf"] = np.load(os.path.join(pc_dir, "pc_smiles.npy"), mmap_mode="r")
    bits = np.load(bits_path)
    _W["bits"] = bits; _W["sel_e"] = np.where(bits < 4096)[0]; _W["raw_e"] = bits[_W["sel_e"]]
    _W["pool_keys"] = set(pd.read_parquet(pool_meta_path, columns=["key"]).key.values.tolist())
    r = chem._rdkit(); _W["ecfp4"] = r["gen"].GetMorganGenerator(radius=2, fpSize=4096); _W["Chem"] = r["Chem"]
    base = dict(name="tier", mass=_W["mass"], off=_W["off"], buf=_W["buf"])
    n_t = len(base["mass"])
    for k, fn in [("ls", "pc_lsid.npy"), ("lp", "pc_lpmid.npy"), ("sm", "pc_src_mask.npy"), ("np", "pc_np.npy"), ("syn", "pc_lsynonyms.npy")]:
        fp = os.path.join(pop_dir, fn)
        if os.path.isfile(fp):
            arr = np.load(fp, mmap_mode="r")
            if len(arr) == n_t: base[k] = arr
    if os.path.isfile(os.path.join(pop_dir, "aligned_public_priors.py")) and os.path.isfile(os.path.join(pop_dir, "pc_lotus_refs.npy")):
        if pop_dir not in sys.path: sys.path.insert(0, pop_dir)
        from aligned_public_priors import load_lotus_refs, lotus_log_prior
        base["lotus"] = load_lotus_refs(pop_dir, tier_rows=n_t)
        _W["lotus_log"] = lotus_log_prior
    _W["pc_stores"] = [base]
    for pref in ("delta_pc", "growth_pc"):
        mp_f = os.path.join(pop_dir, pref + "_mass.npy")
        if not os.path.isfile(mp_f): continue
        st = dict(name=pref)
        ok_st = True
        for k, suf in [("mass", "mass"), ("off", "off"), ("buf", "smiles"), ("ls", "lsid"), ("lp", "lpmid"), ("sm", "src_mask"), ("np", "np"), ("lotus", "lotus_refs"), ("syn", "lsynonyms")]:
            pp = os.path.join(pop_dir, pref + "_" + suf + ".npy")
            if os.path.isfile(pp): st[k] = np.load(pp, mmap_mode="r")
            elif k in ("mass", "off", "buf"): ok_st = False
        if ok_st: _W["pc_stores"].append(st)

def _window_bundle(target):
    tol = float(target) * PPM * 1e-6
    smis, parts = [], {k: [] for k in ("ls", "lp", "sm", "np", "lotus", "syn")}
    for st in _W["pc_stores"]:
        a = int(np.searchsorted(st["mass"], target - tol, "left"))
        b = int(np.searchsorted(st["mass"], target + tol, "right"))
        if b <= a: continue
        off = np.asarray(st["off"][a:b + 1], np.int64)
        raw = bytes(st["buf"][off[0]:off[-1]]); first = int(off[0])
        smis.extend(raw[int(off[i]) - first:int(off[i + 1]) - first].decode("ascii", errors="ignore") for i in range(b - a))
        for k in parts:
            parts[k].append(np.asarray(st[k][a:b]) if k in st else np.zeros(b - a, np.float32))
    return smis, {k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in parts.items()}

def probe_one(task):
    mid, target, z = task
    chem = _W["chem"]; Chem = _W["Chem"]; gen = _W["ecfp4"]
    smis, pri = _window_bundle(float(target)); n = len(smis)
    if n == 0: return mid, [], [], [], dict(fz_top=None, S=0.0, top_pop=0.0, promotion_evidence={})
    raw_e = _W["raw_e"]; z_e = z[_W["sel_e"]].astype(np.float32)
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is not None: E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
    sc1 = E @ z_e; sc1[~ok] = -np.inf; n1 = min(PC_N1, int(ok.sum()))
    if n1 == 0: return mid, [], [], [], dict(fz_top=None, S=0.0, top_pop=0.0, promotion_evidence={})
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    pop = np.asarray(pri["ls"], np.float32) + np.asarray(pri["lp"], np.float32)
    pop = pop + 0.5 * ((np.asarray(pri["sm"], np.int64) & 1) != 0).astype(np.float32)
    pop = pop + 1.0 * (np.asarray(pri["np"]) != 0).astype(np.float32)
    if "lotus_log" in _W and len(pri["lotus"]): pop = pop + 0.5 * _W["lotus_log"](pri["lotus"])
    pop = pop + 0.5 * np.asarray(pri["syn"], np.float32)
    ku = min(200, int(ok.sum()))
    if ku > 0:
        pp = np.where(ok, pop, -np.inf); top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    bits = _W["bits"]; fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        if fp is not None: fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))
    if not idx: return mid, [], [], [], dict(fz_top=None, S=0.0, top_pop=0.0, promotion_evidence={})
    fz = np.asarray(fz, np.float64); idx = np.asarray(idx); keyc = {}
    def key(j):
        if j not in keyc: keyc[j] = chem.score_key(smis[idx[j]])
        return keyc[j]
    fz_top = None
    for j in np.argsort(-fz, kind="stable"):
        k = key(j)
        if k is not None and k not in _W["pool_keys"]: fz_top = float(fz[j]); break
    zf = (fz - fz.mean()) / (fz.std() + 1e-9); sc = zf + 0.15 * pop[idx]
    out, out_s, out_k, out_p, pe, seen = [], [], [], [], {}, set()
    for j in np.argsort(-sc, kind="stable"):
        k = key(j)
        if k is None or k in seen or k in _W["pool_keys"]: continue
        seen.add(k); out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); out_p.append(float(pop[idx[j]]))
        pe[k] = dict(smiles=smis[idx[j]], raw_fz=float(fz[j]), S=float(sc[j]), pop=float(pop[idx[j]]))
        if len(out) >= K: break
    return mid, out, out_s, out_k, dict(fz_top=fz_top, S=float(out_s[0]) if out_s else 0.0, top_pop=float(out_p[0]) if out_p else 0.0, promotion_evidence=pe)
'''
        PC_RUNNER_SRC = '''import os, sys, json, time
import multiprocessing as mp
import numpy as np, pandas as pd, torch
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
V3CODE, POOL_DIR, PC_DIR, POP_DIR, TEST_P, OUT_P = sys.argv[1:7]
CKPTS = sys.argv[7:]
sys.path.insert(0, V3CODE)
import probe_core as pc
from casmi import fpnet, chem

T0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 4))
dev = "cuda" if torch.cuda.is_available() else "cpu"
bank = fpnet.ModelBank(CKPTS, device=dev)
bits = np.load(os.path.join(POOL_DIR, "fp_bits.npy")); nbits = len(bits)
pmass = pd.read_parquet(os.path.join(POOL_DIR, "pool_meta.parquet"), columns=["mass"]).mass.values.astype(np.float64)
pfp = np.load(os.path.join(POOL_DIR, "pool_fp.npy"), mmap_mode="r")
te = pd.read_parquet(TEST_P); te["molecule_id"] = te["molecule_id"].astype(str)
te["nm"] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
tasks, extra = [], {}
for mid, sub in te.groupby("molecule_id", sort=False):
    nms = sub.nm.values[np.isfinite(sub.nm.values)]
    if not len(nms): continue
    target = float(np.median(nms)); spectra = []
    for r in sub.itertuples():
        ce = getattr(r, "collision_energy_ev", None)
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        ce_arr = ce_arr[np.isfinite(ce_arr)]
        spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                            mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1, adduct=str(r.adduct),
                            prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=max(1, int(len(ce_arr)))))
    z = pc.molecule_logits(bank, spectra[:16])
    if z is None: continue
    tol = target * 10e-6; a = np.searchsorted(pmass, target - tol, "left"); b = np.searchsorted(pmass, target + tol, "right")
    if b <= a: tol = target * 30e-6; a = np.searchsorted(pmass, target - tol, "left"); b = np.searchsorted(pmass, target + tol, "right")
    best = float((np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64) @ z.astype(np.float64)).max()) if b > a else float("nan")
    extra[mid] = dict(best_pool_fz=best, target=target)
    tasks.append((mid, target, z))
del bank
nw = min(4, max(1, os.cpu_count() or 4))
res = {}
ctx = mp.get_context("fork")
with ctx.Pool(nw, initializer=pc.init_worker, initargs=(PC_DIR, os.path.join(POOL_DIR, "fp_bits.npy"), os.path.join(POOL_DIR, "pool_meta.parquet"), POP_DIR, V3CODE)) as P:
    for k, (mid, smis, fzs, keys, d) in enumerate(P.imap_unordered(pc.probe_one, tasks, chunksize=1)):
        res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, **d, **extra[mid])
        if (k + 1) % 50 == 0 or k + 1 == len(tasks):
            json.dump(res, open(OUT_P, "w"))
            print(f"  [PubChem] {k+1}/{len(tasks)} ({time.time() - T0:.0f}s)", flush=True)
json.dump(res, open(OUT_P, "w"))
'''
        (pc_work / "probe_core.py").write_text(PC_CORE_SRC, encoding="utf-8")
        (pc_work / "pc_runner.py").write_text(PC_RUNNER_SRC, encoding="utf-8")
        cmd_pc = [sys.executable, str(pc_work / "pc_runner.py"), V3CODE, POOL_DIR_PC, PC_DIR, POP_DIR, str(TEST_PATH), str(pc_out_p)] + v3_fp_pts[:2] + [str(fold0_p)]
        rr_pc = subprocess.run(cmd_pc, capture_output=True, text=True, timeout=int(st3_budget))
        print(rr_pc.stdout[-1200:])
        if rr_pc.returncode != 0:
            print("[Warn] PubChem stderr:", rr_pc.stderr[-1000:])
        if pc_out_p.is_file():
            PC_LISTS = json.loads(pc_out_p.read_text())
            print(f"[Stage3] PubChem 105.9M channel scored {len(PC_LISTS)} mols in {time.time() - t3:.1f}s")
    else:
        print("[Stage3] Skipped PubChem 105.9M channel (missing pc_smiles.npy/prior or tight budget).")
except Exception as st3_exc:
    print(f"[Warn] Stage 3 PubChem channel skipped safely: {st3_exc!r}")

# %% [markdown]
# ## Stage 4: Forward Simulators (`GLACIER [M+H]+ + N1A_MCE` & `ICEBERG`) + Gated PubChem + Two-Engine Fusion

# %%
try:
    fuse_py = find_file("casmi26-iceberg/**/fuse.py") or find_file("fuse.py")
    gl_fuse_py = find_file("casmi26-glacier/**/gl_fuse.py") or find_file("gl_fuse.py")
    ice_pkg = fuse_py.parent if fuse_py else None
    gl_pkg = gl_fuse_py.parent if gl_fuse_py else None
    ice_site = TMP_CACHE / "ice_site"
    any_rdkit_flag = []

    if ice_pkg is not None and gl_pkg is not None and time_left_s() > 2600.0:
        t4 = time.time()
        # Locate compatible RDKit 2025.3.6 wheel (.whl or .whl.ice) matching runtime Python
        rdkit_2025_whls = [
            p for p in find_files(f"rdkit-2025.3.6*{_py_tag}*.whl*")
        ]
        srcs = sorted(glob.glob(str(ice_pkg / "wheels" / "*.whl*")))
        keep_whls = [w for w in srcs if not Path(w).name.lower().startswith("rdkit")]
        if rdkit_2025_whls:
            keep_whls.append(str(rdkit_2025_whls[0]))
            print(f"[Stage4] Preseeding isolated simulator env with exact {Path(rdkit_2025_whls[0]).name}")
        else:
            any_rdkit_flag = ["--any-rdkit"]
            print(f"[Stage4] Preseeding pure simulator wheels cleanly + --any-rdkit fallback")

        ice_site.mkdir(parents=True, exist_ok=True)
        mark_f = ice_site / ".ice_site_ok"
        want_str = "\n".join(Path(w).name for w in srcs)
        if not mark_f.is_file() or mark_f.read_text() != want_str:
            tmp_w = ice_site / ".wheels"
            tmp_w.mkdir(parents=True, exist_ok=True)
            copied_w = []
            for w in keep_whls:
                bn = Path(w).name
                dst_w = tmp_w / (bn[:-4] if bn.endswith(".ice") else bn)
                shutil.copyfile(w, dst_w)
                copied_w.append(str(dst_w))
            pip_r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile", "--target", str(ice_site)] + copied_w, capture_output=True, text=True)
            shutil.rmtree(tmp_w, ignore_errors=True)
            if pip_r.returncode == 0:
                mark_f.write_text(want_str)
            else:
                print("[Warn] Simulator site pip install stderr:", pip_r.stderr[-800:])

        if mark_f.is_file():
            sys.path.insert(0, str(ice_pkg))
            sys.path.insert(0, str(gl_pkg))
            from fuse import build_ice_input, ice_candidates, run_ice
            from gl_fuse import rerank_multi, run_gl

            # Build union of same-formula ambiguous candidates sorted by lib_max ascending
            cands_by_mid = {}
            priority = []
            for mid in ACTIVE_IDS:
                bs_list = STATE.get(mid, [])[:60]
                bs = [c["smiles"] for c in bs_list]
                bk = {c["key"] for c in bs_list}
                bf = [c["formula"] for c in bs_list]
                e2 = ENG_LISTS.get(mid) or {}
                for es, ek in zip(e2.get("smiles", [])[:40], e2.get("keys", [])[:40]):
                    if ek not in bk:
                        bk.add(ek); bs.append(es); bf.append(smiles_formula(es))
                pc_e = PC_LISTS.get(mid) or {}
                if LIB_MAX[mid] < 0.90:
                    for ps, pk in zip(pc_e.get("pc", [])[:25], pc_e.get("pc_keys", [])[:25]):
                        if pk not in bk:
                            bk.add(pk); bs.append(ps); bf.append(smiles_formula(ps))
                ic = ice_candidates(bs, bf, top_n=len(bs))
                if len(ic) >= 2:
                    priority.append((LIB_MAX[mid], -len(ic), mid, ic))
            priority.sort()
            for _, _, mid, ic in priority:
                cands_by_mid[mid] = ic

            if cands_by_mid:
                items = build_ice_input(test_df, cands_by_mid, covered_only=True)
                # Keep priority order (lowest LIB_MAX first)
                items_map = {str(it["mid"]): it for it in items if it.get("spectra")}
                ordered_items = [items_map[mid] for mid in cands_by_mid if mid in items_map]

                # 1) GLACIER [M+H]+ only (+0.006 LB verified)
                gl_items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in ordered_items]
                gl_items = [it for it in gl_items if it["spectra"]]
                gl_budget = min(2100.0, max(120.0, time_left_s() - 3600.0))
                if gl_items and gl_budget > 120.0:
                    print(f"[Stage4] Running GLACIER [M+H]+ on {len(gl_items)} mols (device={DEVICE}, budget={gl_budget:.0f}s)...")
                    GL_SCORES = run_gl(str(gl_pkg), gl_items, workdir=str(TMP_CACHE / "gl_work"), device=DEVICE, budget_s=gl_budget, site=str(ice_site), wheels=str(ice_pkg / "wheels"), extra_args=any_rdkit_flag + ["--threads", str(N_CPU)])
                    print(f"[Stage4] GLACIER scored {len(GL_SCORES)} mols.")

                # 2) N1A_MCE proxy GLACIER on [M+H]+-blind molecules with [M+NH4]+ or [M-H2O+H]+
                n1_items = []
                all_items = {str(it["mid"]): it for it in build_ice_input(test_df, cands_by_mid, covered_only=False)}
                gl_has_mh = {str(it["mid"]) for it in gl_items}
                for mid in cands_by_mid:
                    if mid in gl_has_mh or mid not in all_items:
                        continue
                    prox = []
                    for sp in all_items[mid].get("spectra", []):
                        ad = sp.get("adduct", "")
                        mz_a = np.asarray(sp["mz"], np.float64); it_a = np.asarray(sp["it"], np.float64); prec_v = float(sp["prec"])
                        if ad == "[M+NH4]+":
                            m_n = prec_v - 18.033823; p_new = m_n + 1.007276; msk = mz_a < (p_new - 1.5)
                            if msk.any(): prox.append(dict(sp, mz=mz_a[msk].tolist(), it=it_a[msk].tolist(), prec=p_new, adduct="[M+H]+", mode="positive"))
                        elif ad == "[M-H2O+H]+":
                            m_n = prec_v + 18.010565 - 1.007276; p_new = m_n + 1.007276; msk = mz_a < (prec_v - 1.5)
                            if msk.any(): prox.append(dict(sp, mz=mz_a[msk].tolist(), it=it_a[msk].tolist(), prec=p_new, adduct="[M+H]+", mode="positive"))
                    if prox:
                        n1_items.append(dict(all_items[mid], spectra=prox))
                n1_budget = min(600.0, max(0.0, time_left_s() - 3200.0))
                if n1_items and n1_budget > 90.0:
                    print(f"[Stage4] Running N1A proxy GLACIER on {len(n1_items)} [M+H]+-blind mols...")
                    n1_out = run_gl(str(gl_pkg), n1_items, workdir=str(TMP_CACHE / "n1_work"), device=DEVICE, budget_s=n1_budget, site=str(ice_site), wheels=str(ice_pkg / "wheels"), extra_args=any_rdkit_flag + ["--threads", str(N_CPU)])
                    GL_SCORES.update(n1_out)

                # 3) ICEBERG forward simulator (scores PC + engine union)
                ice_budget = min(2100.0, max(0.0, time_left_s() - 2400.0))
                if ordered_items and ice_budget > 120.0:
                    print(f"[Stage4] Running ICEBERG on {len(ordered_items)} mols (device={DEVICE}, budget={ice_budget:.0f}s)...")
                    ICE_SCORES = run_ice(str(ice_pkg), ordered_items, workdir=str(TMP_CACHE / "ice_work"), device=DEVICE, budget_s=ice_budget, site=str(ice_site), extra_args=any_rdkit_flag + ["--threads", str(N_CPU)])
                    print(f"[Stage4] ICEBERG scored {len(ICE_SCORES)} mols in {time.time() - t4:.1f}s.")
except Exception as st4_exc:
    print(f"[Warn] Stage 4 simulators skipped safely: {st4_exc!r}")

# Stage 4b: Re-rank PubChem lists with Simulators + Gated PubChem Merge/Promotion + Two-Engine Fusion
try:
    LIB_TAU, REL_TH, S_TAU, POP_TAU = 0.90, 600.0, 6.0, 5.0
    SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]

    def _rerank_same_formula(smis, keys, base_sc, forms, score_dicts, lams, top_n):
        if "rerank_multi" in globals():
            try:
                return rerank_multi(smis, keys, base_sc, forms, score_dicts, lams, top_n=top_n)
            except Exception:
                pass
        return list(range(len(smis)))

    # 1) Rerank PubChem list preserving pc_fz[0] for gate calibration
    for mid, p in PC_LISTS.items():
        if not p or not p.get("pc"):
            continue
        ice_d = ICE_SCORES.get(mid, {})
        gl_d = GL_SCORES.get(mid, {})
        if (ice_d or gl_d) and len(p["pc"]) > 1:
            p_forms = [smiles_formula(x) for x in p["pc"]]
            o = _rerank_same_formula(p["pc"], p["pc_keys"], p["pc_fz"], p_forms, [ice_d, gl_d], [1.0, 1.0], 25)
            fz0 = p["pc_fz"][0]
            p["pc"] = [p["pc"][i] for i in o]
            p["pc_keys"] = [p["pc_keys"][i] for i in o]
            p["pc_fz"] = [fz0] + [p["pc_fz"][i] for i in o][1:]

    # 2) Gated PubChem merge / S>6 & pop>=5 Rank-1 Promotion into STATE
    def _pc_merge(base_cs, pc_e, slots):
        bk = {c["key"] for c in base_cs}
        pcs = [{"smiles": s, "key": k, "formula": smiles_formula(s), "score": 0.0, "src": "pc"}
               for s, k in zip(pc_e["pc"], pc_e["pc_keys"]) if k not in bk]
        out, bi, pj = [], 0, 0
        for pos in range(1, 26):
            if pos in slots and pj < len(pcs):
                out.append(pcs[pj]); pj += 1
            elif bi < len(base_cs):
                out.append(base_cs[bi]); bi += 1
            elif pj < len(pcs):
                out.append(pcs[pj]); pj += 1
        return out

    n_pc_prom = 0
    for mid in ACTIVE_IDS:
        base_cs = STATE[mid][:25]
        p = PC_LISTS.get(mid)
        if not p or not p.get("pc") or LIB_MAX[mid] >= LIB_TAU:
            continue
        fz_top = p.get("fz_top") if p.get("fz_top") is not None else p["pc_fz"][0]
        rel = float(fz_top - p["best_pool_fz"]) if np.isfinite(p.get("best_pool_fz", float("nan"))) else 1e9
        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
        usual = _pc_merge(base_cs, p, slots)
        ev = p.get("promotion_evidence", {}).get(p["pc_keys"][0], {})
        s_val = float(ev.get("S", p.get("S", 0.0)))
        pop_val = float(ev.get("pop", p.get("top_pop", 0.0)))
        c_rel = float(ev.get("raw_fz", fz_top) - p["best_pool_fz"]) if np.isfinite(p.get("best_pool_fz", float("nan"))) else 1e9
        if (s_val > S_TAU and pop_val >= POP_TAU) or c_rel > 150.0:
            PC_PROMOTED.add(mid)
            n_pc_prom += 1
            top_item = {"smiles": p["pc"][0], "key": p["pc_keys"][0], "formula": smiles_formula(p["pc"][0]), "score": 10.0, "src": "pc_prom"}
            usual = [top_item] + [c for c in usual if c["key"] != top_item["key"]]
        STATE[mid] = usual[:25]

    # 3) Two-Engine RRF (alpha=0.6, k=3.0) + Final GLACIER same-formula rerank (CELL19_ICE=False)
    n_e2_fused = 0
    for mid in ACTIVE_IDS:
        pref_cs = STATE[mid][:25]
        e2 = ENG_LISTS.get(mid)
        if e2 and e2.get("smiles"):
            sc_map, item_map = {}, {}
            for r, c in enumerate(pref_cs, start=1):
                k = c["key"] or canonical_ik14(c["smiles"])
                if not k: continue
                sc_map[k] = sc_map.get(k, 0.0) + 1.0 / (3.0 + r)
                item_map.setdefault(k, dict(c, key=k))
            for r, (s, k) in enumerate(zip(e2["smiles"], e2["keys"]), start=1):
                if not k: continue
                sc_map[k] = sc_map.get(k, 0.0) + 0.6 / (3.0 + r)
                item_map.setdefault(k, {"smiles": s, "key": k, "formula": smiles_formula(s), "score": 0.0})
            ord_ks = sorted(sc_map, key=lambda k: -sc_map[k])[:40]
            fsm = [dict(item_map[k], score=float(sc_map[k])) for k in ord_ks]
            gl_d = GL_SCORES.get(mid, {})
            if gl_d and any(v is not None for v in gl_d.values()):
                o_gl = _rerank_same_formula(
                    [c["smiles"] for c in fsm], [c["key"] for c in fsm], [c["score"] for c in fsm],
                    [c["formula"] or smiles_formula(c["smiles"]) for c in fsm],
                    [{}, gl_d], [1.0, 1.0], len(fsm)
                )
                # exp356 Rank-1 Lock: preserve verified spectral hits and S>6/pop>=5 PubChem promotions
                if LIB_MAX[mid] >= 0.87 or mid in PC_PROMOTED:
                    o_gl = [0] + [i for i in o_gl if i != 0]
                fsm = [fsm[i] for i in o_gl]
            FUSION_OVERFLOW[mid] = [c["smiles"] for c in fsm[25:]]
            STATE[mid] = fsm[:25]
            n_e2_fused += 1

    print(f"[Stage4b] PubChem promoted={n_pc_prom} | Two-Engine RRF + GLACIER fused={n_e2_fused}")
    atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "04_v4h_fusion", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st4b_exc:
    print(f"[Warn] Stage 4b fusion skipped safely: {st4b_exc!r}")
    traceback.print_exc()

# %% [markdown]
# ## Stage 5: Fast Vectorized NIST-Clean External Spectral Library Overlay (`MassBank` + `GNPS Full`)

# %%
try:
    if time_left_s() > 1500.0:
        t5_ov = time.time()

        def clean_peaks_arr(mz, it, prec: float):
            mz = np.asarray(mz, np.float32).ravel(); it = np.asarray(it, np.float32).ravel()
            k = min(mz.size, it.size)
            if k == 0: return np.empty(0, np.float32), np.empty(0, np.float32)
            mz, it = mz[:k], it[:k]
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz <= prec + 2.0) & (it > 0.0)
            mz, it = mz[ok], it[ok]
            if mz.size == 0: return mz, it
            it = it / max(1e-9, float(it.max()))
            keep = it >= 0.005; mz, it = mz[keep], it[keep]; o = np.argsort(mz)
            return mz[o], it[o]

        def spectral_cos(mz1, it1, mz2, it2, tol=0.02):
            if mz1.size < 5 or mz2.size < 5: return 0.0, 0
            w1, w2 = np.sqrt(mz1 * it1), np.sqrt(mz2 * it2)
            n1, n2 = float(np.linalg.norm(w1)), float(np.linalg.norm(w2))
            if n1 == 0.0 or n2 == 0.0: return 0.0, 0
            w1, w2 = w1 / n1, w2 / n2
            i = j = matched = 0; dot = 0.0
            while i < mz1.size and j < mz2.size:
                d = float(mz1[i] - mz2[j])
                if abs(d) <= tol: dot += float(w1[i] * w2[j]); matched += 1; i += 1; j += 1
                elif d < 0.0: i += 1
                else: j += 1
            return dot, matched

        q_nm_all = np.sort(np.array([v for v in TARGET_MASS.values() if v > 0], dtype=np.float64))
        def in_q_window(nm_arr: np.ndarray) -> np.ndarray:
            idx = np.searchsorted(q_nm_all, nm_arr)
            ok = np.zeros(len(nm_arr), dtype=bool)
            for off in (-1, 0):
                ii = np.clip(idx + off, 0, max(0, len(q_nm_all) - 1))
                ok |= np.abs(q_nm_all[ii] - nm_arr) <= np.maximum(0.01, q_nm_all[ii] * 18e-6)
            return ok

        ext_refs = []
        mb_p = find_file("spectra.parquet")
        if mb_p is not None and len(q_nm_all) > 0:
            mb = pd.read_parquet(mb_p)
            if {"smiles", "precursor_mz", "adduct", "mzs", "intensities"}.issubset(mb.columns):
                if "is_casmi_subset" in mb.columns: mb = mb[~mb["is_casmi_subset"].fillna(False)].copy()
                if "source_library" in mb.columns: mb = mb[~mb["source_library"].astype(str).str.lower().str.contains("nist", na=False)]
                nm_arr, pol_arr = vec_neutral_mass(mb["precursor_mz"].to_numpy(np.float64), mb["adduct"].astype(str).tolist())
                for ri in np.where(in_q_window(nm_arr))[0]:
                    r = mb.iloc[ri]; smi = str(r["smiles"]); ik = canonical_ik14(smi)
                    if not ik: continue
                    mz_c, it_c = clean_peaks_arr(r["mzs"], r["intensities"], float(r["precursor_mz"]))
                    if mz_c.size >= 5: ext_refs.append((float(nm_arr[ri]), int(pol_arr[ri]), smi, ik, mz_c, it_c))

        ext_meta_p, ext_mz_p, ext_in_p = find_file("ext_meta.parquet"), find_file("ext_mz.npy"), find_file("ext_in.npy")
        if ext_meta_p and ext_mz_p and ext_in_p and len(q_nm_all) > 0:
            em = pd.read_parquet(ext_meta_p)
            lib_c = next((c for c in ["source_library", "library", "collection", "src"] if c in em.columns), None)
            keep_m = ~em[lib_c].astype(str).str.lower().str.contains("nist", na=False).to_numpy() if lib_c else np.ones(len(em), dtype=bool)
            smi_c = next((c for c in ["smiles", "normalized_smiles", "canonical_smiles"] if c in em.columns), None)
            pmz_c = next((c for c in ["precursor_mz", "pepmass"] if c in em.columns), None)
            add_c = "adduct" if "adduct" in em.columns else None
            if smi_c and pmz_c:
                em_mz, em_in = np.load(ext_mz_p, mmap_mode="r"), np.load(ext_in_p, mmap_mode="r")
                add_l = em[add_c].astype(str).tolist() if add_c else ["[M+H]+"] * len(em)
                nm_arr, pol_arr = vec_neutral_mass(em[pmz_c].to_numpy(np.float64), add_l)
                for ri in np.where(keep_m & in_q_window(nm_arr))[0]:
                    smi = str(em.iloc[ri][smi_c]); ik = canonical_ik14(smi)
                    if not ik: continue
                    mz_r, in_r = np.asarray(em_mz[ri], np.float32), np.asarray(em_in[ri], np.float32)
                    nz = mz_r > 0
                    if nz.sum() >= 5: ext_refs.append((float(nm_arr[ri]), int(pol_arr[ri]), smi, ik, mz_r[nz], in_r[nz] ** 2))

        ext_refs.sort(key=lambda x: x[0])
        ext_masses = np.array([x[0] for x in ext_refs], dtype=np.float64)
        n_t1 = 0
        test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
        for mid in ACTIVE_IDS:
            grp = test_groups.get(mid)
            if grp is None or len(ext_refs) == 0 or LIB_MAX[mid] >= 0.88:
                continue
            best_t1 = (0.0, None, None)
            for r in grp.itertuples(index=False):
                # Apply timsTOF -1.5 ppm drift correction: true exact mass ~ measured_nm * (1 - 1.5e-6)
                qm, qpol = compute_neutral_mass(r.precursor_mz, r.adduct, ppm_cal=-1.5)
                mz1, it1 = clean_peaks_arr(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if mz1.size < 5: continue
                tol_d = 0.002 + qm * 10e-6
                for ri in range(int(np.searchsorted(ext_masses, qm - tol_d, "left")), int(np.searchsorted(ext_masses, qm + tol_d, "right"))):
                    _, rpol, rsmi, rik, mz2, it2 = ext_refs[ri]
                    if rpol != qpol: continue
                    cs, n_m = spectral_cos(mz1, it1, mz2, it2, tol=0.02)
                    if n_m >= 5 and cs >= 0.86 and cs > best_t1[0]:
                        best_t1 = (cs, rik, rsmi)
            if best_t1[1] is not None and best_t1[0] > LIB_MAX[mid]:
                n_t1 += 1; LIB_MAX[mid] = max(LIB_MAX[mid], best_t1[0])
                ik_ov, smi_ov = best_t1[1], best_t1[2]
                cur = [c for c in STATE[mid] if c["key"] != ik_ov]
                cur.insert(0, {"smiles": smi_ov, "key": ik_ov, "formula": smiles_formula(smi_ov), "score": (cur[0]["score"] + 1.0) if cur else 5.0})
                STATE[mid] = cur[:25]
        print(f"[Stage5] Vectorized MassBank+GNPS indexed {len(ext_refs):,} refs | confirmed Rank-1={n_t1} in {time.time() - t5_ov:.1f}s")
        atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "05_extlib", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st5_exc:
    print(f"[Warn] Stage 5 overlay skipped safely: {st5_exc!r}")

# %% [markdown]
# ## Stage 6: Quad Neural Ensemble (`spec_v1` + `x1full` + `scorer-v2` + `spec2mol`) & Leader-Safe `V2` Consensus (`0.25 / 0.50`) + Tail Rescue

# %%
NEURAL_EVIDENCE: dict[str, dict[str, dict]] = {}  # mid -> smi -> {neural_score, neural_cos, neural_fp}
try:
    st6_budget = min(7200.0, time_left_s() - 2000.0)
    v1_pt = find_file("casmi-spectrum-model-v1/**/final_model.pt") or find_file("casmi_spectrum_model_v1/**/final_model.pt")
    x1_pt = find_file("casmi-scorer-x1full/**/final_model.pt") or find_file("casmi-scorer-x1full/final_model.pt")
    v2_pt = find_file("casmi26-scorer-v2-model/**/final_model.pt") or find_file("casmi26-scorer-v2-model/final_model.pt")
    smol_pt = find_file("casmi26-spec2mol/**/spec2mol.pt")
    bundle_dir = v1_pt.parent if v1_pt and (v1_pt.parent / "features.py").is_file() else None

    if st6_budget > 120.0 and bundle_dir is not None:
        t6 = time.time()
        pkg = "_casmi_spec_ens"
        p_mod = types.ModuleType(pkg); p_mod.__path__ = [str(bundle_dir)]; sys.modules[pkg] = p_mod
        for mn in ("features", "model"):
            sp_m = importlib.util.spec_from_file_location(f"{pkg}.{mn}", bundle_dir / f"{mn}.py")
            md_o = importlib.util.module_from_spec(sp_m); sys.modules[sp_m.name] = md_o; sp_m.loader.exec_module(md_o)
        feat_mod = sys.modules[f"{pkg}.features"]; cls_mod = sys.modules[f"{pkg}.model"].SpectrumCandidateModel

        loaded_scorers = []
        for lbl, pt_p, wt in [("v1", v1_pt, 0.35), ("x1full", x1_pt, 0.25), ("v2", v2_pt, 0.25)]:
            if pt_p is not None and pt_p.is_file():
                cfg_p = pt_p.parent / "config.json"
                if not cfg_p.is_file(): cfg_p = pt_p.parent / "config_used.json"
                if not cfg_p.is_file(): cfg_p = bundle_dir / "config.json"
                cfg = json.loads(cfg_p.read_text())
                mdl = cls_mod(cfg).to(DEVICE)
                ck = torch.load(pt_p, map_location=DEVICE, weights_only=True)
                mdl.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
                mdl.eval()
                loaded_scorers.append((lbl, mdl, cfg, wt))

        # 4th orthogonal model: SpecMol (10226-bit structure projection)
        specmol_bundle = None
        if smol_pt is not None and smol_pt.is_file() and (smol_pt.parent / "spec2mol_model.py").is_file():
            try:
                sp_dir = smol_pt.parent
                bits_10k_p = find_file("casmi26-v2-pool/**/fp_bits.npy") or find_file("fp_bits.npy")
                v3_c_p = find_file("casmi26-v3-models/**/casmi/chem.py") or find_file("casmi26-v4b-models/**/casmi/chem.py")
                if bits_10k_p and v3_c_p:
                    pkg_sm = "_casmi_spec2mol"
                    pm2 = types.ModuleType(pkg_sm); pm2.__path__ = [str(sp_dir)]; sys.modules[pkg_sm] = pm2
                    for mn in ("spec2mol_features", "spec2mol_model"):
                        sp2 = importlib.util.spec_from_file_location(f"{pkg_sm}.{mn}", sp_dir / f"{mn}.py")
                        md2 = importlib.util.module_from_spec(sp2); sys.modules[sp2.name] = md2; sp2.loader.exec_module(md2)
                    sm_feat = sys.modules[f"{pkg_sm}.spec2mol_features"]
                    sm_cls = sys.modules[f"{pkg_sm}.spec2mol_model"].SpecMol
                    ck_s = torch.load(smol_pt, map_location=DEVICE, weights_only=False)
                    sm_cfg = ck_s.get("cfg", {}) if isinstance(ck_s, dict) else {}
                    sm_mdl = sm_cls(**{k: sm_cfg[k] for k in ("d", "layers", "heads", "emb", "dropout", "nfreq") if k in sm_cfg}).to(DEVICE)
                    sm_mdl.load_state_dict(ck_s["model"] if "model" in ck_s else ck_s["state_dict"])
                    sm_mdl.eval()
                    if str(v3_c_p.parent.parent) not in sys.path: sys.path.insert(0, str(v3_c_p.parent.parent))
                    from casmi import chem as _c_raw
                    _bits_10k = np.load(bits_10k_p)
                    if len(_bits_10k) == 10226:
                        specmol_bundle = (sm_mdl, sm_feat, _c_raw, _bits_10k, 0.15)
                        print("[Stage6] Loaded 4th orthogonal neural scorer: casmi26-spec2mol!")
            except Exception as sm_exc:
                print(f"[Warn] spec2mol load skipped: {sm_exc!r}")

        if loaded_scorers:
            print(f"[Stage6] Active neural scorers ({DEVICE}): {[x[0] for x in loaded_scorers]}" + (" + spec2mol" if specmol_bundle else ""))
            fp_bits_dim = loaded_scorers[0][2]["fp_bits"]
            fp_cache: dict[str, np.ndarray] = {}
            fp10k_cache: dict[str, np.ndarray] = {}
            test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
            n_scored_mols = n_rescued = 0

            with torch.inference_mode():
                for mi, mid in enumerate(ACTIVE_IDS):
                    if time.time() - t6 > st6_budget or time_left_s() < 1600.0:
                        break
                    listed = STATE.get(mid, [])[:25]
                    grp = test_groups.get(mid)
                    if len(listed) < 2 or grp is None:
                        continue

                    # Collect outsiders from Fusion Overflow, Engine 2, Base Tail, and PubChem
                    listed_keys = {c["key"] for c in listed}
                    outsiders = []
                    for src_name, src_smis in [
                        ("fusion_overflow", FUSION_OVERFLOW.get(mid, [])),
                        ("engine2", (ENG_LISTS.get(mid) or {}).get("smiles", [])),
                        ("main_tail", BASE_TAIL.get(mid, [])),
                        ("pubchem", (PC_LISTS.get(mid) or {}).get("pc", [])),
                    ]:
                        for osmi in src_smis:
                            if len(outsiders) >= 12: break
                            ok_ik = canonical_ik14(osmi)
                            if ok_ik and ok_ik not in listed_keys:
                                listed_keys.add(ok_ik)
                                outsiders.append({"smiles": osmi, "key": ok_ik, "formula": smiles_formula(osmi), "score": 0.0, "out_src": src_name})

                    all_cands = listed + outsiders
                    records = []
                    for r in grp.itertuples(index=False):
                        try:
                            pk, n_pk = feat_mod.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, loaded_scorers[0][2]["max_peaks"])
                            if n_pk < loaded_scorers[0][2]["min_peaks"]: continue
                            m_v, a_v = feat_mod.metadata(r.precursor_mz, r.adduct, r.ionization_mode, getattr(r, "collision_energy_ev", None))
                            records.append((pk, n_pk, m_v, a_v))
                        except Exception:
                            continue
                    if not records:
                        continue

                    fps, valid_idx = [], []
                    for ci, c in enumerate(all_cands):
                        s = c["smiles"]
                        if s not in fp_cache:
                            try: fp_cache[s] = feat_mod.structure(s, fp_bits_dim)[-1]
                            except Exception: fp_cache[s] = None
                        if fp_cache[s] is not None:
                            fps.append(fp_cache[s]); valid_idx.append(ci)
                    if len(valid_idx) < 2:
                        continue

                    F_t = torch.tensor(np.stack(fps), device=DEVICE, dtype=torch.float32)
                    x_t = torch.tensor(np.stack([v[0] for v in records]), device=DEVICE)
                    l_t = torch.tensor([v[1] for v in records], device=DEVICE, dtype=torch.long)
                    m_t = torch.tensor(np.stack([v[2] for v in records]), device=DEVICE)
                    a_t = torch.tensor([v[3] for v in records], device=DEVICE, dtype=torch.long)

                    # Compute listed candidate std/mean separately for clean z-normalization
                    z_ens = np.zeros(len(valid_idx), dtype=np.float64)
                    cos_ens = np.zeros(len(valid_idx), dtype=np.float64)
                    fp_ens = np.zeros(len(valid_idx), dtype=np.float64)
                    w_sum = 0.0
                    n_valid_listed = sum(1 for vi in valid_idx if vi < len(listed))
                    for _, mdl, cfg, wt in loaded_scorers:
                        M_t = mdl.encode_molecules(F_t)
                        Z_t, P_t = mdl.encode_spectra(x_t, l_t, m_t, a_t)
                        cos_m = (Z_t @ M_t.T).cpu().numpy()
                        fps_m = (P_t @ F_t.T / cfg["fp_bits"]).cpu().numpy()
                        comb = (cos_m / cfg["temperature"] + cfg["fp_score_weight"] * fps_m).mean(axis=0)
                        ref_slice = comb[:n_valid_listed] if n_valid_listed >= 2 else comb
                        sd = float(ref_slice.std())
                        if sd > 1e-8:
                            z_ens += wt * ((comb - ref_slice.mean()) / sd)
                            cos_ens += wt * cos_m.mean(axis=0)
                            fp_ens += wt * fps_m.mean(axis=0)
                            w_sum += wt

                    if specmol_bundle is not None:
                        sm_mdl, sm_feat, c_raw, bits_10k, sm_wt = specmol_bundle
                        try:
                            sm_recs = []
                            for r in grp.itertuples(index=False):
                                sp_t = sm_feat.spectrum(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct, r.ionization_mode, getattr(r, "collision_energy_ev", None))
                                if sp_t is not None: sm_recs.append(sp_t)
                            if sm_recs:
                                fp10s, sm_ok = [], True
                                for ci in valid_idx:
                                    s = all_cands[ci]["smiles"]
                                    if s not in fp10k_cache:
                                        rfp = c_raw.raw_fingerprint(s)
                                        fp10k_cache[s] = rfp[bits_10k].astype(np.float32) if rfp is not None else None
                                    if fp10k_cache[s] is None: fp10s.append(np.zeros(10226, np.float32))
                                    else: fp10s.append(fp10k_cache[s])
                                F10 = torch.tensor(np.stack(fp10s), device=DEVICE, dtype=torch.float32)
                                px = torch.tensor(np.stack([v[0].astype(np.float32) for v in sm_recs]), device=DEVICE, dtype=torch.float32)
                                npk = torch.tensor([v[1] for v in sm_recs], device=DEVICE, dtype=torch.long)
                                mt = torch.tensor(np.stack([v[2] for v in sm_recs]), device=DEVICE, dtype=torch.float32)
                                ad_s = torch.tensor([v[3] for v in sm_recs], device=DEVICE, dtype=torch.long)
                                M10 = sm_mdl.encode_molecules(F10)
                                Z10, _ = sm_mdl.encode_spectra(px, npk, mt, ad_s)
                                sc_sm = ((Z10 @ M10.T) * sm_mdl.scale()).cpu().numpy().mean(axis=0)
                                ref_sm = sc_sm[:n_valid_listed] if n_valid_listed >= 2 else sc_sm
                                sd_sm = float(ref_sm.std())
                                if sd_sm > 1e-8:
                                    z_ens += sm_wt * ((sc_sm - ref_sm.mean()) / sd_sm)
                                    w_sum += sm_wt
                        except Exception:
                            pass

                    if w_sum <= 0.0:
                        continue
                    z_ens /= w_sum; cos_ens /= w_sum; fp_ens /= w_sum
                    ev_map = {}
                    for pos_v, ci in enumerate(valid_idx):
                        ev_map[all_cands[ci]["smiles"]] = dict(
                            neural_score=float(z_ens[pos_v]), neural_cos=float(cos_ens[pos_v]), neural_fp=float(fp_ens[pos_v]),
                            out_src=all_cands[ci].get("out_src", ""), obj=all_cands[ci]
                        )
                    NEURAL_EVIDENCE[mid] = ev_map

                    # V2 Two-Pass Leader-Safe Consensus (picks Rank 1 FIRST with w_top, then Ranks 2+ with w_mid=0.50!)
                    listed_sc = [ev_map.get(c["smiles"], {}).get("neural_score", -9.0) for c in listed]
                    n_list = len(listed)
                    order_n = np.argsort(-np.asarray(listed_sc), kind="stable")
                    nr_arr = np.empty(n_list, dtype=np.int64)
                    nr_arr[order_n] = np.arange(1, n_list + 1)

                    w_top = 0.05 if LIB_MAX[mid] >= 0.87 else 0.25
                    w_mid = 0.50
                    b_ranks = np.arange(1, n_list + 1, dtype=np.float64)
                    s_top_pass = 1.0 / (3.0 + b_ranks) + w_top / (3.0 + nr_arr)
                    lead_idx = int(np.argsort(-s_top_pass, kind="stable")[0])
                    s_mid_pass = 1.0 / (3.0 + b_ranks) + w_mid / (3.0 + nr_arr)
                    rest_idx = [int(i) for i in np.argsort(-s_mid_pass, kind="stable") if int(i) != lead_idx]
                    new_order = [lead_idx] + rest_idx
                    reordered = [dict(listed[i], score=float(ev_map.get(listed[i]["smiles"], {}).get("neural_score", -9.0))) for i in new_order]

                    # V3-style 3-slot tail rescue from outsider candidates
                    if outsiders and len(reordered) >= 5:
                        k_tail = min(3, len(reordered) - 2)
                        free_slots = max(0, 25 - len(reordered))
                        head = reordered[:-k_tail]
                        pool_tail = [(ev_map.get(c["smiles"], {}).get("neural_score", -9.0), 0, c) for c in reordered[-k_tail:]]
                        for oc in outsiders:
                            if oc["smiles"] in ev_map:
                                pool_tail.append((ev_map[oc["smiles"]]["neural_score"], 1, oc))
                        pool_tail.sort(key=lambda t: (-t[0], t[1]))
                        chosen = pool_tail[:k_tail + free_slots]
                        n_rescued += sum(t[1] for t in chosen)
                        reordered = (head + [dict(t[2], score=float(t[0])) for t in chosen])[:25]

                    STATE[mid] = reordered
                    n_scored_mols += 1

            print(f"[Stage6] Quad Neural V2 scored {n_scored_mols}/{len(ACTIVE_IDS)} mols | tail_rescued={n_rescued} in {time.time() - t6:.1f}s")
            atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "06_neural_v2", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st6_exc:
    print(f"[Warn] Stage 6 Quad Neural skipped cleanly: {st6_exc!r}")
    traceback.print_exc()

# %% [markdown]
# ## Stage 7: `Parallax` Physical Fragmentation Consensus + `FRNet` (Ranks 4–25)

# %%
# 7A: FRNet strictly on Ranks 4-25 (top-3 completely locked!)
try:
    fr_pt = find_file("fr_model.pt")
    if time_left_s() > 1200.0 and fr_pt is not None and (fr_pt.parent / "fragfeat.py").is_file():
        t7a = time.time()
        sys.path.insert(0, str(fr_pt.parent))
        import fragfeat
        from model import FRNet
        fr_ckpt = torch.load(fr_pt, map_location=DEVICE, weights_only=False)
        fr_args = fr_ckpt.get("args", {}) if isinstance(fr_ckpt, dict) else {}
        if not isinstance(fr_args, dict) and hasattr(fr_args, "__dict__"): fr_args = vars(fr_args)
        fr_kw = {k: fr_args[k] for k in ("d", "layers", "peak_layers", "no_frag") if isinstance(fr_args, dict) and k in fr_args}
        fr_model = FRNet(**fr_kw).to(DEVICE)
        fr_state = fr_ckpt.get("state") or fr_ckpt.get("state_dict") or fr_ckpt.get("model") or fr_ckpt if isinstance(fr_ckpt, dict) else fr_ckpt
        if isinstance(fr_state, dict) and "model" in fr_state and isinstance(fr_state["model"], dict): fr_state = fr_state["model"]
        fr_model.load_state_dict(fr_state); fr_model.eval(); fragfeat.warmup()
        sys.path.pop(0); sys.modules.pop("model", None)

        test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
        n_fr = 0
        for mid in ACTIVE_IDS:
            if time_left_s() < 1000.0: break
            cur = STATE[mid]; grp = test_groups.get(mid)
            if len(cur) <= 4 or grp is None: continue
            sp_list = []
            for r in grp.itertuples(index=False):
                mz = np.asarray(r.ms2_mzs, np.float64).ravel(); it = np.asarray(r.ms2_normalized_intensities, np.float64).ravel()
                if mz.size >= 2 and it.size >= 2:
                    pol = -1 if ("neg" in str(r.ionization_mode).lower() or str(r.adduct).endswith("-")) else 1
                    sp_list.append(dict(mz=mz, it=it, adduct=str(r.adduct), mode=pol, prec=float(r.precursor_mz)))
            if not sp_list: continue
            ms = fragfeat.merge_spectra(sp_list)
            if ms is None or len(ms["mz"]) < 3: continue
            qtab = fragfeat.query_table(ms); tail = cur[3:25]
            feats, f_idx = [], []
            for ti, c in enumerate(tail):
                f = fragfeat.featurize(ms, qtab, c["smiles"])
                if f is not None: feats.append(f); f_idx.append(ti)
            if len(feats) < 2: continue
            P = max(len(f["peak_x"]) for f in feats)
            peak_x = torch.zeros((len(feats), P, 7), dtype=torch.float32, device=DEVICE)
            peak_mask = torch.zeros((len(feats), P), dtype=torch.bool, device=DEVICE)
            edges, e_cats, e_xs, graphs, n_off = [], [], [], [], 0
            for gi, f in enumerate(feats):
                nn_ = len(f["node_cat"])
                if len(f["edge"]) > 0:
                    edges.append(torch.as_tensor(f["edge"], dtype=torch.long) + n_off)
                    e_cats.append(torch.as_tensor(f["edge_cat"], dtype=torch.long))
                    e_xs.append(torch.as_tensor(f["edge_x"], dtype=torch.float32))
                graphs.append(torch.full((nn_,), gi, dtype=torch.long))
                pk_len = len(f["peak_x"]); peak_x[gi, :pk_len] = torch.as_tensor(f["peak_x"], dtype=torch.float32); peak_mask[gi, :pk_len] = True
                n_off += nn_
            batch_d = {
                "node_cat": torch.cat([torch.as_tensor(f["node_cat"], dtype=torch.long) for f in feats]).to(DEVICE),
                "node_x": torch.cat([torch.as_tensor(f["node_x"], dtype=torch.float32) for f in feats]).to(DEVICE),
                "edge": torch.cat(edges).to(DEVICE) if edges else torch.zeros((0, 2), dtype=torch.long, device=DEVICE),
                "edge_cat": torch.cat(e_cats).to(DEVICE) if e_cats else torch.zeros((0, 3), dtype=torch.long, device=DEVICE),
                "edge_x": torch.cat(e_xs).to(DEVICE) if e_xs else torch.zeros((0, 4), dtype=torch.float32, device=DEVICE),
                "peak_x": peak_x, "peak_mask": peak_mask,
                "glob_x": torch.as_tensor(np.stack([f["glob_x"] for f in feats]), dtype=torch.float32, device=DEVICE),
                "graph": torch.cat(graphs).to(DEVICE), "n_graphs": len(feats),
            }
            with torch.inference_mode(): fr_raw = fr_model(batch_d).cpu().numpy()
            fr_z = (fr_raw - fr_raw.mean()) / max(1e-6, float(fr_raw.std()))
            ord_s = {ti: float(-(ti + 4)) for ti in range(len(tail))}
            for pos_i, zv in zip(f_idx, fr_z): ord_s[pos_i] += 3.0 * float(zv)
            STATE[mid] = cur[:3] + [tail[ti] for ti, _ in sorted(ord_s.items(), key=lambda kv: kv[1], reverse=True)] + cur[25:]
            n_fr += 1
        print(f"[Stage7a] FRNet Ranks 4-25 reranked {n_fr} mols in {time.time() - t7a:.1f}s")
except Exception as st7a_exc:
    print(f"[Warn] Stage 7a FRNet skipped cleanly: {st7a_exc!r}")

# 7B: Parallax Physical Fragmentation Rescorer (w1=1.0, w2=0.6, tol=0.005, linear, h_shifts=-2..+3)
try:
    if time_left_s() > 400.0 and NEURAL_EVIDENCE:
        t7b = time.time()
        FRAG_SRC = '''import numpy as np
AMU = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196, "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668, "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213}
H = AMU["H"]; E = 0.00054857990; PROTON = H - E; NH4 = AMU["N"] + 4 * H; FORMATE = AMU["C"] + 2 * H + 2 * AMU["O"]
CARRIERS = {"[M+H]+": (PROTON,), "[M-H2O+H]+": (PROTON,), "[M-2H2O+H]+": (PROTON,), "[M+NH4]+": (PROTON, NH4 - E), "[M+Na]+": (PROTON, AMU["Na"] - E), "[M+K]+": (PROTON, AMU["K"] - E), "[M-H]-": (-PROTON,), "[M-H2O-H]-": (-PROTON,), "[M+CH2O2-H]-": (-PROTON, FORMATE - PROTON), "[M+Cl]-": (-PROTON, AMU["Cl"] + E)}
DEFAULT_CFG = dict(w1=1.0, w2=0.6, intensity="linear", tol=0.005, h_shifts=(-2, -1, 0, 1, 2, 3), max_breaks=2, max_bonds_2=100)
BASELINE_CFG = dict(DEFAULT_CFG, w2=1.0, intensity="sqrt", tol=0.01, h_shifts=(-2, -1, 0, 1, 2))

def _find(parent, a):
    while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
    return a

def _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, k):
    for a in range(n): parent[a] = a; acc[a] = 0.0
    ncomp = n
    for e in range(ea.shape[0]):
        if removed[e]: continue
        ra = _find(parent, ea[e]); rb = _find(parent, eb[e])
        if ra != rb: parent[ra] = rb; ncomp -= 1
    if ncomp < 2: return cnt
    for a in range(n): acc[_find(parent, a)] += w[a]
    for a in range(n):
        if parent[a] == a: out_m[cnt] = acc[a]; out_k[cnt] = k; cnt += 1
    return cnt

def _enumerate(n, w, ea, eb, max_breaks, base_components):
    nb = ea.shape[0]; n2 = nb * (nb - 1) // 2 if max_breaks >= 2 else 0
    cap = base_components + (base_components + 1) * nb + (base_components + 2) * n2
    out_m = np.empty(cap, np.float64); out_k = np.empty(cap, np.int8)
    parent = np.empty(n, np.int64); acc = np.empty(n, np.float64); removed = np.zeros(nb, np.bool_); cnt = 0
    for i in range(nb):
        removed[i] = True; cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 1)
        if max_breaks >= 2:
            for j in range(i + 1, nb):
                removed[j] = True; cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 2); removed[j] = False
        removed[i] = False
    return out_m[:cnt], out_k[:cnt]

try:
    from numba import njit
    _find = njit(cache=True, nogil=True)(_find)
    _emit_components = njit(cache=True, nogil=True)(_emit_components)
    _enumerate = njit(cache=True, nogil=True)(_enumerate)
except Exception:
    pass

def fragment_levels(smi, max_breaks=2, max_bonds_2=100):
    from rdkit import Chem
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None or m.GetNumAtoms() == 0: return None
    pt = Chem.GetPeriodicTable(); w = np.empty(m.GetNumAtoms(), np.float64)
    for a in m.GetAtoms(): w[a.GetIdx()] = AMU.get(a.GetSymbol(), pt.GetMostCommonIsotopeMass(a.GetSymbol())) + a.GetTotalNumHs() * H
    ea = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()], np.int64); eb = np.array([b.GetEndAtomIdx() for b in m.GetBonds()], np.int64)
    npieces = len(Chem.GetMolFrags(m)); nb = len(ea); mb = 1 if (max_breaks >= 2 and nb > max_bonds_2) else max_breaks
    l0 = np.unique(np.concatenate([[w.sum()], [w[list(ix)].sum() for ix in Chem.GetMolFrags(m)]])) if npieces > 1 else np.array([w.sum()])
    if nb == 0: return [l0] + [np.zeros(0) for _ in range(max_breaks)]
    fm, fk = _enumerate(len(w), w, ea, eb, mb, npieces)
    fm = np.concatenate([l0, fm]); fk = np.concatenate([np.zeros(len(l0), np.int8), fk])
    key = np.round(fm, 5); order = np.lexsort((fk, key)); key, fm, fk = key[order], fm[order], fk[order]
    first = np.ones(len(key), bool); first[1:] = key[1:] != key[:-1]; fm, fk = fm[first], fk[first]
    return [np.sort(fm[fk == k]) for k in range(max_breaks + 1)]

def _prep_spec(s, c):
    mz, it = np.asarray(s["mz"], np.float64).ravel(), np.asarray(s["it"], np.float64).ravel()
    n = min(len(mz), len(it)); mz, it = mz[:n], it[:n]; ok = np.isfinite(mz) & np.isfinite(it) & (it > 0); mz, it = mz[ok], it[ok]
    if len(mz) == 0: return None
    iw = it if c["intensity"] == "linear" else np.sqrt(it); tot = iw.sum()
    if not tot > 0: return None
    car = CARRIERS.get(s.get("adduct"), (PROTON,) if (s.get("mode", 1) or 1) > 0 else (-PROTON,))
    shifts = np.array([cr + dh * H for cr in car for dh in c["h_shifts"]])
    return iw / tot, (mz[None, :] - shifts[:, None]).ravel(), len(shifts), len(mz)

def score_molecule(spectra, cands, cfg=None, cache=None):
    c = DEFAULT_CFG if cfg is None else cfg; cache = {} if cache is None else cache
    weights = [1.0, float(c["w1"]), float(c["w2"])]; preps = [p for p in (_prep_spec(s, c) for s in spectra) if p is not None]; tol = float(c["tol"])
    out = []
    for smi in cands:
        if smi not in cache:
            try: cache[smi] = fragment_levels(smi, c["max_breaks"], c["max_bonds_2"])
            except Exception: cache[smi] = None
        lv = cache[smi]
        if lv is None: out.append(None); continue
        if not preps: out.append(0.0); continue
        sc_l = []
        for iw, q, ns, npk in preps:
            best = np.zeros(npk)
            for arr, wt in zip(lv, weights):
                if len(arr) == 0 or wt <= 0: continue
                hit = (np.searchsorted(arr, q + tol, "right") > np.searchsorted(arr, q - tol, "left")).reshape(ns, npk).any(axis=0)
                best = np.where(hit & (wt > best), wt, best)
            sc_l.append(float(iw @ best))
        out.append(float(np.mean(sc_l)))
    return out
'''
        (TMP_CACHE / "frag_rescore.py").write_text(FRAG_SRC, encoding="utf-8")
        if str(TMP_CACHE) not in sys.path:
            sys.path.insert(0, str(TMP_CACHE))
        import frag_rescore as frag
        frag.fragment_levels("CCOC(=O)c1ccccc1O")

        frag_cache = {}
        test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
        n_px_top1 = n_px_swaps = n_px_tail = 0

        for mid in ACTIVE_IDS:
            if time_left_s() < 300.0: break
            cur = STATE.get(mid, [])
            ev_map = NEURAL_EVIDENCE.get(mid)
            grp = test_groups.get(mid)
            if len(cur) < 3 or not ev_map or grp is None or mid in PC_PROMOTED:
                continue
            anchor = smiles_formula(cur[0]["smiles"])
            if not anchor: continue

            # Select up to 12 diverse collision-energy buckets
            by_b = defaultdict(list)
            for r in grp.itertuples(index=False):
                mz = np.asarray(r.ms2_mzs, float).ravel(); it = np.asarray(r.ms2_normalized_intensities, float).ravel()
                k = min(len(mz), len(it)); mz, it = mz[:k], it[:k]
                good = np.isfinite(mz) & np.isfinite(it) & (it > 0)
                if good.sum() < 5: continue
                ord_p = np.argsort(it[good])[-120:]
                e_v = extract_ce_mean(getattr(r, "collision_energy_ev", None))
                pol = 1 if str(r.ionization_mode).lower().startswith("pos") else -1
                by_b[(str(r.adduct), round(e_v / 10.0))].append((int(good.sum()), dict(mz=mz[good][ord_p], it=it[good][ord_p], adduct=str(r.adduct), prec=float(r.precursor_mz), mode=pol)))
            specs_px = [v for bk in sorted(by_b) for _, v in sorted(by_b[bk], key=lambda x: -x[0])[:2]][:12]
            if len(specs_px) < 2: continue

            smis_list = [c["smiles"] for c in cur]
            cand_px = list(smis_list[:min(12, len(cur))])
            cur_keys = {c["key"] for c in cur}
            outs_rows = []
            for osmi, oev in ev_map.items():
                if oev.get("out_src") and canonical_ik14(osmi) not in cur_keys and smiles_formula(osmi) == anchor:
                    cand_px.append(osmi); outs_rows.append(oev["obj"])
                    if len(outs_rows) >= 8: break

            opt = np.asarray([np.nan if v is None else v for v in frag.score_molecule(specs_px, cand_px, cache=frag_cache)], float)
            old = np.asarray([np.nan if v is None else v for v in frag.score_molecule(specs_px, cand_px, cfg=frag.BASELINE_CFG, cache=frag_cache)], float)
            if not np.isfinite(opt).all() or not np.isfinite(old).all(): continue
            chunks = [specs_px[i:i + 2] for i in range(0, len(specs_px), 2)]
            energy = np.array([[np.nan if v is None else v for v in frag.score_molecule(ch, cand_px, cache=frag_cache)] for ch in chunks], float)
            pos_px = {s: i for i, s in enumerate(cand_px)}

            leader = cur[0]["smiles"]; lp = pos_px[leader]
            neu_vals = np.array([ev_map[s]["neural_score"] for s in smis_list if s in ev_map], float)
            nsd = max(float(neu_vals.std()) if len(neu_vals) else 1.0, 1e-6)
            e2_smis = (ENG_LISTS.get(mid) or {}).get("smiles", [])[:5]
            pc_smis = (PC_LISTS.get(mid) or {}).get("pc", [])[:5]
            bt_smis = BASE_TAIL.get(mid, [])[:5]

            res_cur = list(cur)
            if LIB_MAX[mid] < 0.87 and len(specs_px) >= 3 and leader in ev_map:
                contenders = []
                lead_ev = ev_map[leader]
                for c_item in cur[1:min(6, len(cur))]:
                    s = c_item["smiles"]
                    if s not in ev_map or smiles_formula(s) != anchor: continue
                    j = pos_px[s]; ev_c = ev_map[s]
                    if not np.isfinite(opt[j]) or opt[j] < 0.27: continue
                    margin = float(opt[j] - opt[lp]); oldm = float(old[j] - old[lp])
                    if margin < 0.095 or oldm < 0.028 or (energy[:, j] > energy[:, lp] + 0.025).mean() < 0.70: continue
                    nmargin = (ev_c["neural_score"] - lead_ev["neural_score"]) / nsd
                    if nmargin < 0.23 or ev_c["neural_cos"] < lead_ev["neural_cos"] + 0.003 or ev_c["neural_fp"] < lead_ev["neural_fp"] - 0.012: continue
                    supports = int(s in e2_smis) + int(s in pc_smis) + int(s in bt_smis)
                    sim_vote = 0
                    for d_sim in (ICE_SCORES.get(mid, {}), GL_SCORES.get(mid, {})):
                        sa, sb = d_sim.get(s), d_sim.get(leader)
                        if sa is not None and sb is not None:
                            sim_vote += (1 if sa >= sb else (-1 if sa < sb - 0.35 else 0))
                    if (supports < 1 and sim_vote < 1) or sim_vote <= -1: continue
                    contenders.append((margin + 0.05 * nmargin + 0.025 * sim_vote + 0.01 * supports, c_item))
                if contenders:
                    _, win_c = max(contenders, key=lambda x: x[0])
                    res_cur = [win_c] + [c for c in res_cur if c["key"] != win_c["key"]]
                    n_px_top1 += 1

            swaps = 0
            for idx_i in range(2, min(11, len(res_cur))):
                ps, cs = res_cur[idx_i - 1]["smiles"], res_cur[idx_i]["smiles"]
                if smiles_formula(ps) != smiles_formula(cs) or ps not in pos_px or cs not in pos_px or ps not in ev_map or cs not in ev_map:
                    continue
                j, k = pos_px[cs], pos_px[ps]
                if opt[j] - opt[k] < 0.085 or old[j] - old[k] < 0.015 or (energy[:, j] > energy[:, k] + 0.010).mean() < 0.65:
                    continue
                if ev_map[cs]["neural_score"] < ev_map[ps]["neural_score"] - 0.08 * nsd:
                    continue
                res_cur[idx_i - 1], res_cur[idx_i] = res_cur[idx_i], res_cur[idx_i - 1]
                swaps += 1
                if swaps >= 2: break
            n_px_swaps += swaps

            if outs_rows and len(res_cur) == 25 and res_cur[-1]["smiles"] in pos_px and res_cur[-1]["smiles"] in ev_map:
                lp_t = pos_px[res_cur[-1]["smiles"]]; ev_last = ev_map[res_cur[-1]["smiles"]]
                elig = []
                for oc in outs_rows:
                    osmi = oc["smiles"]; j = pos_px[osmi]; ev_o = ev_map.get(osmi)
                    if not ev_o or not np.isfinite(opt[j]) or opt[j] < 0.28: continue
                    fm = float(opt[j] - opt[lp_t])
                    if fm < 0.065 or old[j] - old[lp_t] < 0.02 or (energy[:, j] > energy[:, lp_t] + 0.01).mean() < 0.65: continue
                    if ev_o["neural_score"] < ev_last["neural_score"] + 0.22 * nsd or ev_o["neural_cos"] <= ev_last["neural_cos"] or ev_o["neural_fp"] <= ev_last["neural_fp"]:
                        continue
                    sup = int(osmi in e2_smis) + int(osmi in pc_smis) + int(osmi in bt_smis)
                    elig.append((fm + 0.015 * sup, oc))
                if elig:
                    res_cur[-1] = max(elig, key=lambda q: q[0])[1]
                    n_px_tail += 1
            STATE[mid] = res_cur
            if len(frag_cache) > 35000: frag_cache.clear()
        print(f"[Stage7b] Parallax Physical overlay: top1_moves={n_px_top1}, swaps={n_px_swaps}, tail={n_px_tail} in {time.time() - t7b:.1f}s")
    atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "07_parallax_frnet", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st7b_exc:
    print(f"[Warn] Stage 7b Parallax skipped safely: {st7b_exc!r}")

# %% [markdown]
# ## Stage 8: `VT0` Tail Padding + `UNIQ 1.1` (Rank-2 Hedge & SINK) + `E180X` Synthetic Demotion + Invariants

# %%
try:
    t8 = time.time()
    # 1) VT0 tail padding ONLY for underfilled rows (< 25 candidates), using -1.5 ppm drift-corrected mass
    vt_mass_p, vt_smi_p = find_file("vt_mass.npy"), find_file("vt_smiles.npy")
    if vt_mass_p and vt_smi_p and time_left_s() > 180.0:
        vt_m, vt_s = np.load(vt_mass_p, mmap_mode="r"), np.load(vt_smi_p, mmap_mode="r")
        n_vt = 0
        for mid in ACTIVE_IDS:
            if len(STATE[mid]) >= 25 or TARGET_MASS.get(mid, 0.0) <= 0:
                continue
            qm_cal = TARGET_MASS[mid] * (1.0 - 1.5e-6)
            tol = max(0.004, qm_cal * 10e-6)
            lo, hi = int(np.searchsorted(vt_m, qm_cal - tol, "left")), int(np.searchsorted(vt_m, qm_cal + tol, "right"))
            seen_k = {c["key"] for c in STATE[mid]}
            added = 0
            for vi in range(lo, min(hi, lo + 30)):
                rs = vt_s[vi]
                smi = rs.decode("utf-8", errors="ignore") if isinstance(rs, (bytes, np.bytes_)) else str(rs)
                ck = canonical_ik14(smi)
                if ck and ck not in seen_k:
                    seen_k.add(ck)
                    STATE[mid].append({"smiles": smi, "key": ck, "formula": smiles_formula(smi), "score": -10.0 - added})
                    added += 1
                if len(STATE[mid]) >= 25:
                    break
            if added:
                n_vt += 1
        print(f"[Stage8a] VT0 padded tail for {n_vt} mols")

    # 2) UNIQ 1.1: Rank-2 hedge (swap [0]<->[1]) gated by owner LIB_MAX >= 0.60 & lead >= 0.05 + SINK (>= 0.85)
    claims = defaultdict(list)
    hedged = set()
    n_uniq_swap = n_uniq_sink = 0
    for _rnd in range(3):
        claims.clear()
        for mid in ACTIVE_IDS:
            if STATE[mid]:
                claims[STATE[mid][0]["key"]].append(mid)
        moved_r = 0
        for k14, claimants in sorted(claims.items()):
            if len(claimants) <= 1:
                continue
            scores_u = {m: float(LIB_MAX[m]) for m in claimants}
            owner = max(claimants, key=lambda m: (scores_u[m], float(STATE[m][0].get("score", 0.0)), m))
            if scores_u[owner] < 0.60:
                continue
            for m_loser in claimants:
                if m_loser == owner or m_loser in PC_PROMOTED or len(STATE[m_loser]) < 2:
                    continue
                if scores_u[owner] - scores_u[m_loser] >= 0.05:
                    STATE[m_loser][0], STATE[m_loser][1] = STATE[m_loser][1], STATE[m_loser][0]
                    hedged.add((m_loser, k14))
                    n_uniq_swap += 1
                    moved_r += 1
        if not moved_r:
            break

    strong_owners = {}
    claims_final = defaultdict(list)
    for mid in ACTIVE_IDS:
        if STATE[mid]:
            claims_final[STATE[mid][0]["key"]].append(mid)
    for k14, ms in claims_final.items():
        if len(ms) == 1 and LIB_MAX[ms[0]] >= 0.85:
            strong_owners[k14] = (ms[0], float(LIB_MAX[ms[0]]))
    for mid in ACTIVE_IDS:
        if len(STATE[mid]) < 3:
            continue
        drop_idx = [
            pos for pos in range(1, len(STATE[mid]))
            if STATE[mid][pos]["key"] in strong_owners
            and strong_owners[STATE[mid][pos]["key"]][0] != mid
            and (mid, STATE[mid][pos]["key"]) not in hedged
            and (strong_owners[STATE[mid][pos]["key"]][1] - LIB_MAX[mid]) >= 0.10
        ]
        if drop_idx:
            drop_set = set(drop_idx)
            STATE[mid] = [STATE[mid][i] for i in range(len(STATE[mid])) if i not in drop_set] + [STATE[mid][i] for i in drop_idx]
            n_uniq_sink += len(drop_idx)
    print(f"[Stage8b] UNIQ 1.1 hedged {n_uniq_swap} Rank-1 collisions (Rank-2 swap) | sunk {n_uniq_sink} tail shadows")

    # 3) E180X: Synthetic screening collection (enveda-180 absent from NP collections) demotion (+0.014 LB verified)
    try:
        tr_meta_df = pq.read_table(TRAIN_PATH, columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
        e180_set = set(tr_meta_df.loc[tr_meta_df["ingest_lib"] == "enveda-180", "inchikey14"].dropna().astype(str))
        other_set = set(tr_meta_df.loc[~tr_meta_df["ingest_lib"].isin(["enveda-180", "enveda-np-examples"]), "inchikey14"].dropna().astype(str))
        nat_set = set()
        pm_p = find_file("casmi26-v2-pool/**/pool_meta.parquet") or find_file("pool_meta.parquet")
        if pm_p is not None:
            pm_df = pq.read_table(pm_p, columns=["key", "src"]).to_pandas()
            nat_set |= set(pm_df.loc[pm_df["src"] >= 2, "key"].dropna().astype(str))
        np_t_p = find_file("natural_products.parquet")
        if np_t_p is not None:
            np_cols = _arrow_col_names(np_t_p)
            np_df = pq.read_table(np_t_p, columns=[c for c in ("ik14", "scorer_key") if c in np_cols]).to_pandas()
            for col_n in np_df.columns:
                nat_set |= set(np_df[col_n].dropna().astype(str))
        if nat_set and (e180_set or other_set):
            tier_a = e180_set - nat_set
            tier_b = (other_set - e180_set) - nat_set
            n_ex_moves = n_ex_r1 = 0
            for mid in ACTIVE_IDS:
                cur = STATE[mid]
                if len(cur) < 2 or LIB_MAX[mid] >= 0.87:
                    continue
                is_a = [c["key"] in tier_a for c in cur]
                is_b = [(c["key"] not in tier_a) and (c["key"] in tier_b) for c in cur]
                if not any(is_a) and not any(is_b):
                    continue
                head_i = [] if is_a[0] else [0]
                rest_i = list(range(len(cur)))[1:] if head_i else list(range(len(cur)))
                ord_ex = head_i + [i for i in rest_i if not is_a[i] and not is_b[i]] + [i for i in rest_i if is_b[i]] + [i for i in rest_i if is_a[i]]
                new_cur = [cur[i] for i in ord_ex]
                if new_cur != cur:
                    n_ex_moves += 1
                    if new_cur[0]["key"] != cur[0]["key"]:
                        n_ex_r1 += 1
                    STATE[mid] = new_cur
            print(f"[Stage8c] E180X synthetic demotion: tierA={len(tier_a):,}, tierB={len(tier_b):,}, moved={n_ex_moves} (rank1={n_ex_r1})")
    except Exception as ex_exc:
        print(f"[Warn] E180X skipped safely: {ex_exc!r}")
except Exception as st8_exc:
    print(f"[Warn] Stage 8 cleanup skipped safely: {st8_exc!r}")

atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "final", extra_fallback=NP_FALLBACK_SMIS)

# Verify submission format & tautomer-canonical InChIKey14 uniqueness invariants
_final_sub = pd.read_csv(SUB_PATH, dtype=str, keep_default_na=False)
assert len(_final_sub) == len(SAMPLE_IDS) and _final_sub["molecule_id"].tolist() == SAMPLE_IDS
_dup_ik = 0
_bad_sci = 0
for _row_s in _final_sub["smiles"]:
    _parts = _row_s.split(";")
    assert 1 <= len(_parts) <= 25
    if any(not is_scientifically_valid_smiles(x) for x in _parts):
        _bad_sci += 1
    _iks = [canonical_ik14(x) for x in _parts]
    if len(_iks) != len(set(_iks)) or any(not k for k in _iks):
        _dup_ik += 1
assert _bad_sci == 0, f"Invalid/salt/radical SMILES found on {_bad_sci} rows"
assert _dup_ik == 0, f"Duplicate/invalid canonical InChIKey14 found on {_dup_ik} rows"
print(f"[Invariant Check] OK: {len(_final_sub)} rows, 0 invalid/salt/radical SMILES, 0 duplicate RDKit 2026.03.3 IK14s!")

# Clean heavy temporary caches so /kaggle/working only retains lightweight outputs
shutil.rmtree(TMP_CACHE, ignore_errors=True)
print(f"[DONE] Enveda CASMI 2026 v12 Full-Capacity CPU complete in {elapsed_s():.1f}s")
