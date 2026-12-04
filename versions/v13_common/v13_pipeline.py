# %% [markdown]
# # Enveda CASMI 2026 — v13 Shared CPU/GPU Pipeline + Scientific Guard
# Unified single-source architecture compiled cleanly for both **CPU** (`enable_gpu=false`)
# and **GPU** (`enable_gpu=true`) Kaggle/local execution:
# - **Executable Scientific Validation (`scientific_guard.py`)**: Levels A–G (OpenSMILES syntax,
#   staged `SanitizeMol`, element allowlist, Kekule round-trip, zero radicals/carbenes,
#   zero disconnected salts, permanent cation tolerance, stereochemistry/small-ring/tautomer-safe
#   canonicalization, Fixed-H InChI, empty-hash rejection, selective bounded 3D `ETKDGv3`
#   check on top candidates, and `timsTOF` `-1.5 ppm` context awareness) + `GuardRetryRanker`.
# - **Stage 3 Resumable PubChem (`105.9M`)**: Atomic checkpoints every 25 mols, explicit
#   `TimeoutExpired` recovery & resume, raised CPU budget (`4800s`), radical/salt pre-filtering.
# - **Stage 4 Zero-Starvation Dynamic Allocation + GPU OOM Fallback**: Prioritizes ambiguous
#   (`LIB_MAX < 0.87`) molecules first, reallocates unused Kaggle hours to `GLACIER` & `ICEBERG`,
#   uses CUDA batching on GPU with graceful CPU retry fallback on OOM.

# %%
import os
import sys
import time
import glob
import json
import math
import gc
import hashlib
import importlib.util
import pickle
import re
import shutil
import subprocess
import traceback
import types
from collections import defaultdict
from pathlib import Path

DEFAULT_VARIANT = os.environ.get("CASMI_V13_VARIANT", "__V13_VARIANT__").strip().lower()
if DEFAULT_VARIANT not in ("cpu", "gpu", "auto"):
    DEFAULT_VARIANT = "auto"

# Parse optional CLI arguments when invoked as standalone Python script
if __name__ == "__main__":
    _argv = sys.argv[1:]
    for _i, _a in enumerate(_argv):
        if _a == "--variant" and _i + 1 < len(_argv):
            DEFAULT_VARIANT = _argv[_i + 1].strip().lower()
        elif _a == "--limit" and _i + 1 < len(_argv):
            os.environ["CASMI_TEST_LIMIT"] = _argv[_i + 1]
        elif _a == "--out-dir" and _i + 1 < len(_argv):
            os.environ["CASMI_OUT_DIR"] = _argv[_i + 1]

if DEFAULT_VARIANT == "cpu" or os.environ.get("CASMI_FORCE_CPU", "0") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

SESSION_T0 = time.time()
N_CPU = max(1, os.cpu_count() or 4)
HARD_LIMIT_S = float(os.environ.get("CASMI_HARD_LIMIT_S", str(8.2 * 3600.0)))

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

# Offline RDKit 2026.03.3 wheel install on Kaggle (never install 2025.3.6 into main env)
_py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
_whls = sorted(glob.glob(f"/kaggle/input/**/rdkit*2026*3*3*{_py_tag}*.whl", recursive=True))
if not _whls:
    _whls = sorted(glob.glob(f"/kaggle/input/**/rdkit*{_py_tag}*.whl", recursive=True))
if not _whls:
    _whls = sorted(glob.glob(f"{Path.home() / '.cache/kagglehub'}/**/rdkit*2026*3*3*{_py_tag}*.whl", recursive=True))
if not _whls:
    _whls = sorted(glob.glob(f"./wheels/rdkit*{_py_tag}*.whl"))
_whls = [w for w in _whls if "2025.3.6" not in Path(w).name]
if _whls:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _whls[0]])
    print(f"[Init] Installed offline RDKit wheel: {Path(_whls[0]).name}")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(N_CPU)
try:
    torch.set_num_interop_threads(max(1, min(4, N_CPU // 2)))
except Exception:
    pass

# Resolve runtime compute mode cleanly
if DEFAULT_VARIANT == "cpu" or os.environ.get("CASMI_FORCE_CPU", "0") == "1":
    DEVICE = "cpu"
else:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    if DEFAULT_VARIANT == "gpu" and DEVICE == "cpu":
        print("[Warn] GPU variant requested but CUDA unavailable; degrading cleanly to CPU mode.")

if DEVICE == "cuda":
    try:
        free_b, tot_b = torch.cuda.mem_get_info()
        print(
            f"[Init] Variant={DEFAULT_VARIANT} | Device=cuda ({torch.cuda.get_device_name(0)}) | "
            f"VRAM={free_b / 1e9:.2f}/{tot_b / 1e9:.2f} GB free | CPU_THREADS={N_CPU} | "
            f"PyTorch={torch.__version__} | RDKit={__import__('rdkit').__version__}"
        )
    except Exception:
        print(f"[Init] Variant={DEFAULT_VARIANT} | Device=cuda | CPU_THREADS={N_CPU} | PyTorch={torch.__version__}")
else:
    print(
        f"[Init] Variant={DEFAULT_VARIANT} | Device=cpu | CPU_THREADS={N_CPU} | "
        f"PyTorch={torch.__version__} | RDKit={__import__('rdkit').__version__}"
    )


def elapsed_s() -> float:
    return time.time() - SESSION_T0


def time_left_s() -> float:
    return max(0.0, HARD_LIMIT_S - elapsed_s())


# Ensure scientific_guard and v13_workers are importable both on Kaggle and locally
_HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for _cand_dir in (
    Path("/kaggle/working/_v13_lib"),
    Path("./_v13_lib"),
    _HERE,
    _HERE.parent.parent,
    Path.cwd(),
):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from scientific_guard import (
    ScientificGuard,
    GuardRetryRanker,
    audit_submission_records,
    canonical_ik14 as guard_canonical_ik14,
    smiles_formula as guard_smiles_formula,
)
from v13_workers import (
    PV_SRC,
    PV_FP_SRC,
    ENG_RUNNER_SRC,
    PC_CORE_SRC,
    PC_RUNNER_SRC,
    FRAG_SRC,
)


# %%
# Paths, ScientificGuard Setup & Instrument Context Map
SEARCH_ROOTS = ("/kaggle/input", str(Path.home() / ".cache/kagglehub"), "./data", "./checkpoints", ".")
_CUSTOM_OUT = os.environ.get("CASMI_OUT_DIR", "").strip()
if _CUSTOM_OUT:
    WORK = Path(_CUSTOM_OUT)
elif Path("/kaggle/working").exists():
    WORK = Path("/kaggle/working")
else:
    WORK = Path(f"./working/v13_{DEVICE}")
WORK.mkdir(parents=True, exist_ok=True)
TMP_CACHE = WORK / "_cache"
TMP_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(TMP_CACHE / "numba_cache")
(TMP_CACHE / "numba_cache").mkdir(parents=True, exist_ok=True)
SUB_PATH = WORK / "submission.csv"
AUDIT_PATH = WORK / "v13_guard_audit.json"


def _sub_env() -> dict[str, str]:
    env = dict(os.environ)
    if DEVICE == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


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
        return "ms2_mzs" in _arrow_col_names(p)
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

_TEST_LIMIT = int(os.environ.get("CASMI_TEST_LIMIT", "0"))
if _TEST_LIMIT > 0 and not IS_RERUN:
    _smoke_dir = TMP_CACHE / "smoke_comp"
    _smoke_dir.mkdir(parents=True, exist_ok=True)
    _full_te = pd.read_parquet(TEST_PATH)
    _keep_mids = SAMPLE_IDS[:_TEST_LIMIT]
    _full_te[_full_te["molecule_id"].astype(str).isin(set(_keep_mids))].to_parquet(_smoke_dir / "test.parquet", index=False)
    _smoke_sample = SAMPLE_SUB[SAMPLE_SUB["molecule_id"].astype(str).isin(set(_keep_mids))].copy()
    _smoke_sample.to_csv(_smoke_dir / "sample_submission.csv", index=False)
    TEST_PATH = _smoke_dir / "test.parquet"
    ACTIVE_IDS = [str(m) for m in _smoke_sample["molecule_id"].tolist()]
    print(f"[Smoke] CASMI_TEST_LIMIT={_TEST_LIMIT}: active_mols={len(ACTIVE_IDS)} / sample_sub={len(SAMPLE_IDS)}")
else:
    ACTIVE_IDS = SAMPLE_IDS

print(f"[Paths] WORK={WORK} | COMP_DIR={COMP_DIR} | IS_RERUN={IS_RERUN} | n_test_mols={len(ACTIVE_IDS)} | sig={TEST_SIG}")

GUARD = ScientificGuard()
RETRY_RANKER = GuardRetryRanker(GUARD)


def canonical_ik14(smiles: str) -> str:
    return GUARD.canonical_ik14(smiles)


def smiles_formula(smiles: str) -> str:
    vr = GUARD.validate(smiles, run_3d=False)
    return vr.formula if vr.is_valid_hard else ""


def is_scientifically_valid_smiles(smiles: str) -> bool:
    return GUARD.is_hard_valid(smiles)


FALLBACK_SMIS = [
    "O=C(O)c1ccccc1O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "O=C1C=CC(=O)C=C1",
    "CC(=O)Nc1ccc(O)cc1",
    "COc1ccc(C=O)cc1O",
    "O=C(O)C1=CC=CC=C1",
    "Oc1ccc(O)cc1",
    "COc1ccccc1O",
    "O=Cc1ccccc1",
    "Cc1ccccc1O",
    "Nc1ccccc1C(=O)O",
    "O=C(O)Cc1ccccc1",
    "CC(=O)c1ccccc1",
    "c1ccc2ccccc2c1",
    "O=C1CCCCC1",
    "CCCCCC(=O)O",
    "CCCCCCCC(=O)O",
    "O=C(O)c1cccnc1",
    "Oc1ccccn1",
    "COc1ccc(O)cc1",
    "CC(O)C(=O)O",
    "O=C(O)CC(=O)O",
    "C1CCCCC1",
]


def dedup_top25(smis: list[str], extra_fallback: list[str] = (), *, run_3d: bool = False, mid: str | None = None, context: dict | None = None) -> list[str]:
    """Guarantee 1..25 scientifically valid unique-IK14 SMILES without dropping valid fallback coverage."""
    seen, out = set(), []
    all_streams = list(smis) + list(extra_fallback) + FALLBACK_SMIS
    for pos, s in enumerate(all_streams):
        use_3d = run_3d and len(out) < 5
        vr = GUARD.validate(s, run_3d=use_3d, context=context)
        if not vr.is_valid_hard or vr.ik14_competition in seen:
            continue
        seen.add(vr.ik14_competition)
        out.append(s)
        if len(out) >= 25:
            break
    if not out:
        for s in FALLBACK_SMIS:
            if GUARD.is_hard_valid(s):
                out.append(s)
                if len(out) >= 25:
                    break
    return out[:25]


def atomic_write_submission(preds: dict[str, list[str]], stage_tag: str, extra_fallback: list[str] = ()) -> None:
    rows = []
    for mid in SAMPLE_IDS:
        smis = dedup_top25(preds.get(mid, []), extra_fallback=extra_fallback, run_3d=False, mid=mid)
        rows.append((mid, ";".join(smis[:25])))
    df_out = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    assert len(df_out) == len(SAMPLE_IDS)
    assert df_out["molecule_id"].tolist() == SAMPLE_IDS
    assert df_out["smiles"].notna().all()
    tmp_p = WORK / f".sub_{stage_tag}.tmp.csv"
    df_out.to_csv(tmp_p, index=False)
    os.replace(tmp_p, SUB_PATH)
    print(f"[Checkpoint:{stage_tag}] Atomic submission saved ({len(df_out)} rows) | elapsed={elapsed_s():.1f}s", flush=True)


# Adduct & timsTOF drift helpers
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
CONTEXT_BY_MID: dict[str, dict] = {}

for _mid, _grp in test_df.groupby("molecule_id", sort=False):
    _instrs = [str(x) for x in _grp["instrument_type"].dropna().unique()] if "instrument_type" in _grp.columns else []
    _instr = _instrs[0] if _instrs else "timsTOF"
    _is_tims = any("timstof" in x.lower() for x in _instrs) if _instrs else True
    _adds = [str(x) for x in _grp["adduct"].dropna().unique()]
    _nms = [compute_neutral_mass(r.precursor_mz, r.adduct, 0.0)[0] for r in _grp.itertuples(index=False)]
    _nms = [v for v in _nms if np.isfinite(v)]
    if _nms:
        TARGET_MASS[str(_mid)] = float(np.median(_nms))
    CONTEXT_BY_MID[str(_mid)] = {
        "instrument": _instr,
        "is_timstof": _is_tims,
        "adducts": _adds,
        "target_mass": TARGET_MASS.get(str(_mid)),
        "soft_ppm": 15.0,
    }

try:
    _tr_sub = pd.read_parquet(TRAIN_PATH, columns=["normalized_smiles", "inchikey14"]).dropna()
    _top_tr = _tr_sub.groupby("inchikey14")["normalized_smiles"].agg(["first", "count"]).sort_values("count", ascending=False)
    NP_FALLBACK_SMIS = [s for s in _top_tr["first"].head(80).tolist() if GUARD.is_hard_valid(s)][:40]
    del _tr_sub, _top_tr
except Exception:
    pass

for _mid in SAMPLE_IDS:
    STATE[_mid] = [
        {"smiles": s, "key": canonical_ik14(s), "formula": smiles_formula(s), "score": -float(i)}
        for i, s in enumerate((NP_FALLBACK_SMIS or FALLBACK_SMIS)[:25])
        if canonical_ik14(s)
    ]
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

    full1_pt = find_file("casmi26-fpnet-full1/**/fpnet_full1.pt") or find_file("fpnet_full1.pt")
    fp0_pt = find_file("casmi26-v4b-models/**/fpnet_0.pt") or find_file("fpnet_0.pt")
    if use_v1fe:
        eng_ckpts = [str(full1_pt)] if full1_pt is not None else [str(fp0_pt)]
    else:
        eng_ckpts = [str(p) for p in find_files("casmi26-v3-models/**/fpnet_*.pt")][:2]
        fold0_p = find_file("casmi26-fold-safe-fpnet/**/fpnet_fold0.pt") or find_file("fpnet_fold0.pt")
        if fold0_p:
            eng_ckpts.append(str(fold0_p))
        if not eng_ckpts and fp0_pt:
            eng_ckpts = [str(fp0_pt)]
    print(f"[Stage1] Engine 1 FPNet bank on {DEVICE}: {[Path(x).name for x in eng_ckpts]}")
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

    POOL_POP = None
    pool_lsid_p = find_file("pool_lsid.npy")
    pool_lpmid_p = find_file("pool_lpmid.npy")
    if pool_lsid_p and pool_lpmid_p:
        _pp = np.load(pool_lsid_p).astype(np.float64) + np.load(pool_lpmid_p).astype(np.float64)
        if len(_pp) == len(POOL_OBJ.key):
            POOL_POP = _pp
            print(f"[Stage1] Loaded POOL_POP ({len(POOL_POP):,} rows, mu=0.15)")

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
        if mid in CONTEXT_BY_MID:
            CONTEXT_BY_MID[mid]["target_mass"] = target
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
                    scores = np.zeros(0)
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
                    if not GUARD.is_hard_valid(smi):
                        continue
                    ck = canonical_ik14(smi)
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
                if cands:
                    STATE[mid] = cands
                    BASE_TAIL[mid] = [c["smiles"] for c in cands]
        except Exception as row_exc:
            if mi < 5:
                print(f"[Warn] Engine 1 failed for {mid}: {row_exc!r}")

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
        (eng2_dir / "pv.py").write_text(PV_SRC, encoding="utf-8")
        (eng2_dir / "pv_fp.py").write_text(PV_FP_SRC, encoding="utf-8")
        (eng2_dir / "eng_runner.py").write_text(ENG_RUNNER_SRC, encoding="utf-8")
        eng_out_p = TMP_CACHE / "eng_lists.json"
        cmd_e2 = [sys.executable, str((eng2_dir / "eng_runner.py").resolve()), str(TEST_PATH.resolve()), str(TRAIN_PATH.resolve()), str(eng_out_p.resolve())] + [str(Path(p).resolve()) for p in fp_v2_pts[:4]]
        try:
            rr_e2 = subprocess.run(cmd_e2, capture_output=True, text=True, timeout=int(st2_budget), env=_sub_env())
            print(rr_e2.stdout[-1500:])
            if rr_e2.returncode != 0:
                print("[Warn] Engine 2 stderr:", rr_e2.stderr[-1200:])
        except subprocess.TimeoutExpired as te2:
            print(f"[Warn] Engine 2 hit timeout ({st2_budget:.0f}s): {te2}")
        if eng_out_p.is_file():
            raw_e2 = json.loads(eng_out_p.read_text())
            for mid_k, obj in raw_e2.items():
                sm_ok, ky_ok = [], []
                for s in obj.get("smiles", []):
                    if GUARD.is_hard_valid(s):
                        ik = canonical_ik14(s)
                        if ik:
                            sm_ok.append(s)
                            ky_ok.append(ik)
                ENG_LISTS[mid_k] = {"smiles": sm_ok, "keys": ky_ok}
            print(f"[Stage2] Loaded Engine 2 lists for {len(ENG_LISTS)} mols in {time.time() - t2:.1f}s")
    else:
        print("[Stage2] Skipped Engine 2 (missing assets or tight budget).")
except Exception as st2_exc:
    print(f"[Warn] Stage 2 Engine 2 failed safely: {st2_exc!r}")


# %% [markdown]
# ## Stage 3: Resumable PubChem `105.9M` Channel + Atomic Checkpoint Recovery

# %%
try:
    _st3_default = 4800.0 if DEVICE == "cpu" else 4200.0
    _st3_override = float(os.environ.get("CASMI_STAGE3_TIMEOUT_S", "0"))
    st3_budget = _st3_override if _st3_override > 0 else min(_st3_default, time_left_s() - (4200.0 if DEVICE == "cpu" else 2400.0))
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

    _st3_min = 5.0 if _st3_override > 0 else 60.0
    if st3_budget > _st3_min and pc_smi_p and pc_lsid_p and fold0_p and v3_eng_dir_p and pool_dir_p and len(v3_fp_pts) >= 1:
        t3 = time.time()
        pc_work = TMP_CACHE / "pc_run"
        pc_work.mkdir(parents=True, exist_ok=True)
        V3CODE = str(v3_eng_dir_p.parent.parent)
        PC_DIR = str(pc_smi_p.parent)
        POP_DIR = str(pc_lsid_p.parent)
        POOL_DIR_PC = str(pool_dir_p.parent)
        pc_out_p = TMP_CACHE / "pc_lists.json"
        (pc_work / "probe_core.py").write_text(PC_CORE_SRC, encoding="utf-8")
        (pc_work / "pc_runner.py").write_text(PC_RUNNER_SRC, encoding="utf-8")
        cmd_pc = [sys.executable, str(pc_work / "pc_runner.py"), V3CODE, POOL_DIR_PC, PC_DIR, POP_DIR, str(TEST_PATH), str(pc_out_p)] + v3_fp_pts[:2] + [str(fold0_p)]

        def _run_pc_once(budget_s: float) -> bool:
            try:
                rr_pc = subprocess.run(cmd_pc, capture_output=True, text=True, timeout=max(5, int(budget_s)), env=_sub_env())
                if rr_pc.stdout:
                    print(rr_pc.stdout[-1200:])
                if rr_pc.returncode != 0:
                    print("[Warn] PubChem stderr:", rr_pc.stderr[-1000:])
                return rr_pc.returncode == 0
            except subprocess.TimeoutExpired as tepc:
                print(f"[Warn] Stage 3 PubChem timeout after {budget_s:.0f}s; preserving checkpoint file...")
                if tepc.stdout:
                    out_s = tepc.stdout.decode("utf-8", errors="ignore") if isinstance(tepc.stdout, bytes) else tepc.stdout
                    print(out_s[-800:])
                return False

        ok_pc = _run_pc_once(st3_budget)
        if (not ok_pc) and os.environ.get("CASMI_STAGE3_ALLOW_RESUME", "1") == "1" and pc_out_p.is_file() and time_left_s() > 4000.0:
            cur_partial = json.loads(pc_out_p.read_text())
            if len(cur_partial) < len(ACTIVE_IDS):
                rem_b = min(1800.0, time_left_s() - 3600.0)
                if rem_b > 120.0:
                    print(f"[Stage3] Resuming PubChem ({len(cur_partial)}/{len(ACTIVE_IDS)} already saved, rem_budget={rem_b:.0f}s)...")
                    _run_pc_once(rem_b)

        if pc_out_p.is_file():
            raw_pc = json.loads(pc_out_p.read_text())
            for mid_k, obj in raw_pc.items():
                if not isinstance(obj, dict):
                    continue
                keep_idx = []
                new_keys = []
                for pi, s in enumerate(obj.get("pc", [])):
                    if GUARD.is_hard_valid(s):
                        ik = canonical_ik14(s)
                        if ik:
                            keep_idx.append(pi)
                            new_keys.append(ik)
                if keep_idx:
                    obj["pc"] = [obj["pc"][i] for i in keep_idx]
                    obj["pc_keys"] = new_keys
                    if "pc_fz" in obj and len(obj["pc_fz"]) >= len(keep_idx):
                        obj["pc_fz"] = [obj["pc_fz"][i] for i in keep_idx]
                else:
                    obj["pc"] = []
                    obj["pc_keys"] = []
                PC_LISTS[mid_k] = obj
            print(f"[Stage3] PubChem 105.9M channel scored {len(PC_LISTS)} mols in {time.time() - t3:.1f}s")
    else:
        print("[Stage3] Skipped PubChem 105.9M channel (missing pc_smiles.npy/prior or tight budget).")
except Exception as st3_exc:
    print(f"[Warn] Stage 3 PubChem channel skipped safely: {st3_exc!r}")


# %% [markdown]
# ## Stage 4: Zero-Starvation Forward Simulators (`GLACIER` & `ICEBERG`) + Gated PubChem + Two-Engine Fusion

# %%
def _run_sim_with_fallback(fn, pkg_dir: str, sim_items: list, workdir: str, budget_s: float, site: str, extra_args: list, *, wheels: str | None = None, tag: str = "SIM") -> dict:
    """Run simulator subprocess on DEVICE with automatic GPU->CPU retry fallback on failure/OOM."""
    kw = dict(workdir=workdir, device=DEVICE, budget_s=budget_s, site=site, extra_args=extra_args)
    if wheels is not None:
        kw["wheels"] = wheels
    t_s = time.time()
    try:
        out = fn(pkg_dir, sim_items, **kw)
        if DEVICE == "cuda" and len(sim_items) > 0 and len(out) == 0:
            raise RuntimeError(f"{tag} returned 0 mols on CUDA")
        return out
    except Exception as exc:
        if DEVICE == "cuda" and time_left_s() > 1800.0:
            rem_b = max(60.0, min(budget_s, time_left_s() - 1600.0))
            print(f"[Warn] {tag} failed on CUDA ({exc!r}); retrying gracefully on CPU (budget={rem_b:.0f}s)...")
            kw["device"] = "cpu"
            kw["budget_s"] = rem_b
            return fn(pkg_dir, sim_items, **kw)
        print(f"[Warn] {tag} error: {exc!r} (elapsed={time.time() - t_s:.1f}s)")
        return {}


try:
    fuse_py = find_file("casmi26-iceberg/**/fuse.py") or find_file("fuse.py")
    gl_fuse_py = find_file("casmi26-glacier/**/gl_fuse.py") or find_file("gl_fuse.py")
    ice_pkg = fuse_py.parent if fuse_py else None
    gl_pkg = gl_fuse_py.parent if gl_fuse_py else None
    ice_site = TMP_CACHE / "ice_site"
    any_rdkit_flag = []

    if ice_pkg is not None and gl_pkg is not None and time_left_s() > 1800.0:
        t4 = time.time()
        rdkit_2025_whls = [p for p in find_files(f"rdkit-2025.3.6*{_py_tag}*.whl*")]
        srcs = sorted(glob.glob(str(ice_pkg / "wheels" / "*.whl*")))
        keep_whls = [w for w in srcs if not Path(w).name.lower().startswith("rdkit")]
        if rdkit_2025_whls:
            keep_whls.append(str(rdkit_2025_whls[0]))
            print(f"[Stage4] Preseeding isolated simulator env with exact {Path(rdkit_2025_whls[0]).name}")
        else:
            any_rdkit_flag = ["--any-rdkit"]
            print("[Stage4] Preseeding pure simulator wheels + --any-rdkit fallback")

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

            # CPU focuses on high-yield top candidates (35+20+15); GPU evaluates full (60+40+25)
            cap_base = 35 if DEVICE == "cpu" else 60
            cap_e2 = 20 if DEVICE == "cpu" else 40
            cap_pc = 15 if DEVICE == "cpu" else 25

            cands_by_mid = {}
            priority = []
            for mid in ACTIVE_IDS:
                bs_list = STATE.get(mid, [])[:cap_base]
                bs, bk, bf = [], set(), []
                for c in bs_list:
                    if GUARD.is_hard_valid(c["smiles"]) and c["key"] not in bk:
                        bk.add(c["key"]); bs.append(c["smiles"]); bf.append(c["formula"] or smiles_formula(c["smiles"]))
                e2 = ENG_LISTS.get(mid) or {}
                for es, ek in zip(e2.get("smiles", [])[:cap_e2], e2.get("keys", [])[:cap_e2]):
                    if ek not in bk and GUARD.is_hard_valid(es):
                        bk.add(ek); bs.append(es); bf.append(smiles_formula(es))
                pc_e = PC_LISTS.get(mid) or {}
                if LIB_MAX[mid] < 0.90:
                    for ps, pk in zip(pc_e.get("pc", [])[:cap_pc], pc_e.get("pc_keys", [])[:cap_pc]):
                        if pk not in bk and GUARD.is_hard_valid(ps):
                            bk.add(pk); bs.append(ps); bf.append(smiles_formula(ps))
                ic = ice_candidates(bs, bf, top_n=len(bs))
                if len(ic) >= 2:
                    # Strictly prioritize unresolved molecules (LIB_MAX < 0.87) before already-locked hits!
                    priority.append((0 if LIB_MAX[mid] < 0.87 else 1, LIB_MAX[mid], -len(ic), mid, ic))
            priority.sort()
            for _, _, _, mid, ic in priority:
                cands_by_mid[mid] = ic

            if cands_by_mid:
                items = build_ice_input(test_df, cands_by_mid, covered_only=True)
                items_map = {str(it["mid"]): it for it in items if it.get("spectra")}
                ordered_items = [items_map[mid] for mid in cands_by_mid if mid in items_map]

                reserve_st58 = min(3000.0, max(1600.0, 4.0 * len(ACTIVE_IDS)))
                avail4 = max(0.0, time_left_s() - reserve_st58)
                _st4_override = float(os.environ.get("CASMI_STAGE4_BUDGET_S", "0"))
                if _st4_override > 0:
                    avail4 = _st4_override

                # 1) GLACIER [M+H]+
                gl_items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in ordered_items]
                gl_items = [it for it in gl_items if it["spectra"]]
                gl_budget = min(6500.0, 0.38 * avail4) if DEVICE == "cpu" else min(2400.0, max(120.0, avail4 * 0.45))
                if gl_items and gl_budget > 60.0:
                    print(f"[Stage4] Running GLACIER [M+H]+ on {len(gl_items)} mols (device={DEVICE}, budget={gl_budget:.0f}s)...")
                    GL_SCORES = _run_sim_with_fallback(
                        run_gl, str(gl_pkg), gl_items, str(TMP_CACHE / "gl_work"), gl_budget, str(ice_site),
                        any_rdkit_flag + ["--threads", str(N_CPU)], wheels=str(ice_pkg / "wheels"), tag="GLACIER",
                    )
                    n_gl_scored = sum(1 for d in GL_SCORES.values() if isinstance(d, dict) and any(v is not None for v in d.values()))
                    print(f"[Stage4] GLACIER scored {n_gl_scored}/{len(gl_items)} mols cleanly.")

                # 2) N1A_MCE proxy GLACIER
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
                n1_budget = min(900.0, max(0.0, (time_left_s() - reserve_st58) * 0.12))
                if n1_items and n1_budget > 60.0:
                    print(f"[Stage4] Running N1A proxy GLACIER on {len(n1_items)} [M+H]+-blind mols (budget={n1_budget:.0f}s)...")
                    n1_out = _run_sim_with_fallback(
                        run_gl, str(gl_pkg), n1_items, str(TMP_CACHE / "n1_work"), n1_budget, str(ice_site),
                        any_rdkit_flag + ["--threads", str(N_CPU)], wheels=str(ice_pkg / "wheels"), tag="N1A_GLACIER",
                    )
                    GL_SCORES.update(n1_out)

                # 3) ICEBERG forward simulator (allocates remaining pre-Stage-5 budget on CPU!)
                ice_budget = min(_st4_override, max(0.0, time_left_s() - reserve_st58)) if _st4_override > 0 else max(0.0, time_left_s() - reserve_st58)
                if ordered_items and ice_budget > 60.0:
                    print(f"[Stage4] Running ICEBERG on {len(ordered_items)} mols (device={DEVICE}, budget={ice_budget:.0f}s)...")
                    ICE_SCORES = _run_sim_with_fallback(
                        run_ice, str(ice_pkg), ordered_items, str(TMP_CACHE / "ice_work"), ice_budget, str(ice_site),
                        any_rdkit_flag + ["--threads", str(N_CPU)], tag="ICEBERG",
                    )
                    n_ice_scored = sum(1 for d in ICE_SCORES.values() if isinstance(d, dict) and any(v is not None for v in d.values()))
                    print(f"[Stage4] ICEBERG scored {n_ice_scored}/{len(ordered_items)} mols cleanly in {time.time() - t4:.1f}s.")
except Exception as st4_exc:
    print(f"[Warn] Stage 4 simulators skipped safely: {st4_exc!r}")

# Stage 4b: Re-rank PubChem lists + Gated PubChem Promotion + Two-Engine Fusion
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

    def _pc_merge(base_cs, pc_e, slots):
        bk = {c["key"] for c in base_cs}
        pcs = [
            {"smiles": s, "key": k, "formula": smiles_formula(s), "score": 0.0, "src": "pc"}
            for s, k in zip(pc_e["pc"], pc_e["pc_keys"]) if k not in bk and GUARD.is_hard_valid(s)
        ]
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
        if ((s_val > S_TAU and pop_val >= POP_TAU) or c_rel > 150.0) and GUARD.is_hard_valid(p["pc"][0]):
            PC_PROMOTED.add(mid)
            n_pc_prom += 1
            top_item = {"smiles": p["pc"][0], "key": p["pc_keys"][0], "formula": smiles_formula(p["pc"][0]), "score": 10.0, "src": "pc_prom"}
            usual = [top_item] + [c for c in usual if c["key"] != top_item["key"]]
        STATE[mid] = usual[:25]

    n_e2_fused = 0
    for mid in ACTIVE_IDS:
        pref_cs = STATE[mid][:25]
        e2 = ENG_LISTS.get(mid)
        if e2 and e2.get("smiles"):
            sc_map, item_map = {}, {}
            for r, c in enumerate(pref_cs, start=1):
                k = c["key"] or canonical_ik14(c["smiles"])
                if not k or not GUARD.is_hard_valid(c["smiles"]):
                    continue
                sc_map[k] = sc_map.get(k, 0.0) + 1.0 / (3.0 + r)
                item_map.setdefault(k, dict(c, key=k))
            for r, (s, k) in enumerate(zip(e2["smiles"], e2["keys"]), start=1):
                if not k or not GUARD.is_hard_valid(s):
                    continue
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
# ## Stage 5: Vectorized External Spectral Library Overlay (`MassBank + GNPS`)

# %%
try:
    if time_left_s() > 1000.0:
        t5_ov = time.time()

        def clean_peaks_arr(mz, it, prec: float):
            mz = np.asarray(mz, np.float32).ravel(); it = np.asarray(it, np.float32).ravel()
            k = min(mz.size, it.size)
            if k == 0:
                return np.empty(0, np.float32), np.empty(0, np.float32)
            mz, it = mz[:k], it[:k]
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz <= prec + 2.0) & (it > 0.0)
            mz, it = mz[ok], it[ok]
            if mz.size == 0:
                return mz, it
            it = it / max(1e-9, float(it.max()))
            keep = it >= 0.005; mz, it = mz[keep], it[keep]; o = np.argsort(mz)
            return mz[o], it[o]

        def spectral_cos(mz1, it1, mz2, it2, tol=0.02):
            if mz1.size < 5 or mz2.size < 5:
                return 0.0, 0
            w1, w2 = np.sqrt(mz1 * it1), np.sqrt(mz2 * it2)
            n1, n2 = float(np.linalg.norm(w1)), float(np.linalg.norm(w2))
            if n1 == 0.0 or n2 == 0.0:
                return 0.0, 0
            w1, w2 = w1 / n1, w2 / n2
            i = j = matched = 0; dot = 0.0
            while i < mz1.size and j < mz2.size:
                d = float(mz1[i] - mz2[j])
                if abs(d) <= tol:
                    dot += float(w1[i] * w2[j]); matched += 1; i += 1; j += 1
                elif d < 0.0:
                    i += 1
                else:
                    j += 1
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
                if "is_casmi_subset" in mb.columns:
                    mb = mb[~mb["is_casmi_subset"].fillna(False)].copy()
                if "source_library" in mb.columns:
                    mb = mb[~mb["source_library"].astype(str).str.lower().str.contains("nist", na=False)]
                nm_arr, pol_arr = vec_neutral_mass(mb["precursor_mz"].to_numpy(np.float64), mb["adduct"].astype(str).tolist())
                for ri in np.where(in_q_window(nm_arr))[0]:
                    r = mb.iloc[ri]; smi = str(r["smiles"])
                    if not GUARD.is_hard_valid(smi):
                        continue
                    ik = canonical_ik14(smi)
                    if not ik:
                        continue
                    mz_c, it_c = clean_peaks_arr(r["mzs"], r["intensities"], float(r["precursor_mz"]))
                    if mz_c.size >= 5:
                        ext_refs.append((float(nm_arr[ri]), int(pol_arr[ri]), smi, ik, mz_c, it_c))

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
                    smi = str(em.iloc[ri][smi_c])
                    if not GUARD.is_hard_valid(smi):
                        continue
                    ik = canonical_ik14(smi)
                    if not ik:
                        continue
                    mz_r, in_r = np.asarray(em_mz[ri], np.float32), np.asarray(em_in[ri], np.float32)
                    nz = mz_r > 0
                    if nz.sum() >= 5:
                        ext_refs.append((float(nm_arr[ri]), int(pol_arr[ri]), smi, ik, mz_r[nz], in_r[nz] ** 2))

        ext_refs.sort(key=lambda x: x[0])
        ext_masses = np.array([x[0] for x in ext_refs], dtype=np.float64)
        n_t1 = 0
        test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
        for mid in ACTIVE_IDS:
            grp = test_groups.get(mid)
            if grp is None or len(ext_refs) == 0 or LIB_MAX[mid] >= 0.88:
                continue
            ppm_shift = -1.5 if CONTEXT_BY_MID.get(mid, {}).get("is_timstof", True) else 0.0
            best_t1 = (0.0, None, None)
            for r in grp.itertuples(index=False):
                qm, qpol = compute_neutral_mass(r.precursor_mz, r.adduct, ppm_cal=ppm_shift)
                mz1, it1 = clean_peaks_arr(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if mz1.size < 5:
                    continue
                tol_d = 0.002 + qm * 10e-6
                for ri in range(int(np.searchsorted(ext_masses, qm - tol_d, "left")), int(np.searchsorted(ext_masses, qm + tol_d, "right"))):
                    _, rpol, rsmi, rik, mz2, it2 = ext_refs[ri]
                    if rpol != qpol:
                        continue
                    cs, n_m = spectral_cos(mz1, it1, mz2, it2, tol=0.02)
                    if n_m >= 5 and cs >= 0.86 and cs > best_t1[0]:
                        best_t1 = (cs, rik, rsmi)
            if best_t1[1] is not None and best_t1[0] > LIB_MAX[mid]:
                n_t1 += 1
                LIB_MAX[mid] = max(LIB_MAX[mid], best_t1[0])
                ik_ov, smi_ov = best_t1[1], best_t1[2]
                cur = [c for c in STATE[mid] if c["key"] != ik_ov]
                cur.insert(0, {"smiles": smi_ov, "key": ik_ov, "formula": smiles_formula(smi_ov), "score": (cur[0]["score"] + 1.0) if cur else 5.0})
                STATE[mid] = cur[:25]
        print(f"[Stage5] Vectorized MassBank+GNPS indexed {len(ext_refs):,} refs | confirmed Rank-1={n_t1} in {time.time() - t5_ov:.1f}s")
        atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "05_extlib", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st5_exc:
    print(f"[Warn] Stage 5 overlay skipped safely: {st5_exc!r}")


# %% [markdown]
# ## Stage 6: Neural Consensus (`spec_v1 + x1full + scorer-v2 + spec2mol` + Optional CV-Gated `Spec2FPNet`)

# %%
NEURAL_EVIDENCE: dict[str, dict[str, dict]] = {}
SPEC2FP_WEIGHT = float(os.environ.get("CASMI_SPEC2FP_WEIGHT", "0.11"))
try:
    st6_budget = min(7200.0, time_left_s() - 900.0)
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
                if not cfg_p.is_file():
                    cfg_p = pt_p.parent / "config_used.json"
                if not cfg_p.is_file():
                    cfg_p = bundle_dir / "config.json"
                cfg = json.loads(cfg_p.read_text())
                mdl = cls_mod(cfg).to(DEVICE)
                ck = torch.load(pt_p, map_location=DEVICE, weights_only=True)
                mdl.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
                mdl.eval()
                loaded_scorers.append((lbl, mdl, cfg, wt))

        specmol_bundle = None
        if smol_pt is not None and smol_pt.is_file() and (smol_pt.parent / "spec2mol_model.py").is_file():
            try:
                sp_dir = smol_pt.parent
                bits_10k_p = find_file("casmi26-v2-pool/**/fp_bits.npy") or find_file("fp_bits.npy")
                v3_c_p = find_file("casmi26-v4b-models/**/casmi/chem.py") or find_file("casmi26-v3-models/**/casmi/chem.py")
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
                    if str(v3_c_p.parent.parent) not in sys.path:
                        sys.path.insert(0, str(v3_c_p.parent.parent))
                    from casmi import chem as _c_raw
                    _bits_10k = np.load(bits_10k_p)
                    if len(_bits_10k) == 10226:
                        specmol_bundle = (sm_mdl, sm_feat, _c_raw, _bits_10k, 0.15)
                        print("[Stage6] Loaded 4th orthogonal neural scorer: casmi26-spec2mol!")
            except Exception as sm_exc:
                print(f"[Warn] spec2mol load skipped: {sm_exc!r}")

        # Optional 5th scorer (local Spec2FPNet checkpoint, strictly gated by SPEC2FP_WEIGHT > 0)
        s2fp_bundle = None
        s2fp_pt = find_file("spec2fp_best.pt")
        if SPEC2FP_WEIGHT > 0.0 and s2fp_pt is not None and s2fp_pt.is_file():
            try:
                import torch.nn as _nn
                from rdkit.Chem import AllChem as _AC, MACCSkeys as _MK, DataStructs as _DS

                class _ResBlock(_nn.Module):
                    def __init__(self, dim: int = 1024, dropout: float = 0.2):
                        super().__init__()
                        self.block = _nn.Sequential(
                            _nn.LayerNorm(dim), _nn.SiLU(), _nn.Dropout(dropout), _nn.Linear(dim, dim),
                            _nn.LayerNorm(dim), _nn.SiLU(), _nn.Dropout(dropout), _nn.Linear(dim, dim),
                        )
                    def forward(self, x): return x + self.block(x)

                class _Spec2FPNet(_nn.Module):
                    def __init__(self, in_dim: int = 2002, hidden: int = 1024, out_dim: int = 2215):
                        super().__init__()
                        self.proj = _nn.Linear(in_dim, hidden)
                        self.blocks = _nn.Sequential(_ResBlock(hidden), _ResBlock(hidden), _ResBlock(hidden))
                        self.head = _nn.Sequential(_nn.LayerNorm(hidden), _nn.SiLU(), _nn.Linear(hidden, out_dim))
                    def forward(self, x):
                        return self.head(self.blocks(self.proj(x)))

                s2_m = _Spec2FPNet().to(DEVICE)
                s2_m.load_state_dict(torch.load(s2fp_pt, map_location=DEVICE, weights_only=True))
                s2_m.eval()
                s2fp_bundle = (s2_m, SPEC2FP_WEIGHT, _AC, _MK, _DS)
                print(f"[Stage6] Loaded optional 5th scorer Spec2FPNet (w={SPEC2FP_WEIGHT}) from {s2fp_pt}")
            except Exception as s2_exc:
                print(f"[Warn] Spec2FPNet load skipped: {s2_exc!r}")

        if loaded_scorers:
            print(f"[Stage6] Active neural scorers ({DEVICE}): {[x[0] for x in loaded_scorers]}" + (" + spec2mol" if specmol_bundle else "") + (" + spec2fp" if s2fp_bundle else ""))
            fp_bits_dim = loaded_scorers[0][2]["fp_bits"]
            fp_cache: dict[str, np.ndarray] = {}
            fp10k_cache: dict[str, np.ndarray] = {}
            fp2215_cache: dict[str, np.ndarray] = {}
            test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
            n_scored_mols = n_rescued = 0

            with torch.inference_mode():
                for mi, mid in enumerate(ACTIVE_IDS):
                    if time.time() - t6 > st6_budget or time_left_s() < 700.0:
                        break
                    listed = [c for c in STATE.get(mid, [])[:25] if GUARD.is_hard_valid(c["smiles"])]
                    grp = test_groups.get(mid)
                    if len(listed) < 2 or grp is None:
                        continue

                    listed_keys = {c["key"] for c in listed}
                    outsiders = []
                    for src_name, src_smis in [
                        ("fusion_overflow", FUSION_OVERFLOW.get(mid, [])),
                        ("engine2", (ENG_LISTS.get(mid) or {}).get("smiles", [])),
                        ("main_tail", BASE_TAIL.get(mid, [])),
                        ("pubchem", (PC_LISTS.get(mid) or {}).get("pc", [])),
                    ]:
                        for osmi in src_smis:
                            if len(outsiders) >= 12:
                                break
                            if not GUARD.is_hard_valid(osmi):
                                continue
                            ok_ik = canonical_ik14(osmi)
                            if ok_ik and ok_ik not in listed_keys:
                                listed_keys.add(ok_ik)
                                outsiders.append({"smiles": osmi, "key": ok_ik, "formula": smiles_formula(osmi), "score": 0.0, "out_src": src_name})

                    all_cands = listed + outsiders
                    records = []
                    for r in grp.itertuples(index=False):
                        try:
                            pk, n_pk = feat_mod.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, loaded_scorers[0][2]["max_peaks"])
                            if n_pk < loaded_scorers[0][2]["min_peaks"]:
                                continue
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
                            try:
                                fp_cache[s] = feat_mod.structure(s, fp_bits_dim)[-1]
                            except Exception:
                                fp_cache[s] = None
                        if fp_cache[s] is not None:
                            fps.append(fp_cache[s]); valid_idx.append(ci)
                    if len(valid_idx) < 2:
                        continue

                    F_t = torch.tensor(np.stack(fps), device=DEVICE, dtype=torch.float32)
                    x_t = torch.tensor(np.stack([v[0] for v in records]), device=DEVICE)
                    l_t = torch.tensor([v[1] for v in records], device=DEVICE, dtype=torch.long)
                    m_t = torch.tensor(np.stack([v[2] for v in records]), device=DEVICE)
                    a_t = torch.tensor([v[3] for v in records], device=DEVICE, dtype=torch.long)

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
                                if sp_t is not None:
                                    sm_recs.append(sp_t)
                            if sm_recs:
                                fp10s = []
                                for ci in valid_idx:
                                    s = all_cands[ci]["smiles"]
                                    if s not in fp10k_cache:
                                        rfp = c_raw.raw_fingerprint(s)
                                        fp10k_cache[s] = rfp[bits_10k].astype(np.float32) if rfp is not None else None
                                    fp10s.append(fp10k_cache[s] if fp10k_cache[s] is not None else np.zeros(10226, np.float32))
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

                    _cf_den = w_sum
                    if s2fp_bundle is not None:
                        s2_m, s2_wt, _AC, _MK, _DS = s2fp_bundle
                        try:
                            vecs = []
                            for r in grp.itertuples(index=False):
                                mz_s = np.asarray(r.ms2_mzs, np.float32).ravel()
                                it_s = np.asarray(r.ms2_normalized_intensities, np.float32).ravel()
                                k_m = min(mz_s.size, it_s.size); mz_s, it_s = mz_s[:k_m], it_s[:k_m]
                                ok_m = np.isfinite(mz_s) & np.isfinite(it_s) & (mz_s > 10.0) & (mz_s <= float(r.precursor_mz) + 2.0) & (it_s > 0.0)
                                mz_s, it_s = mz_s[ok_m], it_s[ok_m]
                                if mz_s.size == 0 or it_s.max() <= 0:
                                    continue
                                it_s = it_s / float(it_s.max())
                                kp_f = it_s >= 0.005; mz_s, it_s = mz_s[kp_f], it_s[kp_f]
                                if mz_s.size == 0:
                                    continue
                                vv = np.zeros(2002, np.float32)
                                amp = np.sqrt(it_s)
                                np.maximum.at(vv[:1000], np.clip(mz_s.astype(np.int32), 0, 999), amp)
                                nl = float(r.precursor_mz) - mz_s
                                vnl = (nl >= 0.0) & (nl < 1000.0)
                                if np.any(vnl):
                                    np.maximum.at(vv[1000:2000], np.clip(nl[vnl].astype(np.int32), 0, 999), amp[vnl])
                                vv[-2] = float(r.precursor_mz) / 1000.0
                                vv[-1] = -1.0 if ("neg" in str(r.ionization_mode).lower() or str(r.adduct).endswith("-")) else 1.0
                                vecs.append(vv)
                            if vecs:
                                pf_p = torch.sigmoid(s2_m(torch.tensor(np.stack(vecs), device=DEVICE)).mean(0)).cpu().numpy()
                                fp22s = []
                                for ci in valid_idx:
                                    s = all_cands[ci]["smiles"]
                                    if s not in fp2215_cache:
                                        mm_s = Chem.MolFromSmiles(s)
                                        if mm_s is not None:
                                            arr = np.zeros(2215, np.float32)
                                            _DS.ConvertToNumpyArray(_AC.GetMorganFingerprintAsBitVect(mm_s, radius=2, nBits=2048), arr[:2048])
                                            _DS.ConvertToNumpyArray(_MK.GenMACCSKeys(mm_s), arr[2048:])
                                            fp2215_cache[s] = arr
                                        else:
                                            fp2215_cache[s] = None
                                    fp22s.append(fp2215_cache[s] if fp2215_cache[s] is not None else np.zeros(2215, np.float32))
                                F22 = np.stack(fp22s)
                                raw22 = (F22 @ pf_p) / (np.linalg.norm(F22, axis=1) * max(1e-8, float(np.linalg.norm(pf_p))) + 1e-8)
                                ref22 = raw22[:n_valid_listed] if n_valid_listed >= 2 else raw22
                                sd22 = float(ref22.std())
                                if sd22 > 1e-8:
                                    z_ens += s2_wt * ((raw22 - ref22.mean()) / sd22)
                                    w_sum += s2_wt
                        except Exception:
                            pass

                    if w_sum <= 0.0:
                        continue
                    z_ens /= w_sum; cos_ens /= max(1e-8, _cf_den); fp_ens /= max(1e-8, _cf_den)
                    ev_map = {}
                    for pos_v, ci in enumerate(valid_idx):
                        ev_map[all_cands[ci]["smiles"]] = dict(
                            neural_score=float(z_ens[pos_v]), neural_cos=float(cos_ens[pos_v]), neural_fp=float(fp_ens[pos_v]),
                            out_src=all_cands[ci].get("out_src", ""), obj=all_cands[ci]
                        )
                    NEURAL_EVIDENCE[mid] = ev_map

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

            print(f"[Stage6] Neural V2 scored {n_scored_mols}/{len(ACTIVE_IDS)} mols | tail_rescued={n_rescued} in {time.time() - t6:.1f}s")
            atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "06_neural_v2", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st6_exc:
    print(f"[Warn] Stage 6 Neural skipped cleanly: {st6_exc!r}")
    traceback.print_exc()


# %% [markdown]
# ## Stage 7: `FRNet` Ranks 4–25 + `Parallax` Physical Fragmentation Overlay

# %%
try:
    fr_pt = find_file("fr_model.pt")
    if time_left_s() > 500.0 and fr_pt is not None and (fr_pt.parent / "fragfeat.py").is_file():
        t7a = time.time()
        sys.path.insert(0, str(fr_pt.parent))
        import fragfeat
        from model import FRNet
        fr_ckpt = torch.load(fr_pt, map_location=DEVICE, weights_only=False)
        fr_args = fr_ckpt.get("args", {}) if isinstance(fr_ckpt, dict) else {}
        if not isinstance(fr_args, dict) and hasattr(fr_args, "__dict__"):
            fr_args = vars(fr_args)
        fr_kw = {k: fr_args[k] for k in ("d", "layers", "peak_layers", "no_frag") if isinstance(fr_args, dict) and k in fr_args}
        fr_model = FRNet(**fr_kw).to(DEVICE)
        fr_state = fr_ckpt.get("state") or fr_ckpt.get("state_dict") or fr_ckpt.get("model") or fr_ckpt if isinstance(fr_ckpt, dict) else fr_ckpt
        if isinstance(fr_state, dict) and "model" in fr_state and isinstance(fr_state["model"], dict):
            fr_state = fr_state["model"]
        fr_model.load_state_dict(fr_state); fr_model.eval(); fragfeat.warmup()
        sys.path.pop(0); sys.modules.pop("model", None)

        test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
        n_fr = 0
        for mid in ACTIVE_IDS:
            if time_left_s() < 450.0:
                break
            cur = STATE[mid]; grp = test_groups.get(mid)
            if len(cur) <= 4 or grp is None:
                continue
            sp_list = []
            for r in grp.itertuples(index=False):
                mz = np.asarray(r.ms2_mzs, np.float64).ravel(); it = np.asarray(r.ms2_normalized_intensities, np.float64).ravel()
                if mz.size >= 2 and it.size >= 2:
                    pol = -1 if ("neg" in str(r.ionization_mode).lower() or str(r.adduct).endswith("-")) else 1
                    sp_list.append(dict(mz=mz, it=it, adduct=str(r.adduct), mode=pol, prec=float(r.precursor_mz)))
            if not sp_list:
                continue
            ms = fragfeat.merge_spectra(sp_list)
            if ms is None or len(ms["mz"]) < 3:
                continue
            qtab = fragfeat.query_table(ms); tail = cur[3:25]
            feats, f_idx = [], []
            for ti, c in enumerate(tail):
                f = fragfeat.featurize(ms, qtab, c["smiles"])
                if f is not None:
                    feats.append(f); f_idx.append(ti)
            if len(feats) < 2:
                continue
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
            with torch.inference_mode():
                fr_raw = fr_model(batch_d).cpu().numpy()
            fr_z = (fr_raw - fr_raw.mean()) / max(1e-6, float(fr_raw.std()))
            ord_s = {ti: float(-(ti + 4)) for ti in range(len(tail))}
            for pos_i, zv in zip(f_idx, fr_z):
                ord_s[pos_i] += 3.0 * float(zv)
            STATE[mid] = cur[:3] + [tail[ti] for ti, _ in sorted(ord_s.items(), key=lambda kv: kv[1], reverse=True)] + cur[25:]
            n_fr += 1
        print(f"[Stage7a] FRNet Ranks 4-25 reranked {n_fr} mols in {time.time() - t7a:.1f}s")
except Exception as st7a_exc:
    print(f"[Warn] Stage 7a FRNet skipped cleanly: {st7a_exc!r}")

try:
    if time_left_s() > 300.0 and NEURAL_EVIDENCE:
        t7b = time.time()
        (TMP_CACHE / "frag_rescore.py").write_text(FRAG_SRC, encoding="utf-8")
        if str(TMP_CACHE) not in sys.path:
            sys.path.insert(0, str(TMP_CACHE))
        import frag_rescore as frag
        frag.fragment_levels("CCOC(=O)c1ccccc1O")

        frag_cache = {}
        test_groups = {str(mid): grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
        n_px_top1 = n_px_swaps = n_px_tail = 0

        for mid in ACTIVE_IDS:
            if time_left_s() < 240.0:
                break
            cur = STATE.get(mid, [])
            ev_map = NEURAL_EVIDENCE.get(mid)
            grp = test_groups.get(mid)
            if len(cur) < 3 or not ev_map or grp is None or mid in PC_PROMOTED:
                continue
            anchor = smiles_formula(cur[0]["smiles"])
            if not anchor:
                continue

            by_b = defaultdict(list)
            for r in grp.itertuples(index=False):
                mz = np.asarray(r.ms2_mzs, float).ravel(); it = np.asarray(r.ms2_normalized_intensities, float).ravel()
                k = min(len(mz), len(it)); mz, it = mz[:k], it[:k]
                good = np.isfinite(mz) & np.isfinite(it) & (it > 0)
                if good.sum() < 5:
                    continue
                ord_p = np.argsort(it[good])[-120:]
                e_v = extract_ce_mean(getattr(r, "collision_energy_ev", None))
                pol = 1 if str(r.ionization_mode).lower().startswith("pos") else -1
                by_b[(str(r.adduct), round(e_v / 10.0))].append((int(good.sum()), dict(mz=mz[good][ord_p], it=it[good][ord_p], adduct=str(r.adduct), prec=float(r.precursor_mz), mode=pol)))
            specs_px = [v for bk in sorted(by_b) for _, v in sorted(by_b[bk], key=lambda x: -x[0])[:2]][:12]
            if len(specs_px) < 2:
                continue

            smis_list = [c["smiles"] for c in cur]
            cand_px = list(smis_list[:min(12, len(cur))])
            cur_keys = {c["key"] for c in cur}
            outs_rows = []
            for osmi, oev in ev_map.items():
                if oev.get("out_src") and GUARD.is_hard_valid(osmi) and canonical_ik14(osmi) not in cur_keys and smiles_formula(osmi) == anchor:
                    cand_px.append(osmi); outs_rows.append(oev["obj"])
                    if len(outs_rows) >= 8:
                        break

            opt = np.asarray([np.nan if v is None else v for v in frag.score_molecule(specs_px, cand_px, cache=frag_cache)], float)
            old = np.asarray([np.nan if v is None else v for v in frag.score_molecule(specs_px, cand_px, cfg=frag.BASELINE_CFG, cache=frag_cache)], float)
            if not np.isfinite(opt).all() or not np.isfinite(old).all():
                continue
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
                    if s not in ev_map or smiles_formula(s) != anchor:
                        continue
                    j = pos_px[s]; ev_c = ev_map[s]
                    if not np.isfinite(opt[j]) or opt[j] < 0.27:
                        continue
                    margin = float(opt[j] - opt[lp]); oldm = float(old[j] - old[lp])
                    if margin < 0.095 or oldm < 0.028 or (energy[:, j] > energy[:, lp] + 0.025).mean() < 0.70:
                        continue
                    nmargin = (ev_c["neural_score"] - lead_ev["neural_score"]) / nsd
                    if nmargin < 0.23 or ev_c["neural_cos"] < lead_ev["neural_cos"] + 0.003 or ev_c["neural_fp"] < lead_ev["neural_fp"] - 0.012:
                        continue
                    supports = int(s in e2_smis) + int(s in pc_smis) + int(s in bt_smis)
                    sim_vote = 0
                    for d_sim in (ICE_SCORES.get(mid, {}), GL_SCORES.get(mid, {})):
                        sa, sb = d_sim.get(s), d_sim.get(leader)
                        if sa is not None and sb is not None:
                            sim_vote += (1 if sa >= sb else (-1 if sa < sb - 0.35 else 0))
                    if (supports < 1 and sim_vote < 1) or sim_vote <= -1:
                        continue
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
                if swaps >= 2:
                    break
            n_px_swaps += swaps

            if outs_rows and len(res_cur) == 25 and res_cur[-1]["smiles"] in pos_px and res_cur[-1]["smiles"] in ev_map:
                lp_t = pos_px[res_cur[-1]["smiles"]]; ev_last = ev_map[res_cur[-1]["smiles"]]
                elig = []
                for oc in outs_rows:
                    osmi = oc["smiles"]; j = pos_px[osmi]; ev_o = ev_map.get(osmi)
                    if not ev_o or not np.isfinite(opt[j]) or opt[j] < 0.28:
                        continue
                    fm = float(opt[j] - opt[lp_t])
                    if fm < 0.065 or old[j] - old[lp_t] < 0.02 or (energy[:, j] > energy[:, lp_t] + 0.01).mean() < 0.65:
                        continue
                    if ev_o["neural_score"] < ev_last["neural_score"] + 0.22 * nsd or ev_o["neural_cos"] <= ev_last["neural_cos"] or ev_o["neural_fp"] <= ev_last["neural_fp"]:
                        continue
                    sup = int(osmi in e2_smis) + int(osmi in pc_smis) + int(osmi in bt_smis)
                    elig.append((fm + 0.015 * sup, oc))
                if elig:
                    res_cur[-1] = max(elig, key=lambda q: q[0])[1]
                    n_px_tail += 1
            STATE[mid] = res_cur
            if len(frag_cache) > 35000:
                frag_cache.clear()
        print(f"[Stage7b] Parallax Physical overlay: top1_moves={n_px_top1}, swaps={n_px_swaps}, tail={n_px_tail} in {time.time() - t7b:.1f}s")
    atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "07_parallax_frnet", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st7b_exc:
    print(f"[Warn] Stage 7b Parallax skipped safely: {st7b_exc!r}")


# %% [markdown]
# ## Stage 8: `VT0` Tail Padding + `UNIQ 1.1` + `E180X` + Full `ScientificGuard` Retry & 3D Audit

# %%
try:
    t8 = time.time()
    vt_mass_p, vt_smi_p = find_file("vt_mass.npy"), find_file("vt_smiles.npy")
    if vt_mass_p and vt_smi_p and time_left_s() > 120.0:
        vt_m, vt_s = np.load(vt_mass_p, mmap_mode="r"), np.load(vt_smi_p, mmap_mode="r")
        n_vt = 0
        for mid in ACTIVE_IDS:
            if len(STATE[mid]) >= 25 or TARGET_MASS.get(mid, 0.0) <= 0:
                continue
            ppm_fac = (1.0 - 1.5e-6) if CONTEXT_BY_MID.get(mid, {}).get("is_timstof", True) else 1.0
            qm_cal = TARGET_MASS[mid] * ppm_fac
            tol = max(0.004, qm_cal * 10e-6)
            lo, hi = int(np.searchsorted(vt_m, qm_cal - tol, "left")), int(np.searchsorted(vt_m, qm_cal + tol, "right"))
            seen_k = {c["key"] for c in STATE[mid]}
            added = 0
            for vi in range(lo, min(hi, lo + 40)):
                rs = vt_s[vi]
                smi = rs.decode("utf-8", errors="ignore") if isinstance(rs, (bytes, np.bytes_)) else str(rs)
                if not GUARD.is_hard_valid(smi):
                    continue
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
    print(f"[Stage8b] UNIQ 1.1 hedged {n_uniq_swap} Rank-1 collisions | sunk {n_uniq_sink} tail shadows")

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

    # Stage 8d: Final ScientificGuard + Bounded Retry & 3D ETKDGv3 Audit (top_k_3d=5)
    t8d = time.time()
    n_retries_total = 0
    for mid in ACTIVE_IDS:
        overflow = (
            list(FUSION_OVERFLOW.get(mid, []))
            + list((ENG_LISTS.get(mid) or {}).get("smiles", []))
            + list(BASE_TAIL.get(mid, []))
            + list((PC_LISTS.get(mid) or {}).get("pc", []))
        )
        accepted, events = RETRY_RANKER.filter_and_rank(
            mid,
            STATE.get(mid, []),
            overflow_cands=overflow,
            fallback_cands=list(NP_FALLBACK_SMIS) + list(FALLBACK_SMIS),
            context=CONTEXT_BY_MID.get(mid),
            target_k=25,
            top_k_3d=5,
            max_retries=50,
        )
        STATE[mid] = accepted
        n_retries_total += sum(1 for e in events if e.action in ("REJECT", "PROMOTE_RETRY", "FALLBACK_FILL"))
    print(f"[Stage8d] GuardRetryRanker finished {len(ACTIVE_IDS)} mols in {time.time() - t8d:.1f}s | retry_events={n_retries_total} | stats={dict(RETRY_RANKER.stats)}")
except Exception as st8_exc:
    print(f"[Warn] Stage 8 cleanup skipped safely: {st8_exc!r}")
    traceback.print_exc()

# Atomic Final Submission + Comprehensive Scientific & Schema Verification
final_rows = []
for mid in SAMPLE_IDS:
    smis = [c["smiles"] for c in STATE.get(mid, [])]
    smis = dedup_top25(smis, extra_fallback=NP_FALLBACK_SMIS, run_3d=True, mid=mid, context=CONTEXT_BY_MID.get(mid))
    final_rows.append((mid, ";".join(smis[:25])))

_final_df = pd.DataFrame(final_rows, columns=["molecule_id", "smiles"])
assert len(_final_df) == len(SAMPLE_IDS) and _final_df["molecule_id"].tolist() == SAMPLE_IDS
_tmp_fin = WORK / ".sub_final.tmp.csv"
_final_df.to_csv(_tmp_fin, index=False)
os.replace(_tmp_fin, SUB_PATH)
print(f"[Checkpoint:final] Atomic submission saved ({len(_final_df)} rows) -> {SUB_PATH} | elapsed={elapsed_s():.1f}s", flush=True)

audit_rep = audit_submission_records(
    final_rows,
    sample_ids=SAMPLE_IDS,
    context_by_mid=CONTEXT_BY_MID,
    top_k_3d=3,
    guard=GUARD,
)
audit_payload = {
    "variant": DEFAULT_VARIANT,
    "device": DEVICE,
    "elapsed_s": round(elapsed_s(), 2),
    "n_active_mols": len(ACTIVE_IDS),
    "retry_ranker": RETRY_RANKER.summary(),
    "submission_audit": audit_rep,
}
AUDIT_PATH.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

assert audit_rep["sample_alignment_ok"] is True, "sample_submission molecule_id order mismatch!"
assert audit_rep["empty_or_bad_len_rows"] == 0, f"Empty/bad length rows: {audit_rep['empty_or_bad_len_rows']}"
assert audit_rep["hard_failures"] == 0, f"Hard chemical failures remain: {audit_rep['hard_failures']} ({audit_rep['hard_failure_reasons']})"
assert audit_rep["duplicate_ik14_rows"] == 0, f"Duplicate IK14 rows remain: {audit_rep['duplicate_ik14_rows']}"
print(
    f"[Invariant Check] OK: {audit_rep['n_rows']} rows | hard_failures=0 | duplicate_ik14=0 | "
    f"radicals=0 | salts=0 | etkdg_3d_checked={audit_rep['etkdg_3d_checked']} (fails={audit_rep['etkdg_3d_hard_failures']}) | "
    f"soft_warnings={audit_rep['soft_warnings']}"
)

shutil.rmtree(TMP_CACHE, ignore_errors=True)
print(f"[DONE] Enveda CASMI 2026 v13 ({DEFAULT_VARIANT} / device={DEVICE}) complete in {elapsed_s():.1f}s")
