# %% [markdown]
# # Enveda CASMI 2026 — v11 Hardened Full-Capacity CPU Pipeline
# Multi-stage CPU-saturated architecture (`OMP`/`MKL`/`NUMBA`/`PyTorch` all-core threading) with stage-wise atomic `submission.csv` checkpoints and strict wall-clock guards:
# 1. **Pinned `RDKit 2026.03.3`** tautomer-canonical `InChIKey14` matching the competition judge.
# 2. **Engine 1 (`casmi26-v3-models` + `casmi26-v2-pool`)**: Numba parallel spectral library + analog propagation + Class-3 `derive.py` + `FPNet` ensemble (`fpnet_full1`, `fpnet_0`, `fpnet_fold0..4`) + MetFrag-lite `pool_frag_mass.npy` + Subformula + **LightGBM 93-feature `RankerBag`**.
# 3. **NIST-Clean External Spectral Overlay**: `MassBank` (`139k`, `is_casmi_subset == False`) + `GNPS Full` (`ext_mz/ext_in`, NIST rows stripped) with `-1.5 ppm` timsTOF drift calibration & Dual-Mode `3.0 ppm` sync.
# 4. **Triple Neural Spectrum-Structure Ensemble** (`spec_v1` + `x1full` + `scorer-v2`) with shared RDKit FP cache & Leader-Safe RRF (`w_top=0.25`, `w_mid=0.75`, `offset=3.0`).
# 5. **`N-1c` Transductive Congener Molecular Network** (`cos >= 0.60`, `lambda=0.35`, `lib_shield=0.90`).
# 6. **NP Knowledge Table + PubChem Popularity Prior + `47.7M VT0` Recall Rescue** (`mmap`).
# 7. **`FRNet` (`casmi26-fr3to25-clean`) Ranks 3–25** + **Budgeted CPU `GLACIER` & `ICEBERG`** + **`APRIOR` + `UNIQ 1.1`**.

# %%
import os
import sys
import time

SESSION_T0 = time.time()
N_CPU = max(1, os.cpu_count() or 4)
HARD_LIMIT_S = 8.15 * 3600.0  # Safe margin below Kaggle's 9h ceiling

# Maximize CPU thread utilization before numeric libraries initialize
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

import glob
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import traceback
import types
from collections import defaultdict
from pathlib import Path

# Install exact offline RDKit 2026.3.3 wheel matching runtime Python
_py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
_whls = sorted(glob.glob(f"/kaggle/input/**/rdkit*{_py_tag}*.whl", recursive=True))
if not _whls:
    _whls = sorted(glob.glob("/kaggle/input/**/rdkit*2026*3*3*.whl", recursive=True))
if not _whls:
    _whls = sorted(glob.glob(f"./wheels/rdkit*{_py_tag}*.whl"))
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
# Dynamic asset discovery & Hardened I/O
SEARCH_ROOTS = ("/kaggle/input", str(Path.home() / ".cache/kagglehub"), "./data", "./checkpoints", ".")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./working")
WORK.mkdir(parents=True, exist_ok=True)
SUB_PATH = WORK / "submission.csv"


def find_file(pattern: str, roots=SEARCH_ROOTS) -> Path | None:
    for root in roots:
        if not Path(root).exists():
            continue
        hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
        if hits:
            return Path(hits[0])
    return None


def find_files(pattern: str, roots=SEARCH_ROOTS) -> list[Path]:
    out, seen = [], set()
    for root in roots:
        if not Path(root).exists():
            continue
        for h in sorted(glob.glob(f"{root}/**/{pattern}", recursive=True)):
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
        ok = "ms2_mzs" in cols
        if not ok:
            print(f"[PathSkip] {p} missing ms2_mzs; cols={sorted(cols)[:12]}")
        return ok
    except Exception as exc:
        print(f"[PathWarn] schema inspect error on {p}: {exc!r}")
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
    # Fallback: resolve test/sample_sub and train independently, requiring ms2_mzs on train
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

print(f"[Paths] COMP_DIR={COMP_DIR} | TRAIN_PATH={TRAIN_PATH}")

SAMPLE_SUB = pd.read_csv(SAMPLE_SUB_PATH, dtype=str)
SAMPLE_IDS = SAMPLE_SUB["molecule_id"].tolist()
_spec_ids = pd.read_parquet(TEST_PATH, columns=["spectrum_id"])["spectrum_id"].astype(str)
TEST_SIG = hashlib.md5(",".join(sorted(_spec_ids)).encode()).hexdigest()
VISIBLE_TEST_MD5 = "654e030e4173780e945252b4a5adf70b"
IS_RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or (TEST_SIG != VISIBLE_TEST_MD5)
print(f"[Data] IS_RERUN={IS_RERUN} | n_test_mols={len(SAMPLE_IDS)} | TEST_SIG={TEST_SIG}")

# Official RDKit 2026.03.3 metric key
_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(1000)
_TAUT_ENUM.SetMaxTransforms(1000)
_IK14_CACHE: dict[str, str] = {}
_FORMULA_CACHE: dict[str, str] = {}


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
        if not isinstance(s, str) or not s or ";" in s:
            continue
        ck = canonical_ik14(s)
        if ck and ck not in seen:
            seen.add(ck)
            out.append(s)
        if len(out) >= 25:
            break
    if not out:
        out = ["CCO"]
    return out


def atomic_write_submission(cand_by_mid: dict[str, list[str]], stage_tag: str, extra_fallback: list[str] = ()):
    rows = []
    for mid in SAMPLE_IDS:
        clean_list = dedup_top25(cand_by_mid.get(mid, []), extra_fallback)
        rows.append({"molecule_id": mid, "smiles": ";".join(clean_list)})
    sub = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    assert list(sub.columns) == ["molecule_id", "smiles"]
    assert len(sub) == len(SAMPLE_IDS)
    assert (sub["molecule_id"].values == SAMPLE_SUB["molecule_id"].values).all()
    assert sub["smiles"].notna().all() and (sub["smiles"].str.len() > 0).all()
    assert sub["smiles"].str.split(";").map(len).max() <= 25

    tmp = WORK / "submission.tmp.csv"
    sub.to_csv(tmp, index=False)
    shutil.copy2(tmp, WORK / f"submission_stage_{stage_tag}.csv")
    os.replace(tmp, SUB_PATH)
    print(f"[Checkpoint:{stage_tag}] Atomic submission saved ({len(sub)} rows) | elapsed={elapsed_s():.1f}s", flush=True)


# Immediate emergency baseline file so submission.csv always exists even in worst-case interrupt
atomic_write_submission({}, "00_init")

# %%
# Shared state container updated progressively across stages
test_df = pd.read_parquet(TEST_PATH)
test_df["molecule_id"] = test_df["molecule_id"].astype(str)

# STATE[mid]: list of dicts {"smiles": str, "key": str, "formula": str, "score": float}
STATE: dict[str, list[dict]] = {mid: [] for mid in SAMPLE_IDS}
LIB_MAX: dict[str, float] = {mid: 0.0 for mid in SAMPLE_IDS}
TARGET_MASS: dict[str, float] = {}
NP_FALLBACK_SMIS: list[str] = []

ADDUCT_TO_DELTA = {
    "[M+H]+": (1.007276, +1),
    "[M+NH4]+": (18.033823, +1),
    "[M-H2O+H]+": (-17.003288, +1),
    "[M+H-H2O]+": (-17.003288, +1),
    "[M-2H2O+H]+": (-35.013853, +1),
    "[M+Na]+": (22.989220, +1),
    "[M+K]+": (38.963158, +1),
    "[M+Li]+": (7.015456, +1),
    "[M]+": (0.0, +1),
    "[M-H]-": (-1.007276, -1),
    "[M-H2O-H]-": (-19.018390, -1),
    "[M+CH2O2-H]-": (44.998201, -1),
    "[M+HCOO]-": (44.998201, -1),
    "[M+FA-H]-": (44.998201, -1),
    "[M+Cl]-": (34.969402, -1),
}


def compute_neutral_mass(pmz: float, adduct: str, ppm_cal: float = -1.5) -> tuple[float, int]:
    d, pol = ADDUCT_TO_DELTA.get(str(adduct).strip(), (1.007276, +1))
    mz_c = float(pmz) * (1.0 + ppm_cal * 1e-6) if ppm_cal != 0.0 else float(pmz)
    return mz_c - d, pol


def extract_ce_mean(v) -> float:
    try:
        if v is None:
            return float("nan")
        arr = np.asarray(v, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        return float(arr.mean()) if arr.size else float("nan")
    except Exception:
        return float("nan")


def ce_count(v) -> int:
    try:
        if v is None:
            return 1
        arr = np.asarray(v).ravel()
        return max(1, len(arr))
    except Exception:
        return 1


for mid, grp in test_df.groupby("molecule_id", sort=False):
    ms = [compute_neutral_mass(r.precursor_mz, r.adduct, ppm_cal=-1.5)[0] for r in grp.itertuples(index=False)]
    TARGET_MASS[mid] = float(np.median(ms)) if ms else 0.0

# %% [markdown]
# ## Stage 1: Multi-Core `Engine 1` (`Library` + `Pool` + `derive.py` + `FPNet` Ensemble + `LightGBM RankerBag`)

# %%
ENGINE_WORK = WORK / "engine_work"
ENGINE_WORK.mkdir(parents=True, exist_ok=True)
CASMI_CODE_ROOT = None
ENGINE_OBJ = None
POOL_OBJ = None
LIB_OBJ = None
RANKER_OBJ = None
POOL_DIR = None

try:
    t1 = time.time()
    fpnet_py = find_file("casmi26-v3-models/code/casmi/fpnet.py") or find_file("casmi/fpnet.py")
    pool_meta_p = find_file("casmi26-v2-pool/pool_meta.parquet") or find_file("pool_meta.parquet")
    ranker_p = find_file("casmi26-v3-models/ranker_0.pkl") or find_file("ranker_0.pkl")
    assert fpnet_py and pool_meta_p and ranker_p, "Core v3-models / v2-pool assets missing!"

    CASMI_CODE_ROOT = fpnet_py.parent.parent
    POOL_DIR = pool_meta_p.parent

    # Symlink pool binaries into writable ENGINE_WORK without copying gigabytes
    for fname in ("pool_meta.parquet", "pool_fp.npy", "fp_bits.npy", "pool_frag_off.npy", "pool_frag_mass.npy", "train_structs.parquet"):
        src_f = POOL_DIR / fname
        dst_f = ENGINE_WORK / fname
        if src_f.exists() and not dst_f.exists():
            os.symlink(src_f, dst_f)

    sys.path.insert(0, str(CASMI_CODE_ROOT))
    from casmi import build as casmi_build, chem as casmi_chem, fpnet as casmi_fpnet, library as casmi_lib, pool as casmi_pool, ranker as casmi_ranker, engine as casmi_engine

    # Build cleaned Numba library cache cleanly (guard unknown ingest_lib with fillna(-1))
    if not (ENGINE_WORK / "spec_meta.parquet").is_file():
        st = pd.read_parquet(ENGINE_WORK / "train_structs.parquet", columns=["inchikey14", "sid"])
        k2s = dict(zip(st.inchikey14, st.sid))
        pf = pq.ParquetFile(TRAIN_PATH)
        b_cols = [
            "inchikey14", "ingest_lib", "instrument_type", "adduct", "ionization_mode", "precursor_mz",
            "precursor_error_ppm", "collision_energy_ev", "collision_energy_orig_units",
            "base_peak_intensity", "num_peaks", "ms2_mzs", "ms2_normalized_intensities",
        ]
        avail_s = _arrow_col_names(TRAIN_PATH)
        b_cols = [c for c in b_cols if c in avail_s]
        metas, offs, mzs, its = [], [], [], []
        total = 0
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=b_cols)
            mzc = t.column("ms2_mzs").combine_chunks()
            itc = t.column("ms2_normalized_intensities").combine_chunks()
            off = mzc.offsets.to_numpy().astype(np.int64)
            mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float64)
            it = itc.values.to_numpy(zero_copy_only=False).astype(np.float64)
            prec = t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
            o2, m2, i2 = casmi_build.clean_block(off, mz, it, prec, 0.001, 512, 2.0)
            d = t.drop_columns(["ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
            ce = d["collision_energy_ev"] if "collision_energy_ev" in d.columns else [None] * len(d)
            d["ce_mean"] = [float(np.mean(x)) if x is not None and len(x) else np.nan for x in ce]
            d["ce_min"] = [float(np.min(x)) if x is not None and len(x) else np.nan for x in ce]
            d["ce_max"] = [float(np.max(x)) if x is not None and len(x) else np.nan for x in ce]
            d["ce_n"] = [len(x) if x is not None else 0 for x in ce]
            if "collision_energy_ev" in d.columns:
                d = d.drop(columns=["collision_energy_ev"])
            d["sid"] = d["inchikey14"].map(k2s).fillna(-1).astype(np.int64)
            d["lib"] = d["ingest_lib"].map(casmi_build.LIB_IX).fillna(-1).astype(np.int8)
            d["instr"] = d["instrument_type"].map(casmi_build.instr_family).astype(np.int8) if "instrument_type" in d.columns else np.full(len(d), 5, dtype=np.int8)
            d["adduct_ix"] = d["adduct"].map(casmi_chem.adduct_index).astype(np.int16)
            d["mode"] = np.where(d["ionization_mode"].astype(str).str.lower() == "positive", 1, -1).astype(np.int8)
            d["nm"] = casmi_chem.neutral_mass(d["precursor_mz"].values, d["adduct"].values)
            d["n_clean"] = np.diff(o2).astype(np.int32)
            for drop_c in ("inchikey14", "ingest_lib", "instrument_type", "ionization_mode"):
                if drop_c in d.columns:
                    d = d.drop(columns=[drop_c])
            metas.append(d)
            offs.append(o2[1:] + total)
            mzs.append(m2)
            its.append(i2)
            total += len(m2)
            if rg % 10 == 0:
                print(f"[Stage1] spec_cache rg {rg}/{pf.metadata.num_row_groups} ({total:,} peaks, {time.time() - t1:.1f}s)", flush=True)
        meta_df = pd.concat(metas, ignore_index=True)
        np.save(ENGINE_WORK / "spec_off.npy", np.concatenate([[0]] + offs).astype(np.int64))
        np.save(ENGINE_WORK / "spec_mz.npy", np.concatenate(mzs))
        np.save(ENGINE_WORK / "spec_it.npy", np.concatenate(its))
        meta_df.to_parquet(ENGINE_WORK / "spec_meta.parquet", index=False)
        print(f"[Stage1] Built spec_cache: {len(meta_df):,} spectra in {time.time() - t1:.1f}s")

    LIB_OBJ = casmi_lib.Library(str(ENGINE_WORK), verbose=True)
    POOL_OBJ = casmi_pool.Pool(str(ENGINE_WORK), load_frag=True, verbose=True)
    train_fp = np.load(POOL_DIR / "train_fp_sel.npy", mmap_mode="r")
    RANKER_OBJ = casmi_ranker.RankerBag.load(str(ranker_p))

    # Load compatible FPNet checkpoints (matching pool.nbits)
    cand_ckpts = []
    for pat in ("fpnet_full1.pt", "fpnet_0.pt", "fpnet_1.pt", "fpnet_fold*.pt"):
        for p in find_files(pat):
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                if isinstance(ck, dict) and ck.get("nbits") == POOL_OBJ.nbits and "model" in ck:
                    cand_ckpts.append(str(p))
            except Exception:
                pass
    cand_ckpts = list(dict.fromkeys(cand_ckpts))
    # Cap at 5 models on CPU for optimal speed/variance ratio
    use_ckpts = cand_ckpts[:5]
    print(f"[Stage1] Loading FPNet ModelBank ({len(use_ckpts)}/{len(cand_ckpts)} ckpts) on {DEVICE}: {[Path(c).name for c in use_ckpts]}")
    bank = casmi_fpnet.ModelBank(use_ckpts, device=DEVICE) if use_ckpts else None

    ecfg = casmi_engine.EngineCfg(
        ppm_win=10.0,
        ppm_fallback=30.0,
        frag_max_cand=600,
        generate=True,
        gen_n_analog=6,
        gen_min_sim=0.30,
        gen_max_total=150,
    )
    ENGINE_OBJ = casmi_engine.Engine(LIB_OBJ, POOL_OBJ, train_fp, ecfg, bank=bank, verbose=True)

    # True Structure-Disjoint S2 Validation inside Engine 1 on 50 enveda-np-examples molecules
    try:
        np_lib_ix = casmi_build.LIB_IX.get("enveda-np-examples", 9)
        ev_idx = np.where((LIB_OBJ.lib == np_lib_ix) & (LIB_OBJ.sid >= 0))[0]
        if len(ev_idx) > 0:
            ev_sids = pd.unique(LIB_OBJ.sid[ev_idx])[:50]
            s2_rrs = []
            for s_id in ev_sids:
                s_id = int(s_id)
                s_key = LIB_OBJ.struct_key[s_id]
                s_pid = POOL_OBJ.key2pid.get(s_key, -1)
                sp_idx = np.where(LIB_OBJ.sid == s_id)[0][:16]
                specs_cv = []
                for idx_r in sp_idx:
                    a, b = int(LIB_OBJ.off[idx_r]), int(LIB_OBJ.off[idx_r + 1])
                    ad_ix = int(LIB_OBJ.adduct_ix[idx_r])
                    ad_str = casmi_chem.ADDUCT_LIST[ad_ix] if 0 <= ad_ix < len(casmi_chem.ADDUCT_LIST) else "[M+H]+"
                    specs_cv.append(dict(
                        mz=LIB_OBJ.mz[a:b], it=LIB_OBJ.it[a:b],
                        mode=int(LIB_OBJ.mode[idx_r]), adduct=ad_str,
                        prec=float(LIB_OBJ.prec[idx_r]),
                        ce=float(LIB_OBJ.meta.ce_mean.iloc[idx_r]),
                        ce_n=int(LIB_OBJ.meta.ce_n.iloc[idx_r]),
                    ))
                excl_mask = (LIB_OBJ.sid == s_id)
                C_cv, X_cv, _ = ENGINE_OBJ.run(
                    specs_cv, float(LIB_OBJ.struct_mass[s_id]),
                    exclude=excl_mask, exclude_sid=s_id, drop_pid=-1,
                )
                if len(C_cv.key) > 0:
                    X_df = pd.DataFrame(X_cv, columns=casmi_engine.FEATURES)
                    X_in = X_df[RANKER_OBJ.features].to_numpy(np.float32)
                    preds_cv = np.mean([b.predict(X_in, num_threads=N_CPU) for b in RANKER_OBJ.boosters], axis=0)
                    ord_cv = np.argsort(-preds_cv, kind="stable")[:25]
                    rr = 0.0
                    for rk, ci in enumerate(ord_cv, start=1):
                        if canonical_ik14(C_cv.smiles[ci]) == s_key:
                            rr = 1.0 / rk
                            break
                    s2_rrs.append(rr)
            print(f"[Stage1] True Structure-Disjoint S2 Validation (50 NP mols, MRR@25): {np.mean(s2_rrs):.4f}")
    except Exception as cv_exc:
        print(f"[Warn] S2 validation check skipped: {cv_exc!r}")

    # Run Engine 1 across all test molecules
    t_eng = time.time()
    test_groups = {mid: grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
    for mi, mid in enumerate(SAMPLE_IDS):
        if mi > 0 and mi % 100 == 0:
            print(f"[Stage1] Engine 1 scored {mi}/{len(SAMPLE_IDS)} | elapsed={time.time() - t_eng:.1f}s", flush=True)
        grp = test_groups.get(mid)
        if grp is None or len(grp) == 0:
            continue
        if "base_peak_intensity" in grp.columns:
            grp = grp.sort_values("base_peak_intensity", ascending=False)
        specs = []
        masses = []
        for r in grp.itertuples(index=False):
            nm, pol = compute_neutral_mass(r.precursor_mz, r.adduct, ppm_cal=-1.5)
            masses.append(nm)
            ce_v = extract_ce_mean(getattr(r, "collision_energy_ev", None))
            specs.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=int(pol),
                adduct=str(r.adduct),
                prec=float(r.precursor_mz),
                ce=ce_v,
                ce_n=ce_count(getattr(r, "collision_energy_ev", None)),
            ))
        target = float(np.median(masses))
        TARGET_MASS[mid] = target
        try:
            C, X, info = ENGINE_OBJ.run(specs, target)
            LIB_MAX[mid] = float(info.get("lib_max", 0.0))
            if len(C.smiles) > 0:
                X_df = pd.DataFrame(X, columns=casmi_engine.FEATURES)
                X_in = X_df[RANKER_OBJ.features].to_numpy(np.float32)
                scores = np.mean([b.predict(X_in, num_threads=N_CPU) for b in RANKER_OBJ.boosters], axis=0)
                ord_i = np.argsort(-scores, kind="stable")[:60]
                seen_k, cands = set(), []
                for idx_c in ord_i:
                    smi = str(C.smiles[idx_c])
                    ck = canonical_ik14(smi) or str(C.key[idx_c])
                    if ck and ck not in seen_k:
                        seen_k.add(ck)
                        cands.append({
                            "smiles": smi,
                            "key": ck,
                            "formula": str(C.formula[idx_c]) or smiles_formula(smi),
                            "score": float(scores[idx_c]),
                        })
                STATE[mid] = cands
        except Exception as row_exc:
            if mi < 5:
                print(f"[Warn] Engine 1 failed for {mid}: {row_exc!r}")

    atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "01_engine1")
except Exception as st1_exc:
    print(f"[CRITICAL WARN] Stage 1 Engine 1 encountered error, keeping fallback: {st1_exc!r}")
    traceback.print_exc()

# %% [markdown]
# ## Stage 2: Controlled NIST-Clean External Spectral Library Overlay (`MassBank` + `GNPS Full`) & timsTOF Mass Sync

# %%
try:
    if time_left_s() > 1800.0:
        t2 = time.time()
        BIN_MIN, BIN_MAX, BIN_STEP = 20.0, 1200.0, 0.5
        N_BINS = int((BIN_MAX - BIN_MIN) / BIN_STEP)

        def clean_peaks_arr(mz, it, prec: float):
            mz = np.asarray(mz, np.float32).ravel()
            it = np.asarray(it, np.float32).ravel()
            k = min(mz.size, it.size)
            if k == 0:
                return np.empty(0, np.float32), np.empty(0, np.float32)
            mz, it = mz[:k], it[:k]
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz <= prec + 2.0) & (it > 0.0)
            mz, it = mz[ok], it[ok]
            if mz.size == 0:
                return mz, it
            it = it / max(1e-9, float(it.max()))
            keep = it >= 0.005
            mz, it = mz[keep], it[keep]
            o = np.argsort(mz)
            return mz[o], it[o]

        def spectral_cos(mz1, it1, mz2, it2, tol=0.02):
            if mz1.size < 4 or mz2.size < 4:
                return 0.0, 0
            w1 = np.sqrt(mz1 * it1)
            w2 = np.sqrt(mz2 * it2)
            n1, n2 = float(np.linalg.norm(w1)), float(np.linalg.norm(w2))
            if n1 == 0.0 or n2 == 0.0:
                return 0.0, 0
            w1, w2 = w1 / n1, w2 / n2
            i = j = matched = 0
            dot = 0.0
            while i < mz1.size and j < mz2.size:
                d = float(mz1[i] - mz2[j])
                if abs(d) <= tol:
                    dot += float(w1[i] * w2[j])
                    matched += 1
                    i += 1
                    j += 1
                elif d < 0.0:
                    i += 1
                else:
                    j += 1
            return dot, matched

        # Gather target neutral masses to prefilter external libraries quickly
        q_nm_all = np.sort(np.array([v for v in TARGET_MASS.values() if v > 0], dtype=np.float64))

        def in_q_window(nm_arr: np.ndarray) -> np.ndarray:
            idx = np.searchsorted(q_nm_all, nm_arr)
            ok = np.zeros(len(nm_arr), dtype=bool)
            for off in (-1, 0):
                ii = np.clip(idx + off, 0, max(0, len(q_nm_all) - 1))
                tol = np.maximum(0.01, q_nm_all[ii] * 20e-6)
                ok |= np.abs(q_nm_all[ii] - nm_arr) <= tol
            return ok

        ext_refs = []  # (nm, pol, pmz, smi, ik14, mz, it_linear)
        # 1) MassBank harmonized
        mb_p = find_file("spectra.parquet")
        if mb_p is not None and len(q_nm_all) > 0:
            mb = pd.read_parquet(mb_p)
            if {"smiles", "precursor_mz", "adduct", "mzs", "intensities"}.issubset(mb.columns):
                if "is_casmi_subset" in mb.columns:
                    mb = mb[~mb["is_casmi_subset"].fillna(False)].copy()
                if "source_library" in mb.columns:
                    mb = mb[~mb["source_library"].astype(str).str.lower().str.contains("nist", na=False)]
                nms, pols = [], []
                for pmz, add in zip(mb["precursor_mz"].to_numpy(np.float64), mb["adduct"].astype(str)):
                    m_v, p_v = compute_neutral_mass(pmz, add, ppm_cal=0.0)
                    nms.append(m_v)
                    pols.append(p_v)
                nm_arr = np.asarray(nms, dtype=np.float64)
                hit = in_q_window(nm_arr)
                for row_i in np.where(hit)[0]:
                    r = mb.iloc[row_i]
                    smi = str(r["smiles"])
                    ik = canonical_ik14(smi)
                    if not ik:
                        continue
                    mz_c, it_c = clean_peaks_arr(r["mzs"], r["intensities"], float(r["precursor_mz"]))
                    if mz_c.size >= 4:
                        ext_refs.append((float(nm_arr[row_i]), int(pols[row_i]), float(r["precursor_mz"]), smi, ik, mz_c, it_c))

        # 2) GNPS Full pre-extracted (ext_mz.npy, ext_in.npy, ext_meta.parquet) - NIST-clean!
        ext_meta_p = find_file("ext_meta.parquet")
        ext_mz_p = find_file("ext_mz.npy")
        ext_in_p = find_file("ext_in.npy")
        if ext_meta_p and ext_mz_p and ext_in_p and len(q_nm_all) > 0:
            em = pd.read_parquet(ext_meta_p)
            lib_col = next((c for c in ["source_library", "library", "collection", "src"] if c in em.columns), None)
            keep_mask = ~em[lib_col].astype(str).str.lower().str.contains("nist", na=False) if lib_col else np.ones(len(em), dtype=bool)
            smi_c = next((c for c in ["smiles", "normalized_smiles", "canonical_smiles"] if c in em.columns), None)
            pmz_c = next((c for c in ["precursor_mz", "pepmass"] if c in em.columns), None)
            add_c = next((c for c in ["adduct"] if c in em.columns), None)
            mode_c = next((c for c in ["ion_mode", "ionization_mode", "mode"] if c in em.columns), None)
            if smi_c and pmz_c:
                em_mz = np.load(ext_mz_p, mmap_mode="r")
                em_in = np.load(ext_in_p, mmap_mode="r")
                pmz_vals = em[pmz_c].to_numpy(np.float64)
                add_vals = em[add_c].astype(str).tolist() if add_c else ["[M+H]+"] * len(em)
                nms = np.array([compute_neutral_mass(p, a, ppm_cal=0.0)[0] for p, a in zip(pmz_vals, add_vals)], dtype=np.float64)
                hits = np.where(keep_mask & in_q_window(nms))[0]
                for ri in hits:
                    smi = str(em.iloc[ri][smi_c])
                    ik = canonical_ik14(smi)
                    if not ik:
                        continue
                    mz_raw = np.asarray(em_mz[ri], np.float32)
                    in_raw = np.asarray(em_in[ri], np.float32)
                    nz = mz_raw > 0
                    mz_v, in_v = mz_raw[nz], (in_raw[nz] ** 2)  # BUILD.json: stored as sqrt(intensity/max)
                    if mz_v.size >= 4:
                        pol_v = -1 if (mode_c and "neg" in str(em.iloc[ri][mode_c]).lower()) or add_vals[ri].endswith("-") else 1
                        ext_refs.append((float(nms[ri]), pol_v, float(pmz_vals[ri]), smi, ik, mz_v, in_v))

        ext_refs.sort(key=lambda x: x[0])
        ext_masses = np.array([x[0] for x in ext_refs], dtype=np.float64)
        print(f"[Stage2] Indexed {len(ext_refs):,} NIST-clean MassBank+GNPS mass-window spectra in {time.time() - t2:.1f}s")

        n_t1, n_t2 = 0, 0
        test_groups = {mid: grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
        for mid in SAMPLE_IDS:
            grp = test_groups.get(mid)
            if grp is None or len(ext_refs) == 0:
                continue
            best_t1 = (0.0, None, None)  # cos, ik, smi
            best_t2 = (0.0, None, None)
            for r in grp.itertuples(index=False):
                qm, qpol = compute_neutral_mass(r.precursor_mz, r.adduct, ppm_cal=-1.5)
                mz1, it1 = clean_peaks_arr(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if mz1.size < 4:
                    continue
                tol_da = 0.002 + qm * 10e-6
                lo = int(np.searchsorted(ext_masses, qm - tol_da, side="left"))
                hi = int(np.searchsorted(ext_masses, qm + tol_da, side="right"))
                for ri in range(lo, hi):
                    _, rpol, _, rsmi, rik, mz2, it2 = ext_refs[ri]
                    if rpol != qpol:
                        continue
                    cs, n_m = spectral_cos(mz1, it1, mz2, it2, tol=0.02)
                    if n_m >= 4:
                        if cs >= 0.80 and cs > best_t1[0]:
                            best_t1 = (cs, rik, rsmi)
                        elif 0.72 <= cs < 0.80 and cs > best_t2[0]:
                            best_t2 = (cs, rik, rsmi)

            cur = STATE[mid]
            if best_t1[1] is not None and best_t1[0] > LIB_MAX[mid]:
                n_t1 += 1
                LIB_MAX[mid] = max(LIB_MAX[mid], best_t1[0])
                ik_ov, smi_ov = best_t1[1], best_t1[2]
                cur = [c for c in cur if c["key"] != ik_ov]
                cur.insert(0, {"smiles": smi_ov, "key": ik_ov, "formula": smiles_formula(smi_ov), "score": (cur[0]["score"] + 1.0) if cur else 5.0})
            elif best_t2[1] is not None and LIB_MAX[mid] < 0.90:
                n_t2 += 1
                ik_h, smi_h = best_t2[1], best_t2[2]
                if not cur or cur[0]["key"] != ik_h:
                    head = cur[:1]
                    rest = [c for c in cur[1:] if c["key"] != ik_h]
                    sc_h = (head[0]["score"] - 0.05) if head else 2.0
                    cur = head + [{"smiles": smi_h, "key": ik_h, "formula": smiles_formula(smi_h), "score": sc_h}] + rest
            STATE[mid] = cur[:60]

        print(f"[Stage2] External overlay updates: Tier-1(Rank1)={n_t1}, Tier-2(Rank2)={n_t2}")
        atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "02_extlib")
except Exception as st2_exc:
    print(f"[Warn] Stage 2 failed safely: {st2_exc!r}")

# %% [markdown]
# ## Stage 3: Triple Neural Spectrum-Structure Ensemble (`spec_v1` + `x1full` + `scorer-v2`) & Leader-Safe RRF

# %%
try:
    stage3_budget_s = min(9000.0, time_left_s() - 4800.0)  # Leave at least 80 min for Stages 4-8
    if stage3_budget_s > 180.0:
        t3 = time.time()
        # Discover all SpectrumCandidateModel checkpoints + shared features/model module from casmi-spectrum-model-v1
        v1_pt = find_file("casmi-spectrum-model-v1/**/final_model.pt") or find_file("casmi_spectrum_model_v1/final_model.pt")
        x1_pt = find_file("casmi-scorer-x1full/final_model.pt")
        v2_pt = find_file("casmi26-scorer-v2-model/final_model.pt")

        # Locate python module bundle defining features.py and model.py
        bundle_dir = v1_pt.parent if v1_pt and (v1_pt.parent / "features.py").is_file() else None
        if bundle_dir is not None:
            scorer_specs = []
            for label, pt_path, w_s in [("v1", v1_pt, 0.40), ("x1full", x1_pt, 0.35), ("v2", v2_pt, 0.25)]:
                if pt_path is not None and pt_path.is_file():
                    cfg_p = pt_path.parent / "config.json"
                    if not cfg_p.is_file():
                        cfg_p = pt_path.parent / "config_used.json"
                    if not cfg_p.is_file():
                        cfg_p = bundle_dir / "config.json"
                    scorer_specs.append((label, pt_path, cfg_p, w_s))

            if scorer_specs:
                pkg = "_casmi_spec_ens"
                p_mod = types.ModuleType(pkg)
                p_mod.__path__ = [str(bundle_dir)]
                sys.modules[pkg] = p_mod
                for mod_n in ("features", "model"):
                    spec_m = importlib.util.spec_from_file_location(f"{pkg}.{mod_n}", bundle_dir / f"{mod_n}.py")
                    mod_o = importlib.util.module_from_spec(spec_m)
                    sys.modules[spec_m.name] = mod_o
                    spec_m.loader.exec_module(mod_o)
                feat_mod = sys.modules[f"{pkg}.features"]
                cls_mod = sys.modules[f"{pkg}.model"].SpectrumCandidateModel

                loaded_scorers = []
                for label, pt_p, cfg_p, w_s in scorer_specs:
                    cfg = json.loads(cfg_p.read_text())
                    mdl = cls_mod(cfg).to(DEVICE)
                    ck = torch.load(pt_p, map_location=DEVICE, weights_only=True)
                    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
                    mdl.load_state_dict(sd)
                    mdl.eval()
                    loaded_scorers.append((label, mdl, cfg, w_s))
                print(f"[Stage3] Loaded {len(loaded_scorers)} neural spectrum-structure models: {[x[0] for x in loaded_scorers]}")

                fp_bits_dim = loaded_scorers[0][2]["fp_bits"]
                fp_cache: dict[str, np.ndarray] = {}
                test_groups = {mid: grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
                scored_cnt = 0

                with torch.inference_mode():
                    for mi, mid in enumerate(SAMPLE_IDS):
                        if time.time() - t3 > stage3_budget_s or time_left_s() < 4200.0:
                            print(f"[Stage3] Hit wall-clock guard at {mi}/{len(SAMPLE_IDS)}; keeping progress.")
                            break
                        if mi > 0 and mi % 100 == 0:
                            print(f"[Stage3] Scored {mi}/{len(SAMPLE_IDS)} | elapsed={time.time() - t3:.1f}s", flush=True)
                        cands = STATE.get(mid, [])
                        grp = test_groups.get(mid)
                        if len(cands) < 2 or grp is None:
                            continue

                        # Top 35 candidates scored to keep CPU throughput fast
                        top_c = cands[:35]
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

                        fps = []
                        valid_idx = []
                        for ci, c in enumerate(top_c):
                            s = c["smiles"]
                            if s not in fp_cache:
                                try:
                                    fp_cache[s] = feat_mod.structure(s, fp_bits_dim)[-1]
                                except Exception:
                                    fp_cache[s] = None
                            if fp_cache[s] is not None:
                                fps.append(fp_cache[s])
                                valid_idx.append(ci)
                        if len(valid_idx) < 2:
                            continue

                        F_t = torch.tensor(np.stack(fps), device=DEVICE, dtype=torch.float32)
                        x_t = torch.tensor(np.stack([v[0] for v in records]), device=DEVICE)
                        l_t = torch.tensor([v[1] for v in records], device=DEVICE, dtype=torch.long)
                        m_t = torch.tensor(np.stack([v[2] for v in records]), device=DEVICE)
                        a_t = torch.tensor([v[3] for v in records], device=DEVICE, dtype=torch.long)

                        z_ens = np.zeros(len(valid_idx), dtype=np.float64)
                        w_sum = 0.0
                        for _, mdl, cfg, w_s in loaded_scorers:
                            M_t = mdl.encode_molecules(F_t)
                            Z_t, P_t = mdl.encode_spectra(x_t, l_t, m_t, a_t)
                            cos_m = (Z_t @ M_t.T).cpu().numpy()
                            fps_m = (P_t @ F_t.T / cfg["fp_bits"]).cpu().numpy()
                            comb = (cos_m / cfg["temperature"] + cfg["fp_score_weight"] * fps_m).mean(axis=0)
                            sd = float(comb.std())
                            if sd > 1e-8:
                                z_ens += w_s * ((comb - comb.mean()) / sd)
                                w_sum += w_s
                        if w_sum <= 0.0:
                            continue
                        z_ens /= w_sum

                        # Map z_ens ranks back to full top_c & apply Leader-Safe RRF (w_top=0.25 at rank 1, w_mid=0.75 at ranks 2..35)
                        n_rank = np.argsort(-z_ens, kind="stable")
                        neural_rank_of_ci = {}
                        for nr, pos_v in enumerate(n_rank, start=1):
                            neural_rank_of_ci[valid_idx[pos_v]] = nr

                        new_scores = []
                        for ci in range(len(top_c)):
                            b_rank = ci + 1
                            nr = neural_rank_of_ci.get(ci, len(top_c) + 5)
                            w_n = 0.25 if b_rank == 1 else 0.75
                            if LIB_MAX[mid] >= 0.87 and b_rank == 1:
                                w_n = 0.05  # Protect high-confidence spectral library Rank-1
                            rrf_s = 1.0 / (3.0 + b_rank) + w_n / (3.0 + nr)
                            new_scores.append((rrf_s, -b_rank, ci))
                        new_scores.sort(reverse=True)
                        reordered = []
                        for new_r, (sc_rrf, _, ci) in enumerate(new_scores):
                            item = dict(top_c[ci])
                            item["score"] = float(sc_rrf)
                            reordered.append(item)
                        STATE[mid] = reordered + cands[35:]
                        scored_cnt += 1

                print(f"[Stage3] Completed Triple Neural RRF for {scored_cnt}/{len(SAMPLE_IDS)} mols in {time.time() - t3:.1f}s")
                atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "03_triple_neural")
except Exception as st3_exc:
    print(f"[Warn] Stage 3 neural scoring skipped/retained safely: {st3_exc!r}")
    traceback.print_exc()

# %% [markdown]
# ## Stage 4: `N-1c` Within-Test Transductive Congener Molecular Network (`cos >= 0.60`, `lam=0.35`)

# %%
try:
    if time_left_s() > 1500.0 and len(SAMPLE_IDS) > 1:
        t4 = time.time()
        BIN_MIN, BIN_MAX, BIN_STEP = 20.0, 1200.0, 0.5
        N_BINS = int((BIN_MAX - BIN_MIN) / BIN_STEP)
        indptr, indices, data = [0], [], []
        mids_col = test_df["molecule_id"].to_numpy()
        for mzs, ints, pmz in zip(test_df["ms2_mzs"].values, test_df["ms2_normalized_intensities"].values, test_df["precursor_mz"].to_numpy(np.float64)):
            mz = np.asarray(mzs, np.float32).ravel()
            it = np.asarray(ints, np.float32).ravel()
            k = min(mz.size, it.size)
            mz, it = mz[:k], it[:k]
            ok = np.isfinite(mz) & np.isfinite(it) & (mz >= BIN_MIN) & (mz < BIN_MAX) & (mz <= pmz + 2.0) & (it > 0.01)
            if np.any(ok):
                b = np.clip(((mz[ok] - BIN_MIN) / BIN_STEP).astype(np.int32), 0, N_BINS - 1)
                w = np.sqrt(it[ok] / max(1e-9, float(it[ok].max())))
                ub, inv = np.unique(b, return_inverse=True)
                agg = np.zeros(len(ub), dtype=np.float32)
                np.add.at(agg, inv, w)
                nrm = float(np.linalg.norm(agg))
                if nrm > 0.0:
                    indices.extend(ub.tolist())
                    data.extend((agg / nrm).tolist())
            indptr.append(len(indices))
        Q_csr = sparse.csr_matrix((np.asarray(data, np.float32), np.asarray(indices, np.int32), np.asarray(indptr, np.int32)), shape=(len(test_df), N_BINS))

        mol_vecs = []
        for mid in SAMPLE_IDS:
            idxs = np.where(mids_col == mid)[0]
            if len(idxs) == 0:
                mol_vecs.append(np.zeros(N_BINS, dtype=np.float32))
            else:
                v = np.asarray(Q_csr[idxs].mean(axis=0)).ravel().astype(np.float32)
                nrm = float(np.linalg.norm(v))
                mol_vecs.append(v / nrm if nrm > 0.0 else v)
        M_net = sparse.csr_matrix(np.vstack(mol_vecs))
        S_net = (M_net @ M_net.T).toarray()
        np.fill_diagonal(S_net, 0.0)

        # Rank-score map per molecule -> 2-hop propagation preserving Rank-1 when LIB_MAX >= 0.90
        base_maps = {}
        item_lookup = {}
        for mid in SAMPLE_IDS:
            mp = {}
            for rk, c in enumerate(STATE[mid][:30], start=1):
                mp[c["key"]] = 1.0 / (3.0 + rk)
                item_lookup.setdefault((mid, c["key"]), c)
                item_lookup.setdefault(("_global", c["key"]), c)
            base_maps[mid] = mp

        cur_maps = {m: dict(v) for m, v in base_maps.items()}
        for _ in range(2):
            nxt_maps = {}
            for i, mid in enumerate(SAMPLE_IDS):
                nbrs = np.where(S_net[i] >= 0.60)[0]
                if len(nbrs) == 0:
                    nxt_maps[mid] = cur_maps[mid]
                    continue
                ws = S_net[i, nbrs] ** 4
                w_sum = float(ws.sum()) + 1e-8
                agg = defaultdict(float)
                for nb_i, w_v in zip(nbrs, ws):
                    nb_m = SAMPLE_IDS[nb_i]
                    for k14, sc_v in sorted(cur_maps[nb_m].items(), key=lambda kv: kv[1], reverse=True)[:12]:
                        agg[k14] += (float(w_v) / w_sum) * sc_v
                merged = {}
                for k14 in set(cur_maps[mid].keys()) | set(agg.keys()):
                    merged[k14] = 0.65 * cur_maps[mid].get(k14, 0.0) + 0.35 * agg.get(k14, 0.0)
                nxt_maps[mid] = merged
            cur_maps = nxt_maps

        n_net_changed = 0
        for mid in SAMPLE_IDS:
            if not STATE[mid]:
                continue
            lock_r1 = LIB_MAX[mid] >= 0.90
            old_top = STATE[mid][0]["key"]
            cur_keys = {c["key"]: c for c in STATE[mid]}
            scored_items = []
            # Only propagate within existing candidate set + direct high-confidence mass-compatible hits
            qm = TARGET_MASS.get(mid, 0.0)
            for k14, c in cur_keys.items():
                scored_items.append((cur_maps[mid].get(k14, 0.0), c))
            scored_items.sort(key=lambda kv: kv[0], reverse=True)
            re_list = [dict(c, score=float(sc)) for sc, c in scored_items]
            if lock_r1:
                r1 = STATE[mid][0]
                re_list = [r1] + [c for c in re_list if c["key"] != r1["key"]]
            if re_list[0]["key"] != old_top:
                n_net_changed += 1
            STATE[mid] = re_list

        print(f"[Stage4] Congener network updated top-1 on {n_net_changed} mols in {time.time() - t4:.1f}s")
        atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "04_congener_net")
except Exception as st4_exc:
    print(f"[Warn] Stage 4 skipped safely: {st4_exc!r}")

# %% [markdown]
# ## Stage 5: Calibrated Documentation Priors (`NP Knowledge Table` + `PubChem Prior`) & `47.7M VT0` Recall Rescue

# %%
try:
    if time_left_s() > 1200.0:
        t5 = time.time()
        np_ref_log = {}
        np_set = set()
        np_p = find_file("natural_products.parquet")
        if np_p is not None:
            np_df = pd.read_parquet(np_p)
            ik_c = next((c for c in ["scorer_key", "ik14", "inchikey14"] if c in np_df.columns), None)
            smi_c = next((c for c in ["smiles", "normalized_smiles"] if c in np_df.columns), None)
            r_c = next((c for c in ["n_references", "lotus_references"] if c in np_df.columns), None)
            if ik_c and smi_c:
                sub = np_df[[ik_c, smi_c] + ([r_c] if r_c else [])].dropna(subset=[ik_c, smi_c])
                iks = sub[ik_c].astype(str).str[:14].tolist()
                smis = sub[smi_c].astype(str).tolist()
                refs = np.log1p(np.maximum(0.0, sub[r_c].fillna(0.0).to_numpy(np.float64))) if r_c else np.ones(len(sub))
                for k, s, rf in zip(iks, smis, refs):
                    np_set.add(k)
                    if k not in np_ref_log or rf > np_ref_log[k]:
                        np_ref_log[k] = float(rf)
                NP_FALLBACK_SMIS = [s for _, s in sorted(zip(refs, smis), reverse=True)[:40]]

        # Apply calibrated doc prior on Ranks 2-25 (when LIB_MAX < 0.87, Rank 1 locked cleanly!)
        for mid in SAMPLE_IDS:
            cur = STATE[mid]
            if len(cur) < 3 or LIB_MAX[mid] >= 0.87:
                continue
            head = cur[:1]
            tail = cur[1:35]
            rescored = []
            for ri, c in enumerate(tail, start=2):
                is_np = 1.0 if c["key"] in np_set else 0.0
                np_b = np_ref_log.get(c["key"], 0.0)
                sc = 1.0 / (3.0 + ri) + 0.05 * is_np + 0.02 * min(3.0, np_b)
                rescored.append((sc, -ri, c))
            rescored.sort(reverse=True)
            STATE[mid] = head + [c for _, _, c in rescored] + cur[35:]

        # Rescue empty tail slots using mmap casmi26-vt0 (47.7M virtual natural products) exact-mass hits
        vt_mass_p = find_file("vt_mass.npy")
        vt_smi_p = find_file("vt_smiles.npy")
        if vt_mass_p and vt_smi_p:
            try:
                vt_m = np.load(vt_mass_p, mmap_mode="r")
                vt_s = np.load(vt_smi_p, mmap_mode="r")
                n_vt_rescued = 0
                for mid in SAMPLE_IDS:
                    if len(STATE[mid]) >= 25:
                        continue
                    qm = TARGET_MASS.get(mid, 0.0)
                    if qm <= 0:
                        continue
                    tol = max(0.004, qm * 10e-6)
                    lo = int(np.searchsorted(vt_m, qm - tol, side="left"))
                    hi = int(np.searchsorted(vt_m, qm + tol, side="right"))
                    if hi > lo:
                        seen_k = {c["key"] for c in STATE[mid]}
                        added = 0
                        for vi in range(lo, min(hi, lo + 25)):
                            raw_s = vt_s[vi]
                            smi = raw_s.decode("utf-8", errors="ignore") if isinstance(raw_s, (bytes, np.bytes_)) else str(raw_s)
                            ck = canonical_ik14(smi)
                            if ck and ck not in seen_k:
                                seen_k.add(ck)
                                STATE[mid].append({"smiles": smi, "key": ck, "formula": smiles_formula(smi), "score": -10.0 - added})
                                added += 1
                            if len(STATE[mid]) >= 30:
                                break
                        if added > 0:
                            n_vt_rescued += 1
                print(f"[Stage5] VT0 (47.7M virtual NPs) padded tail candidates for {n_vt_rescued} mols")
            except Exception as vt_exc:
                print(f"[Warn] VT0 mmap skipped safely: {vt_exc!r}")

        print(f"[Stage5] Documentation priors & NP/VT0 pass complete in {time.time() - t5:.1f}s")
        atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "05_priors_vt0", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st5_exc:
    print(f"[Warn] Stage 5 skipped safely: {st5_exc!r}")

# %% [markdown]
# ## Stage 6: `FRNet` Fragment Re-Ranking Strictly on Ranks 3–25 (Ranks 1–2 Locked!)

# %%
try:
    fr_budget_s = min(3000.0, time_left_s() - 1800.0)
    fr_pt = find_file("fr_model.pt")
    if fr_budget_s > 180.0 and fr_pt is not None and (fr_pt.parent / "fragfeat.py").is_file():
        t6 = time.time()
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
        fr_model.load_state_dict(fr_state)
        fr_model.eval()
        fragfeat.warmup()
        sys.path.pop(0)
        sys.modules.pop("model", None)

        test_groups = {mid: grp for mid, grp in test_df.groupby("molecule_id", sort=False)}
        n_fr = 0
        for mi, mid in enumerate(SAMPLE_IDS):
            if time.time() - t6 > fr_budget_s or time_left_s() < 1500.0:
                print(f"[Stage6] FRNet budget guard hit at {mi}/{len(SAMPLE_IDS)}.")
                break
            cur = STATE[mid]
            grp = test_groups.get(mid)
            if len(cur) <= 3 or grp is None:
                continue
            sp_list = []
            for r in grp.itertuples(index=False):
                mz = np.asarray(r.ms2_mzs, np.float64).ravel()
                it = np.asarray(r.ms2_normalized_intensities, np.float64).ravel()
                if mz.size >= 2 and it.size >= 2:
                    pol = -1 if ("neg" in str(r.ionization_mode).lower() or str(r.adduct).endswith("-")) else 1
                    sp_list.append(dict(mz=mz, it=it, adduct=str(r.adduct), mode=pol, prec=float(r.precursor_mz)))
            if not sp_list:
                continue
            merged_spec = fragfeat.merge_spectra(sp_list)
            if merged_spec is None or len(merged_spec["mz"]) < 3:
                continue
            qtab = fragfeat.query_table(merged_spec)
            tail = cur[2:25]
            feats, f_idx = [], []
            for ti, c in enumerate(tail):
                f = fragfeat.featurize(merged_spec, qtab, c["smiles"])
                if f is not None:
                    feats.append(f)
                    f_idx.append(ti)
            if len(feats) < 2:
                continue

            node_cats = torch.cat([torch.as_tensor(f["node_cat"], dtype=torch.long) for f in feats]).to(DEVICE)
            node_xs = torch.cat([torch.as_tensor(f["node_x"], dtype=torch.float32) for f in feats]).to(DEVICE)
            edges, e_cats, e_xs, graphs = [], [], [], []
            n_off = 0
            P = max(len(f["peak_x"]) for f in feats)
            peak_x = torch.zeros((len(feats), P, 7), dtype=torch.float32, device=DEVICE)
            peak_mask = torch.zeros((len(feats), P), dtype=torch.bool, device=DEVICE)
            for gi, f in enumerate(feats):
                nn_ = len(f["node_cat"])
                if len(f["edge"]) > 0:
                    edges.append(torch.as_tensor(f["edge"], dtype=torch.long) + n_off)
                    e_cats.append(torch.as_tensor(f["edge_cat"], dtype=torch.long))
                    e_xs.append(torch.as_tensor(f["edge_x"], dtype=torch.float32))
                graphs.append(torch.full((nn_,), gi, dtype=torch.long))
                pk_len = len(f["peak_x"])
                peak_x[gi, :pk_len] = torch.as_tensor(f["peak_x"], dtype=torch.float32)
                peak_mask[gi, :pk_len] = True
                n_off += nn_
            batch_d = {
                "node_cat": node_cats, "node_x": node_xs,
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
            ord_s = {ti: float(-(ti + 3)) for ti in range(len(tail))}
            for pos_i, zv in zip(f_idx, fr_z):
                ord_s[pos_i] += 3.0 * float(zv)
            new_tail = [tail[ti] for ti, _ in sorted(ord_s.items(), key=lambda kv: kv[1], reverse=True)]
            STATE[mid] = cur[:2] + new_tail + cur[25:]
            n_fr += 1

        print(f"[Stage6] FRNet Ranks 3-25 reranked {n_fr} mols in {time.time() - t6:.1f}s")
        atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "06_frnet325", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st6_exc:
    print(f"[Warn] Stage 6 FRNet skipped safely: {st6_exc!r}")

# %% [markdown]
# ## Stage 7: Budgeted CPU Forward Simulators (`GLACIER` + `ICEBERG`) on Same-Formula Ambiguous Groups

# %%
try:
    fwd_budget_s = min(2400.0, time_left_s() - 1200.0)
    fuse_py = find_file("fuse.py")
    gl_fuse_py = find_file("gl_fuse.py")
    if fwd_budget_s > 300.0 and fuse_py is not None and gl_fuse_py is not None:
        t7 = time.time()
        ice_pkg = fuse_py.parent
        gl_pkg = gl_fuse_py.parent
        sys.path.insert(0, str(ice_pkg))
        sys.path.insert(0, str(gl_pkg))
        from fuse import build_ice_input, ice_candidates, run_ice
        from gl_fuse import rerank_multi, run_gl

        # Prioritize molecules with same-formula isomer ambiguity in top 15 and low LIB_MAX
        cands_by_mid = {}
        priority = []
        for mid in SAMPLE_IDS:
            cur = STATE[mid][:25]
            if len(cur) < 2:
                continue
            smis = [c["smiles"] for c in cur]
            forms = [c["formula"] or smiles_formula(c["smiles"]) for c in cur]
            ic = ice_candidates(smis, forms, top_n=20)
            if len(ic) >= 2:
                priority.append((LIB_MAX[mid], -len(ic), mid, ic))
        priority.sort()
        for _, _, mid, ic in priority[:250]:
            cands_by_mid[mid] = ic

        if cands_by_mid:
            items = build_ice_input(test_df, cands_by_mid, covered_only=True)
            items = [it for it in items if it.get("spectra")]
            print(f"[Stage7] Submitting {len(items)} same-formula ambiguous molecules to GLACIER/ICEBERG (device={DEVICE})...")
            wheels_dir = str(ice_pkg / "wheels") if (ice_pkg / "wheels").is_dir() else None
            gl_out = run_gl(str(gl_pkg), items, workdir=str(WORK / "gl_work"), device=DEVICE, budget_s=fwd_budget_s * 0.45, site=str(WORK / "ice_site"), wheels=wheels_dir)
            ice_rem = max(60.0, fwd_budget_s - (time.time() - t7) - 60.0)
            ice_out = run_ice(str(ice_pkg), items, workdir=str(WORK / "ice_work"), device=DEVICE, budget_s=ice_rem * 0.85, site=str(WORK / "ice_site"))

            n_fwd_changed = 0
            if gl_out or ice_out:
                for mid in cands_by_mid:
                    cur = STATE[mid]
                    smis = [c["smiles"] for c in cur]
                    keys = [c["key"] for c in cur]
                    scs = [float(-i) for i in range(len(cur))]
                    forms = [c["formula"] or smiles_formula(c["smiles"]) for c in cur]
                    ord_f = rerank_multi(smis, keys, scs, forms, [ice_out.get(mid, {}), gl_out.get(mid, {})], [0.5, 0.5], top_n=25)
                    new_cur = [cur[i] for i in ord_f]
                    if new_cur and cur and new_cur[0]["key"] != cur[0]["key"]:
                        n_fwd_changed += 1
                    STATE[mid] = new_cur
                print(f"[Stage7] GLACIER+ICEBERG fused {len(cands_by_mid)} mols (top-1 moves={n_fwd_changed}) in {time.time() - t7:.1f}s")
                atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "07_ice_gl", extra_fallback=NP_FALLBACK_SMIS)
except Exception as st7_exc:
    print(f"[Warn] Stage 7 forward simulators skipped safely: {st7_exc!r}")

# %% [markdown]
# ## Stage 8: `UNIQ 1.1` Cross-Extract Rank-1 Uniqueness + Final Canonical `RDKit 2026.03.3` Submission

# %%
try:
    # Resolve identical Rank-1 conflicts across test extracts unless strongly confirmed by experimental overlay
    rank1_claims = defaultdict(list)
    for mid in SAMPLE_IDS:
        cur = STATE[mid]
        if cur:
            r1 = cur[0]
            strength = LIB_MAX[mid] * 10.0 + float(r1.get("score", 0.0))
            rank1_claims[r1["key"]].append((strength, mid))

    n_uniq_resolved = 0
    for _, claimants in rank1_claims.items():
        if len(claimants) > 1:
            claimants.sort(reverse=True)
            for _, loser_mid in claimants[1:]:
                if LIB_MAX[loser_mid] < 0.85 and len(STATE[loser_mid]) > 1:
                    loser_top = STATE[loser_mid].pop(0)
                    STATE[loser_mid].insert(min(3, len(STATE[loser_mid])), loser_top)
                    n_uniq_resolved += 1
    print(f"[Stage8] UNIQ 1.1 resolved {n_uniq_resolved} shared Rank-1 collisions")
except Exception as st8_exc:
    print(f"[Warn] Stage 8 UNIQ skipped safely: {st8_exc!r}")

atomic_write_submission({m: [c["smiles"] for c in cs] for m, cs in STATE.items()}, "final", extra_fallback=NP_FALLBACK_SMIS)
print(f"[DONE] Enveda CASMI 2026 v11 Hardened CPU complete in {elapsed_s():.1f}s")
