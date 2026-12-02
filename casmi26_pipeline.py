# %% [markdown]
# # Enveda CASMI 2026 — v4 Hybrid Retrieval, Multi-Model RRF Fusion & Congener Network
# Works identically on a local NVIDIA RTX 3090 desktop (`CUDA bf16`) and offline Kaggle Notebooks (`enable_internet: false`).
#
# Stages:
# 1. Offline pinned `rdkit==2026.3.3` tautomer-canonical `InChIKey14` deduplication.
# 2. Vectorized `np.searchsorted` exact-mass sweep over `train.parquet` + harmonized `MassBank` (`is_casmi_subset == False`) + `external_reference_spectra/`.
# 3. Auto-detected Neural Ensemble fused via **Reciprocal Rank Fusion (RRF)**:
#    - **Fold-Safe `FPNet` Ensemble** (`casmi26-fold-safe-fpnet` + `casmi26-v3-models` + `mmap` `casmi26-v2-pool/pool_fp.npy`)
#    - **Local `Spec2FPNet`** (`spec2fp_best.pt` trained via `train_spec2fp.py` on RTX 3090)
#    - **`SpectrumCandidateModel`** (`sanpier/casmi-spectrum-model-v1`)
# 4. **NP Knowledge Table (`LOTUS`/`NPAtlas`)** + optional **`PubChem Popularity Prior`** tie-breaking priors.
# 5. Sparse CSR **2-hop Transductive Congener Network** (`cos >= 0.60`, `lambda = 0.35`, `sim^4` kernel).
# 6. **`FRNet` (`casmi26-fr3to25-clean`)** Ranks 3-25 fragment re-ranking + Rank-1 experimental overlay protection + atomic `submission.csv`.

# %%
import glob
import hashlib
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

T0 = time.time()

# 1. Install pinned RDKit 2026.3.3 offline wheel if running in Kaggle offline kernel
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
whls = sorted(glob.glob(f"/kaggle/input/**/rdkit*{py_tag}*.whl", recursive=True))
if not whls:
    whls = sorted(glob.glob("/kaggle/input/**/rdkit*2026*3*3*.whl", recursive=True))
if not whls:
    whls = sorted(glob.glob(f"./wheels/rdkit*{py_tag}*.whl"))
if whls:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whls[0]])
    print(f"Installed offline RDKit wheel: {Path(whls[0]).name}")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from scipy import sparse
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, MACCSkeys
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | PyTorch: {torch.__version__} | RDKit: {__import__('rdkit').__version__}")

# %%
# 2. Dynamic path discovery (Kaggle + RTX 3090 local desktop) & two-mode guard
COMMIT_MODE = os.getenv("CASMI_COMMIT_MODE", "full")  # set "fast" for quick smoke checks; reruns always force full
VISIBLE_TEST_MD5 = "654e030e4173780e945252b4a5adf70b"
SEARCH_ROOTS = ("/kaggle/input", "./data", "./checkpoints", "./datasets", ".")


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


# %%
# 3. Official RDKit 2026.03.3 Tautomer-Canonical InChIKey14 & Chemistry Constants
_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)
_TAUT_ENUM.SetMaxTransforms(256)
_IK14_CACHE: dict[str, str] = {}

ADDUCT_OFFSETS = {
    "[M+H]+": (1.007276, +1),
    "[M+NH4]+": (18.034374, +1),
    "[M-H2O+H]+": (-17.003288, +1),
    "[M+H-H2O]+": (-17.003288, +1),
    "[M-2H2O+H]+": (-35.013853, +1),
    "[M+Na]+": (22.989221, +1),
    "[M+K]+": (38.963158, +1),
    "[M+Li]+": (7.015456, +1),
    "[M]+": (0.0, +1),
    "[M-H]-": (-1.007276, -1),
    "[M-H2O-H]-": (-19.018390, -1),
    "[M+CH2O2-H]-": (44.998201, -1),
    "[M+FA-H]-": (44.998201, -1),
    "[M+HCOO]-": (44.998201, -1),
    "[M+Cl]-": (34.969402, -1),
    "[M+Br]-": (78.918886, -1),
}

BIO_SHIFTS = np.array([
    0.0, 2.01565, 14.01565, 15.99491, 18.01056, 28.03130,
    30.01056, 42.01056, 44.02621, 132.04226, 146.05791, 162.05282, 176.03209,
], dtype=np.float64)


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


def compute_mrr_at_25(preds: dict[str, list[str]], truth_ik14: dict[str, str]) -> float:
    scores = []
    for mid, true_key in truth_ik14.items():
        ranked = preds.get(mid, [])[:25]
        rr = 0.0
        for rank, smi in enumerate(ranked, start=1):
            ik = canonical_ik14(smi)
            if ik and ik == true_key:
                rr = 1.0 / rank
                break
        scores.append(rr)
    return float(np.mean(scores)) if scores else 0.0


def adduct_to_neutral_mass(precursor_mz: float, adduct: str, ppm_shift: float = 0.0) -> tuple[float, int]:
    offset, pol = ADDUCT_OFFSETS.get(str(adduct).strip(), (1.007276, +1))
    m = float(precursor_mz) - offset
    if ppm_shift != 0.0:
        m = m * (1.0 - ppm_shift * 1e-6)
    return m, pol


def infer_neutral_masses_vec(precursor_mz: np.ndarray, adducts: pd.Series, ppm_shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    offs = adducts.astype(str).map(lambda a: ADDUCT_OFFSETS.get(a, (1.007276, +1))[0]).to_numpy(dtype=np.float64)
    pols = adducts.astype(str).map(lambda a: ADDUCT_OFFSETS.get(a, (1.007276, +1))[1]).to_numpy(dtype=np.int8)
    m = precursor_mz.astype(np.float64) - offs
    if ppm_shift != 0.0:
        m = m * (1.0 - ppm_shift * 1e-6)
    return m, pols


# %%
# 4. Spectrum Cleaning, Mass-Weighted Cosine / Entropy Similarity & Sparse CSR
def clean_spectrum(mzs, ints, precursor_mz: float, max_peaks: int = 128, rel_floor: float = 0.005):
    mz = np.asarray(mzs, dtype=np.float32)
    it = np.asarray(ints, dtype=np.float32)
    if mz.size == 0 or it.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    k = min(mz.size, it.size)
    mz, it = mz[:k], it[:k]
    valid = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz <= float(precursor_mz) + 2.0) & (it > 0.0)
    mz, it = mz[valid], it[valid]
    if mz.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mx = float(it.max())
    if mx <= 0.0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    it = it / mx
    keep = it >= rel_floor
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return mz, it

    # Keep top-6 peaks per 50 Da window so low-mass fragments are preserved
    if mz.size > max_peaks:
        bins = (mz // 50.0).astype(np.int32)
        keep_parts = []
        for b in np.unique(bins):
            idx = np.where(bins == b)[0]
            if idx.size > 6:
                idx = idx[np.argsort(it[idx])[-6:]]
            keep_parts.append(idx)
        sel = np.concatenate(keep_parts)
        if sel.size > max_peaks:
            sel = sel[np.argsort(it[sel])[-max_peaks:]]
        mz, it = mz[sel], it[sel]

    order = np.argsort(mz)
    return mz[order], it[order]


def matched_cosine_entropy_nl(mz1, it1, mz2, it2, prec1: float, prec2: float, tol: float = 0.025, mass_weight: bool = True):
    """Returns (cosine, entropy_sim, neutral_loss_sim, matched_count)."""
    if mz1.size == 0 or mz2.size == 0:
        return 0.0, 0.0, 0.0, 0
    w1 = np.sqrt(mz1 * it1) if mass_weight else np.sqrt(it1)
    w2 = np.sqrt(mz2 * it2) if mass_weight else np.sqrt(it2)
    n1, n2 = float(np.linalg.norm(w1)), float(np.linalg.norm(w2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0, 0.0, 0.0, 0

    p1 = it1 / max(1e-12, float(it1.sum()))
    p2 = it2 / max(1e-12, float(it2.sum()))
    h1 = float(-np.sum(p1[p1 > 0] * np.log(p1[p1 > 0])))
    h2 = float(-np.sum(p2[p2 > 0] * np.log(p2[p2 > 0])))

    i = j = matched = 0
    dot = 0.0
    mix_terms = []
    while i < mz1.size and j < mz2.size:
        diff = float(mz1[i] - mz2[j])
        if abs(diff) <= tol:
            dot += float(w1[i] * w2[j])
            matched += 1
            m_ab = 0.5 * (float(p1[i]) + float(p2[j]))
            mix_terms.append(m_ab * math.log(m_ab))
            i += 1
            j += 1
        elif diff < 0.0:
            m_a = 0.5 * float(p1[i])
            mix_terms.append(m_a * math.log(m_a))
            i += 1
        else:
            m_b = 0.5 * float(p2[j])
            mix_terms.append(m_b * math.log(m_b))
            j += 1
    while i < mz1.size:
        m_a = 0.5 * float(p1[i])
        mix_terms.append(m_a * math.log(m_a))
        i += 1
    while j < mz2.size:
        m_b = 0.5 * float(p2[j])
        mix_terms.append(m_b * math.log(m_b))
        j += 1

    cos_sim = dot / (n1 * n2)
    h_mix = -sum(mix_terms)
    ent_sim = max(0.0, 1.0 - (2.0 * h_mix - h1 - h2) / math.log(4.0))

    nl1 = np.sort(float(prec1) - mz1)
    nl2 = np.sort(float(prec2) - mz2)
    i = j = 0
    nl_dot = 0.0
    while i < nl1.size and j < nl2.size:
        d = float(nl1[i] - nl2[j])
        if abs(d) <= tol:
            nl_dot += 1.0
            i += 1
            j += 1
        elif d < 0.0:
            i += 1
        else:
            j += 1
    nl_sim = nl_dot / max(1.0, math.sqrt(nl1.size * nl2.size))
    return float(cos_sim), float(ent_sim), float(nl_sim), int(matched)


BIN_MIN, BIN_MAX, BIN_STEP = 20.0, 1200.0, 0.5
N_BINS = int((BIN_MAX - BIN_MIN) / BIN_STEP)


def build_sparse_csr(mzs_list, ints_list, prec_arr) -> sparse.csr_matrix:
    indptr, indices, data = [0], [], []
    for idx in range(len(mzs_list)):
        mzs = np.asarray(mzs_list[idx], dtype=np.float32)
        ints = np.asarray(ints_list[idx], dtype=np.float32)
        if mzs.size > 0 and ints.size > 0:
            k = min(mzs.size, ints.size)
            mzs, ints = mzs[:k], ints[:k]
            mask = (
                np.isfinite(mzs) & np.isfinite(ints)
                & (mzs >= BIN_MIN) & (mzs < BIN_MAX)
                & (mzs <= float(prec_arr[idx]) + 2.0) & (ints > 0.01)
            )
            if np.any(mask):
                b = np.clip(((mzs[mask] - BIN_MIN) / BIN_STEP).astype(np.int32), 0, N_BINS - 1)
                w = np.sqrt(ints[mask])
                uniq_b, inv = np.unique(b, return_inverse=True)
                agg_w = np.zeros(len(uniq_b), dtype=np.float32)
                np.add.at(agg_w, inv, w)
                nrm = float(np.linalg.norm(agg_w))
                if nrm > 0.0:
                    indices.extend(uniq_b.tolist())
                    data.extend((agg_w / nrm).tolist())
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(mzs_list), N_BINS),
    )


# %%
# 5. Local Spec2FPNet Architecture + Feature Encoder (Trained via train_spec2fp.py on RTX 3090)
N_MZ_BINS = 1000
N_NL_BINS = 1000
SPEC2FP_DIM = 2048 + 167  # Morgan r=2 (2048) + MACCS (167)


def spectrum_to_spec2fp_vec(mz, it, precursor_mz: float, polarity: int) -> np.ndarray:
    vec = np.zeros(N_MZ_BINS + N_NL_BINS + 2, dtype=np.float32)
    if mz.size > 0:
        amp = np.sqrt(it)
        mz_idx = np.clip(mz.astype(np.int32), 0, N_MZ_BINS - 1)
        np.maximum.at(vec[:N_MZ_BINS], mz_idx, amp)
        nl = precursor_mz - mz
        valid_nl = (nl >= 0.0) & (nl < N_NL_BINS)
        if np.any(valid_nl):
            nl_idx = np.clip(nl[valid_nl].astype(np.int32), 0, N_NL_BINS - 1)
            np.maximum.at(vec[N_MZ_BINS:N_MZ_BINS + N_NL_BINS], nl_idx, amp[valid_nl])
    vec[-2] = float(precursor_mz) / 1000.0
    vec[-1] = float(polarity)
    return vec


def smiles_to_fp(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    morgan = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros(SPEC2FP_DIM, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(morgan, arr[:2048])
    DataStructs.ConvertToNumpyArray(maccs, arr[2048:])
    return arr


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class Spec2FPNet(nn.Module):
    def __init__(self, in_dim: int = N_MZ_BINS + N_NL_BINS + 2, hidden: int = 1024, out_dim: int = SPEC2FP_DIM):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(ResBlock(hidden), ResBlock(hidden), ResBlock(hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.head(self.blocks(self.proj(x)))


def fp_tanimoto_scores(pred_probs: np.ndarray, cand_fps: np.ndarray) -> np.ndarray:
    inter = cand_fps @ pred_probs
    denom = cand_fps.sum(axis=1) + pred_probs.sum() - inter + 1e-6
    return inter / denom


# %%
# 6. Auto-Detection of Optional Attached Model Checkpoints (Fold-Safe FPNet, SpecV1, FRNet, Spec2FPNet)
def load_optional_models(device: str = DEVICE) -> dict:
    models: dict = {"spec2fp": None, "fpnet_bank": None, "casmi_mod": None, "spec_scorer": None, "fr_model": None, "fragfeat": None}

    # A) Local / uploaded Spec2FPNet checkpoint
    ckpt = find_file("*spec2fp*best*.pt") or find_file("spec2fp_best.pt")
    if ckpt is not None:
        m = Spec2FPNet().to(device)
        sd = torch.load(ckpt, map_location=device, weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        m.load_state_dict(sd)
        m.eval()
        models["spec2fp"] = m
        print(f"[Model] Loaded Spec2FPNet: {ckpt}")

    # B) Fold-Safe FPNet ensemble (dmitriigluzdov/casmi26-fold-safe-fpnet + ahmedberatozer/casmi26-v3-models)
    fpnet_code_dirs = [p.parent.parent for p in find_files("casmi/fpnet.py")]
    fold_ckpts = sorted([p for p in find_files("fpnet_fold*.pt")])
    if not fold_ckpts:
        fold_ckpts = sorted([p for p in find_files("fpnet_*.pt")])
    if fpnet_code_dirs and fold_ckpts:
        # On CPU, cap at 3 fold models to stay fast while retaining ensemble variance; on CUDA use all 5
        use_ckpts = fold_ckpts if device == "cuda" else fold_ckpts[:3]
        sys.path.insert(0, str(fpnet_code_dirs[0]))
        try:
            from casmi import chem as casmi_chem, fpnet as casmi_fpnet, spectra as casmi_spectra
            bank = casmi_fpnet.ModelBank([str(p) for p in use_ckpts], device=device)
            models["fpnet_bank"] = bank
            models["casmi_mod"] = (casmi_chem, casmi_fpnet, casmi_spectra)
            print(f"[Model] Loaded Fold-Safe FPNet Bank ({len(use_ckpts)}/{len(fold_ckpts)} folds) on {device}")
        except Exception as exc:
            print(f"[Warn] Could not load Fold-Safe FPNet: {exc}")
        finally:
            sys.path.pop(0)

    # C) sanpier/casmi-spectrum-model-v1 (SpectrumCandidateModel)
    spec_pt = find_file("final_model.pt")
    if spec_pt is not None and (spec_pt.parent / "inference.py").is_file():
        sys.path.insert(0, str(spec_pt.parent))
        try:
            from inference import Scorer as SpecScorer
            models["spec_scorer"] = SpecScorer(spec_pt.parent, checkpoint="final_model.pt", device=device)
            print(f"[Model] Loaded SpecScorer: {spec_pt}")
        except Exception as exc:
            print(f"[Warn] Could not load SpecScorer: {exc}")
        finally:
            sys.path.pop(0)
            for mod_name in ["model", "features", "inference"]:
                sys.modules.pop(mod_name, None)

    # D) taeyangg4/casmi26-fr3to25-clean (FRNet Ranks 3-25 fragment re-ranker)
    fr_pt = find_file("fr_model.pt")
    if fr_pt is not None and (fr_pt.parent / "fragfeat.py").is_file():
        sys.path.insert(0, str(fr_pt.parent))
        try:
            import fragfeat
            from model import FRNet
            fr_ckpt = torch.load(fr_pt, map_location=device, weights_only=False)
            fr_args = fr_ckpt.get("args", {}) if isinstance(fr_ckpt, dict) else {}
            if not isinstance(fr_args, dict) and hasattr(fr_args, "__dict__"):
                fr_args = vars(fr_args)
            fr_kwargs = {k: fr_args[k] for k in ("d", "layers", "peak_layers", "no_frag") if isinstance(fr_args, dict) and k in fr_args}
            fr_model = FRNet(**fr_kwargs).to(device)
            fr_state = fr_ckpt.get("state") or fr_ckpt.get("state_dict") or fr_ckpt.get("model") or fr_ckpt if isinstance(fr_ckpt, dict) else fr_ckpt
            if isinstance(fr_state, dict) and "model" in fr_state and isinstance(fr_state["model"], dict):
                fr_state = fr_state["model"]
            fr_model.load_state_dict(fr_state)
            fr_model.eval()
            fragfeat.warmup()
            models["fr_model"] = fr_model
            models["fragfeat"] = fragfeat
            print(f"[Model] Loaded FRNet: {fr_pt} | kwargs={fr_kwargs}")
        except Exception as exc:
            print(f"[Warn] Could not load FRNet: {exc}")
        finally:
            sys.path.pop(0)
            sys.modules.pop("model", None)

    return models


# %%
# 7. Vectorized Candidate Pool + Packed FP & PubChem/NP Priors Loader
def load_unified_candidate_pool() -> dict:
    """Returns sorted exact-mass arrays + optional mmap packed FPs + PubChem/LOTUS priors."""
    np_ref_bonus: dict[str, float] = {}
    np_member_set: set[str] = set()
    np_smiles_map: dict[str, str] = {}
    np_mass_map: dict[str, float] = {}

    np_path = find_file("natural_products.parquet")
    if np_path is not None:
        np_df = pd.read_parquet(np_path)
        smi_c = next((c for c in ["smiles", "normalized_smiles"] if c in np_df.columns), None)
        ik_c = next((c for c in ["scorer_key", "ik14", "inchikey14"] if c in np_df.columns), None)
        m_c = next((c for c in ["mono_mass", "exact_mass"] if c in np_df.columns), None)
        r_c = next((c for c in ["n_references", "lotus_references"] if c in np_df.columns), None)
        if smi_c and ik_c and m_c:
            cols = [smi_c, ik_c, m_c] + ([r_c] if r_c else [])
            sub = np_df[cols].dropna(subset=[smi_c, ik_c, m_c])
            iks = sub[ik_c].astype(str).str[:14].to_numpy()
            smis = sub[smi_c].astype(str).to_numpy()
            ms = sub[m_c].to_numpy(dtype=np.float64)
            refs = np.log1p(np.maximum(0.0, sub[r_c].fillna(0.0).to_numpy(dtype=np.float64))) if r_c else np.ones(len(sub))
            np_member_set.update(iks.tolist())
            for ik, smi, mm, rf in zip(iks, smis, ms, refs):
                if ik not in np_ref_bonus or rf > np_ref_bonus[ik]:
                    np_ref_bonus[ik] = float(rf)
                    np_smiles_map[ik] = smi
                    np_mass_map[ik] = float(mm)
            print(f"[Pool] Loaded LOTUS/NPAtlas table: {len(np_member_set):,} natural products")

    # Prefer casmi26-v2-pool when attached (provides 710k sorted skeletons + packed FP mmap)
    pool_meta_path = find_file("pool_meta.parquet")
    pool_fp_path = find_file("pool_fp.npy")
    pool_fp_mmap = None
    pool_row_idx = None

    frames = []
    if pool_meta_path is not None:
        pm = pd.read_parquet(pool_meta_path)
        smi_c = next((c for c in ["smiles", "normalized_smiles", "canonical_smiles"] if c in pm.columns), None)
        ik_c = next((c for c in ["key", "ik14", "inchikey14", "scorer_key"] if c in pm.columns), None)
        m_c = next((c for c in ["mass", "mono_mass", "exact_mass"] if c in pm.columns), None)
        if smi_c and ik_c and m_c:
            n_raw = len(pm)
            raw_idx = np.arange(n_raw, dtype=np.int32)
            # Load optional PubChem popularity priors aligned to pool rows
            pub_bonus = np.zeros(n_raw, dtype=np.float32)
            for fname, weight in [("pool_lotus_refs.npy", 0.45), ("pool_lpmid.npy", 0.25), ("pool_lmesh.npy", 0.20), ("pool_lpatent.npy", 0.10)]:
                fpath = find_file(fname)
                if fpath is not None:
                    arr = np.load(fpath, mmap_mode="r")
                    if len(arr) == n_raw:
                        pub_bonus += weight * np.log1p(np.maximum(0.0, arr.astype(np.float32)))
                        print(f"[Pool] Aligned {fname} ({len(arr):,} rows)")

            if pool_fp_path is not None:
                fp_arr = np.load(pool_fp_path, mmap_mode="r")
                if len(fp_arr) == n_raw:
                    pool_fp_mmap = fp_arr
                    print(f"[Pool] Memory-mapped pool_fp.npy: shape={fp_arr.shape}")

            sub_pm = pd.DataFrame({
                "ik14": pm[ik_c].astype(str).str[:14].to_numpy(),
                "smiles": pm[smi_c].astype(str).to_numpy(),
                "mono_mass": pm[m_c].to_numpy(dtype=np.float64),
                "raw_idx": raw_idx,
                "pub_bonus": pub_bonus,
            }).dropna(subset=["mono_mass"])
            sub_pm["is_np"] = sub_pm["ik14"].isin(np_member_set).astype(np.float32)
            sub_pm["np_ref"] = [np_ref_bonus.get(k, 0.0) for k in sub_pm["ik14"]]
            frames.append(sub_pm)
            print(f"[Pool] Loaded casmi26-v2-pool: {len(sub_pm):,} rows")

    # Add any NP Knowledge Table structures absent from casmi26-v2-pool
    if np_smiles_map:
        np_extra = pd.DataFrame({
            "ik14": list(np_smiles_map.keys()),
            "smiles": [np_smiles_map[k] for k in np_smiles_map],
            "mono_mass": [np_mass_map[k] for k in np_smiles_map],
            "raw_idx": np.full(len(np_smiles_map), -1, dtype=np.int32),
            "pub_bonus": np.zeros(len(np_smiles_map), dtype=np.float32),
            "is_np": np.ones(len(np_smiles_map), dtype=np.float32),
            "np_ref": [np_ref_bonus[k] for k in np_smiles_map],
        })
        frames.append(np_extra)

    if not frames:
        return {
            "masses": np.empty(0, dtype=np.float64),
            "ik14": np.empty(0, dtype=object),
            "smiles": np.empty(0, dtype=object),
            "raw_idx": np.empty(0, dtype=np.int32),
            "prior": np.empty(0, dtype=np.float32),
            "pool_fp_mmap": None,
            "ik_to_smiles": {},
        }

    pool_df = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("ik14", keep="first")
        .sort_values("mono_mass")
        .reset_index(drop=True)
    )
    prior = (
        0.90 * pool_df["is_np"].to_numpy(dtype=np.float32)
        + 0.45 * pool_df["np_ref"].to_numpy(dtype=np.float32)
        + 0.35 * pool_df["pub_bonus"].to_numpy(dtype=np.float32)
    )
    ik_arr = pool_df["ik14"].to_numpy()
    smi_arr = pool_df["smiles"].to_numpy()
    print(f"[Pool] Unified candidate pool: {len(pool_df):,} unique skeletons")
    return {
        "masses": pool_df["mono_mass"].to_numpy(dtype=np.float64),
        "ik14": ik_arr,
        "smiles": smi_arr,
        "raw_idx": pool_df["raw_idx"].to_numpy(dtype=np.int32),
        "prior": prior,
        "pool_fp_mmap": pool_fp_mmap,
        "ik_to_smiles": dict(zip(ik_arr.tolist(), smi_arr.tolist())),
    }


# %%
# 8. Sparse CSR 2-Hop Transductive Congener Molecular Network (D-L1, lambda = 0.35)
def run_sparse_congener_network(
    mol_ids: list[str],
    q_mols_col: np.ndarray,
    q_csr: sparse.csr_matrix,
    mol_scores: dict[str, dict[str, float]],
    lam: float = 0.35,
    cos_thresh: float = 0.60,
    hops: int = 2,
) -> dict[str, dict[str, float]]:
    n = len(mol_ids)
    if n < 2:
        return mol_scores

    rows = []
    for mid in mol_ids:
        idxs = np.where(q_mols_col == mid)[0]
        if len(idxs) == 0:
            rows.append(np.zeros(N_BINS, dtype=np.float32))
        else:
            vec = np.asarray(q_csr[idxs].mean(axis=0)).ravel().astype(np.float32)
            nrm = float(np.linalg.norm(vec))
            rows.append(vec / nrm if nrm > 0.0 else vec)
    M = sparse.csr_matrix(np.vstack(rows))
    S = (M @ M.T).toarray()
    np.fill_diagonal(S, 0.0)

    neighbors = {}
    for i, mid in enumerate(mol_ids):
        nbrs = np.where(S[i] >= cos_thresh)[0]
        if len(nbrs) > 0:
            neighbors[mid] = [(mol_ids[nb], float(S[i, nb]) ** 4) for nb in nbrs]

    updated = {m: dict(mol_scores.get(m, {})) for m in mol_ids}
    for _ in range(hops):
        nxt = {}
        for mid in mol_ids:
            base = updated[mid]
            nbrs = neighbors.get(mid)
            if not nbrs:
                nxt[mid] = base
                continue
            w_sum = sum(w for _, w in nbrs) + 1e-8
            agg = defaultdict(float)
            for nb_mid, w in nbrs:
                top_items = sorted(updated[nb_mid].items(), key=lambda kv: kv[1], reverse=True)[:15]
                for ik, sc in top_items:
                    agg[ik] += (w / w_sum) * sc
            merged = {}
            for ik in set(base.keys()) | set(agg.keys()):
                merged[ik] = (1.0 - lam) * base.get(ik, 0.0) + lam * agg.get(ik, 0.0)
            nxt[mid] = merged
        updated = nxt
    return updated


def rrf_add(acc: dict[str, float], ranked_iks: list[str], weight: float, k_rrf: float = 12.0):
    for r, ik in enumerate(ranked_iks, start=1):
        acc[ik] += weight / (k_rrf + r)


# %%
# 9. Core Multi-Stage Inference Engine (Shared by CV Evaluator and Kaggle Submission)
def run_pipeline(
    query_df: pd.DataFrame,
    ref_db: dict,
    cand_pool: dict,
    models: dict,
    top_k: int = 25,
    exclude_self_prefix: str = "",
    enable_network: bool = True,
    enable_frnet: bool = True,
    ppm_cal: float = -1.5,
) -> tuple[dict[str, tuple[list[str], list[str]]], dict[str, float]]:
    """Executes Experimental Overlay + Multi-Model RRF Fusion + Congener Network + FRNet."""
    timings = {}
    t_s = time.time()
    q_mols = query_df["molecule_id"].to_numpy()
    mol_ids = list(dict.fromkeys(q_mols.tolist()))

    q_masses, q_pols = infer_neutral_masses_vec(
        query_df["precursor_mz"].to_numpy(dtype=np.float64), query_df["adduct"], ppm_shift=ppm_cal
    )
    q_pmzs = query_df["precursor_mz"].to_numpy(dtype=np.float64)
    q_adducts = query_df["adduct"].astype(str).to_numpy()
    q_modes = query_df["ionization_mode"].astype(str).str.lower().to_numpy() if "ionization_mode" in query_df.columns else np.where(q_pols > 0, "positive", "negative")
    q_ces = query_df["collision_energy_ev"].to_numpy() if "collision_energy_ev" in query_df.columns else np.full(len(query_df), np.nan)
    q_bpi = query_df["base_peak_intensity"].fillna(1e4).to_numpy(dtype=np.float64) if "base_peak_intensity" in query_df.columns else np.full(len(query_df), 1e4)
    q_mzs_raw = query_df["ms2_mzs"].values
    q_ints_raw = query_df["ms2_normalized_intensities"].values

    q_csr = build_sparse_csr(q_mzs_raw, q_ints_raw, q_pmzs)

    # Pre-clean spectra & group by molecule_id
    mol_specs_clean = defaultdict(list)
    mol_spec_v1_dicts = defaultdict(list)
    mol_fr_dicts = defaultdict(list)
    mol_fpnet_groups = defaultdict(list)
    mol_neutral_mass = defaultdict(list)

    for qi in range(len(query_df)):
        mid = q_mols[qi]
        mol_neutral_mass[mid].append(float(q_masses[qi]))
        mz1, it1 = clean_spectrum(q_mzs_raw[qi], q_ints_raw[qi], q_pmzs[qi])
        mol_specs_clean[mid].append((qi, mz1, it1))
        if mz1.size >= 2:
            mol_spec_v1_dicts[mid].append({
                "mzs": mz1,
                "intensities": it1,
                "precursor_mz": float(q_pmzs[qi]),
                "adduct": str(q_adducts[qi]),
                "ionization_mode": str(q_modes[qi]),
                "collision_energy": q_ces[qi],
            })
            pol_i = -1 if (q_pols[qi] < 0 or "neg" in str(q_modes[qi])) else 1
            mol_fr_dicts[mid].append({
                "mz": mz1, "it": it1, "adduct": str(q_adducts[qi]),
                "mode": pol_i, "prec": float(q_pmzs[qi]),
            })
            ce_val = np.nan
            try:
                if np.ndim(q_ces[qi]) > 0:
                    arr = np.asarray(q_ces[qi], dtype=np.float64)
                    arr = arr[np.isfinite(arr)]
                    ce_val = float(arr.mean()) if arr.size else np.nan
                elif q_ces[qi] is not None and np.isfinite(float(q_ces[qi])):
                    ce_val = float(q_ces[qi])
            except Exception:
                ce_val = np.nan
            mol_fpnet_groups[mid].append((mz1, it1, float(q_pmzs[qi]), str(q_adducts[qi]), ce_val, pol_i))

    mol_med_mass = {mid: float(np.median(vs)) for mid, vs in mol_neutral_mass.items()}

    # Stage 1 & 2: Exact Experimental Overlay + Analog CSR Propagation
    ref_masses = ref_db["masses"]
    ref_k14 = ref_db["ik14"]
    ref_smiles = ref_db["smiles"]
    ref_pmz = ref_db["pmz"]
    ref_pols = ref_db["pols"]
    ref_adducts = ref_db["adducts"]
    ref_mzs = ref_db["mzs"]
    ref_ints = ref_db["ints"]

    analog_csr = ref_db["analog_csr"]
    analog_masses = ref_db["analog_masses"]
    analog_k14 = ref_db["analog_k14"]
    analog_smiles = ref_db["analog_smiles"]
    analog_pols = ref_db["analog_pols"]

    ik_to_smiles = dict(cand_pool["ik_to_smiles"])
    ik_to_smiles.update(ref_db["ik_to_smiles"])

    mol_lib_scores = defaultdict(lambda: defaultdict(float))
    mol_overlay_leader: dict[str, tuple[str, float]] = {}

    batch = 128
    for start in range(0, len(query_df), batch):
        end = min(start + batch, len(query_df))
        sim_block = (q_csr[start:end] @ analog_csr).toarray() if analog_csr is not None else None

        for offset in range(end - start):
            qi = start + offset
            mid = q_mols[qi]
            excl_k = mid[len(exclude_self_prefix):] if (exclude_self_prefix and str(mid).startswith(exclude_self_prefix)) else ""
            qm = float(q_masses[qi])
            q_prec = float(q_pmzs[qi])
            q_pol = int(q_pols[qi])
            q_add = str(q_adducts[qi])
            spec_weight = min(1.8, max(0.6, math.log1p(q_bpi[qi]) / 12.0))
            mz1, it1 = clean_spectrum(q_mzs_raw[qi], q_ints_raw[qi], q_prec)

            if len(ref_masses) > 0 and mz1.size >= 4:
                tol_da = max(0.005, qm * 15e-6)
                overlay_tol = 0.002 + qm * 10e-6
                lo = int(np.searchsorted(ref_masses, qm - tol_da, side="left"))
                hi = int(np.searchsorted(ref_masses, qm + tol_da, side="right"))
                if hi > lo:
                    step = max(1, (hi - lo) // 300)
                    for ri in range(lo, hi, step):
                        k14 = ref_k14[ri]
                        if excl_k and k14 == excl_k:
                            continue
                        if k14 not in ik_to_smiles:
                            ik_to_smiles[k14] = ref_smiles[ri]
                        mz2, it2 = clean_spectrum(ref_mzs[ri], ref_ints[ri], float(ref_pmz[ri]))
                        cos_s, ent_s, nl_s, n_match = matched_cosine_entropy_nl(mz1, it1, mz2, it2, q_prec, float(ref_pmz[ri]))
                        if n_match < 3:
                            continue
                        pol_same = (int(ref_pols[ri]) == q_pol)
                        adduct_w = 1.05 if (pol_same and str(ref_adducts[ri]) == q_add) else (0.95 if pol_same else 0.80)
                        dm = abs(float(ref_masses[ri]) - qm)
                        ppm_pen = math.exp(-0.5 * (dm / max(tol_da, 1e-6)) ** 2)
                        sc = spec_weight * adduct_w * (0.45 * cos_s + 0.40 * ent_s + 0.15 * nl_s) * (0.85 + 0.15 * ppm_pen)
                        if sc > 0.02:
                            prev = mol_lib_scores[mid][k14]
                            mol_lib_scores[mid][k14] = max(prev, sc) + 0.20 * min(prev, sc)
                        if pol_same and dm <= overlay_tol and cos_s >= 0.80 and n_match >= 4:
                            cur = mol_overlay_leader.get(mid, ("", 0.0))[1]
                            if cos_s > cur:
                                mol_overlay_leader[mid] = (k14, cos_s)

            if sim_block is not None:
                row_sims = sim_block[offset]
                top_idx = np.argpartition(row_sims, -min(40, len(row_sims)))[-40:]
                for ap in top_idx:
                    sv = float(row_sims[ap])
                    if sv < 0.22:
                        continue
                    dm = abs(qm - float(analog_masses[ap]))
                    if dm > 150.0:
                        continue
                    k14 = analog_k14[ap]
                    if excl_k and k14 == excl_k:
                        continue
                    if k14 not in ik_to_smiles:
                        ik_to_smiles[k14] = analog_smiles[ap]
                    shift_w = 0.50 if np.min(np.abs(BIO_SHIFTS - dm)) < 0.05 else 0.25
                    pol_w = 1.05 if int(analog_pols[ap]) == q_pol else 0.85
                    mol_lib_scores[mid][k14] += 0.20 * spec_weight * shift_w * pol_w * (sv ** 2.5)

    timings["stage1_2_lib_s"] = round(time.time() - t_s, 2)

    # Stage 3: Vectorized Pool Retrieval + Multi-Model RRF Fusion (FPNet + Spec2FP + SpecScorer + Prior)
    t_n = time.time()
    pool_masses = cand_pool["masses"]
    pool_ik14 = cand_pool["ik14"]
    pool_raw_idx = cand_pool["raw_idx"]
    pool_prior = cand_pool["prior"]
    pool_fp_mmap = cand_pool["pool_fp_mmap"]

    fpnet_bank = models.get("fpnet_bank")
    casmi_mod = models.get("casmi_mod")
    spec2fp = models.get("spec2fp")
    spec_scorer = models.get("spec_scorer")

    # Batch-predict Fold-Safe FPNet logits per molecule (polarity-merged views)
    fpnet_mol_logits: dict[str, np.ndarray] = {}
    if fpnet_bank is not None and casmi_mod is not None:
        casmi_chem, casmi_fpnet, casmi_spectra = casmi_mod
        items_all, item_mids = [], []
        for mid in mol_ids:
            grp = mol_fpnet_groups.get(mid, [])
            if not grp:
                continue
            for pol_target in (+1, -1):
                sub = [g for g in grp if g[5] == pol_target]
                if not sub:
                    continue
                if len(sub) == 1:
                    mz_m, it_m = sub[0][0], sub[0][1]
                else:
                    mz_m, it_m = casmi_spectra.merge_spectra([(g[0], g[1]) for g in sub])
                pm, pi = casmi_fpnet.prep_peaks(mz_m, it_m, sub[0][2])
                ces = [g[4] for g in sub if np.isfinite(g[4])]
                ce_v = float(np.mean(ces)) if ces else 0.0
                items_all.append(dict(
                    mz=pm, it=pi, prec=sub[0][2],
                    adduct_ix=casmi_chem.adduct_index(sub[0][3]),
                    ce=ce_v, ce_known=1.0 if ces else 0.0,
                    n_merged=min(len(sub), 8), mode=float(pol_target),
                ))
                item_mids.append(mid)
        if items_all:
            z_all = fpnet_bank.logits(items_all, bs=64)
            z_acc = defaultdict(list)
            for mid, z_vec in zip(item_mids, z_all):
                z_acc[mid].append(z_vec)
            fpnet_mol_logits = {m: np.mean(vs, axis=0) for m, vs in z_acc.items()}

    mol_fused_scores: dict[str, dict[str, float]] = {}
    for mi, mid in enumerate(mol_ids):
        if mi > 0 and mi % 100 == 0:
            print(f"  Neural RRF {mi}/{len(mol_ids)} | elapsed={time.time() - t_n:.1f}s")
        rrf = defaultdict(float)

        # Experimental library ranking into RRF
        lib_ranked = [k for k, _ in sorted(mol_lib_scores[mid].items(), key=lambda kv: kv[1], reverse=True)[:50]]
        if lib_ranked:
            rrf_add(rrf, lib_ranked, weight=1.15, k_rrf=10.0)
            for k in lib_ranked[:20]:
                rrf[k] += 0.25 * min(1.5, mol_lib_scores[mid][k])

        qm = mol_med_mass.get(mid, 0.0)
        if qm > 0.0 and len(pool_masses) > 0:
            tol = max(0.005, qm * 10e-6)
            lo = int(np.searchsorted(pool_masses, qm - tol, side="left"))
            hi = int(np.searchsorted(pool_masses, qm + tol, side="right"))
            if hi > lo:
                sl = slice(lo, hi)
                c_iks = pool_ik14[sl]
                c_raw = pool_raw_idx[sl]
                c_pri = pool_prior[sl]
                c_ppm = np.abs(pool_masses[sl] - qm) / max(tol, 1e-6)
                c_pri_adj = c_pri - 0.12 * c_ppm

                # Prior ranking into RRF
                pri_order = np.argsort(-c_pri_adj)[:80]
                rrf_add(rrf, c_iks[pri_order].tolist(), weight=0.45, k_rrf=18.0)

                # Fold-Safe FPNet vectorized dot-product scoring via packed pool_fp.npy
                fp_scores = None
                if mid in fpnet_mol_logits and pool_fp_mmap is not None and casmi_mod is not None:
                    valid_fp = c_raw >= 0
                    if np.any(valid_fp):
                        _, casmi_fpnet, _ = casmi_mod
                        packed = torch.as_tensor(np.array(pool_fp_mmap[c_raw[valid_fp]]), device=DEVICE)
                        unpacked = casmi_fpnet.unpack_gpu(packed, fpnet_bank.nbits)
                        z_t = torch.as_tensor(fpnet_mol_logits[mid], dtype=torch.float32, device=DEVICE)
                        sc_v = (unpacked @ z_t).detach().cpu().numpy()
                        fp_scores = np.full(len(c_iks), -1e9, dtype=np.float32)
                        fp_scores[valid_fp] = sc_v + 0.35 * c_pri_adj[valid_fp]
                        fp_order = np.argsort(-fp_scores)[:100]
                        rrf_add(rrf, c_iks[fp_order].tolist(), weight=1.60, k_rrf=8.0)

                # Local Spec2FPNet scoring when spec2fp_best.pt is available
                if spec2fp is not None and mol_fpnet_groups.get(mid):
                    feats = [
                        spectrum_to_spec2fp_vec(g[0], g[1], g[2], g[5])
                        for g in mol_fpnet_groups[mid]
                    ]
                    with torch.inference_mode():
                        xb = torch.as_tensor(np.stack(feats), dtype=torch.float32, device=DEVICE)
                        pred_fp = torch.sigmoid(spec2fp(xb)).mean(dim=0).cpu().numpy()
                    # Cap SMILES->FP conversion to top 120 candidates by FPNet/prior
                    sub_sel = np.argsort(-fp_scores)[:120] if fp_scores is not None else np.argsort(-c_pri_adj)[:120]
                    cand_fps, sub_iks = [], []
                    for idx_c in sub_sel:
                        ik_c = str(c_iks[idx_c])
                        smi_c = ik_to_smiles.get(ik_c)
                        fp_c = smiles_to_fp(smi_c) if smi_c else None
                        if fp_c is not None:
                            cand_fps.append(fp_c)
                            sub_iks.append(ik_c)
                    if cand_fps:
                        tani = fp_tanimoto_scores(pred_fp, np.stack(cand_fps))
                        s2_order = [sub_iks[idx_s] for idx_s in np.argsort(-tani)]
                        rrf_add(rrf, s2_order[:80], weight=0.90, k_rrf=12.0)

                # SpectrumCandidateModel scoring (bounded on CPU, full pool on CUDA RTX 3090)
                if spec_scorer is not None and mol_spec_v1_dicts.get(mid):
                    cap = 220 if DEVICE == "cuda" else (80 if fp_scores is not None else 160)
                    if fp_scores is not None:
                        sel_v1 = np.argsort(-(fp_scores + 0.25 * c_pri_adj))[:cap]
                    else:
                        sel_v1 = np.argsort(-c_pri_adj)[:cap]
                    v1_iks = [str(c_iks[idx_c]) for idx_c in sel_v1 if str(c_iks[idx_c]) in ik_to_smiles]
                    v1_smis = [ik_to_smiles[k] for k in v1_iks]
                    if v1_smis:
                        ns = spec_scorer.score_candidates(mol_spec_v1_dicts[mid], v1_smis)
                        ok = np.isfinite(ns)
                        if np.any(ok):
                            ok_iks = [k for k, f in zip(v1_iks, ok) if f]
                            ok_sc = ns[ok]
                            v1_order = [ok_iks[idx_s] for idx_s in np.argsort(-ok_sc)]
                            rrf_add(rrf, v1_order[:80], weight=1.10, k_rrf=10.0)

        mol_fused_scores[mid] = rrf

    timings["stage3_neural_s"] = round(time.time() - t_n, 2)

    # Stage 4: Sparse CSR 2-Hop Transductive Congener Network
    if enable_network:
        mol_fused_scores = run_sparse_congener_network(
            mol_ids, q_mols, q_csr, mol_fused_scores, lam=0.35, cos_thresh=0.60, hops=2
        )

    # Stage 5: Canonical Dedup + Overlay Rank-1 Lock + FRNet (Ranks 3-25) + Global UNIQ
    t_fr = time.time()
    fr_model = models.get("fr_model")
    fragfeat = models.get("fragfeat")

    ranked_lists: dict[str, list[str]] = {}
    for mid in mol_ids:
        ranked = sorted(mol_fused_scores.get(mid, {}).items(), key=lambda kv: kv[1], reverse=True)
        chosen, seen_ck = [], set()
        for k, _ in ranked:
            smi = ik_to_smiles.get(k)
            if not smi:
                continue
            ck = canonical_ik14(smi) or k
            if ck not in seen_ck:
                seen_ck.add(ck)
                chosen.append(k)
            if len(chosen) >= 35:
                break

        if mid in mol_overlay_leader:
            ov_k14, _ = mol_overlay_leader[mid]
            if ov_k14 in ik_to_smiles:
                if ov_k14 in chosen:
                    chosen.remove(ov_k14)
                chosen.insert(0, ov_k14)

        if enable_frnet and fr_model is not None and fragfeat is not None and len(chosen) > 3 and mol_fr_dicts.get(mid):
            merged_spec = fragfeat.merge_spectra(mol_fr_dicts[mid])
            if merged_spec is not None and len(merged_spec["mz"]) >= 3:
                qtab = fragfeat.query_table(merged_spec)
                tail = chosen[2:25]
                feats, feat_idx = [], []
                for ti, tk in enumerate(tail):
                    f = fragfeat.featurize(merged_spec, qtab, ik_to_smiles[tk])
                    if f is not None:
                        feats.append(f)
                        feat_idx.append(ti)
                if len(feats) >= 2:
                    node_cats = torch.cat([torch.as_tensor(f["node_cat"], dtype=torch.long) for f in feats]).to(DEVICE)
                    node_xs = torch.cat([torch.as_tensor(f["node_x"], dtype=torch.float32) for f in feats]).to(DEVICE)
                    edges, edge_cats, edge_xs, graphs = [], [], [], []
                    n_off = 0
                    P = max(len(f["peak_x"]) for f in feats)
                    peak_x = torch.zeros((len(feats), P, 7), dtype=torch.float32, device=DEVICE)
                    peak_mask = torch.zeros((len(feats), P), dtype=torch.bool, device=DEVICE)
                    for gi, f in enumerate(feats):
                        nn_ = len(f["node_cat"])
                        if len(f["edge"]) > 0:
                            edges.append(torch.as_tensor(f["edge"], dtype=torch.long) + n_off)
                            edge_cats.append(torch.as_tensor(f["edge_cat"], dtype=torch.long))
                            edge_xs.append(torch.as_tensor(f["edge_x"], dtype=torch.float32))
                        graphs.append(torch.full((nn_,), gi, dtype=torch.long))
                        pk_len = len(f["peak_x"])
                        peak_x[gi, :pk_len] = torch.as_tensor(f["peak_x"], dtype=torch.float32)
                        peak_mask[gi, :pk_len] = True
                        n_off += nn_
                    batch_d = {
                        "node_cat": node_cats,
                        "node_x": node_xs,
                        "edge": torch.cat(edges).to(DEVICE) if edges else torch.zeros((0, 2), dtype=torch.long, device=DEVICE),
                        "edge_cat": torch.cat(edge_cats).to(DEVICE) if edge_cats else torch.zeros((0, 3), dtype=torch.long, device=DEVICE),
                        "edge_x": torch.cat(edge_xs).to(DEVICE) if edge_xs else torch.zeros((0, 4), dtype=torch.float32, device=DEVICE),
                        "peak_x": peak_x,
                        "peak_mask": peak_mask,
                        "glob_x": torch.as_tensor(np.stack([f["glob_x"] for f in feats]), dtype=torch.float32, device=DEVICE),
                        "graph": torch.cat(graphs).to(DEVICE),
                        "n_graphs": len(feats),
                    }
                    with torch.inference_mode():
                        fr_raw = fr_model(batch_d).cpu().numpy()
                    fr_z = (fr_raw - fr_raw.mean()) / max(1e-6, float(fr_raw.std()))
                    order_scores = {tk: float(-(ti + 3)) for ti, tk in enumerate(tail)}
                    for pos_i, z_v in zip(feat_idx, fr_z):
                        order_scores[tail[pos_i]] += 1.0 * float(z_v)
                    tail = [tk for tk, _ in sorted(order_scores.items(), key=lambda kv: kv[1], reverse=True)]
                    chosen = chosen[:2] + tail + chosen[25:]

        ranked_lists[mid] = chosen

    # Global Rank-1 conflict resolution across test molecules
    rank1_claims = defaultdict(list)
    for mid, k_list in ranked_lists.items():
        if k_list:
            top_k14 = k_list[0]
            rank1_claims[top_k14].append((mol_fused_scores.get(mid, {}).get(top_k14, 0.0), mid))
    for _, claimants in rank1_claims.items():
        if len(claimants) > 1:
            claimants.sort(reverse=True)
            for _, loser_mid in claimants[1:]:
                if len(ranked_lists[loser_mid]) > 1:
                    ranked_lists[loser_mid].pop(0)

    fallback_k14 = ref_db.get("fallback_k14", [])
    final_out = {}
    for mid in mol_ids:
        seen_ck, out_smis, out_keys = set(), [], []
        for k in ranked_lists.get(mid, []) + fallback_k14:
            smi = ik_to_smiles.get(k)
            if not smi:
                continue
            ck = canonical_ik14(smi) or k
            if ck and ck not in seen_ck:
                seen_ck.add(ck)
                out_keys.append(ck)
                out_smis.append(smi)
            if len(out_smis) >= top_k:
                break
        if not out_smis:
            out_smis, out_keys = ["CCO"], ["LFQSCWFLJHTTHZ"]
        final_out[mid] = (out_smis, out_keys)

    timings["stage5_frnet_s"] = round(time.time() - t_fr, 2)
    return final_out, timings


# %%
# 10. Reference Library Builder (Vectorized Mass Filtering + MassBank Harmonized)
def build_reference_library(
    train_df: pd.DataFrame,
    include_massbank: bool = True,
    max_analog_rows: int = 450_000,
) -> dict:
    train_cols = [
        "normalized_smiles", "inchikey14", "adduct",
        "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "ingest_lib",
    ]
    parts = [train_df[train_cols].copy()]

    if include_massbank:
        mb_path = find_file("spectra.parquet")
        if mb_path is not None:
            mb = pd.read_parquet(mb_path)
            if {"smiles", "precursor_mz", "adduct", "mzs", "intensities"}.issubset(mb.columns):
                if "is_casmi_subset" in mb.columns:
                    mb = mb[~mb["is_casmi_subset"].fillna(False)].copy()
                mb["normalized_smiles"] = mb["smiles"].astype(str)
                mb["inchikey14"] = mb["inchikey"].astype(str).str[:14] if "inchikey" in mb.columns else ""
                mb["ionization_mode"] = mb["ion_mode"].astype(str).str.lower() if "ion_mode" in mb.columns else "positive"
                mb["ms2_mzs"] = mb["mzs"]
                mb["ms2_normalized_intensities"] = [
                    (np.asarray(it, dtype=np.float32) / max(1e-9, float(np.max(it)))) if len(it) else np.empty(0, dtype=np.float32)
                    for it in mb["intensities"].values
                ]
                mb["ingest_lib"] = "massbank_harmonized"
                mb = mb[mb["inchikey14"].str.len() == 14]
                parts.append(mb[train_cols])
                print(f"[RefLib] Merged MassBank harmonized: +{len(mb):,} spectra")

    ref_df = pd.concat(parts, ignore_index=True)
    ref_df = ref_df[ref_df["adduct"].isin(ADDUCT_OFFSETS)].reset_index(drop=True)
    ref_df["ionization_mode"] = ref_df["ionization_mode"].astype(str).str.lower()
    masses, pols = infer_neutral_masses_vec(ref_df["precursor_mz"].to_numpy(dtype=np.float64), ref_df["adduct"], ppm_shift=0.0)
    ref_df["neutral_mass"] = masses
    ref_df["pol"] = pols
    ref_df = ref_df.sort_values("neutral_mass").reset_index(drop=True)

    np_libs = {"enveda-np-examples", "enveda-180", "riken", "gnps", "massbank", "mona", "pluskal_ms2", "spectraverse", "massbank_harmonized"}
    analog_idx = np.where(ref_df["ingest_lib"].isin(np_libs))[0]
    if len(analog_idx) > max_analog_rows:
        rng = np.random.default_rng(42)
        analog_idx = np.sort(rng.choice(analog_idx, size=max_analog_rows, replace=False))

    a_sub = ref_df.iloc[analog_idx]
    analog_csr = build_sparse_csr(a_sub["ms2_mzs"].values, a_sub["ms2_normalized_intensities"].values, a_sub["precursor_mz"].values).T.tocsc() if len(a_sub) else None
    fallback_k14 = list(pd.Series(a_sub["inchikey14"].values).value_counts().head(40).index)

    ik_arr = ref_df["inchikey14"].to_numpy()
    smi_arr = ref_df["normalized_smiles"].to_numpy()
    print(f"[RefLib] Total sorted reference spectra: {len(ref_df):,} | Sparse analog cols: {len(a_sub):,}")
    return {
        "masses": ref_df["neutral_mass"].to_numpy(dtype=np.float64),
        "ik14": ik_arr,
        "smiles": smi_arr,
        "pmz": ref_df["precursor_mz"].to_numpy(dtype=np.float64),
        "pols": ref_df["pol"].to_numpy(dtype=np.int8),
        "adducts": ref_df["adduct"].to_numpy(),
        "mzs": ref_df["ms2_mzs"].values,
        "ints": ref_df["ms2_normalized_intensities"].values,
        "analog_csr": analog_csr,
        "analog_masses": a_sub["neutral_mass"].to_numpy(dtype=np.float64),
        "analog_k14": a_sub["inchikey14"].to_numpy(),
        "analog_smiles": a_sub["normalized_smiles"].to_numpy(),
        "analog_pols": a_sub["pol"].to_numpy(dtype=np.int8),
        "fallback_k14": fallback_k14,
        "ik_to_smiles": dict(zip(ik_arr.tolist(), smi_arr.tolist())),
    }


# %%
# 11. Main Entrypoint & Atomic submission.csv Writer
def main():
    test_path = find_file("test.parquet")
    train_path = find_file("train.parquet")
    sample_sub_path = find_file("sample_submission.csv")
    assert test_path and train_path and sample_sub_path, "Attach Enveda CASMI 2026 competition data!"

    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./working")
    work_dir.mkdir(parents=True, exist_ok=True)
    sub_path = work_dir / "submission.csv"

    spec_ids = pd.read_parquet(test_path, columns=["spectrum_id"])["spectrum_id"].astype(str)
    test_sig = hashlib.md5(",".join(sorted(spec_ids)).encode()).hexdigest()
    is_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or (test_sig != VISIBLE_TEST_MD5)
    run_full = is_rerun or (COMMIT_MODE != "fast")
    print(f"IS_RERUN={is_rerun} | RUN_FULL={run_full} | TEST_SIG={test_sig}")

    test_df = pd.read_parquet(test_path)
    sample_sub = pd.read_csv(sample_sub_path, dtype=str)
    req_cols = {"molecule_id", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"}
    assert req_cols.issubset(test_df.columns), f"Missing test columns: {req_cols - set(test_df.columns)}"

    train_cols = [
        "normalized_smiles", "inchikey14", "adduct",
        "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "ingest_lib",
    ]
    if run_full:
        train_df = pd.read_parquet(train_path, columns=train_cols)
    else:
        pf = pq.ParquetFile(train_path)
        batches = [b.to_pandas() for i, b in enumerate(pf.iter_batches(batch_size=50_000, columns=train_cols)) if i < 2]
        train_df = pd.concat(batches, ignore_index=True)

    models = load_optional_models(DEVICE)
    cand_pool = load_unified_candidate_pool()
    ref_db = build_reference_library(train_df, include_massbank=run_full)

    # Quick S2 identity-disjoint sanity check on 30 unseen NP molecules (excludes exact identity during lookup)
    np_ex = train_df[train_df["ingest_lib"].isin(["enveda-np-examples", "enveda-180"])]
    if len(np_ex) > 0:
        val_mols = np_ex["inchikey14"].drop_duplicates().head(30).tolist()
        val_df = np_ex[np_ex["inchikey14"].isin(val_mols)].copy()
        val_df["molecule_id"] = "val_" + val_df["inchikey14"]
        val_df["base_peak_intensity"] = 1e5
        val_df["collision_energy_ev"] = [[20.0, 40.0]] * len(val_df)
        val_res, val_timings = run_pipeline(
            val_df, ref_db, cand_pool, models,
            top_k=25, exclude_self_prefix="val_",
            enable_network=True, enable_frnet=True, ppm_cal=0.0,
        )
        mrrs = []
        for mid, (_, pred_k14s) in val_res.items():
            true_k = canonical_ik14(val_df.loc[val_df["molecule_id"] == mid, "normalized_smiles"].iloc[0]) or mid.replace("val_", "")
            rr = 0.0
            for r, pk in enumerate(pred_k14s, start=1):
                if pk == true_k:
                    rr = 1.0 / r
                    break
            mrrs.append(rr)
        print(f"[S2 Sanity (30 unseen-spectrum mols)] MRR@25={np.mean(mrrs):.4f} | timings={val_timings}")

    print(f"Scoring test.parquet ({len(test_df)} spectra, {test_df['molecule_id'].nunique()} molecules)...")
    test_res, test_timings = run_pipeline(
        test_df, ref_db, cand_pool, models,
        top_k=25, exclude_self_prefix="",
        enable_network=True, enable_frnet=True, ppm_cal=-1.5,
    )
    print("Test pipeline timings (s):", test_timings)

    rows = []
    for mid in sample_sub["molecule_id"].tolist():
        smis = test_res.get(mid, (["CCO"], []))[0][:25]
        rows.append({"molecule_id": mid, "smiles": ";".join(smis)})
    sub = pd.DataFrame(rows)

    # Hard submission assertions + atomic rename
    assert list(sub.columns) == ["molecule_id", "smiles"]
    assert len(sub) == len(sample_sub)
    assert (sub["molecule_id"].values == sample_sub["molecule_id"].values).all()
    assert sub["smiles"].notna().all() and (sub["smiles"].str.len() > 0).all()
    assert sub["smiles"].str.split(";").map(len).max() <= 25

    tmp_path = work_dir / "submission.tmp.csv"
    sub.to_csv(tmp_path, index=False)
    os.replace(tmp_path, sub_path)
    print(f"Saved verified atomic submission to {sub_path} | rows={len(sub)} | total elapsed={time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
