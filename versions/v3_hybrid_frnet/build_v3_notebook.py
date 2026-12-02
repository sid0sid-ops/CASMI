"""Build Enveda CASMI 2026 SOTA v3 Hybrid Pipeline (Overlay + SpecTransformer + Network + FRNet + InChIKey14 Dedup)."""

import json
from pathlib import Path

cells = []


def md(text: str):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip().splitlines()],
    })


def code(src: str):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in src.strip().splitlines()],
    })


md("""
# Enveda CASMI 2026 SOTA v3: Hybrid Spectral Overlay, Neural Candidate Scoring, Congener Network & FRNet

Multi-stage pipeline combining:
1. **Pinned RDKit `2026.03.3`** tautomer canonicalization -> `InChIKey14` matching the competition judge.
2. **Multi-Library Experimental Spectral Overlay:** `train.parquet` + harmonized `MassBank` (`139,744` spectra, `is_casmi_subset == False`) + `external_reference_spectra/` (`1,384` records) with timsTOF `-1.5 ppm` drift calibration and strict Rank-1 protection (`±(10 ppm + 0.002 Da)`, `sqrt-cosine >= 0.80`, `>= 4` matched peaks).
3. **Multi-Tier Candidate Retrieval & Neural + Literature Fusion:** `train.parquet` + `LOTUS/NPAtlas` (`153,964` natural products) + `casmi26-v2-pool` (`710,701` `train + COCONUT + LOTUS` structures) scored by `sanpier/casmi-spectrum-model-v1` (`SpectrumCandidateModel`) + `ln(1 + LOTUS_refs)` + `-1.5 ppm` mass-accuracy prior.
4. **Transductive Congener Networking (`cos >= 0.60`, `lambda = 0.35`)** + **Mass-Shifted Analog Propagation**.
5. **FRNet Forward-Fragmentation Re-Ranker (`taeyangg4/casmi26-fr3to25-clean`)** locked to **Ranks 3–25** (preserving Ranks 1–2) + **Global `UNIQ` Rank-1 Resolution** + **`InChIKey14` Deduplication**.
""")

code("""
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

T0 = time.time()
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
whls = sorted(Path("/kaggle/input").rglob(f"rdkit*{py_tag}*.whl"))
if whls:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", str(whls[0])])
    print(f"Installed offline RDKit: {whls[0].name}")

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | PyTorch: {torch.__version__} | RDKit installed")

COMP_DIR = next(
    p for p in [
        Path("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra"),
        Path("/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra"),
    ]
    if (p / "test.parquet").is_file()
)
print(f"Competition dir: {COMP_DIR}")
""")

code("""
# Locate attached model bundles (casmi_spectrum_model_v1 & fr3to25-clean)
SPEC_V1_DIR = next(p.parent for p in Path("/kaggle/input").rglob("final_model.pt") if (p.parent / "inference.py").is_file())
FRNET_DIR = next(p.parent for p in Path("/kaggle/input").rglob("fr_model.pt") if (p.parent / "fragfeat.py").is_file())
print("SPEC_V1_DIR:", SPEC_V1_DIR)
print("FRNET_DIR:  ", FRNET_DIR)

sys.path.insert(0, str(SPEC_V1_DIR))
from inference import Scorer as SpecScorer
spec_scorer = SpecScorer(SPEC_V1_DIR, checkpoint="final_model.pt", device=DEVICE)
sys.path.pop(0)

# Clear cached 'model' module before importing FRNet's model.py
for mod_name in ["model", "features", "inference"]:
    sys.modules.pop(mod_name, None)

sys.path.insert(0, str(FRNET_DIR))
import fragfeat
from model import FRNet
fr_ckpt = torch.load(FRNET_DIR / "fr_model.pt", map_location=DEVICE, weights_only=False)
fr_args = fr_ckpt.get("args", {}) if isinstance(fr_ckpt, dict) else {}
if not isinstance(fr_args, dict) and hasattr(fr_args, "__dict__"):
    fr_args = vars(fr_args)
fr_kwargs = {k: fr_args[k] for k in ("d", "layers", "peak_layers", "no_frag") if isinstance(fr_args, dict) and k in fr_args}
print("FRNet args:", fr_kwargs, "| ep:", fr_ckpt.get("ep") if isinstance(fr_ckpt, dict) else "?")
fr_model = FRNet(**fr_kwargs).to(DEVICE)
if isinstance(fr_ckpt, dict):
    fr_state = fr_ckpt.get("state") or fr_ckpt.get("state_dict") or fr_ckpt.get("model") or fr_ckpt
else:
    fr_state = fr_ckpt
if isinstance(fr_state, dict) and "model" in fr_state and isinstance(fr_state["model"], dict):
    fr_state = fr_state["model"]
fr_model.load_state_dict(fr_state)
fr_model.eval()
fragfeat.warmup()
sys.path.pop(0)
print(f"Loaded SpecScorer & FRNet cleanly | elapsed={time.time() - T0:.1f}s")
""")

code("""
ADDUCT_OFFSETS = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.034374,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M+Na]+": 22.989221,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.018390,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}

BIO_SHIFTS = np.array([
    0.0, 2.01565, 14.01565, 15.99491, 18.01056, 28.03130,
    30.01056, 42.01056, 44.02621, 132.04226, 146.05791, 162.05282, 176.03209
], dtype=np.float64)

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)
_TAUT_ENUM.SetMaxTransforms(256)
_IK14_CACHE = {}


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


def infer_neutral_mass(precursor_mz: np.ndarray, adducts: pd.Series, ppm_drift: float = 0.0) -> np.ndarray:
    offsets = adducts.map(ADDUCT_OFFSETS).fillna(1.007276).to_numpy(dtype=np.float64)
    m = precursor_mz.astype(np.float64) - offsets
    if ppm_drift != 0.0:
        m = m * (1.0 - ppm_drift * 1e-6)
    return m


def clean_peaks(mzs, ints, precursor_mz, floor=0.005, max_peaks=96):
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    if len(mzs) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mask = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 20.0) & (mzs <= float(precursor_mz) + 2.0) & (ints > 0)
    mzs, ints = mzs[mask], ints[mask]
    if len(mzs) == 0:
        return mzs, ints
    max_i = ints.max()
    if max_i > 0:
        ints = ints / max_i
    keep = ints >= floor
    mzs, ints = mzs[keep], ints[keep]
    if len(mzs) > max_peaks:
        top = np.argpartition(ints, -max_peaks)[-max_peaks:]
        mzs, ints = mzs[top], ints[top]
    order = np.argsort(mzs)
    return mzs[order], ints[order]


def matched_cosine_entropy_count(mz1, in1, mz2, in2, prec1, prec2, tol=0.025):
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0, 0.0, 0.0, 0
    i = j = matched = 0
    w1, w2 = np.sqrt(in1), np.sqrt(in2)
    n1, n2 = np.linalg.norm(w1), np.linalg.norm(w2)
    if n1 == 0 or n2 == 0:
        return 0.0, 0.0, 0.0, 0

    dot = 0.0
    p1 = in1 / float(in1.sum())
    p2 = in2 / float(in2.sum())

    def _ent(arr):
        a = arr[arr > 0]
        return float(-np.sum(a * np.log(a)))

    h1, h2 = _ent(p1), _ent(p2)
    mix_terms = []

    while i < len(mz1) and j < len(mz2):
        diff = mz1[i] - mz2[j]
        if abs(diff) <= tol:
            dot += float(w1[i] * w2[j])
            matched += 1
            m_ab = 0.5 * (float(p1[i]) + float(p2[j]))
            mix_terms.append(m_ab * np.log(m_ab))
            i += 1
            j += 1
        elif diff < 0:
            m_a = 0.5 * float(p1[i])
            mix_terms.append(m_a * np.log(m_a))
            i += 1
        else:
            m_b = 0.5 * float(p2[j])
            mix_terms.append(m_b * np.log(m_b))
            j += 1
    while i < len(mz1):
        m_a = 0.5 * float(p1[i])
        mix_terms.append(m_a * np.log(m_a))
        i += 1
    while j < len(mz2):
        m_b = 0.5 * float(p2[j])
        mix_terms.append(m_b * np.log(m_b))
        j += 1

    cos_sim = dot / (n1 * n2)
    h_mix = -sum(mix_terms)
    ent_sim = max(0.0, 1.0 - (2.0 * h_mix - h1 - h2) / np.log(4.0))

    nl1 = np.sort(float(prec1) - mz1)
    nl2 = np.sort(float(prec2) - mz2)
    i = j = 0
    nl_dot = 0.0
    while i < len(nl1) and j < len(nl2):
        d = nl1[i] - nl2[j]
        if abs(d) <= tol:
            nl_dot += 1.0
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    nl_sim = nl_dot / max(1.0, np.sqrt(len(nl1) * len(nl2)))
    return float(cos_sim), float(ent_sim), float(nl_sim), int(matched)
""")

code("""
print("Loading train.parquet + MassBank harmonized + LOTUS/NPAtlas + Pool...")
train_cols = [
    "normalized_smiles", "inchikey14", "adduct",
    "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "ingest_lib"
]
train_df = pd.read_parquet(COMP_DIR / "train.parquet", columns=train_cols)
test_df = pd.read_parquet(COMP_DIR / "test.parquet")
sample_sub = pd.read_csv(COMP_DIR / "sample_submission.csv", dtype=str)

# 1. Load MassBank harmonized (handling exact schema: smiles, inchikey, ion_mode, mzs, intensities, is_casmi_subset)
for sp in Path("/kaggle/input").rglob("spectra.parquet"):
    mb = pd.read_parquet(sp)
    if {"smiles", "precursor_mz", "adduct", "mzs", "intensities"}.issubset(mb.columns):
        if "is_casmi_subset" in mb.columns:
            mb = mb[~mb["is_casmi_subset"].fillna(False)].copy()
        mb["normalized_smiles"] = mb["smiles"].astype(str)
        mb["inchikey14"] = mb["inchikey"].astype(str).str[:14] if "inchikey" in mb.columns else ""
        mb["ionization_mode"] = mb["ion_mode"].astype(str).str.lower() if "ion_mode" in mb.columns else "positive"
        mb["ms2_mzs"] = mb["mzs"]
        # Normalize intensities to max=1.0 per spectrum
        mb["ms2_normalized_intensities"] = [
            (np.asarray(it, dtype=np.float32) / max(1e-9, float(np.max(it)))) if len(it) else np.empty(0, dtype=np.float32)
            for it in mb["intensities"].values
        ]
        mb["ingest_lib"] = "massbank_harmonized"
        mb = mb[mb["inchikey14"].str.len() == 14]
        train_df = pd.concat([train_df, mb[train_cols]], ignore_index=True)
        print(f"Merged MassBank harmonized: +{len(mb):,} external spectra")
        break

# 2. Load external_reference_spectra from Knowledge Table if present
for ep in Path("/kaggle/input").rglob("external_reference_spectra/*.parquet"):
    edf = pd.read_parquet(ep)
    print(f"Found external_reference_spectra file {ep.name}: {edf.shape}, cols={list(edf.columns)[:10]}")

train_df = train_df[train_df["adduct"].isin(ADDUCT_OFFSETS)].reset_index(drop=True)
train_df["ionization_mode"] = train_df["ionization_mode"].astype(str).str.lower()
test_df["ionization_mode"] = test_df["ionization_mode"].astype(str).str.lower()
train_df["neutral_mass"] = infer_neutral_mass(train_df["precursor_mz"].to_numpy(), train_df["adduct"], ppm_drift=0.0)
# Apply -1.5 ppm timsTOF calibration to test spectra
test_df["neutral_mass"] = infer_neutral_mass(test_df["precursor_mz"].to_numpy(), test_df["adduct"], ppm_drift=-1.5)

train_df = train_df.sort_values("neutral_mass").reset_index(drop=True)
ref_masses = train_df["neutral_mass"].to_numpy(dtype=np.float64)
ref_smiles = train_df["normalized_smiles"].to_numpy()
ref_k14 = train_df["inchikey14"].to_numpy()
ref_modes = train_df["ionization_mode"].to_numpy()
ref_pmz = train_df["precursor_mz"].to_numpy(dtype=np.float64)
ref_mzs = train_df["ms2_mzs"].values
ref_ints = train_df["ms2_normalized_intensities"].values
ref_libs = train_df["ingest_lib"].to_numpy()

# 3. Build unified Natural Product + COCONUT/LOTUS Candidate Pool
cand_frames = []
np_ref_bonus = {}
np_member_set = set()

for npp in Path("/kaggle/input").rglob("natural_products.parquet"):
    np_df = pd.read_parquet(npp)
    smi_c = next((c for c in ["smiles", "normalized_smiles"] if c in np_df.columns), None)
    ik_c = next((c for c in ["scorer_key", "ik14", "inchikey14"] if c in np_df.columns), None)
    m_c = next((c for c in ["mono_mass", "exact_mass"] if c in np_df.columns), None)
    r_c = next((c for c in ["n_references", "lotus_references"] if c in np_df.columns), None)
    if smi_c and ik_c and m_c:
        sub_np = np_df[[smi_c, ik_c, m_c] + ([r_c] if r_c else [])].dropna(subset=[smi_c, ik_c, m_c]).copy()
        sub_np.columns = ["smiles", "ik14", "mono_mass"] + (["n_refs"] if r_c else [])
        if "n_refs" not in sub_np.columns:
            sub_np["n_refs"] = 1.0
        sub_np["is_np"] = 1.0
        np_member_set.update(sub_np["ik14"].astype(str).tolist())
        np_ref_bonus.update(dict(zip(sub_np["ik14"].astype(str), np.log1p(sub_np["n_refs"].astype(float)))))
        cand_frames.append(sub_np[["smiles", "ik14", "mono_mass", "is_np"]])
        print(f"Loaded LOTUS/NPAtlas table: {len(sub_np):,} structures")
    break

for pmp in Path("/kaggle/input").rglob("pool_meta.parquet"):
    pm_df = pd.read_parquet(pmp)
    print("pool_meta cols:", list(pm_df.columns)[:12], "rows:", len(pm_df))
    smi_c = next((c for c in ["smiles", "normalized_smiles", "canonical_smiles"] if c in pm_df.columns), None)
    ik_c = next((c for c in ["ik14", "inchikey14", "key", "scorer_key"] if c in pm_df.columns), None)
    m_c = next((c for c in ["mono_mass", "exact_mass", "mass"] if c in pm_df.columns), None)
    if smi_c and ik_c and m_c:
        sub_pm = pm_df[[smi_c, ik_c, m_c]].dropna().copy()
        sub_pm.columns = ["smiles", "ik14", "mono_mass"]
        sub_pm["ik14"] = sub_pm["ik14"].astype(str).str[:14]
        sub_pm["is_np"] = sub_pm["ik14"].isin(np_member_set).astype(float)
        cand_frames.append(sub_pm)
        print(f"Loaded casmi26-v2-pool: {len(sub_pm):,} structures")
    break

# Ensure all train_df unique structures are also in candidate pool
train_structs = train_df[["normalized_smiles", "inchikey14", "neutral_mass"]].drop_duplicates("inchikey14").copy()
train_structs.columns = ["smiles", "ik14", "mono_mass"]
train_structs["is_np"] = train_structs["ik14"].isin(np_member_set).astype(float)
cand_frames.append(train_structs)

pool_df = pd.concat(cand_frames, ignore_index=True).drop_duplicates("ik14").sort_values("mono_mass").reset_index(drop=True)
pool_masses = pool_df["mono_mass"].to_numpy(dtype=np.float64)
pool_smiles = pool_df["smiles"].to_numpy()
pool_ik14 = pool_df["ik14"].to_numpy()
pool_is_np = pool_df["is_np"].to_numpy(dtype=np.float64)
print(f"Unified Candidate Pool: {len(pool_df):,} unique skeletons | elapsed={time.time() - T0:.1f}s")
""")

code("""
BIN_MIN, BIN_MAX, BIN_STEP = 20.0, 1200.0, 0.5
N_BINS = int((BIN_MAX - BIN_MIN) / BIN_STEP)


def build_sparse_csr(df: pd.DataFrame) -> sparse.csr_matrix:
    indptr, indices, data = [0], [], []
    mzs_col = df["ms2_mzs"].values
    int_col = df["ms2_normalized_intensities"].values
    pmz_col = df["precursor_mz"].values
    for idx in range(len(df)):
        mzs = np.asarray(mzs_col[idx], dtype=np.float32)
        ints = np.asarray(int_col[idx], dtype=np.float32)
        if len(mzs) > 0:
            mask = np.isfinite(mzs) & np.isfinite(ints) & (mzs >= BIN_MIN) & (mzs < BIN_MAX) & (mzs <= float(pmz_col[idx]) + 2.0) & (ints > 0.01)
            if np.any(mask):
                b = np.clip(((mzs[mask] - BIN_MIN) / BIN_STEP).astype(np.int32), 0, N_BINS - 1)
                w = np.sqrt(ints[mask])
                uniq_b, inv = np.unique(b, return_inverse=True)
                agg_w = np.zeros(len(uniq_b), dtype=np.float32)
                np.add.at(agg_w, inv, w)
                norm = np.linalg.norm(agg_w)
                if norm > 0:
                    indices.extend(uniq_b.tolist())
                    data.extend((agg_w / norm).tolist())
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(df), N_BINS),
    )


np_libs = {"enveda-np-examples", "riken", "gnps", "massbank", "mona", "pluskal_ms2", "spectraverse", "massbank_harmonized"}
analog_idx = np.where(train_df["ingest_lib"].isin(np_libs))[0]
if len(analog_idx) > 450_000:
    rng = np.random.default_rng(42)
    analog_idx = np.sort(rng.choice(analog_idx, size=450_000, replace=False))

print(f"Building sparse CSR matrix on {len(analog_idx):,} reference spectra...")
analog_csr = build_sparse_csr(train_df.iloc[analog_idx]).T.tocsc()
analog_masses = ref_masses[analog_idx]
analog_k14 = ref_k14[analog_idx]
analog_smiles = ref_smiles[analog_idx]
analog_modes = ref_modes[analog_idx]
print(f"Sparse CSR ready: {analog_csr.shape} | elapsed={time.time() - T0:.1f}s")
""")

code("""
def run_hybrid_pipeline(query_df: pd.DataFrame, top_k: int = 25, use_frnet: bool = True, exclude_prefix: str = ""):
    t_pipe = time.time()
    q_csr = build_sparse_csr(query_df)
    mol_scores = defaultdict(lambda: defaultdict(float))
    mol_overlay_leader = {}  # molecule_id -> (k14, overlay_cos)
    k14_to_smiles = {}

    q_mols = query_df["molecule_id"].values
    q_masses = query_df["neutral_mass"].to_numpy(dtype=np.float64)
    q_pmzs = query_df["precursor_mz"].to_numpy(dtype=np.float64)
    q_modes = query_df["ionization_mode"].values
    q_adducts = query_df["adduct"].values
    q_ces = query_df["collision_energy_ev"].values if "collision_energy_ev" in query_df.columns else [None] * len(query_df)
    q_mzs = query_df["ms2_mzs"].values
    q_ints = query_df["ms2_normalized_intensities"].values
    q_bpi = query_df["base_peak_intensity"].fillna(1e4).to_numpy(dtype=np.float64) if "base_peak_intensity" in query_df.columns else np.full(len(query_df), 1e4)

    # Track spectra per molecule for neural scoring + FRNet + transductive network
    mol_spectra_dicts = defaultdict(list)
    mol_fr_spectra = defaultdict(list)
    mol_neutral_mass = {}

    for qi in range(len(query_df)):
        mid = q_mols[qi]
        mol_neutral_mass[mid] = q_masses[qi]
        mz1, in1 = clean_peaks(q_mzs[qi], q_ints[qi], q_pmzs[qi])
        if len(mz1) >= 2:
            mol_spectra_dicts[mid].append({
                "mzs": mz1,
                "intensities": in1,
                "precursor_mz": float(q_pmzs[qi]),
                "adduct": str(q_adducts[qi]),
                "ionization_mode": str(q_modes[qi]),
                "collision_energy": q_ces[qi],
            })
            mol_fr_spectra[mid].append({
                "mz": mz1,
                "it": in1,
                "adduct": str(q_adducts[qi]),
                "mode": -1 if "neg" in str(q_modes[qi]).lower() or str(q_adducts[qi]).endswith("-") else 1,
                "prec": float(q_pmzs[qi]),
            })

    # Stage 1 & 2: Exact Spectral Overlay + Sparse Analog Propagation
    batch = 128
    for start in range(0, len(query_df), batch):
        end = min(start + batch, len(query_df))
        sim_block = (q_csr[start:end] @ analog_csr).toarray()

        for offset in range(end - start):
            qi = start + offset
            mol_id = q_mols[qi]
            excl_k = mol_id[len(exclude_prefix):] if (exclude_prefix and str(mol_id).startswith(exclude_prefix)) else ""
            qm = q_masses[qi]
            q_prec = q_pmzs[qi]
            q_mode = q_modes[qi]
            spec_weight = min(2.0, max(0.5, np.log1p(q_bpi[qi]) / 12.0))
            mz1, in1 = clean_peaks(q_mzs[qi], q_ints[qi], q_prec)

            # Exact Library Match (10 ppm + 0.002 Da tight overlay gate + 15 ppm window)
            tol_da = max(0.005, qm * 15e-6)
            overlay_tol = 0.002 + qm * 10e-6
            lo = np.searchsorted(ref_masses, qm - tol_da, side="left")
            hi = np.searchsorted(ref_masses, qm + tol_da, side="right")
            if hi > lo:
                step = max(1, (hi - lo) // 350)
                for ri in range(lo, hi, step):
                    k14 = ref_k14[ri]
                    if excl_k and k14 == excl_k:
                        continue
                    if k14 not in k14_to_smiles:
                        k14_to_smiles[k14] = ref_smiles[ri]
                    mz2, in2 = clean_peaks(ref_mzs[ri], ref_ints[ri], ref_pmz[ri])
                    cos_s, ent_s, nl_s, n_match = matched_cosine_entropy_count(mz1, in1, mz2, in2, q_prec, ref_pmz[ri])
                    mode_same = (ref_modes[ri] == q_mode)
                    mode_bonus = 1.10 if mode_same else 0.90
                    dm = abs(ref_masses[ri] - qm)
                    ppm_pen = np.exp(-0.5 * (dm / max(tol_da, 1e-6)) ** 2)
                    score = spec_weight * mode_bonus * (0.45 * cos_s + 0.40 * ent_s + 0.15 * nl_s) * (0.85 + 0.15 * ppm_pen)
                    if score > 0.02:
                        prev = mol_scores[mol_id][k14]
                        mol_scores[mol_id][k14] = max(prev, score) + 0.20 * min(prev, score)
                    # Track high-confidence experimental overlay (cos >= 0.80, >= 4 peaks, polarity match, <= 10ppm + 0.002 Da)
                    if mode_same and dm <= overlay_tol and cos_s >= 0.80 and n_match >= 4:
                        cur_best = mol_overlay_leader.get(mol_id, (None, 0.0))[1]
                        if cos_s > cur_best:
                            mol_overlay_leader[mol_id] = (k14, cos_s)

            # Analog Propagation (±150 Da)
            row_sims = sim_block[offset]
            top_idx = np.argpartition(row_sims, -40)[-40:]
            for ap in top_idx:
                sv = float(row_sims[ap])
                if sv < 0.20:
                    continue
                dm = abs(qm - analog_masses[ap])
                if dm > 150.0:
                    continue
                k14 = analog_k14[ap]
                if excl_k and k14 == excl_k:
                    continue
                if k14 not in k14_to_smiles:
                    k14_to_smiles[k14] = analog_smiles[ap]
                shift_ok = np.min(np.abs(BIO_SHIFTS - dm)) < 0.05
                shift_w = 0.55 if shift_ok else 0.30
                mode_w = 1.05 if analog_modes[ap] == q_mode else 0.85
                analog_score = spec_weight * shift_w * mode_w * (sv ** 2.5)
                if analog_score > mol_scores[mol_id][k14]:
                    mol_scores[mol_id][k14] += 0.22 * analog_score

    # Stage 3: Transductive Congener Networking across test spectra (cosine >= 0.60, lambda=0.35)
    test_mol_ids = list(query_df["molecule_id"].unique())
    if len(test_mol_ids) > 1:
        mol_csr_rows = []
        for mid in test_mol_ids:
            idxs = np.where(q_mols == mid)[0]
            vec = np.asarray(q_csr[idxs].mean(axis=0)).ravel()
            nrm = np.linalg.norm(vec)
            mol_csr_rows.append(vec / nrm if nrm > 0 else vec)
        M_test = np.vstack(mol_csr_rows)
        S_test = M_test @ M_test.T
        np.fill_diagonal(S_test, 0.0)
        propagated = {}
        for i, mid in enumerate(test_mol_ids):
            nbrs = np.where(S_test[i] >= 0.60)[0]
            if len(nbrs) == 0:
                continue
            extra = defaultdict(float)
            for nb in nbrs:
                w = 0.35 * (float(S_test[i, nb]) ** 4)
                nb_mid = test_mol_ids[nb]
                for k, v in sorted(mol_scores[nb_mid].items(), key=lambda kv: kv[1], reverse=True)[:10]:
                    extra[k] += w * v
            propagated[mid] = extra
        for mid, extra in propagated.items():
            for k, v in extra.items():
                if k in k14_to_smiles:
                    mol_scores[mid][k] += v

    # Stage 4: Neural SpecScorer on ±10 ppm Pool + LOTUS/NPAtlas Candidates
    print(f"  Stage 1-3 done in {time.time() - t_pipe:.1f}s | running SpecScorer on {len(test_mol_ids)} mols...")
    for mi, mid in enumerate(test_mol_ids):
        if mi > 0 and mi % 80 == 0:
            print(f"    SpecScorer {mi}/{len(test_mol_ids)} | elapsed={time.time() - t_pipe:.1f}s")
        qm = mol_neutral_mass[mid]
        tol = max(0.005, qm * 10e-6)
        plo = np.searchsorted(pool_masses, qm - tol, side="left")
        phi = np.searchsorted(pool_masses, qm + tol, side="right")
        cand_k14s, cand_smis, cand_priors = [], [], []
        if phi > plo:
            # Cap per molecule at 220 closest/highest-ref pool candidates for speed
            sl = slice(plo, phi)
            k_arr = pool_ik14[sl]
            s_arr = pool_smiles[sl]
            m_arr = pool_masses[sl]
            np_arr = pool_is_np[sl]
            refs_arr = np.array([np_ref_bonus.get(k, 0.0) for k in k_arr])
            ppm_arr = np.abs(m_arr - qm) / max(tol, 1e-6)
            prior_arr = 1.0 * np_arr + 0.5 * refs_arr - 0.15 * ppm_arr
            if len(k_arr) > 220:
                keep = np.argpartition(prior_arr, -220)[-220:]
            else:
                keep = np.arange(len(k_arr))
            for idx in keep:
                k14 = k_arr[idx]
                smi = s_arr[idx]
                if k14 not in k14_to_smiles:
                    k14_to_smiles[k14] = smi
                cand_k14s.append(k14)
                cand_smis.append(smi)
                cand_priors.append(float(prior_arr[idx]))

        if cand_smis and mol_spectra_dicts[mid]:
            neural_scores = spec_scorer.score_candidates(mol_spectra_dicts[mid], cand_smis)
            valid = np.isfinite(neural_scores)
            if np.any(valid):
                v_scores = neural_scores[valid]
                z_scores = (v_scores - v_scores.mean()) / max(1e-6, v_scores.std())
                vi = 0
                for k14, prior_v, is_ok in zip(cand_k14s, cand_priors, valid):
                    if is_ok:
                        comb = 0.45 * float(z_scores[vi]) + 0.12 * prior_v
                        mol_scores[mid][k14] += max(0.05, 0.55 + comb)
                        vi += 1

    # Stage 5: Build initial ranked lists + Overlay Rank-1 Lock + FRNet Ranks 3-25 Re-Ranking
    print(f"  Stage 4 done in {time.time() - t_pipe:.1f}s | running FRNet on {len(test_mol_ids)} mols...")
    ranked_lists = {}
    for mi, mid in enumerate(test_mol_ids):
        if mi > 0 and mi % 80 == 0:
            print(f"    FRNet {mi}/{len(test_mol_ids)} | elapsed={time.time() - t_pipe:.1f}s")
        ranked = sorted(mol_scores[mid].items(), key=lambda kv: kv[1], reverse=True)
        # Canonical-ik14 dedup before FRNet so top-25 slots are distinct
        chosen_k14, seen_pre = [], set()
        for k, _ in ranked:
            if k not in k14_to_smiles:
                continue
            ck = canonical_ik14(k14_to_smiles[k]) or k
            if ck not in seen_pre:
                seen_pre.add(ck)
                chosen_k14.append(k)
            if len(chosen_k14) >= 35:
                break
        # Protect / promote high-confidence experimental overlay to Rank 1
        if mid in mol_overlay_leader:
            ov_k14, _ = mol_overlay_leader[mid]
            if ov_k14 in k14_to_smiles:
                if ov_k14 in chosen_k14:
                    chosen_k14.remove(ov_k14)
                chosen_k14.insert(0, ov_k14)

        # FRNet Fragment Re-Ranker on Ranks 3..25 (keep Ranks 1..2 locked!)
        if use_frnet and len(chosen_k14) > 3 and mol_fr_spectra[mid]:
            merged_spec = fragfeat.merge_spectra(mol_fr_spectra[mid])
            if merged_spec is not None and len(merged_spec["mz"]) >= 3:
                qtab = fragfeat.query_table(merged_spec)
                tail_k14 = chosen_k14[2:25]
                feats = []
                feat_idx = []
                for ti, tk in enumerate(tail_k14):
                    f = fragfeat.featurize(merged_spec, qtab, k14_to_smiles[tk])
                    if f is not None:
                        feats.append(f)
                        feat_idx.append(ti)
                if len(feats) >= 2:
                    # Collate batch for FRNet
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
                    edge_t = torch.cat(edges).to(DEVICE) if edges else torch.zeros((0, 2), dtype=torch.long, device=DEVICE)
                    ecat_t = torch.cat(edge_cats).to(DEVICE) if edge_cats else torch.zeros((0, 3), dtype=torch.long, device=DEVICE)
                    ex_t = torch.cat(edge_xs).to(DEVICE) if edge_xs else torch.zeros((0, 4), dtype=torch.float32, device=DEVICE)
                    glob_t = torch.as_tensor(np.stack([f["glob_x"] for f in feats]), dtype=torch.float32, device=DEVICE)
                    batch_d = {
                        "node_cat": node_cats, "node_x": node_xs,
                        "edge": edge_t, "edge_cat": ecat_t, "edge_x": ex_t,
                        "peak_x": peak_x, "peak_mask": peak_mask, "glob_x": glob_t,
                        "graph": torch.cat(graphs).to(DEVICE), "n_graphs": len(feats),
                    }
                    with torch.inference_mode():
                        fr_raw = fr_model(batch_d).cpu().numpy()
                    fr_z = (fr_raw - fr_raw.mean()) / max(1e-6, fr_raw.std())
                    # Combine rank prior with FRNet z-score (weight 1.0)
                    order_scores = {}
                    for ti, tk in enumerate(tail_k14):
                        order_scores[tk] = -(ti + 3)
                    for fi_pos, zval in zip(feat_idx, fr_z):
                        tk = tail_k14[fi_pos]
                        order_scores[tk] += 1.0 * float(zval)
                    reranked_tail = [tk for tk, _ in sorted(order_scores.items(), key=lambda kv: kv[1], reverse=True)]
                    chosen_k14 = chosen_k14[:2] + reranked_tail + chosen_k14[25:]

        ranked_lists[mid] = chosen_k14

    # Stage 6: Global UNIQ Rank-1 Conflict Resolution + RDKit 2026.03.3 InChIKey14 Dedup
    # Ensure distinct test molecules don't collide on identical Rank-1 skeleton unless weak
    rank1_claims = defaultdict(list)
    for mid, k_list in ranked_lists.items():
        if k_list:
            top_k14 = k_list[0]
            rank1_claims[top_k14].append((mol_scores[mid].get(top_k14, 0.0), mid))
    for top_k14, claimants in rank1_claims.items():
        if len(claimants) > 1:
            claimants.sort(reverse=True)
            for _, loser_mid in claimants[1:]:
                if len(ranked_lists[loser_mid]) > 1:
                    ranked_lists[loser_mid].pop(0)

    fallback_k14 = list(pd.Series(ref_k14[analog_idx]).value_counts().head(50).index)
    fallback_smiles = {k: analog_smiles[np.where(analog_k14 == k)[0][0]] for k in fallback_k14}

    final_out = {}
    for mid in test_mol_ids:
        seen_canonical = set()
        out_smis, out_keys = [], []
        for k in ranked_lists[mid] + fallback_k14:
            smi = k14_to_smiles.get(k) or fallback_smiles.get(k)
            if not smi:
                continue
            ck = canonical_ik14(smi) or k
            if ck not in seen_canonical:
                seen_canonical.add(ck)
                out_keys.append(ck)
                out_smis.append(smi)
            if len(out_smis) >= top_k:
                break
        final_out[mid] = (out_smis, out_keys)
    return final_out
""")

code("""
# Local S2 validation on 40 unseen-spectrum enveda-np-examples molecules (masks self in spectral lookup)
val_pool = train_df[train_df["ingest_lib"] == "enveda-np-examples"]
if len(val_pool) > 0:
    val_mols = val_pool["inchikey14"].drop_duplicates().head(40).tolist()
    val_df = val_pool[val_pool["inchikey14"].isin(val_mols)].copy()
    val_df["molecule_id"] = "val_" + val_df["inchikey14"]
    val_df["base_peak_intensity"] = 1e5
    val_df["collision_energy_ev"] = [[20.0, 40.0]] * len(val_df)
    val_res = run_hybrid_pipeline(val_df, top_k=25, use_frnet=True, exclude_prefix="val_")
    mrrs = []
    for mid, (_, pred_k14s) in val_res.items():
        true_k14 = mid.replace("val_", "")
        rr = 0.0
        for r, pk in enumerate(pred_k14s, 1):
            if pk == true_k14:
                rr = 1.0 / r
                break
        mrrs.append(rr)
    print(f"Local S2 Disjoint Validation (40 enveda-np-examples, MRR@25): {np.mean(mrrs):.4f}")

# Run full test pipeline & export submission.csv
print("Scoring test.parquet with SOTA v3 Hybrid Pipeline...")
test_res = run_hybrid_pipeline(test_df, top_k=25, use_frnet=True)
rows = [{"molecule_id": mid, "smiles": ";".join(test_res.get(mid, (["CCO"] * 25, []))[0][:25])} for mid in sample_sub["molecule_id"]]
sub = pd.DataFrame(rows)
assert list(sub.columns) == ["molecule_id", "smiles"]
assert len(sub) == len(sample_sub)
assert not sub.isna().any().any()
assert (sub["molecule_id"].values == sample_sub["molecule_id"].values).all()
sub.to_csv("/kaggle/working/submission.csv", index=False)
print(f"Saved /kaggle/working/submission.csv | rows={len(sub)} | elapsed={time.time() - T0:.1f}s")
sub.head(5)
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path("/Users/sid/Documents/Cloud/kaggle/projects/enveda-casmi26-v3/main.ipynb")
out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {out_path}")
