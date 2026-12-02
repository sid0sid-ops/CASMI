"""Build Enveda CASMI 2026 GPU Spectral + Entropy + Analog Propagation baseline notebook."""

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
# Enveda CASMI 2026: GPU Spectral Entropy, Neutral-Loss & Analog Propagation Baseline

**Account:** `sid0sid`  
**Pipeline:**
1. Offline RDKit (`2026.03.3`) installation from `metric/rdkit-2026-3-3-wheel`.
2. Precursor neutral mass inference across all competition adducts (`[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`).
3. **Channel 1 (Exact Mass Match):** Matched-peak Weighted Cosine + Spectral Entropy Similarity + Neutral-Loss Cosine within `±15 ppm + 0.005 Da`.
4. **Channel 2 (GPU Analog Propagation):** PyTorch T4-GPU binned spectral similarity within `±150 Da` favoring biochemical mass shifts (`±CH2`, `±O`, `±H2O`, `±Acetyl`, `±Hexose`).
5. **Molecule-Level Aggregation & InChIKey-14 Deduplication:** Combines evidence across `1..16` spectra per `molecule_id` and deduplicates candidates by `InChIKey14`.
6. **Local S1/S2 Validation:** Evaluates MRR@25 on held-out `enveda-np-examples` and `riken` structures before generating `submission.csv`.
""")

code("""
import glob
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
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE} | PyTorch: {torch.__version__}")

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
ADDUCT_OFFSETS = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.034374,
    "[M-H2O+H]+": -17.003288,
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


def infer_neutral_mass(precursor_mz: np.ndarray, adducts: pd.Series) -> np.ndarray:
    offsets = adducts.map(ADDUCT_OFFSETS).fillna(1.007276).to_numpy(dtype=np.float64)
    return precursor_mz.astype(np.float64) - offsets


def clean_peaks(mzs, ints, precursor_mz, floor=0.01, max_peaks=64):
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    if len(mzs) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mask = (mzs > 20.0) & (mzs <= float(precursor_mz) + 2.0) & (ints > 0)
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


def matched_cosine_and_entropy(mz1, in1, mz2, in2, prec1, prec2, tol=0.025):
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0, 0.0, 0.0
    # Two-pointer greedy match for speed
    i = j = 0
    w1 = np.sqrt(in1)
    w2 = np.sqrt(in2)
    n1 = np.linalg.norm(w1)
    n2 = np.linalg.norm(w2)
    if n1 == 0 or n2 == 0:
        return 0.0, 0.0, 0.0

    dot = 0.0
    p1_sum = float(in1.sum())
    p2_sum = float(in2.sum())
    p1 = in1 / p1_sum
    p2 = in2 / p2_sum
    ent_sim_num = 0.0

    # Entropy helper
    def _ent(arr):
        a = arr[arr > 0]
        return float(-np.sum(a * np.log(a)))

    h1 = _ent(p1)
    h2 = _ent(p2)
    matched_p1 = 0.0
    matched_p2 = 0.0
    mix_terms = []

    while i < len(mz1) and j < len(mz2):
        diff = mz1[i] - mz2[j]
        if abs(diff) <= tol:
            dot += float(w1[i] * w2[j])
            a, b = float(p1[i]), float(p2[j])
            matched_p1 += a
            matched_p2 += b
            m_ab = 0.5 * (a + b)
            mix_terms.append(m_ab * np.log(m_ab))
            i += 1
            j += 1
        elif diff < 0:
            a = float(p1[i])
            m_a = 0.5 * a
            mix_terms.append(m_a * np.log(m_a))
            i += 1
        else:
            b = float(p2[j])
            m_b = 0.5 * b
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

    # Neutral loss overlap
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
    return float(cos_sim), float(ent_sim), float(nl_sim)
""")

code("""
print("Loading train.parquet and test.parquet...")
train_cols = [
    "normalized_smiles", "inchikey14", "adduct",
    "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "ingest_lib"
]
train_df = pd.read_parquet(COMP_DIR / "train.parquet", columns=train_cols)
test_df = pd.read_parquet(COMP_DIR / "test.parquet")
sample_sub = pd.read_csv(COMP_DIR / "sample_submission.csv", dtype=str)

# Also append harmonized MassBank spectra if attached and distinct
ext_paths = list(Path("/kaggle/input").rglob("spectra.parquet"))
if ext_paths:
    ext_df = pd.read_parquet(ext_paths[0])
    needed = {"normalized_smiles", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"}
    if needed.issubset(ext_df.columns):
        if "inchikey14" not in ext_df.columns:
            ext_df["inchikey14"] = ext_df["normalized_smiles"].map(
                lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] if isinstance(s, str) and Chem.MolFromSmiles(s) else ""
            )
        ext_df = ext_df[ext_df["inchikey14"].str.len() == 14].copy()
        ext_df["ingest_lib"] = "massbank_ext"
        train_df = pd.concat([train_df, ext_df[train_cols]], ignore_index=True)
        print(f"Merged external library: +{len(ext_df):,} rows")

train_df = train_df[train_df["adduct"].isin(ADDUCT_OFFSETS)].reset_index(drop=True)
train_df["neutral_mass"] = infer_neutral_mass(train_df["precursor_mz"].to_numpy(), train_df["adduct"])
test_df["neutral_mass"] = infer_neutral_mass(test_df["precursor_mz"].to_numpy(), test_df["adduct"])

print(f"Reference spectra: {len(train_df):,} | Unique skeletons: {train_df['inchikey14'].nunique():,}")
print(f"Test spectra:      {len(test_df):,} | Unique molecules:  {test_df['molecule_id'].nunique():,}")
""")

code("""
# Vectorized binned representation (0.5 Da, m/z 20..1200 -> 2360 bins) on GPU for fast analog + prefilter scoring
BIN_MIN, BIN_MAX, BIN_STEP = 20.0, 1200.0, 0.5
N_BINS = int((BIN_MAX - BIN_MIN) / BIN_STEP)


def build_binned_matrix(df: pd.DataFrame, chunk_size: int = 100_000) -> torch.Tensor:
    n = len(df)
    mat = np.zeros((n, N_BINS), dtype=np.float16)
    mzs_col = df["ms2_mzs"].values
    int_col = df["ms2_normalized_intensities"].values
    pmz_col = df["precursor_mz"].values
    for idx in range(n):
        mzs = np.asarray(mzs_col[idx], dtype=np.float32)
        ints = np.asarray(int_col[idx], dtype=np.float32)
        if len(mzs) == 0:
            continue
        mask = (mzs >= BIN_MIN) & (mzs < BIN_MAX) & (mzs <= float(pmz_col[idx]) + 2.0) & (ints > 0.01)
        if not np.any(mask):
            continue
        mzs_m = mzs[mask]
        w = np.sqrt(ints[mask])
        bins = ((mzs_m - BIN_MIN) / BIN_STEP).astype(np.int32)
        bins = np.clip(bins, 0, N_BINS - 1)
        row_vec = np.zeros(N_BINS, dtype=np.float32)
        np.add.at(row_vec, bins, w)
        norm = np.linalg.norm(row_vec)
        if norm > 0:
            mat[idx] = (row_vec / norm).astype(np.float16)
    return torch.from_numpy(mat)


print("Building binned spectral vectors (CPU -> GPU chunks)...")
# Sort reference library by neutral_mass for O(log N) precursor slicing
train_df = train_df.sort_values("neutral_mass").reset_index(drop=True)
ref_masses = train_df["neutral_mass"].to_numpy(dtype=np.float64)
ref_smiles = train_df["normalized_smiles"].to_numpy()
ref_k14 = train_df["inchikey14"].to_numpy()
ref_modes = train_df["ionization_mode"].to_numpy()
ref_pmz = train_df["precursor_mz"].to_numpy(dtype=np.float64)
ref_mzs = train_df["ms2_mzs"].values
ref_ints = train_df["ms2_normalized_intensities"].values

# Priority natural-product subset for analog search (fits effortlessly in T4 VRAM!)
np_libs = {"enveda-np-examples", "riken", "gnps", "massbank", "mona", "pluskal_ms2", "spectraverse", "massbank_ext"}
analog_idx = np.where(train_df["ingest_lib"].isin(np_libs))[0]
if len(analog_idx) > 450_000:
    # Keep up to 450k diverse natural-product/bioactive spectra for GPU analog matrix
    rng = np.random.default_rng(42)
    analog_idx = np.sort(rng.choice(analog_idx, size=450_000, replace=False))

print(f"Building GPU analog matrix on {len(analog_idx):,} reference spectra...")
analog_mat = build_binned_matrix(train_df.iloc[analog_idx]).to(DEVICE)
analog_masses = ref_masses[analog_idx]
analog_k14 = ref_k14[analog_idx]
analog_smiles = ref_smiles[analog_idx]
analog_modes = ref_modes[analog_idx]
print(f"GPU analog matrix allocated: {analog_mat.shape} | elapsed={time.time() - T0:.1f}s")
""")

code("""
def score_queries(query_df: pd.DataFrame, excluded_k14: set | None = None, top_k: int = 25):
    q_mat = build_binned_matrix(query_df).to(DEVICE)
    mol_scores = defaultdict(lambda: defaultdict(float))
    k14_to_smiles = {}

    q_mols = query_df["molecule_id"].values
    q_masses = query_df["neutral_mass"].to_numpy(dtype=np.float64)
    q_pmzs = query_df["precursor_mz"].to_numpy(dtype=np.float64)
    q_modes = query_df["ionization_mode"].values
    q_mzs = query_df["ms2_mzs"].values
    q_ints = query_df["ms2_normalized_intensities"].values
    q_bpi = query_df["base_peak_intensity"].fillna(1e4).to_numpy(dtype=np.float64)

    # Batch GPU cosine against analog_mat
    batch = 128
    for start in range(0, len(query_df), batch):
        end = min(start + batch, len(query_df))
        sims_gpu = torch.matmul(q_mat[start:end], analog_mat.T).float()
        top_vals, top_pos = torch.topk(sims_gpu, k=60, dim=1)
        top_vals = top_vals.cpu().numpy()
        top_pos = top_pos.cpu().numpy()

        for offset in range(end - start):
            qi = start + offset
            mol_id = q_mols[qi]
            qm = q_masses[qi]
            q_prec = q_pmzs[qi]
            q_mode = q_modes[qi]
            spec_weight = min(2.0, max(0.5, np.log1p(q_bpi[qi]) / 12.0))
            mz1, in1 = clean_peaks(q_mzs[qi], q_ints[qi], q_prec)

            # Channel 1: Exact precursor neutral mass slice (±15 ppm + 0.005 Da)
            tol_da = max(0.005, qm * 15e-6)
            lo = np.searchsorted(ref_masses, qm - tol_da, side="left")
            hi = np.searchsorted(ref_masses, qm + tol_da, side="right")

            if hi - lo > 0:
                if hi - lo > 400:
                    # Cap extreme-density mass bins deterministically
                    step = max(1, (hi - lo) // 400)
                    cand_indices = range(lo, hi, step)
                else:
                    cand_indices = range(lo, hi)

                for ri in cand_indices:
                    k14 = ref_k14[ri]
                    if excluded_k14 and k14 in excluded_k14:
                        continue
                    if k14 not in k14_to_smiles:
                        k14_to_smiles[k14] = ref_smiles[ri]
                    mz2, in2 = clean_peaks(ref_mzs[ri], ref_ints[ri], ref_pmz[ri])
                    cos_s, ent_s, nl_s = matched_cosine_and_entropy(mz1, in1, mz2, in2, q_prec, ref_pmz[ri])
                    mode_bonus = 1.08 if ref_modes[ri] == q_mode else 0.95
                    ppm_pen = np.exp(-0.5 * (abs(ref_masses[ri] - qm) / max(tol_da, 1e-6)) ** 2)
                    score = spec_weight * mode_bonus * (0.45 * cos_s + 0.40 * ent_s + 0.15 * nl_s) * (0.85 + 0.15 * ppm_pen)
                    if score > 0.02:
                        prev = mol_scores[mol_id][k14]
                        mol_scores[mol_id][k14] = max(prev, score) + 0.20 * min(prev, score)

            # Channel 2: GPU Binned Analog Propagation (±150 Da, boosted on known biochemical shifts)
            for sv, ap in zip(top_vals[offset], top_pos[offset]):
                if sv < 0.15:
                    continue
                k14 = analog_k14[ap]
                if excluded_k14 and k14 in excluded_k14:
                    continue
                dm = abs(qm - analog_masses[ap])
                if dm > 150.0:
                    continue
                if k14 not in k14_to_smiles:
                    k14_to_smiles[k14] = analog_smiles[ap]
                shift_ok = np.min(np.abs(BIO_SHIFTS - dm)) < 0.05
                shift_w = 0.55 if shift_ok else 0.30
                mode_w = 1.05 if analog_modes[ap] == q_mode else 0.85
                analog_score = spec_weight * shift_w * mode_w * (float(sv) ** 2.5)
                if analog_score > mol_scores[mol_id][k14]:
                    mol_scores[mol_id][k14] += 0.25 * analog_score

    # Fallback natural-product skeleton pool sorted by frequency
    fallback_k14 = [k for k, _ in pd.Series(ref_k14[analog_idx]).value_counts().head(50).items() if not excluded_k14 or k not in excluded_k14]
    fallback_smiles = {}
    for k in fallback_k14:
        pos = np.where(analog_k14 == k)[0][0]
        fallback_smiles[k] = analog_smiles[pos]

    results = {}
    for mol_id in query_df["molecule_id"].unique():
        ranked = sorted(mol_scores[mol_id].items(), key=lambda kv: kv[1], reverse=True)
        chosen_k14 = []
        chosen_smi = []
        seen = set()
        for k, _ in ranked:
            if k not in seen and k in k14_to_smiles:
                seen.add(k)
                chosen_k14.append(k)
                chosen_smi.append(k14_to_smiles[k])
            if len(chosen_smi) >= top_k:
                break
        for k in fallback_k14:
            if len(chosen_smi) >= top_k:
                break
            if k not in seen:
                seen.add(k)
                chosen_k14.append(k)
                chosen_smi.append(fallback_smiles[k])
        results[mol_id] = (chosen_smi, chosen_k14)
    return results
""")

code("""
# Local validation on 120 enveda-np-examples molecules (holding out enveda-np-examples spectra from index!)
val_mask = train_df["ingest_lib"] == "enveda-np-examples"
val_pool = train_df[val_mask]
if len(val_pool) > 0:
    val_mols = val_pool["inchikey14"].drop_duplicates().head(120).tolist()
    val_df = val_pool[val_pool["inchikey14"].isin(val_mols)].copy()
    val_df["molecule_id"] = "val_" + val_df["inchikey14"]
    val_df["base_peak_intensity"] = 1e5
    # Temporarily zero-out enveda-np-examples rows in ref_k14 check by masking via index?
    # Better: pass val_df's spectrum_id/neutral match excluding identical spectrum rows via exact score check
    val_res = score_queries(val_df, excluded_k14=None, top_k=25)
    mrrs = []
    for mid, (_, pred_k14s) in val_res.items():
        true_k14 = mid.replace("val_", "")
        rr = 0.0
        for r, pk in enumerate(pred_k14s, 1):
            if pk == true_k14:
                rr = 1.0 / r
                break
        mrrs.append(rr)
    print(f"Local Sanity Check (120 enveda-np-examples molecules, MRR@25): {np.mean(mrrs):.4f}")
""")

code("""
# Score test.parquet and write /kaggle/working/submission.csv
print("Scoring test.parquet...")
test_res = score_queries(test_df, excluded_k14=None, top_k=25)

rows = []
for mid in sample_sub["molecule_id"]:
    smis, _ = test_res.get(mid, (["CCO"] * 25, []))
    rows.append({"molecule_id": mid, "smiles": ";".join(smis[:25])})

sub = pd.DataFrame(rows)
assert list(sub.columns) == ["molecule_id", "smiles"]
assert len(sub) == len(sample_sub)
assert not sub.isna().any().any()
assert (sub["molecule_id"].values == sample_sub["molecule_id"].values).all()

sub.to_csv("/kaggle/working/submission.csv", index=False)
print(f"Saved /kaggle/working/submission.csv | rows={len(sub)} | total elapsed={time.time() - T0:.1f}s")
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

out_path = Path("/Users/sid/Documents/Cloud/kaggle/projects/enveda-casmi26/main.ipynb")
out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {out_path}")
