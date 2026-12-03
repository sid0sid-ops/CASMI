# Enveda CASMI 2026 — Small Molecule Identification from MS/MS

Hybrid multi-stage pipeline and reproducible experimentation workspace for the [Enveda CASMI 2026 Kaggle Competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (**MRR@25**, pinned **RDKit `2026.03.3`** tautomer-canonical `InChIKey14`, 9-hour offline submission limit).

## Why Train Locally on RTX 3090 + Submit Offline on Kaggle
Kaggle's free `NvidiaTeslaT4` GPU queue can wait hours (up to ~24h during peak sprints), whereas Kaggle **CPU kernels start immediately** and RTX 3090 (**24 GB VRAM**, `bf16` tensor cores) trains and evaluates models in minutes locally.

The workflow here splits heavy GPU work from lightweight Kaggle submission:
1. **Desktop (RTX 3090):** Run structure-disjoint CV (`eval_cv.py`), train `Spec2FPNet` (`train_spec2fp.py`), and precompute candidate fingerprint caches.
2. **Optional Checkpoint Upload:** Upload only your compact `checkpoints/spec2fp_best.pt` (~20 MB) as a private Kaggle dataset (`kaggle datasets create`).
3. **Kaggle Offline Notebook:** Compile `casmi26_pipeline.py` into `casmi26_submission.ipynb` via `build_notebook.py`, push with `enable_internet: false`, and submit `submission.csv`.

---

## Repository Structure

```text
Enveda-CASMI-2026/
├── AGENTS.md                   # Engineering, metric & zero-leakage CV rules
├── casmi26_pipeline.py         # Jupytext (# %%) modular inference + RRF fusion pipeline
├── build_notebook.py           # Compiles casmi26_pipeline.py -> casmi26_submission.ipynb
├── casmi26_submission.ipynb    # Compiled nbformat v4.5 notebook for Kaggle
├── train_spec2fp.py            # Structure-disjoint Spec2FPNet trainer (bf16/fp16) + NP cache
├── eval_cv.py                  # Stage-by-stage S2 InChIKey14 MRR@25 ablation harness
├── kernel-metadata.json        # Kaggle offline notebook config (v4)
├── requirements-desktop.txt    # Pinned rdkit==2026.3.3 & desktop Python dependencies
├── docs/                       # Competition notes & SOTA blueprints
├── scripts/
│   └── setup_desktop_3090.sh   # One-shot RTX 3090 venv + Kaggle dataset download
└── versions/
    ├── v1_cpu_baseline/        # Phase 1: Exact Spectral Entropy + Sparse CSR + LOTUS prior
    ├── v2_gpu_spectral_analog/ # Phase 2: T4 GPU spectral analog expansion script
    ├── v3_hybrid_frnet/        # Phase 3: Overlay + SpecScorer + Congener Net + FRNet
    └── v11_hardened_cpu/       # Phase 4: Full-Capacity Hardened CPU Engine + Multi-Model RRF + FRNet + GLACIER/ICEBERG + UNIQ
```

---

## Version & Score Log

| Version | Pipeline Summary | Local Validation (MRR@25) | Public LB | Kaggle Notebook |
|---|---|---:|---:|---|
| **v1 (`59241057`)** | Spectral Entropy + Sparse CSR Analogs + LOTUS Mass Prior | — | **0.133** | `sid0sid/enveda-casmi26-spectral-and-np-baseline` |
| **v2** | GPU T4 Spectral Cosine + Multi-Energy Aggregation | — | Queued | `sid0sid/enveda-casmi26-gpu-spectral-analog-baseline` |
| **v3 (`59243446`)** | MassBank (139k) + Pool (717k) + `SpecScorer` + Congener Net + `FRNet` (Ranks 3–25) | **0.3006** (40 mols) | **0.191** | `sid0sid/enveda-casmi26-sota-v3-hybrid-frnet` |
| **v4 (`59245895`)** | Fold-Safe `FPNet` + `SpecScorer` RRF + `FRNet` | **0.1592** (30 mols) | **0.192** | `sid0sid/enveda-casmi26-v4-rrf-fpnet-frnet` |
| **v11 (`Hardened CPU`)** | All-core `Engine 1` (`Library` Numba cache + `Pool` + `derive.py` + `FPNet` bank + 93-feat `LightGBM RankerBag`) + NIST-Clean `MassBank`+`GNPS` Overlay + Triple Neural (`v1`+`x1full`+`v2`) + `N-1c` Network + `LOTUS`/`VT0` + `FRNet 3–25` + Budgeted `GLACIER`/`ICEBERG` + `UNIQ 1.1` | Running on Kaggle CPU | Pending | `sid0sid/enveda-casmi26-v11-hardened-cpu` |

---

## Quickstart on Local Desktop (NVIDIA RTX 3090, 24 GB VRAM)

> **Security Note:** Never commit `~/.kaggle/kaggle.json`, `~/.kaggle/access_token`, or `.env` files to git. `.gitignore` blocks all credentials, checkpoints, parquet files, and CSV submissions.

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/sid0sid-ops/Enveda-CASMI-2026.git
cd Enveda-CASMI-2026

# Place your Kaggle token at ~/.kaggle/access_token or ~/.kaggle/kaggle.json (chmod 600)
chmod +x scripts/setup_desktop_3090.sh
./scripts/setup_desktop_3090.sh
source .venv/bin/activate
```

`setup_desktop_3090.sh` installs `torch` with CUDA support, pins **`rdkit==2026.3.3`**, downloads competition parquet files (`train.parquet`, `test.parquet`, `sample_submission.csv`), MassBank harmonized spectra, NP Knowledge Table, `casmi26-v2-pool`, `casmi26-v3-models`, `casmi26-fold-safe-fpnet`, `casmi-spectrum-model-v1`, `casmi26-fr3to25-clean`, and only the compact aligned `pool_*.npy` priors (~6 MB) instead of the 70 GB raw fingerprint shards.

### 2. Train `Spec2FPNet` & Build NP Fingerprint Cache (RTX 3090)
```bash
# Uses CUDA bf16 mixed precision + structure-disjoint InChIKey14 folds
# Strictly excludes enveda-180, enveda-np-examples, and visible test spectrum signatures
python train_spec2fp.py --epochs 18 --batch-size 512 --lr 1e-3 --build-cache
```
Outputs:
- `checkpoints/spec2fp_best.pt`
- `checkpoints/np_pool_cache.npz`
- `checkpoints/train_history.json`

### 3. Run Structure-Disjoint CV Ablations
```bash
python eval_cv.py --n-mols 180 --include-massbank
```
Prints MRR@25, Top-1, Top-5, and Top-25 across all five stages without identity leakage (`assert set(train_ik14).isdisjoint(eval_ik14)`).

### 4. Generate & Verify Local Submission (`working/submission.csv`)
```bash
# Run full v12 multi-engine pipeline cleanly on RTX 3090 CUDA GPU (auto-detects GPU):
python versions/v12_hardened_cpu/casmi26_v12_cpu.py
```
On your RTX 3090, `V1FE` (`casmi26-v4b-models`), `Engine 2`, `PubChem 105.9M`, `GLACIER`/`ICEBERG`, Quad Neural `V2`, `FRNet`, `Parallax`, `UNIQ 1.1`, and `E180X` all run with automatic CUDA acceleration!

---

## Submitting to Kaggle (Fast CPU Commit, Zero Queue Wait)

1. Edit `versions/v12_hardened_cpu/casmi26_v12_cpu.py` (never edit `.ipynb` JSON manually).
2. Recompile the Kaggle notebook and verify `nbformat` JSON:
   ```bash
   python build_notebook.py --src versions/v12_hardened_cpu/casmi26_v12_cpu.py --out versions/v12_hardened_cpu/casmi26_v12_cpu.ipynb
   ```
3. *(Optional)* Upload your RTX 3090 trained `checkpoints/spec2fp_best.pt` as a private Kaggle dataset and add its slug to `dataset_sources` in `versions/v12_hardened_cpu/kernel-metadata.json`.
4. Push & monitor cleanly from terminal:
   ```bash
   kaggle kernels push -p versions/v12_hardened_cpu
   kaggle kernels status sid0sid/enveda-casmi26-v12-full-capacity-cpu
   ```
5. Once `KernelWorkerStatus.COMPLETE`, submit the committed output:
   ```bash
   kaggle competitions submit \
     -c enveda-CASMI26-molecule-id-mass-spectra \
     -k sid0sid/enveda-casmi26-v12-full-capacity-cpu \
     -v 1 \
     -f submission.csv \
     -m "v12: V1FE + Engine2 + PubChem105M + GLACIER/ICEBERG + QuadNeuralV2 + Parallax + UNIQ1.1 + E180X"
   ```

## Competition & Leakage Rules Check
- **Pinned RDKit:** `2026.03.3` tautomer-canonicalized `InChIKey14` (`Chem.RemoveStereochemistry` -> `TautomerEnumerator().Canonicalize` -> `MolToInchiKey()[:14]`).
- **Two-Mode Guard:** Hidden Kaggle reruns (`KAGGLE_IS_COMPETITION_RERUN` or changed `test.parquet` `spectrum_id` MD5) always execute `RUN_FULL=True`.
- **No NIST / Internet Disabled:** Every dataset and pretrained checkpoint attached in `kernel-metadata.json` uses open-source / competition-compliant non-NIST data (`enable_internet: false`).
