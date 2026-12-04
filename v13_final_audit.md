# Enveda CASMI 2026 — v13 Final Audit, Kaggle Submission & v14 Diagnosis

**Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (`MRR@25` on `InChIKey14`, RDKit `2026.03.3`, internet off, 9h cap)  
**GitHub Commit (`origin/main`):** `5c78338` (clean `v13` CPU + GPU codebase, tests, and CV suite)  
**Remaining Daily Kaggle Submissions:** `3` of `5` reserved for `v14`

---

## 1. Kaggle Public Leaderboard & Submission Decision

| Ref | Version / Kernel | Status | Public LB | Decision |
|---|---|---|---|---|
| `59241057` | `v1` Spectral Entropy + CSR + LOTUS | Complete | `0.133` | Baseline |
| `59243446` | `v3` Overlay + SpecScorer + Congener + FRNet | Complete | `0.191` | Historical |
| `59245895` | `v4` Fold-Safe FPNet + SpecScorer + FRNet | Complete | `0.192` | Historical |
| `59266738` | `v11` Hardened CPU | Complete | `0.280` | Historical |
| `59298187` | `v12` Hardened CPU baseline | Complete | `0.391` | Predecessor (`4` chemical audit failures) |
| **`59320917`** | **`sid0sid/enveda-casmi26-v13-gpu` (v1)** | **Complete** | **`0.416`** | **Primary Verified Submission (`+0.025` over `v12`)** |
| *(Held)* | `sid0sid/enveda-casmi26-v13-cpu` (v1) | Kernel Complete (`8.00h`) | — | **Held back:** `99.5%` Rank-1 agreement (`398/400`) with `v13-gpu` but lower Stage 4 ICEBERG (`321/371`) & Stage 6 (`246/400`) coverage; reserves all `3` remaining daily slots for `v14`. |

---

## 2. Four-Run Benchmark & ScientificGuard Audit (`400` Test Mols / `1,213` MS2 Spectra)

Source: [v13_all_runs_benchmark.json](file:///c:/Users/Siddharth%20Tripathi/Documents/Kaggle/Enveda-CASMI-2026/working/v13_all_runs_benchmark.json) and pairwise comparison (`v13_cpu_kaggle` vs `v13_gpu_kaggle`).

| Metric | `v13_gpu_local` (RTX 3090) | `v13_cpu_local` (16 threads) | `v13_gpu_kaggle` (T4 GPU) | `v13_cpu_kaggle` (4 vCPU) |
|---|---:|---:|---:|---:|
| Wall Time (`s`) | `4,296.2s` | `7,903.3s` | **`7,801.7s` (`2.17h`)** | `28,807.9s` (`8.00h`) |
| Stage 2 (`Engine 2`) | `495.6s` (`400/400`) | `512.6s` (`400/400`) | `994.4s` (`400/400`) | `1,285.7s` (`400/400`) |
| Stage 3 (`PubChem 105.9M`) | `1,112.6s` (`400/400`) | `1,218.5s` (`400/400`) | `2,830.7s` (`400/400`) | `3,686.4s` (`400/400`) |
| Stage 4 `GLACIER` | `366/366` (+`2` N1A) | `366/366` (+`2` N1A) | **`366/366`** (+`2` N1A) | `366/366` (+`2` N1A) |
| Stage 4 `ICEBERG` | `371/371` (`1,614.1s`) | `371/371` (`5,016.8s`) | **`371/371` (`2,050.5s`)** | `321/371` (`20,707.3s`, budget stop) |
| Stage 5 (`MassBank+GNPS`) | `219.8s` (`Rank-1=0`) | `181.0s` (`Rank-1=0`) | `375.3s` (`Rank-1=0`) | `482.6s` (`Rank-1=0`) |
| Stage 6 (`Neural V2 + Spec2FPNet`) | `400/400` (`147.4s`, `1204`) | `400/400` (`111.4s`, `1201`) | **`400/400` (`183.3s`, `1210`)** | `246/400` (`197.6s`, `737`) |
| Stage 7 (`FRNet` / `Parallax` swaps) | `41.5s` / `155` | `28.3s` / `161` | `51.4s` / `158` | `72.3s` / `100` |
| `Stage 8d` (`dedup_ik14`) | `77` | `77` | `77` | `141` |
| Hard Failures / Radicals / Salts | `0` / `0` / `0` | `0` / `0` / `0` | **`0` / `0` / `0`** | `0` / `0` / `0` |
| `ETKDGv3` 3D Checks Passed | `1,200 / 1,200` | `1,200 / 1,200` | **`1,200 / 1,200`** | `1,200 / 1,200` |
| Soft Warnings (`GuardAudit`) | `12` | `12` | `15` (summary: `29` tags) | `17` (summary: `33` tags) |
| Rank-1 `timsTOF 15 ppm` & E180X Tier A | `400/400` (`100%`) | `400/400` (`100%`) | **`400/400` (`100%`)** | `400/400` (`100%`) |
| Rank-1 Agreement vs. `v12` (`0.391`) | `394/400` (`0.9850`) | `394/400` (`0.9850`) | `397/400` (`0.9925`) | `397/400` (`0.9925`) |
| Top-5 / Top-25 Jaccard vs. `v12` | `0.8078` / `0.7468` | `0.8127` / `0.7448` | `0.7999` / `0.7428` | `0.7859` / `0.7187` |

- **ScientificGuard Validation (`tests/test_scientific_guard.py`):** `12/12` tests pass (`Ge/Sn` allowlist, radical `[SH+]([O-])`, `[2H]` canonical idempotency, salt vs quat/betaine, stereo-preserving tautomer enum, `ETKDGv3` 3D plausibility, timsTOF `-1.5 ppm` context, overflow retry).
- **Zero-Leakage Disjoint MassBank CV (`scripts/eval_v13_spec2fp_cv.py`, `n=110`):** `v12_quad_base` `MRR@25=0.58733` (`Top1=0.39091`) -> `+spec2fp_0.10` **`MRR@25=0.60539 (+0.01806)`**, **`Top1=0.42727 (+0.03636)`**, `Top5=0.85455`, `Top25=0.98182` (`spec2mol_r` hurt `-0.0107` in `eval_v13_cv.py` and was excluded).

---

## 3. Empirical Bottlenecks & Data Audit for `v14`

1. **Test Set Adduct & Pool Bias ([test.parquet](file:///c:/Users/Siddharth%20Tripathi/Documents/Kaggle/Enveda-CASMI-2026/data/competition/test.parquet), [submission.csv](file:///c:/Users/Siddharth%20Tripathi/Documents/Kaggle/Enveda-CASMI-2026/working/v13_gpu_kaggle/submission.csv)):**
   - `400/400` (`100%`) test molecules are `timsTOF`, split across `[M+H]+` (`325`, `81.25%`), `[M-H]-` (`59`), `[M+CH2O2-H]-` (`6`), `[M+Na]+` (`7`), `[M+NH4]+` (`3`) — meaning **`75/400` (`18.75%`) are negative-mode or non-protonated adducts**.
   - In `v13_gpu_kaggle`, **`400/400` Rank-1 predictions came from `pool_meta`** (while `379/400` rows contained non-`pool_meta` PubChem/NP candidates in Top-25), indicating strong pool-prior dominance over OOV PubChem candidates.
   - `380/400` (`95%`) rows share the same molecular formula between Rank-1 and Rank-2 (median R1–R2 Morgan2 Tanimoto `0.466`), confirming Rank-1 vs Rank-2 is predominantly an **isomer separation** problem.
2. **Empirical Signed `timsTOF` Drift (`train.parquet`, `n=1,154,969` `timsTOF` rows):**
   - Exact proton mass `_PR=1.00727645` gives `Orbitrap [M+H]+` median `+0.003 ppm`, while `timsTOF` drift is adduct-dependent: `[M+H]+` **`+2.192 ppm`** (`enveda-np-examples`: `+2.003`), `[M+Na]+` `+0.990 ppm` (`+1.580`), `[M-H]-` `+0.799 ppm` (`+0.557`), `[M+NH4]+` `-0.045 ppm` (`+0.421`), `[M+CH2O2-H]-` `+0.197 ppm` — whereas `V1FE` Stage 1 uses `0.0 ppm` and Stages 5/8a apply a fixed `-1.5 ppm`.
3. **Absent Columns (`Do Not Build`):** Both `train.parquet` and `test.parquet` lack retention time (`RT`/`RI`) and ion mobility (`CCS`).
4. **High-Leverage Unused Local Assets & Bottlenecks:**
   - `Stage 7a` (`FRNet`, `val_mrr=0.8892`) locks out Ranks 1–3 (`cur[3:25]`) and `Stage 7b` (`Parallax`) yielded `top1_moves=0`.
   - `Stage 5` spent `375.3s` (T4) / `482.6s` (CPU) for `confirmed Rank-1=0`; `Stage 3 PubChem` consumed `2,830.7s` (36.3% of GPU runtime) on 4 vCPUs.
   - Mounted-but-unused assets ready for `v14` CV ablation: leak-free `ours_fpnet_merged_26k.pt` + `ours_fpnet_single_16k.pt`, multi-seed/negative-weighted `Spec2FPNet`, `pool_lpatent` + `pool_lpmid` (`PubMed/Patent` ratio), `np_likeness`, `pool_units.parquet` sugar/acyl losses, and a calibrated `LightGBM LambdaRank` meta-ranker over Ranks 1–25.
