# CASMI 2026 — v12 Public Score Audit (`0.391`) & Next Targets

## 1. Verified Public Leaderboard Progression
| Submission | Pipeline | Public LB | Key Notes |
|---|---|---:|---|
| `59241057` | `v1` Spectral Entropy + CSR + LOTUS | `0.133` | Baseline |
| `59243446` | `v3` Overlay + SpecScorer + Congener + FRNet | `0.191` | Early neural + FRNet |
| `59245895` | `v4` Fold-safe FPNet + SpecScorer RRF + FRNet | `0.192` | — |
| `59266738` | `v11` Hardened CPU | `0.280` | GLACIER/ICEBERG errored (`cp312` wheel mismatch); 1 radical SMILES (`m_bcd97d` rank 4) |
| `59298187` | `v12-full-capacity-cpu` | **`0.391`** | `+0.111` jump; Stage 1–3 + Quad Neural V2 (`spec2mol`) + FRNet + Parallax ran, but Stage 4 CPU starved (`17/371` ICEBERG, `132/366` GLACIER) and 1 radical SMILES remained |
| *(Not submitted)* | `v12-smiles-hardened-cpu` v1 | — | **Do not submit as-is:** `0` radicals, `400/400` Rank-1 agreement with `0.391`, **but** Stage 3 (`PubChem 105.9M`) hit the `3600s` timeout and was skipped |

---

## 2. Exact Problems Diagnosed from Logs & Comparisons

1. **Kaggle CPU `Stage 4` Starvation (`ICEBERG` 4.6% coverage, `GLACIER` 36% coverage):**
   - `enveda-casmi26-v12-full-capacity-cpu.log` (`0.391`) finished in `13,074.5s` (`3.63h` out of Kaggle's `9h` limit), leaving **>5.3 hours unused**.
   - Hardcoded `gl_budget = min(2100.0, ...)` and `ice_budget = min(2100.0, ...)` stopped `GLACIER` at `132/366` molecules (`12.86 pred/s`) and `ICEBERG` at only `17/371` molecules (`1.97 pred/s`!).
   - By contrast, RTX 3090 CUDA scored `GLACIER 366/366` in `323.1s` and `ICEBERG 371/371` in `607.7s`, shifting `mean_top5_jaccard` to `0.8661` and `mean_top25_jaccard` to `0.8460`.
   - Furthermore, Stage 4 currently builds candidates for **all** molecules including `LIB_MAX >= 0.87` locked rows (`[:60] + [:40] + [:25]`), wasting scarce CPU simulator time on already-locked Rank-1s.

2. **`Stage 3` (`PubChem 105.9M`) `3600s` Timeout Discards Checkpoints:**
   - `Stage 3` took `3408.3s` in `0.391` (`v12-full-capacity`) and exceeded `3600s` in `v12-smiles-hardened-cpu`, raising `subprocess.TimeoutExpired`.
   - Even though `pc_runner.py` saves `pc_lists.json` every 50 molecules, `TimeoutExpired` bypassed loading the partial JSON, discarding ~350+ molecules of PubChem results.

3. **SMILES Scientific Guard Caught `1` Radical in `0.391` (`v12-full-capacity`) & `1` in `0.280` (`v11`):**
   - `validate_smiles_audit.py` confirmed `0` radicals, `0` `.` salts, `0` duplicate IK14s, and `0` sanitization/round-trip failures in both local RTX 3090 `working/submission.csv` and `v12-smiles-hardened-cpu`.

4. **Unused High-Leverage Assets & Uncalibrated Mass Windows:**
   - **GPU Acceleration on Kaggle (`T4 x2`):** Running `v12` with `enable_gpu: true` eliminates both `Stage 4` starvation (`10–50x` faster GLACIER/ICEBERG) and `Stage 3` slowness (if queued early). On CPU-only, reallocating the unused `5.3h` budget (`gl_budget ~ 4500s`, `ice_budget ~ 8500s`, `st3_budget = 4800s`) and filtering `LIB_MAX < 0.87` + `top_n=30` recovers far more ICEBERG/GLACIER coverage immediately.
   - **Pretrained & Local Models Currently Unused in `v12`:**
     - `data/v4g/casmi26-spec2mol-r/` (`spec2mol_r.pt`)
     - `data/v4g/hengck23-dreams-enveda-casmi26/` (`DreaMS`)
     - `data/fpnet/fpnet_fold0..4.pt` (only `fpnet_full1.pt` loaded in Stage 1; `fpnet_fold1..4` from `casmi26-fold-safe-fpnet` can be attached/ensembled)
     - Local RTX 3090 `checkpoints/spec2fp_best.pt` (`val_bce=0.08460`)
   - **Mass Calibration (`-1.5 ppm` timsTOF drift) & `APRIOR`:** Currently applied only in Stage 5 and Stage 8a (`VT0`), not in Stage 1 (`ppm_cal=0.0`), Stage 2, or Stage 3.

---

## 3. Recommended Next Targets (Ranked by ROI & Speed)

1. **Target 1 (Immediate Fast Win — CPU Budget & Timeout Fix, `v13`):**
   - Catch `subprocess.TimeoutExpired` in Stage 3 (preserve partial `pc_lists.json`) and raise `st3_budget` to `4800s`.
   - Reallocate Kaggle's unused `5.3h` CPU time to Stage 4 (`gl_budget ~ 4500s`, `ice_budget ~ 8500s`), skip `LIB_MAX >= 0.87` in Stage 4 simulators, and cap candidate union to top-30 per molecule so `GLACIER` reaches ~`100%` and `ICEBERG` jumps from `17/371` (`4.6%`) to `~150–250/371` on CPU — OR submit on `NvidiaTeslaT4` GPU for `100%` (`371/371`) coverage!
2. **Target 2 (High-ROI Accuracy — `DreaMS` + `spec2mol-r` + Local `Spec2FPNet` + Multi-Fold `FPNet`):**
   - Add `spec2mol-r` and your RTX 3090 `Spec2FPNet` checkpoint (uploaded as a small private Kaggle dataset) into Stage 6 Quad/Hex Neural V2 (`+0.01` to `+0.03` CV/LB potential).
   - Integrate `hengck23-dreams-enveda-casmi26` embeddings/candidates and `APRIOR` adduct likelihood + `-1.5 ppm` timsTOF calibration into Stage 1–3 mass windows.
3. **Target 3 (Local RTX 3090 Ablation Loop Before Any Submission):**
   - Benchmark every change locally on `eval_cv.py` (`enveda-180` + `enveda-np-examples`, structure-disjoint) and on full `v12` RTX 3090 inference (~51 min) to verify CV MRR@25 gains before spending a Kaggle submission slot.
