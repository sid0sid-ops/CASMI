# Enveda CASMI 2026: Literature & SOTA Competition Strategy

**Competition:** `enveda-CASMI26-molecule-id-mass-spectra` ($50,000 USD, Featured, Medal-Eligible)  
**Deadlines:** Entry/Merger **Dec 7, 2026** | Final Submission **Dec 14, 2026**  
**Metric:** `MRR@25` on `InChIKey14` (2D atom connectivity, stereochemistry/tautomer-invariant)  
**Constraints:** Code Competition (`is_kernels_submissions_only: true`), Internet OFF, ≤ 9h CPU/GPU (`NvidiaTeslaT4` x2), 5 submissions/day. **NIST data/weights strictly prohibited.**

---

## 1. Latest Research Landscape (2024–2026)
- **MassSpecGym (NeurIPS 2024 / v1.5):** Standardized de novo, retrieval, and simulation benchmark preventing molecular scaffold/spectrum leakage.
- **DreaMS:** Self-supervised Transformer pretrained on MassIVE/GeMS unannotated spectra; strong spectral representations (host-approved).
- **MIST / MIST-CF:** Formula-guided MS/MS Transformer predicting molecular fingerprints.
- **ICEBERG & GLACIER:** Forward fragmentation/spectrum simulators trained on MassSpecGym (host-approved).
- **JESTR (Bioinformatics 2025) & GLMR (AAAI 2026):** Joint spectrum-molecule embedding & generative retrieval (permissible only with open weights trained on non-NIST data).
- **DiffMS (ICML):** Diffusion-based molecular graph generation conditioned on MS/MS spectra.

## 2. Permitted External Assets & Compliance
- **Permitted:** `train.parquet` (~2.5M spectra, ~275k structures), `MassSpecGym`, `DreaMS`, `GLACIER`/`ICEBERG`, `CFM-ID 4`, `COCONUT`, `LOTUS`, `ChEBI`, `LIPID MAPS`, `PubChem`, `MassBank`, `MoNA`, `MSnLib`, `GNPS` (including `GNPS-NIST14-MATCHES`), Zenodo `Enveda-180`.
- **Forbidden:** Proprietary NIST spectral libraries or any models/datasets derived from NIST.

## 3. Architecture Behind Top Public Scores (0.339 → 0.509 LB)
1. **Strict Validation (`S1` vs `S2`):**
   - `S1`: `enveda-np-examples` (250 natural products measured on timsTOF).
   - `S2`: Held-out `enveda-180` structures with zero public spectra (prevents overfitting to PubChem popularity priors).
2. **Multi-Channel Candidate Pool:**
   - **Class 1 (Library Match):** Cosine + Spectral Entropy similarity within `±10 ppm + 0.002 Da` across `train.parquet` + `casmi-2026-spectral-library-massbankharmonized` + `casmi26-extlib-gnps-full`.
   - **Class 2 (Mass-Shifted Analog Propagation):** Match spectra within `±200 Da` for common biochemical shifts (`±CH2`, `±OH`, `±Hexose`, `±H2`) and propagate structural Tanimoto similarity.
   - **Class 3 (Virtual Natural-Product Derivatives):** `COCONUT + LOTUS + train` pool expanded with 1-step chemical transforms (`casmi26-vt0`, 47.7M derivatives), scored in the precursor mass window.
3. **Multi-Stage Re-Ranking & Post-Processing:**
   - **Vectorized Fingerprint Scorers (`FPNet`):** `S -> z in R^6930` dot-product scoring (`casmi26-fold-safe-fpnet`, `casmi-spectrum-model-v1`), ensembled by per-molecule z-score with a self-trained scorer checkpoint on Kaggle T4 GPU.
   - **Physical / Fragment Re-Ranking:** MetFrag-lite / `FRNet` (1–2 bond cleavage + explained peak intensity), timsTOF precursor ppm penalty (`V8 = 'MASS'`), and `APRIOR` (GBDT predicting `[M+H]+` vs `[M-H]-` adduct likelihood from `enveda-180`).
   - **InChIKey-14 Deduplication + `UNIQ`:** Deduplicate stereoisomers by `InChIKey14` so all 25 slots test distinct 2D skeletons, and assign duplicated rank-1 structures to the strongest spectral match.

## 4. Two-Phase Execution Plan (Before Dec 7 / Dec 14)
1. **Phase 1 (Immediate Baseline Submission — Today):** Build a clean, fast, compliant **T4 GPU Spectral Matching + Mass-Shifted Analog Propagation + InChIKey-14 Deduplicated Baseline** notebook using `train.parquet` + `rdkit-2026-3-3-wheel` so we lock in an official entry & benchmark score before Dec 7.
2. **Phase 2 (Competitive Medal Push — Dec 2–14):**
   - Train our own **Fold-Safe Spectrum → Morgan/ECFP Fingerprint Transformer (`FPNet`)** on `enveda-180` + `pluskal_ms2` + `riken` + `gnps` on Kaggle T4 ×2 GPUs (`krun` / Kaggle Kernel) with `S1/S2` validation.
   - Combine our trained model with `COCONUT/LOTUS` + `Spectral Entropy + Analog Propagation` + `APRIOR` adduct prior + `InChIKey14` dedup + `MetFrag-lite` bond scoring to target Bronze/Silver medal range!
