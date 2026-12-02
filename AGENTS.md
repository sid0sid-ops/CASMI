# Enveda CASMI 2026 — Agent & Desktop Engineering Rules

## Competition & Metric Invariants
- Task: Predict up to 25 ranked 2D SMILES per `molecule_id` from LC-MS/MS spectra, evaluated by **MRR@25**.
- Match identity: **RDKit `2026.03.3`** tautomer-canonicalized **InChIKey14** (first 14 chars). Never emit two SMILES with the same canonical InChIKey14 for the same `molecule_id`.
- Exact `test.parquet` columns: `spectrum_id`, `molecule_id`, `precursor_mz`, `adduct`, `ms2_mzs`, `ms2_normalized_intensities`, `ionization_mode`, `base_peak_intensity`, `collision_energy_ev`.
- Exact `train.parquet` key columns: `ingest_lib`, `inchikey14`, `normalized_smiles`, `precursor_mz`, `adduct`, `ms2_mzs`, `ms2_normalized_intensities`, `collision_energy_ev`, `ionization_mode`.
- Exact `submission.csv` schema: columns `molecule_id,smiles`, every `molecule_id` from `sample_submission.csv` present exactly once, no NaNs/empty strings, 1 to 25 valid SMILES separated by `;`.

## Critical Leakage Rule (DO NOT VIOLATE)
- NEVER score or tune hyperparameters on the visible `test.parquet` — its 400 molecules overlap with reference rows inside `train.parquet`.
- All local CV (`eval_cv.py`) and training (`train_spec2fp.py`) MUST split by unique canonical `inchikey14` (structure-disjoint), excluding `ingest_lib` values `'enveda-180'` and `'enveda-np-examples'` (plus any exact visible-test spectrum matches) from training folds when evaluating held-out Enveda / NP panels.

## Kaggle Runtime, Local Desktop & Offline Rules
- Kaggle submission notebooks run with **internet disabled** and a **9-hour** CPU/GPU cap.
- Install pinned `rdkit==2026.3.3` from the attached offline wheel on Kaggle (`metric/rdkit-2026-3-3-wheel`) or from PyPI inside your RTX 3090 virtual environment locally.
- Support two-mode execution via `CASMI_COMMIT_MODE` (`full` vs `fast`) plus automatic `KAGGLE_IS_COMPETITION_RERUN` / `TEST_SIG != VISIBLE_TEST_MD5` detection so hidden reruns always execute the full pipeline.
- Write `submission.csv` atomically (`submission.tmp.csv` -> assertions -> `os.replace`).

## Workflow & Security Rules
- Edit modular Python files (`casmi26_pipeline.py`, `train_spec2fp.py`, `eval_cv.py`), NEVER raw `.ipynb` JSON.
- Run `python3 build_notebook.py` after edits to regenerate `casmi26_submission.ipynb`.
- Never hardcode synthetic/mock predictions, credentials, Kaggle tokens, or user-specific absolute paths in code. Discover `./data/**` or `/kaggle/input/**` dynamically.
