"""Structure-disjoint CV ablation harness for Enveda CASMI 2026 (pinned RDKit 2026.03.3 InChIKey14 MRR@25).

Evaluates held-out natural product / Enveda validation molecules strictly unseen by the reference library:
  Stage 1: Experimental Cosine + Analog CSR Only
  Stage 2: + NP Knowledge Table / PubChem / casmi26-v2-pool Priors
  Stage 3: + Neural RRF Fusion (Fold-Safe FPNet + Spec2FPNet + SpectrumCandidateModel)
  Stage 4: + Sparse 2-Hop Transductive Congener Molecular Network (cos >= 0.60, lam=0.35)
  Stage 5: + FRNet (Ranks 3-25) & Experimental Overlay Rank-1 Lock

Usage:
  python3 eval_cv.py --n-mols 180 --eval-libs enveda-np-examples enveda-180
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26_pipeline import (
    ADDUCT_OFFSETS,
    build_reference_library,
    canonical_ik14,
    find_file,
    load_optional_models,
    load_unified_candidate_pool,
    run_pipeline,
)


def score_predictions(preds: dict[str, tuple[list[str], list[str]]], val_df: pd.DataFrame) -> dict[str, float]:
    truth = {}
    for mid, grp in val_df.groupby("molecule_id"):
        smi = str(grp["normalized_smiles"].iloc[0])
        ik = canonical_ik14(smi) or str(grp["inchikey14"].iloc[0])[:14]
        truth[mid] = ik

    rrs, top1, top5, top25 = [], [], [], []
    for mid, true_k in truth.items():
        pred_smis, _ = preds.get(mid, ([], []))
        rank_hit = None
        seen = set()
        for r, smi in enumerate(pred_smis[:25], start=1):
            ck = canonical_ik14(smi)
            assert ck not in seen, f"Duplicate canonical ik14 emitted for {mid}: {ck}"
            if ck:
                seen.add(ck)
            if ck == true_k and rank_hit is None:
                rank_hit = r
        rrs.append(1.0 / rank_hit if rank_hit is not None else 0.0)
        top1.append(1.0 if rank_hit == 1 else 0.0)
        top5.append(1.0 if (rank_hit is not None and rank_hit <= 5) else 0.0)
        top25.append(1.0 if rank_hit is not None else 0.0)

    return {
        "n_mols": len(truth),
        "mrr25": round(float(np.mean(rrs)), 4),
        "top1": round(float(np.mean(top1)), 4),
        "top5": round(float(np.mean(top5)), 4),
        "top25": round(float(np.mean(top25)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mols", type=int, default=150)
    ap.add_argument("--eval-libs", nargs="+", default=["enveda-np-examples", "enveda-180"])
    ap.add_argument("--include-massbank", action="store_true")
    ap.add_argument("--out", type=str, default="working/cv_ablation.json")
    args = ap.parse_args()

    train_path = find_file("train.parquet")
    assert train_path is not None, "train.parquet not found in ./data or /kaggle/input!"

    cols = [
        "ingest_lib", "inchikey14", "normalized_smiles", "adduct",
        "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
    ]
    import pyarrow.parquet as pq
    schema_cols = set(pq.ParquetFile(train_path).schema.names)
    use_cols = [c for c in cols if c in schema_cols]
    train_df = pd.read_parquet(train_path, columns=use_cols)
    if "collision_energy_ev" not in train_df.columns:
        train_df["collision_energy_ev"] = np.nan
    train_df = train_df[train_df["adduct"].isin(ADDUCT_OFFSETS)].reset_index(drop=True)

    # Select structure-disjoint validation molecules from eval-libs (fallback to deterministic ik14 fold-0)
    ev_mask = train_df["ingest_lib"].isin(args.eval_libs)
    if ev_mask.sum() == 0:
        print(f"[Warn] None of {args.eval_libs} found; falling back to canonical_ik14 fold-0 holdout!")
        iks_all = train_df["inchikey14"].astype(str).str[:14]
        ev_mask = iks_all.map(lambda k: int(hashlib.md5(k.encode()).hexdigest()[:8], 16) % 5 == 0)

    ev_iks = train_df.loc[ev_mask, "inchikey14"].astype(str).str[:14].drop_duplicates().head(args.n_mols).tolist()
    ev_ik_set = set(ev_iks)

    # Strict S2 leakage barrier: remove ALL rows belonging to eval structures from reference library!
    ref_train_df = train_df[~train_df["inchikey14"].astype(str).str[:14].isin(ev_ik_set)].reset_index(drop=True)
    val_df = train_df[train_df["inchikey14"].astype(str).str[:14].isin(ev_ik_set)].copy()
    val_df["molecule_id"] = "cv_" + val_df["inchikey14"].astype(str).str[:14]
    val_df["base_peak_intensity"] = 1e5

    assert set(ref_train_df["inchikey14"].astype(str).str[:14]).isdisjoint(ev_ik_set), "Structure leakage detected!"
    print(f"Structure-disjoint CV panel: {val_df['molecule_id'].nunique()} molecules ({len(val_df)} spectra)")
    print(f"Reference train split: {len(ref_train_df):,} spectra (0 shared InChIKey14)")

    models_full = load_optional_models()
    cand_pool = load_unified_candidate_pool()
    ref_db = build_reference_library(ref_train_df, include_massbank=args.include_massbank)

    # Empty pool / empty neural dict for clean stage ablations
    empty_pool = {"masses": np.empty(0), "ik14": np.empty(0), "smiles": np.empty(0), "raw_idx": np.empty(0, dtype=np.int32), "prior": np.empty(0), "pool_fp_mmap": None, "ik_to_smiles": {}}
    no_models = {k: None for k in models_full}

    stages = [
        ("1_cosine_analog_only", ref_db, empty_pool, no_models, False, False),
        ("2_plus_np_pubchem_pool", ref_db, cand_pool, no_models, False, False),
        ("3_plus_neural_rrf", ref_db, cand_pool, models_full, False, False),
        ("4_plus_congener_network", ref_db, cand_pool, models_full, True, False),
        ("5_full_with_frnet", ref_db, cand_pool, models_full, True, True),
    ]

    results = {}
    for name, rdb, cpool, mods, use_net, use_fr in stages:
        preds, timings = run_pipeline(
            val_df, rdb, cpool, mods,
            top_k=25, exclude_self_prefix="cv_",
            enable_network=use_net, enable_frnet=use_fr, ppm_cal=0.0,
        )
        metrics = score_predictions(preds, val_df)
        metrics["timings_s"] = timings
        results[name] = metrics
        print(f"[{name}] MRR@25={metrics['mrr25']:.4f} | Top1={metrics['top1']:.4f} | Top5={metrics['top5']:.4f} | Top25={metrics['top25']:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved ablation summary to {out_path}")


if __name__ == "__main__":
    main()
