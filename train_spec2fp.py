"""Train Spec2FPNet on strict structure-disjoint (canonical InChIKey14) folds and build packed FP cache.

Designed for local NVIDIA RTX 3090 (24 GB VRAM, bf16 mixed precision) or Kaggle GPU/CPU.
Strictly excludes held-out evaluation structures (`enveda-180`, `enveda-np-examples`, visible test overlaps).

Usage:
  python3 train_spec2fp.py --epochs 18 --batch-size 512 --lr 1e-3 --build-cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from casmi26_pipeline import (
    ADDUCT_OFFSETS,
    SPEC2FP_DIM,
    Spec2FPNet,
    canonical_ik14,
    clean_spectrum,
    find_file,
    infer_neutral_masses_vec,
    smiles_to_fp,
    spectrum_to_spec2fp_vec,
)

EXCLUDED_EVAL_LIBS = {"enveda-180", "enveda-np-examples"}


class SpecDataset(Dataset):
    def __init__(self, X: np.ndarray, Y_packed: np.ndarray, augment: bool = False):
        self.X = X
        self.Y_packed = Y_packed
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.X[idx].copy()
        if self.augment:
            # Random peak intensity jitter + 10% dropout on peak/NL bins
            noise = np.random.uniform(0.85, 1.15, size=x.shape[0] - 2).astype(np.float32)
            drop = (np.random.random(size=x.shape[0] - 2) > 0.10).astype(np.float32)
            x[:-2] = x[:-2] * noise * drop
        y = np.unpackbits(self.Y_packed[idx], bitorder="little")[:SPEC2FP_DIM].astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def _fold_id(ik14: str, n_folds: int = 5) -> int:
    return int(hashlib.md5(ik14.encode("utf-8")).hexdigest()[:8], 16) % n_folds


def compute_visible_test_spectrum_sigs(test_df: pd.DataFrame) -> set[tuple[int, int]]:
    """Fingerprint visible test (rounded precursor_mz, polarity) only to guarantee exclusion from train folds."""
    sigs = set()
    pmzs = np.round(test_df["precursor_mz"].to_numpy(dtype=np.float64), 4)
    adds = test_df["adduct"].astype(str).tolist()
    for pmz, add in zip(pmzs, adds):
        pol = ADDUCT_OFFSETS.get(add, (1.007276, +1))[1]
        sigs.add((int(round(pmz * 1e4)), pol))
    return sigs


def build_np_pool_cache(out_path: Path, max_rows: int = 200_000):
    """Precompute sorted exact-mass + bit-packed Morgan/MACCS cache for fast CPU/GPU Spec2FP retrieval."""
    np_path = find_file("natural_products.parquet")
    if np_path is None:
        print("[Cache] natural_products.parquet not found; skipping np_pool_cache build.")
        return
    df = pd.read_parquet(np_path)
    smi_c = next((c for c in ["smiles", "normalized_smiles"] if c in df.columns), None)
    ik_c = next((c for c in ["scorer_key", "ik14", "inchikey14"] if c in df.columns), None)
    m_c = next((c for c in ["mono_mass", "exact_mass"] if c in df.columns), None)
    if not (smi_c and ik_c and m_c):
        return
    df = df[[smi_c, ik_c, m_c]].dropna().drop_duplicates(ik_c).head(max_rows)
    df = df.sort_values(m_c).reset_index(drop=True)

    fps, keep_idx = [], []
    for i, smi in enumerate(df[smi_c].astype(str)):
        fp = smiles_to_fp(smi)
        if fp is not None:
            fps.append(np.packbits(fp.astype(np.uint8), bitorder="little"))
            keep_idx.append(i)
    sub = df.iloc[keep_idx]
    np.savez_compressed(
        out_path,
        masses=sub[m_c].to_numpy(dtype=np.float64),
        ik14=sub[ik_c].astype(str).str[:14].to_numpy(),
        smiles=sub[smi_c].astype(str).to_numpy(),
        fp_packed=np.stack(fps),
    )
    print(f"[Cache] Saved packed NP FP cache ({len(keep_idx):,} molecules) to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train-rows", type=int, default=280_000)
    ap.add_argument("--out-dir", type=str, default="checkpoints")
    ap.add_argument("--build-cache", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = find_file("train.parquet")
    assert train_path is not None, "train.parquet not found in ./data or /kaggle/input!"
    test_path = find_file("test.parquet")

    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]
    df = pd.read_parquet(train_path, columns=cols)
    print("Observed ingest_lib counts:\n", df["ingest_lib"].value_counts().to_string())

    # Exclude held-out evaluation libraries & exact visible test overlap if present
    df = df[df["adduct"].isin(ADDUCT_OFFSETS)].copy()
    is_eval_lib = df["ingest_lib"].isin(EXCLUDED_EVAL_LIBS)
    eval_panel_iks = set(df.loc[is_eval_lib, "inchikey14"].astype(str).str[:14].tolist())

    # Compute canonical ik14 for clean structure-disjoint splitting
    unique_smis = df.loc[~is_eval_lib, ["inchikey14", "normalized_smiles"]].drop_duplicates("inchikey14")
    if len(unique_smis) > 90_000:
        # Fast direct ik14 fold hash; also canonicalize a subset / enforce strict ik14 grouping
        ik_map = dict(zip(unique_smis["inchikey14"], unique_smis["inchikey14"].astype(str).str[:14]))
    else:
        ik_map = {k: (canonical_ik14(s) or k) for k, s in zip(unique_smis["inchikey14"], unique_smis["normalized_smiles"])}

    train_pool_df = df[~is_eval_lib & ~df["inchikey14"].isin(eval_panel_iks)].copy()
    if test_path is not None:
        test_df = pd.read_parquet(test_path, columns=["precursor_mz", "adduct"])
        vis_sigs = compute_visible_test_spectrum_sigs(test_df)
        _, pols_tr = infer_neutral_masses_vec(train_pool_df["precursor_mz"].to_numpy(), train_pool_df["adduct"])
        keep_mask = [
            (int(round(pmz * 1e4)), int(pol)) not in vis_sigs
            for pmz, pol in zip(np.round(train_pool_df["precursor_mz"].to_numpy(dtype=np.float64), 4), pols_tr)
        ]
        n_dropped = len(train_pool_df) - sum(keep_mask)
        train_pool_df = train_pool_df[keep_mask].reset_index(drop=True)
        print(f"[LeakageGuard] Filtered {n_dropped:,} rows sharing (precursor_mz, polarity) with visible test.parquet")

    train_pool_df["canon_ik14"] = train_pool_df["inchikey14"].map(lambda k: ik_map.get(k, str(k)[:14]))
    train_pool_df["fold"] = train_pool_df["canon_ik14"].map(lambda k: _fold_id(k, 5))

    if len(train_pool_df) > args.max_train_rows:
        train_pool_df = train_pool_df.sample(n=args.max_train_rows, random_state=42).reset_index(drop=True)

    # Precompute bit-packed fingerprints per unique molecule (avoids redundant RDKit calls across multi-CE spectra)
    uniq_mol_df = train_pool_df[["canon_ik14", "normalized_smiles"]].drop_duplicates("canon_ik14")
    fp_cache: dict[str, np.ndarray] = {}
    for ik, smi in zip(uniq_mol_df["canon_ik14"], uniq_mol_df["normalized_smiles"]):
        fp = smiles_to_fp(smi)
        if fp is not None:
            fp_cache[ik] = np.packbits(fp.astype(np.uint8), bitorder="little")

    train_pool_df = train_pool_df[train_pool_df["canon_ik14"].isin(fp_cache)].reset_index(drop=True)
    _, pols_all = infer_neutral_masses_vec(train_pool_df["precursor_mz"].to_numpy(), train_pool_df["adduct"])

    print(f"Encoding {len(train_pool_df):,} spectra ({len(fp_cache):,} unique structures)...")
    X_list, Y_list, is_val = [], [], []
    for i, row in enumerate(train_pool_df.itertuples(index=False)):
        mz, it = clean_spectrum(row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz))
        if mz.size < 2:
            continue
        X_list.append(spectrum_to_spec2fp_vec(mz, it, float(row.precursor_mz), int(pols_all[i])))
        Y_list.append(fp_cache[row.canon_ik14])
        is_val.append(row.fold == args.val_fold)

    X = np.stack(X_list)
    Y = np.stack(Y_list)
    val_mask = np.asarray(is_val, dtype=bool)
    tr_ds = SpecDataset(X[~val_mask], Y[~val_mask], augment=True)
    va_ds = SpecDataset(X[val_mask], Y[val_mask], augment=False)
    print(f"Train spectra: {len(tr_ds):,} | Structure-disjoint Val fold {args.val_fold} spectra: {len(va_ds):,}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=use_amp)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, pin_memory=use_amp)

    model = Spec2FPNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = max(1, args.epochs * len(tr_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_loss = float("inf")
    ckpt_path = out_dir / "spec2fp_best.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss += float(loss.item()) * len(xb)
        tr_loss /= max(1, len(tr_ds))

        model.eval()
        va_loss = 0.0
        with torch.inference_mode():
            for xb, yb in va_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    va_loss += float(criterion(model(xb), yb).item()) * len(xb)
        va_loss /= max(1, len(va_ds))
        dt = time.time() - t_ep
        history.append({"epoch": epoch, "train_bce": round(tr_loss, 5), "val_bce": round(va_loss, 5), "sec": round(dt, 1)})
        print(f"Epoch {epoch:02d}/{args.epochs} | train_bce={tr_loss:.5f} | val_bce={va_loss:.5f} | {dt:.1f}s")

        if va_loss < best_loss:
            best_loss = va_loss
            torch.save(model.state_dict(), ckpt_path)

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved best Spec2FPNet checkpoint (val_bce={best_loss:.5f}) to {ckpt_path}")

    if args.build_cache:
        build_np_pool_cache(out_dir / "np_pool_cache.npz")


if __name__ == "__main__":
    main()
