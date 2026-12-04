"""Zero-Leakage Structure-Disjoint CV Ablation Harness for Enveda CASMI 2026 v13.

Two orthogonal experiments:
  1. Disjoint Neural Scorer Ablation (MassBank non-CASMI molecules strictly NOT in
     train.parquet, ranked inside full casmi26-v2-pool +-10 ppm candidates):
     Compares v12 Quad Neural (v1 + x1full + v2 + spec2mol) vs +spec2mol_r
     vs +local Spec2FPNet vs ScientificGuard filtering/retry.
  2. timsTOF Drift (-1.5 ppm vs 0.0 ppm) & Pool/PubChem Mass-Window Recall
     across real timsTOF enveda-np-examples (never trained on test.parquet).

Usage:
  .venv/bin/python scripts/eval_v13_cv.py --n-mols 300
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scientific_guard import ScientificGuard, GuardRetryRanker, canonical_ik14


def compute_nm(prec_mz: float, adduct: str, ppm_cal: float = 0.0) -> float:
    PROTON = 1.007276466621
    H2O = 18.010564684
    NH4 = 18.034374134
    NA = 22.98976928
    K = 38.96370668
    CL = 34.96885268
    FA = 46.005479
    AC = 60.021129
    table = {
        "[M+H]+": (1, PROTON),
        "[M-H]-": (1, -PROTON),
        "[M+Na]+": (1, NA - 0.00054858),
        "[M+K]+": (1, K - 0.00054858),
        "[M+NH4]+": (1, NH4 - 0.00054858),
        "[M-H2O+H]+": (1, PROTON - H2O),
        "[M-2H2O+H]+": (1, PROTON - 2 * H2O),
        "[M+Cl]-": (1, CL + 0.00054858),
        "[M+CH2O2-H]-": (1, FA - PROTON),
        "[M+FA-H]-": (1, FA - PROTON),
        "[M+C2H4O2-H]-": (1, AC - PROTON),
        "[M]+": (1, -0.00054858),
        "[M-H2O-H]-": (1, -PROTON - H2O),
    }
    if adduct in table:
        mult, off = table[adduct]
        nm = (float(prec_mz) - off) / mult
    elif str(adduct).endswith("+"):
        nm = float(prec_mz) - PROTON
    elif str(adduct).endswith("-"):
        nm = float(prec_mz) + PROTON
    else:
        return float("nan")
    return nm * (1.0 + ppm_cal * 1e-6)


def eval_rankings(ranked_lists: list[list[str]], truths: list[str]) -> dict[str, float]:
    mrr25 = top1 = top5 = top25 = 0.0
    n = max(1, len(truths))
    for cands, tru in zip(ranked_lists, truths):
        if tru in cands[:25]:
            rk = cands.index(tru) + 1
            top25 += 1.0
            mrr25 += 1.0 / rk
            if rk == 1:
                top1 += 1.0
            if rk <= 5:
                top5 += 1.0
    return {
        "n": len(truths),
        "MRR@25": round(mrr25 / n, 5),
        "Top1": round(top1 / n, 5),
        "Top5": round(top5 / n, 5),
        "Top25": round(top25 / n, 5),
    }


def run_neural_cv(n_mols: int, seed: int = 42, device: str = "cuda") -> dict:
    t0 = time.time()
    print(f"[CV-1] Loading train.parquet IK14s for zero-leakage filter...", flush=True)
    tr_iks = set()
    pf = pq.ParquetFile(ROOT / "data/competition/train.parquet")
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=["inchikey14"])
        tr_iks.update(t["inchikey14"].to_pylist())

    print(f"[CV-1] Loading pool_meta.parquet & massbank non-CASMI disjoint spectra...", flush=True)
    pm = pd.read_parquet(ROOT / "data/v4g/casmi26-v2-pool/pool_meta.parquet", columns=["key", "smiles", "mass"])
    pm_masses = pm["mass"].to_numpy(np.float64)
    pm_order = np.argsort(pm_masses, kind="mergesort")
    pm_masses = pm_masses[pm_order]
    pm_keys = pm["key"].astype(str).to_numpy()[pm_order]
    pm_smis = pm["smiles"].astype(str).to_numpy()[pm_order]
    pm_key_set = set(pm_keys)

    mb = pd.read_parquet(
        ROOT / "data/massbank/spectra.parquet",
        columns=["inchikey", "smiles", "precursor_mz", "adduct", "ion_mode", "collision_energy", "mzs", "intensities", "is_casmi_subset"],
    )
    mb = mb[~mb["is_casmi_subset"].fillna(False)].copy()
    mb["ik14"] = mb["inchikey"].dropna().astype(str).str[:14]
    mb = mb[(mb["ik14"].isin(pm_key_set)) & (~mb["ik14"].isin(tr_iks))].copy()
    print(f"[CV-1] Disjoint MassBank molecules in pool: {mb['ik14'].nunique()} ({len(mb)} spectra)", flush=True)

    # Sample up to n_mols disjoint molecules with >= 10 ppm decoys >= 5
    rng = np.random.default_rng(seed)
    all_iks = sorted(mb["ik14"].unique())
    rng.shuffle(all_iks)

    # Load scorers
    bundle_dir = ROOT / "data/spec_v1/casmi_spectrum_model_v1"
    pkg = "_cv_spec_ens"
    p_mod = types.ModuleType(pkg)
    p_mod.__path__ = [str(bundle_dir)]
    sys.modules[pkg] = p_mod
    for mn in ("features", "model"):
        sp = importlib.util.spec_from_file_location(f"{pkg}.{mn}", bundle_dir / f"{mn}.py")
        md = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = md
        sp.loader.exec_module(md)
    feat_mod = sys.modules[f"{pkg}.features"]
    cls_mod = sys.modules[f"{pkg}.model"].SpectrumCandidateModel

    scorers = []
    for lbl, pt_p, wt in [
        ("v1", ROOT / "data/spec_v1/casmi_spectrum_model_v1/final_model.pt", 0.35),
        ("x1full", ROOT / "data/casmi-scorer-x1full/final_model.pt", 0.25),
        ("v2", ROOT / "data/casmi26-scorer-v2-model/final_model.pt", 0.25),
    ]:
        cfg_p = pt_p.parent / ("config_used.json" if (pt_p.parent / "config_used.json").is_file() else "config.json")
        cfg = json.loads(cfg_p.read_text())
        mdl = cls_mod(cfg).to(device)
        ck = torch.load(pt_p, map_location=device, weights_only=True)
        mdl.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
        mdl.eval()
        scorers.append((lbl, mdl, cfg, wt))

    # spec2mol (10226 bits)
    sp_dir = ROOT / "data/v4g/casmi26-spec2mol"
    pkg_sm = "_cv_spec2mol"
    pm2 = types.ModuleType(pkg_sm); pm2.__path__ = [str(sp_dir)]; sys.modules[pkg_sm] = pm2
    for mn in ("spec2mol_features", "spec2mol_model"):
        sp2 = importlib.util.spec_from_file_location(f"{pkg_sm}.{mn}", sp_dir / f"{mn}.py")
        md2 = importlib.util.module_from_spec(sp2); sys.modules[sp2.name] = md2; sp2.loader.exec_module(md2)
    sm_feat = sys.modules[f"{pkg_sm}.spec2mol_features"]
    sm_cls = sys.modules[f"{pkg_sm}.spec2mol_model"].SpecMol
    ck_s = torch.load(sp_dir / "spec2mol.pt", map_location=device, weights_only=False)
    sm_cfg = ck_s.get("cfg", {})
    sm_mdl = sm_cls(**{k: sm_cfg[k] for k in ("d", "layers", "heads", "emb", "dropout", "nfreq") if k in sm_cfg}).to(device)
    sm_mdl.load_state_dict(ck_s["model"]); sm_mdl.eval()
    v4_code = ROOT / "data/v4g/casmi26-v4b-models/code"
    if str(v4_code) not in sys.path:
        sys.path.insert(0, str(v4_code))
    from casmi import chem as _c_raw
    bits_10k = np.load(ROOT / "data/v4g/casmi26-v2-pool/fp_bits.npy")

    # spec2mol_r (2048 Morgan bits)
    spr_dir = ROOT / "data/v4g/casmi26-spec2mol-r"
    pkg_sr = "_cv_spec2mol_r"
    pmr = types.ModuleType(pkg_sr); pmr.__path__ = [str(spr_dir)]; sys.modules[pkg_sr] = pmr
    for mn in ("spec2mol_r_features", "spec2mol_r_spectrum", "spec2mol_r_model"):
        spr = importlib.util.spec_from_file_location(f"{pkg_sr}.{mn}", spr_dir / f"{mn}.py")
        mdr = importlib.util.module_from_spec(spr); sys.modules[spr.name] = mdr; spr.loader.exec_module(mdr)
    smr_feat = sys.modules[f"{pkg_sr}.spec2mol_r_features"]
    smr_spec = sys.modules[f"{pkg_sr}.spec2mol_r_spectrum"]
    smr_cls = sys.modules[f"{pkg_sr}.spec2mol_r_model"].SpecMol
    ck_sr = torch.load(spr_dir / "spec2mol_r.pt", map_location=device, weights_only=False)
    sr_cfg = ck_sr.get("cfg", {})
    smr_mdl = smr_cls(**{k: sr_cfg[k] for k in ("d", "layers", "heads", "emb", "dropout", "nfreq", "nbits") if k in sr_cfg}).to(device)
    smr_mdl.load_state_dict(ck_sr["model"]); smr_mdl.eval()

    # Optional local Spec2FPNet
    s2fp_mdl = s2fp_fe = None
    s2fp_ckpt_p = ROOT / "checkpoints/spec2fp_best.pt"
    if s2fp_ckpt_p.is_file():
        import casmi26_pipeline as cp
        s2fp_mdl = cp.Spec2FPNet().to(device)
        s2fp_mdl.load_state_dict(torch.load(s2fp_ckpt_p, map_location=device, weights_only=True))
        s2fp_mdl.eval()
        s2fp_fe = cp

    mb_groups = {ik: g for ik, g in mb.groupby("ik14", sort=False)}
    guard = ScientificGuard()
    fp_cache, fp10_cache, fpr_cache, fp4k_cache = {}, {}, {}, {}

    truths = []
    # Collect per-mol component score vectors (z-normalized within candidates)
    mol_scores = []  # list of dict(model_name -> np.ndarray), plus guard valid mask & cands

    for ik in all_iks:
        if len(truths) >= n_mols:
            break
        grp = mb_groups[ik]
        nms = [compute_nm(r.precursor_mz, r.adduct, 0.0) for r in grp.itertuples(index=False)]
        nms = [v for v in nms if np.isfinite(v)]
        if not nms:
            continue
        qm = float(np.median(nms))
        tol = max(0.005, qm * 10e-6)
        lo, hi = int(np.searchsorted(pm_masses, qm - tol, "left")), int(np.searchsorted(pm_masses, qm + tol, "right"))
        if hi - lo < 5:
            continue
        # Cap candidate window cleanly to 160 preserving truth
        cand_idx = list(range(lo, hi))
        if len(cand_idx) > 160:
            truth_pos = [i for i in cand_idx if pm_keys[i] == ik]
            others = [i for i in cand_idx if pm_keys[i] != ik]
            sel = list(rng.choice(others, size=159, replace=False)) + truth_pos[:1]
            cand_idx = sel
        seen_ck = set()
        cands = []
        for idx in cand_idx:
            ck = str(pm_keys[idx])
            if ck not in seen_ck:
                seen_ck.add(ck)
                cands.append((ck, str(pm_smis[idx])))
        if ik not in seen_ck or len(cands) < 5:
            continue

        # Prepare spectra
        recs = []
        smr_recs = []
        s2fp_vecs = []
        for r in grp.itertuples(index=False):
            mz = np.asarray(r.mzs, np.float64)
            it = np.asarray(r.intensities, np.float64)
            if len(mz) < 3:
                continue
            try:
                pk, npk = feat_mod.peaks(mz, it, float(r.precursor_mz), 96)
                if npk >= 3:
                    mv, av = feat_mod.metadata(float(r.precursor_mz), str(r.adduct), str(r.ion_mode), None)
                    recs.append((pk, npk, mv, av))
            except Exception:
                pass
            sp_r = smr_spec.spectrum(mz, it, float(r.precursor_mz), str(r.adduct), str(r.ion_mode), None)
            if sp_r is not None:
                smr_recs.append(sp_r)
            if s2fp_fe is not None:
                cmz, cit = s2fp_fe.clean_spectrum(mz, it, float(r.precursor_mz))
                if cmz.size > 0:
                    pol_i = -1 if ("neg" in str(r.ion_mode).lower() or str(r.adduct).endswith("-")) else 1
                    s2fp_vecs.append(s2fp_fe.spectrum_to_spec2fp_vec(cmz, cit, float(r.precursor_mz), pol_i))
        if not recs or not smr_recs:
            continue

        # Fingerprints
        fps2k = []
        fp10s = []
        fprs = []
        fp4ks = []
        ok_pos = []
        for ci, (ck, smi) in enumerate(cands):
            if smi not in fp_cache:
                try:
                    fp_cache[smi] = feat_mod.structure(smi, 2048)[-1]
                except Exception:
                    fp_cache[smi] = None
            if smi not in fp10_cache:
                rfp = _c_raw.raw_fingerprint(smi)
                fp10_cache[smi] = rfp[bits_10k].astype(np.float32) if rfp is not None else None
            if smi not in fpr_cache:
                fpr_cache[smi] = smr_feat.structure_fp(smi)
            if fp_cache[smi] is None or fp10_cache[smi] is None or fpr_cache[smi] is None:
                continue
            if s2fp_fe is not None:
                if smi not in fp4k_cache:
                    fp4k_cache[smi] = s2fp_fe.smiles_to_fp(smi)
                if fp4k_cache[smi] is None:
                    continue
                fp4ks.append(fp4k_cache[smi])
            fps2k.append(fp_cache[smi])
            fp10s.append(fp10_cache[smi])
            fprs.append(fpr_cache[smi].astype(np.float32))
            ok_pos.append(ci)
        cands = [cands[i] for i in ok_pos]
        if ik not in [c[0] for c in cands] or len(cands) < 5:
            continue

        with torch.inference_mode():
            F_t = torch.tensor(np.stack(fps2k), device=device, dtype=torch.float32)
            x_t = torch.tensor(np.stack([v[0] for v in recs]), device=device)
            l_t = torch.tensor([v[1] for v in recs], device=device, dtype=torch.long)
            m_t = torch.tensor(np.stack([v[2] for v in recs]), device=device)
            a_t = torch.tensor([v[3] for v in recs], device=device, dtype=torch.long)
            per_model = {}
            for lbl, mdl, cfg, _ in scorers:
                M_t = mdl.encode_molecules(F_t)
                Z_t, P_t = mdl.encode_spectra(x_t, l_t, m_t, a_t)
                cos_m = (Z_t @ M_t.T).cpu().numpy()
                fps_m = (P_t @ F_t.T / cfg["fp_bits"]).cpu().numpy()
                raw = (cos_m / cfg["temperature"] + cfg["fp_score_weight"] * fps_m).mean(axis=0)
                sd = max(1e-8, float(raw.std()))
                per_model[lbl] = (raw - raw.mean()) / sd

            # spec2mol (10226)
            F10 = torch.tensor(np.stack(fp10s), device=device, dtype=torch.float32)
            # Use exact sm_feat for spec2mol (3 channels)
            sm_recs = []
            for r in grp.itertuples(index=False):
                sp_t = sm_feat.spectrum(r.mzs, r.intensities, float(r.precursor_mz), str(r.adduct), str(r.ion_mode), None)
                if sp_t is not None:
                    sm_recs.append(sp_t)
            if sm_recs:
                px10 = torch.tensor(np.stack([v[0].astype(np.float32) for v in sm_recs]), device=device)
                npk10 = torch.tensor([v[1] for v in sm_recs], device=device, dtype=torch.long)
                mt10 = torch.tensor(np.stack([v[2] for v in sm_recs]), device=device)
                ad10 = torch.tensor([v[3] for v in sm_recs], device=device, dtype=torch.long)
                M10 = sm_mdl.encode_molecules(F10)
                Z10, _ = sm_mdl.encode_spectra(px10, npk10, mt10, ad10)
                raw_sm = ((Z10 @ M10.T) * sm_mdl.scale()).cpu().numpy().mean(axis=0)
                per_model["spec2mol"] = (raw_sm - raw_sm.mean()) / max(1e-8, float(raw_sm.std()))
            else:
                per_model["spec2mol"] = np.zeros(len(cands), dtype=np.float64)

            # spec2mol_r (2048 Morgan, cos/0.1 + 2.0 * fp_dot / 2048)
            Fr = torch.tensor(np.stack(fprs), device=device, dtype=torch.float32)
            pxr = torch.tensor(np.stack([v[0].astype(np.float32) for v in smr_recs]), device=device)
            npkr = torch.tensor([v[1] for v in smr_recs], device=device, dtype=torch.long)
            mtr = torch.tensor(np.stack([v[2] for v in smr_recs]), device=device)
            adr = torch.tensor([v[3] for v in smr_recs], device=device, dtype=torch.long)
            Mr = smr_mdl.encode_molecules(Fr)
            Zr, Pr = smr_mdl.encode_spectra(pxr, npkr, mtr, adr)
            cos_r = (Zr @ Mr.T).cpu().numpy()
            fps_r = (Pr @ Fr.T / 2048.0).cpu().numpy()
            raw_r = (cos_r / 0.1 + 2.0 * fps_r).mean(axis=0)
            per_model["spec2mol_r"] = (raw_r - raw_r.mean()) / max(1e-8, float(raw_r.std()))

            # Local Spec2FPNet
            if s2fp_mdl is not None and s2fp_vecs:
                xs = torch.tensor(np.stack(s2fp_vecs), device=device, dtype=torch.float32)
                pred_fp = s2fp_mdl(xs).mean(dim=0)
                pf_np = torch.sigmoid(pred_fp).cpu().numpy()
                F4 = np.stack(fp4ks).astype(np.float32)
                dots = F4 @ pf_np
                norm = np.linalg.norm(F4, axis=1) * max(1e-8, float(np.linalg.norm(pf_np)))
                raw_4 = dots / np.maximum(norm, 1e-8)
                per_model["spec2fp"] = (raw_4 - raw_4.mean()) / max(1e-8, float(raw_4.std()))

        guard_ok = [guard.is_hard_valid(s) for _, s in cands]
        truths.append(ik)
        mol_scores.append((cands, per_model, guard_ok))
        if len(truths) % 100 == 0:
            print(f"  scored {len(truths)}/{n_mols} disjoint mols ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate blends cleanly on identical zero-leakage cohort
    configs = {
        "1_v1_only": {"v1": 1.0},
        "2_v12_quad (v1+.35 x1+.25 v2+.25 sm+.15)": {"v1": 0.35, "x1full": 0.25, "v2": 0.25, "spec2mol": 0.15},
        "3_quad_plus_spec2mol_r_0.10": {"v1": 0.31, "x1full": 0.22, "v2": 0.22, "spec2mol": 0.15, "spec2mol_r": 0.10},
        "4_quad_plus_spec2mol_r_0.15": {"v1": 0.30, "x1full": 0.21, "v2": 0.21, "spec2mol": 0.13, "spec2mol_r": 0.15},
        "5_quad_plus_spec2mol_r_0.20": {"v1": 0.28, "x1full": 0.20, "v2": 0.20, "spec2mol": 0.12, "spec2mol_r": 0.20},
        "6_plus_spec2mol_r_0.15_plus_spec2fp_0.10": {"v1": 0.27, "x1full": 0.19, "v2": 0.19, "spec2mol": 0.11, "spec2mol_r": 0.14, "spec2fp": 0.10},
        "7_quad_plus_spec2mol_r_0.15_GUARD": {"v1": 0.30, "x1full": 0.21, "v2": 0.21, "spec2mol": 0.13, "spec2mol_r": 0.15, "_guard": 1.0},
    }
    results = {}
    for cname, wmap in configs.items():
        ranked = []
        for cands, pm_dict, g_ok in mol_scores:
            use_g = "_guard" in wmap
            sc = np.zeros(len(cands), dtype=np.float64)
            for k_m, wt in wmap.items():
                if k_m.startswith("_") or k_m not in pm_dict:
                    continue
                sc += wt * pm_dict[k_m]
            ord_i = np.argsort(-sc, kind="stable")
            if use_g:
                out_keys = [cands[i][0] for i in ord_i if g_ok[i]]
            else:
                out_keys = [cands[i][0] for i in ord_i]
            ranked.append(out_keys)
        results[cname] = eval_rankings(ranked, truths)
    return results


def run_timstof_drift_cv(n_mols: int = 400) -> dict:
    """Measure 10 ppm pool recall with 0.0 vs -1.5 ppm calibration on real timsTOF Enveda spectra."""
    print(f"[CV-2] Evaluating timsTOF -1.5 ppm calibration on enveda-np-examples + enveda-180...", flush=True)
    pm = pd.read_parquet(ROOT / "data/v4g/casmi26-v2-pool/pool_meta.parquet", columns=["key", "mass"])
    pm_masses = pm["mass"].to_numpy(np.float64)
    pm_order = np.argsort(pm_masses, kind="mergesort")
    pm_masses = pm_masses[pm_order]
    pm_keys = pm["key"].astype(str).to_numpy()[pm_order]
    k2mass = dict(zip(pm_keys, pm_masses))

    pf = pq.ParquetFile(ROOT / "data/competition/train.parquet")
    rows = []
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=["inchikey14", "ingest_lib", "instrument_type", "adduct", "precursor_mz"]).to_pandas()
        sub = t[t["ingest_lib"].isin(["enveda-np-examples", "enveda-180"]) & t["instrument_type"].astype(str).str.lower().str.contains("timstof")]
        if len(sub):
            rows.append(sub)
    df = pd.concat(rows, ignore_index=True)
    df = df[df["inchikey14"].isin(k2mass)].copy()
    iks = df["inchikey14"].unique()[:n_mols]
    df = df[df["inchikey14"].isin(iks)]
    grps = {ik: g for ik, g in df.groupby("inchikey14", sort=False)}

    out = {}
    for ppm_cal in (0.0, -1.0, -1.5, -2.0):
        hits_10 = hits_5 = 0
        ppm_errs = []
        tot = 0
        for ik, grp in grps.items():
            tru_m = k2mass[ik]
            nms = [compute_nm(r.precursor_mz, r.adduct, ppm_cal) for r in grp.itertuples(index=False)]
            nms = [v for v in nms if np.isfinite(v)]
            if not nms:
                continue
            qm = float(np.median(nms))
            err_ppm = abs(qm - tru_m) / tru_m * 1e6
            ppm_errs.append((qm - tru_m) / tru_m * 1e6)
            tot += 1
            if err_ppm <= 10.0:
                hits_10 += 1
            if err_ppm <= 5.0:
                hits_5 += 1
        out[f"ppm_cal={ppm_cal:+.1f}"] = {
            "n": tot,
            "within_5ppm_rate": round(hits_5 / max(1, tot), 5),
            "within_10ppm_rate": round(hits_10 / max(1, tot), 5),
            "median_signed_err_ppm": round(float(np.median(ppm_errs)), 3),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mols", type=int, default=350)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    res_neural = run_neural_cv(args.n_mols, device=args.device)
    print("\n=== CV-1: Zero-Leakage Disjoint MassBank Neural Ablation ===")
    for k, v in res_neural.items():
        print(f"  {k:45s} -> {v}")

    res_drift = run_timstof_drift_cv(n_mols=800)
    print("\n=== CV-2: Real timsTOF Mass Window Recall ===")
    for k, v in res_drift.items():
        print(f"  {k:20s} -> {v}")

    out_p = ROOT / "working/v13_cv_ablation.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"neural_disjoint_cv": res_neural, "timstof_drift_cv": res_drift}, indent=2))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
