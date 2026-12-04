"""Fast Zero-Leakage CV comparing v12 Quad vs v12 Quad + RTX3090 Spec2FPNet & Stage 4 top_n."""

from __future__ import annotations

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

from scientific_guard import ScientificGuard
import casmi26_pipeline as cp
from scripts.eval_v13_cv import compute_nm, eval_rankings


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Spec2FP-CV] Device={device}", flush=True)

    tr_iks = set()
    pf = pq.ParquetFile(ROOT / "data/competition/train.parquet")
    for rg in range(pf.metadata.num_row_groups):
        tr_iks.update(pf.read_row_group(rg, columns=["inchikey14"])["inchikey14"].to_pylist())

    pm = pd.read_parquet(ROOT / "data/v4g/casmi26-v2-pool/pool_meta.parquet", columns=["key", "smiles", "mass"])
    pm_masses = pm["mass"].to_numpy(np.float64)
    pm_order = np.argsort(pm_masses, kind="mergesort")
    pm_masses = pm_masses[pm_order]
    pm_keys = pm["key"].astype(str).to_numpy()[pm_order]
    pm_smis = pm["smiles"].astype(str).to_numpy()[pm_order]
    pm_key_set = set(pm_keys)

    mb = pd.read_parquet(
        ROOT / "data/massbank/spectra.parquet",
        columns=["inchikey", "smiles", "precursor_mz", "adduct", "ion_mode", "mzs", "intensities", "is_casmi_subset"],
    )
    mb = mb[~mb["is_casmi_subset"].fillna(False)].copy()
    mb["ik14"] = mb["inchikey"].dropna().astype(str).str[:14]
    mb = mb[(mb["ik14"].isin(pm_key_set)) & (~mb["ik14"].isin(tr_iks))].copy()
    mb_groups = {ik: g for ik, g in mb.groupby("ik14", sort=False)}
    all_iks = sorted(mb_groups.keys())
    rng = np.random.default_rng(123)
    rng.shuffle(all_iks)

    # Load scorers
    bundle_dir = ROOT / "data/spec_v1/casmi_spectrum_model_v1"
    pkg = "_cv2_spec"
    pm = types.ModuleType(pkg); pm.__path__ = [str(bundle_dir)]; sys.modules[pkg] = pm
    for mn in ("features", "model"):
        sp = importlib.util.spec_from_file_location(f"{pkg}.{mn}", bundle_dir / f"{mn}.py")
        md = importlib.util.module_from_spec(sp); sys.modules[sp.name] = md; sp.loader.exec_module(md)
    feat_mod = sys.modules[f"{pkg}.features"]; cls_mod = sys.modules[f"{pkg}.model"].SpectrumCandidateModel

    scorers = []
    for lbl, pt_p in [
        ("v1", ROOT / "data/spec_v1/casmi_spectrum_model_v1/final_model.pt"),
        ("x1full", ROOT / "data/casmi-scorer-x1full/final_model.pt"),
        ("v2", ROOT / "data/casmi26-scorer-v2-model/final_model.pt"),
    ]:
        cfg_p = pt_p.parent / ("config_used.json" if (pt_p.parent / "config_used.json").is_file() else "config.json")
        cfg = json.loads(cfg_p.read_text())
        mdl = cls_mod(cfg).to(device)
        ck = torch.load(pt_p, map_location=device, weights_only=True)
        mdl.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
        mdl.eval()
        scorers.append((lbl, mdl, cfg))

    sp_dir = ROOT / "data/v4g/casmi26-spec2mol"
    pkg_sm = "_cv2_sm"
    pm2 = types.ModuleType(pkg_sm); pm2.__path__ = [str(sp_dir)]; sys.modules[pkg_sm] = pm2
    for mn in ("spec2mol_features", "spec2mol_model"):
        sp2 = importlib.util.spec_from_file_location(f"{pkg_sm}.{mn}", sp_dir / f"{mn}.py")
        md2 = importlib.util.module_from_spec(sp2); sys.modules[sp2.name] = md2; sp2.loader.exec_module(md2)
    sm_feat = sys.modules[f"{pkg_sm}.spec2mol_features"]; sm_cls = sys.modules[f"{pkg_sm}.spec2mol_model"].SpecMol
    ck_s = torch.load(sp_dir / "spec2mol.pt", map_location=device, weights_only=False)
    sm_cfg = ck_s.get("cfg", {})
    sm_mdl = sm_cls(**{k: sm_cfg[k] for k in ("d", "layers", "heads", "emb", "dropout", "nfreq") if k in sm_cfg}).to(device)
    sm_mdl.load_state_dict(ck_s["model"]); sm_mdl.eval()
    v4_code = ROOT / "data/v4g/casmi26-v4b-models/code"
    if str(v4_code) not in sys.path:
        sys.path.insert(0, str(v4_code))
    from casmi import chem as _c_raw
    bits_10k = np.load(ROOT / "data/v4g/casmi26-v2-pool/fp_bits.npy")

    s2fp_mdl = cp.Spec2FPNet().to(device)
    s2fp_mdl.load_state_dict(torch.load(ROOT / "checkpoints/spec2fp_best.pt", map_location=device, weights_only=True))
    s2fp_mdl.eval()

    guard = ScientificGuard()
    fp2k_c, fp10k_c, fp4k_c = {}, {}, {}
    truths, mol_scores = [], []

    for ik in all_iks:
        if len(truths) >= 250:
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
        cand_idx = list(range(lo, hi))
        if len(cand_idx) > 120:
            truth_pos = [i for i in cand_idx if pm_keys[i] == ik]
            others = [i for i in cand_idx if pm_keys[i] != ik]
            cand_idx = list(rng.choice(others, size=119, replace=False)) + truth_pos[:1]
        seen_ck = set(); cands = []
        for idx in cand_idx:
            ck = str(pm_keys[idx])
            if ck not in seen_ck:
                seen_ck.add(ck); cands.append((ck, str(pm_smis[idx])))
        if ik not in seen_ck or len(cands) < 5:
            continue

        recs, sm_recs, s2fp_vecs = [], [], []
        for r in grp.itertuples(index=False):
            mz = np.asarray(r.mzs, np.float64); it = np.asarray(r.intensities, np.float64)
            if len(mz) < 3:
                continue
            try:
                pk, npk = feat_mod.peaks(mz, it, float(r.precursor_mz), 96)
                if npk >= 3:
                    mv, av = feat_mod.metadata(float(r.precursor_mz), str(r.adduct), str(r.ion_mode), None)
                    recs.append((pk, npk, mv, av))
            except Exception:
                pass
            sp_t = sm_feat.spectrum(mz, it, float(r.precursor_mz), str(r.adduct), str(r.ion_mode), None)
            if sp_t is not None:
                sm_recs.append(sp_t)
            cmz, cit = cp.clean_spectrum(mz, it, float(r.precursor_mz))
            if cmz.size > 0:
                pol_i = -1 if ("neg" in str(r.ion_mode).lower() or str(r.adduct).endswith("-")) else 1
                s2fp_vecs.append(cp.spectrum_to_spec2fp_vec(cmz, cit, float(r.precursor_mz), pol_i))
        if not recs or not sm_recs or not s2fp_vecs:
            continue

        fps2k, fp10s, fp4ks, ok_pos = [], [], [], []
        for ci, (ck, smi) in enumerate(cands):
            if smi not in fp2k_c:
                try: fp2k_c[smi] = feat_mod.structure(smi, 2048)[-1]
                except Exception: fp2k_c[smi] = None
            if smi not in fp10k_c:
                rfp = _c_raw.raw_fingerprint(smi)
                fp10k_c[smi] = rfp[bits_10k].astype(np.float32) if rfp is not None else None
            if smi not in fp4k_c:
                fp4k_c[smi] = cp.smiles_to_fp(smi)
            if fp2k_c[smi] is None or fp10k_c[smi] is None or fp4k_c[smi] is None:
                continue
            fps2k.append(fp2k_c[smi]); fp10s.append(fp10k_c[smi]); fp4ks.append(fp4k_c[smi]); ok_pos.append(ci)
        cands = [cands[i] for i in ok_pos]
        if ik not in [c[0] for c in cands] or len(cands) < 5:
            continue

        with torch.inference_mode():
            F_t = torch.tensor(np.stack(fps2k), device=device, dtype=torch.float32)
            x_t = torch.tensor(np.stack([v[0] for v in recs]), device=device)
            l_t = torch.tensor([v[1] for v in recs], device=device, dtype=torch.long)
            m_t = torch.tensor(np.stack([v[2] for v in recs]), device=device)
            a_t = torch.tensor([v[3] for v in recs], device=device, dtype=torch.long)
            pm_d = {}
            for lbl, mdl, cfg in scorers:
                M_t = mdl.encode_molecules(F_t); Z_t, P_t = mdl.encode_spectra(x_t, l_t, m_t, a_t)
                raw = ((Z_t @ M_t.T) / cfg["temperature"] + cfg["fp_score_weight"] * (P_t @ F_t.T / cfg["fp_bits"])).cpu().numpy().mean(axis=0)
                pm_d[lbl] = (raw - raw.mean()) / max(1e-8, float(raw.std()))

            F10 = torch.tensor(np.stack(fp10s), device=device, dtype=torch.float32)
            px10 = torch.tensor(np.stack([v[0].astype(np.float32) for v in sm_recs]), device=device)
            npk10 = torch.tensor([v[1] for v in sm_recs], device=device, dtype=torch.long)
            mt10 = torch.tensor(np.stack([v[2] for v in sm_recs]), device=device)
            ad10 = torch.tensor([v[3] for v in sm_recs], device=device, dtype=torch.long)
            M10 = sm_mdl.encode_molecules(F10); Z10, _ = sm_mdl.encode_spectra(px10, npk10, mt10, ad10)
            raw_sm = ((Z10 @ M10.T) * sm_mdl.scale()).cpu().numpy().mean(axis=0)
            pm_d["spec2mol"] = (raw_sm - raw_sm.mean()) / max(1e-8, float(raw_sm.std()))

            xs = torch.tensor(np.stack(s2fp_vecs), device=device, dtype=torch.float32)
            pf_np = torch.sigmoid(s2fp_mdl(xs).mean(dim=0)).cpu().numpy()
            F4 = np.stack(fp4ks).astype(np.float32)
            raw_4 = (F4 @ pf_np) / (np.linalg.norm(F4, axis=1) * max(1e-8, float(np.linalg.norm(pf_np))) + 1e-8)
            pm_d["spec2fp"] = (raw_4 - raw_4.mean()) / max(1e-8, float(raw_4.std()))

        g_ok = [guard.is_hard_valid(s) for _, s in cands]
        truths.append(ik); mol_scores.append((cands, pm_d, g_ok))
        if len(truths) % 50 == 0:
            print(f"  scored {len(truths)} mols ({time.time()-t0:.1f}s)", flush=True)

    configs = {
        "v12_quad_base": {"v1": 0.35, "x1full": 0.25, "v2": 0.25, "spec2mol": 0.15},
        "v12_quad + spec2fp_0.06": {"v1": 0.33, "x1full": 0.235, "v2": 0.235, "spec2mol": 0.14, "spec2fp": 0.06},
        "v12_quad + spec2fp_0.10": {"v1": 0.315, "x1full": 0.225, "v2": 0.225, "spec2mol": 0.135, "spec2fp": 0.10},
        "v12_quad + spec2fp_0.15": {"v1": 0.2975, "x1full": 0.2125, "v2": 0.2125, "spec2mol": 0.1275, "spec2fp": 0.15},
        "v12_quad + spec2fp_0.10_GUARD": {"v1": 0.315, "x1full": 0.225, "v2": 0.225, "spec2mol": 0.135, "spec2fp": 0.10, "_g": 1.0},
    }
    print(f"\n=== Spec2FPNet Clean Zero-Leakage Ablation (n={len(truths)}) ===")
    out = {}
    for cname, wmap in configs.items():
        ranked = []
        for cands, pm_d, g_ok in mol_scores:
            sc = np.zeros(len(cands), dtype=np.float64)
            for k_m, wt in wmap.items():
                if not k_m.startswith("_"):
                    sc += wt * pm_d[k_m]
            ord_i = np.argsort(-sc, kind="stable")
            ranked.append([cands[i][0] for i in ord_i if (g_ok[i] or "_g" not in wmap)])
        m = eval_rankings(ranked, truths)
        out[cname] = m
        print(f"  {cname:32s} -> {m}", flush=True)
    (ROOT / "working/v13_spec2fp_cv.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
