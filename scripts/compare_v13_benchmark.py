"""Multi-run benchmark comparator and ScientificGuard submission auditor for v13 vs v12 (0.391)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scientific_guard import ScientificGuard, audit_submission_records, canonical_ik14
from scripts.compare_submissions import compute_target_masses


def parse_log_metrics(log_path: Path | None) -> dict:
    if log_path is None or not log_path.is_file():
        return {}
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    out = {}
    for pat, key in [
        (r"\[Stage1\] Engine 1 scored (\d+/\d+)", "stage1_progress"),
        (r"\[Stage2\] Loaded Engine 2 lists for (\d+) mols in ([\d.]+)s", "stage2"),
        (r"\[Stage3\] PubChem 105\.9M channel scored (\d+) mols in ([\d.]+)s", "stage3"),
        (r"\[Stage4\] GLACIER scored ([^\n]+)", "stage4_glacier"),
        (r"\[Stage4\] ICEBERG scored ([^\n]+)", "stage4_iceberg"),
        (r"\[Stage4b\] PubChem promoted=(\d+).*fused=(\d+)", "stage4b"),
        (r"\[Stage5\][^\n]+confirmed Rank-1=(\d+) in ([\d.]+)s", "stage5"),
        (r"\[Stage6\] Active neural scorers[^\n]+", "stage6_scorers"),
        (r"\[Stage6\] (?:Quad )?Neural V2 scored (\d+/\d+) mols \| tail_rescued=(\d+) in ([\d.]+)s", "stage6"),
        (r"\[Stage7a\] FRNet[^\n]+reranked (\d+) mols in ([\d.]+)s", "stage7a"),
        (r"\[Stage7b\] Parallax[^\n]+", "stage7b"),
        (r"\[Stage8d\] GuardRetryRanker[^\n]+", "stage8d"),
        (r"\[DONE\][^\n]+complete in ([\d.]+)s", "total_s"),
    ]:
        m = re.findall(pat, txt)
        if m:
            out[key] = m[-1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(ROOT / "working/kaggle_v12_full_output/submission.csv"))
    ap.add_argument("--candidates", nargs="+", required=True, help="label=sub_csv[:log_path]")
    ap.add_argument("--out-json", default=str(ROOT / "working/v13_benchmark_comparison.json"))
    args = ap.parse_args()

    ref_p = Path(args.ref)
    ss = pd.read_csv(ROOT / "data/competition/sample_submission.csv", dtype=str, keep_default_na=False)
    sample_ids = ss["molecule_id"].tolist()
    test_p = ROOT / "data/competition/test.parquet"
    t_masses = compute_target_masses(test_p) if test_p.is_file() else {}
    ctx_map = {
        mid: {"target_mass": tm / (1.0 - 1.5e-6), "instrument": "timsTOF", "soft_ppm": 15.0}
        for mid, tm in t_masses.items()
    }

    guard = ScientificGuard()
    ref_df = pd.read_csv(ref_p, dtype=str, keep_default_na=False).set_index("molecule_id")
    ref_rows = {m: [canonical_ik14(x) for x in ref_df.loc[m, "smiles"].split(";")] for m in sample_ids}

    summary = {"reference": str(ref_p), "runs": {}}
    for spec in args.candidates:
        lbl, rest = spec.split("=", 1)
        parts = rest.split(":", 1)
        sub_p = Path(parts[0])
        log_p = Path(parts[1]) if len(parts) > 1 else None
        if not sub_p.is_file():
            summary["runs"][lbl] = {"missing": str(sub_p)}
            continue
        df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        rows = list(zip(df["molecule_id"].tolist(), df["smiles"].tolist()))
        audit = audit_submission_records(rows, sample_ids=sample_ids, context_by_mid=ctx_map, top_k_3d=3, guard=guard)

        df_ix = df.set_index("molecule_id")
        r1_eq = 0
        j5, j25 = [], []
        changed_ex = []
        r1_ppm_ok = r1_tot = 0
        for mid in sample_ids:
            smis = df_ix.loc[mid, "smiles"].split(";")
            iks = [canonical_ik14(x) for x in smis]
            riks = ref_rows[mid]
            if iks and riks and iks[0] == riks[0]:
                r1_eq += 1
            elif len(changed_ex) < 15:
                changed_ex.append({"mid": mid, "new_r1": smis[0], "ref_r1_ik": riks[0]})
            s5_a, s5_b = set(iks[:5]), set(riks[:5])
            s25_a, s25_b = set(iks), set(riks)
            j5.append(len(s5_a & s5_b) / max(1, len(s5_a | s5_b)))
            j25.append(len(s25_a & s25_b) / max(1, len(s25_a | s25_b)))
            if mid in t_masses and smis:
                vr = guard.validate(smis[0])
                if vr.is_valid_hard and vr.exact_mass > 0:
                    r1_tot += 1
                    ppm = abs(vr.exact_mass - t_masses[mid]) / t_masses[mid] * 1e6
                    if ppm <= 15.0:
                        r1_ppm_ok += 1

        summary["runs"][lbl] = {
            "submission": str(sub_p),
            "log_metrics": parse_log_metrics(log_p),
            "r1_agreement_vs_v12_0391": f"{r1_eq}/{len(sample_ids)} ({r1_eq / len(sample_ids):.4f})",
            "mean_top5_jaccard_vs_v12": round(float(np.mean(j5)), 4),
            "mean_top25_jaccard_vs_v12": round(float(np.mean(j25)), 4),
            "r1_timstof_15ppm_rate": round(r1_ppm_ok / max(1, r1_tot), 4),
            "audit": audit,
            "changed_rank1_samples": changed_ex,
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
