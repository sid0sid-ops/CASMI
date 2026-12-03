"""Compare two CASMI 2026 submission.csv files using RDKit 2026.03.3 InChIKey14 & physical sanity checks.

Checks:
  1. Row count, molecule_id alignment, and list lengths (1..25).
  2. Rank-1 InChIKey14 agreement, Top-5 & Top-25 set overlap, and mean Jaccard similarity.
  3. timsTOF -1.5 ppm neutral-mass sanity of Rank-1 candidates against test.parquet.
  4. E180X non-NP enveda-180 key rate at Rank-1 & Top-25.
  5. OpenSMILES / RDKit sanitization / radical / disconnected-salt diff via validate_smiles_audit.

Usage:
  python scripts/compare_submissions.py --new working/submission.csv --ref working/kaggle_v11_output/submission.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from validate_smiles_audit import audit_submission, canonical_ik14, validate_single_smiles

_AM = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163, S=31.97207100, Cl=34.96885268, Na=22.9897692809, K=38.96370668)
_EM = 0.00054857990
_PR = _AM["H"] - _EM
_H2O = 2 * _AM["H"] + _AM["O"]
_NH4 = _AM["N"] + 4 * _AM["H"]
_FA = _AM["C"] + 2 * _AM["H"] + 2 * _AM["O"]
_AC = 2 * _AM["C"] + 4 * _AM["H"] + 2 * _AM["O"]
ADDUCT_MAP = {
    "[M+H]+": (1, 1, _PR), "[M+NH4]+": (1, 1, _NH4 - _EM), "[M+Na]+": (1, 1, _AM["Na"] - _EM),
    "[M+K]+": (1, 1, _AM["K"] - _EM), "[M-H2O+H]+": (1, 1, _PR - _H2O), "[M-2H2O+H]+": (1, 1, _PR - 2 * _H2O),
    "[M+2H]2+": (1, 2, 2 * _PR), "[M]+": (1, 1, -_EM), "[M-H2O]+": (1, 1, -_EM - _H2O),
    "[M-H]-": (1, 1, -_PR), "[M-H2O-H]-": (1, 1, -_PR - _H2O), "[M+CH2O2-H]-": (1, 1, _FA - _PR),
    "[M+FA-H]-": (1, 1, _FA - _PR), "[M+C2H4O2-H]-": (1, 1, _AC - _PR), "[M+Cl]-": (1, 1, _AM["Cl"] + _EM),
    "[M]-": (1, 1, _EM),
}


def compute_target_masses(test_path: Path) -> dict[str, float]:
    te = pd.read_parquet(test_path, columns=["molecule_id", "precursor_mz", "adduct"])
    te["molecule_id"] = te["molecule_id"].astype(str)
    out = {}
    for mid, grp in te.groupby("molecule_id", sort=False):
        nms = []
        for r in grp.itertuples(index=False):
            ad = str(r.adduct)
            n_m, z, d = ADDUCT_MAP.get(ad, (1, 1, -_PR if ad.endswith("-") else _PR))
            nm = (float(r.precursor_mz) * z - d) / n_m
            if np.isfinite(nm):
                nms.append(nm)
        if nms:
            out[mid] = float(np.median(nms)) * (1.0 - 1.5e-6)
    return out


def compute_e180x_tier_a(train_path: Path, np_path: Path | None, pool_meta_path: Path | None) -> set[str]:
    tr = pq.read_table(train_path, columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
    e180 = set(tr.loc[tr["ingest_lib"] == "enveda-180", "inchikey14"].dropna().astype(str))
    nat = set()
    if pool_meta_path and pool_meta_path.is_file():
        pm = pq.read_table(pool_meta_path, columns=["key", "src"]).to_pandas()
        nat |= set(pm.loc[pm["src"] >= 2, "key"].dropna().astype(str))
    if np_path and np_path.is_file():
        cols = set(pq.read_schema(np_path).names)
        np_df = pq.read_table(np_path, columns=[c for c in ("ik14", "scorer_key") if c in cols]).to_pandas()
        for c in np_df.columns:
            nat |= set(np_df[c].dropna().astype(str))
    return (e180 - nat) if nat else set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--sample", default="data/competition/sample_submission.csv")
    ap.add_argument("--test", default="data/competition/test.parquet")
    ap.add_argument("--train", default="data/competition/train.parquet")
    args = ap.parse_args()

    new_p, ref_p = Path(args.new), Path(args.ref)
    sample_p = Path(args.sample) if Path(args.sample).is_file() else None
    new_audit = audit_submission(new_p, sample_p)
    ref_audit = audit_submission(ref_p, sample_p)

    df_new = pd.read_csv(new_p, dtype=str, keep_default_na=False).set_index("molecule_id")
    df_ref = pd.read_csv(ref_p, dtype=str, keep_default_na=False).set_index("molecule_id")
    mids = df_new.index.tolist()

    r1_agree = 0
    top5_jacc, top25_jacc = [], []
    changed_r1_examples = []

    t_masses = compute_target_masses(Path(args.test)) if Path(args.test).is_file() else {}
    np_p = next(Path("data").rglob("natural_products.parquet"), None)
    pm_p = next(Path("data").rglob("pool_meta.parquet"), None)
    tier_a = compute_e180x_tier_a(Path(args.train), np_p, pm_p) if Path(args.train).is_file() else set()

    def stats_for(df: pd.DataFrame) -> dict:
        within_15ppm = 0
        e180x_r1 = 0
        e180x_any = 0
        for mid in mids:
            parts = df.loc[mid, "smiles"].split(";")
            iks = [canonical_ik14(s) for s in parts]
            if iks and iks[0] in tier_a:
                e180x_r1 += 1
            if any(k in tier_a for k in iks):
                e180x_any += 1
            if mid in t_masses and parts:
                info = validate_single_smiles(parts[0])
                em = info.get("exact_mass")
                if em is not None and abs(em - t_masses[mid]) <= max(0.005, t_masses[mid] * 15e-6):
                    within_15ppm += 1
        return {
            "rank1_within_15ppm_timstof": within_15ppm,
            "e180x_tierA_rank1": e180x_r1,
            "e180x_tierA_in_top25": e180x_any,
        }

    for mid in mids:
        n_iks = [canonical_ik14(s) for s in df_new.loc[mid, "smiles"].split(";")]
        r_iks = [canonical_ik14(s) for s in df_ref.loc[mid, "smiles"].split(";")]
        if n_iks and r_iks and n_iks[0] == r_iks[0]:
            r1_agree += 1
        elif len(changed_r1_examples) < 10:
            changed_r1_examples.append({"mid": mid, "new_r1": df_new.loc[mid, "smiles"].split(";")[0], "ref_r1": df_ref.loc[mid, "smiles"].split(";")[0]})
        s5n, s5r = set(n_iks[:5]), set(r_iks[:5])
        s25n, s25r = set(n_iks[:25]), set(r_iks[:25])
        top5_jacc.append(len(s5n & s5r) / max(1, len(s5n | s5r)))
        top25_jacc.append(len(s25n & s25r) / max(1, len(s25n | s25r)))

    out = {
        "new_audit": new_audit,
        "ref_audit": ref_audit,
        "comparison": {
            "n_mols": len(mids),
            "rank1_ik14_agreement": r1_agree,
            "rank1_ik14_agreement_pct": round(100.0 * r1_agree / max(1, len(mids)), 2),
            "mean_top5_jaccard": round(float(np.mean(top5_jacc)), 4),
            "mean_top25_jaccard": round(float(np.mean(top25_jacc)), 4),
            "new_physical_stats": stats_for(df_new),
            "ref_physical_stats": stats_for(df_ref),
            "sample_rank1_diffs": changed_r1_examples,
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
