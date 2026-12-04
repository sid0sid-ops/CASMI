"""Compile standalone offline Kaggle CPU & GPU notebooks from shared v13 sources.

Embeds scientific_guard.py and versions/v13_common/v13_workers.py verbatim into Cell 2
and parameterizes versions/v13_common/v13_pipeline.py into both:
  - versions/v13_cpu/enveda_casmi26_v13_cpu.ipynb (+ .py + kernel-metadata.json)
  - versions/v13_gpu/enveda_casmi26_v13_gpu.ipynb (+ .py + kernel-metadata.json)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parent.parent.parent
COMMON = ROOT / "versions" / "v13_common"

DATASET_SOURCES = [
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "taeyangg4/casmi26-extlib-gnps-full",
    "sanpier/casmi-spectrum-model-v1",
    "ishankarnick/casmi-scorer-x1full",
    "bgunshui/casmi26-scorer-v2-model",
    "taeyangg4/casmi26-fr3to25-clean",
    "ishankarnick/casmi26-vt0",
    "sid0sid/casmi26-v13-spec2fp",
]


def _encode_b64_zlib(text: str) -> str:
    return base64.b64encode(zlib.compress(text.encode("utf-8"), level=9)).decode("ascii")


def _build_bootstrap_cell() -> str:
    sg_txt = (ROOT / "scientific_guard.py").read_text(encoding="utf-8")
    wk_txt = (COMMON / "v13_workers.py").read_text(encoding="utf-8")
    sg_b64 = _encode_b64_zlib(sg_txt)
    wk_b64 = _encode_b64_zlib(wk_txt)
    return (
        "# %% [markdown]\n"
        "# # Bootstrap Shared `v13` Scientific Guard & Subprocess Modules\n"
        "# Materializes `scientific_guard.py` and `v13_workers.py` deterministically into `_v13_lib`.\n\n"
        "# %%\n"
        "import base64, sys, zlib\n"
        "from pathlib import Path\n"
        "_LIB_DIR = (Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('./working')) / '_v13_lib'\n"
        "_LIB_DIR.mkdir(parents=True, exist_ok=True)\n"
        f"_SG_B64 = {sg_b64!r}\n"
        f"_WK_B64 = {wk_b64!r}\n"
        "(_LIB_DIR / 'scientific_guard.py').write_bytes(zlib.decompress(base64.b64decode(_SG_B64)))\n"
        "(_LIB_DIR / 'v13_workers.py').write_bytes(zlib.decompress(base64.b64decode(_WK_B64)))\n"
        "if str(_LIB_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(_LIB_DIR))\n"
        "print(f'[Bootstrap] Materialized shared v13 modules in {_LIB_DIR}')\n"
    )


def _split_percent_cells(py_src: str) -> list[dict]:
    lines = py_src.splitlines(keepends=True)
    cells = []
    cur_type = "code"
    cur_lines: list[str] = []

    def _flush():
        nonlocal cur_lines
        txt = "".join(cur_lines).strip("\r\n")
        if txt.strip():
            if cur_type == "markdown":
                md_lines = [l[2:] if l.startswith("# ") else ("" if l.strip() == "#" else l) for l in txt.splitlines(keepends=True)]
                cells.append({
                    "cell_type": "markdown",
                    "id": f"md_{len(cells)}",
                    "metadata": {},
                    "source": "".join(md_lines).splitlines(keepends=True),
                })
            else:
                cells.append({
                    "cell_type": "code",
                    "execution_count": None,
                    "id": f"code_{len(cells)}",
                    "metadata": {},
                    "outputs": [],
                    "source": txt.splitlines(keepends=True),
                })
        cur_lines = []

    for ln in lines:
        if ln.startswith("# %% [markdown]"):
            _flush()
            cur_type = "markdown"
        elif ln.startswith("# %%"):
            _flush()
            cur_type = "code"
        else:
            cur_lines.append(ln)
    _flush()
    return cells


def compile_variant(variant: str, *, extra_datasets: list[str] = (), spec2fp_weight: float = 0.0) -> None:
    assert variant in ("cpu", "gpu")
    out_dir = ROOT / "versions" / f"v13_{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    boot_src = _build_bootstrap_cell()
    pipe_src = (COMMON / "v13_pipeline.py").read_text(encoding="utf-8")
    pipe_src = pipe_src.replace("__V13_VARIANT__", variant)
    if spec2fp_weight > 0.0:
        pipe_src = pipe_src.replace(
            'SPEC2FP_WEIGHT = float(os.environ.get("CASMI_SPEC2FP_WEIGHT", "0.0"))',
            f'SPEC2FP_WEIGHT = float(os.environ.get("CASMI_SPEC2FP_WEIGHT", "{spec2fp_weight}"))',
            1,
        )

    full_py = boot_src + "\n" + pipe_src
    py_name = f"enveda_casmi26_v13_{variant}.py"
    nb_name = f"enveda_casmi26_v13_{variant}.ipynb"
    (out_dir / py_name).write_text(full_py, encoding="utf-8")

    nb = {
        "cells": _split_percent_cells(full_py),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (out_dir / nb_name).write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = {
        "id": f"sid0sid/enveda-casmi26-v13-{variant}",
        "title": f"Enveda CASMI26 v13 {'GPU' if variant == 'gpu' else 'CPU'}",
        "code_file": nb_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": (variant == "gpu"),
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": list(DATASET_SOURCES) + list(extra_datasets),
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "keywords": ["mass-spectrometry", "metabolomics", "cheminformatics", "ensemble"],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built {out_dir / nb_name} (cells={len(nb['cells'])}, gpu={meta['enable_gpu']})")


def main():
    extra = []
    w = 0.0
    spec_ds_env = ""
    import os
    if os.environ.get("CASMI_V13_EXTRA_DATASET"):
        extra.append(os.environ["CASMI_V13_EXTRA_DATASET"])
    if os.environ.get("CASMI_SPEC2FP_WEIGHT"):
        w = float(os.environ["CASMI_SPEC2FP_WEIGHT"])
    compile_variant("cpu", extra_datasets=extra, spec2fp_weight=w)
    compile_variant("gpu", extra_datasets=extra, spec2fp_weight=w)


if __name__ == "__main__":
    main()
