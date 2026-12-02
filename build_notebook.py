"""Compile a Jupytext-style Python file (# %% cells) into a Kaggle nbformat v4.5 .ipynb notebook."""

import argparse
import json
from pathlib import Path


def compile_notebook(src_path: Path, out_path: Path) -> int:
    src = src_path.read_text(encoding="utf-8")
    raw_cells = [c.strip() for c in src.split("# %%") if c.strip()]
    cells = []

    for idx, block in enumerate(raw_cells):
        lines = block.splitlines()
        if lines[0].startswith("[markdown]"):
            md_lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines[1:]]
            cells.append({
                "id": f"cell-{idx:03d}",
                "cell_type": "markdown",
                "metadata": {},
                "source": [ln + "\n" for ln in md_lines],
            })
        else:
            cells.append({
                "id": f"cell-{idx:03d}",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [ln + "\n" for ln in lines],
            })

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_text = json.dumps(nb, indent=2) + "\n"
    parsed = json.loads(out_text)
    assert parsed["nbformat"] == 4 and len(parsed["cells"]) == len(cells)
    out_path.write_text(out_text, encoding="utf-8")
    return len(cells)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default=str(root / "casmi26_pipeline.py"))
    ap.add_argument("--out", type=str, default=str(root / "casmi26_submission.ipynb"))
    args = ap.parse_args()
    n_cells = compile_notebook(Path(args.src), Path(args.out))
    print(f"Compiled {Path(args.out).name} cleanly with {n_cells} cells.")
