#!/usr/bin/env bash
set -euo pipefail

# Setup Enveda CASMI 2026 workspace on a local NVIDIA RTX 3090 (24 GB VRAM) desktop.
# Prerequisite: place your Kaggle API token at ~/.kaggle/access_token or ~/.kaggle/kaggle.json (chmod 600).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/5] Creating Python virtual environment (.venv)..."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

echo "[2/5] Installing PyTorch (CUDA 12.4) + pinned RDKit 2026.3.3 + core libraries..."
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-desktop.txt

python -c "import torch, rdkit; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', '| RDKit:', rdkit.__version__)"

echo "[3/5] Checking Kaggle CLI authentication..."
if ! kaggle competitions files enveda-CASMI26-molecule-id-mass-spectra --page-size 5 >/dev/null 2>&1; then
  echo "ERROR: Kaggle CLI not authenticated or competition rules not accepted."
  echo "  1) Put your Kaggle API credentials in ~/.kaggle/kaggle.json or ~/.kaggle/access_token (chmod 600)."
  echo "  2) Accept rules at https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules"
  exit 1
fi

echo "[4/5] Downloading competition data (train.parquet, test.parquet, sample_submission.csv)..."
mkdir -p data/competition data/massbank data/np_table data/pool data/fpnet data/v3_models data/spec_v1 data/frnet data/pubchem_prior
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/competition --unzip

echo "[5/5] Downloading open reference datasets & pretrained fold-safe checkpoints..."
kaggle datasets download samartalwar/casmi-2026-spectral-library-massbankharmonized -p data/massbank --unzip
kaggle datasets download taeyangg4/casmi26-extlib-gnps-full -p data/extlib_gnps --unzip
kaggle datasets download dmitriigluzdov/casmi26-natural-product-knowledge-table -f natural_products.parquet -p data/np_table
kaggle datasets download sanpier/casmi-spectrum-model-v1 -p data/spec_v1 --unzip
kaggle datasets download ishankarnick/casmi-scorer-x1full -p data/casmi-scorer-x1full --unzip
kaggle datasets download bgunshui/casmi26-scorer-v2-model -p data/casmi26-scorer-v2-model --unzip
kaggle datasets download taeyangg4/casmi26-fr3to25-clean -p data/frnet --unzip
kaggle datasets download ahmedberatozer/casmi26-v2-pool -p data/pool --unzip
kaggle datasets download ahmedberatozer/casmi26-v3-models -p data/v3_models --unzip
kaggle datasets download ahmedberatozer/casmi26-v4b-models -p data/v4b_models --unzip
kaggle datasets download ahmedberatozer/casmi26-fpnet-full1 -p data/fpnet_full1 --unzip
kaggle datasets download ahmedberatozer/casmi26-iceberg -p data/iceberg --unzip
kaggle datasets download ahmedberatozer/casmi26-glacier -p data/glacier --unzip
kaggle datasets download prvsiyan/casmi26-fp-models-v2 -p data/fp_models_v2 --unzip
kaggle datasets download prvsiyan/casmi26-ranker-features -p data/ranker_features --unzip
kaggle datasets download megayak/casmi26-simulated-ranker-rows -p data/sim_ranker_rows --unzip
kaggle datasets download sergiomalv/casmi-chebi-lmsd-structures -p data/chebi_lmsd --unzip
kaggle datasets download prvsiyan/coconut-casmi26-candidates -p data/coconut --unzip
kaggle datasets download franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints -p data/pubchemlite --unzip
kaggle datasets download eveliaveldrine/rdkit-wheels -p data/rdkit_wheels --unzip
kaggle datasets download dmitriigluzdov/casmi26-fold-safe-fpnet -p data/fpnet --unzip
kaggle datasets download dmitriigluzdov/casmi26-natural-product-knowledge-table -p data/np_table --unzip
# Optional 47.7M virtual natural products (~4.2 GB) for Stage 8 tail rescue:
# kaggle datasets download ishankarnick/casmi26-vt0 -p data/vt0 --unzip
# Optional full 105.9M PubChem tier + priors (~44 GB):
# kaggle datasets download dmitriigluzdov/casmi26-pubchem-popularity-prior -p data/pubchem_prior --unzip

# Pull only the compact aligned PubChem popularity priors (~12 MB instead of 44 GB of raw bit bins)
for fname in pool_lsid.npy pool_lotus_refs.npy pool_lpmid.npy pool_lmesh.npy pool_lpatent.npy pool_formula_isomers.npy; do
  kaggle datasets download dmitriigluzdov/casmi26-pubchem-popularity-prior -f "$fname" -p data/pubchem_prior || true
done

echo ""
echo "Desktop RTX 3090 setup complete!"
echo "Next commands (RTX 3090 CUDA GPU will be auto-detected cleanly!):"
echo "  source .venv/bin/activate"
echo "  python versions/v12_hardened_cpu/casmi26_v12_cpu.py   # Runs full v12 stack on CUDA GPU!"
echo "  python train_spec2fp.py --epochs 18 --batch-size 512 --build-cache"
echo "  python eval_cv.py --n-mols 180 --include-massbank"
echo "  python build_notebook.py --src versions/v12_hardened_cpu/casmi26_v12_cpu.py --out versions/v12_hardened_cpu/casmi26_v12_cpu.ipynb"
