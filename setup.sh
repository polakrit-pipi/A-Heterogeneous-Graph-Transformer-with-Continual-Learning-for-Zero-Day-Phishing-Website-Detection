#!/bin/bash
# =============================================================
# setup.sh — Install all dependencies for the phishing detector
# Tested on: Ubuntu 22.04, macOS 13+, Python 3.10+
# =============================================================

set -e

echo "╔══════════════════════════════════════════════════════╗"
echo "║  Continual HeteroGraph Phishing Detection Setup      ║"
echo "╚══════════════════════════════════════════════════════╝"

# ── 1. Create virtual environment ────────────────────────────
echo "[1/5] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# ── 2. Upgrade pip ───────────────────────────────────────────
pip install --upgrade pip setuptools wheel

# ── 3. Install PyTorch (CPU by default, GPU optional) ────────
echo "[2/5] Installing PyTorch..."
# For CPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# For CUDA 12.1 (uncomment if you have NVIDIA GPU):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# ── 4. Install PyTorch Geometric ─────────────────────────────
echo "[3/5] Installing PyTorch Geometric..."
pip install torch-geometric

# Optional PyG extensions (needed for torch-scatter, torch-sparse):
# pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
#     -f https://data.pyg.org/whl/torch-2.1.0+cpu.html

# ── 5. Install remaining requirements ────────────────────────
echo "[4/5] Installing remaining packages..."
pip install -r requirements.txt

# ── 6. Create .env template ──────────────────────────────────
echo "[5/5] Creating .env template..."
cat > .env << 'ENV'
# API Keys (optional — system works without them)
VT_API_KEY=your_virustotal_api_key_here
ABUSE_API_KEY=your_abuseipdb_api_key_here
ENV

# ── Done ─────────────────────────────────────────────────────
echo ""
echo "✅ Setup complete!"
echo ""
echo "Activate environment:  source venv/bin/activate"
echo "Run demo:              python demo/demo.py --synthetic"
echo "Run quick experiment:  python experiments/run_experiment.py --mode quick"
echo "Run ablation study:    python experiments/ablation_study.py --epochs 10"
