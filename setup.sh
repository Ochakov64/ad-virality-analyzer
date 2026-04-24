#!/bin/bash
set -e

echo "=== Video Emotion Analyzer Setup ==="

# tribev2 requires torch<2.7; wheels for that range exist on Python 3.12 but not 3.14
PYTHON=python3.12
echo "Using $($PYTHON --version)"

echo "Cleaning up previous venv if any..."
rm -rf .venv

echo "Creating virtual environment..."
$PYTHON -m venv .venv
source .venv/bin/activate
pip install --upgrade pip --quiet

echo "Cloning tribev2 from GitHub..."
if [ ! -d "tribev2_repo" ]; then
    git clone https://github.com/facebookresearch/tribev2.git tribev2_repo
fi

echo "Patching tribev2 torch version constraint..."
# tribev2 pins torch<2.7 but newer wheels work fine — relax it
sed -i '' 's/torch<2\.7,>=2\.5\.1/torch>=2.5.1/' tribev2_repo/setup.cfg 2>/dev/null || \
sed -i '' 's/torch<2\.7,>=2\.5\.1/torch>=2.5.1/' tribev2_repo/pyproject.toml 2>/dev/null || true

echo "Installing tribev2 (plotting variant)..."
cd tribev2_repo
pip install -e ".[plotting]" --quiet
cd ..

echo "Installing analysis dependencies..."
pip install nilearn matplotlib pandas rich anthropic ollama --quiet

echo ""
echo "Done. Activate with:  source .venv/bin/activate"
echo "Then run:             python analyze.py your_video.mp4"
