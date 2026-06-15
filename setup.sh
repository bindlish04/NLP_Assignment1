#!/usr/bin/env bash
# One-time setup: install dependencies and download the Brown Corpus.
set -euo pipefail

cd "$(dirname "$0")"
echo "==> Installing Python dependencies..."
python3 -m pip install -r requirements.txt

echo "==> Downloading Brown Corpus (NLTK data)..."
python3 << 'PYEOF'
import nltk
for pkg in ("brown", "punkt", "punkt_tab"):
    try:
        nltk.data.find(f"corpora/{pkg}" if pkg == "brown" else f"tokenizers/{pkg}")
        print(f"  Already installed: {pkg}")
    except LookupError:
        print(f"  Downloading: {pkg} ...")
        nltk.download(pkg, quiet=True)
PYEOF

# Fallback if NLTK download fails (common SSL issue on macOS)
if ! python3 -c "from nltk.corpus import brown; brown.tagged_sents()[:1]" 2>/dev/null; then
    echo "==> NLTK download failed — trying manual Brown Corpus download..."
    mkdir -p ~/nltk_data/corpora
    curl -L -o ~/nltk_data/corpora/brown.zip \
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip"
    unzip -o ~/nltk_data/corpora/brown.zip -d ~/nltk_data/corpora/
    echo "  Brown Corpus installed manually."
fi

echo ""
echo "Setup complete. Run ./run.sh to execute the notebook."
