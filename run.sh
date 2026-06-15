#!/usr/bin/env bash
# Execute the full solution notebook and verify the HMM tagger module.
set -euo pipefail

cd "$(dirname "$0")"

# Quick check that setup was done
if ! python3 -c "from nltk.corpus import brown; brown.tagged_sents()[:1]" 2>/dev/null; then
    echo "Brown Corpus not found. Run ./setup.sh first."
    exit 1
fi

echo "==> Verifying hmm_pos_tagger module..."
python3 << 'PYEOF'
from nltk.corpus import brown
from hmm_pos_tagger import HMMPOSTagger, normalize_sentences

train = normalize_sentences(brown.tagged_sents()[:10000])
test  = normalize_sentences(brown.tagged_sents()[10000:10020])

tagger = HMMPOSTagger()
tagger.fit(train)
ev = tagger.evaluate(test)
tags, _ = tagger.viterbi("The cat sat on the mat".split())

print(f"  Training sentences : {len(train):,}")
print(f"  Vocabulary size    : {len(tagger.vocab):,}")
print(f"  Test token accuracy: {ev['token_accuracy']:.2%}")
print(f"  Sample prediction  : {list(zip('The cat sat on the mat'.split(), tags))}")
assert ev["token_accuracy"] > 0.85, "Accuracy too low — check setup."
print("  Module check passed.")
PYEOF

echo ""
echo "==> Executing notebook (this may take 1-2 minutes)..."
python3 -m jupyter nbconvert \
    --to notebook \
    --execute \
    --inplace \
    --ExecutePreprocessor.timeout=600 \
    PS4_POS_Tagging_HMM.ipynb

echo ""
echo "Done. Open PS4_POS_Tagging_HMM.ipynb to review outputs."
echo "Generated plots: pos_frequency_distribution.png, oov_confusion_matrix.png"
