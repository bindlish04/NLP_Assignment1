"""
HMM POS Tagger with Viterbi decoding.

Learns transition P(tag|prev_tag) and emission P(word|tag) probabilities
from labelled sentences, then tags new text via the Viterbi algorithm.

Usage:
    tagger = HMMPOSTagger()
    tagger.fit(normalize_sentences(brown.tagged_sents()[:10000]))
    tags, _ = tagger.viterbi("The cat sat".split())
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import log
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

UNK_TOKEN = "<UNK>"
START_TAG = "<START>"
END_TAG = "<END>"

# Brown corpus tag → Penn Treebank-style tag (base forms only; suffixes stripped below)
_BROWN_BASE = {
    "AT": "DT", "DT": "DT", "DTS": "DT", "DT$": "DT",
    "AP": "JJ", "JJ": "JJ", "JJR": "JJR", "JJS": "JJS", "AP$": "JJ", "JJT": "JJ", "JJ$": "JJ",
    "NN": "NN", "NNS": "NNS", "NR": "NN", "NP": "NNP", "NPS": "NNPS",
    "N$": "NN", "NP$": "NNP", "NPS$": "NNPS", "NNS$": "NN", "NR$": "NN", "NN$": "NN", "PN$": "NN",
    "VB": "VB", "VBD": "VBD", "VBG": "VBG", "VBN": "VBN",
    "BEZ": "VBZ", "BER": "VBP", "BED": "VBD", "BEN": "VBN", "BEG": "VBG",
    "HVZ": "VBZ", "HVR": "VBP", "HVD": "VBD", "HVN": "VBN", "HVG": "VBG",
    "DOZ": "VBZ", "DOR": "VBP", "DOD": "VBD", "DON": "VBN", "DOG": "VBG",
    "RB": "RB", "RBT": "RB", "RN": "RB", "RBR": "RBR", "QL": "RB",
    "ABN": "RB", "ABX": "RB", "NEG": "RB", "ABL": "RB",
    "PP$": "PRP$", "PPL": "PRP", "PPLS": "PRP", "PPSS": "PRP", "PPO": "PRP", "PPS": "PRP", "PN": "PRP",
    "IN": "IN", "CS": "IN", "CC": "CC", "TO": "TO", "MD": "MD", "RP": "RP",
    "FW": "FW", "UH": "UH", "EX": "EX",
    "OD": "CD", "CD": "CD", "CD$": "CD", "OD$": "CD",
    "WDT": "WDT", "WPS": "WP", "WPO": "WP", "WQL": "WRB", "WRB": "WRB",
    "HL": ".", "(": "(", ")": ")", ",": ",", ".": ".", ":": ":", ";": ":",
    "''": "''", "``": "``", "--": ":", "*": "NFP", "NIL": "SYM", "#": "SYM",
}
_BE = {"BED": "VBD", "BEG": "VBG", "BEN": "VBN", "BER": "VBP", "BEZ": "VBZ"}
_HV = {"HVD": "VBD", "HVG": "VBG", "HVN": "VBN", "HVR": "VBP", "HVZ": "VBZ"}
_DO = {"DOD": "VBD", "DOG": "VBG", "DON": "VBN", "DOR": "VBP", "DOZ": "VBZ"}
_LOG_SMOOTH = log(1e-6)


def simplify_brown_tag(tag: str) -> str:
    """Map a Brown tag to Penn Treebank style (strips -TL, +HV, * suffixes)."""
    tag = tag.strip().rstrip("*")
    if not tag:
        return "SYM"
    if tag in _BROWN_BASE:
        return _BROWN_BASE[tag]
    base = tag.split("+")[0].split("-")[0]
    if base in _BROWN_BASE:
        return _BROWN_BASE[base]
    if base.startswith("BE"):
        return _BE.get(base, "VB")
    if base.startswith("HV"):
        return _HV.get(base, "VB")
    if base.startswith("DO"):
        return _DO.get(base, "VB")
    return base


def normalize_sentences(
    sentences: Sequence[Sequence[Tuple[str, str]]],
) -> List[List[Tuple[str, str]]]:
    """Lowercase words and convert Brown tags to Penn Treebank style."""
    return [
        [(w.lower(), simplify_brown_tag(t)) for w, t in sent]
        for sent in sentences
    ]


@dataclass
class HMMPOSTagger:
    """Bigram HMM POS tagger with Laplace-smoothed log-probability tables."""

    smoothing: float = 1e-6
    tags: List[str] = field(default_factory=list)
    vocab: set = field(default_factory=set)

    # Indexed lookup tables built after training (fast Viterbi)
    _tag_idx: Dict[str, int] = field(default_factory=dict)
    _log_init: List[float] = field(default_factory=list)
    _log_trans: List[List[float]] = field(default_factory=list)   # [prev_idx][next_idx]
    _log_end: List[float] = field(default_factory=list)
    _log_emit: Dict[str, Dict[str, float]] = field(default_factory=dict)  # tag → {word: log_p}
    _log_unk: Dict[str, float] = field(default_factory=dict)              # tag → log_p(UNK|tag)

    def fit(self, tagged_sentences: Sequence[Sequence[Tuple[str, str]]]) -> None:
        """Count transitions/emissions from labelled sentences, then build log tables."""
        trans_counts: Dict[str, Counter] = defaultdict(Counter)
        emit_counts: Dict[str, Counter] = defaultdict(Counter)
        tag_counts: Counter = Counter()
        vocab: set = set()

        for sentence in tagged_sentences:
            prev = START_TAG
            for word, tag in sentence:
                word = word.lower()
                vocab.add(word)
                tag_counts[tag] += 1
                emit_counts[tag][word] += 1
                trans_counts[prev][tag] += 1
                prev = tag
            trans_counts[prev][END_TAG] += 1

        self.vocab = vocab
        self.tags = sorted(tag_counts)
        n = len(self.tags)
        s = self.smoothing
        vocab_size = len(vocab) + 1
        self._tag_idx = {t: i for i, t in enumerate(self.tags)}

        # Initial: P(tag | START)
        start_total = sum(trans_counts[START_TAG].values())
        self._log_init = [
            log((trans_counts[START_TAG][t] + s) / (start_total + s * n))
            for t in self.tags
        ]

        # Transition matrix: P(next | prev) for all tag pairs
        self._log_trans = []
        for prev in self.tags:
            total = sum(trans_counts[prev].values())
            row = [
                log((trans_counts[prev][nxt] + s) / (total + s * (n + 1)))
                for nxt in self.tags
            ]
            self._log_trans.append(row)

        # End: P(END | tag)
        self._log_end = [
            log((trans_counts[t][END_TAG] + s) /
                (sum(trans_counts[t].values()) + s * (n + 1)))
            for t in self.tags
        ]

        # Emission: only store observed (tag, word) pairs + one UNK per tag
        self._log_emit = {}
        self._log_unk = {}
        for tag in self.tags:
            total = sum(emit_counts[tag].values())
            denom = total + s * vocab_size
            self._log_emit[tag] = {
                w: log((c + s) / denom) for w, c in emit_counts[tag].items()
            }
            self._log_unk[tag] = log(s / denom)

    def _emit(self, tag: str, word: str) -> float:
        """Log P(word | tag); returns UNK probability if word unseen under this tag."""
        return self._log_emit[tag].get(word, self._log_unk[tag])

    def viterbi(
        self,
        sentence: Sequence[str],
        return_trace: bool = False,
    ) -> Tuple[List[str], Optional[dict]]:
        """Return the most probable tag sequence for a tokenised sentence."""
        words = [w.lower() if w.lower() in self.vocab else UNK_TOKEN for w in sentence]
        n_words = len(words)
        if n_words == 0:
            return [], None

        n_tags = len(self.tags)
        NEG_INF = float("-inf")

        # score[t][j] = best log-prob of reaching tag j at position t
        score = [[NEG_INF] * n_tags for _ in range(n_words)]
        back = [[-1] * n_tags for _ in range(n_words)]

        # Initialise first word
        w0 = words[0]
        for j, tag in enumerate(self.tags):
            score[0][j] = self._log_init[j] + self._emit(tag, w0)

        # Forward pass
        for t in range(1, n_words):
            wt = words[t]
            for j, tag in enumerate(self.tags):
                emit = self._emit(tag, wt)
                best_i, best_s = -1, NEG_INF
                for i in range(n_tags):
                    s = score[t - 1][i] + self._log_trans[i][j]
                    if s > best_s:
                        best_s, best_i = s, i
                score[t][j] = best_s + emit
                back[t][j] = best_i

        # Terminate: pick best final tag
        best_j, best_final = max(
            enumerate(score[-1][j] + self._log_end[j] for j in range(n_tags)),
            key=lambda x: x[1],
        )

        # Backtrack
        path = [0] * n_words
        path[-1] = best_j
        for t in range(n_words - 2, -1, -1):
            path[t] = back[t + 1][path[t + 1]]

        tags = [self.tags[j] for j in path]

        if not return_trace:
            return tags, None

        # Build human-readable trace for the notebook demo
        trace_scores = [
            {self.tags[j]: score[t][j] for j in range(n_tags)}
            for t in range(n_words)
        ]
        trace_back = [
            {self.tags[j]: (self.tags[back[t][j]] if back[t][j] >= 0 else None)
             for j in range(n_tags)}
            for t in range(n_words)
        ]
        return tags, {
            "words": list(sentence),
            "normalized_words": words,
            "viterbi": trace_scores,
            "backpointer": trace_back,
            "best_path": tags,
            "best_score": best_final,
        }

    def tag_sentence(self, sentence: str) -> List[Tuple[str, str]]:
        tokens = sentence.split()
        tags, _ = self.viterbi(tokens)
        return list(zip(tokens, tags))

    def get_transition_table(self, top_n: int = 15) -> List[Tuple[str, str, float]]:
        rows = [
            (self.tags[i], self.tags[j], self._log_trans[i][j])
            for i in range(len(self.tags))
            for j in range(len(self.tags))
        ]
        rows.sort(key=lambda x: x[2], reverse=True)
        return rows[:top_n]

    def get_emission_table(self, top_n: int = 15) -> List[Tuple[str, str, float]]:
        rows = [
            (tag, word, lp)
            for tag, word_dict in self._log_emit.items()
            for word, lp in word_dict.items()
        ]
        rows.sort(key=lambda x: x[2], reverse=True)
        return rows[:top_n]

    def evaluate(self, sentences: Sequence[Sequence[Tuple[str, str]]]) -> dict:
        """Token-level accuracy on a list of (word, gold_tag) sentences."""
        pred, gold = [], []
        for sent in sentences:
            words = [w for w, _ in sent]
            tags, _ = self.viterbi(words)
            pred.extend(tags)
            gold.extend(t for _, t in sent)
        correct = sum(p == g for p, g in zip(pred, gold))
        return {
            "token_accuracy": correct / len(gold) if gold else 0.0,
            "correct": correct,
            "total": len(gold),
        }
