"""Compare the translations of two models on the same test set.

    python scripts/compare.py data/tst2013.vi results/words/tst2013.txt results/subword/tst2013.txt \
        --source data/tst2013.en --tokenizer runs/words/tokenizer.json --output results/comparison_tst2013.json

  * difference  - BLEU(second) - BLEU(first), lower case, as `bleu` in scripts/evaluate.py.
  * interval_95 - paired bootstrap: the sentences are drawn again at random 1,000 times and both models are scored on each draw.
                  If the interval does not contain 0, the difference is not luck of the test set.
  * with --source and --tokenizer: the same scores on the sentences that have at least one English word the tokenizer
    turns into <unk>, and on the others.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer.subword import SubwordTokenizer  # noqa: E402
from transformer.text import unescape  # noqa: E402


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").rstrip("\n").split("\n")


def bootstrap(reference: list[str], first: list[str], second: list[str], draws: int = 1000, seed: int = 0) -> dict:
    """BLEU of both, the difference, and its 95 % interval over random draws of the sentences."""
    metric = BLEU()
    stats = [np.array(metric._extract_corpus_statistics(output, [reference])) for output in (first, second)]

    def score(rows: np.ndarray) -> float:
        return metric._compute_score_from_stats(list(rows.sum(0))).score

    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(draws):
        pick = rng.integers(0, len(reference), len(reference))
        differences.append(score(stats[1][pick]) - score(stats[0][pick]))
    return {"sentences": len(reference), "first": round(score(stats[0]), 2), "second": round(score(stats[1]), 2),
            "difference": round(score(stats[1]) - score(stats[0]), 2),
            "interval_95": [round(float(np.percentile(differences, q)), 2) for q in (2.5, 97.5)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="a whole-word tokenizer.json, to find the sentences with unknown words")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reference = [unescape(html.unescape(line)).lower() for line in lines(args.reference)]
    first, second = ([unescape(line).lower() for line in lines(path)] for path in (args.first, args.second))
    if not len(reference) == len(first) == len(second):
        raise SystemExit("the three files must have the same number of lines")
    result = {"first": str(args.first.as_posix()), "second": str(args.second.as_posix()), "all": bootstrap(reference, first, second)}

    if args.source and args.tokenizer:
        tokenizer = SubwordTokenizer.load(args.tokenizer)
        unknown = [tokenizer.unk in tokenizer.encode(" ".join(html.unescape(line).split())) for line in lines(args.source)]
        for name, keep in (("with_unknown_word", True), ("without_unknown_word", False)):
            rows = [i for i, flag in enumerate(unknown) if flag == keep]
            result[name] = bootstrap(*([part[i] for i in rows] for part in (reference, first, second)))

    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
