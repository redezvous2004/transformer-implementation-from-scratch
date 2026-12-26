"""Corpus BLEU on an IWSLT'15 English-Vietnamese test set.

    python scripts/evaluate.py checkpoint/ data/tst2013.en data/tst2013.vi --output results/tst2013.json

Scores:
  * bleu            - everything in lower case. The only one that compares the two kinds of models.
  * bleu_cased      - capitals count. Only for the models of scripts/train.py, which write them.
  * bleu_normalised - the reference goes through the cleaning of the notebook's training text (lower case, most punctuation removed).
                      Only for the released model, which writes that way.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

import sacrebleu
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer.text import tokenize, unescape  # noqa: E402
from transformer.translator import SubwordText, Translator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--beams", type=int, default=5)
    parser.add_argument("--limit", type=int, help="only the first N sentences")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source = args.source.read_text(encoding="utf-8").rstrip("\n").split("\n")[: args.limit]
    reference = args.reference.read_text(encoding="utf-8").rstrip("\n").split("\n")[: args.limit]
    if len(source) != len(reference):
        raise SystemExit(f"{len(source)} source lines but {len(reference)} reference lines")

    translator = Translator(args.checkpoint, args.device)
    started = time.perf_counter()
    output = translator.translate_raw(source, args.beams)
    seconds = time.perf_counter() - started

    # tokenize="none": the IWSLT files are already split into words
    plain = sacrebleu.corpus_bleu([unescape(o).lower() for o in output], [[unescape(html.unescape(r)).lower() for r in reference]])
    if isinstance(translator.text, SubwordText):
        name, other = "bleu_cased", sacrebleu.corpus_bleu(output, [[html.unescape(r) for r in reference]], tokenize="none", force=True)
    else:
        name, other = "bleu_normalised", sacrebleu.corpus_bleu(output, [[" ".join(tokenize(r)) for r in reference]], tokenize="none", force=True)
    result = {"test_set": args.source.stem, "sentences": len(source), "beams": args.beams, "bleu": round(plain.score, 2),
              name: round(other.score, 2), "brevity_penalty": round(other.bp, 3), "seconds": round(seconds, 1)}
    print(json.dumps(result))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        args.output.with_suffix(".txt").write_text("\n".join(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
