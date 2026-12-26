"""Train an English -> Vietnamese model from the IWSLT'15 text files. Works on a CPU.

    python scripts/train.py --data data --output runs/subword --epochs 12
    python scripts/train.py --data data --output runs/words --epochs 12 --words     # whole words instead of subwords, for comparison

`data` must contain train.en, train.vi, tst2012.en and tst2012.vi. tst2012 is only used to follow the training; tst2013 is never read here.
The folder can be given to scripts/evaluate.py and to Translator. If it already holds an unfinished run, the run continues.
"""
from __future__ import annotations

import argparse
import copy
import html
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer import Transformer, make_source_mask, make_target_mask  # noqa: E402
from transformer.subword import SubwordTokenizer  # noqa: E402

LONGEST = 100  # tokens; longer training sentences are left out (about 1 %)


def read(path: Path) -> list[str]:
    return [" ".join(html.unescape(line).split()) for line in path.read_text(encoding="utf-8").rstrip("\n").split("\n")]


def encode(tokenizer: SubwordTokenizer, pairs: list[tuple[str, str]], dropout: float = 0.0) -> list[tuple[list[int], list[int]]]:
    encoded = [(tokenizer.encode(en, dropout), [tokenizer.sos, *tokenizer.encode(vi, dropout), tokenizer.eos]) for en, vi in pairs]
    return [(en, vi) for en, vi in encoded if 0 < len(en) <= LONGEST and 2 < len(vi) <= LONGEST]


def make_batches(examples: list[tuple[list[int], list[int]]], tokens: int, pad: int, shuffle: bool) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Sentences of similar length go together, so that little time is spent on padding. A batch has at most `tokens` target positions."""
    order = sorted(range(len(examples)), key=lambda i: (len(examples[i][1]) + (random.random() * 4 if shuffle else 0), len(examples[i][0])))
    batches, start = [], 0
    while start < len(order):
        end, longest = start, 0
        while end < len(order):
            longest = max(longest, len(examples[order[end]][0]), len(examples[order[end]][1]))
            if end > start and longest * (end - start + 1) > tokens:
                break
            end += 1
        rows = [examples[i] for i in order[start:end]]
        batches.append(tuple(torch.nn.utils.rnn.pad_sequence([torch.tensor(row[side]) for row in rows], batch_first=True, padding_value=pad)
                             for side in (0, 1)))
        start = end
    if shuffle:
        random.shuffle(batches)
    return batches


def compute_loss(model: Transformer, source: torch.Tensor, target: torch.Tensor, pad: int, smoothing: float) -> tuple[torch.Tensor, int]:
    """Sum of the losses of the real words, and their number. The decoder reads the target up to a word and must predict the next one."""
    inputs, expected = target[:, :-1], target[:, 1:]
    logits = model(source, inputs, make_source_mask(source, pad), make_target_mask(inputs, pad))
    loss = F.cross_entropy(logits.flatten(0, 1), expected.flatten(), ignore_index=pad, label_smoothing=smoothing, reduction="sum")
    return loss, int((expected != pad).sum())


@torch.no_grad()
def validation_loss(model: Transformer, batches: list, pad: int, device: str) -> float:
    model.eval()
    total, words = 0.0, 0
    for source, target in batches:
        loss, count = compute_loss(model, source.to(device), target.to(device), pad, 0.0)
        total, words = total + loss.item(), words + count
    return total / words


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--words", action="store_true", help="whole words, the rare ones become <unk>")
    parser.add_argument("--vocabulary", type=int, default=8000)
    parser.add_argument("--subword-dropout", type=float, default=0.0, help="share of fusions ignored at random in the training text")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-tokens", type=int, default=3000)
    parser.add_argument("--rate", type=float, default=1.5e-3, help="highest learning rate, reached after --warmup steps")
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--limit", type=int, help="only the first N training sentences")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    train = list(zip(read(args.data / "train.en"), read(args.data / "train.vi"), strict=True))[: args.limit]
    valid = list(zip(read(args.data / "tst2012.en"), read(args.data / "tst2012.vi"), strict=True))
    args.output.mkdir(parents=True, exist_ok=True)
    state_file = args.output / "training_state.pt"
    state = torch.load(state_file, weights_only=True) if state_file.exists() else None
    if state:
        tokenizer = SubwordTokenizer.load(args.output / "tokenizer.json")
    else:
        build = SubwordTokenizer.whole_words if args.words else SubwordTokenizer.train
        tokenizer = build([sentence for pair in train for sentence in pair], args.vocabulary)
        tokenizer.save(args.output / "tokenizer.json")
    pad = tokenizer.pad

    config = {"d_model": args.d_model, "layers": args.layers, "heads": args.heads, "d_ff": args.d_ff, "dropout": args.dropout, "max_length": 200,
              "shared": True}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    model = Transformer(len(tokenizer), len(tokenizer), **config).to(args.device)
    average = copy.deepcopy(model)  # moving average of the weights: translates better than the last weights
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    step, first, history = 0, 0, []
    if state:
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        step, first, history = state["step"], state["epoch"], state["history"]
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {len(tokenizer)} tokens, starting at epoch {first + 1}", flush=True)

    valid_batches = make_batches(encode(tokenizer, valid), args.batch_tokens, pad, shuffle=False)
    for epoch in range(first, args.epochs):
        random.seed(args.seed * 1000 + epoch)
        batches = make_batches(encode(tokenizer, train, args.subword_dropout), args.batch_tokens, pad, shuffle=True)
        started, total, words = time.perf_counter(), 0.0, 0
        model.train()
        for number, (source, target) in enumerate(batches, 1):
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = args.rate * min(step / args.warmup, (args.warmup / step) ** 0.5)
            loss, count = compute_loss(model, source.to(args.device), target.to(args.device), pad, args.smoothing)
            optimizer.zero_grad()
            (loss / count).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            keep = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for slow, fast in zip(average.parameters(), model.parameters()):
                    slow.lerp_(fast, 1 - keep)
            total, words = total + loss.item(), words + count
            if number % 200 == 0:
                print(f"  {number}/{len(batches)}  loss {total / words:.3f}  {words / (time.perf_counter() - started):.0f} words/s", flush=True)
        history.append({"epoch": epoch + 1, "step": step, "train_loss": round(total / words, 4),
                        "validation_loss": round(validation_loss(average, valid_batches, pad, args.device), 4),
                        "minutes": round((time.perf_counter() - started) / 60, 1)})
        print(json.dumps(history[-1]), flush=True)
        weights = {name: tensor.detach().half().cpu().contiguous().clone() for name, tensor in average.state_dict().items()
                   if name not in ("target_embedding.weight", "generator.weight")}  # the same table as source_embedding
        save_file(weights, args.output / "model.safetensors")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        torch.save({"model": model.state_dict(), "average": average.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "epoch": epoch + 1,
                    "history": history}, state_file)


if __name__ == "__main__":
    main()
