"""Load a released checkpoint folder and translate English to Vietnamese."""
from __future__ import annotations

import html
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .decoding import beam_search
from .model import Transformer
from .subword import SubwordTokenizer, join_words, split_words
from .text import EOS, SOS, Vocabulary, escape, tokenize, unescape


class WordText:
    """Text handling of the released model: whole words, lower case, HTML escapes (see text.py)."""

    def __init__(self, folder: Path) -> None:
        self.source, self.target = Vocabulary.load(folder / "vocab.en.json"), Vocabulary.load(folder / "vocab.vi.json")
        self.sizes = len(self.source), len(self.target)
        self.unk, self.source_pad, self.pad = self.source.unk, self.source.pad, self.target.pad
        self.sos, self.eos = self.target.ids[SOS], self.target.ids[EOS]
        self.prepare, self.finish = escape, unescape

    def encode(self, sentence: str) -> list[int]:
        return self.source.encode(tokenize(sentence))

    def decode(self, ids: list[int]) -> str:
        return self.target.decode(ids)


class SubwordText:
    """Text handling of the models trained with scripts/train.py: subwords, with capitals and punctuation."""

    def __init__(self, folder: Path) -> None:
        tokenizer = SubwordTokenizer.load(folder / "tokenizer.json")
        self.sizes = len(tokenizer), len(tokenizer)
        self.unk, self.source_pad, self.pad = tokenizer.unk, tokenizer.pad, tokenizer.pad
        self.sos, self.eos = tokenizer.sos, tokenizer.eos
        self.prepare, self.finish = split_words, join_words
        self.decode, self._encode = tokenizer.decode, tokenizer.encode

    def encode(self, sentence: str) -> list[int]:
        return self._encode(html.unescape(sentence))


class Translator:
    def __init__(self, folder: str | Path, device: str = "cpu") -> None:
        folder = Path(folder)
        self.device = device
        self.text = SubwordText(folder) if (folder / "tokenizer.json").exists() else WordText(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.model = Transformer(*self.text.sizes, **config)
        weights = {name: tensor.float() for name, tensor in load_file(folder / "model.safetensors").items()}
        if config.get("shared"):  # saved once, used three times
            weights["target_embedding.weight"] = weights["generator.weight"] = weights["source_embedding.weight"]
        self.model.load_state_dict(weights)
        self.model.to(device).eval()

    def translate_raw(self, sentences: list[str], beams: int = 5, batch_tokens: int = 600) -> list[str]:
        """Translate text that is already in the IWSLT form. The output is tokenised, as the model writes it."""
        encoded = [self.text.encode(s)[:200] or [self.text.unk] for s in sentences]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))  # similar lengths together: little padding
        results = [""] * len(encoded)
        while order:
            size = max(1, min(len(order), batch_tokens // len(encoded[order[-1]])))
            chunk, order = order[-size:], order[:-size]
            width = max(len(encoded[i]) for i in chunk)
            batch = torch.full((len(chunk), width), self.text.source_pad, device=self.device)
            for row, i in enumerate(chunk):
                batch[row, : len(encoded[i])] = torch.tensor(encoded[i])
            ids = beam_search(self.model, batch, self.text.pad, self.text.sos, self.text.eos, beams,
                              max_length=min(160, 2 * width + 20))
            for i, tokens in zip(chunk, ids):
                results[i] = self.text.decode(tokens)
        return results

    def translate(self, sentence: str, beams: int = 5) -> str:
        return self.text.finish(self.translate_raw([self.text.prepare(sentence)], beams)[0])
