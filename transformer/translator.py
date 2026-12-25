"""Load a released checkpoint folder and translate English to Vietnamese."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .decoding import beam_search
from .model import Transformer
from .text import EOS, SOS, Vocabulary, escape, tokenize, unescape


class Translator:
    def __init__(self, folder: str | Path, device: str = "cpu") -> None:
        folder = Path(folder)
        self.device = device
        self.source = Vocabulary.load(folder / "vocab.en.json")
        self.target = Vocabulary.load(folder / "vocab.vi.json")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.model = Transformer(len(self.source), len(self.target), **config)
        weights = {name: tensor.float() for name, tensor in load_file(folder / "model.safetensors").items()}
        self.model.load_state_dict(weights)
        self.model.to(device).eval()

    def translate_raw(self, sentences: list[str], beams: int = 5, batch_tokens: int = 600) -> list[str]:
        """Translate text that is already in the IWSLT form. The output is tokenised and lower case, as the model writes it."""
        encoded = [self.source.encode(tokenize(s))[:200] or [self.source.unk] for s in sentences]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))  # similar lengths together: little padding
        results = [""] * len(encoded)
        while order:
            size = max(1, min(len(order), batch_tokens // len(encoded[order[-1]])))
            chunk, order = order[-size:], order[:-size]
            width = max(len(encoded[i]) for i in chunk)
            batch = torch.full((len(chunk), width), self.source.pad, device=self.device)
            for row, i in enumerate(chunk):
                batch[row, : len(encoded[i])] = torch.tensor(encoded[i])
            ids = beam_search(self.model, batch, self.target.pad, self.target.ids[SOS], self.target.ids[EOS], beams,
                              max_length=min(160, 2 * width + 20))
            for i, tokens in zip(chunk, ids):
                results[i] = self.target.decode(tokens)
        return results

    def translate(self, sentence: str, beams: int = 5) -> str:
        return unescape(self.translate_raw([escape(sentence)], beams)[0])
