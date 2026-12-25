"""Tokenisation and vocabularies, matching how the released checkpoint was trained.

The IWSLT'15 files are pre-tokenised and HTML-escaped ("it &apos;s"). Training dropped ';' and lower-cased everything, so
the model reads and writes "& apos" where a person writes an apostrophe. `escape`/`unescape` hide that from the user.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

UNK, PAD, SOS, EOS = "<unk>", "<pad>", "<sos>", "<eos>"
_NOISE = re.compile(r"[*\"“”\n\\…+\-/=()‘•:\[\]|’!;]")


@lru_cache(maxsize=1)
def _tokenizer():
    import spacy  # only the rule-based English tokenizer is used, so no spaCy model has to be downloaded

    return spacy.blank("en").tokenizer


def tokenize(sentence: str) -> list[str]:
    text = re.sub(r" +", " ", _NOISE.sub(" ", sentence))
    text = re.sub(r",+", ",", text)
    text = re.sub(r"\?+", "?", text).lower()
    return [token.text for token in _tokenizer()(text) if token.text != " "]


def escape(sentence: str) -> str:
    """Plain English -> the escaped form of the training data. Text that is already escaped is left alone."""
    if "&apos;" in sentence or "&quot;" in sentence:
        return sentence
    sentence = sentence.replace("’", "'").replace("&", "&amp;")
    sentence = re.sub(r"(\w)n't\b", r"\1n &apos;t", sentence)
    return sentence.replace("'", " &apos;").replace('"', " &quot; ")


def unescape(sentence: str) -> str:
    """Model output -> readable text."""
    sentence = re.sub(r"& ?apos ?", "'", sentence)
    sentence = re.sub(r"& ?quot", '"', sentence)
    sentence = re.sub(r"& ?amp", "&", sentence)
    return re.sub(r" +([,.?!])", r"\1", sentence).strip()


class Vocabulary:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.ids = {token: i for i, token in enumerate(tokens)}
        self.unk, self.pad = self.ids[UNK], self.ids[PAD]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.ids.get(token, self.unk) for token in tokens]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.tokens[i] for i in ids)

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.tokens, ensure_ascii=False), encoding="utf-8")
