"""Byte-pair-style subwords (Sennrich et al., https://arxiv.org/abs/1508.07909), written out in full.

A word starts as single characters. The pair of neighbours seen most often in the training text becomes one symbol, again and again, until the
vocabulary is full. Frequent words end up whole, rare words are cut into known pieces: nothing has to become <unk>.
"""
from __future__ import annotations

import heapq
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

UNK, PAD, SOS, EOS = "<unk>", "<pad>", "<sos>", "<eos>"
SPECIAL = [UNK, PAD, SOS, EOS]
SPACE = "▁"  # marks the beginning of a word, so that the spaces can be put back
_WORD = re.compile(r"\d+(?:[.,]\d+)*|\w+(?:-\w+)*|'\w*|[^\w\s]")


def split_words(sentence: str) -> str:
    """Plain text -> the form of the IWSLT files, where words and punctuation are separated by spaces ("I don 't know .")."""
    return " ".join(_WORD.findall(html.unescape(sentence).replace("’", "'")))


def join_words(sentence: str) -> str:
    """The opposite, for people: no space before a comma, inside quotes or brackets."""
    sentence = re.sub(r" +([,.?!:;)\]%]|')", r"\1", sentence)
    sentence = re.sub(r"([(\[]) +", r"\1", sentence)
    return re.sub(r'" ([^"]*?) ?"', r'"\1"', sentence)


def learn_merges(word_counts: Counter[str], merges: int) -> list[tuple[str, str]]:
    """The `merges` most useful fusions, in order. Only the words that contain the fused pair are updated, which keeps it fast."""
    words = [list(SPACE + word) for word in word_counts]
    counts = list(word_counts.values())
    pairs: Counter[tuple[str, str]] = Counter()
    where = defaultdict(set)
    for i, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pairs[pair] += counts[i]
            where[pair].add(i)
    heap = [(-count, pair) for pair, count in pairs.items()]
    heapq.heapify(heap)
    learned = []
    while heap and len(learned) < merges:
        count, pair = heapq.heappop(heap)
        if -count != pairs[pair]:  # out of date: the count has changed since it was put in the heap
            if pairs[pair] > 0:
                heapq.heappush(heap, (-pairs[pair], pair))
            continue
        if -count < 2:
            break
        learned.append(pair)
        changed = set()
        for i in where.pop(pair):
            for old in zip(words[i], words[i][1:]):
                pairs[old] -= counts[i]
                changed.add(old)
            words[i] = merge(words[i], pair)
            for new in zip(words[i], words[i][1:]):
                pairs[new] += counts[i]
                where[new].add(i)
                changed.add(new)
        for other in changed:
            if pairs[other] > 0:
                heapq.heappush(heap, (-pairs[other], other))
    return learned


def merge(symbols: list[str], pair: tuple[str, str]) -> list[str]:
    result, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            result.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return result


class SubwordTokenizer:
    """One vocabulary for both languages, so that names and numbers have the same id on each side."""

    def __init__(self, tokens: list[str], merges: list[tuple[str, str]] | None) -> None:
        self.tokens = tokens
        self.ids = {token: i for i, token in enumerate(tokens)}
        self.merges = merges
        self.ranks = {pair: rank for rank, pair in enumerate(merges or [])}
        self.unk, self.pad, self.sos, self.eos = (self.ids[token] for token in SPECIAL)
        self._cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.tokens)

    @classmethod
    def train(cls, sentences: list[str], size: int) -> SubwordTokenizer:
        counts = Counter(word for sentence in sentences for word in sentence.split())
        letters = Counter()
        for word, count in counts.items():
            letters.update({letter: count for letter in set(SPACE + word)})
        alphabet = [letter for letter, count in letters.most_common() if count >= 5]
        merges = learn_merges(counts, size - len(alphabet) - len(SPECIAL))
        return cls(list(dict.fromkeys(SPECIAL + alphabet + [a + b for a, b in merges])), merges)

    @classmethod
    def whole_words(cls, sentences: list[str], size: int) -> SubwordTokenizer:
        """No subwords: the most frequent words, the others become <unk>. For comparison."""
        counts = Counter(word for sentence in sentences for word in sentence.split())
        return cls(SPECIAL + [SPACE + word for word, _ in counts.most_common(size - len(SPECIAL))], None)

    def pieces(self, word: str, dropout: float = 0.0) -> list[str]:
        """`dropout` ignores some fusions at random, to show the model several spellings of a word (https://arxiv.org/abs/1910.13267)."""
        if self.merges is None:
            return [SPACE + word]
        symbols = list(SPACE + word)
        while len(symbols) > 1:
            known = [(self.ranks[pair], pair) for pair in zip(symbols, symbols[1:])
                     if pair in self.ranks and (not dropout or random.random() >= dropout)]
            if not known:
                break
            symbols = merge(symbols, min(known)[1])
        return symbols

    def encode(self, sentence: str, dropout: float = 0.0) -> list[int]:
        """A sentence whose words are already separated by spaces -> ids."""
        ids: list[int] = []
        for word in sentence.split():
            if dropout:
                ids += [self.ids.get(piece, self.unk) for piece in self.pieces(word, dropout)]
                continue
            if word not in self._cache:
                self._cache[word] = [self.ids.get(piece, self.unk) for piece in self.pieces(word)]
            ids += self._cache[word]
        return ids

    def decode(self, ids: list[int]) -> str:
        text = "".join(f" {UNK} " if i == self.unk else self.tokens[i] for i in ids if i not in (self.pad, self.sos, self.eos))
        return " ".join(text.replace(SPACE, " ").split())

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"tokens": self.tokens, "merges": self.merges}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SubwordTokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["tokens"], None if data["merges"] is None else [tuple(pair) for pair in data["merges"]])
