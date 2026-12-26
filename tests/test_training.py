"""The subword tokenizer, and the whole path: train, stop, continue, load, translate."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

from transformer import Transformer
from transformer.subword import SPACE, SubwordTokenizer, join_words, learn_merges, split_words
from transformer.translator import Translator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train  # noqa: E402

TEXT = ["low lower lowest", "new newer newest", "wide wider widest", "Hello , world !"] * 10


def slow_merges(word_counts, merges):
    """The definition of the algorithm: count every pair again after each fusion."""
    words = {word: list(SPACE + word) for word in word_counts}
    learned = []
    for _ in range(merges):
        pairs = Counter()
        for word, symbols in words.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += word_counts[word]
        if not pairs or max(pairs.values()) < 2:
            break
        best = min(pairs, key=lambda pair: (-pairs[pair], pair))
        learned.append(best)
        for word, symbols in words.items():
            joined = "\0".join(symbols).split("\0")
            i = 0
            while i < len(joined) - 1:
                if (joined[i], joined[i + 1]) == best:
                    joined[i:i + 2] = [joined[i] + joined[i + 1]]
                i += 1
            words[word] = joined
    return learned


def test_fast_learning_equals_the_definition():
    random.seed(0)
    counts = Counter("".join(random.choices("abc", k=random.randint(1, 7))) for _ in range(300))
    assert learn_merges(counts, 40) == slow_merges(counts, 40)


def test_unseen_words_are_cut_and_put_back():
    tokenizer = SubwordTokenizer.train(TEXT, 45)
    ids = tokenizer.encode("lowest newer")
    assert tokenizer.decode(ids) == "lowest newer"
    unseen = "wowest"
    assert unseen not in " ".join(TEXT)
    assert tokenizer.unk not in tokenizer.encode(unseen) and tokenizer.decode(tokenizer.encode(unseen)) == unseen
    assert SubwordTokenizer.whole_words(TEXT, 45).encode(unseen) == [tokenizer.unk]


def test_dropout_changes_the_spelling_but_not_the_text():
    random.seed(0)
    tokenizer = SubwordTokenizer.train(TEXT, 45)
    spellings = {tuple(tokenizer.encode("lowest", dropout=0.5)) for _ in range(20)}
    assert len(spellings) > 1 and {tokenizer.decode(list(s)) for s in spellings} == {"lowest"}


def test_tokenizer_survives_saving(tmp_path):
    tokenizer = SubwordTokenizer.train(TEXT, 45)
    tokenizer.save(tmp_path / "t.json")
    assert SubwordTokenizer.load(tmp_path / "t.json").encode(TEXT[0]) == tokenizer.encode(TEXT[0])


@pytest.mark.parametrize("text", ["I don't know, really!", 'He said "hello" (twice).', "It costs 1,000.50 today."])
def test_people_get_back_normal_punctuation(text):
    assert join_words(split_words(text)) == text


def test_shared_embedding_is_one_table():
    model = Transformer(20, 20, d_model=16, layers=1, heads=2, d_ff=16, shared=True)
    assert model.generator.weight is model.source_embedding.weight is model.target_embedding.weight
    with pytest.raises(ValueError):
        Transformer(20, 30, shared=True)


def test_batches_keep_every_sentence_and_respect_the_limit():
    examples = [([5] * random.randint(1, 30), [2, *[6] * random.randint(1, 30), 3]) for _ in range(200)]
    batches = train.make_batches(examples, tokens=200, pad=1, shuffle=True)
    assert sum(len(source) for source, _ in batches) == 200
    assert all(max(source.numel(), target.numel()) <= 200 for source, target in batches)
    assert sum(int((target != 1).sum()) for _, target in batches) == sum(len(target) for _, target in examples)


@pytest.mark.parametrize("words", [False, True])
def test_train_continue_and_translate(tmp_path, monkeypatch, words):
    """A tiny model learns a word-for-word dictionary; the run is stopped half-way and continued."""
    random.seed(0)
    dictionary = {"red": "đỏ", "blue": "xanh", "cat": "mèo", "dog": "chó", "big": "to", "small": "nhỏ"}
    sentences = [random.choices(list(dictionary), k=random.randint(1, 4)) for _ in range(800)]
    for name, part in (("train", sentences[:760]), ("tst2012", sentences[760:])):
        (tmp_path / f"{name}.en").write_text("\n".join(" ".join(s) for s in part) + "\n", encoding="utf-8")
        (tmp_path / f"{name}.vi").write_text("\n".join(" ".join(dictionary[w] for w in s) for s in part) + "\n", encoding="utf-8")
    run = tmp_path / "run"
    command = ["train.py", "--data", str(tmp_path), "--output", str(run), "--vocabulary", "40", "--d-model", "32", "--layers", "1", "--heads", "2",
               "--d-ff", "64", "--dropout", "0", "--batch-tokens", "150", "--warmup", "60", "--rate", "0.005", "--device", "cpu", *["--words"] * words]
    for epochs in ("5", "14"):
        monkeypatch.setattr(sys, "argv", [*command, "--epochs", epochs])
        train.main()
    history = json.loads((run / "history.json").read_text())
    assert [h["epoch"] for h in history] == list(range(1, 15)) and history[-1]["validation_loss"] < history[4]["validation_loss"]
    translator = Translator(run)
    output = translator.translate_raw([" ".join(s) for s in sentences[760:]], beams=2)
    correct = sum(o == " ".join(dictionary[w] for w in s) for o, s in zip(output, sentences[760:]))
    assert correct >= 36, output[:5]
