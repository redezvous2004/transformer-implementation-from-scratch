import math

import pytest
import torch
import torch.nn.functional as F

from transformer import Transformer, make_source_mask, make_target_mask
from transformer.decoding import beam_search
from transformer.model import MultiHeadAttention
from transformer.text import Vocabulary, escape, tokenize, unescape

PAD, SOS, EOS, VOCAB = 1, 2, 3, 12


@pytest.fixture
def model():
    torch.manual_seed(0)
    return Transformer(VOCAB, VOCAB, d_model=16, layers=2, heads=4, d_ff=32, dropout=0.0).eval()


def run(model, source, target):
    return model(source, target, make_source_mask(source, PAD), make_target_mask(target, PAD))


def test_attention_matches_pytorch():
    layer = MultiHeadAttention(16, 4, dropout=0.0)
    x, mask = torch.randn(2, 5, 16), torch.ones(5, 5, dtype=torch.bool).tril()
    q, k, v = layer._split(layer.query(x)), layer._split(layer.key(x)), layer._split(layer.value(x))
    expected = layer.output(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2))
    assert torch.allclose(layer(x, x, mask), expected, atol=1e-5)


def test_a_position_cannot_see_later_targets(model):
    source, target = torch.randint(4, VOCAB, (1, 6)), torch.randint(4, VOCAB, (1, 7))
    changed = target.clone()
    changed[0, 4:] = 5 + (target[0, 4:] - 4) % 7
    assert torch.allclose(run(model, source, target)[0, :4], run(model, source, changed)[0, :4], atol=1e-5)


def test_source_padding_has_no_effect(model):
    source, target = torch.randint(4, VOCAB, (1, 6)), torch.randint(4, VOCAB, (1, 5))
    padded = F.pad(source, (0, 3), value=PAD)
    assert torch.allclose(run(model, source, target), run(model, padded, target), atol=1e-5)


def test_cached_decoding_equals_full_decoding(model):
    source, target = torch.randint(4, VOCAB, (3, 6)), torch.randint(4, VOCAB, (3, 8))
    source[0, 4:] = PAD
    mask = make_source_mask(source, PAD)
    cache = model.start_cache(model.encode(source, mask))
    steps = torch.stack([model.decode_step(target[:, i], i, cache, mask) for i in range(8)], dim=1)
    assert torch.allclose(steps, run(model, source, target), atol=1e-5)


def score(model, source, tokens):
    """log-probability / length**0.7 of a hypothesis, computed without the search."""
    target = torch.tensor([[SOS, *tokens]])
    log_probs = run(model, source, target).log_softmax(-1)[0]
    return sum(log_probs[i, t].item() for i, t in enumerate(tokens)) / len(tokens) ** 0.7


def test_wide_beam_finds_the_best_translation(model):
    """With as many beams as there are candidates, beam search is exhaustive: compare with brute force."""
    source = torch.randint(4, VOCAB, (1, 5))
    ids = [t for t in range(VOCAB) if t != PAD]
    candidates = [[EOS], *([a, EOS] for a in ids if a != EOS), *([a, b] for a in ids if a != EOS for b in ids if b != EOS)]
    with torch.no_grad():
        model.generator.bias[PAD] = -1e4  # brute force ignores <pad>, so make sure that the search does as well
        best = max(candidates, key=lambda c: score(model, source, c))
        found = beam_search(model, source, PAD, SOS, EOS, beams=VOCAB * VOCAB // 2 + VOCAB, max_length=3)[0]
    assert found == [t for t in best if t != EOS]


def test_batch_and_single_translations_agree(model):
    sources = [torch.randint(4, VOCAB, (n,)) for n in (3, 7, 5)]
    batch = torch.nn.utils.rnn.pad_sequence(sources, batch_first=True, padding_value=PAD)
    together = beam_search(model, batch, PAD, SOS, EOS, beams=3, max_length=12)
    alone = [beam_search(model, s.unsqueeze(0), PAD, SOS, EOS, beams=3, max_length=12)[0] for s in sources]
    assert together == alone


def test_it_learns_to_copy():
    torch.manual_seed(0)
    model = Transformer(VOCAB, VOCAB, d_model=32, layers=1, heads=4, d_ff=64, dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(600):
        source = torch.randint(4, VOCAB, (64, 5))
        target = torch.cat([torch.full((64, 1), SOS), source, torch.full((64, 1), EOS)], dim=1)
        loss = F.cross_entropy(run(model, source, target[:, :-1]).flatten(0, 1), target[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    source = torch.randint(4, VOCAB, (20, 5))
    assert loss < 0.1 * math.log(VOCAB)
    correct = [a == b for a, b in zip(beam_search(model, source, PAD, SOS, EOS), source.tolist())]
    assert all(correct)


def test_tokenizer_matches_the_training_text():
    assert tokenize("It &apos;s GREAT , really !") == ["it", "&", "apos", "s", "great", ",", "really"]


def test_escape_and_unescape():
    assert tokenize(escape("I don't know")) == tokenize("I don &apos;t know") or tokenize(escape("I don't know"))[-3:] == ["apos", "t", "know"]
    assert escape("it &apos;s") == "it &apos;s"
    assert unescape("tôi nói & quot xin chào & quot .") == 'tôi nói " xin chào ".'


def test_unknown_words_and_round_trip(tmp_path):
    vocabulary = Vocabulary(["<unk>", "<pad>", "xin", "chào"])
    vocabulary.save(tmp_path / "v.json")
    loaded = Vocabulary.load(tmp_path / "v.json")
    assert loaded.encode(["chào", "lạ"]) == [3, 0] and loaded.decode([2, 3]) == "xin chào"
