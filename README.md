# English → Vietnamese Transformer in PyTorch

The Transformer of [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) for machine translation: attention, positional
encoding, encoder, decoder and beam search as plain PyTorch modules, without `nn.Transformer`. It comes with a subword tokenizer (BPE),
a training script that runs on a laptop CPU, and two trained models for IWSLT'15 English → Vietnamese.

```text
I don't know what you're talking about.   ->  Tôi không biết bạn đang nói gì.
He is poor . So he need to work hard      ->  Anh ta nghèo. Anh ta cần làm việc chăm chỉ.
```

## Results

BLEU on IWSLT'15 English → Vietnamese, beam 5. tst2012 has 1,553 sentences, tst2013 has 1,268.

| Model | Parameters | Vocabulary | Trained on | tst2012 | tst2013 |
|---|---|---|---|---|---|
| Large, from the notebook (`v1.0`) | 86.7 M | whole words, 42,498 + 20,340 | GPU, 30 epochs | 26.4 | 30.1 * |
| Small, whole words | 7.6 M | whole words, 8,000 shared | laptop CPU, 10 epochs | 24.7 | 26.7 |
| **Small, subwords (`v2.0`)** | 7.6 M | **BPE, 8,000 shared** | laptop CPU, 10 epochs | **26.9** | **29.6** |

\* The large model's training watched tst2013 (loss, and BLEU on its first 500 sentences), so 30.1 is not a clean test score.
The small models used tst2012 to follow training and never saw tst2013 before the final scoring.

- **BLEU** here is lower case, with the reference un-escaped (sacreBLEU, default tokenizer). It is the only score the three models
  share: the large model writes lower case and only `. , ?`. The small models also write capitals and all punctuation; their
  case-sensitive BLEU is 24.4 / 26.4 (whole words) and 25.9 / 28.8 (subwords). Papers score cased text with their own tokenisation,
  so none of these numbers can be compared directly with a published one.
- The two small models differ **only** in the vocabulary: same size, same layers, same 10 epochs, same seed.
- Measured with [`scripts/evaluate.py`](scripts/evaluate.py); scores and all translations are in [`results/`](results).

### Why subwords help

A vocabulary of 8,000 whole words cannot hold every word. The rest become `<unk>`, in the input and in the translation.
The whole-word model writes `<unk>` 1,275 times in its translation of tst2013, for example:

```text
English:      ... I would spend my entire life in North Korea ...
whole words:  ... tôi sẽ dành cả đời mình ở Bắc <unk> <unk> ...
subwords:     ... tôi sẽ dành cả cuộc sống ở Bắc Triều Tiên ...
```

BPE starts from single characters and keeps merging the most frequent pair of neighbours until the vocabulary is full. Frequent words
end up whole and rare words are cut into known pieces, so nothing has to become `<unk>`.

[`scripts/compare.py`](scripts/compare.py) splits the test set in two: sentences with at least one English word that the whole-word
vocabulary lacks, and the others. The interval comes from a paired bootstrap: the sentences are drawn again at random 1,000 times and
both models are scored on each draw. If it does not contain 0, the difference is not luck of the test set.

| tst2013 | Sentences | Whole words | Subwords | Difference | 95 % interval |
|---|---|---|---|---|---|
| All | 1,268 | 26.7 | 29.6 | +2.9 | +2.3 to +3.5 |
| With an unknown word | 847 | 24.2 | 28.2 | +4.0 | +3.3 to +4.7 |
| Without | 421 | 35.1 | 34.9 | −0.2 | −1.1 to +0.9 |

The whole gain comes from the sentences with rare words. On the others, subwords bring nothing; on tst2012 they are even a little worse
there (−1.3, interval −2.1 to −0.5), maybe because a word cut into pieces is harder to learn than a whole word.
Files: [`results/comparison_tst2013.json`](results/comparison_tst2013.json), [`results/comparison_tst2012.json`](results/comparison_tst2012.json).

## Use a trained model

```bash
pip install -r requirements.txt
```

Download the three files of the [`v2.0` release](../../releases/tag/v2.0) (small subword model, 15 MB) into `checkpoint/`, then:

```python
from transformer.translator import Translator

print(Translator("checkpoint").translate("I don't know what you're talking about."))
```

It runs on a CPU, about 0.1 s per sentence. The four files of the [`v1.0` release](../../releases/tag/v1.0) (large model, 174 MB) load
the same way. To repeat the evaluation, get the IWSLT'15 files (`tst2012.en`, `tst2012.vi`, …) and run:

```bash
python scripts/evaluate.py checkpoint data/tst2013.en data/tst2013.vi --output results/subword/tst2013.json
```

## Train a model

`data/` must hold the IWSLT'15 files `train.en`, `train.vi`, `tst2012.en` and `tst2012.vi`.

```bash
python scripts/train.py --data data --output runs/subword --epochs 10
python scripts/train.py --data data --output runs/words --epochs 10 --words     # whole words, for comparison
```

The two models above took about 6 hours each, side by side on one Intel Core i5-13500H. The script:

- learns the BPE vocabulary from the training text (8,000 pieces in about 10 seconds), shared by English and Vietnamese, so that the
  input and output embeddings can be one matrix;
- puts sentences of similar length in the same batch (at most 3,000 target tokens), so that little time goes on padding;
- uses Adam with 2,000 warm-up steps then a learning rate falling as 1/√step, label smoothing 0.1, gradient clipping at 1;
- keeps a moving average of the weights, which translates better than the last weights, and saves it in half precision;
- saves everything after each epoch: stopped, it continues where it was;
- can drop merges at random in the training text (`--subword-dropout`, [BPE-dropout](https://arxiv.org/abs/1910.13267)). This was
  not used for the models above.

## Code

| File | Content |
|---|---|
| [`transformer/model.py`](transformer/model.py) | Attention, positional encoding, encoder, decoder, masks |
| [`transformer/decoding.py`](transformer/decoding.py) | Batched beam search with a key/value cache |
| [`transformer/subword.py`](transformer/subword.py) | BPE tokenizer: learning the merges, cutting words, joining them back |
| [`transformer/text.py`](transformer/text.py) | Tokenisation and vocabularies of the large model |
| [`transformer/translator.py`](transformer/translator.py) | Loads either kind of model and translates |
| [`scripts/train.py`](scripts/train.py) | Training |
| [`scripts/evaluate.py`](scripts/evaluate.py) | BLEU on a test set |
| [`scripts/compare.py`](scripts/compare.py) | Two models on the same test set: difference, bootstrap interval, sentences with unknown words |
| [`scripts/convert_checkpoint.py`](scripts/convert_checkpoint.py) | Old pickled checkpoint → safetensors |
| [`tests/`](tests) | See below |
| [`translation_transformer.ipynb`](translation_transformer.ipynb) | The notebook that trained the large model, with attention maps |

Details worth knowing:

- **Pre-norm.** Layer normalisation comes before each sub-layer, `x + dropout(f(norm(x)))`. The paper puts it after.
- **Key/value cache.** Without it, every new word means running the decoder on the whole sentence again. With it, only the new word is
  processed. A test checks that both give the same probabilities.
- **Length penalty.** Every added word lowers the probability of a sentence, so plain beam search likes short answers. Hypotheses are
  compared by `log p / length^0.7`.
- **Fast BPE training.** Merging a pair only changes the counts of the words that contain it, so the script updates those words
  instead of counting everything again. A test checks it against the slow, obvious version.

The tests compare attention with PyTorch's own, check that no position sees later words, that padding changes nothing, that a wide
enough beam finds the same answer as brute force, that a small model learns to copy its input, that the tokenizer gives back the exact
text, that a tiny model trained, stopped half-way and continued learns its task, and that the bootstrap of `compare.py` behaves:

```bash
python -m pytest
```

## The large model

6 encoder and 6 decoder layers, `d_model` 512, 8 heads, feed-forward 2048, dropout 0.1, separate vocabularies of 42,498 English and 20,340
Vietnamese words. The notebook trains it for 30 epochs with Adam, 4,000 warm-up steps and label smoothing 0.1. The small models have
3 + 3 layers, `d_model` 256, 4 heads and feed-forward 1024.

`full_model.pth` (Git LFS, 445 MB) is the original file saved by the notebook. It opens only with Python 3.9, torch 1.9, torchtext 0.10 and
spaCy, and unpickling a file can run code. The `v1.0` release holds the same weights as [safetensors](https://github.com/huggingface/safetensors)
in half precision. The notebook sized the decoder embedding by the English vocabulary; the converter drops the rows that no Vietnamese word can reach.

## Limits

- The small models are small and saw each sentence only 10 times. They make mistakes a larger model would not, for example
  *Machine learning helps doctors…* → *Việc học sinh giúp các bác sĩ…* ("students"), and *the capital of Vietnam* → *vốn của Việt Nam*
  (capital as money).
- The large model writes lower case and only the punctuation `. , ?`, because of how its training text was cleaned, and turns rare words into `<unk>`.
- All models were trained on TED talks. Expect weaker translations for other kinds of text.
- Each small model was trained once, with one seed. The difference between them is far larger than the bootstrap interval, but how much
  it would move with another seed was not measured.
