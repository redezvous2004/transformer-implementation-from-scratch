# English → Vietnamese Transformer in PyTorch

The Transformer of [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) for machine translation: attention, positional
encoding, encoder, decoder and beam search as plain PyTorch modules, without `nn.Transformer`. A trained model for IWSLT'15
English → Vietnamese is included.

```text
I don't know what you're talking about.   ->  tôi không biết các bạn đang nói về cái gì.
He is poor . So he need to work hard      ->  anh ta nghèo. vì vậy anh ta cần phải làm việc chăm chỉ.
```

## Results

| Test set | Sentences | BLEU | BLEU, cleaned reference |
|---|---|---|---|
| IWSLT'15 tst2012 | 1,553 | **26.4** | 26.7 |
| IWSLT'15 tst2013 | 1,268 | **30.1** | 30.4 |

Measured with [`scripts/evaluate.py`](scripts/evaluate.py), beam 5; the scores and all translations are in [`results/`](results).

- **BLEU**: the reference is only lower-cased and un-escaped (sacreBLEU, default tokenizer). The model pays for the punctuation it never writes.
- **BLEU, cleaned reference**: the reference goes through the same cleaning as the training text (lower case, most punctuation removed).
  Papers score the original, cased text, so neither number can be compared directly with a published one.
- tst2013 was also watched during training (loss, and BLEU on its first 500 sentences). The saved model is the one of the last epoch,
  not the best epoch on tst2013. tst2012 was not used in the notebook.

## Use the trained model

```bash
pip install -r requirements.txt
```

Download the four files of the [`v1.0` release](../../releases/tag/v1.0) into `checkpoint/` (174 MB), then:

```python
from transformer.translator import Translator

print(Translator("checkpoint").translate("Machine learning helps doctors find diseases earlier."))
```

It runs on a CPU. To repeat the evaluation, get the IWSLT'15 test files (`tst2012.en`, `tst2012.vi`, …) and run:

```bash
python scripts/evaluate.py checkpoint data/tst2013.en data/tst2013.vi --output results/tst2013.json
```

## Code

| File | Content |
|---|---|
| [`transformer/model.py`](transformer/model.py) | Attention, positional encoding, encoder, decoder, masks |
| [`transformer/decoding.py`](transformer/decoding.py) | Batched beam search with a key/value cache |
| [`transformer/text.py`](transformer/text.py) | Tokenisation and vocabularies |
| [`scripts/convert_checkpoint.py`](scripts/convert_checkpoint.py) | Old pickled checkpoint → safetensors |
| [`tests/`](tests) | See below |
| [`translation_transformer.ipynb`](translation_transformer.ipynb) | The notebook that trained the model, with attention maps |

Details worth knowing:

- **Pre-norm.** Layer normalisation comes before each sub-layer, `x + dropout(f(norm(x)))`. The paper puts it after.
- **Key/value cache.** Without it, every new word means running the decoder on the whole sentence again. With it, only the new word is
  processed. A test checks that both give the same probabilities.
- **Length penalty.** Every added word lowers the probability of a sentence, so plain beam search likes short answers. Hypotheses are
  compared by `log p / length^0.7`.

The tests compare attention with PyTorch's own, check that no position sees later words, that padding changes nothing, that a wide
enough beam finds the same answer as brute force, and that a small model learns to copy its input:

```bash
python -m pytest
```

## Model and training

6 encoder and 6 decoder layers, `d_model` 512, 8 heads, feed-forward 2048, dropout 0.1, separate vocabularies of 42,498 English and 20,340
Vietnamese words, 86.7 M parameters. The notebook trains it for 30 epochs with Adam, 4,000 warm-up steps and label smoothing 0.1.

`full_model.pth` (Git LFS, 445 MB) is the original file saved by the notebook. It opens only with Python 3.9, torch 1.9, torchtext 0.10 and
spaCy, and unpickling a file can run code. The release holds the same weights as [safetensors](https://github.com/huggingface/safetensors)
in half precision. The notebook sized the decoder embedding by the English vocabulary; the converter drops the rows that no Vietnamese word can reach.

## Limits

- Words outside the vocabulary become `<unk>`. A subword vocabulary (BPE) would fix this and is the first thing to change in a new training run.
- The model writes lower case and only the punctuation `. , ?`, because of how its training text was cleaned.
- It was trained on TED talks. Expect weaker translations for other kinds of text.
