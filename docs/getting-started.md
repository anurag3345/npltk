# Getting started

This page takes you from installation to a working pipeline. For the full list of options, see the [API reference](api-reference.md).

## Install

NPLTK needs Python 3.10 or later.

```bash
pip install npltk              # normalizer, tokenizer, stop words, lemmatizer
pip install "npltk[taggers]"   # also the POS and NER taggers
```

The plain install needs only `sentencepiece` and does not include PyTorch. The `taggers` extra adds PyTorch and `pytorch-crf`. If you already have PyTorch, pip keeps your version, as long as it is 2.0 or later.

PyTorch is only loaded when you create a `POSTagger` or `NERTagger`, so `import npltk` stays fast and light even when PyTorch is installed.

Check the install:

```bash
python -c "import npltk; print(npltk.__version__)"     # 0.4.0
```

## The models

The POS and NER models are not inside the pip package. The first time you create a `POSTagger` or `NERTagger`, its model file is downloaded from the project's GitHub release (16.6 MB for POS, 12.2 MB for NER), checked against a SHA-256 hash and stored in `~/.cache/npltk/0.4.0/`. Later runs use the stored copy and need no network.

To download both ahead of time, for example on a machine that will later be offline:

```bash
python -m npltk.download
```

[Models and data](models-and-data.md) covers the cache folder, mirrors and using your own model files.

## A complete pipeline

The usual order is: normalize, tokenize in word mode, then run the modules your task needs. Use the tokenizer's `word` mode for everything that feeds the other modules: it splits case markers such as को, ले and मा off their words, which the stop-word list, the lemmatizer and both taggers expect.

```python
from npltk import create_tokenizer, Lemmatizer, POSTagger, NERTagger
from npltk.normalizer import build_normalizer
from npltk.stop_word import StopWordRemover

normalizer = build_normalizer()
tokenizer = create_tokenizer(mode="word")
stopwords = StopWordRemover()
lemmatizer = Lemmatizer()
pos = POSTagger(device="cpu")
ner = NERTagger(device="cpu")

raw = "प्रधानमन्त्री पुष्पकमल दाहालले काठमाडौंमा नेपाल राष्ट्र बैंकका गभर्नरसँग बैठक गर्नुभयो।"

text = normalizer.normalize(raw).text
words = [t.text for t in tokenizer.tokenize(text)]
# ['प्रधानमन्त्री', 'पुष्पकमल', 'दाहाल', 'ले', 'काठमाडौं', 'मा', 'नेपाल', 'राष्ट्र', 'बैंक', 'का',
#  'गभर्नर', 'सँग', 'बैठक', 'गर्नुभयो', '।']

pos.tag(words)
# ['NN', 'NN', 'NP', 'IE', 'NP', 'II', 'NP', 'NN', 'NN', 'IKO', 'NN', 'II', 'NN', 'VVYN1', 'YF']

lemmatizer.lemmatize_many(words)
# [..., 'गर्नु', '।']        गर्नुभयो → गर्नु

kept, info = stopwords.remove(words)
info["removed_words"]
# ['ले', 'मा', 'का', 'सँग']

[(e["text"], e["label"]) for e in ner.extract(text)]
# [('पुष्पकमल दाहाल', 'PER'), ('काठमाडौं', 'LOC'), ('नेपाल राष्ट्र बैंक', 'ORG')]
```

Build each object once and reuse it. Creating a tagger loads its model, which takes a fraction of a second; tagging one sentence takes a few milliseconds.

Notice that the POS tagger labels the first name पुष्पकमल as a common noun (NN). The taggers make mistakes, mostly on names they never saw in training; the NER tagger gets the full name right here.

### Which steps to use

| Task | Steps |
|---|---|
| POS tagging, NER | normalize → word-mode tokens → tagger. Do **not** remove stop words or lemmatize first: the taggers need every word in its original form |
| Search, keyword extraction, topic counts | normalize → word-mode tokens → stop-word removal → lemmatizer |
| Your own neural model | normalize → `hybrid` mode (SentencePiece sub-words) |
| Text from social media | `build_normalizer(NormalizerConfig.social_media())`, then as above |

Strings or tokens: the stop-word remover, the lemmatizer and `POSTagger.tag` accept either the tokenizer's `Token` objects or plain strings. The stop-word remover returns the same kind it was given.

## Running on a GPU

Pass `device="cuda"` to either tagger. With no `device`, the taggers use CUDA if PyTorch can see a GPU and the CPU otherwise. The models are small, and on a CPU they handle about 830 (POS) and 300 (NER) sentences per second, so a GPU is rarely needed.

## Common errors

**`ImportError: POSTagger needs PyTorch and pytorch-crf`**
You installed the plain package. Run `pip install "npltk[taggers]"`.

**`OSError: Could not download the pos model ...`**
The machine has no network, or GitHub is blocked. Download the file on another machine with `python -m npltk.download`, then copy the folder `~/.cache/npltk/0.4.0/` across. You can also pass the file directly with `POSTagger(model_path="path/to/npltk-pos-0.4.0.pt")`.

**`OSError: The downloaded pos model is damaged or not the expected file`**
The download was cut off or altered. Run the same command again; a damaged file is never kept.

**The stop-word remover removes nothing, or the lemmatizer leaves को on words**
You tokenized in `rule` or `hybrid` mode, so markers are still attached (नेपालको is one token). Use `create_tokenizer(mode="word")`.

**`create_tokenizer()` cuts words into pieces**
With no `mode`, you get `hybrid`, which splits words into SentencePiece sub-words. Pass `mode="word"` or `mode="rule"`.

**Numbers changed from २०८१ to 2081**
Digit conversion is off by default. You turned it on with `NormalizerConfig(digit_normalize=True)` or a preset that includes it. Converting digits makes the NER tagger miss dates, because it was trained on Devanagari digits.
