# NPLTK: Nepali Language Processing Toolkit

NPLTK is a Python library for natural language processing (NLP) of Nepali (नेपाली) text. It has six modules: a normalizer, a tokenizer, a stop-word remover, a lemmatizer, a part-of-speech (POS) tagger and a named-entity recognizer (NER). Each one can be used on its own, or one after another as a pipeline.

NPLTK is a separate project from NLTK. It is built for Nepali and Devanagari text, which general-purpose tools handle poorly.

This README covers version 0.4.0. Install it from PyPI: https://pypi.org/project/npltk/

## Install

NPLTK needs Python 3.10 or later.

```bash
pip install npltk              # normalizer, tokenizer, stop words, lemmatizer
pip install "npltk[taggers]"   # adds the POS and NER taggers (installs PyTorch)
```

The plain install is about 1 MB and does not need PyTorch. The taggers need PyTorch and `pytorch-crf`, which the `taggers` extra installs.

To work on the code, clone the repository and install it in editable mode:

```bash
git clone https://github.com/anurag3345/npltk.git
cd npltk
pip install -e .
```

The tagger model files are not inside the package. Each one is downloaded the first time a tagger needs it (see Models below).

## Quick start

The usual order is: normalize, tokenize in word mode, then run whichever modules the task needs.

```python
from npltk import create_tokenizer, Lemmatizer, POSTagger, NERTagger
from npltk.normalizer import build_normalizer

text = build_normalizer().normalize("नेपालको राजधानी काठमाडौं हो ।").text
words = [t.text for t in create_tokenizer(mode="word").tokenize(text)]

POSTagger().tag_with_tokens(words)
# [('नेपाल', 'NP'), ('को', 'IKM'), ('राजधानी', 'NN'), ('काठमाडौं', 'NP'), ('हो', 'VVYN1'), ('।', 'YF')]
```

Stop-word removal and lemmatization are meant for search and classification. Do not apply them before POS tagging or NER, which need every word in its original form.

## Modules

Every output shown below was printed by the code.

### Normalizer

Nepali text often contains the same letter typed in different ways, for example a vowel sign built from two parts, or a colon used in place of a visarga. The normalizer makes these consistent.

```python
from npltk.normalizer import build_normalizer, NormalizerConfig

norm = build_normalizer()
result = norm.normalize("काठमाडाैं  दुर्इ पटक १०ः३० बजे")
result.text                          # 'काठमाडौं दुई पटक १०:३० बजे'
[t.rule for t in result.transforms]  # ['whitespace_normalize', 'vowel_repair', 'visarga_normalize']
```

`result.transforms` lists each rule that changed the text, with the text before and after.

By default it only unifies encodings and never changes words or numbers. Other rules are switched on with a preset or by hand:

```python
build_normalizer(NormalizerConfig.social_media()).normalize("धेरैैै राम्रो!!!!!! #नेपाल").text
# 'धेरै राम्रो!! # नेपाल'

build_normalizer(NormalizerConfig(digit_normalize=True)).normalize("२०८१").text
# '2081'
```

`NormalizerConfig.minimal()` keeps only Unicode normal form, whitespace and invisible-character cleanup.

### Tokenizer

The tokenizer has three modes.

| Mode | What it does | Use it for |
|---|---|---|
| `rule` | Splits text into words, numbers, punctuation, URLs and so on. Words stay as written | General processing |
| `word` | Same as `rule`, and also splits case markers and the plural off words | Input to the stop-word remover, lemmatizer and both taggers |
| `hybrid` | Cuts Devanagari words into SentencePiece sub-word pieces | Input to your own neural models |

```python
from npltk import create_tokenizer

text = "डा. शर्माले नेपालको काठमाडौंमा रु. १,५०० तिरे। उनीहरू गएका थिए।"

[t.text for t in create_tokenizer(mode="rule").tokenize(text)]
# डा. | शर्माले | नेपालको | काठमाडौंमा | रु. | १,५०० | तिरे | । | उनीहरू | गएका | थिए | ।

[t.text for t in create_tokenizer(mode="word").tokenize(text)]
# डा. | शर्मा | ले | नेपाल | को | काठमाडौं | मा | रु. | १,५०० | तिरे | । | उनी | हरू | गए | का | थिए | ।
```

If you do not pass a mode, you get `hybrid`. Pass `mode="word"` for anything that feeds the other modules.

Each token carries its text, its position in the input and a type, and `text[token.start:token.end] == token.text` always holds:

```python
tokens = create_tokenizer(mode="word").tokenize(text)
tokens[1].text, tokens[1].start, tokens[1].end, tokens[1].type.value
# ('शर्मा', 4, 9, 'WORD_DEV')
```

Token types are `WORD_DEV`, `SUBWORD_DEV`, `WORD_LAT`, `WORD_OTHER`, `NUM`, `ABBR`, `URL`, `EMAIL`, `HASHTAG`, `MENTION`, `PUNCT`, `EMOJI` and `SYMBOL`.

Sentences:

```python
from npltk.tokenizer.sentence_splitter import split_sentences

[s.text for s in split_sentences(text)]
# ['डा. शर्माले नेपालको काठमाडौंमा रु. १,५०० तिरे।', 'उनीहरू गएका थिए।']

tk = create_tokenizer(mode="word")
tk.tokenize_sentences(text)   # one entry per sentence, each with .sentence and .tokens
tk.detokenize(tokens)         # back to text
```

### Stop-word remover

The list has 352 words, chosen from the part-of-speech tags of the Nepali National Corpus. It contains markers such as को and ले as separate words, so give it word-mode tokens.

```python
from npltk.stop_word import StopWordRemover

kept, info = StopWordRemover().remove(tokens)
[t.text for t in kept]
# डा. | शर्मा | नेपाल | काठमाडौं | रु. | १,५०० | तिरे | । | गए | ।
info["removed_count"]   # 7
```

To use your own list, pass a file with one word per line: `StopWordRemover("my_list.txt")`.

### Lemmatizer

The lemmatizer returns the dictionary form of a word. Verbs come back as the infinitive in -नु. It accepts words with or without their markers attached, and works on one word at a time, without sentence context.

```python
from npltk import Lemmatizer

lem = Lemmatizer()
lem.lemmatize("नेपालको")   # 'नेपाल'
lem.lemmatize("गर्छन्")     # 'गर्नु'
lem.lemmatize("गरिएको")    # 'गर्नु'
lem.lemmatize("थियो")      # 'हुनु'
lem.lemmatize("राम्रा")     # 'राम्रो'
lem.lemmatize("भन्दा")      # 'भन्दा'  (a postposition, not a verb form)

lem.lemmatize_many(["तिरे", "गए", "थिए"])   # ['तिर्नु', 'जानु', 'हुनु']
```

To add or override entries, pass your own dictionary file in the format of `src/npltk/lemmatizer/data/lemma_dict.json`.

### POS tagger

A BiLSTM-CRF with a character encoder, trained on 200,000 sentences of the Nepali National Corpus. Tags are from the Nelralec tagset (111 tags).

```python
from npltk import POSTagger, create_tokenizer

words = [t.text for t in create_tokenizer(mode="word").tokenize("नेपालको राजधानी काठमाडौं हो ।")]
POSTagger(device="cpu").tag_with_tokens(words)
# [('नेपाल', 'NP'), ('को', 'IKM'), ('राजधानी', 'NN'), ('काठमाडौं', 'NP'), ('हो', 'VVYN1'), ('।', 'YF')]
```

`tag(words)` returns the tags alone, and `tag_text(text)` tokenizes in word mode and tags in one call. To load another checkpoint: `POSTagger(model_path="my_model.pth")`.

### NER tagger

Finds people (PER), places (LOC), organizations (ORG), dates (DATE) and events (EVENT). It tokenizes the text itself, in word mode.

```python
from npltk import NERTagger

ner = NERTagger(device="cpu")
ner.extract("नेपाल राष्ट्र बैंकले २०८१ असार १५ मा विज्ञप्ति जारी गर्‍यो ।")
# [{'text': 'नेपाल राष्ट्र बैंक', 'label': 'ORG', 'start': 0, 'end': 2, 'start_char': 0, 'end_char': 18},
#  {'text': '२०८१ असार १५', 'label': 'DATE', 'start': 4, 'end': 6, 'start_char': 21, 'end_char': 33}]

ner.tag("पुष्पकमल दाहाल काठमाडौं गए ।")
# [('पुष्पकमल', 'B-PER'), ('दाहाल', 'I-PER'), ('काठमाडौं', 'B-LOC'), ('गए', 'O'), ('।', 'O')]
```

`start` and `end` are token positions (inclusive); `start_char` and `end_char` index into the input string. `predict(text)` returns the tokens, the BIO tags and the entities together.

## Models

The POS and NER models are downloaded from the GitHub release the first time you create a `POSTagger` or `NERTagger`. Each file is checked against a SHA-256 hash and kept in `~/.cache/npltk/0.4.0/`, so later runs work offline.

| Model | File size | EverestNER / NNC result |
|---|---|---|
| POS tagger, BiLSTM-CRF | 16.6 MB | 99.13% token accuracy on the NNC test split |
| NER, small BiLSTM-CRF | 12.2 MB | 0.837 entity micro-F1 on the EverestNER test set |

The weights are stored in half precision. That halves the files and changes accuracy by at most 0.02 points against the full-precision checkpoints (POS 99.15%, NER 0.838). The NER file is the seed-1 run; over three seeds the small model averages 0.845 ± 0.006.

In the paper we also fine-tuned a multilingual BERT for NER (0.873, one run). It is a reference result only and is not distributed with NPLTK 0.4.0.

To download the models ahead of time, for example on a machine that will later be offline:

```bash
python -m npltk.download          # both models
python -m npltk.download pos      # just one
```

Set `NPLTK_HOME` to keep them somewhere other than `~/.cache/npltk`. If you already have a model file, pass it directly: `POSTagger(model_path="path/to/file.pt")`.


## Results

These numbers are from the accompanying paper, which describes the test data, the other tools and how each was run. In each row the tools were scored on the same data with the same metric.

| Module | Test | NPLTK 0.4.0 | Best other tool we could run |
|---|---|---|---|
| Normalizer | Lines that lose a letter or digit, 471,000 lines from 7 datasets | 0 | NPLTK 0.3.0: 60,131 of 207,000 |
| Tokenizer, word mode | Words segmented as in the Nepali National Corpus | 98.4% | 74.9% (Indic NLP, spaCy, NLTK) |
| Tokenizer, word mode | NER F1 from raw news text (EverestNER, same CRF) | 0.787 | 0.700 (iNLTK) |
| Lemmatizer | Lemma accuracy, UD Nepali-BK (646 words) | 89.8% | 68.6% (nepali-stemmer) |
| Lemmatizer | Verb lemma accuracy, same set (187 verbs) | 74% | 9% (nepali-stemmer) |
| Stop words | Function words removed, NNC test split | 98.8% | 87.5% (spaCy) |
| POS tagger | Token accuracy, clean NNC test split | 99.15% | 97.43% (most frequent tag per word) |
| NER, small model | Entity micro-F1, EverestNER test, mean of 3 seeds | 0.845 | 0.810 (CRF) |
| NER, fine-tuned mBERT (reference, not distributed) | Entity micro-F1, EverestNER test | 0.873 | 0.85 (published mBERT) |

Some limits you should know about:

- Only about 2% of the Nepali National Corpus was tagged by hand. The rest was tagged automatically at about 93% accuracy, so the POS score is largely agreement with that tagger. On the partly hand-tagged core sample the tagger scores 97.31%.
- The stop-word measure uses the same tag classes the list was built from.
- The BERT NER result is from a single run, so we do not claim it beats the published 0.85.
- The NER models were trained and tested on news text only.

On a laptop CPU the rule-based modules handle tens of thousands of sentences per second in under 45 MB of memory, since PyTorch is loaded only by the taggers. The POS tagger handles about 830 sentences per second and the small NER model about 300.

## Documentation

The `docs/` folder has the full documentation:

- [Getting started](docs/getting-started.md): install, a complete pipeline, offline use, common errors
- [API reference](docs/api-reference.md): every public class and function
- [How it works](docs/how-it-works.md): what each module does inside
- [Models and data](docs/models-and-data.md): model files, data files, where they come from and their licences
- [Reproducing the results](docs/reproducing-results.md): the scripts behind every number in the paper
- [Roadmap](docs/roadmap.md): what is planned next
- [Releasing](docs/releasing.md): steps for maintainers

## Tests

```bash
pip install -e ".[taggers]" pytest
python -m npltk.download
python -m pytest tests
```

There are 885 tests and they take about 10 seconds. The two tagger tests are skipped if the models have not been downloaded.

## Licence

The source code is released under the MIT licence; see `LICENSE`.

Some bundled files keep the terms of the data they come from. The details are in `NOTICE.md`; in short:

- **Lemmatizer verb data: LGPL 2.1.** `verb_stems.tsv`, `verb_rules.tsv`, `adjectives.txt` and `dictionary_words.txt` in `src/npltk/lemmatizer/data/` are derived from the Nepali Hunspell dictionary (`ne_NP`) of Madan Puraskar Pustakalaya and stay under the GNU LGPL 2.1.
- **Model weights: research and non-commercial use only.** The model files are not in the package but are downloaded from the release; the same terms apply. The POS model and the corpus-derived word lists come from the Nepali National Corpus, which is available for non-profit research. The NER models are trained on EverestNER, which allows non-commercial use only. The weights carry those restrictions. For commercial use, retrain on data whose licence allows it; the training code is MIT.

## Web demo

[npltk-web](https://github.com/anurag3345/npltk-web) is a small site with a playground that calls these modules through a FastAPI server. It runs locally; it is not a hosted service.

## Roadmap

Planned for later releases: human evaluation of the normalizer, tokenizer and lemmatizer; more transformer baselines; an optional transformer NER model; taggers that run without PyTorch; a CRF option for NER; contextual lemmatization; end-to-end retraining on word-mode text; support for social-media, code-mixed and romanized Nepali; a single pipeline call; and rebuild scripts for every data file. Details are in [docs/roadmap.md](docs/roadmap.md).

## Contributing

Bug reports and pull requests are welcome. See `CONTRIBUTING.md`. If you change the tokenizer, please re-run its benchmark scripts, since the POS and NER results depend on it.

## Citation

If you use NPLTK in your work, please cite:

```bibtex
@article{npltk2026,
  title   = {{NPLTK}: An Open-Source Modular Toolkit for Nepali Language Processing},
  author  = {Sharma, Anurag and Budha Magar, Anita and Parajuli, Apeksha and Katwal, Apeksha and Karki, Pukar},
  journal = {Purwanchal Campus Journal of Engineering and Technology},
  year    = {2026},
  note    = {Under review}
}
```

## Authors

Anurag Sharma, Anita Budha Magar, Apeksha Parajuli, Apeksha Katwal and Pukar Karki (project supervisor), Department of Electronics and Computer Engineering, Purwanchal Campus, Institute of Engineering, Tribhuvan University, Dharan.

We thank Madan Puraskar Pustakalaya for the Nepali spelling dictionary, and the creators of the Nepali National Corpus and EverestNER.
