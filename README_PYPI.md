# NPLTK: Nepali Language Processing Toolkit

NPLTK is a Python library for natural language processing (NLP) of Nepali (नेपाली) text. It has six modules: a normalizer, a tokenizer, a stop-word remover, a lemmatizer, a part-of-speech (POS) tagger and a named-entity recognizer (NER). Each one can be used on its own, or one after another as a pipeline.

NPLTK is a separate project from NLTK. It is built for Nepali and Devanagari text, which general-purpose tools handle poorly.

- Source code and issues: https://github.com/anurag3345/npltk
- Documentation: https://github.com/anurag3345/npltk/tree/main/docs
- Changes in each version: https://github.com/anurag3345/npltk/blob/main/CHANGELOG.md

## Install

```bash
pip install npltk              # normalizer, tokenizer, stop words, lemmatizer
pip install "npltk[taggers]"   # adds the POS and NER taggers (installs PyTorch)
```

NPLTK needs Python 3.10 or later. The plain install is about 1 MB and does not need PyTorch.

The POS and NER model files (16.6 MB and 12.2 MB) are downloaded the first time a tagger is created, checked against a SHA-256 hash, and cached in `~/.cache/npltk`. To fetch them ahead of time, run `python -m npltk.download`.

## Quick start

Normalize, tokenize in word mode, then run the modules you need.

```python
from npltk import create_tokenizer, Lemmatizer, POSTagger, NERTagger
from npltk.normalizer import build_normalizer
from npltk.stop_word import StopWordRemover

text = build_normalizer().normalize("नेपालको राजधानी काठमाडौं हो ।").text
tokens = create_tokenizer(mode="word").tokenize(text)
words = [t.text for t in tokens]
# ['नेपाल', 'को', 'राजधानी', 'काठमाडौं', 'हो', '।']

POSTagger().tag_with_tokens(words)
# [('नेपाल', 'NP'), ('को', 'IKM'), ('राजधानी', 'NN'), ('काठमाडौं', 'NP'), ('हो', 'VVYN1'), ('।', 'YF')]

NERTagger().extract("नेपाल राष्ट्र बैंकले २०८१ असार १५ मा विज्ञप्ति जारी गर्‍यो ।")
# 'नेपाल राष्ट्र बैंक' ORG, '२०८१ असार १५' DATE (with token and character positions)

Lemmatizer().lemmatize_many(["गरिएको", "थियो", "राम्रा"])
# ['गर्नु', 'हुनु', 'राम्रो']

kept, info = StopWordRemover().remove(tokens)
[t.text for t in kept]
# ['नेपाल', 'राजधानी', 'काठमाडौं', '।']
```

Stop-word removal and lemmatization are for search and classification. Do not apply them before POS tagging or NER. The stop-word remover, the lemmatizer and `POSTagger.tag` accept either the tokenizer's `Token` objects or plain strings.

## What each module does

**Normalizer.** Makes different encodings of the same letters consistent (काठमाडाैं becomes काठमाडौं) and reports every change it made. By default it never changes words or numbers. A social-media preset and options such as digit conversion are available.

**Tokenizer.** Three modes. `rule` splits text into words, numbers, punctuation, URLs and similar units. `word` also splits case markers and the plural off words (नेपालको becomes नेपाल + को); the other modules expect this mode. `hybrid` cuts words into SentencePiece sub-word pieces and is the default when no mode is given. Every token records its character offsets. A sentence splitter that handles abbreviations such as डा. and रु. is included.

**Stop-word remover.** 352 words chosen from the part-of-speech tags of the Nepali National Corpus. You can supply your own list.

**Lemmatizer.** Returns the dictionary form of a word, and the infinitive in -नु for verbs (गर्छन्, गरिएको → गर्नु). It combines a table of irregular forms, marker splitting, 1,460 conjugation rules over 6,081 verb stems, and adjective agreement.

**POS tagger.** A BiLSTM-CRF with a character encoder, using the Nelralec tagset.

**NER tagger.** Finds PER, LOC, ORG, DATE and EVENT. The model is a small BiLSTM-CRF (12 MB download) that runs on a CPU.

## Results

From the accompanying paper. In each row the other tools were scored on the same data with the same metric.

| Module | Test | NPLTK 0.4.0 | Best other tool we could run |
|---|---|---|---|
| Tokenizer, word mode | Words segmented as in the Nepali National Corpus | 98.4% | 74.9% |
| Lemmatizer | Lemma accuracy, UD Nepali-BK | 89.8% | 68.6% |
| Stop words | Function words removed, NNC test split | 98.8% | 87.5% |
| POS tagger | Token accuracy, NNC test split | 99.15% | 97.43% (most frequent tag) |
| NER, small model | Entity micro-F1, EverestNER test, 3 seeds | 0.845 ± 0.006 | 0.810 (CRF) |

Most of the Nepali National Corpus was tagged automatically, so the POS score is largely agreement with that tagger; on the partly hand-tagged core sample it is 97.31%. The full comparison and its limits are on the GitHub page.

## Planned

Human evaluation of the normalizer, tokenizer and lemmatizer; more transformer baselines; an optional transformer NER model; taggers that run without PyTorch; a CRF option for NER; contextual lemmatization; support for social-media, code-mixed and romanized Nepali; and a single pipeline call. The full list is in `docs/roadmap.md` on GitHub.

## Licence

The code is MIT-licensed. Two kinds of bundled data keep their own terms:

- The lemmatizer's verb stems, conjugation rules, adjective list and dictionary word list are derived from the Nepali Hunspell dictionary of Madan Puraskar Pustakalaya and remain under the GNU LGPL 2.1.
- The POS and NER model weights, which are downloaded separately, are trained on the Nepali National Corpus (non-profit research use) and EverestNER (non-commercial use only), and inherit those restrictions. For commercial use, retrain on data that allows it.

Details are in `NOTICE.md` in the repository.

## Citation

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

Anurag Sharma, Anita Budha Magar, Apeksha Parajuli, Apeksha Katwal and Pukar Karki (project supervisor), Department of Electronics and Computer Engineering, Purwanchal Campus, Institute of Engineering, Tribhuvan University, Dharan, Nepal.
