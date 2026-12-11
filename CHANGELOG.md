# Changelog

## 0.4.0 (2026-12-11)

### Added

- Tokenizer `word` mode: splits case markers and the plural off words (नेपालको → नेपाल को), guided by a list of 31,526 lexemes. It matches the word segmentation of the Nepali National Corpus for 98.4% of words, and is what the taggers use.
- Retrained POS tagger: BiLSTM-CRF with a character CNN, trained on 200,000 sentences of the Nepali National Corpus, 111 tags. 99.15% token accuracy on a leak-free test split.
- Retrained NER tagger: smaller BiLSTM-CRF (5.8M parameters) with character convolutions of widths 2–5. Entity micro-F1 0.845 ± 0.006 over three seeds on EverestNER (0.759 for the 0.3 model).
- New lemmatizer: verb analysis with 6,081 verb stems and 1,460 conjugation rules, attached particles, adjective agreement. 89.8% on UD Nepali-BK gold lemmas (71.5% before); verbs 74% (24% before).
- New stop-word list: 352 words chosen from National Corpus tags (15 before).
- NER entities carry `start_char` and `end_char` positions in the input text.
- `POSTagger.tag_text(text)` tokenizes and tags in one call.
- Models download on first use from the GitHub release, are checked against a SHA-256 hash and are cached; `python -m npltk.download` fetches them ahead of time. `NPLTK_HOME` and `NPLTK_MODEL_URL` set the cache folder and the download address.
- `NormalizerConfig.social_media()` and `NormalizerConfig.minimal()` presets.
- 885 tests, a `docs/` folder, and the `experiments/` scripts and results behind every number in the paper.
- PyPI page: fuller summary, keywords, and links to the source, documentation and changelog (0.3.2 had none, which made it hard to find in search).

### Changed

- PyTorch is optional. `pip install npltk` installs only `sentencepiece`; the taggers need `pip install "npltk[taggers]"`. PyTorch is loaded only when a tagger is created, so the other modules use under 45 MB of memory.
- The model files are no longer inside the package (about 1 MB now). They are stored in half precision: 16.6 MB (POS) and 12.2 MB (NER).
- The normalizer never changes words or numbers by default. Digit conversion and marker splitting are off by default.
- `StopWordRemover.remove`, `Lemmatizer.lemmatize_many` and `POSTagger.tag` accept plain strings as well as `Token` objects.
- Python 3.10 or later is required.
- Released under the MIT licence; bundled data and model files keep their own terms (see `NOTICE.md`).

### Fixed

- The NER model failed to load in 0.3.2 (it was saved with a different CRF library).
- The normalizer merged a word ending in a halant with the next word, compressed repeated digits (1000 → 100), and removed joiners inside conjuncts.
- The lemmatizer cut names short (अमेरिका → अमेरि, शर्मा → शर्).
- The tokenizer split words at joiners, did not treat ॥ and curly quotes as punctuation, and lost spacing when detokenizing.
- `StopWordRemover.remove` silently removed nothing when given a list of strings.
- Model and data files were missing from source installs; the `sentencepiece` pin had no Python 3.13 wheels.

## 0.3.2

Previous release on PyPI.
