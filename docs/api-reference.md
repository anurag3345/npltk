# API reference

This page lists every public class and function in NPLTK 0.4.0. Examples of each module in use are in the [README](../README.md) and in [Getting started](getting-started.md).

Contents:

- [Package](#package)
- [Normalizer](#normalizer)
- [Tokenizer](#tokenizer)
- [Stop-word remover](#stop-word-remover)
- [Lemmatizer](#lemmatizer)
- [POS tagger](#pos-tagger)
- [NER tagger](#ner-tagger)
- [Model files](#model-files)
- [Environment variables](#environment-variables)

## Package

```python
import npltk
npltk.__version__        # '0.4.0'
```

`npltk` exports `create_tokenizer`, `Lemmatizer`, `POSTagger` and `NERTagger`. The two taggers are imported on first use, so `import npltk` does not load PyTorch. Using a tagger without PyTorch installed raises an `ImportError` that tells you to run `pip install "npltk[taggers]"`.

## Normalizer

```python
from npltk.normalizer import build_normalizer, NormalizerConfig
```

### `build_normalizer(cfg=None) -> Normalizer`

Builds a normalizer from a `NormalizerConfig`. With no argument, the default configuration is used.

### `Normalizer.normalize(text) -> NormResult`

Runs the enabled rules in a fixed order (see [How it works](how-it-works.md#normalizer)). Normalizing a second time changes nothing.

### `NormResult`

| Field | Type | Meaning |
|---|---|---|
| `text` | `str` | The normalized text |
| `transforms` | `list[Transform]` | One entry for each rule that changed the text, in the order applied |

`Transform` has the fields `rule` (the rule's name), `before` and `after` (the text before and after the rule) and `meta` (a dict, usually empty).

### `NormalizerConfig`

A dataclass of on/off switches. Defaults:

| Switch | Default | What it does |
|---|---|---|
| `unicode_nfc` | on | Unicode NFC composition |
| `whitespace` | on | All kinds of space become one plain space |
| `invisible_chars` | on | Removes control and invisible format characters |
| `zwj_zwnj` | on | Keeps joiners where they shape a conjunct; removes stray ones |
| `halant_cleanup` | on | Collapses a repeated halant (्) |
| `diacritic_dedupe` | on | Collapses a vowel sign or nasal sign typed twice |
| `vowel_repair` | on | Rewrites vowels typed as two characters (ा + े → ो) |
| `visarga_normalize` | on | Colon between digits ↔ visarga after known words |
| `quotation_normalize` | on | Curly and angle quotes become straight quotes |
| `abbreviation_protect` | off | Shields the dots in abbreviations such as डा. from the other rules, then puts them back |
| `digit_normalize` | off | Converts digits: Devanagari to ASCII (२०८१ → 2081) |
| `digit_to_nepali` | off | With `digit_normalize`, converts the other way: ASCII to Devanagari |
| `repetition_compress` | off | A character repeated three or more times is shortened (never digits or dots) |
| `script_boundary_split` | off | Space between Latin and Devanagari inside one word |
| `hashtag_mention_split` | off | Separates # and @ from the word that follows |
| `postposition_split` | off | Splits case markers off words (the tokenizer's `word` mode does this better) |

The defaults only unify how letters are encoded; they never change words or numbers.

Presets:

- `NormalizerConfig.social_media()`: the defaults plus `repetition_compress`, `script_boundary_split` and `hashtag_mention_split`.
- `NormalizerConfig.minimal()`: only NFC, whitespace and invisible characters.

## Tokenizer

```python
from npltk import create_tokenizer
```

### `create_tokenizer(*, mode="hybrid", split_into_sentences=True, keep_punct=True, model_path=None, subword=True, preprocess=None, fallback_to_rule=True)`

| Argument | Meaning |
|---|---|
| `mode` | `"rule"`: words, numbers, punctuation, URLs and so on, as written. `"word"`: the same, plus case markers and the plural split off words (नेपालको → नेपाल को). `"hybrid"`: Devanagari words cut into SentencePiece sub-words |
| `split_into_sentences` | Whether `tokenize_sentences` groups tokens by sentence |
| `keep_punct` | Keep punctuation tokens |
| `model_path` | Hybrid mode only: a SentencePiece model to use instead of the bundled one |
| `subword` | Hybrid mode only: set to `False` to turn off the sub-word step |
| `preprocess` | Hybrid mode only: a function applied to the text first |
| `fallback_to_rule` | Hybrid mode only: if SentencePiece cannot load, warn and return a rule-mode tokenizer instead of raising |

The default is `hybrid`. Use `mode="word"` for anything that feeds the stop-word remover, the lemmatizer or the taggers.

Every tokenizer has these methods:

| Method | Returns |
|---|---|
| `tokenize(text)` | `list[Token]` |
| `tokenize_sentences(text)` | `list[TokenizedSentence]` |
| `detokenize(tokens)` | `str`: the tokens joined back, with a space only where the input had one |

### `Token`

A frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `text` | `str` | The token's text |
| `start`, `end` | `int` | Its position in the input; `text[start:end] == token.text` always holds |
| `type` | `TokenType` | One of `WORD_DEV`, `SUBWORD_DEV`, `WORD_LAT`, `WORD_OTHER`, `NUM`, `ABBR`, `URL`, `EMAIL`, `HASHTAG`, `MENTION`, `PUNCT`, `EMOJI`, `SYMBOL` |

`TokenizedSentence` has `sentence` (its text), `start`, `end` and `tokens`.

`Token`, `TokenType` and `TokenizedSentence` are in `npltk.tokenizer.types`.

### `split_sentences(text, enders=("।", "॥", "?", "!")) -> list[SentenceSpan]`

```python
from npltk.tokenizer.sentence_splitter import split_sentences
```

Splits text into sentences. Each `SentenceSpan` has `text`, `start` and `end`. A full stop also ends a sentence when it follows a word of three or more characters, so abbreviations such as डा. do not.

## Stop-word remover

```python
from npltk.stop_word import StopWordRemover
```

### `StopWordRemover(stopword_file=None)`

Loads the bundled list of 352 words, or your own file: one word per line, with lines starting with `#` ignored.

| Method or attribute | Returns |
|---|---|
| `remove(tokens)` | `(kept, info)`. `tokens` may be `Token` objects or strings, and `kept` is the same kind, in order. `info` is a dict with `removed_words` (list), `removed_count` (int) and `changed` (bool). For `Token` objects only word tokens are checked, so numbers and punctuation are never removed |
| `is_stopword(word)` | `bool` |
| `stopwords` | The list, as a `set[str]` |

The list holds markers such as को and ले as separate words, so give it word-mode tokens.

## Lemmatizer

```python
from npltk import Lemmatizer
```

### `Lemmatizer(dictionary_path=None, *, cache_size=50000, min_root_len=2)`

| Argument | Meaning |
|---|---|
| `dictionary_path` | A JSON file of irregular forms that replaces the bundled one. Format: `{"lemma": ["form", "form", ...]}`, for example `{"जानु": ["गयो", "गए"]}`. Copy `src/npltk/lemmatizer/data/lemma_dict.json` and add to it to keep the bundled entries |
| `cache_size` | How many recent results to remember |
| `min_root_len` | Kept for compatibility with 0.3; has no effect |

| Method | Returns |
|---|---|
| `lemmatize(word)` | `str`: the dictionary form. Verbs come back as the infinitive in -नु (गरिएको → गर्नु). Words that are not Devanagari come back unchanged |
| `lemmatize_many(words)` | `list[str]`. `words` may be strings or `Token` objects |

The lemmatizer looks at one word at a time, without the sentence around it.

## POS tagger

```python
from npltk import POSTagger
```

Needs `pip install "npltk[taggers]"`.

### `POSTagger(model_path=None, device=None)`

| Argument | Meaning |
|---|---|
| `model_path` | A model file to load. With none, the release model is used and downloaded on first use |
| `device` | `"cpu"`, `"cuda"` or another PyTorch device. With none, CUDA if available, otherwise the CPU |

| Method | Returns |
|---|---|
| `tag(words)` | `list[str]`: one tag per word. `words` may be strings or `Token` objects from the word-mode tokenizer |
| `tag_with_tokens(words)` | `list[tuple[str, str]]`: (word, tag) pairs |
| `tag_text(text)` | `list[tuple[str, str]]`: tokenizes `text` in word mode, then tags it |

| Attribute | Meaning |
|---|---|
| `tags` | The 111 tags the model can predict (Nelralec tagset) |
| `model_path` | The file that was loaded |
| `device` | The PyTorch device in use |

The tags follow the Nelralec tagset of the Nepali National Corpus, for example NN (common noun), NP (proper noun), II (postposition), IKM/IKO/IKF (genitive marker, by gender and number), IE (ergative marker), VVYN1 (finite verb) and YF (sentence-final punctuation).

## NER tagger

```python
from npltk import NERTagger
```

Needs `pip install "npltk[taggers]"`. Entity types are PER (people), LOC (places), ORG (organizations), DATE and EVENT.

### `NERTagger(model_path=None, device=None, tokenizer=None, tokenizer_mode="word")`

| Argument | Meaning |
|---|---|
| `model_path` | A model file to load. With none, the release model is used and downloaded on first use. 0.3.x checkpoints also load |
| `device` | As for `POSTagger` |
| `tokenizer` | A tokenizer object to use instead of building one |
| `tokenizer_mode` | The mode of the tokenizer it builds. Keep `"word"`: the model was trained on word-level tokens with markers split |

The NER tagger takes raw text and tokenizes it itself.

| Method | Returns |
|---|---|
| `extract(text)` | `list[dict]`: one dict per entity, with `text`, `label`, `start` and `end` (token positions, inclusive) and `start_char` and `end_char` (positions in `text`, so `text[start_char:end_char]` is the entity) |
| `tag(text)` | `list[tuple[str, str]]`: (token, BIO tag) pairs, such as `('पुष्पकमल', 'B-PER')` |
| `predict(text)` | `dict` with `tokens`, `tags` and `entities` |

## Model files

```python
from npltk import models
```

| Function | Does |
|---|---|
| `models.model_path(name, download=True)` | Path to the cached model file `"pos"` or `"ner"`, downloading it first if needed. With `download=False`, raises `FileNotFoundError` if it is missing |
| `models.download(*names)` | Downloads the named models, or both with no names; returns their paths |
| `models.cache_dir()` | The folder the models are kept in |

From the command line:

```bash
python -m npltk.download            # both models
python -m npltk.download pos ner    # by name
```

## Environment variables

| Variable | Effect |
|---|---|
| `NPLTK_HOME` | Keep models in this folder instead of `~/.cache/npltk`. A `0.4.0` subfolder is created inside it |
| `NPLTK_MODEL_URL` | Download from this address instead of the GitHub release: a mirror URL ending in `/`, or a local folder as `file:///path/to/folder/`. The SHA-256 check still applies |
