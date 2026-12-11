# How it works

This page explains what each module does inside, for contributors and for anyone who wants to know why a module gives the output it does. File paths are relative to `src/npltk/`.

## Normalizer

Files: `normalizer/rules.py` (the rules), `normalizer/config.py` (which rules are on), `normalizer/__init__.py` (their order), `normalizer/core.py` (runs them and records what changed).

Each rule is a small class with an `apply(text)` method. `build_normalizer` puts the enabled rules in a fixed order, and `normalize` runs them one after another, recording a `Transform` for each rule that changed something.

| Order | Rule | Default | What it does |
|---|---|---|---|
| 1 | Unicode NFC | on | Puts the text in one Unicode composition form |
| 2 | Invisible characters | on | Removes control characters and invisible format characters (byte-order mark, soft hyphen, direction marks) |
| 3 | Joiners | on | Keeps a zero-width joiner or non-joiner after a halant, where it shapes a conjunct (गर्‍यो). Removes stray ones next to Devanagari, digits or spaces. Leaves emoji sequences alone |
| 4 | Whitespace | on | Turns every kind of Unicode space into a plain space and collapses runs |
| 5 | Halant | on | Collapses a repeated halant |
| 6 | Repeated signs | on | Collapses a vowel sign, nasal sign, visarga or nukta typed twice; of an anusvara and chandrabindu stacked together, keeps the first |
| 7 | Vowel repair | on | Rewrites vowels typed as two characters: ा + े → ो, ा + ै → ौ, अ + ा → आ, ए + े → ऐ, र + ् + इ → ई; drops a stray े or ै after ो, ौ or ी |
| 8 | Visarga and colon | on | A visarga between digits becomes a colon (१०ः३० → १०:३०). A colon after a fixed list of words (पुन, प्राय, दु, नि and others) becomes a visarga |
| 9 | Quotation marks | on | Curly and angle quotes become straight quotes |
| 10 | Digits | off | Devanagari digits to ASCII, or the reverse |
| 11 | Repetition | off | Compresses a character repeated three or more times, never digits or dots |
| 12 | Abbreviation protect | off | Hides the dots in abbreviations from the splitting rules |
| 13 | Script boundary | off | Puts a space between Latin and Devanagari inside one word, except in URLs and e-mail addresses |
| 14 | Hashtag and mention | off | Separates # and @ from the word, only at the start of a token |
| 15 | Postposition split | off | Hands each word to the tokenizer's marker splitter |
| 16 | Abbreviation restore | with 12 | Puts the dots back |

Invisible characters are removed before spaces are collapsed. In the other order, removing a character that sat next to a space would leave a double space, and normalizing the output again would change it.

Version 0.3 had four rules on by default that damaged text: it merged a word ending in a halant with the next word, compressed repeated digits (1000 → 100), removed joiners inside conjuncts, and converted digits. All four are fixed or off by default in 0.4.0.

## Tokenizer

Files: `tokenizer/rule_engine.py`, `postposition.py`, `word_segmenter.py`, `hybrid_tokenizer.py`, `sentence_splitter.py`, `detokenize.py`, `factory.py`, `types.py`, and the data in `tokenizer/data/` and `tokenizer/models/`.

### Rule engine (`rule` mode)

One regular expression with named alternatives runs over the text. At each position the first alternative that matches wins, so the order matters:

1. URL
2. E-mail address
3. Hashtag, then mention (only where no letter or digit comes just before)
4. Abbreviation: two or more short Devanagari parts each followed by a dot (वि.सं.), a listed title with one dot (डा., रु.), or the Latin equivalents
5. Number: digits with internal separators (१,५००, २०८१-०१-१५, १०:३०), optionally with an ordinal ending (५औं)
6. Devanagari word, which may contain joiners
7. Latin word, which may contain an apostrophe or hyphen (COVID-19)
8. Emoji, including joined sequences
9. A run of punctuation ("...", "?!"), then a single punctuation mark
10. Whitespace and invisible characters, which are skipped
11. A word in any other script
12. Any other single character, as a symbol

Every match becomes a token with its start and end position, so the offsets are exact by construction.

### Marker splitting (`word` mode)

Each Devanagari word from the rule engine goes to the splitter in `postposition.py`. The splitter looks for a marker at the end of the word and decides whether to cut it off. It relies on a list of 31,526 lexemes (`tokenizer/data/lexemes.txt`): words that are regularly found with case markers of their own in a 5.6-million-line news corpus.

For a word that ends in a marker, with the rest called the stem:

| Marker class | Markers | Rule |
|---|---|---|
| Plural | हरू, हरु | Split from any stem of two or more characters |
| Dative | लाई | Split from a known stem, unless the whole word is itself a lexeme (जुलाई) |
| Unambiguous | बाट, देखि, सम्म, सँग, द्वारा, भित्र, भन्दा, स्थित and others | Split from a known stem; from an unknown stem of three or more characters if the whole word is not a lexeme |
| Postposition words | पछि, अघि, बीच, तिर, माथि, बारे and others | Split from a known stem only |
| Ambiguous | को, का, की, ले, मा, मै, कै, नै, जी | Split from a known stem if the whole word is not a lexeme. को, का and की after a verb form ending in ए or े are always split (गरे + को). को, ले, मा and का are also split from an unknown stem of four or more characters when the whole word is unknown, except का after ि |

The check "the whole word is itself a lexeme" keeps सीमा, एमाले and नगरपालिका whole: each takes markers of its own (सीमाको, एमालेले). The check "the stem is a lexeme" stops अमेरिका becoming अमेरि + का. The splitter then repeats on the stem, so केटाहरूले becomes केटा + हरू + ले.

This is the segmentation the Nepali National Corpus uses, and the one the POS and NER models were trained on. It matches the corpus's segmentation for 98.4% of words.

### Sub-words (`hybrid` mode)

Each Devanagari word is passed to the bundled SentencePiece model (`tokenizer/models/nepali_tokenizer.model`, Unigram, 64,000 pieces). A piece that starts with a dependent vowel sign, or that would break a conjunct, is joined to the piece before it, so no piece boundary falls inside a written syllable. If the pieces do not spell the word exactly, the word is kept whole.

### Sentence splitter

It runs on the rule engine's tokens. A sentence ends:

- after ।, ॥, ? or ! (or a run of them), plus any closing quotes or brackets;
- after a full stop that follows a word of three or more characters and is followed by a space and another word, so डा. and रु. do not end a sentence;
- at a blank line.

A terminator inside parentheses does not end the sentence, unless the parenthesis has been open for more than twelve tokens.

### Detokenizer

Two tokens are joined without a space when one ended exactly where the next began in the input, so detokenizing word-mode tokens gives back नेपालको, not नेपाल को.

## Stop-word remover

Files: `stop_word/remover.py`, `stop_word/nepali_stopwords.txt`.

The remover loads the list into a set and drops every word whose text is in it. Given `Token` objects, it checks only word tokens, so numbers, punctuation and symbols are never dropped.

The list has 352 words, chosen from the training split of the Nepali National Corpus by their part-of-speech tags (see [Models and data](models-and-data.md#how-the-data-files-were-built)). It holds markers such as को and ले as separate entries, which is why it needs word-mode tokens.

## Lemmatizer

Files: `lemmatizer/lemmatizer.py`, `lemmatizer/verb_analyzer.py`, `lemmatizer/dict_lookup.py`, and the files in `lemmatizer/data/`.

For one word, in order:

1. **Irregular forms.** Look the word up in `lemma_dict.json` (छ, थियो, भयो → हुनु; गयो → जानु; उस → ऊ). If it is there, stop.
2. **Attached particles.** Remove मात्र, पट्टि, सम्बन्धी, सँगै, झैँ or पनि if what is left is a known word.
3. **Markers.** Split with the tokenizer's marker splitter, here also given 30,176 dictionary words. If it splits, keep the stem. A stem ending in a halant that is not a known word cancels the split (ठिक्का is not ठिक् + का). A pronoun followed by a postposition stays whole (त्यसपछि).
4. **Verb analysis** on the stem, or on the whole word if nothing was split. It is skipped for the 3,231 words that are rarely verbs in the National Corpus, except for a stem before को, का or की that ends in ए or े, which is a participle.
5. **Adjective agreement.** A word ending in ा or ी whose ो form is a listed adjective becomes the ो form (राम्रा → राम्रो), unless the word is usually a noun in the corpus.
6. Otherwise, return the stem, or the word itself.

Results are cached, so a repeated word costs one dictionary lookup.

### Verb analysis

`verb_analyzer.py` holds 6,081 verb stems, each with a rule class, and 1,460 conjugation rules, each saying "for this class, remove this ending and add that". To analyse a word, it tries every ending the word could have, undoes the rule, and checks whether what remains is a stem of that class. Then:

- If several verbs fit, the more frequent one wins (जाने is जानु, not जान्नु).
- A passive stem carries the lemma of its active verb (गरि → गर्नु). A causative keeps its own (गराउ → गराउनु).
- If nothing fits, it tries to cut the word into a main verb and an auxiliary (गर्नु + पर्छ, गरि + रहेको, बस् + थियो) and returns the main verb.
- If still nothing fits, it removes a leading न and tries again (नगर्ने → गर्नु).
- The formal present in -दछ is added by hand, because the source rules leave it out.

### Limits

The lemmatizer sees one word at a time, so a word with two readings always gets the same answer. Verbs are the hardest case: 74% of the verb lemmas in the UD Nepali-BK treebank come out right, against about 90% of all words.

## POS and NER taggers

Files: `pos/tagger.py`, `ner/tagger.py`, `_neural.py` (loading and running), `pos/model.py` (the network), `models.py` (finding and downloading the model files).

Both taggers are BiLSTM-CRF sequence labellers. For each word:

1. A trainable word embedding is looked up. Words not seen in training get the unknown-word embedding.
2. A character-level convolution runs over the word's first 24 characters and is max-pooled into one vector. This is what lets the model handle words it has never seen, from their spelling.
3. The two vectors are joined, and a bidirectional LSTM reads the sentence.
4. A CRF layer picks the best tag sequence for the whole sentence, so impossible sequences such as I-PER after O are avoided.

| Setting | POS tagger | NER tagger |
|---|---|---|
| Word embedding | 100 dimensions | 128 dimensions |
| Character CNN | 32-d character embeddings, 64 filters of width 3 | 48-d character embeddings, 64 filters each of widths 2, 3, 4 and 5 |
| BiLSTM | 1 layer, 128 units per direction | 2 layers, 256 units per direction |
| Output | 111 Nelralec tags | 11 BIO labels (5 entity types) |
| Parameters | 7.24M | 5.77M |
| Training data | 200,000 sentences of the Nepali National Corpus | EverestNER training split |

No pre-trained word embeddings are used. During training, words seen only once were replaced by the unknown-word token some of the time, so the model learns to rely on the character encoder for names it has not seen.

The NER tagger tokenizes the text in word mode, tags the tokens, joins B- and I- labels into entities, and attaches character positions in the input.

### Model file format

The release files use a compact format (`"format": "npltk-tagger-1"`): the vocabularies are stored as plain lists and the weights in half precision, which are turned back into single precision when loaded. The files load with `torch.load(weights_only=True)`, so a model file cannot run code. The training checkpoints from `experiments/scripts/` and NER checkpoints from version 0.3 also load.

`experiments/scripts/export_release_models.py` turns training checkpoints into release files and prints the SHA-256 hashes and sizes that go in `models.py`.
