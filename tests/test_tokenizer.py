"""Tests for npltk.tokenizer: rule mode, word mode, hybrid mode, sentence splitting."""
import re

import pytest

from npltk.tokenizer import TokenType, create_tokenizer
from npltk.tokenizer.postposition import PostpositionSplitter
from npltk.tokenizer.sentence_splitter import split_sentences

from tokenizer_cases import SENTENCE_CASES, WORD_CASES

ZWJ = "‍"


@pytest.fixture(scope="module")
def rule():
    return create_tokenizer(mode="rule")


@pytest.fixture(scope="module")
def word():
    return create_tokenizer(mode="word")


@pytest.fixture(scope="module")
def hybrid():
    return create_tokenizer(mode="hybrid", fallback_to_rule=False)


# ------------------------------------------------------------------ rule mode
@pytest.mark.parametrize("category,text,want", WORD_CASES)
def test_rule_mode_challenge_set(rule, category, text, want):
    assert [t.text for t in rule.tokenize(text)] == want


@pytest.mark.parametrize("text,kind", [
    ("https://example.com/a", TokenType.URL), ("info@example.com", TokenType.EMAIL),
    ("#नेपाल", TokenType.HASHTAG), ("@ram", TokenType.MENTION), ("डा.", TokenType.ABBR),
    ("वि.सं.", TokenType.ABBR), ("२०८१-०१-१५", TokenType.NUM), ("५औं", TokenType.NUM),
    ("नेपाल", TokenType.WORD_DEV), ("Google", TokenType.WORD_LAT), ("...", TokenType.PUNCT),
    ("।", TokenType.PUNCT), ("😀", TokenType.EMOJI), ("नेपाली", TokenType.WORD_DEV),
    ("Zürich", TokenType.WORD_LAT), ("مرحبا", TokenType.WORD_OTHER), ("中國", TokenType.WORD_OTHER),
])
def test_token_types(rule, text, kind):
    toks = rule.tokenize(text)
    assert len(toks) == 1 and toks[0].type == kind


def test_keep_punct_false():
    tk = create_tokenizer(mode="rule", keep_punct=False)
    assert [t.text for t in tk.tokenize("ऊ आयो, म गएँ।")] == ["ऊ", "आयो", "म", "गएँ"]


def test_full_stop_after_a_word_is_punctuation(rule):
    # only listed abbreviations keep their dot
    assert [t.text for t in rule.tokenize("ऊ घर गयो. म पनि")] == ["ऊ", "घर", "गयो", ".", "म", "पनि"]


# ------------------------------------------------------------------ word mode
WORD_MODE = [
    ("नेपालको", ["नेपाल", "को"]), ("नेपालमा", ["नेपाल", "मा"]), ("सरकारले", ["सरकार", "ले"]),
    ("रामलाई", ["राम", "लाई"]), ("घरबाट", ["घर", "बाट"]), ("मलाई", ["म", "लाई"]),
    ("केटाहरूले", ["केटा", "हरू", "ले"]), ("उनीहरूको", ["उनी", "हरू", "को"]),
    ("विद्यार्थीहरूलाई", ["विद्यार्थी", "हरू", "लाई"]), ("वर्षदेखि", ["वर्ष", "देखि"]),
    ("अहिलेसम्म", ["अहिले", "सम्म"]), ("दिनभित्र", ["दिन", "भित्र"]), ("त्यसपछि", ["त्यस", "पछि"]),
    ("गरेको", ["गरे", "को"]), ("भएकाले", ["भए", "का", "ले"]), ("उनको", ["उन", "को"]),
    ("एमालेले", ["एमाले", "ले"]), ("सीमामा", ["सीमा", "मा"]), ("नगरपालिकाका", ["नगरपालिका", "का"]),
    # words that only look as if they end in a marker stay whole
    ("अमेरिका", ["अमेरिका"]), ("सीमा", ["सीमा"]), ("भारत", ["भारत"]), ("शर्मा", ["शर्मा"]),
    ("नगरपालिका", ["नगरपालिका"]), ("जानकारी", ["जानकारी"]), ("समय", ["समय"]), ("अहिले", ["अहिले"]),
    ("पहिले", ["पहिले"]), ("बाँकी", ["बाँकी"]), ("अमेरिकी", ["अमेरिकी"]), ("सरकारी", ["सरकारी"]),
    ("एमाले", ["एमाले"]), ("आमा", ["आमा"]), ("भूमिका", ["भूमिका"]), ("प्रतिमा", ["प्रतिमा"]),
    ("पत्रिका", ["पत्रिका"]), ("बोलाई", ["बोलाई"]), ("भलाई", ["भलाई"]), ("जुलाई", ["जुलाई"]),
    # markers that take को themselves, and bound words
    ("भारतसँग", ["भारत", "सँग"]), ("चीनसँगको", ["चीन", "सँग", "को"]), ("काठमाडौंस्थित", ["काठमाडौं", "स्थित"]),
    ("पार्टीका", ["पार्टी", "का"]), ("त्रिभुवनले", ["त्रिभुवन", "ले"]),
    # rare names: unknown stem of four or more characters
    ("विष्णुकुमारीको", ["विष्णुकुमारी", "को"]), ("तिलकरामले", ["तिलकराम", "ले"]), ("मेदान्तामा", ["मेदान्ता", "मा"]),
    ("देवमायाका", ["देवमाया", "का"]), ("क्षक्षत्रिका", ["क्षक्षत्रिका"]),
]


@pytest.mark.parametrize("w,want", WORD_MODE)
def test_postposition_splitter(w, want):
    assert PostpositionSplitter().split(w) == want


def test_word_mode_sentence(word):
    text = "डा. शर्माले नेपालको काठमाडौंमा २०८१-०१-१५ मा रु. १,५०० तिरे।"
    assert [t.text for t in word.tokenize(text)] == [
        "डा.", "शर्मा", "ले", "नेपाल", "को", "काठमाडौं", "मा", "२०८१-०१-१५", "मा", "रु.", "१,५००", "तिरे", "।"]


@pytest.mark.parametrize("category,text,want", WORD_CASES)
def test_word_mode_keeps_non_words_intact(word, category, text, want):
    """Word mode only ever splits Devanagari words; everything else matches rule mode."""
    got = [t.text for t in word.tokenize(text)]
    assert "".join(got) == "".join(want)
    assert [t for t in got if not re.search("[ऀ-ॣ॰-ॿ]", t)] == \
           [t for t in want if not re.search("[ऀ-ॣ॰-ॿ]", t)]


# ------------------------------------------------------------------ offsets
TEXTS = [c[1] for c in WORD_CASES] + [c[0] for c in SENTENCE_CASES] + [
    "  अगाडि खाली ठाउँ  र  धेरै   खाली ठाउँ  ",
    "उसले गर्" + ZWJ + "यो र संसद्‌मा गयो।",
    "हुनुहुन्थ्यो कि हुनुहुन्नथ्यो भन्नेबारेमा छलफल भइरहेको छ।",
]


@pytest.mark.parametrize("mode", ["rule", "word", "hybrid"])
@pytest.mark.parametrize("text", TEXTS)
def test_offsets_and_coverage(mode, text):
    tk = create_tokenizer(mode=mode, fallback_to_rule=False)
    toks = tk.tokenize(text)
    prev = 0
    for t in toks:
        assert text[t.start:t.end] == t.text           # offsets are exact
        assert t.start >= prev                         # no overlap, in order
        assert not text[prev:t.start].strip(" \t\n 　​‌‍﻿")  # nothing skipped
        prev = t.end
    assert not text[prev:].strip()


@pytest.mark.parametrize("mode", ["rule", "word", "hybrid"])
@pytest.mark.parametrize("text", TEXTS)
def test_detokenize_round_trip(mode, text):
    tk = create_tokenizer(mode=mode, fallback_to_rule=False)
    want = re.sub(r"[\s​﻿]+", " ", text).strip()
    assert tk.detokenize(tk.tokenize(text)) == want


def test_hybrid_never_starts_a_piece_inside_a_conjunct_it_cannot_place(hybrid):
    text = "उसले गर्" + ZWJ + "यो"
    assert [t.text for t in hybrid.tokenize(text)][-1].endswith("यो")
    for t in hybrid.tokenize(text):
        assert text[t.start:t.end] == t.text


# ------------------------------------------------------------------ sentences
@pytest.mark.parametrize("text,want", SENTENCE_CASES)
def test_sentence_splitter(text, want):
    spans = split_sentences(text)
    assert [s.text for s in spans] == want
    for s in spans:
        assert text[s.start:s.end] == s.text


def test_tokenize_sentences_offsets(word):
    text = "डा. शर्मा आए। उनले नेपालको बारेमा भने।"
    sents = word.tokenize_sentences(text)
    assert [s.sentence for s in sents] == ["डा. शर्मा आए।", "उनले नेपालको बारेमा भने।"]
    for s in sents:
        for t in s.tokens:
            assert text[t.start:t.end] == t.text


def test_hybrid_pieces_never_start_inside_a_syllable(hybrid):
    import unicodedata
    text = "के तिमी आउँछौ? पठाउनुहोस् किनेँ फ़ोन क़ानून हुनुहुन्नथ्यो अन्तर्राष्ट्रियकरण"
    toks = hybrid.tokenize(text)
    for prev, t in zip(toks, toks[1:]):
        if t.start == prev.end and t.type.value.endswith("DEV"):
            assert unicodedata.category(t.text[0]) not in ("Mn", "Mc")
            assert prev.text[-1] != "\u094d"


def test_hybrid_raw_pieces_available():
    raw = create_tokenizer(mode="hybrid", fallback_to_rule=False)
    raw.respect_syllables = False
    assert "".join(t.text for t in raw.tokenize("आउँछौ")) == "आउँछौ"


def test_stray_variation_selector_is_ignored(rule):
    assert [t.text for t in rule.tokenize("राम्रो \ufe0f छ")] == ["राम्रो", "छ"]
