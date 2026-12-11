"""Tests for npltk.lemmatizer."""
import pytest

from npltk.lemmatizer import Lemmatizer
from npltk.lemmatizer.verb_analyzer import VerbAnalyzer


@pytest.fixture(scope="module")
def lem():
    return Lemmatizer()


CASES = [
    # case markers and plural
    ("नेपालको", "नेपाल"), ("नेपालमा", "नेपाल"), ("सरकारले", "सरकार"), ("रामलाई", "राम"),
    ("केटाहरूले", "केटा"), ("विद्यार्थीहरूलाई", "विद्यार्थी"), ("घरबाट", "घर"), ("मलाई", "म"),
    # words that only look inflected
    ("अमेरिका", "अमेरिका"), ("सीमा", "सीमा"), ("भारत", "भारत"), ("शर्मा", "शर्मा"), ("नगरपालिका", "नगरपालिका"),
    ("जानकारी", "जानकारी"), ("समय", "समय"), ("अहिले", "अहिले"), ("एमाले", "एमाले"), ("ठिक्का", "ठिक्का"),
    # regular verbs
    ("गर्छ", "गर्नु"), ("गर्छन्", "गर्नु"), ("गरे", "गर्नु"), ("गरेको", "गर्नु"), ("गरेका", "गर्नु"), ("गर्दै", "गर्नु"),
    ("गर्ने", "गर्नु"), ("गर्न", "गर्नु"), ("गर्दा", "गर्नु"), ("गर्थ्यो", "गर्नु"), ("खान्छु", "खानु"), ("खायो", "खानु"),
    ("लिएर", "लिनु"), ("आउँछ", "आउनु"), ("आएको", "आउनु"), ("फर्केर", "फर्कनु"), ("भनेर", "भन्नु"), ("भनेको", "भन्नु"),
    ("लाग्यो", "लाग्नु"), ("लाग्दैन", "लाग्नु"), ("मान्छन्", "मान्नु"), ("हेर्नुहोस्", "हेर्नु"), ("पढ्छिन्", "पढ्नु"),
    ("गर्दछ", "गर्नु"), ("पर्दछन्", "पर्नु"), ("गरौं", "गर्नु"), ("हैन", "हुनु"),
    # passive -> active verb; causative keeps its own lemma
    ("गरिएको", "गर्नु"), ("गरिन्छ", "गर्नु"), ("भनिएको", "भन्नु"), ("मानिने", "मान्नु"), ("बनाइएको", "बनाउनु"),
    ("गराउँछ", "गराउनु"), ("चराउने", "चराउनु"), ("बनाउँछ", "बनाउनु"),
    # main verb + auxiliary written together
    ("गर्नुपर्छ", "गर्नु"), ("गरिरहेको", "गर्नु"), ("बस्थियो", "बस्नु"), ("लेख्नुभयो", "लेख्नु"),
    # negation
    ("नगर्ने", "गर्नु"), ("नहुने", "हुनु"), ("नभएको", "हुनु"),
    # irregular verbs
    ("छ", "हुनु"), ("छन्", "हुनु"), ("थियो", "हुनु"), ("भयो", "हुनु"), ("भएको", "हुनु"), ("हुन्छ", "हुनु"), ("होइन", "हुनु"),
    ("गयो", "जानु"), ("गएको", "जानु"), ("गएर", "जानु"), ("जाने", "जानु"), ("जाँदा", "जानु"),
    # words that look like verb forms but are not
    ("भन्दा", "भन्दा"), ("लागि", "लागि"), ("दिन", "दिन"), ("खाना", "खाना"), ("बारेमा", "बारे"), ("काम", "काम"),
    # pronouns
    ("उसको", "ऊ"), ("उनले", "उनी"), ("यसको", "यो"), ("त्यसलाई", "त्यो"), ("त्यसपछि", "त्यसपछि"), ("यसअघि", "यसअघि"),
    # adjectives
    ("राम्रा", "राम्रो"), ("राम्री", "राम्रो"), ("आफ्ना", "आफ्नो"), ("ठूला", "ठूलो"),
    # not Devanagari
    ("Google", "Google"), ("२०८१", "२०८१"), ("।", "।"), ("", ""),
]


@pytest.mark.parametrize("word,want", CASES)
def test_lemma(lem, word, want):
    assert lem.lemmatize(word) == want


def test_lemmatize_many_and_cache(lem):
    words = ["गर्छन्", "नेपालको", "गर्छन्"]
    assert lem.lemmatize_many(words) == ["गर्नु", "नेपाल", "गर्नु"]
    assert "गर्छन्" in lem.cache


def test_idempotent_on_lemmas(lem):
    for _, want in CASES:
        if want:
            assert lem.lemmatize(want) == want, want


def test_user_dictionary(tmp_path):
    p = tmp_path / "mine.json"
    p.write_text('{"विशेष": ["विशेषरूप"]}', encoding="utf-8")
    assert Lemmatizer(dictionary_path=p).lemmatize("विशेषरूप") == "विशेष"


def test_verb_analyzer_requires_a_real_verb_stem():
    a = VerbAnalyzer()
    assert a.lemma("गर्छन्") == "गर्नु"
    assert a.lemma("नेपाल") is None and a.lemma("काठमाडौं") is None and a.lemma("समय") is None


def test_ambiguous_form_takes_the_more_common_verb():
    assert VerbAnalyzer().lemma("जाने") == "जानु"      # not जान्नु


def test_lemmatize_many_accepts_tokens(lem):
    from npltk.tokenizer import create_tokenizer
    toks = create_tokenizer(mode="word").tokenize("सरकारले नेपालमा")
    assert lem.lemmatize_many(toks) == lem.lemmatize_many([t.text for t in toks])
