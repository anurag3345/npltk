"""Tests for npltk.normalizer.

The default configuration must only unify encodings: it may never change which
words or numbers a text contains. Rules that do change the text are opt-in.
"""
import unicodedata

import pytest

from npltk.normalizer import NormalizerConfig, build_normalizer

ZWJ, ZWNJ, ZWSP, BOM, NBSP = "‍", "‌", "​", "﻿", " "
FAMILY = "\U0001F468‍\U0001F469‍\U0001F467"


@pytest.fixture(scope="module")
def norm():
    return build_normalizer()


@pytest.fixture(scope="module")
def social():
    return build_normalizer(NormalizerConfig.social_media())


# --------------------------------------------------------------------------
# Text that must come back unchanged
# --------------------------------------------------------------------------
UNCHANGED = [
    "नेपालको राजधानी काठमाडौं हो ।",
    "अमेरिका र भारत सीमा",                      # must not become अमेरि का / भार त / सी मा
    "जानकारी समय अहिले निर्भर",
    "उनीहरू आउँछन् र जान्छन् ।",                 # space after a halant is a word boundary
    "संसद् विघटन र विद्युत् प्राधिकरण",
    "रु २०००० र 1000 जना",                      # zeros are not "repetition"
    "२०८१ साल",                                  # Devanagari digits stay Devanagari
    "हेरौं... के हुन्छ",
    "उत्तर बच्चा अन्न पक्का",
    "पीपीपी मोडेल र आईईई",                       # real tripled syllables
    "उसले गर्" + ZWJ + "यो",                      # ZWJ after halant shapes the conjunct
    "संसद्" + ZWNJ + "मा",
    "ऊ आयो। म गएँ॥",
    "डा. शर्मा आए",
    "मा.वि. र प्रा. ले",
    "हेर्नुहोस् https://example.com/a_b?x=1",
    "इमेल info@example.com मा",
    "Coffee shop मा Google",
    "तस्बिर: रासस",                              # a real colon
    "दुःख अतः",
    "खुसी " + FAMILY,                            # emoji joiner sequence
    "#नेपाल @ram",
    "Facebookमा",
    "",
]


@pytest.mark.parametrize("text", UNCHANGED)
def test_default_leaves_correct_text_alone(norm, text):
    assert norm.normalize(text).text == text
    assert norm.normalize(text).transforms == []


# --------------------------------------------------------------------------
# Encoding repairs made by default
# --------------------------------------------------------------------------
REPAIRS = [
    ("नेपा" + ZWJ + "ल", "नेपाल"),
    ("काठ" + ZWSP + "माडौं", "काठमाडौं"),
    (BOM + "नेपाल", "नेपाल"),
    ("नेपा­ल‎ भारत", "नेपाल भारत"),
    ("नेपाल" + NBSP + "र   भारत", "नेपाल र भारत"),
    ("नेपाल　र भारत", "नेपाल र भारत"),
    ("नेपाल\x00\x07 भारत", "नेपाल भारत"),
    ("  नेपाल  ", "नेपाल"),
    ("संंसद", "संसद"),
    ("रामाा", "रामा"),
    ("दुुई मृत्युु गर्दैै", "दुई मृत्यु गर्दै"),
    ("विद्््या", "विद्या"),
    ("छौंँ काठमाडौंँ", "छौं काठमाडौं"),
    ("काठमाडाैं याे अर्काे गरेकोे", "काठमाडौं यो अर्को गरेको"),
    ("अाज अोली एेन", "आज ओली ऐन"),
    ("अाेलीनिवास", "ओलीनिवास"),
    ("दुर्इ तपार्इं सरकारलार्इ", "दुई तपाईं सरकारलाई"),
    ("बिहान १०ः३० बजे", "बिहान १०:३० बजे"),
    ("पुन: दु:ख नि:शुल्क प्राय:", "पुनः दुःख निःशुल्क प्रायः"),
    ("“नेपाल” ‘राम’", "\"नेपाल\" 'राम'"),
    ("धेरैैैैै राम्रो!!!!!!", "धेरै राम्रो!!!!!!"),
]


@pytest.mark.parametrize("src,want", REPAIRS)
def test_default_repairs(norm, src, want):
    assert norm.normalize(src).text == want


def test_nfc_recomposition(norm):
    text = "फ़ोन क़ानून"
    assert norm.normalize(unicodedata.normalize("NFD", text)).text == unicodedata.normalize("NFC", text)


# --------------------------------------------------------------------------
# Opt-in rules
# --------------------------------------------------------------------------
SOCIAL = [
    ("धेरैैैैै राम्रो!!!!!!", "धेरै राम्रो!!"),
    ("हाहाहाहाहाहा", "हाहा"),
    ("रु २०००० र 1000...", "रु २०००० र 1000..."),
    ("Facebookमा lockdownको", "Facebook मा lockdown को"),
    ("#नेपाल @ram", "# नेपाल @ ram"),
    ("info@example.com https://ex.com/नेपाल#top", "info@example.com https://ex.com/नेपाल#top"),
]


@pytest.mark.parametrize("src,want", SOCIAL)
def test_social_media_preset(social, src, want):
    assert social.normalize(src).text == want


def test_digit_conversion_is_opt_in():
    assert build_normalizer().normalize("२०८१").text == "२०८१"
    assert build_normalizer(NormalizerConfig(digit_normalize=True)).normalize("२०८१").text == "2081"
    to_nepali = NormalizerConfig(digit_normalize=True, digit_to_nepali=True)
    assert build_normalizer(to_nepali).normalize("2081").text == "२०८१"


def test_halant_join_is_opt_in():
    from npltk.normalizer.rules import HalantCleanup
    assert HalantCleanup().apply("आउँछन् र")[0] == "आउँछन् र"
    assert HalantCleanup(join_space=True).apply("विद् यालय")[0] == "विद्यालय"


def test_minimal_preset_only_cleans_encoding():
    minimal = build_normalizer(NormalizerConfig.minimal())
    assert minimal.normalize("काठमाडाैं" + NBSP + "पुन:").text == "काठमाडाैं पुन:"


# --------------------------------------------------------------------------
# Properties
# --------------------------------------------------------------------------
ALL_INPUTS = UNCHANGED + [s for s, _ in REPAIRS] + [s for s, _ in SOCIAL]


@pytest.mark.parametrize("text", ALL_INPUTS)
def test_idempotent(norm, social, text):
    for n in (norm, social):
        once = n.normalize(text).text
        assert n.normalize(once).text == once


def _letters_and_digits(s):
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\u200c", "").replace("\u200d", "")
    for bad, good in (("र्इ", "ई"), ("ाे", "ो"), ("ाै", "ौ"), ("अा", "आ"), ("अो", "ओ"), ("अौ", "औ"),
                      ("आे", "ओ"), ("आै", "औ"), ("एे", "ऐ")):
        s = s.replace(bad, good)
    return sorted(c for c in s if "ऄ" <= c <= "ह" or "क़" <= c <= "ॡ" or c.isdigit())


@pytest.mark.parametrize("text", ALL_INPUTS)
def test_default_never_drops_letters_or_digits(norm, text):
    assert _letters_and_digits(norm.normalize(text).text) == _letters_and_digits(text)


def test_transforms_are_recorded(norm):
    res = norm.normalize("काठमाडाैं" + ZWSP)
    assert res.text == "काठमाडौं"
    assert [t.rule for t in res.transforms] == ["remove_invisible_chars", "vowel_repair"]


@pytest.mark.parametrize("text", [
    "\u200d\u200d अग्नि साक्षी",            # joiners before a space
    "खोलिन् \u200d",                         # joiner after a trailing space
    "२०' \u200c देखि २८",                   # joiner between two spaces
    "गरिन्छ। \u200e",                        # direction mark at the end
    "अ\u200dोभर",                            # joiner hiding a split vowel
])
def test_invisible_characters_next_to_spaces(norm, text):
    once = norm.normalize(text).text
    assert norm.normalize(once).text == once
    assert "  " not in once and once == once.strip()
    assert "\u200d" not in once and "\u200c" not in once


def test_joiner_inside_split_vowel(norm):
    assert norm.normalize("अ\u200dोभर").text == "ओभर"
