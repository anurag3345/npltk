"""Tests for npltk.stop_word."""
from npltk.stop_word import StopWordRemover
from npltk.tokenizer import create_tokenizer


def test_list_is_loaded_and_sized():
    sw = StopWordRemover().stopwords
    assert 300 <= len(sw) <= 450
    for w in ["को", "का", "ले", "मा", "लाई", "हरू", "र", "पनि", "छ", "थियो", "हो", "यो", "त्यो", "तर"]:
        assert w in sw
    for w in ["नेपाल", "सरकार", "काठमाडौं", "राम्रो", "पानी", "।", "#"]:
        assert w not in sw


def test_removal_on_word_mode_tokens():
    toks = create_tokenizer(mode="word").tokenize("नेपालको राजधानी काठमाडौं हो र यो सुन्दर छ ।")
    kept, info = StopWordRemover().remove(toks)
    assert [t.text for t in kept] == ["नेपाल", "राजधानी", "काठमाडौं", "सुन्दर", "।"]
    assert info["removed_count"] == 5 and info["changed"]


def test_custom_list(tmp_path):
    p = tmp_path / "mine.txt"
    p.write_text("# comment\nनेपाल\n", encoding="utf-8")
    toks = create_tokenizer(mode="rule").tokenize("नेपाल राम्रो छ")
    kept, _ = StopWordRemover(str(p)).remove(toks)
    assert [t.text for t in kept] == ["राम्रो", "छ"]


def test_removal_on_plain_strings():
    # A list of strings works the same as Token objects (it removed nothing before 0.4.0).
    kept, info = StopWordRemover().remove(["नेपाल", "को", "राजधानी", "काठमाडौं", "हो", "।"])
    assert kept == ["नेपाल", "राजधानी", "काठमाडौं", "।"]
    assert info["removed_words"] == ["को", "हो"]


def test_is_stopword():
    sw = StopWordRemover()
    assert sw.is_stopword("को") and not sw.is_stopword("नेपाल")
