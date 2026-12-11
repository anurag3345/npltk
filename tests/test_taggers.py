"""Tests for the POS and NER taggers and for fetching their model files.

The tagger tests need torch, pytorch-crf and the model files. They use the
models in the cache folder (see npltk.models) and are skipped when the models
are not downloaded, so the suite runs offline. To run them:

    python -m npltk.download
"""
import hashlib
import subprocess
import sys

import pytest


def _have_model(name):
    from npltk.models import model_path
    try:
        model_path(name, download=False)
        return True
    except FileNotFoundError:
        return False


@pytest.fixture(scope="module")
def torch_ok():
    pytest.importorskip("torch")
    pytest.importorskip("torchcrf")


def test_importing_npltk_does_not_load_torch():
    code = "import sys, npltk; npltk.Lemmatizer; npltk.create_tokenizer; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_unknown_model_name():
    from npltk.models import model_path
    with pytest.raises(ValueError):
        model_path("parser")


def test_download_checks_the_hash(tmp_path, monkeypatch):
    from npltk import models
    src = tmp_path / "src"
    src.mkdir()
    payload = b"not a real model"
    (src / "fake.pt").write_bytes(payload)
    monkeypatch.setenv("NPLTK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NPLTK_MODEL_URL", str(src) + "/")
    monkeypatch.setitem(models.MODELS, "fake", {"file": "fake.pt", "sha256": hashlib.sha256(payload).hexdigest()})
    path = models.model_path("fake")
    assert path.read_bytes() == payload
    assert path.parent == tmp_path / "home" / models.MODEL_VERSION

    monkeypatch.setitem(models.MODELS, "bad", {"file": "fake.pt", "sha256": "0" * 64})
    monkeypatch.setenv("NPLTK_HOME", str(tmp_path / "home2"))
    with pytest.raises(OSError, match="SHA-256"):
        models.model_path("bad")
    assert not any((tmp_path / "home2").rglob("*.pt"))   # nothing half-written is left behind


@pytest.mark.skipif(not _have_model("pos"), reason="POS model not downloaded")
def test_pos_tagger_loads_and_tags(torch_ok):
    from npltk import POSTagger
    from npltk.tokenizer import create_tokenizer
    toks = create_tokenizer(mode="word").tokenize("नेपालको राजधानी काठमाडौं हो ।")
    words = [t.text for t in toks]
    tagger = POSTagger(device="cpu")
    tags = tagger.tag(words)
    assert tagger.tag(toks) == tags                        # Token objects work as well as strings
    assert len(tags) == len(words)
    assert tags[1] == "IKM" and tags[-1] == "YF"          # को is the genitive marker; । ends the sentence
    assert tagger.tag_text("नेपालको राजधानी काठमाडौं हो ।") == list(zip(words, tags))


@pytest.mark.skipif(not _have_model("ner"), reason="NER model not downloaded")
def test_ner_tagger_finds_entities_with_character_offsets(torch_ok):
    from npltk import NERTagger
    text = "नेपाल राष्ट्र बैंकले २०८१ असार १५ मा विज्ञप्ति जारी गर्‍यो ।"
    ents = NERTagger(device="cpu").extract(text)
    assert ("नेपाल राष्ट्र बैंक", "ORG") in [(e["text"], e["label"]) for e in ents]
    for e in ents:
        assert text[e["start_char"]:e["end_char"]] == e["text"]
