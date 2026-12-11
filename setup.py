from pathlib import Path

from setuptools import find_namespace_packages, setup

HERE = Path(__file__).parent
LONG_DESCRIPTION = (HERE / "README_PYPI.md").read_text(encoding="utf-8")

TAGGERS = ["torch>=2.0", "pytorch-crf>=0.7.2"]

setup(
    name="npltk",
    version="0.4.0",
    description="NPLTK, the Nepali Language Processing Toolkit: Nepali NLP with a normalizer, tokenizer, stop words, lemmatizer, POS tagger and NER",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url="https://github.com/anurag3345/npltk",
    project_urls={
        "Documentation": "https://github.com/anurag3345/npltk/tree/main/docs",
        "Source": "https://github.com/anurag3345/npltk",
        "Changelog": "https://github.com/anurag3345/npltk/blob/main/CHANGELOG.md",
        "Issues": "https://github.com/anurag3345/npltk/issues",
    },
    author="Anurag Sharma, Anita Budha Magar, Apeksha Parajuli, Apeksha Katwal, Pukar Karki",
    license="MIT",
    license_files=["LICENSE", "NOTICE.md"],
    keywords=[
        "npltk", "nepali", "nepali-nlp", "nlp", "natural-language-processing",
        "nepali-language", "devanagari", "tokenizer", "nepali-tokenizer", "lemmatizer",
        "stemmer", "stopwords", "pos-tagging", "part-of-speech", "ner",
        "named-entity-recognition", "text-normalization",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Natural Language :: Nepali",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Text Processing :: Linguistic",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    # namespace discovery also picks up the data folders, which have no __init__.py
    packages=find_namespace_packages(where="src", include=["npltk*"]),
    package_dir={"": "src"},
    include_package_data=True,
    # The POS and NER models are not in the package. They are downloaded on
    # first use (see npltk/models.py), which keeps the wheel small.
    install_requires=["sentencepiece>=0.2.0"],
    extras_require={
        "taggers": TAGGERS,
        "all": TAGGERS,
    },
    python_requires=">=3.10",
    zip_safe=False,
)
