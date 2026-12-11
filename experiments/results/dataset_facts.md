# Dataset facts for the paper's data section

Collected 2 December 2026 by a research pass over the primary sources. Each fact is marked:
**P** = read in the primary source; **S** = secondary source or summary only; **NF** = not found.
Check every **S** and **NF** item yourself before it goes into the paper.

## 1. Nepali National Corpus (NNC), Nelralec tagset

| Fact | Mark | Source |
|---|---|---|
| 160 texts of the Core Sample were annotated manually; this data trained the automatic tagger | P | Yadava et al. 2008, *Corpora* 3(2):213–225, DOI 10.3366/E1749503208000166 |
| Size of the manual portion: "over 300,000 words" (Yadava 2008) or a "350,000-word subsection" (Hardie's project page). The two figures differ | P / S | Yadava 2008; lancaster.ac.uk/staff/hardiea/nepali/postag.php |
| The manual work was partly semi-automatic: a preliminary tagger was run and analysts corrected its output | S | Hardie's project page |
| The rest of the corpus was tagged automatically with Unitag, retrained for Nepali: a rule-based tokeniser, a lexicon of about 40,000 types from the manual data, a suffix list and a bigram Markov model | P | Yadava 2008 |
| Reported accuracy of the automatic tagger: "around 93 percent on written Nepali data", measured on 10% of the manual data held out | P | Yadava 2008; Hardie, Lohani & Yadava 2011, *Himalayan Linguistics* 10(1):151–165 |
| The Nelralec tagset has 112 tags, 29 of them for verb forms | P | Hardie et al. 2005, Nelralec Working Paper 2 (archived copy on web.archive.org) |
| A later reduced tagset has 43 tags | P | Bal 2009, aclanthology.org/W09-3424 |
| Postpositions are tokenised and tagged separately, using about 50 split rules | P | Hardie 2005; Hardie 2011 |
| The "e(ko)-participle" tag is illustrated with *gare* (as in *gareko*), with *ko* a separate genitive tag: so गरे + को | P | Hardie 2005 |
| Core Sample 800,000 words; General Collection 13,000,000 words | P | Yadava 2008, Table 1 |
| Licence: "freely available for non-profit research purposes"; ELRA lists it as non-commercial (ELRA-W0076) | P / S | Yadava 2008; catalog.elra.info |
| The GitHub copy used here (naamiinepal/POS-Tagger) states no licence | P | github.com/naamiinepal/POS-Tagger |
| Our copy has 116 distinct tags, 4 more than the tagset. No source explains this | NF | |
| Hardie 2011 retokenised the corpus to split verb complexes. Whether our copy is that version is not stated | NF | |
| Inter-annotator agreement for the manual tagging | NF | none reported in any source read |

**What this means for the paper.** About 2% of the corpus was tagged by hand. The other 98% carries the output of an automatic tagger that was about 93% accurate. A tagger trained and tested on this data is therefore mostly measured on how well it reproduces that automatic tagger, not on how often it is right. Reviewer A's point 1.2 was correct. The hand-tagged Core Sample is the part where accuracy means accuracy.

## 2. EverestNER

| Fact | Mark | Source |
|---|---|---|
| Citation: Niraula, N. & Chapagain, J. (2022). Named Entity Recognition for Nepali: Data Sets and Algorithms. *The International FLAIRS Conference Proceedings*, 35. DOI 10.32473/flairs.v35i.130725 | P | journals.flvc.org/FLAIRS/article/view/130725 |
| Text: 1,000 news articles from setopati.com, January 2019; 996 kept | P | paper |
| Two annotators, the paper's authors | P | paper |
| Guidelines adapted from Ruokolainen et al. 2020 | P | paper |
| Agreement: Cohen's kappa 0.74 | P | paper |
| Annotation was at character level, with no pre-tokenisation | P | paper |
| Train: 847 articles, 13,848 sentences, 268,741 tokens, 21,317 entities. Test: 149 articles, 1,950 sentences, 39,612 tokens, 3,270 entities | P | paper |
| The released set keeps all sentences with entities and 25% of those without | P | paper |
| Token files were made "using a list of common Nepali suffixes"; the list is not given | P | paper |
| Reported micro P / R / F1: baseline 0.71 / 0.55 / 0.62; BiLSTM-CRF with fastText 0.89 / 0.74 / 0.81; multilingual BERT 0.87 / 0.84 / 0.85 | P | paper |
| Licence: non-commercial purposes only | P | repository README |

## 3. DanfeNER

| Fact | Mark | Source |
|---|---|---|
| Citation: Niraula, N. & Chapagain, J. (2023). DanfeNER – Named Entity Recognition in Nepali Tweets. *The International FLAIRS Conference Proceedings*, 36. DOI 10.32473/flairs.36.133384 | P | journals.flvc.org/FLAIRS/article/view/133384 |
| Tweets collected June 2022 | P | paper |
| Two native Nepali annotators; Cohen's kappa 0.75 | P | paper |
| Train: 5,366 tweets, 92,425 tokens, 3,463 entities. Test: 2,301 tweets, 39,133 tokens, 1,503 entities | P | paper |
| Reported micro-F1: best model 0.80 (a Nepali DistilBERT); multilingual BERT 0.75 | P | paper |
| Licence: non-commercial purposes only | P | repository README |

Note: the manuscript cites DanfeNER as 2023 with the wrong comparison. The EverestNER results are the ones comparable with the paper's NER table.

## 4. UD_Nepali-BK

| Fact | Mark | Source |
|---|---|---|
| 69 sentences, 801 tokens, test split only; all layers annotated manually by a native speaker | P | github.com/UniversalDependencies/UD_Nepali-BK |
| Contributors: Samuel BK, Luigi Talamo, Annemarie Verkerk (Saarland University) | P | repository |
| First released in UD v2.18, 15 May 2026 | P | repository |
| Licence: CC BY-SA 4.0 | P | repository |
| No dedicated paper; cite the UD 2.18 release (Zeman et al. 2026) | P | LINDAT record hdl.handle.net/11234/1-6149 |
| Inter-annotator agreement | NF | |

## 5. Published results for context

| Fact | Mark | Source |
|---|---|---|
| Unitag on the NNC with the Nelralec tagset: about 93% | P | Yadava 2008 |
| Hardie 2011: 94.1% for combined tokenisation, tagging and lemmatisation on a checked 8,763-token sample | P | Hardie et al. 2011 |
| Bal 2009: TnT trained on about 82,000 words, 97% on known and 56% on unknown words | P | Bal 2009 |
| Shrestha & Dhakal 2021: BiLSTM-CRF, F1 98.51% on the NNC. Tagset and split not verified | S | *Procedia Computer Science* 189:300–311, DOI 10.1016/j.procs.2021.05.099 |
| Koirala & Shakya 2020 (arXiv:2002.09901): 85 type-I and 161 type-II suffixes; over-stemming index 0.2%, under-stemming index 5.27%; classification micro-F1 0.79 stemmed against 0.77 unstemmed. No stemming accuracy figure is reported | P | arXiv |
