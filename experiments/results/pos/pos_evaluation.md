# POS evaluation on the Nepali National Corpus

Split: 661,217 training, 36,710 dev and 36,893 test sentences (719,576 test tokens), decided by a hash of each sentence.

Most of this corpus was tagged automatically; only part of the core sample was tagged by hand. Accuracy on the core sample is therefore the figure closest to true accuracy; on the other parts it is agreement with the corpus's automatic tags.

## Summary (test set, mean ± standard deviation over seeds)

| Tagger | Training sentences | Seeds | Token accuracy | Macro-F1 | Unknown words | Sentence accuracy | Core sample | Other parts |
|---|---|---|---|---|---|---|---|---|
| Sakonii/distilbert-base-nepali | 30,000 | 1 | 0.9692 ± 0.0000 | 0.7065 ± 0.0000 | 0.8637 ± 0.0000 | 0.6079 ± 0.0000 | 0.9531 ± 0.0000 | 0.9709 ± 0.0000 |
| Lookup: most frequent tag per word | 661,217 | 1 | 0.9743 | 0.9121 | 0.6553 | 0.6420 | 0.9624 | 0.9756 |

"Unknown words" are words that did not occur in the sentences that tagger was trained on, so the column is not directly comparable between taggers trained on different amounts of data.

## Best run: pos_Sakonii__distilbert-base-nepali_s1_n30000 (chosen on the dev set)

Token accuracy 0.9692; lookup baseline 0.9743; difference -0.0051.

| Corpus part | How it was tagged | Accuracy | Lookup baseline |
|---|---|---|---|
| cs | partly by hand | 0.9531 | 0.9624 |
| newspaper-journal | automatically | 0.9750 | 0.9783 |
| books | automatically | 0.9672 | 0.9725 |
| webtext | automatically | 0.9706 | 0.9760 |

### The 15 most frequent tags

| Tag | Precision | Recall | F1 | Test tokens |
|---|---|---|---|---|
| NN | 0.960 | 0.968 | 0.964 | 208,218 |
| II | 0.990 | 0.989 | 0.989 | 46,520 |
| IKM | 0.997 | 0.999 | 0.998 | 43,693 |
| JX | 0.934 | 0.920 | 0.927 | 40,662 |
| YF | 1.000 | 0.995 | 0.998 | 35,132 |
| VVYN1 | 0.991 | 0.993 | 0.992 | 30,364 |
| VE | 0.968 | 0.981 | 0.975 | 24,913 |
| YM | 0.994 | 0.996 | 0.995 | 21,250 |
| MM | 0.986 | 0.992 | 0.989 | 19,010 |
| IE | 1.000 | 0.999 | 0.999 | 17,987 |
| IKO | 1.000 | 0.999 | 1.000 | 17,678 |
| CC | 0.988 | 0.990 | 0.989 | 17,623 |
| TT | 0.968 | 0.952 | 0.960 | 17,557 |
| DDX | 0.994 | 0.995 | 0.995 | 17,400 |
| NP | 0.888 | 0.836 | 0.861 | 15,833 |

### Weakest tags with at least 500 test tokens

| Tag | Precision | Recall | F1 | Test tokens |
|---|---|---|---|---|
| JO | 0.882 | 0.674 | 0.764 | 623 |
| VCM | 0.759 | 0.860 | 0.807 | 572 |
| NP | 0.888 | 0.836 | 0.861 | 15,833 |
| VOMX2 | 0.920 | 0.850 | 0.883 | 691 |
| VVMX2 | 0.873 | 0.896 | 0.884 | 853 |
| JM | 0.851 | 0.924 | 0.886 | 4,539 |
| RR | 0.887 | 0.896 | 0.891 | 9,450 |
| RK | 0.852 | 0.942 | 0.895 | 1,138 |
| DKX | 0.959 | 0.864 | 0.909 | 3,073 |
| IKF | 0.858 | 0.996 | 0.921 | 1,343 |
| JX | 0.934 | 0.920 | 0.927 | 40,662 |
| CSA | 0.912 | 0.946 | 0.929 | 2,766 |

21 of 105 tags have fewer than 50 test tokens; macro-F1 is sensitive to them.

### Commonest confusions

| Gold tag | Predicted | Count |
|---|---|---|
| JX | NN | 2,588 |
| NP | NN | 2,400 |
| NN | JX | 2,014 |
| NN | NP | 1,443 |
| NN | VN | 458 |
| RR | NN | 427 |
| NN | RR | 407 |
| NN | VE | 403 |
| NN | JM | 378 |
| NN | VI | 271 |
| VI | NN | 262 |
| JM | NN | 233 |
| VE | VVYX2 | 225 |
| JX | RR | 222 |
| NN | VQ | 222 |
