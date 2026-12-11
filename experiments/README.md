# Experiments

The scripts and results behind every number in the NPLTK paper.

- `scripts/`: evaluation, benchmark, training and data-building scripts. Each one's first lines say what it does and how to run it.
- `results/`: the JSON and Markdown outputs the paper's tables are taken from.
- `baselines/`: the 0.3.0 lemmatizer, kept to compare against.

Not in git (see `.gitignore`): the datasets (`data/`), downloaded transformer weights, training checkpoints, logs, and three human-check spreadsheets that quote corpus text. The datasets' licences do not allow redistribution.

[docs/reproducing-results.md](../docs/reproducing-results.md) explains how to get the data, which script makes which table, and the commands to run.
