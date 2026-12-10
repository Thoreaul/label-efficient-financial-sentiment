# Data

The dataset used in this project is not public and is not included in this
repository. Everything under `data/` except this file is git-ignored.

## Expected input

One CSV, one row per post:

| Column(s) | Content |
|---|---|
| text column (`data.text_col`) | post text |
| `<label prefix>_<positive>`, `<label prefix>_<negative>` (+ optional `<label prefix>_nan`) | one-hot self-reported stance; all zero / `_nan` = untagged |
| `data.features.dense` | continuous features |
| `data.features.multi_hot` | 0/1 features |
| `<field>_<value>` for each field in `data.features.categorical` | one-hot categorical features; a `<field>_nan` column or an all-zero group means missing |

Columns not listed are ignored (and counted in `prepare_summary.json`). `finsent prepare` writes the files below.
`finsent synthetic` writes a file with this layout.

## Prepared files (`paths.processed_dir`)

| File | Content |
|---|---|
| `posts.parquet` | `post_id`, cleaned `text`, `stance` (1 / 0 / −1), features, categorical indices `cat__<field>`, `split` |
| `vocab.json` | category names per field (index 0 = missing) |
| `feature_info.json` | feature lists, cardinalities, train-split standardization statistics |
| `prepare_summary.json` | row counts, label counts per split, missing rates, duplicate checks |
| `targets.parquet` | teacher scores and weak targets (`finsent targets`) |
| `targets_summary.json` | PCA weights, teacher correlations, validation AUC of each teacher |
