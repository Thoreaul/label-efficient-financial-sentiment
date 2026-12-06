# Data

The dataset used in this project is not public and is not included in this
repository. To run the pipeline on your own data, place a CSV under
`data/raw/` (or point `data.posts_csv` in `configs/default.yaml` elsewhere).

## Expected input

One row per post:

| Column(s) | Type | Content |
|---|---|---|
| `full_body` | text | post text |
| any numeric columns not restricted to {0, 1} | float | continuous metadata (standardize beforehand) |
| binary columns without a shared prefix | 0/1 | multi-hot fields |
| binary columns `<field>_<value>` sharing a prefix | 0/1 | one-hot categorical fields; a `<field>_nan` column can mark a missing value |

Column types are inferred automatically (`finsent.data.infer_schema`) and
saved to `outputs/<run>/schema.json` for every run.

## Optional

* `exclude_post_ids`: CSV with a `post_id` column (0-based row number in the
  posts file) listing posts removed during manual screening.
* Term lists for the financial-term lexicon: FIBO ontology exports (JSON) and/or
  CSV files with a `term` column.

## Generated

`data/processed/targets.parquet` — `post_id`, `split`, cleaned text, the three
teacher scores and the ensemble `target`; `targets_summary.json` — PCA weights,
explained variance, teacher correlations on the training split.
