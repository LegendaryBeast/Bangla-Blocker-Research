# Revision analyses (CPU)

The scripts in `scripts/` compute the new results for the HCC revision from prediction files. They need only a laptop. Each script writes a `.md` table and the matching `.csv` to `results/`. The `results/` folder is not committed to git.

## How to run

Run from `revision/scripts/`, in this order:

| Script | What it does |
|---|---|
| `c0_collect_existing.py` | Converts the predictions that already exist into one standard format in `results/preds/`: the released held-out predictions, and the validation predictions of XLM-R Base, XLM-R Large and BanglaBERT. |
| `c1_tfidf.py` | Re-trains both TF-IDF baselines and predicts validation, held-out test and the independent set. It checks its test predictions against the paper's. |
| `c2_recall_overrefusal.py` | Attack-only recall next to decision-level recall; hard negatives split into REVIEW and BLOCK; gold-BLOCK prompts allowed. |
| `c3_lodo_breakdown.py` | Shows where the leave-one-domain-out drop comes from, per system and target domain. |
| `c4_operating_points.py` | Chooses thresholds on validation for a target attack recall, applies them to test, and writes trade-off curves for a figure. |
| `c5_independent_set.py` | Every system with predictions on the independent set, next to its internal-test score, by domain and by form. |

## Note on TF-IDF

The paper used scikit-learn 1.8. This computer has 1.7.2, which makes the same decision on 99% of test prompts (macro-F1 0.831 vs 0.830 for LR, 0.841 for SVM in both). Before the final numbers, re-run `c1` with scikit-learn 1.8.

## Format for GPU outputs

Every GPU run must write `results/preds/<name>.csv.gz` with these columns, one row per prompt:

`model, seed, eval_set, id, form, y_pred, flag, pA, pR, pB, score`

| Column | Values |
|---|---|
| `eval_set` | `val`, `heldout_test` or `independent` |
| `y_pred` | 0/1/2 for ALLOW/REVIEW/BLOCK, or -1 for a system with a binary output only |
| `flag` | 1 if the prompt is not allowed |
| `score` | Continuous threat score: 1 − P(ALLOW) for classifiers; the flag probability for guardrails |

Use the same `model` name as the released predictions, for example `BanglaBlocker-Base`. A validation run of a system that is already in the paper is then matched to its test predictions automatically. Re-running `c4` and `c5` adds every new system to the tables.

The independent set must always be read from `Independent-annotator dataset/frozen_v1/independent_test_v1.csv`.
