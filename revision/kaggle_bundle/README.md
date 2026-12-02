# Running the revision notebooks on Kaggle

## 1. The private dataset

You already have a private Kaggle dataset with:
- `independent_test_v1.csv`
- `SecBangla_clean_master_with_splits.csv`

**Add one file to it:** `released_guardrail_test_predictions.csv`, from this folder. Use **New Version** on the dataset. The guardrail notebooks use it to check that they reproduce the paper's test decisions.

Keep the dataset **private**. Expected SHA-256 of `independent_test_v1.csv`: `cc295dfb1387d7e4ac110b39ec37acba3287f85260dea139a6d0f9900fbb52fa`. Every notebook stops if the file differs.

## 2. The notebooks (all in `revision/notebooks/`)

| Notebook | What it does | Answers | Kaggle settings | Time | Send back |
|---|---|---|---|---|---|
| `N02a_singguard_scores.ipynb` | done | | | | |
| `N02b_qwen3guard_scores.ipynb` | done | | | | |
| `N02c_indicguard_scores.ipynb` | done | | | | |
| `N04_latency.ipynb` | done | | | | |
| `N05_large_runs.ipynb` | done | | | | |
| `N07_context_augmentation.ipynb` | done | | | | |
| `N07b_context_fix.ipynb` | done | | | | |
| `N08_banglabert_independent.ipynb` | done | | | | |
| `N09a_large_release_train.ipynb` | done | | | | |
| `N09b_large_release_eval.ipynb` | done | | | | |
| `N06_tigerllm_scores.ipynb` | done | | | | |
| `N10_semantic_near_duplicates.ipynb` | done | | | | |
| `N01_fewshot_adaptation_independent.ipynb` | done | | | | |
| `N03_revision_runs.ipynb` | done | | | | |
| `N11_lodo_fewshot_adaptation.ipynb` | Few-shot adaptation to an unseen domain: re-trains the LODO models (BanglaBlocker-Base with the paper's LODO code, XLM-R Base with the baseline recipe; seed 42), checks them against the published LODO scores, then fine-tunes each on k = 12–120 target scenarios (5 draws; with and without replay) and scores the target test set, the source test set, and the independent set's target domain | R1.4 | GPU T4, Internet on | about 7 h | `lodo_fewshot_results.zip` |

Notes:
- **Run the notebooks in separate Kaggle sessions.** The guardrails need different package versions.
- **To launch:** use **File → Import Notebook**, attach the dataset, set GPU T4 and Internet on, then **Save Version → Save & Run All**.
- **If a run stops:** finished parts are kept. Run the notebook again.
  - For N05, N07b, N08, N09a and N09b, also attach the notebook's own earlier output as an input; finished runs are then imported.
- **N11 stops by itself if a re-trained LODO model does not reproduce the published LODO score** (within 0.03 Macro-F1). If that happens, send the log instead of the zip.
- **N11 resume:** if the session stops, attach the notebook's own output (Add input → Notebook output) and run again. Finished LODO models and adaptation runs are imported and skipped.
- **N09b needs N09a first.** In N09b use **Add input → Notebook output** and pick your N09a version.
- **If N02c fails right after installing Unsloth:** restart the session and run all cells again. This is the same as the original IndicGuard notebook.
- **If a guardrail notebook stops with "scores do not reproduce the paper's decisions":** send me the log; do not use its output.

## 3. Bring the results back

Unzip each result into `revision/results/` (e.g. `revision/results/kaggle_N02a/`) and tell me; I add them to the tables.
