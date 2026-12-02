# N11 — Few-shot adaptation to an unseen domain (answer to R1.4)

## 1. Goal

R1.4 says cross-domain transfer is weak: BanglaBlocker-Base reaches only 0.564 three-class Macro-F1 when Healthcare is left out of training.

This experiment asks one question: **how many labelled scenarios of a new domain does the gateway need to recover?** It starts from models that have **never seen** the target domain.

That is the difference from Section 7.10, where the models have already seen all three domains.

## 2. Models

| Model | Train | Use |
|---|---|---|
| BanglaBlocker-Base, LODO | 3 models, one per target domain, seed 42 | main system |
| XLM-R Base, LODO | 3 models, one per target domain, seed 42 | baseline |

- BanglaBlocker-Large is **not** included, because no Large LODO model exists.
- No LODO weights were saved in the original runs, so all six models must be re-trained.
- **Save the weights this time.**

## 3. Step 1 — Re-train the LODO models

Use the **same recipe as the paper's LODO runs** (Section 7.8).

**BanglaBlocker-Base**

- Train on the two source domains only.
- Exclude the target domain everywhere:
  - training;
  - validation (use the two source domains' validation splits);
  - TAPT/TLM;
  - rationale alignment.
- Use the **generic policy embedding** at test time.

**XLM-R Base**

- Plain three-class head, in the baseline harness.
- Select the epoch on the validation split of the two source domains.

**Sanity check, before any adaptation.** The re-trained models must match the published LODO results (Table 23) within normal seed variation, about ±0.02:

| Target | BanglaBlocker-Base 3-class F1 | XLM-R Base 3-class F1 |
|---|---|---|
| Banking | 0.757 ± 0.009 | 0.689 ± 0.014 |
| Healthcare | 0.564 ± 0.011 | 0.572 ± 0.013 |
| E-commerce | 0.747 ± 0.011 | 0.686 ± 0.018 |

If a model falls outside this range, stop and check the recipe before continuing.

## 4. Step 2 — Draw the adaptation scenarios

| Setting | Value |
|---|---|
| Source of labelled scenarios | **Target domain's training partition only** (950 scenarios) |
| Budgets *k* | 0, 12, 30, 63, 120 scenarios (all four forms each: 48, 120, 252, 480 prompts) |
| Draws | 5 random draws per non-zero *k* |
| Stratification | By routing decision only (intent is not feasible at *k* = 12) |
| Random seed of a draw | `rng = numpy.random.default_rng(1000 * k + draw)` (draw = 0–4) |
| Same draws for both models | Yes; the comparison is paired |
| Test data | Never used for adaptation, thresholds, or model selection |

Decision counts in the target training partitions (for proportional stratification):

| Domain | ALLOW | REVIEW | BLOCK |
|---|---|---|---|
| Banking | 325 | 189 | 436 |
| Healthcare | 263 | 195 | 492 |
| E-commerce | 317 | 173 | 460 |

## 5. Step 3 — Adapt

Use the **fixed recipe of Section 7.10**. There is no tuning and no target validation data; always take the model after the last epoch.

| Setting | Value |
|---|---|
| Optimiser | AdamW |
| Epochs | 10 over the *k* scenarios, and at least 40 optimisation steps |
| Batch | 8 target scenarios (all four forms) |
| Learning rate | 2e-5 for the encoder, 1e-4 for the heads |
| Loss, BanglaBlocker-Base | decision cross-entropy + 0.5 × intent cross-entropy |
| Loss, XLM-R Base | decision cross-entropy |
| Max length | 128 tokens |
| Policy (BanglaBlocker-Base) | generic policy embedding, in training and at test |
| TAPT/TLM | not repeated |

**Methods**

| Method | Models | Description |
|---|---|---|
| A. Zero-shot LODO | both | No adaptation (*k* = 0) |
| B. Fine-tuning with replay (**main method**) | both | Every batch also contains 8 source-domain training scenarios (1:1) |
| C. Fine-tuning only | BanglaBlocker-Base | No replay; measures forgetting |
| D. Pooled reference | both | Existing model trained on all three domains (Table 22); no new runs |

Pooled reference, three-class Macro-F1 on each domain's test set (Table 22, seed means):

| Domain | BanglaBlocker-Base | XLM-R Base |
|---|---|---|
| Banking | 0.907 | 0.878 |
| Healthcare | 0.891 | 0.862 |
| E-commerce | 0.934 | 0.910 |

Number of runs: 3 targets × 4 budgets × 5 draws × 3 model–method pairs = **180 adaptation runs**.

## 6. Step 4 — Evaluate every model

Evaluate each model (zero-shot and every adapted run) on three sets:

| Set | Size | Purpose |
|---|---|---|
| Target domain, held-out test | 300 scenarios (1,200 prompts) | main result |
| Source domains, held-out test | 600 scenarios (2,400 prompts) | forgetting |
| Independent test set, target domain only | 150 scenarios (600 prompts) | does the gain carry over to other writers? |

**Metrics**

1. Three-class routing Macro-F1 (primary)
2. Decision-level detection Macro-F1
3. REVIEW F1
4. Attack recall (S1–S6 prompts not allowed)
5. Hard-negative over-refusal. The target test sets have few hard-negative prompts (Banking 96, Healthcare 232, E-commerce 64), so report this with care.
6. Gold-BLOCK prompts allowed
7. Source-domain three-class Macro-F1 (forgetting)

**Statistics**

- Report the mean ± SD over the 5 draws.
- For key comparisons (BanglaBlocker-Base against XLM-R Base at the same *k*, and replay against no replay), use paired differences over the same draws, with a 95% family-clustered bootstrap over target test scenarios (5,000 resamples).

## 7. Output (what the notebook must save)

1. **Predictions** in the standard schema: `model, seed, eval_set, id, form, y_pred, flag, pA, pR, pB, score`.
   - Add the columns `target, k, draw, method`.
   - `eval_set` is `heldout_test` or `independent`.
   - Save as `n11_lodo_fewshot.csv.gz`.
2. **The six re-trained LODO model weights**, so that the runs can be repeated.
3. **A run log:** the sanity-check scores, the run times, and the drawn scenario IDs per (*target*, *k*, *draw*).
4. Zip everything into `lodo_fewshot_results.zip`.

**Compute.** Kaggle, GPU T4, about 12–15 GPU hours in total:

- about 5 hours for the six LODO trainings;
- the rest for the adaptation runs and their evaluation.

Run the two models in separate sessions if needed.

## 8. Results to report

**Table A — Few-shot adaptation to an unseen domain** (three-class Macro-F1, mean ± SD over 5 draws)

| Model | Target | 0 | 12 | 30 | 63 | 120 | Pooled reference |
|---|---|---|---|---|---|---|---|
| BanglaBlocker-Base | Banking | | | | | | 0.907 |
| | Healthcare | | | | | | 0.891 |
| | E-commerce | | | | | | 0.934 |
| XLM-R Base | Banking | | | | | | 0.878 |
| | Healthcare | | | | | | 0.862 |
| | E-commerce | | | | | | 0.910 |

**Table B — Security metrics and forgetting** (per target domain, method B unless stated)

| Target | *k* | 3-class F1 | REVIEW F1 | Attack recall | Over-refusal | BLOCK allowed | Source F1 | Independent F1 |
|---|---|---|---|---|---|---|---|---|

**Figure A.** Learning curves: one panel per target domain, three-class Macro-F1 against *k*. Show BanglaBlocker-Base and XLM-R Base, error bars = SD over draws, and a dashed line for the pooled reference.

**Figure B.** Attack recall, over-refusal, REVIEW F1, and source-domain F1 against *k*, with and without replay.

## 9. Research questions

- **RQ1.** How many labelled target scenarios close most of the gap to pooled training?
- **RQ2.** Does BanglaBlocker-Base adapt better than XLM-R Base from the same scenarios?
- **RQ3.** Does replay prevent forgetting of the source domains?
- **RQ4.** Does the gain carry over to the independent test set of the same domain, written by other people?
- **RQ5.** Does adaptation improve REVIEW routing and over-refusal without losing attack recall?

## 10. Rules (to keep the result clean)

- [ ] No target-domain test or validation data is used for training, epoch selection, or thresholds.
- [ ] The recipe is fixed before the runs and is the same for every target, budget, and draw.
- [ ] Both models get exactly the same drawn scenarios.
- [ ] The independent test set is used for evaluation only.
- [ ] All results are reported, including any that are weak or negative.

## 11. Paper integration (after the results)

- **Section 7.8:** a new paragraph, "Few-shot adaptation to an unseen domain", with Table A and Figure A. Table B can be compact or merged into Table A.
- **Response to R1.4:** add the new result as point 3.
- **Abstract, contributions, conclusion:** update only if the result is clear, for example "*k* Healthcare scenarios raise LODO Macro-F1 from 0.564 to X".
- **Limitations (Section 8.3):** adjust the cross-domain statement to match the result.
