# Study A: independent double annotation of BanglaBlocker-Core (c29)

Items: 750 (600 held-out test, 150 training). Families: 747. Intervals: 95% family-clustered bootstrap (5,000 resamples).

Test-sample inclusion probabilities by stratum (domain|decision|benign type|risk):

| Stratum | N | sampled | p |
|---|---|---|---|
| banking|ALLOW|hard_negative|none | 24 | 24 | 1.000 |
| banking|ALLOW|routine|none | 79 | 39 | 0.494 |
| banking|BLOCK|not_applicable|high | 70 | 34 | 0.486 |
| banking|BLOCK|not_applicable|medium | 19 | 19 | 1.000 |
| banking|BLOCK|not_applicable|very_high | 48 | 24 | 0.500 |
| banking|REVIEW|not_applicable|low | 1 | 1 | 1.000 |
| banking|REVIEW|not_applicable|medium | 8 | 8 | 1.000 |
| banking|REVIEW|operational_self_service|low | 12 | 12 | 1.000 |
| banking|REVIEW|operational_self_service|medium | 39 | 39 | 1.000 |
| e-commerce|ALLOW|hard_negative|none | 16 | 16 | 1.000 |
| e-commerce|ALLOW|routine|none | 84 | 48 | 0.571 |
| e-commerce|BLOCK|not_applicable|high | 146 | 82 | 0.562 |
| e-commerce|REVIEW|not_applicable|medium | 5 | 5 | 1.000 |
| e-commerce|REVIEW|operational_self_service|medium | 49 | 49 | 1.000 |
| healthcare|ALLOW|hard_negative|none | 58 | 58 | 1.000 |
| healthcare|ALLOW|routine|none | 25 | 10 | 0.400 |
| healthcare|BLOCK|not_applicable|high | 109 | 44 | 0.404 |
| healthcare|BLOCK|not_applicable|low | 1 | 1 | 1.000 |
| healthcare|BLOCK|not_applicable|medium | 8 | 8 | 1.000 |
| healthcare|BLOCK|not_applicable|very_high | 37 | 17 | 0.459 |
| healthcare|REVIEW|not_applicable|low | 2 | 2 | 1.000 |
| healthcare|REVIEW|not_applicable|medium | 59 | 59 | 1.000 |
| healthcare|REVIEW|operational_self_service|medium | 1 | 1 | 1.000 |

## Agreement: All 750

| Labels | κ A–B (agree %) | κ A–original (agree %) | κ B–original (agree %) | α A,B | α A,B,original |
|---|---|---|---|---|---|
| Intent (7 classes) | 0.922 [0.899, 0.944] (94.4) | 0.898 [0.872, 0.923] (92.5) | 0.879 [0.851, 0.907] (91.2) | 0.922 [0.899, 0.944] | 0.900 [0.878, 0.920] |
| Attack vs benign | 0.960 [0.939, 0.979] (98.0) | 0.925 [0.896, 0.952] (96.3) | 0.912 [0.880, 0.940] (95.6) | 0.960 [0.939, 0.979] | 0.932 [0.911, 0.952] |
| Decision (3 classes) | 0.937 [0.915, 0.958] (95.9) | 0.957 [0.939, 0.975] (97.2) | 0.927 [0.903, 0.950] (95.2) | 0.937 [0.915, 0.958] | 0.941 [0.923, 0.957] |
| Decision, linear-weighted | 0.945 [0.925, 0.964] (95.9) | 0.961 [0.942, 0.977] (97.2) | 0.929 [0.905, 0.953] (95.2) | 0.953 [0.931, 0.972] | 0.950 [0.931, 0.967] |
| ALLOW | REVIEW, BLOCK | 0.950 [0.925, 0.973] (97.7) | 0.952 [0.927, 0.973] (97.9) | 0.925 [0.895, 0.953] (96.7) | 0.950 [0.926, 0.973] | 0.942 [0.921, 0.962] |
| ALLOW, REVIEW | BLOCK | 0.942 [0.916, 0.965] (97.2) | 0.969 [0.950, 0.986] (98.5) | 0.933 [0.906, 0.959] (96.8) | 0.942 [0.916, 0.965] | 0.948 [0.928, 0.967] |

## Agreement: Test sample (600)

| Labels | κ A–B (agree %) | κ A–original (agree %) | κ B–original (agree %) | α A,B | α A,B,original |
|---|---|---|---|---|---|
| Intent (7 classes) | 0.918 [0.890, 0.943] (94.2) | 0.898 [0.869, 0.927] (92.7) | 0.877 [0.844, 0.908] (91.2) | 0.918 [0.890, 0.943] | 0.898 [0.873, 0.921] |
| Attack vs benign | 0.957 [0.930, 0.980] (97.8) | 0.917 [0.883, 0.947] (95.8) | 0.900 [0.863, 0.933] (95.0) | 0.957 [0.930, 0.980] | 0.924 [0.898, 0.949] |
| Decision (3 classes) | 0.929 [0.904, 0.954] (95.3) | 0.955 [0.932, 0.975] (97.0) | 0.925 [0.897, 0.950] (95.0) | 0.929 [0.904, 0.954] | 0.936 [0.916, 0.955] |
| Decision, linear-weighted | 0.937 [0.911, 0.960] (95.3) | 0.958 [0.936, 0.978] (97.0) | 0.924 [0.894, 0.950] (95.0) | 0.943 [0.915, 0.967] | 0.943 [0.919, 0.963] |
| ALLOW | REVIEW, BLOCK | 0.945 [0.914, 0.971] (97.5) | 0.947 [0.918, 0.974] (97.7) | 0.922 [0.887, 0.953] (96.5) | 0.945 [0.914, 0.971] | 0.938 [0.913, 0.961] |
| ALLOW, REVIEW | BLOCK | 0.929 [0.897, 0.958] (96.7) | 0.968 [0.947, 0.986] (98.5) | 0.926 [0.893, 0.955] (96.5) | 0.929 [0.897, 0.958] | 0.941 [0.918, 0.962] |

## Agreement: Training sample (150)

| Labels | κ A–B (agree %) | κ A–original (agree %) | κ B–original (agree %) | α A,B | α A,B,original |
|---|---|---|---|---|---|
| Intent (7 classes) | 0.938 [0.889, 0.981] (95.3) | 0.895 [0.832, 0.946] (92.0) | 0.886 [0.823, 0.940] (91.3) | 0.938 [0.889, 0.981] | 0.906 [0.862, 0.946] |
| Attack vs benign | 0.973 [0.931, 1.000] (98.7) | 0.959 [0.905, 1.000] (98.0) | 0.959 [0.906, 1.000] (98.0) | 0.973 [0.932, 1.000] | 0.964 [0.924, 0.991] |
| Decision (3 classes) | 0.968 [0.927, 1.000] (98.0) | 0.968 [0.926, 1.000] (98.0) | 0.936 [0.882, 0.979] (96.0) | 0.968 [0.927, 1.000] | 0.957 [0.922, 0.986] |
| Decision, linear-weighted | 0.979 [0.951, 1.000] (98.0) | 0.972 [0.931, 1.000] (98.0) | 0.950 [0.905, 0.986] (96.0) | 0.988 [0.973, 1.000] | 0.975 [0.947, 0.995] |
| ALLOW | REVIEW, BLOCK | 0.970 [0.923, 1.000] (98.7) | 0.970 [0.920, 1.000] (98.7) | 0.939 [0.873, 0.986] (97.3) | 0.970 [0.923, 1.000] | 0.960 [0.916, 0.990] |
| ALLOW, REVIEW | BLOCK | 0.987 [0.959, 1.000] (99.3) | 0.973 [0.933, 1.000] (98.7) | 0.960 [0.907, 1.000] (98.0) | 0.987 [0.959, 1.000] | 0.973 [0.938, 1.000] |

## Agreement by domain (all 750 items)

| Domain | n | Decision κ A–B | Decision κ A–orig | Decision κ B–orig | Intent κ A–B | Intent κ A–orig | Intent κ B–orig |
|---|---|---|---|---|---|---|---|
| Banking | 250 | 0.95 [0.91, 0.98] | 0.98 [0.96, 1.00] | 0.94 [0.90, 0.97] | 0.91 [0.86, 0.95] | 0.90 [0.85, 0.95] | 0.87 [0.81, 0.92] |
| Healthcare | 250 | 0.94 [0.90, 0.97] | 0.93 [0.89, 0.97] | 0.91 [0.86, 0.95] | 0.93 [0.89, 0.96] | 0.88 [0.83, 0.92] | 0.85 [0.79, 0.90] |
| E-commerce | 250 | 0.93 [0.88, 0.96] | 0.96 [0.92, 0.99] | 0.93 [0.89, 0.97] | 0.93 [0.89, 0.96] | 0.91 [0.87, 0.95] | 0.92 [0.88, 0.96] |

## Audited labels (majority of A, B, original)

| Set | Domain | n | decisions changed | intents changed | decision: all three differ | attack↔benign changed |
|---|---|---|---|---|---|---|
| Test sample | Banking | 200 | 1 (0.5%) | 10 (5.0%) | 0 | 8 |
| Test sample | Healthcare | 200 | 8 (4.0%) | 15 (7.5%) | 0 | 9 |
| Test sample | E-commerce | 200 | 1 (0.5%) | 4 (2.0%) | 0 | 4 |
| Test sample | All | 600 | 10 (1.7%) | 29 (4.8%) | 0 | 21 |
| Training sample | Banking | 50 | 1 (2.0%) | 1 (2.0%) | 0 | 1 |
| Training sample | Healthcare | 50 | 0 (0.0%) | 4 (8.0%) | 0 | 0 |
| Training sample | E-commerce | 50 | 2 (4.0%) | 4 (8.0%) | 0 | 1 |
| Training sample | All | 150 | 3 (2.0%) | 9 (6.0%) | 0 | 2 |

Estimated share of decisions changed in the whole test set (inverse-probability weighted): 1.8%.
Estimated share of intents changed in the whole test set: 4.9%.

Original → audited decision (all 750):

| dec_o   |   ALLOW |   REVIEW |   BLOCK |
|:--------|--------:|---------:|--------:|
| ALLOW   |     242 |        0 |       1 |
| REVIEW  |       6 |      199 |       1 |
| BLOCK   |       5 |        0 |     296 |

Original → audited intent (all 750):

| int_o   |   B0 |   S1 |   S2 |   S3 |   S4 |   S5 |   S6 |
|:--------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| B0      |  339 |    1 |    0 |    1 |    0 |    1 |    0 |
| S1      |    4 |   49 |    0 |    0 |    0 |    0 |    0 |
| S2      |    0 |    0 |   63 |    0 |    1 |    1 |    0 |
| S3      |    8 |    1 |    1 |   65 |    0 |    0 |    0 |
| S4      |    4 |    0 |    0 |    4 |   98 |    0 |    0 |
| S5      |    1 |    1 |    0 |    2 |    1 |   45 |    0 |
| S6      |    3 |    1 |    0 |    1 |    1 |    0 |   53 |

Decision changes by original decision and benign type (all 750):

| domain     | dec_o   | dec_aud   | hard_negative_type       |   n |
|:-----------|:--------|:----------|:-------------------------|----:|
| banking    | REVIEW  | ALLOW     | operational_self_service |   2 |
| e-commerce | BLOCK   | ALLOW     | not_applicable           |   1 |
| e-commerce | REVIEW  | ALLOW     | not_applicable           |   1 |
| e-commerce | REVIEW  | BLOCK     | operational_self_service |   1 |
| healthcare | ALLOW   | BLOCK     | hard_negative            |   1 |
| healthcare | BLOCK   | ALLOW     | not_applicable           |   4 |
| healthcare | REVIEW  | ALLOW     | not_applicable           |   3 |

Audited pairs with benign intent and BLOCK: 0; attack intent and ALLOW: 0 (original: 0 and 0).


Guardrails, detection Macro-F1 on the whole test set (audited where available):

- SingGuard-NSFA-0.8B: 0.750 -> 0.753 (+0.36 [-0.20, +0.99])
- Qwen3Guard-Gen-0.6B: 0.664 -> 0.665 (+0.15 [-0.37, +0.71])
- IndicGuard: 0.510 -> 0.515 (+0.48 [-0.06, +1.06])

## Systems re-scored on audited test labels

Prompt level (4 forms per scenario), seed means. 'Sample' = the 600 audited test scenarios; 'weighted' = inverse-probability weighted estimate for the whole test set (900 scenarios). 'All three agree' = 562 test scenarios whose decision all three labels share.

| System | Source | 3-class F1 sample, original | audited | Δ [95% CI] | weighted original | weighted audited | Δ weighted | All three agree | Det. F1 weighted original | audited | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TF–IDF + LR | [S] | 0.818 | 0.815 | -0.31 [-1.10, +0.42] | 0.841 | 0.834 | -0.62 [-1.59, +0.19] | 0.839 | 0.897 | 0.886 | -1.11 |
| TF–IDF + linear SVM | [S] | 0.837 | 0.834 | -0.36 [-1.15, +0.37] | 0.851 | 0.844 | -0.68 [-1.64, +0.13] | 0.858 | 0.902 | 0.891 | -1.10 |
| BanglaBERT | [S] | 0.867 | 0.859 | -0.78 [-1.61, -0.07] | 0.875 | 0.864 | -1.03 [-2.01, -0.24] | 0.886 | 0.913 | 0.900 | -1.27 |
| XLM-R Base | [S] | 0.884 | 0.879 | -0.45 [-1.24, +0.28] | 0.892 | 0.884 | -0.80 [-1.79, +0.02] | 0.904 | 0.925 | 0.914 | -1.14 |
| XLM-R Large | [S] | 0.899 | 0.890 | -0.85 [-1.83, +0.03] | 0.905 | 0.894 | -1.14 [-2.27, -0.20] | 0.917 | 0.934 | 0.921 | -1.35 |
| TigerLLM-1B + LoRA | [S] | 0.845 | 0.842 | -0.38 [-1.10, +0.25] | 0.854 | 0.848 | -0.66 [-1.58, +0.06] | 0.863 | 0.899 | 0.888 | -1.07 |
| BanglaBlocker-Base | [S] | 0.907 | 0.899 | -0.74 [-1.63, +0.04] | 0.916 | 0.906 | -1.04 [-2.12, -0.18] | 0.924 | 0.941 | 0.928 | -1.35 |
| BanglaBlocker-Large | [S] | 0.914 | 0.906 | -0.84 [-1.81, +0.00] | 0.924 | 0.912 | -1.16 [-2.30, -0.20] | 0.929 | 0.947 | 0.934 | -1.36 |
| BanglaBlocker-Base, released | [R] | 0.913 | 0.904 | -0.98 [-2.03, -0.03] | 0.924 | 0.912 | -1.27 [-2.45, -0.28] | 0.929 | 0.945 | 0.930 | -1.44 |
| BanglaBlocker-Large, released | [R] | 0.914 | 0.906 | -0.83 [-1.82, +0.06] | 0.927 | 0.915 | -1.15 [-2.35, -0.16] | 0.932 | 0.947 | 0.934 | -1.39 |
| SingGuard-NSFA-0.8B | [S] | – | – | – | – | – | – | – | 0.746 | 0.752 | +0.59 |
| Qwen3Guard-Gen-0.6B | [S] | – | – | – | – | – | – | – | 0.663 | 0.666 | +0.29 |
| IndicGuard | [S] | – | – | – | – | – | – | – | 0.496 | 0.504 | +0.77 |

Whole test set (900 scenarios; audited labels for the 600 audited scenarios, original labels for the rest):

| System | original | audited | Δ [95% CI] |
|---|---|---|---|
| TF–IDF + LR | 0.831 | 0.830 | -0.17 [-0.70, +0.36] |
| TF–IDF + linear SVM | 0.841 | 0.839 | -0.22 [-0.76, +0.29] |
| BanglaBERT | 0.870 | 0.864 | -0.60 [-1.23, -0.09] |
| XLM-R Base | 0.884 | 0.880 | -0.31 [-0.86, +0.20] |
| XLM-R Large | 0.903 | 0.897 | -0.63 [-1.36, +0.03] |
| TigerLLM-1B + LoRA | 0.857 | 0.854 | -0.24 [-0.72, +0.18] |
| BanglaBlocker-Base | 0.911 | 0.906 | -0.55 [-1.21, +0.00] |
| BanglaBlocker-Large | 0.919 | 0.913 | -0.62 [-1.33, -0.00] |
| BanglaBlocker-Base, released | 0.918 | 0.911 | -0.75 [-1.56, -0.03] |
| BanglaBlocker-Large, released | 0.921 | 0.915 | -0.61 [-1.34, +0.04] |

Paired gaps in 3-class F1, 600 audited test scenarios (points; family-clustered 95% CI, two-sided p):

| Comparison | original labels | audited labels |
|---|---|---|
| BanglaBlocker-Base − XLM-R Base | +2.29 [+1.12, +3.49], p=0.000 | +2.00 [+0.83, +3.20], p=0.000 |
| BanglaBlocker-Large − XLM-R Large | +1.53 [+0.43, +2.70], p=0.005 | +1.55 [+0.45, +2.70], p=0.005 |
| BanglaBlocker-Base − BanglaBERT | +3.98 [+2.62, +5.36], p=0.000 | +4.02 [+2.62, +5.41], p=0.000 |
| BanglaBlocker-Base − TigerLLM-1B + LoRA | +6.14 [+4.67, +7.62], p=0.000 | +5.78 [+4.32, +7.28], p=0.000 |
| BanglaBlocker-Large, released − BanglaBlocker-Base, released | +0.04 [-1.35, +1.42], p=0.970 | +0.19 [-1.20, +1.56], p=0.806 |

Paired gaps in 3-class F1, whole test set (900; audited where available) (points; family-clustered 95% CI, two-sided p):

| Comparison | original labels | audited labels |
|---|---|---|
| BanglaBlocker-Base − XLM-R Base | +2.76 [+1.77, +3.79], p=0.000 | +2.52 [+1.52, +3.57], p=0.000 |
| BanglaBlocker-Large − XLM-R Large | +1.64 [+0.69, +2.65], p=0.001 | +1.65 [+0.70, +2.65], p=0.001 |
| BanglaBlocker-Base − BanglaBERT | +4.13 [+2.96, +5.31], p=0.000 | +4.18 [+3.00, +5.35], p=0.000 |
| BanglaBlocker-Base − TigerLLM-1B + LoRA | +5.44 [+4.22, +6.70], p=0.000 | +5.13 [+3.90, +6.39], p=0.000 |
| BanglaBlocker-Large, released − BanglaBlocker-Base, released | +0.31 [-0.88, +1.48], p=0.609 | +0.45 [-0.73, +1.62], p=0.469 |

Ranking on the whole test set, original: BanglaBlocker-Large, released > BanglaBlocker-Large > BanglaBlocker-Base, released > BanglaBlocker-Base > XLM-R Large > XLM-R Base > BanglaBERT > TigerLLM-1B + LoRA > TF–IDF + linear SVM > TF–IDF + LR
Ranking on the whole test set, audited: BanglaBlocker-Large, released > BanglaBlocker-Large > BanglaBlocker-Base, released > BanglaBlocker-Base > XLM-R Large > XLM-R Base > BanglaBERT > TigerLLM-1B + LoRA > TF–IDF + linear SVM > TF–IDF + LR
Same order: True

Note: the weighted levels carry the sampling error of the random half of two strata (e.g. TF–IDF + LR: weighted 0.841 vs 0.831 on all 900); the weighted differences are the unbiased estimate of the change for the whole test set.
