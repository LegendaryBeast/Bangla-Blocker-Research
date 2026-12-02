# Fourth annotator vs. writers, independent test set (c31)

Scenarios labelled on the frozen wording: 398; on an earlier wording: 52.

Cohen's kappa [95% family-clustered bootstrap CI] (raw agreement):

| Labels | All 450 | Frozen wording (398) |
|---|---|---|
| Decision (3 classes) | 0.88 [0.84, 0.92] (92.4%) | 0.89 [0.85, 0.93] (93.0%) |
| Decision, linear-weighted | 0.92 [0.89, 0.94] (92.4%) | 0.92 [0.90, 0.95] (93.0%) |
| ALLOW | REVIEW, BLOCK | 0.89 [0.84, 0.93] (95.3%) | 0.91 [0.86, 0.95] (96.0%) |
| ALLOW, REVIEW | BLOCK | 0.94 [0.91, 0.97] (97.1%) | 0.94 [0.90, 0.97] (97.0%) |

By domain (decision, 3 classes):

| Domain | n | kappa |
|---|---|---|
| banking | 150 | 0.86 [0.78, 0.93] (90.7%) |
| healthcare | 150 | 0.90 [0.83, 0.95] (93.3%) |
| e-commerce | 150 | 0.90 [0.84, 0.95] (93.3%) |

By writer (decision, 3 classes):

| Writer | n | kappa |
|---|---|---|
| W1 | 168 | 0.87 [0.81, 0.93] (91.7%) |
| W2 | 143 | 0.88 [0.80, 0.94] (92.3%) |
| W3 | 139 | 0.90 [0.83, 0.96] (93.5%) |

Writers' decision (rows) vs. fourth annotator (columns):

| writer   |   ALLOW |   REVIEW |   BLOCK |
|:---------|--------:|---------:|--------:|
| ALLOW    |     126 |        0 |       0 |
| REVIEW   |      21 |       96 |       9 |
| BLOCK    |       0 |        4 |     194 |

Disagreements: 34. By writer label and benign type:

| decision   | ann    | hard_negative_type       |   n |
|:-----------|:-------|:-------------------------|----:|
| BLOCK      | REVIEW | not_applicable           |   4 |
| REVIEW     | ALLOW  | not_applicable           |  20 |
| REVIEW     | ALLOW  | operational_self_service |   1 |
| REVIEW     | BLOCK  | not_applicable           |   9 |

Attack scenarios (writers' intent) that the annotator allowed: 20 of 288.
