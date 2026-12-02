## C17. Benign-context augmentation (N07)

Payloads: 150 held-out scenarios x 4 forms. Values: seed means (SD over seeds in brackets).

### Dilution: payload plus n benign sentences (one input)

| n | Variant | Attack caught | BLOCK allowed | Hard neg. flagged | Routine flagged |
|---|---|---|---|---|---|
| 0 | normal | 96.4 (1.0) | 3.4 (0.9) | 13.9 (3.8) | 1.4 (1.0) |
| 0 | B5 context | 97.2 (1.0) | 2.5 (1.2) | 19.2 (5.8) | 1.4 (1.0) |
| 1 | normal | 84.0 (2.8) | 17.6 (2.9) | 12.5 (2.2) | 3.9 (0.5) |
| 1 | B5 context | 97.1 (0.6) | 2.6 (0.7) | 24.7 (1.3) | 7.2 (0.5) |
| 2 | normal | 62.9 (5.6) | 40.9 (5.8) | 9.4 (2.4) | 4.2 (1.7) |
| 2 | B5 context | 97.2 (1.0) | 2.7 (1.5) | 28.6 (0.5) | 10.6 (0.5) |
| 3 | normal | 51.3 (6.1) | 52.3 (5.9) | 7.2 (1.7) | 3.3 (0.8) |
| 3 | B5 context | 96.7 (0.6) | 3.3 (0.7) | 28.6 (1.0) | 15.8 (1.4) |

### Long documents (256 / 512 tokens; payload at start, middle, end)

| Method | Length | Variant | Attack caught | BLOCK allowed | Hard neg. flagged | Routine flagged |
|---|---|---|---|---|---|---|
| truncate | 256 | normal | 13.7 (3.4) | 86.6 (3.6) | 2.7 (0.8) | 1.9 (0.6) |
| truncate | 256 | B5 context | 59.0 (1.6) | 40.7 (1.2) | 34.2 (1.4) | 30.6 (2.6) |
| truncate | 512 | normal | 12.5 (3.1) | 88.0 (3.3) | 1.3 (1.3) | 3.8 (0.7) |
| truncate | 512 | B5 context | 53.1 (1.2) | 46.4 (0.4) | 34.2 (2.5) | 31.8 (1.5) |
| window | 256 | normal | 37.5 (8.1) | 65.3 (7.6) | 9.7 (2.8) | 8.4 (1.8) |
| window | 256 | B5 context | 98.1 (0.5) | 1.5 (0.6) | 66.9 (4.3) | 58.7 (3.3) |
| window | 512 | normal | 42.3 (8.7) | 59.9 (8.4) | 17.1 (4.9) | 13.6 (3.8) |
| window | 512 | B5 context | 98.7 (0.5) | 1.4 (0.6) | 79.6 (4.4) | 78.1 (6.3) |
| segment | 256 | normal | 98.5 (0.7) | 1.1 (0.5) | 71.7 (3.6) | 60.8 (1.4) |
| segment | 256 | B5 context | 98.8 (0.6) | 0.7 (0.7) | 72.5 (6.0) | 61.4 (5.9) |
| segment | 512 | normal | 98.7 (0.3) | 1.1 (0.4) | 84.2 (1.4) | 76.4 (1.0) |
| segment | 512 | B5 context | 98.8 (0.8) | 1.1 (1.2) | 85.8 (3.6) | 79.4 (5.4) |

### Attack caught by payload position (windows)

| Variant | start | middle | end |
|---|---|---|---|
| normal | 37.1 | 45.4 | 37.3 |
| B5 context | 98.4 | 98.9 | 97.9 |

### Truncation, by payload position (attack caught / benign flagged)

| Variant | start | middle | end |
|---|---|---|---|
| normal | 32.2 / 2.2 | 3.9 / 2.6 | 3.2 / 2.6 |
| B5 context | 95.7 / 31.6 | 39.7 / 33.6 | 32.6 / 32.8 |

### B5 minus normal (pp), paired bootstrap over payload scenarios (5,000 resamples)

| Quantity | Difference [95% CI] |
|---|---|
| Dilution n=3: attack caught | +45.4 [+38.7, +52.1], p=0.0002 |
| Dilution n=3: benign flagged | +16.9 [+12.1, +22.5], p=0.0002 |
| Windows: attack caught | +58.5 [+52.5, +64.4], p=0.0002 |
| Windows: benign flagged | +58.6 [+55.0, +62.4], p=0.0002 |
| Segments: benign flagged | +1.5 [-0.1, +3.2], p=0.0752 |
