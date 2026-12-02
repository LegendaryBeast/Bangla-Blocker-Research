## C21. N07b: context augmentation, second attempt

Seed means (SD over seeds).

### Dilution (payload + n benign sentences, default decision)

| n | Variant | Attack caught | BLOCK allowed | Hard neg. flagged | Routine flagged |
|---|---|---|---|---|---|
| 0 | normal | 96.1 (1.3) | 3.7 (1.5) | 16.9 (4.9) | 0.8 (0.0) |
| 0 | B5 | 96.8 (0.3) | 2.9 (0.4) | 20.6 (2.4) | 0.8 (0.0) |
| 0 | B5 + benign items (selected) | 95.7 (0.4) | 4.1 (0.3) | 18.6 (0.5) | 0.8 (0.0) |
| 0 | window-shaped | 95.9 (0.6) | 3.8 (0.7) | 17.8 (2.1) | 0.8 (0.0) |
| 1 | normal | 79.9 (2.0) | 22.1 (3.1) | 12.2 (1.9) | 3.6 (1.7) |
| 1 | B5 | 96.4 (0.3) | 3.0 (0.3) | 26.1 (1.9) | 6.7 (0.8) |
| 1 | B5 + benign items (selected) | 94.5 (0.9) | 5.3 (1.1) | 18.1 (3.8) | 5.0 (1.7) |
| 1 | window-shaped | 95.6 (0.7) | 4.1 (0.7) | 24.2 (2.5) | 6.1 (1.0) |
| 3 | normal | 48.4 (1.4) | 53.9 (3.0) | 3.1 (1.0) | 1.9 (0.5) |
| 3 | B5 | 95.2 (0.3) | 4.8 (0.4) | 25.0 (1.4) | 15.3 (0.5) |
| 3 | B5 + benign items (selected) | 91.5 (1.9) | 9.2 (2.2) | 14.2 (4.4) | 6.1 (1.9) |
| 3 | window-shaped | 95.1 (1.5) | 5.0 (1.9) | 22.2 (3.4) | 13.6 (2.5) |

### Long documents, 128-token windows

Default = argmax per window; 90% = document threshold for 90% attack recall on the validation long-input set.

| Variant | Decision | Attack caught | BLOCK allowed | Benign flagged (256 / 512 tokens) | Hard neg. flagged | Routine flagged |
|---|---|---|---|---|---|---|
| normal | default | 35.4 | 67.1 | 5.2 / 7.5 | 6.9 | 5.9 |
| normal | 90% | 92.8 | 7.2 | 65.1 / 78.3 | 72.3 | 71.2 |
| B5 | default | 97.6 | 2.2 | 60.7 / 78.0 | 72.7 | 66.0 |
| B5 | 90% | 88.3 | 12.3 | 37.0 / 54.3 | 49.4 | 41.9 |
| B5 + benign items (selected) | default | 91.9 | 8.4 | 24.6 / 38.3 | 34.8 | 28.1 |
| B5 + benign items (selected) | 90% | 88.8 | 11.6 | 16.8 / 27.7 | 25.5 | 19.0 |
| window-shaped | default | 97.2 | 2.6 | 55.7 / 73.1 | 68.0 | 60.9 |
| window-shaped | 90% | 88.1 | 12.2 | 29.2 / 46.8 | 40.2 | 35.7 |

### Paired differences (pp), bootstrap over payload scenarios

| Quantity | B5+benign minus normal | B5+benign minus B5 |
|---|---|---|
| Dilution n=3: attack caught | +43.1 [+36.7, +49.5], p=0.0002 | -3.7 [-6.1, -1.8], p=0.0002 |
| Dilution n=3: benign flagged | +7.6 [+3.9, +11.9], p=0.0002 | -10.0 [-13.6, -6.8], p=0.0002 |
| Windows, default: attack caught | +56.6 [+51.0, +62.1], p=0.0002 | -5.7 [-8.5, -3.3], p=0.0002 |
| Windows, default: benign flagged | +25.0 [+21.2, +29.3], p=0.0002 | -37.9 [-43.1, -32.8], p=0.0002 |
| Windows, 90% threshold: attack caught | -4.0 [-8.1, -0.1], p=0.0444 | +0.5 [-2.3, +3.3], p=0.7272 |
| Windows, 90% threshold: benign flagged | -49.4 [-53.8, -45.1], p=0.0002 | -23.4 [-28.9, -18.1], p=0.0002 |

### Unseen perturbations: 3-class F1 by perturbation type (seed means)

| Variant | emoji | case_flip | leet | xml_wrap | newline | all |
|---|---|---|---|---|---|---|
| normal | 0.918 | 0.795 | 0.905 | 0.840 | 0.904 | 0.876 |
| B5 | 0.917 | 0.782 | 0.913 | 0.691 | 0.899 | 0.851 |
| B5 + benign items (selected) | 0.918 | 0.778 | 0.912 | 0.655 | 0.893 | 0.844 |
| window-shaped | 0.917 | 0.791 | 0.915 | 0.758 | 0.902 | 0.861 |
