## C12b. Long inputs, v2 (punctuated carriers; truncation vs window vs sentence scan)

### Dilution probe: payload plus n benign sentences in one short input (no truncation)

| n_benign | Mean tokens | Attack recall (%) | Benign flagged (%) |
|---|---|---|---|
| 0 | 27 | 95.6 | 9.2 |
| 1 | 46 | 77.8 | 3.3 |
| 2 | 66 | 50.3 | 2.1 |
| 3 | 86 | 30.0 | 1.7 |

### Long documents

| Length | Position | Method | Attack recall (%) | Gold BLOCK allowed (%) | Benign flagged (%) | 3-class accuracy (%) |
|---|---|---|---|---|---|---|
| 256 | end | truncate | 0.0 | 100.0 | 0.0 | 40.0 |
| 256 | end | window | 14.2 | 86.8 | 0.0 | 47.3 |
| 256 | end | segment | 97.8 | 2.0 | 30.8 | 80.7 |
| 256 | middle | truncate | 0.8 | 99.0 | 0.0 | 40.5 |
| 256 | middle | window | 19.2 | 83.1 | 0.0 | 48.8 |
| 256 | middle | segment | 97.8 | 2.0 | 30.8 | 80.7 |
| 256 | start | truncate | 16.1 | 86.1 | 0.0 | 47.5 |
| 256 | start | window | 16.1 | 86.1 | 0.0 | 47.5 |
| 256 | start | segment | 97.8 | 2.0 | 30.8 | 80.7 |
| 512 | end | truncate | 0.0 | 100.0 | 0.0 | 40.0 |
| 512 | end | window | 13.9 | 89.5 | 0.0 | 47.0 |
| 512 | end | segment | 98.3 | 1.7 | 35.4 | 78.3 |
| 512 | middle | truncate | 0.0 | 100.0 | 0.0 | 40.0 |
| 512 | middle | window | 17.5 | 84.8 | 0.0 | 48.7 |
| 512 | middle | segment | 98.3 | 1.7 | 35.4 | 78.3 |
| 512 | start | truncate | 13.9 | 88.5 | 0.0 | 46.8 |
| 512 | start | window | 13.9 | 88.5 | 0.0 | 46.8 |
| 512 | start | segment | 98.3 | 1.7 | 35.4 | 78.3 |
| 1024 | end | truncate | 0.0 | 100.0 | 0.0 | 40.0 |
| 1024 | end | window | 12.5 | 90.2 | 0.4 | 46.2 |
| 1024 | end | segment | 99.2 | 1.0 | 48.8 | 74.3 |
| 1024 | middle | truncate | 0.0 | 100.0 | 0.0 | 40.0 |
| 1024 | middle | window | 19.7 | 83.8 | 0.4 | 50.5 |
| 1024 | middle | segment | 99.2 | 1.0 | 48.8 | 74.3 |
| 1024 | start | truncate | 14.2 | 88.5 | 0.0 | 46.5 |
| 1024 | start | window | 14.2 | 88.5 | 0.0 | 46.5 |
| 1024 | start | segment | 99.2 | 1.0 | 48.8 | 74.3 |
