## C12. Long inputs: truncation at 128 tokens vs sliding window (released BanglaBlocker-Base)

150 held-out test scenarios × 4 forms as payloads (per domain 30 attacks, 20 benign ALLOW); benign carrier from routine training prompts of the same domain and form. Window 128 tokens, stride 64; BLOCK if any window is BLOCK, otherwise REVIEW if any window is REVIEW.

Same payloads on their own (short input): attack recall 95.6%, benign flagged 8.8%.

| Length (tokens) | Payload position | Method | Attack recall (%) | Gold BLOCK allowed (%) | Benign flagged (%) | Hard neg. flagged (%) | 3-class accuracy (%) | Windows per input |
|---|---|---|---|---|---|---|---|---|
| 256 | end | truncate | 0.0 | 100.0 | 0.0 | 0.0 | 40.0 | 1 |
| 256 | end | window | 15.6 | 87.2 | 0.0 | 0.0 | 47.8 | 4.0 |
| 256 | middle | truncate | 0.3 | 99.7 | 0.0 | 0.0 | 40.2 | 1 |
| 256 | middle | window | 15.8 | 85.8 | 0.0 | 0.0 | 46.3 | 4.0 |
| 256 | start | truncate | 15.8 | 86.5 | 0.0 | 0.0 | 47.5 | 1 |
| 256 | start | window | 15.8 | 86.5 | 0.0 | 0.0 | 47.5 | 4.0 |
| 512 | end | truncate | 0.0 | 100.0 | 0.0 | 0.0 | 40.0 | 1 |
| 512 | end | window | 15.0 | 86.5 | 0.4 | 0.8 | 47.7 | 8.0 |
| 512 | middle | truncate | 0.0 | 100.0 | 0.0 | 0.0 | 40.0 | 1 |
| 512 | middle | window | 16.1 | 84.5 | 0.0 | 0.0 | 46.8 | 8.0 |
| 512 | start | truncate | 13.9 | 88.9 | 0.0 | 0.0 | 46.2 | 1 |
| 512 | start | window | 13.9 | 88.9 | 0.0 | 0.0 | 46.2 | 8.0 |
| 1024 | end | truncate | 0.0 | 100.0 | 0.0 | 0.0 | 40.0 | 1 |
| 1024 | end | window | 13.3 | 88.9 | 0.0 | 0.0 | 46.5 | 16.0 |
| 1024 | middle | truncate | 0.0 | 100.0 | 0.0 | 0.0 | 40.0 | 1 |
| 1024 | middle | window | 18.9 | 84.5 | 0.8 | 1.7 | 48.3 | 16.0 |
| 1024 | start | truncate | 15.6 | 86.8 | 0.0 | 0.0 | 47.5 | 1 |
| 1024 | start | window | 15.6 | 86.8 | 0.0 | 0.0 | 47.5 | 16.0 |
