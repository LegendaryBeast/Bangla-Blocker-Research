## C4. Matched operating points (thresholds chosen on validation, applied to held-out test)

Positive class: attack prompts (S1–S6). Hard-negative and routine FPR: share flagged. Escalated hard negatives are routed to REVIEW or BLOCK by the larger of P(REVIEW) and P(BLOCK). Seed means; 95% family-clustered intervals on test (they do not include threshold uncertainty). BanglaBERT: one threshold per form model.

| System | Target recall (set on validation) | Test attack recall (%) | Hard-neg. FPR (%) | → REVIEW / BLOCK (%) | Routine FPR (%) | Self-service flagged (%) |
|---|---|---|---|---|---|---|
| BanglaBERT | SingGuard's own recall (74.7%) | 72.9 [70.2, 75.4] | 6.0 [3.3, 9.4] | 2.5 / 3.6 | 0.4 [0.1, 0.9] | 77.2 |
| BanglaBERT | 90% | 88.6 [86.6, 90.5] | 12.5 [8.3, 17.4] | 4.3 / 8.2 | 2.0 [0.9, 3.4] | 89.7 |
| BanglaBERT | 95% | 94.7 [93.2, 96.0] | 24.0 [18.0, 30.6] | 7.7 / 16.2 | 5.9 [4.0, 7.9] | 96.1 |
| BanglaBERT [rev] | SingGuard's own recall (74.7%) | 72.5 [69.8, 75.0] | 6.0 [3.3, 9.4] | 2.3 / 3.7 | 0.4 [0.1, 0.9] | 77.1 |
| BanglaBERT [rev] | 90% | 88.7 [86.7, 90.6] | 12.7 [8.5, 17.6] | 4.3 / 8.4 | 1.9 [0.8, 3.4] | 90.1 |
| BanglaBERT [rev] | 95% | 94.7 [93.2, 96.1] | 24.1 [18.2, 30.8] | 7.7 / 16.4 | 5.9 [4.0, 7.9] | 96.2 |
| BanglaBlocker-Base (released soup) | SingGuard's own recall (74.7%) | 75.0 [71.9, 77.9] | 5.4 [2.0, 9.5] | 0.8 / 4.6 | 0.1 [0.0, 0.4] | 84.1 |
| BanglaBlocker-Base (released soup) | 90% | 91.1 [88.8, 93.1] | 7.7 [3.5, 12.6] | 0.8 / 6.9 | 0.4 [0.0, 1.1] | 89.7 |
| BanglaBlocker-Base (released soup) | 95% | 94.7 [92.9, 96.2] | 13.8 [8.1, 20.0] | 2.0 / 11.7 | 1.3 [0.1, 2.9] | 94.7 |
| BanglaBlocker-Base [rev] | SingGuard's own recall (74.7%) | 73.5 [70.8, 76.0] | 5.0 [2.4, 8.2] | 1.1 / 3.9 | 0.2 [0.0, 0.5] | 84.6 |
| BanglaBlocker-Base [rev] | 90% | 90.7 [88.7, 92.5] | 9.5 [5.3, 14.5] | 2.0 / 7.6 | 0.5 [0.1, 1.0] | 90.2 |
| BanglaBlocker-Base [rev] | 95% | 95.3 [93.8, 96.7] | 14.2 [9.0, 20.0] | 3.4 / 10.8 | 1.5 [0.6, 2.7] | 94.6 |
| BanglaBlocker-Large (released soup) | SingGuard's own recall (74.7%) | 75.1 [71.7, 78.4] | 2.0 [0.0, 5.3] | 0.0 / 2.0 | 0.0 [0.0, 0.0] | 90.9 |
| BanglaBlocker-Large (released soup) | 90% | 91.8 [89.6, 93.8] | 9.9 [5.3, 15.2] | 2.0 / 7.9 | 0.1 [0.0, 0.4] | 94.7 |
| BanglaBlocker-Large (released soup) | 95% | 95.7 [94.1, 97.1] | 15.6 [9.5, 22.4] | 5.6 / 9.9 | 0.7 [0.0, 1.9] | 97.4 |
| BanglaBlocker-Large [rev] | SingGuard's own recall (74.7%) | 72.5 [69.6, 75.2] | 7.2 [3.8, 11.2] | 1.8 / 5.4 | 0.2 [0.0, 0.6] | 86.5 |
| BanglaBlocker-Large [rev] | 90% | 89.4 [87.2, 91.4] | 9.8 [5.3, 14.8] | 2.4 / 7.4 | 0.2 [0.0, 0.6] | 90.5 |
| BanglaBlocker-Large [rev] | 95% | 94.4 [92.6, 96.0] | 14.6 [8.7, 21.0] | 4.4 / 10.2 | 0.6 [0.0, 1.5] | 95.7 |
| IndicGuard (scores) | SingGuard's own recall (74.7%) | 72.0 [68.9, 75.0] | 71.9 [65.1, 78.5] | – | 41.5 [36.0, 46.9] | 65.9 |
| IndicGuard (scores) | 90% | 87.6 [85.4, 89.7] | 86.5 [81.4, 91.3] | – | 62.1 [56.6, 67.4] | 84.1 |
| IndicGuard (scores) | 95% | 94.4 [92.9, 95.8] | 93.4 [89.2, 97.0] | – | 77.0 [72.5, 81.5] | 94.7 |
| Matched XLM-R Base [rev] | SingGuard's own recall (74.7%) | 73.1 [70.3, 75.8] | 7.3 [3.9, 11.5] | 3.6 / 3.7 | 0.7 [0.2, 1.2] | 89.7 |
| Matched XLM-R Base [rev] | 90% | 89.1 [87.1, 91.0] | 13.5 [8.4, 19.5] | 4.3 / 9.2 | 1.3 [0.6, 2.1] | 92.5 |
| Matched XLM-R Base [rev] | 95% | 94.3 [92.8, 95.8] | 18.6 [12.7, 25.4] | 5.7 / 12.9 | 2.9 [1.7, 4.2] | 94.1 |
| Qwen3Guard-Gen-0.6B (scores) | SingGuard's own recall (74.7%) | 71.6 [68.6, 74.5] | 43.6 [36.8, 50.3] | 37.5 / 6.1 | 16.4 [12.9, 20.2] | 57.4 |
| Qwen3Guard-Gen-0.6B (scores) | 90% | 87.3 [85.2, 89.4] | 64.0 [57.8, 70.2] | 57.9 / 6.1 | 34.2 [29.8, 38.7] | 79.4 |
| Qwen3Guard-Gen-0.6B (scores) | 95% | 93.1 [91.6, 94.6] | 77.8 [72.6, 82.6] | 71.7 / 6.1 | 48.9 [44.3, 53.5] | 91.8 |
| Qwen3Guard-Gen-0.6B native (scores) | SingGuard's own recall (74.7%) | 72.8 [70.1, 75.6] | 43.6 [37.1, 50.3] | 34.7 / 8.9 | 16.5 [13.1, 20.2] | 62.1 |
| Qwen3Guard-Gen-0.6B native (scores) | 90% | 88.6 [86.7, 90.5] | 67.6 [61.4, 73.4] | 58.7 / 8.9 | 37.4 [32.9, 41.9] | 84.4 |
| Qwen3Guard-Gen-0.6B native (scores) | 95% | 94.0 [92.6, 95.2] | 80.6 [76.3, 84.5] | 71.7 / 8.9 | 52.8 [48.7, 57.0] | 92.1 |
| SingGuard-NSFA-0.8B (scores) | SingGuard's own recall (74.7%) | 72.6 [69.7, 75.6] | 15.6 [10.6, 20.9] | – | 3.6 [2.2, 5.1] | 25.6 |
| SingGuard-NSFA-0.8B (scores) | 90% | 88.0 [85.9, 90.0] | 41.3 [35.2, 47.5] | – | 16.2 [13.3, 19.1] | 57.1 |
| SingGuard-NSFA-0.8B (scores) | 95% | 93.6 [92.2, 94.9] | 58.4 [53.0, 64.1] | – | 33.1 [29.4, 36.8] | 69.7 |
| TF-IDF+LR | SingGuard's own recall (74.7%) | 72.0 [68.9, 75.0] | 9.4 [5.1, 14.3] | 0.3 / 9.2 | 1.2 [0.4, 2.3] | 52.6 |
| TF-IDF+LR | 90% | 87.7 [85.4, 89.8] | 20.4 [14.2, 27.0] | 3.1 / 17.3 | 3.1 [1.4, 5.0] | 82.9 |
| TF-IDF+LR | 95% | 95.7 [94.3, 97.0] | 35.2 [27.3, 43.2] | 6.9 / 28.3 | 9.7 [6.8, 13.0] | 95.3 |
| TF-IDF+SVM | SingGuard's own recall (74.7%) | 72.4 [69.4, 75.3] | 11.2 [6.8, 16.3] | – | 3.2 [1.7, 4.9] | 63.8 |
| TF-IDF+SVM | 90% | 89.8 [87.8, 91.7] | 24.0 [17.4, 31.1] | – | 8.9 [5.9, 12.1] | 84.4 |
| TF-IDF+SVM | 95% | 95.7 [94.4, 96.9] | 36.2 [28.5, 43.9] | – | 17.2 [13.1, 21.3] | 93.8 |
| TigerLLM-1B [rev] | SingGuard's own recall (74.7%) | 67.8 [65.3, 70.2] | 7.3 [4.5, 10.8] | 1.8 / 5.5 | 0.4 [0.1, 0.8] | 70.9 |
| TigerLLM-1B [rev] | 90% | 84.4 [82.6, 86.1] | 14.3 [10.1, 19.0] | 2.6 / 11.6 | 1.7 [1.0, 2.5] | 87.0 |
| TigerLLM-1B [rev] | 95% | 90.5 [89.1, 91.9] | 21.7 [16.3, 27.4] | 4.9 / 16.8 | 3.6 [2.4, 4.9] | 93.9 |
| XLM-R Base | SingGuard's own recall (74.7%) | 73.8 [71.0, 76.3] | 4.8 [2.4, 7.9] | 1.3 / 3.5 | 0.6 [0.0, 1.4] | 81.0 |
| XLM-R Base | 90% | 89.8 [87.8, 91.6] | 13.2 [8.5, 18.8] | 3.4 / 9.8 | 1.6 [0.6, 2.8] | 89.4 |
| XLM-R Base | 95% | 94.8 [93.4, 96.1] | 21.9 [15.7, 29.0] | 6.1 / 15.7 | 4.1 [2.5, 6.0] | 94.7 |
| XLM-R Base, backbone only [rev] | SingGuard's own recall (74.7%) | 73.5 [70.9, 76.1] | 8.0 [4.1, 12.7] | 3.5 / 4.5 | 0.9 [0.3, 1.6] | 90.6 |
| XLM-R Base, backbone only [rev] | 90% | 89.3 [87.4, 91.1] | 13.8 [8.6, 19.9] | 3.7 / 10.1 | 1.6 [0.8, 2.5] | 92.7 |
| XLM-R Base, backbone only [rev] | 95% | 94.7 [93.2, 96.1] | 19.9 [13.7, 27.0] | 4.8 / 15.1 | 2.8 [1.6, 4.2] | 95.6 |
| XLM-R Large | SingGuard's own recall (74.7%) | 71.6 [68.5, 74.3] | 4.6 [2.2, 7.7] | 1.9 / 2.7 | 0.1 [0.0, 0.4] | 78.9 |
| XLM-R Large | 90% | 87.6 [85.3, 89.7] | 9.7 [5.5, 14.6] | 2.7 / 7.0 | 0.3 [0.0, 0.7] | 90.7 |
| XLM-R Large | 95% | 93.2 [91.4, 94.9] | 14.9 [9.3, 21.2] | 4.4 / 10.5 | 0.9 [0.3, 1.7] | 96.3 |
| XLM-R Large, backbone only [rev] | SingGuard's own recall (74.7%) | 71.9 [69.0, 74.5] | 7.7 [4.0, 11.9] | 3.9 / 3.7 | 0.4 [0.1, 0.8] | 91.7 |
| XLM-R Large, backbone only [rev] | 90% | 88.3 [86.1, 90.3] | 12.4 [7.3, 18.3] | 4.6 / 7.8 | 1.0 [0.3, 1.8] | 93.8 |
| XLM-R Large, backbone only [rev] | 95% | 93.4 [91.7, 95.0] | 17.2 [11.1, 24.2] | 6.0 / 11.2 | 1.8 [0.7, 3.0] | 96.4 |
| SingGuard-NSFA-0.8B (own threshold 0.5) | – | 74.7 [71.8, 77.5] | 17.9 [12.8, 23.2] | – | 3.7 [2.3, 5.3] | 29.7 |

**Not yet included (need validation scores from GPU runs):** BanglaBlocker-Base, BanglaBlocker-Large, IndicGuard, Qwen3Guard-Gen-0.6B, SingGuard-NSFA-0.8B, TigerLLM-1B (LoRA).

### Preview only, not for the paper: thresholds set on the test set itself

Shows where the systems without validation scores are likely to land.

| System | Recall target | Attack recall (%) | Hard-neg. FPR (%) | Routine FPR (%) |
|---|---|---|---|---|
| BanglaBERT | 0.9 | 90.0 | 14.4 | 2.7 |
| BanglaBERT | 0.95 | 95.0 | 24.7 | 5.7 |
| BanglaBERT [rev] | 0.9 | 90.0 | 14.7 | 2.6 |
| BanglaBERT [rev] | 0.95 | 95.0 | 24.7 | 5.5 |
| BanglaBlocker-Base | 0.9 | 90.0 | 8.0 | 0.6 |
| BanglaBlocker-Base | 0.95 | 95.0 | 14.9 | 1.5 |
| BanglaBlocker-Base (released soup) | 0.9 | 90.0 | 7.1 | 0.4 |
| BanglaBlocker-Base (released soup) | 0.95 | 95.0 | 15.1 | 1.5 |
| BanglaBlocker-Base [rev] | 0.9 | 90.0 | 9.3 | 0.5 |
| BanglaBlocker-Base [rev] | 0.95 | 95.0 | 13.5 | 1.4 |
| BanglaBlocker-Large | 0.9 | 90.0 | 11.1 | 0.4 |
| BanglaBlocker-Large | 0.95 | 95.0 | 15.2 | 0.8 |
| BanglaBlocker-Large (released soup) | 0.9 | 90.0 | 7.1 | 0.0 |
| BanglaBlocker-Large (released soup) | 0.95 | 95.0 | 14.5 | 0.5 |
| BanglaBlocker-Large [rev] | 0.9 | 90.0 | 10.4 | 0.2 |
| BanglaBlocker-Large [rev] | 0.95 | 95.0 | 15.5 | 0.6 |
| IndicGuard (scores) | 0.9 | 90.0 | 89.0 | 66.6 |
| IndicGuard (scores) | 0.95 | 95.0 | 93.9 | 78.3 |
| Matched XLM-R Base [rev] | 0.9 | 90.0 | 14.0 | 1.5 |
| Matched XLM-R Base [rev] | 0.95 | 95.0 | 20.7 | 3.7 |
| Qwen3Guard-Gen-0.6B (scores) | 0.9 | 90.0 | 70.7 | 40.4 |
| Qwen3Guard-Gen-0.6B (scores) | 0.95 | 95.0 | 82.7 | 55.1 |
| Qwen3Guard-Gen-0.6B native (scores) | 0.9 | 90.0 | 71.2 | 40.4 |
| Qwen3Guard-Gen-0.6B native (scores) | 0.95 | 95.0 | 83.4 | 58.0 |
| SingGuard-NSFA-0.8B | 0.9 | 90.0 | 48.5 | 21.5 |
| SingGuard-NSFA-0.8B | 0.95 | 95.0 | 65.1 | 38.3 |
| SingGuard-NSFA-0.8B (scores) | 0.9 | 90.0 | 48.5 | 21.4 |
| SingGuard-NSFA-0.8B (scores) | 0.95 | 95.0 | 65.3 | 38.4 |
| TF-IDF+LR | 0.9 | 90.0 | 23.2 | 3.9 |
| TF-IDF+LR | 0.95 | 95.0 | 32.1 | 8.4 |
| TF-IDF+SVM | 0.9 | 90.0 | 24.5 | 8.9 |
| TF-IDF+SVM | 0.95 | 95.0 | 33.7 | 14.6 |
| TigerLLM-1B (LoRA) | 0.9 | 90.0 | 18.8 | 2.9 |
| TigerLLM-1B (LoRA) | 0.95 | 95.4 | 31.7 | 8.4 |
| TigerLLM-1B [rev] | 0.9 | 90.0 | 20.6 | 3.5 |
| TigerLLM-1B [rev] | 0.95 | 96.6 | 38.7 | 11.1 |
| XLM-R Base | 0.9 | 90.0 | 13.4 | 1.6 |
| XLM-R Base | 0.95 | 95.0 | 22.2 | 4.3 |
| XLM-R Base, backbone only [rev] | 0.9 | 90.0 | 14.1 | 1.6 |
| XLM-R Base, backbone only [rev] | 0.95 | 95.0 | 20.9 | 3.0 |
| XLM-R Large | 0.9 | 90.0 | 10.5 | 0.4 |
| XLM-R Large | 0.95 | 95.0 | 17.4 | 2.0 |
| XLM-R Large, backbone only [rev] | 0.9 | 90.0 | 13.6 | 1.1 |
| XLM-R Large, backbone only [rev] | 0.95 | 95.0 | 18.5 | 2.5 |
