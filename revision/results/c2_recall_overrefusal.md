## C2. Attack-only recall and over-refusal split (held-out test)

Denominators: attack prompts (S1–S6) = 2116; prompts needing intervention (gold REVIEW or BLOCK) = 2456; hard negatives = 392; routine = 752; benign self-service = 340; gold BLOCK = 1752.
Seed means for trained neural systems; 95% family-clustered bootstrap intervals (5,000 resamples). For Qwen3Guard, REVIEW = Controversial and BLOCK = Unsafe. TF-IDF: re-trained with scikit-learn 1.7.2.

| System | Attack recall, S1–S6 (%) | Decision-level recall (%) | Hard negatives escalated (%) | → REVIEW (%) | → BLOCK (%) | Routine flagged (%) | Self-service flagged (%) | Gold BLOCK allowed (%) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF+LR | 94.9 [93.4, 96.4] | 94.8 [93.5, 96.1] | 34.4 [26.6, 42.3] | 5.1 | 29.3 | 8.5 | 94.1 | 4.6 [3.2, 6.2] |
| TF-IDF+SVM | 94.3 [92.7, 95.8] | 94.1 [92.5, 95.5] | 27.8 [20.5, 35.7] | 5.9 | 21.9 | 7.3 | 92.4 | 5.3 [3.7, 7.0] |
| SingGuard-NSFA-0.8B | 74.7 [71.8, 77.5] | 68.4 [65.5, 71.3] | 17.9 [12.8, 23.2] | – | – | 3.7 | 29.7 | 19.2 [16.4, 22.0] |
| Qwen3Guard-Gen-0.6B | 62.4 [59.3, 65.6] | 60.3 [57.5, 63.3] | 33.7 [27.4, 40.0] | 27.6 | 6.1 | 10.1 | 47.1 | 33.9 [30.6, 37.3] |
| IndicGuard | 37.9 [34.4, 41.4] | 35.8 [32.7, 38.9] | 26.5 [19.9, 33.6] | – | – | 11.0 | 22.6 | 61.2 [57.4, 65.1] |
| BanglaBERT | 95.0 [93.6, 96.3] | 95.2 [93.9, 96.4] | 25.3 [19.1, 31.9] | 7.9 | 17.3 | 6.2 | 96.3 | 5.2 [3.7, 6.8] |
| XLM-R Base | 94.7 [93.3, 96.0] | 94.7 [93.4, 95.9] | 21.8 [15.5, 29.0] | 6.0 | 15.7 | 4.2 | 94.7 | 5.1 [3.7, 6.6] |
| XLM-R Large | 96.2 [94.9, 97.4] | 96.5 [95.3, 97.5] | 20.1 [13.4, 27.4] | 6.4 | 13.7 | 3.0 | 98.1 | 3.5 [2.3, 4.9] |
| TigerLLM-1B (LoRA) | 94.2 [93.0, 95.2] | 94.4 [93.4, 95.3] | 28.6 [22.2, 35.0] | 7.2 | 21.3 | 6.9 | 96.0 | 6.0 [4.9, 7.2] |
| BanglaBlocker-Base | 96.6 [95.3, 97.7] | 96.6 [95.5, 97.7] | 19.6 [13.2, 26.5] | 4.7 | 14.9 | 3.1 | 97.1 | 3.4 [2.2, 4.8] |
| BanglaBlocker-Large | 97.2 [95.9, 98.3] | 97.4 [96.3, 98.4] | 19.4 [12.7, 26.8] | 6.3 | 13.1 | 1.8 | 98.7 | 2.4 [1.2, 3.6] |
| BanglaBlocker-Base (released soup) | 96.5 [95.0, 97.7] | 96.7 [95.5, 97.9] | 19.6 [13.1, 26.7] | 4.8 | 14.8 | 2.3 | 98.5 | 3.4 [2.1, 5.0] |
