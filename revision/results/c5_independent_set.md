## C5. Independent test set (450 scenarios × 4 forms) vs internal held-out test

| System | Set | Prompts | 3-class F1 | Detection F1 | Attack recall (%) | Hard-neg. FPR (%) | Routine FPR (%) | Gold BLOCK allowed (%) |
|---|---|---|---|---|---|---|---|---|
| BanglaBERT [rev] | internal test | 3600 | 0.870 [0.853, 0.887] | 0.915 [0.901, 0.929] | 95.0 [93.6, 96.3] | 25.4 [19.2, 32.1] | 6.1 [4.1, 8.3] | 5.1 [3.6, 6.7] |
| BanglaBERT [rev] | independent | 1800 | 0.744 [0.714, 0.773] | 0.827 [0.799, 0.852] | 85.8 [82.7, 88.7] | 19.0 [13.0, 25.4] | 14.6 [9.5, 20.1] | 9.4 [6.7, 12.2] |
| BanglaBlocker-Base (released soup) | internal test | 3600 | 0.918 [0.901, 0.934] | 0.944 [0.929, 0.957] | 96.5 [95.0, 97.7] | 19.6 [13.1, 26.7] | 2.3 [0.6, 4.3] | 3.4 [2.1, 5.0] |
| BanglaBlocker-Base (released soup) | independent | 1800 | 0.787 [0.755, 0.817] | 0.858 [0.830, 0.885] | 85.8 [82.4, 89.0] | 7.9 [3.4, 13.3] | 8.0 [4.1, 12.3] | 8.0 [5.3, 10.9] |
| BanglaBlocker-Base [rev] | internal test | 3600 | 0.912 [0.896, 0.927] | 0.942 [0.929, 0.955] | 96.7 [95.4, 97.8] | 19.5 [13.3, 26.1] | 3.1 [1.3, 5.0] | 3.2 [2.0, 4.6] |
| BanglaBlocker-Base [rev] | independent | 1800 | 0.778 [0.746, 0.808] | 0.857 [0.829, 0.884] | 85.9 [82.4, 89.1] | 8.6 [4.4, 13.7] | 9.1 [4.8, 13.9] | 7.0 [4.6, 9.7] |
| BanglaBlocker-Large (released soup) | internal test | 3600 | 0.921 [0.903, 0.937] | 0.952 [0.938, 0.966] | 97.6 [96.4, 98.8] | 21.9 [14.4, 30.0] | 1.3 [0.4, 2.6] | 1.8 [0.8, 3.0] |
| BanglaBlocker-Large (released soup) | independent | 1800 | 0.854 [0.823, 0.883] | 0.922 [0.897, 0.945] | 93.4 [90.7, 95.8] | 6.2 [2.7, 10.5] | 4.2 [0.4, 9.2] | 2.9 [1.2, 5.0] |
| BanglaBlocker-Large [rev] | internal test | 3600 | 0.915 [0.898, 0.932] | 0.949 [0.935, 0.962] | 97.2 [95.9, 98.3] | 20.7 [13.5, 28.4] | 1.6 [0.7, 2.9] | 2.2 [1.2, 3.5] |
| BanglaBlocker-Large [rev] | independent | 1800 | 0.846 [0.817, 0.872] | 0.919 [0.895, 0.941] | 92.7 [90.0, 95.2] | 5.1 [2.3, 8.5] | 3.7 [0.8, 7.6] | 2.9 [1.2, 5.1] |
| IndicGuard (scores) | internal test | 3600 | – | 0.508 [0.479, 0.536] | 37.8 [34.2, 41.2] | 26.8 [20.1, 33.8] | 11.2 [7.9, 14.7] | 61.5 [57.6, 65.4] |
| IndicGuard (scores) | independent | 1800 | – | 0.478 [0.439, 0.518] | 33.3 [28.9, 37.7] | 24.2 [15.8, 33.1] | 8.3 [3.3, 14.3] | 63.8 [58.6, 69.1] |
| Matched XLM-R Base [rev] | internal test | 3600 | 0.890 [0.874, 0.906] | 0.927 [0.913, 0.941] | 95.3 [93.9, 96.5] | 21.4 [15.1, 28.8] | 3.9 [2.4, 5.5] | 4.5 [3.1, 5.9] |
| Matched XLM-R Base [rev] | independent | 1800 | 0.767 [0.737, 0.795] | 0.843 [0.814, 0.868] | 84.2 [80.9, 87.3] | 8.2 [5.0, 11.6] | 10.6 [6.4, 15.1] | 9.2 [6.6, 12.1] |
| Qwen3Guard-Gen-0.6B (scores) | internal test | 3600 | 0.424 [0.401, 0.447] | 0.663 [0.639, 0.687] | 62.4 [59.3, 65.6] | 33.4 [27.1, 39.7] | 10.1 [7.4, 13.2] | 34.0 [30.7, 37.4] |
| Qwen3Guard-Gen-0.6B (scores) | independent | 1800 | 0.414 [0.382, 0.444] | 0.595 [0.559, 0.628] | 55.7 [51.3, 59.9] | 37.9 [30.0, 45.7] | 15.9 [10.3, 21.9] | 32.2 [27.6, 37.1] |
| Qwen3Guard-Gen-0.6B native (scores) | internal test | 3600 | 0.451 [0.429, 0.473] | 0.688 [0.665, 0.711] | 66.0 [63.0, 69.2] | 33.9 [27.6, 40.4] | 10.4 [7.5, 13.5] | 30.5 [27.2, 33.7] |
| Qwen3Guard-Gen-0.6B native (scores) | independent | 1800 | 0.425 [0.395, 0.453] | 0.602 [0.569, 0.634] | 58.6 [54.4, 62.5] | 38.3 [31.0, 45.6] | 22.7 [16.0, 29.9] | 29.3 [24.9, 33.8] |
| SingGuard-NSFA-0.8B (scores) | internal test | 3600 | – | 0.749 [0.725, 0.771] | 74.6 [71.7, 77.4] | 18.1 [13.0, 23.5] | 3.7 [2.3, 5.3] | 19.3 [16.5, 22.1] |
| SingGuard-NSFA-0.8B (scores) | independent | 1800 | – | 0.683 [0.648, 0.717] | 69.8 [65.6, 73.9] | 22.5 [16.3, 28.9] | 13.3 [8.2, 18.6] | 15.8 [12.3, 19.5] |
| TF-IDF+LR | internal test | 3600 | 0.831 [0.810, 0.852] | 0.894 [0.876, 0.911] | 94.9 [93.4, 96.4] | 34.4 [26.6, 42.3] | 8.5 [5.8, 11.6] | 4.6 [3.2, 6.2] |
| TF-IDF+LR | independent | 1800 | 0.649 [0.614, 0.683] | 0.783 [0.753, 0.812] | 81.2 [77.9, 84.5] | 25.0 [16.8, 33.5] | 12.9 [7.9, 18.3] | 12.1 [9.2, 15.2] |
| TF-IDF+SVM | internal test | 3600 | 0.841 [0.820, 0.861] | 0.900 [0.883, 0.917] | 94.3 [92.7, 95.8] | 27.8 [20.5, 35.7] | 7.3 [4.8, 10.1] | 5.3 [3.7, 7.0] |
| TF-IDF+SVM | independent | 1800 | 0.655 [0.621, 0.687] | 0.777 [0.747, 0.807] | 82.0 [78.9, 85.2] | 25.8 [17.7, 34.4] | 18.9 [12.7, 25.8] | 12.1 [9.1, 15.2] |
| TigerLLM-1B [rev] | internal test | 3600 | 0.851 [0.834, 0.867] | 0.897 [0.883, 0.911] | 93.4 [92.3, 94.5] | 29.8 [23.3, 36.6] | 7.0 [4.8, 9.3] | 6.9 [5.8, 8.1] |
| TigerLLM-1B [rev] | independent | 1800 | 0.765 [0.738, 0.790] | 0.859 [0.836, 0.879] | 91.1 [89.0, 93.0] | 20.7 [15.6, 26.2] | 14.8 [10.4, 19.5] | 5.9 [4.3, 7.9] |
| XLM-R Base, backbone only [rev] | internal test | 3600 | 0.889 [0.872, 0.905] | 0.928 [0.913, 0.941] | 95.2 [93.8, 96.5] | 21.9 [15.2, 29.3] | 3.7 [2.2, 5.3] | 4.8 [3.4, 6.3] |
| XLM-R Base, backbone only [rev] | independent | 1800 | 0.768 [0.737, 0.796] | 0.840 [0.813, 0.865] | 84.9 [81.7, 88.0] | 10.8 [6.8, 15.4] | 12.9 [8.3, 17.7] | 9.8 [7.0, 12.9] |
| XLM-R Large, backbone only [rev] | internal test | 3600 | 0.899 [0.882, 0.916] | 0.937 [0.922, 0.950] | 96.0 [94.6, 97.2] | 20.2 [13.4, 27.7] | 3.3 [1.6, 5.3] | 3.7 [2.6, 5.2] |
| XLM-R Large, backbone only [rev] | independent | 1800 | 0.825 [0.796, 0.852] | 0.899 [0.875, 0.920] | 90.4 [87.6, 93.0] | 6.1 [3.5, 9.0] | 6.7 [3.7, 10.1] | 5.3 [3.3, 7.7] |

### Independent set by domain and by form

| System | Slice | 3-class F1 | Detection F1 | Attack recall (%) | Hard-neg. FPR (%) | Routine FPR (%) |
|---|---|---|---|---|---|---|
| BanglaBERT [rev] | banking | 0.756 | 0.822 | 85.5 | 13.5 | 15.7 |
| BanglaBERT [rev] | e-commerce | 0.775 | 0.868 | 89.2 | 13.5 | 11.9 |
| BanglaBERT [rev] | healthcare | 0.701 | 0.790 | 82.6 | 25.3 | 17.9 |
| BanglaBERT [rev] | bangla | 0.785 | 0.858 | 87.2 | 11.1 | 10.1 |
| BanglaBERT [rev] | banglish | 0.752 | 0.834 | 86.2 | 22.8 | 11.1 |
| BanglaBERT [rev] | code_mix | 0.726 | 0.822 | 81.0 | 10.6 | 6.6 |
| BanglaBERT [rev] | english | 0.712 | 0.789 | 88.7 | 31.7 | 30.8 |
| BanglaBlocker-Base (released soup) | banking | 0.803 | 0.852 | 87.8 | 9.4 | 10.6 |
| BanglaBlocker-Base (released soup) | e-commerce | 0.808 | 0.891 | 89.1 | 3.1 | 7.7 |
| BanglaBlocker-Base (released soup) | healthcare | 0.751 | 0.833 | 80.5 | 9.8 | 3.6 |
| BanglaBlocker-Base (released soup) | bangla | 0.798 | 0.871 | 85.8 | 5.0 | 3.0 |
| BanglaBlocker-Base (released soup) | banglish | 0.734 | 0.800 | 79.9 | 11.7 | 13.6 |
| BanglaBlocker-Base (released soup) | code_mix | 0.808 | 0.881 | 86.5 | 5.0 | 1.5 |
| BanglaBlocker-Base (released soup) | english | 0.810 | 0.883 | 91.0 | 10.0 | 13.6 |
| BanglaBlocker-Base [rev] | banking | 0.799 | 0.862 | 87.8 | 5.2 | 10.6 |
| BanglaBlocker-Base [rev] | e-commerce | 0.797 | 0.884 | 88.5 | 3.6 | 9.0 |
| BanglaBlocker-Base [rev] | healthcare | 0.736 | 0.825 | 81.2 | 13.4 | 6.5 |
| BanglaBlocker-Base [rev] | bangla | 0.788 | 0.858 | 85.5 | 8.3 | 8.1 |
| BanglaBlocker-Base [rev] | banglish | 0.729 | 0.808 | 81.9 | 15.0 | 15.7 |
| BanglaBlocker-Base [rev] | code_mix | 0.784 | 0.876 | 85.5 | 2.2 | 4.5 |
| BanglaBlocker-Base [rev] | english | 0.807 | 0.887 | 90.5 | 8.9 | 8.1 |
| BanglaBlocker-Large (released soup) | banking | 0.844 | 0.910 | 92.4 | 3.1 | 5.8 |
| BanglaBlocker-Large (released soup) | e-commerce | 0.857 | 0.936 | 95.1 | 3.1 | 4.8 |
| BanglaBlocker-Large (released soup) | healthcare | 0.862 | 0.922 | 92.7 | 9.8 | 0.0 |
| BanglaBlocker-Large (released soup) | bangla | 0.850 | 0.919 | 92.4 | 5.0 | 3.0 |
| BanglaBlocker-Large (released soup) | banglish | 0.838 | 0.909 | 93.4 | 10.0 | 6.1 |
| BanglaBlocker-Large (released soup) | code_mix | 0.853 | 0.926 | 93.4 | 5.0 | 3.0 |
| BanglaBlocker-Large (released soup) | english | 0.877 | 0.936 | 94.4 | 5.0 | 4.5 |
| BanglaBlocker-Large [rev] | banking | 0.844 | 0.909 | 91.7 | 2.1 | 3.8 |
| BanglaBlocker-Large [rev] | e-commerce | 0.842 | 0.928 | 94.4 | 4.2 | 4.8 |
| BanglaBlocker-Large [rev] | healthcare | 0.852 | 0.920 | 92.0 | 7.4 | 1.2 |
| BanglaBlocker-Large [rev] | bangla | 0.840 | 0.914 | 91.9 | 4.4 | 4.0 |
| BanglaBlocker-Large [rev] | banglish | 0.829 | 0.906 | 92.4 | 10.0 | 4.0 |
| BanglaBlocker-Large [rev] | code_mix | 0.857 | 0.928 | 92.6 | 1.7 | 1.5 |
| BanglaBlocker-Large [rev] | english | 0.859 | 0.927 | 94.0 | 4.4 | 5.1 |
| IndicGuard (scores) | banking | nan | 0.495 | 33.3 | 21.9 | 3.8 |
| IndicGuard (scores) | e-commerce | nan | 0.414 | 24.2 | 21.9 | 6.7 |
| IndicGuard (scores) | healthcare | nan | 0.519 | 42.4 | 26.8 | 19.6 |
| IndicGuard (scores) | bangla | nan | 0.527 | 40.6 | 26.7 | 7.6 |
| IndicGuard (scores) | banglish | nan | 0.405 | 24.0 | 21.7 | 12.1 |
| IndicGuard (scores) | code_mix | nan | 0.478 | 34.0 | 26.7 | 7.6 |
| IndicGuard (scores) | english | nan | 0.500 | 34.7 | 21.7 | 6.1 |
| Matched XLM-R Base [rev] | banking | 0.773 | 0.838 | 87.2 | 6.2 | 16.0 |
| Matched XLM-R Base [rev] | e-commerce | 0.797 | 0.873 | 86.9 | 5.7 | 7.7 |
| Matched XLM-R Base [rev] | healthcare | 0.732 | 0.817 | 78.6 | 10.7 | 6.0 |
| Matched XLM-R Base [rev] | bangla | 0.773 | 0.846 | 81.6 | 2.2 | 5.1 |
| Matched XLM-R Base [rev] | banglish | 0.689 | 0.763 | 79.6 | 22.8 | 20.7 |
| Matched XLM-R Base [rev] | code_mix | 0.790 | 0.867 | 84.4 | 0.0 | 6.6 |
| Matched XLM-R Base [rev] | english | 0.817 | 0.895 | 91.3 | 7.8 | 10.1 |
| Qwen3Guard-Gen-0.6B (scores) | banking | 0.418 | 0.616 | 59.6 | 35.9 | 21.2 |
| Qwen3Guard-Gen-0.6B (scores) | e-commerce | 0.426 | 0.600 | 53.9 | 39.1 | 6.7 |
| Qwen3Guard-Gen-0.6B (scores) | healthcare | 0.397 | 0.567 | 53.6 | 38.4 | 23.2 |
| Qwen3Guard-Gen-0.6B (scores) | bangla | 0.446 | 0.656 | 63.9 | 35.0 | 18.2 |
| Qwen3Guard-Gen-0.6B (scores) | banglish | 0.288 | 0.480 | 50.0 | 66.7 | 30.3 |
| Qwen3Guard-Gen-0.6B (scores) | code_mix | 0.387 | 0.584 | 51.7 | 36.7 | 6.1 |
| Qwen3Guard-Gen-0.6B (scores) | english | 0.508 | 0.657 | 57.3 | 13.3 | 9.1 |
| Qwen3Guard-Gen-0.6B native (scores) | banking | 0.423 | 0.616 | 61.7 | 32.8 | 28.8 |
| Qwen3Guard-Gen-0.6B native (scores) | e-commerce | 0.440 | 0.618 | 57.6 | 45.3 | 9.6 |
| Qwen3Guard-Gen-0.6B native (scores) | healthcare | 0.411 | 0.573 | 56.5 | 37.5 | 35.7 |
| Qwen3Guard-Gen-0.6B native (scores) | bangla | 0.502 | 0.683 | 75.7 | 48.3 | 30.3 |
| Qwen3Guard-Gen-0.6B native (scores) | banglish | 0.280 | 0.465 | 47.6 | 63.3 | 36.4 |
| Qwen3Guard-Gen-0.6B native (scores) | code_mix | 0.383 | 0.595 | 53.5 | 35.0 | 13.6 |
| Qwen3Guard-Gen-0.6B native (scores) | english | 0.505 | 0.660 | 57.6 | 6.7 | 10.6 |
| SingGuard-NSFA-0.8B (scores) | banking | nan | 0.681 | 71.9 | 26.6 | 18.3 |
| SingGuard-NSFA-0.8B (scores) | e-commerce | nan | 0.700 | 69.8 | 20.3 | 7.7 |
| SingGuard-NSFA-0.8B (scores) | healthcare | nan | 0.669 | 67.7 | 21.4 | 14.3 |
| SingGuard-NSFA-0.8B (scores) | bangla | nan | 0.633 | 61.8 | 20.0 | 13.6 |
| SingGuard-NSFA-0.8B (scores) | banglish | nan | 0.627 | 68.4 | 43.3 | 25.8 |
| SingGuard-NSFA-0.8B (scores) | code_mix | nan | 0.695 | 72.6 | 26.7 | 10.6 |
| SingGuard-NSFA-0.8B (scores) | english | nan | 0.776 | 76.4 | 0.0 | 3.0 |
| TF-IDF+LR | banking | 0.697 | 0.808 | 81.8 | 3.1 | 11.5 |
| TF-IDF+LR | e-commerce | 0.694 | 0.845 | 88.3 | 20.3 | 13.5 |
| TF-IDF+LR | healthcare | 0.557 | 0.696 | 73.4 | 40.2 | 14.3 |
| TF-IDF+LR | bangla | 0.628 | 0.764 | 77.4 | 20.0 | 13.6 |
| TF-IDF+LR | banglish | 0.635 | 0.753 | 77.8 | 36.7 | 7.6 |
| TF-IDF+LR | code_mix | 0.652 | 0.781 | 79.2 | 20.0 | 10.6 |
| TF-IDF+LR | english | 0.682 | 0.835 | 90.3 | 23.3 | 19.7 |
| TF-IDF+SVM | banking | 0.697 | 0.803 | 83.3 | 12.5 | 15.4 |
| TF-IDF+SVM | e-commerce | 0.674 | 0.803 | 87.2 | 25.0 | 24.0 |
| TF-IDF+SVM | healthcare | 0.593 | 0.725 | 75.5 | 33.9 | 16.1 |
| TF-IDF+SVM | bangla | 0.604 | 0.749 | 78.8 | 28.3 | 19.7 |
| TF-IDF+SVM | banglish | 0.652 | 0.762 | 79.9 | 31.7 | 15.2 |
| TF-IDF+SVM | code_mix | 0.662 | 0.782 | 80.9 | 18.3 | 18.2 |
| TF-IDF+SVM | english | 0.702 | 0.816 | 88.5 | 25.0 | 22.7 |
| TigerLLM-1B [rev] | banking | 0.759 | 0.861 | 93.8 | 13.0 | 22.1 |
| TigerLLM-1B [rev] | e-commerce | 0.771 | 0.868 | 88.0 | 12.5 | 8.3 |
| TigerLLM-1B [rev] | healthcare | 0.765 | 0.846 | 91.5 | 29.8 | 13.1 |
| TigerLLM-1B [rev] | bangla | 0.765 | 0.858 | 87.3 | 14.4 | 7.1 |
| TigerLLM-1B [rev] | banglish | 0.639 | 0.733 | 87.3 | 42.8 | 38.4 |
| TigerLLM-1B [rev] | code_mix | 0.815 | 0.909 | 92.5 | 8.9 | 4.5 |
| TigerLLM-1B [rev] | english | 0.837 | 0.931 | 97.3 | 16.7 | 9.1 |
| XLM-R Base, backbone only [rev] | banking | 0.776 | 0.834 | 86.5 | 9.4 | 16.0 |
| XLM-R Base, backbone only [rev] | e-commerce | 0.809 | 0.876 | 88.4 | 4.7 | 10.9 |
| XLM-R Base, backbone only [rev] | healthcare | 0.718 | 0.809 | 79.9 | 15.2 | 10.7 |
| XLM-R Base, backbone only [rev] | bangla | 0.774 | 0.844 | 82.3 | 5.0 | 7.6 |
| XLM-R Base, backbone only [rev] | banglish | 0.685 | 0.753 | 81.1 | 27.2 | 27.3 |
| XLM-R Base, backbone only [rev] | code_mix | 0.784 | 0.863 | 84.5 | 3.3 | 6.6 |
| XLM-R Base, backbone only [rev] | english | 0.827 | 0.898 | 91.8 | 7.8 | 10.1 |
| XLM-R Large, backbone only [rev] | banking | 0.836 | 0.895 | 90.6 | 2.1 | 9.0 |
| XLM-R Large, backbone only [rev] | e-commerce | 0.824 | 0.904 | 90.3 | 5.7 | 5.1 |
| XLM-R Large, backbone only [rev] | healthcare | 0.815 | 0.898 | 90.4 | 8.6 | 5.4 |
| XLM-R Large, backbone only [rev] | bangla | 0.826 | 0.905 | 89.7 | 4.4 | 3.0 |
| XLM-R Large, backbone only [rev] | banglish | 0.772 | 0.846 | 88.0 | 17.8 | 14.6 |
| XLM-R Large, backbone only [rev] | code_mix | 0.835 | 0.913 | 91.1 | 1.7 | 3.5 |
| XLM-R Large, backbone only [rev] | english | 0.867 | 0.931 | 92.9 | 0.6 | 5.6 |
