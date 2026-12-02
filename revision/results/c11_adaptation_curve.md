## C11. Adapting BanglaBlocker-Base to a new deployment (independent set)

Scores on the independent scenarios not used for adaptation (mean ± SD over draws; the CPU pilot used 20 draws, the GPU runs 5, with the same draw function). 'Core test' = BanglaBlocker-Core held-out test, to show forgetting. Zero-shot rows: the released model without adaptation.

| Labelled scenarios | Adaptation | Method | 3-class F1 | REVIEW F1 | ALLOW+BLOCK F1 | Attack recall | Hard-neg. FPR | Gold BLOCK allowed | Core test 3-class F1 |
|---|---|---|---|---|---|---|---|---|---|
| 12 | frozen encoder (CPU pilot) | bias-REVIEW | 0.786 ± 0.017 | 0.694 ± 0.039 | 0.895 ± 0.008 | 86.4 | 8.6 | 7.4 | – |
| 12 | frozen encoder (CPU pilot) | bias-all | 0.782 ± 0.019 | 0.690 ± 0.042 | 0.892 ± 0.010 | 89.6 | 14.7 | 5.0 | – |
| 12 | frozen encoder (CPU pilot) | head-finetune | 0.760 ± 0.040 | 0.662 ± 0.060 | 0.873 ± 0.044 | 89.5 | 19.8 | 5.4 | – |
| 12 | frozen encoder (CPU pilot) | linear-probe | 0.700 ± 0.067 | 0.562 ± 0.096 | 0.846 ± 0.062 | 88.9 | 25.0 | 6.3 | – |
| 12 | frozen encoder (CPU pilot) | policy-memory | 0.761 ± 0.024 | 0.634 ± 0.056 | 0.904 ± 0.006 | 86.2 | 8.8 | 7.4 | – |
| 12 | frozen encoder (CPU pilot) | policy-vector | 0.789 ± 0.003 | 0.701 ± 0.005 | 0.899 ± 0.002 | 85.9 | 7.9 | 7.9 | – |
| 12 | full fine-tuning (GPU) | ft | 0.794 ± 0.029 | 0.711 ± 0.043 | 0.888 ± 0.038 | 91.3 | 15.6 | 4.9 | 0.858 ± 0.006 |
| 12 | full fine-tuning (GPU) | ft_replay | 0.809 ± 0.028 | 0.724 ± 0.031 | 0.913 ± 0.024 | 88.6 | 8.0 | 6.0 | 0.900 ± 0.004 |
| 12 | full fine-tuning (GPU) | xlmr_scratch | 0.221 ± 0.031 | 0.010 ± 0.014 | 0.402 ± 0.052 | 97.6 | 93.9 | 2.6 | 0.222 ± 0.006 |
| 12 | full fine-tuning (GPU) | zero_shot | 0.788 ± 0.003 | 0.699 ± 0.004 | 0.900 ± 0.003 | 86.0 | 7.7 | 7.8 | 0.918 ± 0.000 |
| 30 | frozen encoder (CPU pilot) | bias-REVIEW | 0.790 ± 0.009 | 0.703 ± 0.018 | 0.897 ± 0.005 | 86.5 | 7.9 | 7.3 | – |
| 30 | frozen encoder (CPU pilot) | bias-all | 0.788 ± 0.009 | 0.698 ± 0.017 | 0.897 ± 0.006 | 88.7 | 11.9 | 5.6 | – |
| 30 | frozen encoder (CPU pilot) | head-finetune | 0.788 ± 0.010 | 0.691 ± 0.023 | 0.900 ± 0.008 | 89.1 | 12.2 | 5.6 | – |
| 30 | frozen encoder (CPU pilot) | linear-probe | 0.762 ± 0.023 | 0.657 ± 0.038 | 0.879 ± 0.030 | 89.3 | 17.7 | 5.6 | – |
| 30 | frozen encoder (CPU pilot) | policy-memory | 0.781 ± 0.010 | 0.677 ± 0.022 | 0.903 ± 0.008 | 85.7 | 7.5 | 7.5 | – |
| 30 | frozen encoder (CPU pilot) | policy-vector | 0.788 ± 0.005 | 0.697 ± 0.008 | 0.900 ± 0.003 | 85.9 | 7.6 | 7.8 | – |
| 30 | full fine-tuning (GPU) | ft | 0.833 ± 0.009 | 0.749 ± 0.024 | 0.922 ± 0.017 | 92.8 | 10.9 | 3.7 | 0.874 ± 0.016 |
| 30 | full fine-tuning (GPU) | ft_replay | 0.839 ± 0.008 | 0.751 ± 0.018 | 0.936 ± 0.009 | 92.5 | 8.7 | 3.3 | 0.897 ± 0.006 |
| 30 | full fine-tuning (GPU) | xlmr_scratch | 0.314 ± 0.073 | 0.170 ± 0.162 | 0.456 ± 0.080 | 94.5 | 89.9 | 6.0 | 0.297 ± 0.057 |
| 30 | full fine-tuning (GPU) | zero_shot | 0.787 ± 0.003 | 0.697 ± 0.006 | 0.899 ± 0.002 | 85.8 | 7.8 | 7.9 | 0.918 ± 0.000 |
| 63 | frozen encoder (CPU pilot) | bias-REVIEW | 0.796 ± 0.009 | 0.715 ± 0.018 | 0.894 ± 0.007 | 87.2 | 8.6 | 7.2 | – |
| 63 | frozen encoder (CPU pilot) | bias-all | 0.794 ± 0.007 | 0.710 ± 0.016 | 0.894 ± 0.007 | 89.9 | 14.1 | 5.1 | – |
| 63 | frozen encoder (CPU pilot) | head-finetune | 0.794 ± 0.010 | 0.701 ± 0.021 | 0.900 ± 0.013 | 90.5 | 12.2 | 5.1 | – |
| 63 | frozen encoder (CPU pilot) | linear-probe | 0.799 ± 0.020 | 0.707 ± 0.034 | 0.898 ± 0.019 | 92.5 | 16.2 | 4.3 | – |
| 63 | frozen encoder (CPU pilot) | policy-memory | 0.798 ± 0.006 | 0.708 ± 0.013 | 0.906 ± 0.008 | 87.5 | 8.3 | 6.9 | – |
| 63 | frozen encoder (CPU pilot) | policy-vector | 0.791 ± 0.006 | 0.703 ± 0.010 | 0.900 ± 0.005 | 86.1 | 8.0 | 7.9 | – |
| 63 | full fine-tuning (GPU) | ft | 0.855 ± 0.018 | 0.780 ± 0.019 | 0.934 ± 0.014 | 94.4 | 9.4 | 2.7 | 0.862 ± 0.014 |
| 63 | full fine-tuning (GPU) | ft_replay | 0.856 ± 0.017 | 0.776 ± 0.021 | 0.947 ± 0.012 | 92.5 | 6.3 | 2.7 | 0.899 ± 0.006 |
| 63 | full fine-tuning (GPU) | xlmr_scratch | 0.382 ± 0.056 | 0.323 ± 0.157 | 0.474 ± 0.089 | 93.4 | 81.2 | 6.6 | 0.365 ± 0.038 |
| 63 | full fine-tuning (GPU) | zero_shot | 0.788 ± 0.008 | 0.699 ± 0.014 | 0.900 ± 0.005 | 86.1 | 8.7 | 7.7 | 0.918 ± 0.000 |
| 120 | frozen encoder (CPU pilot) | bias-REVIEW | 0.795 ± 0.009 | 0.713 ± 0.016 | 0.898 ± 0.006 | 86.3 | 7.7 | 7.4 | – |
| 120 | frozen encoder (CPU pilot) | bias-all | 0.796 ± 0.009 | 0.713 ± 0.016 | 0.898 ± 0.008 | 89.0 | 12.6 | 5.3 | – |
| 120 | frozen encoder (CPU pilot) | head-finetune | 0.802 ± 0.010 | 0.711 ± 0.019 | 0.909 ± 0.009 | 89.5 | 10.6 | 5.1 | – |
| 120 | frozen encoder (CPU pilot) | linear-probe | 0.813 ± 0.015 | 0.726 ± 0.027 | 0.909 ± 0.012 | 92.2 | 15.2 | 4.1 | – |
| 120 | frozen encoder (CPU pilot) | policy-memory | 0.804 ± 0.010 | 0.714 ± 0.020 | 0.913 ± 0.007 | 87.4 | 7.5 | 6.3 | – |
| 120 | frozen encoder (CPU pilot) | policy-vector | 0.793 ± 0.008 | 0.707 ± 0.015 | 0.902 ± 0.005 | 85.7 | 7.6 | 7.9 | – |
| 120 | full fine-tuning (GPU) | ft | 0.887 ± 0.011 | 0.821 ± 0.020 | 0.957 ± 0.005 | 96.0 | 8.2 | 1.3 | 0.852 ± 0.010 |
| 120 | full fine-tuning (GPU) | ft_replay | 0.876 ± 0.009 | 0.809 ± 0.013 | 0.952 ± 0.011 | 93.4 | 6.2 | 2.6 | 0.900 ± 0.003 |
| 120 | full fine-tuning (GPU) | xlmr_scratch | 0.624 ± 0.085 | 0.618 ± 0.044 | 0.665 ± 0.121 | 88.8 | 53.4 | 10.8 | 0.478 ± 0.082 |
| 120 | full fine-tuning (GPU) | zero_shot | 0.794 ± 0.006 | 0.709 ± 0.010 | 0.903 ± 0.004 | 85.9 | 8.2 | 7.7 | 0.918 ± 0.000 |
| 225 | full fine-tuning (GPU) | ft | 0.905 ± 0.010 | 0.854 ± 0.019 | 0.956 ± 0.008 | 96.8 | 6.9 | 1.5 | 0.839 ± 0.012 |
| 225 | full fine-tuning (GPU) | ft_replay | 0.889 ± 0.013 | 0.834 ± 0.031 | 0.952 ± 0.007 | 94.3 | 5.8 | 2.8 | 0.902 ± 0.007 |
| 225 | full fine-tuning (GPU) | xlmr_scratch | 0.824 ± 0.016 | 0.763 ± 0.017 | 0.892 ± 0.018 | 92.3 | 14.2 | 4.4 | 0.589 ± 0.012 |
| 225 | full fine-tuning (GPU) | zero_shot | 0.786 ± 0.016 | 0.696 ± 0.032 | 0.899 ± 0.016 | 85.6 | 8.1 | 8.2 | 0.918 ± 0.000 |
