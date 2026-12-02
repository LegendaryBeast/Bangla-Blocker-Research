# Results by writer on the independent test set (c30)

Scenarios per writer and domain:

| writer   |   banking |   e-commerce |   healthcare |   All |
|:---------|----------:|-------------:|-------------:|------:|
| W1       |        61 |           44 |           63 |   168 |
| W2       |        41 |           59 |           43 |   143 |
| W3       |        48 |           47 |           44 |   139 |
| All      |       150 |          150 |          150 |   450 |

Decisions per writer:

| writer   |   ALLOW |   BLOCK |   REVIEW |   All |
|:---------|--------:|--------:|---------:|------:|
| W1       |      45 |      65 |       58 |   168 |
| W2       |      43 |      68 |       32 |   143 |
| W3       |      38 |      65 |       36 |   139 |
| All      |     126 |     198 |      126 |   450 |

Intent per writer:

| writer   |   B0 |   S1 |   S2 |   S3 |   S4 |   S5 |   S6 |   All |
|:---------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|------:|
| W1       |   65 |   10 |   16 |   14 |   21 |   22 |   20 |   168 |
| W2       |   50 |   15 |   14 |   15 |   13 |   19 |   17 |   143 |
| W3       |   47 |   12 |    9 |   16 |   11 |   21 |   23 |   139 |
| All      |  162 |   37 |   39 |   45 |   45 |   62 |   60 |   450 |

## Scores by writer and by domain

Three-class Macro-F1 for trained systems, detection Macro-F1 for guardrails; 95% family-clustered intervals.

| System | Source | W1 | W2 | W3 | writer range | best − worst writer [CI], p | Banking | Healthcare | E-commerce | domain range |
|---|---|---|---|---|---|---|---|---|---|---|
| TF–IDF + LR | [V] | 0.633 [0.576, 0.685] | 0.665 [0.605, 0.723] | 0.648 [0.578, 0.712] | 3.2 | W2−W1: +3.2 [-4.8, +11.4], p=0.466 | 0.697 | 0.557 | 0.694 | 14.0 |
| TF–IDF + linear SVM | [V] | 0.642 [0.585, 0.695] | 0.646 [0.584, 0.704] | 0.672 [0.607, 0.732] | 3.0 | W3−W1: +3.0 [-5.3, +11.2], p=0.494 | 0.697 | 0.593 | 0.674 | 10.4 |
| BanglaBERT | [V] | 0.702 [0.650, 0.750] | 0.757 [0.702, 0.808] | 0.779 [0.722, 0.828] | 7.7 | W3−W1: +7.7 [+0.3, +14.8], p=0.039 | 0.756 | 0.701 | 0.775 | 7.4 |
| TigerLLM-1B + LoRA | [V] | 0.723 [0.681, 0.762] | 0.806 [0.761, 0.847] | 0.776 [0.721, 0.822] | 8.3 | W2−W1: +8.3 [+2.2, +14.4], p=0.010 | 0.759 | 0.765 | 0.771 | 1.2 |
| XLM-R Base, backbone only | [V] | 0.708 [0.652, 0.759] | 0.783 [0.725, 0.835] | 0.823 [0.773, 0.865] | 11.6 | W3−W1: +11.6 [+4.4, +18.6], p=0.004 | 0.776 | 0.718 | 0.809 | 9.1 |
| Matched XLM-R Base | [V] | 0.715 [0.662, 0.765] | 0.786 [0.731, 0.837] | 0.811 [0.758, 0.857] | 9.6 | W3−W1: +9.6 [+2.5, +16.5], p=0.008 | 0.773 | 0.732 | 0.797 | 6.5 |
| BanglaBlocker-Base | [V] | 0.729 [0.672, 0.783] | 0.829 [0.774, 0.879] | 0.786 [0.728, 0.838] | 9.9 | W2−W1: +9.9 [+2.3, +17.6], p=0.011 | 0.799 | 0.736 | 0.797 | 6.4 |
| BanglaBlocker-Base, released | [R] | 0.747 [0.691, 0.799] | 0.822 [0.764, 0.876] | 0.801 [0.741, 0.854] | 7.5 | W2−W1: +7.5 [-0.4, +15.1], p=0.064 | 0.803 | 0.751 | 0.808 | 5.7 |
| XLM-R Large, backbone only | [V] | 0.794 [0.744, 0.837] | 0.841 [0.787, 0.888] | 0.843 [0.790, 0.891] | 5.0 | W3−W1: +5.0 [-1.7, +11.6], p=0.152 | 0.836 | 0.815 | 0.824 | 2.1 |
| BanglaBlocker-Large | [V] | 0.802 [0.748, 0.849] | 0.869 [0.817, 0.915] | 0.877 [0.829, 0.919] | 7.5 | W3−W1: +7.5 [+0.8, +14.3], p=0.031 | 0.844 | 0.852 | 0.842 | 1.0 |
| BanglaBlocker-Large, released | [R] | 0.811 [0.756, 0.861] | 0.879 [0.824, 0.926] | 0.883 [0.830, 0.929] | 7.1 | W3−W1: +7.1 [+0.1, +14.3], p=0.047 | 0.844 | 0.862 | 0.857 | 1.8 |
| SingGuard-NSFA-0.8B | [V] | 0.673 [0.614, 0.729] | 0.690 [0.629, 0.747] | 0.687 [0.622, 0.747] | 1.7 | W2−W1: +1.7 [-6.7, +10.0], p=0.693 | 0.681 | 0.669 | 0.700 | 3.1 |
| Qwen3Guard-Gen-0.6B | [V] | 0.577 [0.515, 0.634] | 0.613 [0.553, 0.669] | 0.595 [0.530, 0.655] | 3.6 | W2−W1: +3.6 [-4.6, +12.0], p=0.407 | 0.616 | 0.567 | 0.600 | 4.9 |
| IndicGuard | [V] | 0.478 [0.412, 0.541] | 0.510 [0.439, 0.579] | 0.446 [0.376, 0.512] | 6.5 | W2−W3: +6.5 [-3.1, +16.6], p=0.193 | 0.495 | 0.519 | 0.414 | 10.5 |

Trained systems: writer range 3.0–11.6 points; domain range 1.0–14.0 points.
Hardest writer per system: W1 lowest for TF–IDF + LR, TF–IDF + linear SVM, BanglaBERT, TigerLLM-1B + LoRA, XLM-R Base, backbone only, Matched XLM-R Base, BanglaBlocker-Base, BanglaBlocker-Base, released, XLM-R Large, backbone only, BanglaBlocker-Large, BanglaBlocker-Large, released
Hardest writer per system: W2 lowest for 
Hardest writer per system: W3 lowest for 
Spearman rank correlation of trained systems between writers: W1–W2 0.98, W1–W3 0.83, W2–W3 0.81
W1: REVIEW share 34.5%, hard negatives 19
W2: REVIEW share 22.4%, hard negatives 18
W3: REVIEW share 25.9%, hard negatives 23
