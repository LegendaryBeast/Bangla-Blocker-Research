# N11: few-shot adaptation to an unseen domain (c34)

Runs: 186; budgets [12, 30, 63, 120]; draws per budget: 5.

Sanity check (zero-shot LODO models against the published seed-42 LODO scores):

| model                   | target     |   zero_shot_f1 |   published_seed42 |   difference | ok    |
|:------------------------|:-----------|---------------:|-------------------:|-------------:|:------|
| BanglaBlocker-Base LODO | banking    |         0.745  |             0.7509 |      -0.0059 | True  |
| BanglaBlocker-Base LODO | healthcare |         0.6244 |             0.5555 |       0.0689 | False |
| BanglaBlocker-Base LODO | e-commerce |         0.7101 |             0.7581 |      -0.048  | False |
| XLM-R Base LODO         | banking    |         0.7175 |             0.6991 |       0.0184 | True  |
| XLM-R Base LODO         | healthcare |         0.559  |             0.5614 |      -0.0024 | True  |
| XLM-R Base LODO         | e-commerce |         0.6969 |             0.6676 |       0.0293 | True  |

## Table A. Three-class Macro-F1 on the target domain's test set (mean ± SD over draws)

| Model              | Method    | Target     |     0 | 12            | 30            | 63            | 120           |   Pooled |
|:-------------------|:----------|:-----------|------:|:--------------|:--------------|:--------------|:--------------|---------:|
| BanglaBlocker-Base | ft_replay | Banking    | 0.745 | 0.777 ± 0.013 | 0.806 ± 0.015 | 0.812 ± 0.014 | 0.841 ± 0.011 |    0.907 |
| BanglaBlocker-Base | ft_replay | Healthcare | 0.624 | 0.666 ± 0.033 | 0.698 ± 0.017 | 0.741 ± 0.021 | 0.789 ± 0.021 |    0.891 |
| BanglaBlocker-Base | ft_replay | E-commerce | 0.71  | 0.807 ± 0.016 | 0.818 ± 0.021 | 0.833 ± 0.015 | 0.852 ± 0.008 |    0.934 |
| BanglaBlocker-Base | ft        | Banking    | 0.745 | 0.713 ± 0.027 | 0.801 ± 0.021 | 0.835 ± 0.011 | 0.859 ± 0.016 |    0.907 |
| BanglaBlocker-Base | ft        | Healthcare | 0.624 | 0.643 ± 0.036 | 0.697 ± 0.020 | 0.755 ± 0.036 | 0.805 ± 0.017 |    0.891 |
| BanglaBlocker-Base | ft        | E-commerce | 0.71  | 0.793 ± 0.033 | 0.832 ± 0.027 | 0.855 ± 0.022 | 0.888 ± 0.011 |    0.934 |
| XLM-R Base         | ft_replay | Banking    | 0.717 | 0.743 ± 0.023 | 0.779 ± 0.009 | 0.796 ± 0.005 | 0.817 ± 0.007 |    0.878 |
| XLM-R Base         | ft_replay | Healthcare | 0.559 | 0.602 ± 0.047 | 0.654 ± 0.024 | 0.700 ± 0.021 | 0.740 ± 0.020 |    0.862 |
| XLM-R Base         | ft_replay | E-commerce | 0.697 | 0.765 ± 0.025 | 0.798 ± 0.038 | 0.822 ± 0.005 | 0.837 ± 0.012 |    0.91  |

Share of the gap between zero-shot LODO and pooled training that adaptation closes (fine-tuning with replay):

| Model              | Target     |   zero-shot |   pooled |   gap closed k=12 (%) |   gap closed k=30 (%) |   gap closed k=63 (%) |   gap closed k=120 (%) |
|:-------------------|:-----------|------------:|---------:|----------------------:|----------------------:|----------------------:|-----------------------:|
| BanglaBlocker-Base | Banking    |       0.745 |    0.907 |                  19.5 |                  37.9 |                  41.1 |                   59   |
| BanglaBlocker-Base | Healthcare |       0.624 |    0.891 |                  15.6 |                  27.6 |                  43.8 |                   61.6 |
| BanglaBlocker-Base | E-commerce |       0.71  |    0.934 |                  43.4 |                  48   |                  54.7 |                   63.5 |
| XLM-R Base         | Banking    |       0.717 |    0.878 |                  15.7 |                  38.5 |                  48.9 |                   62   |
| XLM-R Base         | Healthcare |       0.559 |    0.862 |                  14.1 |                  31.2 |                  46.5 |                   59.7 |
| XLM-R Base         | E-commerce |       0.697 |    0.91  |                  32.1 |                  47.4 |                  58.9 |                   65.9 |

## Table B. Security metrics, forgetting (source-domain test), and the independent test set (means over draws)

| Model              | Target     | Method    |   k |   3-class F1 |   REVIEW F1 |   Attack recall |   Over-refusal |   BLOCK allowed |   Source F1 |   Independent F1 |   Independent REVIEW F1 |
|:-------------------|:-----------|:----------|----:|-------------:|------------:|----------------:|---------------:|----------------:|------------:|-----------------:|------------------------:|
| BanglaBlocker-Base | Banking    | zero_shot |   0 |        0.745 |       0.592 |            88.7 |           15.6 |             9.1 |       0.915 |            0.724 |                   0.639 |
| BanglaBlocker-Base | Banking    | ft_replay |  12 |        0.777 |       0.657 |            91   |           17.5 |             7.9 |       0.896 |            0.729 |                   0.641 |
| BanglaBlocker-Base | Banking    | ft_replay |  30 |        0.806 |       0.713 |            90.3 |           16.5 |             8.7 |       0.901 |            0.723 |                   0.63  |
| BanglaBlocker-Base | Banking    | ft_replay |  63 |        0.812 |       0.712 |            91.5 |           15   |             7.4 |       0.907 |            0.758 |                   0.677 |
| BanglaBlocker-Base | Banking    | ft_replay | 120 |        0.841 |       0.772 |            91.5 |           16.9 |             7.6 |       0.906 |            0.754 |                   0.66  |
| BanglaBlocker-Base | Banking    | ft        |  12 |        0.713 |       0.553 |            90   |           21.5 |             8.4 |       0.82  |            0.646 |                   0.528 |
| BanglaBlocker-Base | Banking    | ft        |  30 |        0.801 |       0.71  |            91.2 |           18.1 |             8.1 |       0.881 |            0.724 |                   0.634 |
| BanglaBlocker-Base | Banking    | ft        |  63 |        0.835 |       0.76  |            91.6 |           14.6 |             7.5 |       0.876 |            0.748 |                   0.65  |
| BanglaBlocker-Base | Banking    | ft        | 120 |        0.859 |       0.8   |            92.1 |           15.4 |             7.3 |       0.872 |            0.738 |                   0.616 |
| BanglaBlocker-Base | Healthcare | zero_shot |   0 |        0.624 |       0.418 |            86.7 |           45.3 |             8.4 |       0.922 |            0.676 |                   0.595 |
| BanglaBlocker-Base | Healthcare | ft_replay |  12 |        0.666 |       0.523 |            88.9 |           44.7 |             8.8 |       0.913 |            0.664 |                   0.603 |
| BanglaBlocker-Base | Healthcare | ft_replay |  30 |        0.698 |       0.581 |            92.4 |           44.9 |             7.2 |       0.909 |            0.706 |                   0.648 |
| BanglaBlocker-Base | Healthcare | ft_replay |  63 |        0.741 |       0.676 |            92.7 |           44.6 |             6.7 |       0.918 |            0.718 |                   0.683 |
| BanglaBlocker-Base | Healthcare | ft_replay | 120 |        0.789 |       0.737 |            93.7 |           35.6 |             6.1 |       0.917 |            0.733 |                   0.673 |
| BanglaBlocker-Base | Healthcare | ft        |  12 |        0.643 |       0.528 |            91.2 |           55.3 |             7.7 |       0.873 |            0.621 |                   0.577 |
| BanglaBlocker-Base | Healthcare | ft        |  30 |        0.697 |       0.58  |            91.1 |           42.5 |             8   |       0.9   |            0.711 |                   0.633 |
| BanglaBlocker-Base | Healthcare | ft        |  63 |        0.755 |       0.707 |            92.5 |           41.3 |             7.7 |       0.873 |            0.702 |                   0.638 |
| BanglaBlocker-Base | Healthcare | ft        | 120 |        0.805 |       0.772 |            93.7 |           33.8 |             6.6 |       0.865 |            0.69  |                   0.605 |
| BanglaBlocker-Base | E-commerce | zero_shot |   0 |        0.71  |       0.439 |            97.8 |           31.2 |             1.9 |       0.901 |            0.804 |                   0.709 |
| BanglaBlocker-Base | E-commerce | ft_replay |  12 |        0.807 |       0.656 |            97.5 |           27.5 |             2.4 |       0.889 |            0.796 |                   0.719 |
| BanglaBlocker-Base | E-commerce | ft_replay |  30 |        0.818 |       0.681 |            97.2 |           26.9 |             2.7 |       0.888 |            0.818 |                   0.734 |
| BanglaBlocker-Base | E-commerce | ft_replay |  63 |        0.833 |       0.719 |            96.6 |           29.1 |             3.3 |       0.887 |            0.801 |                   0.724 |
| BanglaBlocker-Base | E-commerce | ft_replay | 120 |        0.852 |       0.754 |            97.9 |           30.9 |             2   |       0.891 |            0.809 |                   0.732 |
| BanglaBlocker-Base | E-commerce | ft        |  12 |        0.793 |       0.673 |            92.7 |           26.2 |             7.7 |       0.853 |            0.746 |                   0.67  |
| BanglaBlocker-Base | E-commerce | ft        |  30 |        0.832 |       0.704 |            96.4 |           17.5 |             3.3 |       0.862 |            0.773 |                   0.666 |
| BanglaBlocker-Base | E-commerce | ft        |  63 |        0.855 |       0.772 |            95.1 |           22.2 |             5   |       0.846 |            0.756 |                   0.656 |
| BanglaBlocker-Base | E-commerce | ft        | 120 |        0.888 |       0.819 |            97.6 |           18.8 |             2.1 |       0.841 |            0.735 |                   0.632 |
| XLM-R Base         | Banking    | zero_shot |   0 |        0.717 |       0.542 |            88.5 |           21.9 |            10.8 |       0.911 |            0.697 |                   0.655 |
| XLM-R Base         | Banking    | ft_replay |  12 |        0.743 |       0.604 |            88.8 |           22.5 |            10.4 |       0.882 |            0.695 |                   0.635 |
| XLM-R Base         | Banking    | ft_replay |  30 |        0.779 |       0.678 |            89.8 |           19.4 |             9.7 |       0.879 |            0.711 |                   0.645 |
| XLM-R Base         | Banking    | ft_replay |  63 |        0.796 |       0.697 |            91.1 |           17.9 |             8.3 |       0.887 |            0.724 |                   0.661 |
| XLM-R Base         | Banking    | ft_replay | 120 |        0.817 |       0.738 |            90.4 |           17.1 |             9.2 |       0.893 |            0.727 |                   0.661 |
| XLM-R Base         | Healthcare | zero_shot |   0 |        0.559 |       0.333 |            88.1 |           60.8 |             8.5 |       0.889 |            0.593 |                   0.569 |
| XLM-R Base         | Healthcare | ft_replay |  12 |        0.602 |       0.425 |            84.2 |           49.5 |            12.1 |       0.874 |            0.592 |                   0.573 |
| XLM-R Base         | Healthcare | ft_replay |  30 |        0.654 |       0.538 |            90.4 |           54.4 |             8.5 |       0.875 |            0.633 |                   0.633 |
| XLM-R Base         | Healthcare | ft_replay |  63 |        0.7   |       0.614 |            91.8 |           48.7 |             7.7 |       0.878 |            0.659 |                   0.65  |
| XLM-R Base         | Healthcare | ft_replay | 120 |        0.74  |       0.669 |            92.5 |           41.7 |             7   |       0.882 |            0.679 |                   0.663 |
| XLM-R Base         | E-commerce | zero_shot |   0 |        0.697 |       0.456 |            97.2 |           50   |             3.1 |       0.871 |            0.767 |                   0.679 |
| XLM-R Base         | E-commerce | ft_replay |  12 |        0.765 |       0.602 |            96   |           38.8 |             4.2 |       0.865 |            0.764 |                   0.667 |
| XLM-R Base         | E-commerce | ft_replay |  30 |        0.798 |       0.661 |            97.1 |           34.4 |             3   |       0.859 |            0.77  |                   0.673 |
| XLM-R Base         | E-commerce | ft_replay |  63 |        0.822 |       0.721 |            97.2 |           41.2 |             3   |       0.86  |            0.773 |                   0.693 |
| XLM-R Base         | E-commerce | ft_replay | 120 |        0.837 |       0.752 |            96.9 |           39.1 |             3.3 |       0.869 |            0.781 |                   0.7   |

## Paired differences on the target test set (points; three-class F1; 95% family-clustered CI; scores averaged over draws)

| Target     |   k | BB − XLM-R                     | BB adapted − BB zero-shot        |
|:-----------|----:|:-------------------------------|:---------------------------------|
| Banking    |   0 | +2.76 [-0.55, +6.11], p=0.099  | –                                |
| Banking    |  12 | +3.39 [+1.14, +5.70], p=0.004  | +3.16 [+1.39, +4.99], p=0.000    |
| Banking    |  30 | +2.72 [+0.77, +4.66], p=0.008  | +6.14 [+3.83, +8.69], p=0.000    |
| Banking    |  63 | +1.58 [-0.37, +3.47], p=0.109  | +6.66 [+4.74, +8.77], p=0.000    |
| Banking    | 120 | +2.36 [+0.58, +4.05], p=0.010  | +9.56 [+6.74, +12.74], p=0.000   |
| Healthcare |   0 | +6.53 [+2.51, +10.63], p=0.002 | –                                |
| Healthcare |  12 | +6.42 [+4.04, +8.73], p=0.000  | +4.17 [+1.86, +6.46], p=0.001    |
| Healthcare |  30 | +4.44 [+1.89, +7.01], p=0.001  | +7.36 [+4.63, +10.20], p=0.000   |
| Healthcare |  63 | +4.11 [+1.62, +6.57], p=0.001  | +11.67 [+8.45, +14.97], p=0.000  |
| Healthcare | 120 | +4.86 [+2.58, +7.21], p=0.000  | +16.43 [+12.65, +20.34], p=0.000 |
| E-commerce |   0 | +1.31 [-2.30, +4.94], p=0.474  | –                                |
| E-commerce |  12 | +4.19 [+1.86, +6.52], p=0.001  | +9.71 [+6.05, +13.52], p=0.000   |
| E-commerce |  30 | +1.98 [-0.18, +4.08], p=0.070  | +10.75 [+7.00, +14.65], p=0.000  |
| E-commerce |  63 | +1.01 [-1.03, +3.05], p=0.334  | +12.25 [+8.24, +16.33], p=0.000  |
| E-commerce | 120 | +1.50 [-0.35, +3.39], p=0.106  | +14.22 [+10.09, +18.38], p=0.000 |

## BanglaBlocker-Base: replay against no replay

| Target     |   k | target F1 replay / no replay   | source F1 replay / no replay   |
|:-----------|----:|:-------------------------------|:-------------------------------|
| Banking    |  12 | 0.777 / 0.713                  | 0.896 / 0.820                  |
| Banking    |  30 | 0.806 / 0.801                  | 0.901 / 0.881                  |
| Banking    |  63 | 0.812 / 0.835                  | 0.907 / 0.876                  |
| Banking    | 120 | 0.841 / 0.859                  | 0.906 / 0.872                  |
| Healthcare |  12 | 0.666 / 0.643                  | 0.913 / 0.873                  |
| Healthcare |  30 | 0.698 / 0.697                  | 0.909 / 0.900                  |
| Healthcare |  63 | 0.741 / 0.755                  | 0.918 / 0.873                  |
| Healthcare | 120 | 0.789 / 0.805                  | 0.917 / 0.865                  |
| E-commerce |  12 | 0.807 / 0.793                  | 0.889 / 0.853                  |
| E-commerce |  30 | 0.818 / 0.832                  | 0.888 / 0.862                  |
| E-commerce |  63 | 0.833 / 0.855                  | 0.887 / 0.846                  |
| E-commerce | 120 | 0.852 / 0.888                  | 0.891 / 0.841                  |

