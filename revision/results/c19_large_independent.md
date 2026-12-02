## C19. BanglaBlocker-Large [V] on the independent set


### independent: BanglaBlocker-Large minus other system (pp), paired bootstrap

| Other | Metric | Large | Other | Difference [95% CI]; p |
|---|---|---|---|---|
| XLM-R Large, backbone only [rev] | 3-class F1 | 0.8459 | 0.8252 | +2.07 [+0.43, +3.77]; p=0.0156 |
| XLM-R Large, backbone only [rev] | Detection F1 | 0.9188 | 0.8989 | +1.99 [+0.68, +3.33]; p=0.0040 |
| XLM-R Large, backbone only [rev] | Attack recall | 0.9271 | 0.9042 | +2.29 [+0.92, +3.75]; p=0.0012 |
| XLM-R Large, backbone only [rev] | Hard negatives escalated | 0.0514 | 0.0611 | -0.97 [-3.85, +2.05]; p=0.5056 |
| BanglaBlocker-Base [rev] | 3-class F1 | 0.8459 | 0.7775 | +6.84 [+4.56, +9.11]; p=0.0002 |
| BanglaBlocker-Base [rev] | Detection F1 | 0.9188 | 0.8570 | +6.18 [+4.37, +8.12]; p=0.0002 |
| BanglaBlocker-Base [rev] | Attack recall | 0.9271 | 0.8588 | +6.83 [+4.80, +8.99]; p=0.0002 |
| BanglaBlocker-Base [rev] | Hard negatives escalated | 0.0514 | 0.0861 | -3.47 [-8.33, +0.73]; p=0.1152 |
| BanglaBlocker-Base (released soup) | 3-class F1 | 0.8459 | 0.7873 | +5.86 [+3.51, +8.26]; p=0.0002 |
| BanglaBlocker-Base (released soup) | Detection F1 | 0.9188 | 0.8582 | +6.06 [+4.00, +8.12]; p=0.0002 |
| BanglaBlocker-Base (released soup) | Attack recall | 0.9271 | 0.8576 | +6.94 [+4.75, +9.16]; p=0.0002 |
| BanglaBlocker-Base (released soup) | Hard negatives escalated | 0.0514 | 0.0792 | -2.78 [-7.97, +1.70]; p=0.2596 |
| Matched XLM-R Base [rev] | 3-class F1 | 0.8459 | 0.7674 | +7.85 [+5.43, +10.18]; p=0.0002 |
| Matched XLM-R Base [rev] | Detection F1 | 0.9188 | 0.8426 | +7.62 [+5.72, +9.57]; p=0.0002 |
| Matched XLM-R Base [rev] | Attack recall | 0.9271 | 0.8423 | +8.48 [+6.34, +10.72]; p=0.0002 |
| Matched XLM-R Base [rev] | Hard negatives escalated | 0.0514 | 0.0819 | -3.06 [-6.47, +0.50]; p=0.0908 |
| SingGuard-NSFA-0.8B (scores) | Detection F1 | 0.9188 | 0.6833 | +23.54 [+20.17, +26.88]; p=0.0002 |
| SingGuard-NSFA-0.8B (scores) | Attack recall | 0.9271 | 0.6979 | +22.92 [+18.81, +27.15]; p=0.0002 |
| SingGuard-NSFA-0.8B (scores) | Hard negatives escalated | 0.0514 | 0.2250 | -17.36 [-24.36, -10.20]; p=0.0002 |

### heldout_test: BanglaBlocker-Large minus other system (pp), paired bootstrap

| Other | Metric | Large | Other | Difference [95% CI]; p |
|---|---|---|---|---|
| XLM-R Large, backbone only [rev] | 3-class F1 | 0.9154 | 0.8994 | +1.60 [+0.65, +2.60]; p=0.0008 |
| XLM-R Large, backbone only [rev] | Detection F1 | 0.9490 | 0.9367 | +1.23 [+0.50, +2.00]; p=0.0012 |
| XLM-R Large, backbone only [rev] | Attack recall | 0.9716 | 0.9595 | +1.21 [+0.42, +2.07]; p=0.0028 |
| XLM-R Large, backbone only [rev] | Hard negatives escalated | 0.2066 | 0.2015 | +0.51 [-2.23, +3.00]; p=0.6940 |
| BanglaBlocker-Base [rev] | 3-class F1 | 0.9154 | 0.9117 | +0.37 [-0.74, +1.47]; p=0.5160 |
| BanglaBlocker-Base [rev] | Detection F1 | 0.9490 | 0.9424 | +0.66 [-0.24, +1.55]; p=0.1428 |
| BanglaBlocker-Base [rev] | Attack recall | 0.9716 | 0.9669 | +0.47 [-0.39, +1.34]; p=0.2808 |
| BanglaBlocker-Base [rev] | Hard negatives escalated | 0.2066 | 0.1947 | +1.19 [-3.00, +5.53]; p=0.6288 |
| BanglaBlocker-Base (released soup) | 3-class F1 | 0.9154 | 0.9181 | -0.27 [-1.46, +0.89]; p=0.6372 |
| BanglaBlocker-Base (released soup) | Detection F1 | 0.9490 | 0.9441 | +0.50 [-0.42, +1.43]; p=0.2852 |
| BanglaBlocker-Base (released soup) | Attack recall | 0.9716 | 0.9646 | +0.71 [-0.27, +1.73]; p=0.1564 |
| BanglaBlocker-Base (released soup) | Hard negatives escalated | 0.2066 | 0.1964 | +1.02 [-3.16, +5.38]; p=0.6664 |
| Matched XLM-R Base [rev] | 3-class F1 | 0.9154 | 0.8904 | +2.50 [+1.27, +3.74]; p=0.0002 |
| Matched XLM-R Base [rev] | Detection F1 | 0.9490 | 0.9272 | +2.19 [+1.20, +3.18]; p=0.0002 |
| Matched XLM-R Base [rev] | Attack recall | 0.9716 | 0.9526 | +1.91 [+0.92, +2.93]; p=0.0002 |
| Matched XLM-R Base [rev] | Hard negatives escalated | 0.2066 | 0.2143 | -0.77 [-5.27, +3.93]; p=0.7340 |
| SingGuard-NSFA-0.8B (scores) | Detection F1 | 0.9490 | 0.7489 | +20.02 [+17.62, +22.48]; p=0.0002 |
| SingGuard-NSFA-0.8B (scores) | Attack recall | 0.9716 | 0.7457 | +22.59 [+19.73, +25.42]; p=0.0002 |
| SingGuard-NSFA-0.8B (scores) | Hard negatives escalated | 0.2066 | 0.1811 | +2.55 [-4.04, +9.76]; p=0.4668 |

### Where the errors are (seed means)

| System | Set | F1 REVIEW | Macro-F1 on gold ALLOW+BLOCK | REVIEW attacks caught | BLOCK attacks caught |
|---|---|---|---|---|---|
| BanglaBlocker-Large [rev] | heldout_test | 0.877 | 0.948 | 94.3 | 97.8 |
| XLM-R Large, backbone only [rev] | heldout_test | 0.861 | 0.933 | 94.5 | 96.3 |
| BanglaBlocker-Base (released soup) | heldout_test | 0.898 | 0.939 | 95.9 | 96.6 |
| BanglaBlocker-Large [rev] | independent | 0.753 | 0.950 | 83.1 | 97.1 |
| XLM-R Large, backbone only [rev] | independent | 0.746 | 0.919 | 81.0 | 94.7 |
| BanglaBlocker-Base (released soup) | independent | 0.698 | 0.899 | 71.9 | 92.0 |
