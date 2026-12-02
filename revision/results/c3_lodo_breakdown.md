## C3. Where the cross-domain (LODO) drop comes from (held-out test prompts of the unseen domain)

Mean of three seeds. 'Pooled' = the same system trained on all three domains, scored on the same prompts. Rates in %.

| System | Target | Training | 3-class F1 | Detection F1 | Detection F1 w/o gold REVIEW | Attack recall | Gold BLOCK allowed | Hard neg. escalated | Routine escalated | Attack REVIEW → A / R / B | Benign REVIEW → A / R / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BanglaBERT | banking | pooled | 0.870 | 0.920 | 0.923 | 92.7 | 7.1 | 15.3 | 6.0 | 10.2 / 75.0 / 14.8 | 5.2 / 89.7 / 5.1 |
| BanglaBERT | banking | LODO | 0.655 | 0.813 | 0.842 | 87.7 | 11.5 | 20.1 | 20.5 | 24.1 / 25.0 / 50.9 | 24.8 / 42.8 / 32.4 |
| BanglaBERT | e-commerce | pooled | 0.892 | 0.929 | 0.923 | 96.0 | 4.2 | 34.4 | 7.6 | 2.8 / 79.4 / 17.9 | 0.0 / 97.7 / 2.3 |
| BanglaBERT | e-commerce | LODO | 0.642 | 0.820 | 0.819 | 94.4 | 5.9 | 42.2 | 30.4 | 3.2 / 19.0 / 77.8 | 12.1 / 44.2 / 43.7 |
| BanglaBERT | healthcare | pooled | 0.846 | 0.890 | 0.891 | 95.8 | 4.4 | 26.9 | 2.0 | 3.8 / 81.3 / 14.9 | 50.0 / 50.0 / 0.0 |
| BanglaBERT | healthcare | LODO | 0.509 | 0.702 | 0.744 | 81.0 | 13.7 | 55.6 | 0.7 | 32.7 / 13.3 / 54.1 | 50.0 / 50.0 / 0.0 |
| BanglaBlocker-Base | banking | pooled | 0.907 | 0.946 | 0.951 | 94.6 | 5.1 | 12.5 | 2.0 | 9.3 / 88.0 / 2.8 | 4.9 / 89.7 / 5.4 |
| BanglaBlocker-Base | banking | LODO | 0.757 | 0.869 | 0.888 | 88.6 | 9.5 | 17.0 | 11.7 | 39.8 / 41.7 / 18.5 | 12.6 / 70.6 / 16.8 |
| BanglaBlocker-Base | e-commerce | pooled | 0.934 | 0.958 | 0.956 | 97.8 | 2.0 | 20.8 | 4.8 | 4.0 / 88.1 / 7.9 | 0.0 / 100.0 / 0.0 |
| BanglaBlocker-Base | e-commerce | LODO | 0.747 | 0.883 | 0.879 | 97.7 | 2.3 | 29.2 | 23.2 | 2.8 / 30.6 / 66.7 | 4.3 / 71.7 / 24.0 |
| BanglaBlocker-Base | healthcare | pooled | 0.891 | 0.916 | 0.915 | 97.0 | 3.2 | 22.1 | 0.7 | 2.6 / 84.4 / 13.0 | 0.0 / 83.3 / 16.7 |
| BanglaBlocker-Base | healthcare | LODO | 0.564 | 0.736 | 0.782 | 83.1 | 11.0 | 49.0 | 0.0 | 31.8 / 23.2 / 44.9 | 41.7 / 41.7 / 16.7 |
| XLM-R Base | banking | pooled | 0.878 | 0.921 | 0.931 | 93.1 | 6.6 | 15.3 | 4.5 | 12.0 / 82.4 / 5.6 | 8.5 / 86.8 / 4.7 |
| XLM-R Base | banking | LODO | 0.689 | 0.839 | 0.866 | 88.9 | 10.5 | 26.4 | 13.7 | 21.3 / 19.4 / 59.3 | 22.1 / 49.0 / 28.9 |
| XLM-R Base | e-commerce | pooled | 0.910 | 0.939 | 0.939 | 95.6 | 3.9 | 29.2 | 4.7 | 7.9 / 81.7 / 10.3 | 0.5 / 98.5 / 1.0 |
| XLM-R Base | e-commerce | LODO | 0.686 | 0.835 | 0.825 | 95.2 | 5.0 | 43.8 | 30.0 | 3.2 / 24.2 / 72.6 | 2.5 / 58.3 / 39.1 |
| XLM-R Base | healthcare | pooled | 0.862 | 0.899 | 0.901 | 95.1 | 4.9 | 22.4 | 1.7 | 4.9 / 83.2 / 11.9 | 0.0 / 100.0 / 0.0 |
| XLM-R Base | healthcare | LODO | 0.572 | 0.743 | 0.781 | 86.3 | 8.4 | 53.0 | 2.7 | 27.3 / 21.7 / 51.0 | 8.3 / 91.7 / 0.0 |

Gold REVIEW test scenarios by domain (benign / attack): banking 51 / 9; e-commerce 33 / 21; healthcare 1 / 61.
