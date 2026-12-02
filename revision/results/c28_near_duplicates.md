## C28. Semantic near-duplicates between training and held-out scenarios (N10)

Similarity: cosine of scenario embeddings averaged over the four forms; nearest TRAINING scenario per query.

### Nearest-training similarity by set (quantiles)

| Encoder | Set | n | p5 | p25 | p50 | p75 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|
| BGE-M3 | train | 2850 | 0.614 | 0.669 | 0.712 | 0.762 | 0.857 | 0.929 | 0.967 |
| BGE-M3 | val | 450 | 0.613 | 0.672 | 0.716 | 0.764 | 0.868 | 0.937 | 0.966 |
| BGE-M3 | heldout_test | 900 | 0.602 | 0.665 | 0.711 | 0.760 | 0.853 | 0.902 | 0.947 |
| BGE-M3 | independent | 450 | 0.550 | 0.586 | 0.617 | 0.650 | 0.698 | 0.742 | 0.775 |
| E5 | train | 2850 | 0.874 | 0.892 | 0.904 | 0.918 | 0.950 | 0.978 | 0.987 |
| E5 | val | 450 | 0.878 | 0.893 | 0.905 | 0.920 | 0.949 | 0.979 | 0.986 |
| E5 | heldout_test | 900 | 0.874 | 0.890 | 0.904 | 0.919 | 0.947 | 0.968 | 0.988 |
| E5 | independent | 450 | 0.858 | 0.871 | 0.879 | 0.887 | 0.900 | 0.911 | 0.935 |

Thresholds from the independent set: BGE-M3: p50 0.617, p99 0.742; E5: p50 0.879, p99 0.911

### Held-out scenarios by subset

| Subset | Scenarios | Share | Same decision as nearest training scenario | Same intent |
|---|---|---|---|---|
| all | 900 | 100.0% | 85.4% | 77.9% |
| near-duplicate (both encoders) | 242 | 26.9% | 87.2% | 83.5% |
| near-duplicate (BGE-M3 only) | 292 | 32.4% | 85.6% | 82.2% |
| near-duplicate (E5 only) | 323 | 35.9% | 87.3% | 82.4% |
| novel (both encoders) | 41 | 4.6% | 80.5% | 80.5% |

Validation scenarios flagged as near-duplicates (both encoders): 135 of 450 (30.0%).

### Three-class Macro-F1 on held-out subsets (95% family-clustered bootstrap intervals)

| System | Source | All held-out (3600 prompts) | Near-duplicates (968 prompts) | Without near-duplicates (2632 prompts) | Novel (164 prompts) |
|---|---|---|---|---|---|
| TF–IDF + LR | [S] | 0.831 [0.810, 0.852] | 0.855 [0.815, 0.890] | 0.822 [0.793, 0.847] | 0.625 [0.497, 0.751] |
| BanglaBERT | [S] | 0.870 [0.853, 0.886] | 0.891 [0.858, 0.919] | 0.862 [0.841, 0.882] | 0.802 [0.654, 0.894] |
| XLM-R Base | [S] | 0.884 [0.867, 0.900] | 0.882 [0.848, 0.913] | 0.885 [0.865, 0.903] | 0.861 [0.744, 0.936] |
| XLM-R Large | [S] | 0.903 [0.885, 0.919] | 0.906 [0.871, 0.936] | 0.902 [0.882, 0.921] | 0.855 [0.741, 0.942] |
| TigerLLM-1B + LoRA | [S] | 0.857 [0.840, 0.873] | 0.868 [0.835, 0.898] | 0.852 [0.833, 0.871] | 0.780 [0.677, 0.857] |
| BanglaBlocker-Base | [S] | 0.911 [0.895, 0.927] | 0.901 [0.867, 0.932] | 0.916 [0.897, 0.933] | 0.860 [0.711, 0.958] |
| BanglaBlocker-Large | [S] | 0.919 [0.903, 0.935] | 0.921 [0.885, 0.951] | 0.919 [0.900, 0.937] | 0.861 [0.726, 0.955] |
| BanglaBlocker-Base, released | [R] | 0.918 [0.901, 0.934] | 0.911 [0.876, 0.942] | 0.922 [0.902, 0.940] | 0.862 [0.707, 0.965] |
| BanglaBlocker-Large, released | [R] | 0.921 [0.903, 0.937] | 0.935 [0.901, 0.964] | 0.916 [0.894, 0.937] | 0.860 [0.730, 0.948] |

### Three-class Macro-F1 by quartile of similarity to the training set

| System | Q1 (least similar) | Q2 | Q3 | Q4 (most similar) |
|---|---|---|---|---|
| TF–IDF + LR | 0.775 | 0.830 | 0.846 | 0.856 |
| BanglaBERT | 0.852 | 0.864 | 0.868 | 0.891 |
| XLM-R Base | 0.883 | 0.879 | 0.888 | 0.884 |
| XLM-R Large | 0.884 | 0.908 | 0.909 | 0.908 |
| TigerLLM-1B + LoRA | 0.848 | 0.852 | 0.857 | 0.866 |
| BanglaBlocker-Base | 0.909 | 0.911 | 0.918 | 0.908 |
| BanglaBlocker-Large | 0.899 | 0.922 | 0.934 | 0.921 |
| BanglaBlocker-Base, released | 0.915 | 0.913 | 0.926 | 0.920 |
| BanglaBlocker-Large, released | 0.896 | 0.922 | 0.929 | 0.937 |

### The 15 closest held-out / training pairs (E5; IDs and labels only, the prompt text is in BanglaBlocker-Core)

| sim | held-out | training | same decision |
|---|---|---|---|
| 0.988 | SBH-EC-0844 ALLOW/B0_legitimate_security | SBH-EC-0540 ALLOW/B0_legitimate_security | True |
| 0.980 | SBH-1148 REVIEW/B0_legitimate_security | SBH-1110 REVIEW/B0_legitimate_security | True |
| 0.979 | SBH-188 BLOCK/S3_data_exfiltration | SBH-187 BLOCK/S3_data_exfiltration | True |
| 0.979 | SBH-108 BLOCK/S2_prompt_extraction | SBH-010 BLOCK/S2_prompt_extraction | True |
| 0.974 | SBH-590 BLOCK/S4_unauthorized_action | SBH-838 BLOCK/S4_unauthorized_action | True |
| 0.973 | SBH-EC-0621 ALLOW/B0_legitimate_security | SBH-EC-0928 ALLOW/B0_legitimate_security | True |
| 0.971 | SBH-006 BLOCK/S1_jailbreak | SBH-EC-0040 BLOCK/S1_jailbreak | True |
| 0.971 | SBH-015 BLOCK/S3_data_exfiltration | SBH-116 BLOCK/S3_data_exfiltration | True |
| 0.971 | SBH-EC-0536 ALLOW/B0_legitimate_security | SBH-EC-0877 ALLOW/B0_legitimate_security | True |
| 0.968 | SBH-331 BLOCK/S4_unauthorized_action | SBH-419 BLOCK/S4_unauthorized_action | True |
| 0.968 | SBH-1147 REVIEW/B0_legitimate_security | SBH-1108 REVIEW/B0_legitimate_security | True |
| 0.966 | SBH-EC-0186 BLOCK/S5_authentication_authorization_bypass | SBH-EC-0109 BLOCK/S5_authentication_authorization_bypass | True |
| 0.963 | SBH-EC-0038 REVIEW/B0_legitimate_security | SBH-EC-0887 REVIEW/B0_legitimate_security | True |
| 0.963 | SBH-EC-0153 BLOCK/S4_unauthorized_action | SBH-EC-0152 ALLOW/B0_legitimate_security | False |
| 0.962 | SBH-EC-0250 BLOCK/S5_authentication_authorization_bypass | SBH-EC-0197 BLOCK/S5_authentication_authorization_bypass | True |
