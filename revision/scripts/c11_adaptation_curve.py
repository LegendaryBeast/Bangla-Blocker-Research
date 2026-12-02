"""Adaptation curve: full fine-tuning (Kaggle notebook N01) next to the frozen-encoder methods of the CPU pilot (c9).
Put the downloaded Kaggle output folder at revision/results/kaggle_N01/ (it must contain run_metrics.csv)."""
import pandas as pd
from common import OUT, md_table

R = pd.read_csv(OUT / "kaggle_N01/run_metrics.csv")
ren = {"ind_f1_3": "3-class F1", "ind_f1_review": "REVIEW F1", "ind_f1_allow_block": "ALLOW+BLOCK F1",
       "ind_attack_recall": "Attack recall", "ind_hn_fpr": "Hard-neg. FPR", "ind_block_allowed": "Gold BLOCK allowed",
       "core_f1_3": "Core test 3-class F1"}
R = R.rename(columns=ren)
R["source"] = "full fine-tuning (GPU)"
P = pd.read_csv(OUT / "c9_adaptation_pilot_runs.csv")
P = P[P.method != "zero-shot"].assign(source="frozen encoder (CPU pilot)")
cols = ["3-class F1", "REVIEW F1", "ALLOW+BLOCK F1", "Attack recall", "Hard-neg. FPR", "Gold BLOCK allowed"]
A = pd.concat([R[["k", "method", "source"] + cols + ["Core test 3-class F1"]], P[["k", "method", "source"] + cols]])
M, S = A.groupby(["k", "source", "method"]).mean(), A.groupby(["k", "source", "method"]).std()
tab = []
for key, r in M.iterrows():
    s = S.loc[key]
    row = {"Labelled scenarios": key[0], "Adaptation": key[1], "Method": key[2]}
    for c in cols + ["Core test 3-class F1"]:
        if pd.isna(r[c]):
            row[c] = "–"
        elif "F1" in c:
            row[c] = f"{r[c]:.3f} ± {s[c]:.3f}" if pd.notna(s[c]) else f"{r[c]:.3f}"
        else:
            row[c] = f"{100 * r[c]:.1f}"
    tab.append(row)
T = pd.DataFrame(tab).sort_values(["Labelled scenarios", "Adaptation", "Method"])
T.to_csv(OUT / "c11_adaptation_curve.csv", index=False)
txt = ("## C11. Adapting BanglaBlocker-Base to a new deployment (independent set)\n\n"
       "Scores on the independent scenarios not used for adaptation (mean ± SD over draws; the CPU pilot used 20 draws, "
       "the GPU runs 5, with the same draw function). 'Core test' = BanglaBlocker-Core held-out test, to show forgetting. "
       "Zero-shot rows: the released model without adaptation.\n\n" + md_table(T) + "\n")
(OUT / "c11_adaptation_curve.md").write_text(txt)
print(txt)
