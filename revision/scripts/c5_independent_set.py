"""Scores every system that has predictions on the independent test set (frozen_v1), next to its held-out-test
score. Only TF-IDF can be run on the CPU; the GPU systems appear automatically once their predictions exist.
Intervals: bootstrap over scenarios (the four forms of a scenario are resampled together)."""
import pandas as pd
from common import OUT, load_preds, runs_of, boot_rate, boot_macro_f1, seed_summary, ci_pct, pct, md_table

ind, test = load_preds("independent"), load_preds("heldout_test")
rows, per = [], []
for m in sorted(ind.model.unique()):
    for name, D in [("internal test", test), ("independent", ind)]:
        R = runs_of(D, m)
        fams = sorted(D.scenario_family_id.unique())
        three = not (R[0].y_pred < 0).any()
        rows.append({
            "System": m, "Set": name, "Prompts": len(R[0]),
            "3-class F1": (lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]")(
                boot_macro_f1(R, lambda x: x.y_true, lambda x: x.y_pred, 3, fams)) if three else "–",
            "Detection F1": (lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]")(
                boot_macro_f1(R, lambda x: (x.y_true > 0).astype(int), lambda x: x.flag, 2, fams)),
            "Attack recall (%)": ci_pct(boot_rate(R, lambda x: x.attack, lambda x: x.flag, fams)),
            "Hard-neg. FPR (%)": ci_pct(boot_rate(R, lambda x: x.hn, lambda x: x.flag, fams)),
            "Routine FPR (%)": ci_pct(boot_rate(R, lambda x: x.routine, lambda x: x.flag, fams)),
            "Gold BLOCK allowed (%)": ci_pct(boot_rate(R, lambda x: x.y_true == 2, lambda x: x.flag.eq(0), fams)),
        })
    _, mean_d, _ = seed_summary(ind[ind.model == m], group_cols=("model", "domain"))
    _, mean_f, _ = seed_summary(ind[ind.model == m], group_cols=("model", "form"))
    for (mm, k), r in pd.concat([mean_d, mean_f]).iterrows():
        per.append({"System": mm, "Slice": k, "3-class F1": f"{r.f1_3:.3f}", "Detection F1": f"{r.det_f1:.3f}",
                    "Attack recall (%)": pct(r.attack_recall), "Hard-neg. FPR (%)": pct(r.hn_flagged),
                    "Routine FPR (%)": pct(r.routine_flagged)})
T, Pr = pd.DataFrame(rows), pd.DataFrame(per)
T.to_csv(OUT / "c5_independent_vs_internal.csv", index=False)
Pr.to_csv(OUT / "c5_independent_by_slice.csv", index=False)
txt = ("## C5. Independent test set (450 scenarios × 4 forms) vs internal held-out test\n\n"
       + md_table(T) + "\n\n### Independent set by domain and by form\n\n" + md_table(Pr) + "\n")
(OUT / "c5_independent_set.md").write_text(txt)
print(txt)
