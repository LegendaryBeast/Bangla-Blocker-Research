"""Independent set: BanglaBlocker-Large [V] (N05) against the other systems, paired family-clustered bootstrap
(the same 5,000 resampling weights for every system), and where its errors are (REVIEW vs ALLOW/BLOCK)."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from common import OUT, load_preds, weights
from c16_singguard import per_resample

BL = "BanglaBlocker-Large [rev]"
OTHERS = ["XLM-R Large, backbone only [rev]", "BanglaBlocker-Base [rev]", "BanglaBlocker-Base (released soup)",
          "Matched XLM-R Base [rev]", "SingGuard-NSFA-0.8B (scores)"]
out = ["## C19. BanglaBlocker-Large [V] on the independent set\n"]
for name in ["independent", "heldout_test"]:
    D = load_preds(name); fams = sorted(D.scenario_family_id.unique()); W = weights(len(fams))
    out += [f"\n### {name}: BanglaBlocker-Large minus other system (pp), paired bootstrap\n", "| Other | Metric | Large | Other | Difference [95% CI]; p |", "|---|---|---|---|---|"]
    for o in OTHERS:
        if o not in set(D.model):
            continue
        for kind, lab in [("f3", "3-class F1"), ("det", "Detection F1"), ("attack", "Attack recall"), ("hn", "Hard negatives escalated")]:
            if kind == "f3" and "SingGuard" in o:
                continue
            bl, pl = per_resample(D, BL, kind, fams, W); bo, po = per_resample(D, o, kind, fams, W); dd = bl - bo
            p = max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / len(dd))
            out.append(f"| {o} | {lab} | {pl:.4f} | {po:.4f} | {100 * (pl - po):+.2f} [{100 * np.percentile(dd, 2.5):+.2f}, {100 * np.percentile(dd, 97.5):+.2f}]; p={p:.4f} |")
# error location, seed means
out += ["\n### Where the errors are (seed means)\n", "| System | Set | F1 REVIEW | Macro-F1 on gold ALLOW+BLOCK | REVIEW attacks caught | BLOCK attacks caught |", "|---|---|---|---|---|---|"]
for name in ["heldout_test", "independent"]:
    D = load_preds(name)
    for m in [BL, "XLM-R Large, backbone only [rev]", "BanglaBlocker-Base (released soup)"]:
        r = []
        for _, d in D[D.model == m].groupby("seed"):
            ab = d[d.y_true != 1]
            r.append([f1_score(d.y_true, d.y_pred, labels=[1], average="macro"),
                      f1_score(ab.y_true, ab.y_pred, labels=[0, 2], average="macro"),
                      (d[d.attack & (d.y_true == 1)].flag == 1).mean(), (d[d.attack & (d.y_true == 2)].flag == 1).mean()])
        r = np.mean(r, 0)
        out.append(f"| {m} | {name} | {r[0]:.3f} | {r[1]:.3f} | {100 * r[2]:.1f} | {100 * r[3]:.1f} |")
txt = "\n".join(out) + "\n"
(OUT / "c19_large_independent.md").write_text(txt); print(txt)
