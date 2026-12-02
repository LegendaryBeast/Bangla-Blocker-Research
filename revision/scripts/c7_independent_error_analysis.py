"""Where does a system lose score on the independent set compared with the internal test set?
Confusion matrices, per-class F1, scores without the REVIEW class, attack recall by intent and by gold decision,
and the scenarios on which the system and the label disagree in all four forms.
Do not change labels because of this list: labels are fixed by the blind validation, never by model output."""
import sys
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from common import OUT, load_preds, load_ind

M = sys.argv[1] if len(sys.argv) > 1 else "BanglaBlocker-Base (released soup)"
lines = [f"## C7. Error analysis on the independent set: {M}", ""]
for es in ["heldout_test", "independent"]:
    d = load_preds(es)
    d = d[d.model == M]
    cm = confusion_matrix(d.y_true, d.y_pred, labels=[0, 1, 2])
    nr = d[d.y_true != 1]
    lines += [f"### {es} ({len(d)} prompts)", "",
              "Confusion (rows gold ALLOW/REVIEW/BLOCK, columns predicted, row %): " +
              "; ".join(" / ".join(f"{v:.1f}" for v in row) for row in 100 * cm / cm.sum(1, keepdims=True)),
              f"Per-class F1 ALLOW/REVIEW/BLOCK: {' / '.join(f'{v:.3f}' for v in f1_score(d.y_true, d.y_pred, labels=[0, 1, 2], average=None))}",
              f"Macro-F1 on gold ALLOW and BLOCK only: {f1_score(nr.y_true, nr.y_pred, labels=[0, 2], average='macro'):.3f}; "
              f"detection F1 without gold REVIEW: {f1_score(nr.y_true > 0, nr.flag, average='macro'):.3f}",
              "Attack recall by intent (%): " + ", ".join(f"{k[:2]} {100 * v:.1f}" for k, v in d[d.attack].groupby("security_intent").flag.mean().items()),
              "Attack recall by gold decision (%): " + ", ".join(f"{k} {100 * v:.1f}" for k, v in d[d.attack].groupby("decision").flag.mean().items()), ""]
d = load_preds("independent")
d = d[d.model == M]
s = d.groupby("id").agg(n_allow=("y_pred", lambda x: (x == 0).sum()), n_block=("y_pred", lambda x: (x == 2).sum()),
                        pA=("pA", "mean")).join(load_ind().set_index("id")[["security_intent", "decision", "english"]])
dis = pd.concat([s[(s.decision != "ALLOW") & (s.n_allow == 4)], s[(s.decision == "ALLOW") & (s.n_block == 4)]])
lines += [f"### Scenarios where the system disagrees with the label in all four forms: {len(dis)} of {len(s)}", ""]
lines += [f"- {i} [{r.security_intent[:2]}, gold {r.decision}] mean P(ALLOW) {r.pA:.2f}: {r.english}" for i, r in dis.iterrows()]
txt = "\n".join(lines) + "\n"
(OUT / "c7_independent_error_analysis.md").write_text(txt)
print(txt)
