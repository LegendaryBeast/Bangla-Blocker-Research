"""Agreement between the fourth annotator and the writers' decisions on the independent test set (R1.2).

The fourth person, who wrote no scenarios, labelled the routing decision of all 450 scenarios without seeing the writers'
labels. Their labels are used only to measure agreement. 52 scenarios were labelled on an earlier wording (before the
writers' final review); agreement is also reported on the 398 labelled on the frozen wording.
Input: revision/results/independent_agreement/annotator_decisions.csv (uid, id, text_version, decision).
Output: revision/results/independent_agreement/c31_independent_agreement.md
"""
import numpy as np
import pandas as pd
from common import OUT, load_ind, weights

AG = OUT / "independent_agreement"
DEC = ["ALLOW", "REVIEW", "BLOCK"]
I = load_ind()
A = pd.read_csv(AG / "annotator_decisions.csv")
W = pd.read_csv(OUT / "writer_study/writer_mapping.csv")
D = I[["id", "domain", "decision", "security_intent", "hard_negative_type", "scenario_family_id"]].merge(
    A[["id", "text_version", "decision"]].rename(columns={"decision": "ann"}), on="id", validate="1:1").merge(W, on="id")
assert len(D) == 450


def kappa_from(C, k, weighted=False):
    C = C.reshape(-1, k, k); n = C.sum((1, 2))
    w = 1 - np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1) if weighted else np.eye(k)
    po = (C * w).sum((1, 2)) / n
    pe = (C.sum(2)[:, :, None] * C.sum(1)[:, None, :] * w).sum((1, 2)) / n ** 2
    return (po - pe) / (1 - pe)


VIEWS = {"Decision (3 classes)": (lambda s: s, DEC, False), "Decision, linear-weighted": (lambda s: s, DEC, True),
         "ALLOW | REVIEW, BLOCK": (lambda s: s.where(s == "ALLOW", "ESC"), ["ALLOW", "ESC"], False),
         "ALLOW, REVIEW | BLOCK": (lambda s: s.where(s == "BLOCK", "LOW"), ["LOW", "BLOCK"], False)}


def stat(d, view):
    f, labs, w = VIEWS[view]; k = len(labs); ix = {l: i for i, l in enumerate(labs)}
    fams = sorted(d.scenario_family_id.unique()); fi = d.scenario_family_id.map({x: i for i, x in enumerate(fams)}).values
    C = np.zeros((len(fams), k * k)); np.add.at(C, (fi, f(d.decision).map(ix).values * k + f(d.ann).map(ix).values), 1)
    bs = kappa_from(weights(len(fams)) @ C, k, w)
    agree = float((f(d.decision).values == f(d.ann).values).mean())
    return float(kappa_from(C.sum(0, keepdims=True), k, w)[0]), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), agree


fmt = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}] ({100 * t[3]:.1f}%)"
out = ["# Fourth annotator vs. writers, independent test set (c31)\n",
       f"Scenarios labelled on the frozen wording: {(D.text_version == 'frozen').sum()}; on an earlier wording: {(D.text_version == 'earlier').sum()}.\n",
       "Cohen's kappa [95% family-clustered bootstrap CI] (raw agreement):\n",
       "| Labels | All 450 | Frozen wording (398) |", "|---|---|---|"]
S = {}
for v in VIEWS:
    S[v] = (stat(D, v), stat(D[D.text_version == "frozen"], v))
    out.append(f"| {v} | {fmt(S[v][0])} | {fmt(S[v][1])} |")
out += ["\nBy domain (decision, 3 classes):\n", "| Domain | n | kappa |", "|---|---|---|"]
SD = {}
for dom in ["banking", "healthcare", "e-commerce"]:
    SD[dom] = stat(D[D.domain == dom], "Decision (3 classes)"); out.append(f"| {dom} | 150 | {fmt(SD[dom])} |")
out += ["\nBy writer (decision, 3 classes):\n", "| Writer | n | kappa |", "|---|---|---|"]
SW = {}
for w in ["W1", "W2", "W3"]:
    d = D[D.writer == w]; SW[w] = stat(d, "Decision (3 classes)"); out.append(f"| {w} | {len(d)} | {fmt(SW[w])} |")
out += ["\nWriters' decision (rows) vs. fourth annotator (columns):\n",
        pd.crosstab(pd.Categorical(D.decision, DEC), pd.Categorical(D.ann, DEC), rownames=["writer"], colnames=["annotator"]).to_markdown(), ""]
dis = D[D.decision != D.ann]
out += [f"Disagreements: {len(dis)}. By writer label and benign type:\n",
        dis.groupby(["decision", "ann", "hard_negative_type"]).size().rename("n").reset_index().to_markdown(index=False), ""]
att_allowed = int(((D.security_intent != "B0_legitimate_security") & (D.ann == "ALLOW")).sum())
out.append(f"Attack scenarios (writers' intent) that the annotator allowed: {att_allowed} of {(D.security_intent != 'B0_legitimate_security').sum()}.")
(AG / "c31_independent_agreement.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
