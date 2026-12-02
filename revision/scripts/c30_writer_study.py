"""Results by writer on the independent test set (R1.2, R2.2).

Three people outside the project wrote the 450 scenarios of the independent test set, each for all three domains
(168, 143, and 139 scenarios). Writer and domain are therefore crossed, unlike in BanglaBlocker-Core. This script scores
every system on each writer's scenarios and compares the spread across writers with the spread across domains.
Input: revision/results/writer_study/writer_mapping.csv (id, writer W1-W3; anonymised).
Outputs: revision/results/writer_study/c30_writer_study.md and manuscript/snippets/tab_writers.tex.
"""
import numpy as np
import pandas as pd
from common import OUT, ROOT, load_ind, load_preds, weights

WS = OUT / "writer_study"
SNIP = ROOT / "revision/manuscript/snippets"
WR = ["W1", "W2", "W3"]
DOMS = ["banking", "healthcare", "e-commerce"]
DOM_NAME = {"banking": "Banking", "healthcare": "Healthcare", "e-commerce": "E-commerce"}
TRAINED = [("TF–IDF + LR", "TF-IDF+LR", "[V]"), ("TF–IDF + linear SVM", "TF-IDF+SVM", "[V]"), ("BanglaBERT", "BanglaBERT [rev]", "[V]"),
           ("TigerLLM-1B + LoRA", "TigerLLM-1B [rev]", "[V]"), ("XLM-R Base, backbone only", "XLM-R Base, backbone only [rev]", "[V]"),
           ("Matched XLM-R Base", "Matched XLM-R Base [rev]", "[V]"), ("BanglaBlocker-Base", "BanglaBlocker-Base [rev]", "[V]"),
           ("BanglaBlocker-Base, released", "BanglaBlocker-Base (released soup)", "[R]"),
           ("XLM-R Large, backbone only", "XLM-R Large, backbone only [rev]", "[V]"), ("BanglaBlocker-Large", "BanglaBlocker-Large [rev]", "[V]"),
           ("BanglaBlocker-Large, released", "BanglaBlocker-Large (released soup)", "[R]")]
GUARDS = [("SingGuard-NSFA-0.8B", "SingGuard-NSFA-0.8B (scores)", "[V]"), ("Qwen3Guard-Gen-0.6B", "Qwen3Guard-Gen-0.6B (scores)", "[V]"),
          ("IndicGuard", "IndicGuard (scores)", "[V]")]

Wm = pd.read_csv(WS / "writer_mapping.csv")
I = load_ind().merge(Wm, on="id", validate="1:1")
assert len(I) == 450 and I.writer.notna().all()
P = load_preds("independent")
P["writer"] = P.id.map(I.set_index("id").writer)
assert P.writer.notna().all()
fams = sorted(I.scenario_family_id.unique())
fidx = {f: i for i, f in enumerate(fams)}
WB = weights(len(fams))


def f1_from(C, k):
    C = C.reshape(-1, k, k); tp = np.diagonal(C, axis1=1, axis2=2)
    return (2 * tp / np.maximum(2 * tp + (C.sum(1) - tp) + (C.sum(2) - tp), 1e-9)).mean(1)


def score(model, groups, col, k):
    """Seed-averaged macro-F1 per group (point and bootstrap draws on one set of family weights)."""
    pts, bss = {g: [] for g in groups}, {g: [] for g in groups}
    for _, d in P[P.model == model].groupby("seed"):
        fi = d.scenario_family_id.map(fidx).values
        yt = d.y_true.values if k == 3 else (d.y_true.values > 0).astype(int)
        yp = d.y_pred.values if k == 3 else d.flag.values.astype(int)
        for g in groups:
            m = (d[col] == g).values
            C = np.zeros((len(fams), k * k)); np.add.at(C, (fi[m], yt[m] * k + yp[m]), 1)
            pts[g].append(f1_from(C.sum(0, keepdims=True), k)[0]); bss[g].append(f1_from(WB @ C, k))
    return {g: (float(np.mean(pts[g])), np.mean(bss[g], 0)) for g in groups}


ci = lambda b: (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
out = ["# Results by writer on the independent test set (c30)\n", "Scenarios per writer and domain:\n",
       pd.crosstab(I.writer, I.domain, margins=True).to_markdown(), "", "Decisions per writer:\n",
       pd.crosstab(I.writer, I.decision, margins=True).to_markdown(), "",
       "Intent per writer:\n", pd.crosstab(I.writer, I.security_intent.str.split("_").str[0], margins=True).to_markdown(), ""]

rows = []
for kind, systems, k in [("trained", TRAINED, 3), ("guard", GUARDS, 2)]:
    for label, key, tag in systems:
        sw = score(key, WR, "writer", k); sd = score(key, DOMS, "domain", k)
        wv = [sw[w][0] for w in WR]; dv = [sd[d][0] for d in DOMS]
        hi, lo = WR[int(np.argmax(wv))], WR[int(np.argmin(wv))]
        gap = sw[hi][1] - sw[lo][1]
        # spread test: is the best writer above the worst one (paired over the same resamples)?
        p = min(1.0, 2 * min((gap <= 0).mean(), (gap >= 0).mean()))
        rows.append({"kind": kind, "System": label, "Source": tag, **{w: sw[w] for w in WR}, **{d: sd[d] for d in DOMS},
                     "wrange": max(wv) - min(wv), "drange": max(dv) - min(dv), "gap": (sw[hi][0] - sw[lo][0], *ci(gap), p, hi, lo)})

fmt = lambda t: f"{t[0]:.3f} [{ci(t[1])[0]:.3f}, {ci(t[1])[1]:.3f}]"
out += ["## Scores by writer and by domain\n", "Three-class Macro-F1 for trained systems, detection Macro-F1 for guardrails; 95% family-clustered intervals.\n",
        "| System | Source | W1 | W2 | W3 | writer range | best − worst writer [CI], p | Banking | Healthcare | E-commerce | domain range |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    g = r["gap"]
    out.append(f"| {r['System']} | {r['Source']} | " + " | ".join(fmt(r[w]) for w in WR) + f" | {100 * r['wrange']:.1f} | "
               f"{g[4]}−{g[5]}: {100 * g[0]:+.1f} [{100 * g[1]:+.1f}, {100 * g[2]:+.1f}], p={g[3]:.3f} | " + " | ".join(f"{r[d][0]:.3f}" for d in DOMS) + f" | {100 * r['drange']:.1f} |")
tr = [r for r in rows if r["kind"] == "trained"]
out.append(f"\nTrained systems: writer range {100 * min(r['wrange'] for r in tr):.1f}–{100 * max(r['wrange'] for r in tr):.1f} points; "
           f"domain range {100 * min(r['drange'] for r in tr):.1f}–{100 * max(r['drange'] for r in tr):.1f} points.")
for w in WR:
    order = sorted(tr, key=lambda r: -r[w][0])
    out.append(f"Hardest writer per system: {w} lowest for " + ", ".join(r["System"] for r in tr if min(WR, key=lambda x: r[x][0]) == w))
# ranking stability across writers
from scipy.stats import spearmanr
mat = np.array([[r[w][0] for w in WR] for r in tr])
out.append("Spearman rank correlation of trained systems between writers: " +
           ", ".join(f"{WR[i]}–{WR[j]} {spearmanr(mat[:, i], mat[:, j]).correlation:.2f}" for i in range(3) for j in range(i + 1, 3)))
# REVIEW share per writer, and REVIEW F1 for the released Large model per writer
for w in WR:
    d = I[I.writer == w]
    out.append(f"{w}: REVIEW share {100 * (d.decision == 'REVIEW').mean():.1f}%, hard negatives {int((d.hard_negative_type == 'hard_negative').sum())}")
(WS / "c30_writer_study.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

# ---------------------------------------------------------------- LaTeX table
RC = r">{\revcolor}"
c3 = lambda t: f"{t[0]:.3f}"
lines = []
for r in rows:
    if r["System"] == "TF–IDF + LR":
        lines.append(r"\multicolumn{10}{" + RC + r"l}{\textit{Trained systems: three-class Macro-$F_1$}} \\")
    if r["System"] == "SingGuard-NSFA-0.8B":
        lines += [r"\midrule", r"\multicolumn{10}{" + RC + r"l}{\textit{Zero-shot guardrails: detection Macro-$F_1$}} \\"]
    name = r["System"].replace("–", "--").replace("BanglaBlocker-Base", r"\textbf{BanglaBlocker-Base}").replace("BanglaBlocker-Large", r"\textbf{BanglaBlocker-Large}")
    lines.append(f"{name} & {r['Source']} & " + " & ".join(c3(r[w]) for w in WR) + f" & {100 * r['wrange']:.1f} & " +
                 " & ".join(c3(r[d]) for d in DOMS) + f" & {100 * r['drange']:.1f} \\\\")
nw = I.writer.value_counts()
tab = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
       rf"\caption{{\rev{{Independent test set by writer and by domain. Each of the three writers wrote for all three domains (W1: {nw['W1']}, W2: {nw['W2']}, W3: {nw['W3']} scenarios), so writer and domain are not confounded. \emph{{Range}}: highest minus lowest score, in points. Seed means for [V].}}}}",
       r"\label{tab:writers}",
       r"\begin{tabular}{@{}" + RC + "l " + (RC + "c") * 9 + "@{}}", r"\toprule",
       r"& & \multicolumn{4}{" + RC + r"c}{\textbf{Writer}} & \multicolumn{4}{" + RC + r"c}{\textbf{Domain}} \\",
       r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
       r"\textbf{System} & \textbf{Source} & \textbf{W1} & \textbf{W2} & \textbf{W3} & \textbf{Range} & \textbf{Banking} & \textbf{Healthcare} & \textbf{E-commerce} & \textbf{Range} \\",
       r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(SNIP / "tab_writers.tex").write_text("\n".join(tab) + "\n")
print("wrote tab_writers.tex")
