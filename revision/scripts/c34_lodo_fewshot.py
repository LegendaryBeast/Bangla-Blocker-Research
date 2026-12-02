"""N11 analysis (R1.4): few-shot adaptation to a domain the model has never seen.

Reads the Kaggle output of N11 (run_metrics.csv and n11_lodo_fewshot.csv.gz, in revision/results/kaggle_N11_final/ or BB_N11_DIR)
and writes:
  revision/results/c34_lodo_fewshot.md         tables A and B, paired tests, sanity check
  revision/manuscript/snippets/tab_lodo_fewshot.tex
  revision/manuscript/fig_rev_lodo_fewshot.pdf (+ PNG preview)

Paired tests use the family-clustered bootstrap of the paper (5,000 resamples) over the target test scenarios; each
system's score is averaged over the five draws (the same draws for both models), as seeds are averaged elsewhere.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from common import OUT, ROOT, load_master, load_ind, weights, LAB

N11 = Path(os.environ.get("BB_N11_DIR", str(OUT / "kaggle_N11_final")))
SMOKE = os.environ.get("BB_SMOKE") == "1"      # test run: write everything next to the input, not into the manuscript
SNIP = N11 if SMOKE else ROOT / "revision/manuscript/snippets"
REPORT = N11 if SMOKE else OUT
TARGETS = ["banking", "healthcare", "e-commerce"]
TNAME = {"banking": "Banking", "healthcare": "Healthcare", "e-commerce": "E-commerce"}
KIND = {"bb": "BanglaBlocker-Base", "xlmr": "XLM-R Base"}
POOLED = {"bb": {"banking": 0.907, "healthcare": 0.891, "e-commerce": 0.934},
          "xlmr": {"banking": 0.878, "healthcare": 0.862, "e-commerce": 0.910}}     # Table 22, seed means

R = pd.read_csv(N11 / "run_metrics.csv").drop_duplicates("tag", keep="last")
P = pd.read_csv(N11 / "n11_lodo_fewshot.csv.gz")
BUDGETS = sorted(int(k) for k in R.k.unique() if k > 0)
out = ["# N11: few-shot adaptation to an unseen domain (c34)\n", f"Runs: {len(R)}; budgets {BUDGETS}; "
       f"draws per budget: {int(R[R.k > 0].groupby(['kind', 'target', 'method', 'k']).size().max())}.\n"]
if (N11 / "sanity_check.csv").exists():
    out += ["Sanity check (zero-shot LODO models against the published seed-42 LODO scores):\n",
            pd.read_csv(N11 / "sanity_check.csv").to_markdown(index=False), ""]


def cell(g, col):
    m, s = g[col].mean(), g[col].std(ddof=1)
    return f"{m:.3f}" if np.isnan(s) else f"{m:.3f} ± {s:.3f}"


# ---------------------------------------------------------------- Table A: three-class F1 on the target test set
rows = []
for kind in ["bb", "xlmr"]:
    for method in ["ft_replay", "ft"]:
        sub = R[(R.kind == kind) & (R.method == method)]
        if sub.empty:
            continue
        for t in TARGETS:
            z = R[(R.kind == kind) & (R.target == t) & (R.method == "zero_shot")]
            r = {"Model": KIND[kind], "Method": method, "Target": TNAME[t], "0": cell(z, "target_f1_3")}
            for k in BUDGETS:
                r[str(k)] = cell(sub[(sub.target == t) & (sub.k == k)], "target_f1_3")
            r["Pooled"] = f"{POOLED[kind][t]:.3f}"
            rows.append(r)
TA = pd.DataFrame(rows)
out += ["## Table A. Three-class Macro-F1 on the target domain's test set (mean ± SD over draws)\n", TA.to_markdown(index=False), ""]

# share of the LODO gap to pooled training closed, per budget (main method)
gap = []
for kind in ["bb", "xlmr"]:
    for t in TARGETS:
        z = R[(R.kind == kind) & (R.target == t) & (R.method == "zero_shot")].target_f1_3.mean()
        r = {"Model": KIND[kind], "Target": TNAME[t], "zero-shot": round(z, 3), "pooled": POOLED[kind][t]}
        for k in BUDGETS:
            a = R[(R.kind == kind) & (R.target == t) & (R.method == "ft_replay") & (R.k == k)].target_f1_3.mean()
            r[f"gap closed k={k} (%)"] = round(100 * (a - z) / (POOLED[kind][t] - z), 1)
        gap.append(r)
out += ["Share of the gap between zero-shot LODO and pooled training that adaptation closes (fine-tuning with replay):\n",
        pd.DataFrame(gap).to_markdown(index=False), ""]

# ---------------------------------------------------------------- Table B: security metrics, forgetting, independent set
COLS = [("target_f1_review", "REVIEW F1"), ("target_attack_recall", "Attack recall"), ("target_over_refusal", "Over-refusal"),
        ("target_block_allowed", "BLOCK allowed"), ("source_f1_3", "Source F1"), ("independent_f1_3", "Independent F1"),
        ("independent_f1_review", "Independent REVIEW F1")]
rows = []
for kind in ["bb", "xlmr"]:
    for t in TARGETS:
        for method in ["zero_shot", "ft_replay", "ft"]:
            for k in ([0] if method == "zero_shot" else BUDGETS):
                g = R[(R.kind == kind) & (R.target == t) & (R.method == method) & (R.k == k)]
                if g.empty:
                    continue
                r = {"Model": KIND[kind], "Target": TNAME[t], "Method": method, "k": k, "3-class F1": f"{g.target_f1_3.mean():.3f}"}
                r.update({name: (f"{100 * g[c].mean():.1f}" if "recall" in c or "refusal" in c or "allowed" in c else f"{g[c].mean():.3f}")
                          for c, name in COLS})
                rows.append(r)
out += ["## Table B. Security metrics, forgetting (source-domain test), and the independent test set (means over draws)\n",
        pd.DataFrame(rows).to_markdown(index=False), ""]

# ---------------------------------------------------------------- paired tests on the target test set
M = load_master().set_index("id")
I = load_ind().set_index("id")
fam = pd.concat([M.scenario_family_id, I.scenario_family_id])
y_of = pd.concat([M.decision, I.decision]).map(LAB)


def counts(df, fams_idx, nf):
    fi = df.id.map(fams_idx).values
    C = np.zeros((nf, 9)); np.add.at(C, (fi, df.y_true.values * 3 + df.y_pred.values), 1)
    return C


def f1_from(C):
    C = C.reshape(-1, 3, 3); tp = np.diagonal(C, axis1=1, axis2=2)
    return (2 * tp / np.maximum(2 * tp + C.sum(1) - tp + C.sum(2) - tp, 1e-9)).mean(1)


def boot(kind, method, t, k, part="target"):
    """Point estimate and bootstrap draws of three-class F1, averaged over draws, on one evaluation part."""
    g = P[(P.model.str.startswith(KIND[kind])) & (P.target == t) & (P.method == method) & (P.k == k) & (P.part == part)].copy()
    g["y_true"] = g.id.map(y_of).astype(int)
    fams = sorted(g.id.map(fam).unique()); fidx = {f: i for i, f in enumerate(fams)}
    g["fam"] = g.id.map(fam)
    W = weights(len(fams))
    pts, bss = [], []
    for _, d in g.groupby("draw"):
        C = np.zeros((len(fams), 9)); np.add.at(C, (d.fam.map(fidx).values, d.y_true.values * 3 + d.y_pred.values), 1)
        pts.append(f1_from(C.sum(0, keepdims=True))[0]); bss.append(f1_from(W @ C))
    return float(np.mean(pts)), np.mean(bss, 0)


def paired(a, b):
    d = a[1] - b[1]; pt = a[0] - b[0]
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return f"{100 * pt:+.2f} [{100 * np.percentile(d, 2.5):+.2f}, {100 * np.percentile(d, 97.5):+.2f}], p={p:.3f}"


rows = []
for t in TARGETS:
    zb, zx = boot("bb", "zero_shot", t, 0), boot("xlmr", "zero_shot", t, 0)
    rows.append({"Target": TNAME[t], "k": 0, "BB − XLM-R": paired(zb, zx), "BB adapted − BB zero-shot": "–"})
    for k in BUDGETS:
        b, x = boot("bb", "ft_replay", t, k), boot("xlmr", "ft_replay", t, k)
        rows.append({"Target": TNAME[t], "k": k, "BB − XLM-R": paired(b, x), "BB adapted − BB zero-shot": paired(b, zb)})
out += ["## Paired differences on the target test set (points; three-class F1; 95% family-clustered CI; scores averaged over draws)\n",
        pd.DataFrame(rows).to_markdown(index=False), ""]

# replay vs no replay: forgetting on the source domains and score on the target
rows = []
for t in TARGETS:
    for k in BUDGETS:
        a = R[(R.kind == "bb") & (R.target == t) & (R.method == "ft_replay") & (R.k == k)]
        b = R[(R.kind == "bb") & (R.target == t) & (R.method == "ft") & (R.k == k)]
        if len(b):
            rows.append({"Target": TNAME[t], "k": k, "target F1 replay / no replay": f"{a.target_f1_3.mean():.3f} / {b.target_f1_3.mean():.3f}",
                         "source F1 replay / no replay": f"{a.source_f1_3.mean():.3f} / {b.source_f1_3.mean():.3f}"})
if rows:
    out += ["## BanglaBlocker-Base: replay against no replay\n", pd.DataFrame(rows).to_markdown(index=False), ""]

(REPORT / "c34_lodo_fewshot.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

# ---------------------------------------------------------------- LaTeX table (main method) and figure
RC = r">{\revcolor}"
lines = []
for kind in ["bb", "xlmr"]:
    for i, t in enumerate(TARGETS):
        z = R[(R.kind == kind) & (R.target == t) & (R.method == "zero_shot")].target_f1_3.mean()
        vals = []
        for k in BUDGETS:
            g = R[(R.kind == kind) & (R.target == t) & (R.method == "ft_replay") & (R.k == k)].target_f1_3
            vals.append(f"{g.mean():.3f} $\\pm$ {g.std(ddof=1):.3f}" if len(g) > 1 else f"{g.mean():.3f}")
        name = (r"\textbf{BanglaBlocker-Base}" if kind == "bb" else "XLM-R Base") if i == 0 else ""
        z_all = R[(R.kind == kind) & (R.target == t) & (R.method == "zero_shot")]
        a120 = R[(R.kind == kind) & (R.target == t) & (R.method == "ft_replay") & (R.k == max(BUDGETS))]
        ind = f"{z_all.independent_f1_3.mean():.3f} $\\rightarrow$ {a120.independent_f1_3.mean():.3f}"
        src = f"{z_all.source_f1_3.mean():.3f} $\\rightarrow$ {a120.source_f1_3.mean():.3f}"
        lines.append(f"{name} & {TNAME[t]} & {z:.3f} & " + " & ".join(vals) + f" & {POOLED[kind][t]:.3f} & {ind} & {src} \\\\")
    if kind == "bb":
        lines.append(r"\midrule")
tab = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
       r"\caption{\rev{Few-shot adaptation to a domain the model has never seen [V]. Each LODO model (re-trained for this experiment, seed 42; target domain excluded from training, validation, TAPT/TLM, and rationale alignment) is fine-tuned on $k$ labelled scenarios from the target domain's training partition (all four forms; stratified by decision; five draws, the same for both models), with replay of source-domain training scenarios, and scored on the target domain's held-out test set (300 scenarios). Three-class Macro-$F_1$, mean $\pm$ SD over draws. $k=0$: no adaptation. Pooled: the same system trained on all three domains (Table~\ref{tab:domain-benchmark}). Last two columns, from no adaptation to $k=120$: the same domain of the independent test set (150 scenarios written by other people; Section~\ref{sec:independent_results}) and the held-out test set of the two source domains (600 scenarios), which measures forgetting.}}",
       r"\label{tab:lodo_fewshot}", r"\fittotext{%",
       r"\begin{tabular}{@{}" + RC + "l " + RC + "l " + (RC + "c") * (len(BUDGETS) + 4) + "@{}}", r"\toprule",
       r"& & \multicolumn{" + str(len(BUDGETS) + 2) + r"}{c}{\textbf{Target domain, held-out test}} & \multicolumn{2}{c}{\textbf{From $k=0$ to $k=120$}} \\",
       r"\cmidrule(lr){3-" + str(len(BUDGETS) + 4) + r"}\cmidrule(l){" + str(len(BUDGETS) + 5) + "-" + str(len(BUDGETS) + 6) + "}",
       r"\textbf{Model} & \textbf{Target} & \textbf{$k=0$} & " + " & ".join(f"\\textbf{{$k={k}$}}" for k in BUDGETS) + r" & \textbf{Pooled} & \textbf{Independent} & \textbf{Source} \\",
       r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
(SNIP / "tab_lodo_fewshot.tex").write_text("\n".join(tab) + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from c26_revision_figures import BASE, GREY, INK, style, save
KS = [0] + BUDGETS
XP = {k: i for i, k in enumerate(KS)}  # budgets evenly spaced on the x axis
SERIES = [("bb", "ft_replay", BASE, "-", "o", "BanglaBlocker-Base, with replay"),
          ("bb", "ft", BASE, "--", "o", "BanglaBlocker-Base, no replay"),
          ("xlmr", "ft_replay", GREY, "-", "s", "XLM-R Base, with replay")]
fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.0), gridspec_kw={"wspace": 0.34})
for ax in axes[1:3]:
    ax.sharey(axes[0])
for ax, t, tag in zip(axes, TARGETS, "abc"):
    for kind, method, color, ls, mk, lab in SERIES:
        sub = R[(R.kind == kind) & (R.target == t) & (R.method == method)]
        z = R[(R.kind == kind) & (R.target == t) & (R.method == "zero_shot")].target_f1_3.mean()
        g = sub.groupby("k").target_f1_3.agg(["mean", "std"])
        xs = [XP[0]] + [XP[k] for k in g.index]; ys = [z] + list(g["mean"]); es = [0] + list(g["std"].fillna(0))
        ax.errorbar(xs, ys, yerr=es, color=color, ls=ls, marker=mk, ms=5.5, lw=1.8, capsize=3, label=lab,
                    mfc=color if ls == "-" else "white")
    for kind, color in [("bb", BASE), ("xlmr", GREY)]:
        ax.axhline(POOLED[kind][t], color=color, lw=1.1, ls=":")
    ax.set_title(f"({tag}) Target: {TNAME[t]}", loc="left", fontweight="bold", fontsize=11.5)
    ax.set_xticks(range(len(KS)), [str(k) for k in KS]); ax.set_xlabel("labelled target scenarios ($k$)")
    style(ax)
axes[0].set_ylabel("Three-class Macro-$F_1$ (target test)")
for ax in axes[1:3]:
    ax.tick_params(labelleft=False)
# (d) forgetting: source-domain score after adaptation, mean over the three targets
ax = axes[3]
for kind, method, color, ls, mk, lab in SERIES:
    z = R[(R.kind == kind) & (R.method == "zero_shot")].source_f1_3.mean()
    g = R[(R.kind == kind) & (R.method == method)].groupby("k").source_f1_3.mean()
    ax.plot([XP[0]] + [XP[k] for k in g.index], [z] + list(g.values), color=color, ls=ls, marker=mk, ms=5.5, lw=1.8,
            mfc=color if ls == "-" else "white")
ax.set_title("(d) Source domains (forgetting)", loc="left", fontweight="bold", fontsize=11.5)
ax.set_ylim(0.80, 0.93)
ax.set_xticks(range(len(KS)), [str(k) for k in KS]); ax.set_xlabel("labelled target scenarios ($k$)")
ax.set_ylabel("Macro-$F_1$ (source test)"); style(ax)
handles, labels = axes[0].get_legend_handles_labels()
handles.append(plt.Line2D([], [], color=INK, lw=1.1, ls=":")); labels.append("Same system, pooled training (reference)")
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
if SMOKE:
    fig.savefig(N11 / "fig_rev_lodo_fewshot.png", dpi=120); print("smoke figure written to", N11)
else:
    save(fig, "fig_rev_lodo_fewshot")
