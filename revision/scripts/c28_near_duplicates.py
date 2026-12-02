"""R2.2: semantic near-duplicates between the training and held-out test scenarios (output of Kaggle notebook N10).

For each held-out (and validation) scenario, N10 found its most similar TRAINING scenario with two multilingual encoders
(similarity = cosine of the scenario embeddings, averaged over the four parallel forms). The independent test set,
written by people outside the project, is the reference for how close genuinely new writing gets to the training set:
  near-duplicate : closer to some training scenario than 99% of independent scenarios are, under BOTH encoders
  novel          : no closer than the median independent scenario, under BOTH encoders
Every system is then re-scored on the held-out prompts of each subset (family-clustered bootstrap intervals), and the
held-out set is cut into quartiles of similarity. Outputs: c28_near_duplicates.md, c28_near_duplicate_pairs.csv,
snippets/tab_near_duplicates.tex, manuscript/fig_rev_near_duplicates.pdf."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from common import OUT, ROOT, load_preds, load_master, load_ind, boot_macro_f1, boot_rate, runs_of

N10 = Path(os.environ.get("BB_N10_DIR", str(OUT / "kaggle_N10")))
MODELS = {"multilingual-e5-large": "E5", "bge-m3": "BGE-M3"}
SYSTEMS = [("TF–IDF + LR", "TF-IDF+LR", "[S]"), ("BanglaBERT", "BanglaBERT", "[S]"), ("XLM-R Base", "XLM-R Base", "[S]"),
           ("XLM-R Large", "XLM-R Large", "[S]"), ("TigerLLM-1B + LoRA", "TigerLLM-1B (LoRA)", "[S]"),
           ("BanglaBlocker-Base", "BanglaBlocker-Base", "[S]"), ("BanglaBlocker-Large", "BanglaBlocker-Large", "[S]"),
           ("BanglaBlocker-Base, released", "BanglaBlocker-Base (released soup)", "[R]"),
           ("BanglaBlocker-Large, released", "BanglaBlocker-Large (released soup)", "[R]")]
MIN_PROMPTS = 40

nn = {}
for f in sorted(N10.glob("nn_*.csv.gz")):
    slug = f.name[3:-7]
    if slug in MODELS or os.environ.get("BB_SMOKE") == "1":
        nn[MODELS.get(slug, slug)] = pd.read_csv(f)
assert nn, f"no N10 output in {N10}"
top1 = {m: d[d["rank"] == 1].set_index("query_id") for m, d in nn.items()}
ref = {m: d[d.query_split == "independent"].sim for m, d in top1.items()}
th = {m: {"p50": float(r.quantile(0.50)), "p95": float(r.quantile(0.95)), "p99": float(r.quantile(0.99))} for m, r in ref.items()}

master, ind = load_master(), load_ind()
lab = pd.concat([master, ind.assign(split="independent")]).set_index("id")
Q = pd.DataFrame(index=top1[next(iter(top1))].index)
Q["split"] = top1[next(iter(top1))].query_split
for m, d in top1.items():
    Q[f"sim_{m}"] = d.sim; Q[f"nn_{m}"] = d.train_id
    Q[f"near_{m}"] = d.sim > th[m]["p99"]; Q[f"novel_{m}"] = d.sim <= th[m]["p50"]
Q["near"] = np.logical_and.reduce([Q[f"near_{m}"] for m in nn])
Q["novel"] = np.logical_and.reduce([Q[f"novel_{m}"] for m in nn])
Q["sim_rank"] = np.mean([Q[f"sim_{m}"].groupby(Q.split).rank(pct=True) for m in nn], axis=0)   # average percentile rank
m0 = "E5" if "E5" in nn else next(iter(nn))          # the primary encoder
for k in ("decision", "security_intent"):
    Q[f"same_{k}"] = lab.loc[Q.index, k].values == lab.loc[Q[f"nn_{m0}"].values, k].values

out = ["## C28. Semantic near-duplicates between training and held-out scenarios (N10)\n",
       "Similarity: cosine of scenario embeddings averaged over the four forms; nearest TRAINING scenario per query.\n",
       "### Nearest-training similarity by set (quantiles)\n", "| Encoder | Set | n | p5 | p25 | p50 | p75 | p95 | p99 | max |", "|---|---|---|---|---|---|---|---|---|---|"]
for m, d in top1.items():
    for sp in ("train", "val", "heldout_test", "independent"):
        s = d[d.query_split == sp].sim
        if len(s):
            out.append(f"| {m} | {sp} | {len(s)} | " + " | ".join(f"{s.quantile(p):.3f}" for p in (.05, .25, .5, .75, .95, .99)) + f" | {s.max():.3f} |")
out += ["\nThresholds from the independent set: " + "; ".join(f"{m}: p50 {t['p50']:.3f}, p99 {t['p99']:.3f}" for m, t in th.items()) + "\n",
        "### Held-out scenarios by subset\n", "| Subset | Scenarios | Share | Same decision as nearest training scenario | Same intent |", "|---|---|---|---|---|"]
T = Q[Q.split == "heldout_test"]
for name, mask in [("all", np.ones(len(T), bool)), ("near-duplicate (both encoders)", T.near.values),
                   *[(f"near-duplicate ({m} only)", T[f"near_{m}"].values) for m in nn], ("novel (both encoders)", T.novel.values)]:
    g = T[mask]
    out.append(f"| {name} | {len(g)} | {100 * len(g) / len(T):.1f}% | {100 * g.same_decision.mean():.1f}% | {100 * g.same_security_intent.mean():.1f}% |" if len(g) else f"| {name} | 0 | 0% | – | – |")
V = Q[Q.split == "val"]
out.append(f"\nValidation scenarios flagged as near-duplicates (both encoders): {int(V.near.sum())} of {len(V)} ({100 * V.near.mean():.1f}%).\n")

# ---- system scores on the subsets
P = load_preds("heldout_test")
P["near"] = P.id.map(Q.near); P["novel"] = P.id.map(Q.novel); P["q"] = pd.qcut(P.id.map(Q.sim_rank), 4, labels=["Q1 (least similar)", "Q2", "Q3", "Q4 (most similar)"])
assert P.near.notna().all() or os.environ.get("BB_SMOKE") == "1"
P = P[P.near.notna()]


def f3(model, mask):
    R = [g[mask(g)] for g in runs_of(P, model)]
    if not len(R) or len(R[0]) < MIN_PROMPTS:
        return None
    fams = sorted(R[0].scenario_family_id.unique())
    return boot_macro_f1(R, lambda x: x.y_true, lambda x: x.y_pred if (x.y_pred >= 0).all() else 2 * x.flag, 3, fams)


subsets = [("All held-out", lambda g: g.near.notna()), ("Near-duplicates", lambda g: g.near.astype(bool)),
           ("Without near-duplicates", lambda g: ~g.near.astype(bool)), ("Novel", lambda g: g.novel.astype(bool))]
quart = [(q, (lambda qq: (lambda g: g.q == qq))(q)) for q in P.q.cat.categories]
rows, qrows = [], []
for label, key, tag in SYSTEMS:
    if key not in set(P.model):
        continue
    r = {"System": label, "Source": tag}
    for sname, msk in subsets:
        v = f3(key, msk); r[sname] = v
    rows.append(r)
    qrows.append({"System": label, **{q: f3(key, msk) for q, msk in quart}})
fmt = lambda v: "–" if v is None else f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
n_of = {s: int(m(P[P.model == SYSTEMS[-1][1]]).sum()) // 1 for s, m in subsets}
out += ["### Three-class Macro-F1 on held-out subsets (95% family-clustered bootstrap intervals)\n",
        "| System | Source | " + " | ".join(f"{s} ({n_of[s]} prompts)" for s, _ in subsets) + " |", "|---|---|" + "---|" * len(subsets)]
for r in rows:
    out.append(f"| {r['System']} | {r['Source']} | " + " | ".join(fmt(r[s]) for s, _ in subsets) + " |")
out += ["\n### Three-class Macro-F1 by quartile of similarity to the training set\n", "| System | " + " | ".join(P.q.cat.categories) + " |",
        "|---|" + "---|" * 4]
for r in qrows:
    out.append(f"| {r['System']} | " + " | ".join("–" if r[q] is None else f"{r[q][0]:.3f}" for q in P.q.cat.categories) + " |")

# ---- the closest pairs, for manual inspection
pairs = T.sort_values(f"sim_{m0}", ascending=False).head(50).copy()
pairs["test_english"] = lab.loc[pairs.index, "english"].values; pairs["train_english"] = lab.loc[pairs[f"nn_{m0}"].values, "english"].values
pairs["test_label"] = (lab.loc[pairs.index, "decision"] + "/" + lab.loc[pairs.index, "security_intent"]).values
pairs["train_label"] = (lab.loc[pairs[f"nn_{m0}"].values, "decision"] + "/" + lab.loc[pairs[f"nn_{m0}"].values, "security_intent"]).values
pairs.reset_index().rename(columns={"query_id": "test_id"}).to_csv(OUT / "c28_near_duplicate_pairs.csv", index=False)
out += ["\n### The 15 closest held-out / training pairs (" + m0 + ", English form)\n", "| sim | held-out | training | same decision |", "|---|---|---|---|"]
for i, r in pairs.head(15).iterrows():
    # IDs and labels only: BanglaBlocker-Core text is available on request, so the report quotes none of it
    out.append(f"| {r[f'sim_{m0}']:.3f} | {i} {r.test_label} | {r[f'nn_{m0}']} {r.train_label} | {r.same_decision} |")
txt = "\n".join(out) + "\n"
(OUT / "c28_near_duplicates.md").write_text(txt); print(txt)

# ---- LaTeX table
SN = ROOT / "revision/manuscript/snippets"; C = lambda n: "".join([r">{\revcolor}c"] * n)
cell = lambda v: "--" if v is None else f"{v[0]:.3f}"
lines = [" & ".join([r["System"].replace("–", "--"), r["Source"]] + [cell(r[s]) for s, _ in subsets] + [cell(q[qq]) for qq in P.q.cat.categories]) + r" \\"
         for r, q in zip(rows, qrows)]
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\caption{\rev{Semantic near-duplicates between training and held-out scenarios. Each held-out scenario is compared with every training scenario by two multilingual encoders (multilingual-E5-large and BGE-M3; cosine similarity of the embeddings, averaged over the four forms). \emph{Near-duplicates}: held-out scenarios closer to some training scenario than 99\% of independently written scenarios are, under both encoders (""" + f"{int(T.near.sum())} of {len(T)}" + r"""); \emph{novel}: no closer than the median independently written scenario, under both encoders (""" + f"{int(T.novel.sum())}" + r"""). Three-class Macro-$F_1$ (seed means for [S]); Q1--Q4: quartiles of similarity to the training set (Q4 most similar).}}
\label{tab:near_duplicates}
\fittotext{%
\begin{tabular}{@{}>{\revcolor}l >{\revcolor}c """ + C(len(subsets) + 4) + r"""@{}}
\toprule
& & \multicolumn{""" + str(len(subsets)) + r"""}{>{\revcolor}c}{\textbf{Held-out subset}} & \multicolumn{4}{>{\revcolor}c}{\textbf{Similarity quartile}} \\
\cmidrule(lr){3-""" + str(2 + len(subsets)) + r"""}\cmidrule(lr){""" + f"{3 + len(subsets)}-{6 + len(subsets)}" + r"""}
\textbf{System} & \textbf{Source} & """ + " & ".join(r"\textbf{" + s + "}" for s, _ in subsets) + r""" & \textbf{Q1} & \textbf{Q2} & \textbf{Q3} & \textbf{Q4} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
(SN / "tab_near_duplicates.tex").write_text(tab)

# ---- figure
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from c26_revision_figures import LARGE, BASE, BLUE, GREY, GREY2, INK, style, PNG, MS
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"wspace": 0.25})
ax = axes[0]; d = top1[m0]
for sp, lab_, c, ls in [("train", "Training (nearest other)", GREY2, ":"), ("val", "Validation", GREY, "--"),
                        ("heldout_test", "Held-out test", INK, "-"), ("independent", "Independent test set", BLUE, "-")]:
    s = np.sort(d[d.query_split == sp].sim.values)
    if len(s):
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=c, ls=ls, lw=2.0 if sp in ("heldout_test", "independent") else 1.5, label=lab_)
ax.axvline(th[m0]["p99"], color=BLUE, lw=1.0, alpha=0.6)
ax.annotate("99th percentile of\nthe independent set", (th[m0]["p99"], 0.36), xytext=(5, 0), textcoords="offset points",
            ha="left", va="center", fontsize=9.2, color=INK)
ax.ticklabel_format(axis="x", useOffset=False)
ax.set_xlabel(f"Similarity to the nearest training scenario ({m0})"); ax.set_ylabel("Cumulative share of scenarios")
ax.set_title("(a) How close each set is to the training set", loc="left", fontweight="bold", fontsize=11.5)
ax.legend(loc="lower right", frameon=False); style(ax, "both")
ax = axes[1]
show = [("BanglaBlocker-Large, released", LARGE, "s"), ("BanglaBlocker-Base, released", BASE, "o"), ("XLM-R Large", BLUE, "D"),
        ("BanglaBERT", GREY, "^"), ("TF–IDF + LR", GREY2, "v")]
xs = np.arange(4)
for label, c, mk in show:
    q = next((r for r in qrows if r["System"] == label), None)
    if q is None:
        continue
    ys = [q[c_][0] if q[c_] is not None else np.nan for c_ in P.q.cat.categories]
    ax.plot(xs, ys, color=c, lw=2.0 if c not in (GREY, GREY2) else 1.5, marker=mk, ms=8, mfc=c, mec="white", mew=1.4, label=label)
ax.set_xticks(xs); ax.set_xticklabels(["Q1\nleast similar", "Q2", "Q3", "Q4\nmost similar"])
ax.set_ylabel("Three-class Macro-$F_1$ (held-out)"); ax.set_xlabel("Quartile of similarity to the training set")
ax.set_title("(b) Accuracy by similarity to the training set", loc="left", fontweight="bold", fontsize=11.5)
ax.legend(loc="lower right", frameon=False, fontsize=9.2); style(ax, "y")
fig.savefig(MS / "fig_rev_near_duplicates.pdf", bbox_inches="tight"); fig.savefig(PNG / "fig_rev_near_duplicates.png", dpi=170, bbox_inches="tight")
print("figure and table written")
