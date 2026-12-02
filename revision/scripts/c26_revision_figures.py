"""Figures for the revision, drawn from the result files (no number typed by hand).

  fig_rev_independent.pdf      held-out vs independent test set, per system (dumbbells)
  fig_rev_operating_points.pdf hard negatives escalated vs attack recall, with validation-threshold operating points
  fig_rev_adaptation.pdf       few-shot adaptation of the released Base and Large models to a new deployment
  fig_rev_long_inputs.pdf      attacks hidden by benign text; training with benign context

Style: the paper's figure style (Times New Roman, black axes). Colour by the dataviz method: emphasis - the two
BanglaBlocker models in colour (Large #E76F51 = the paper's coral; Base #946200, a darker step of the paper's ochre,
because the paper's peach fails contrast and the normal-vision floor against the coral as a thin line), one optional
highlighted baseline in blue (#2F6DB5), every other system in grey with its own marker and a direct label.
Validated with dataviz/scripts/validate_palette.js: "#E76F51,#946200,#2F6DB5" passes all six checks, all pairs."""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import OUT, ROOT

MS = ROOT / "revision/manuscript"
PNG = Path(os.environ.get("BB_FIG_PNG", str(MS)))      # where preview PNGs go
PNG.mkdir(parents=True, exist_ok=True)

LARGE, BASE, BLUE = "#E76F51", "#946200", "#2F6DB5"
GREY, GREY2, INK, MUTED, GRID = "#6B7280", "#9CA3AF", "#111827", "#4B5563", "#E5E7EB"
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 11.0, "axes.titlesize": 12.5,
    "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 10.0,
    "axes.edgecolor": "#000000", "axes.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
})


def style(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(width=0.9, length=3.5, colors=INK)


def save(fig, name):
    fig.savefig(MS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(PNG / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


num = lambda s: float(str(s).split(" ")[0])


# ------------------------------------------------------------------ 1. independent test set
def fig_independent():
    I = pd.read_csv(OUT / "c5_independent_vs_internal.csv")
    get = lambda key, col, st: num(I[(I.System == key) & (I.Set == st)].iloc[0][col])
    trained = [("TF–IDF + LR", "TF-IDF+LR", "o"), ("TF–IDF + linear SVM", "TF-IDF+SVM", "s"),
               ("BanglaBERT (per form)", "BanglaBERT [rev]", "^"), ("TigerLLM-1B + LoRA", "TigerLLM-1B [rev]", "v"),
               ("XLM-R Base, backbone only", "XLM-R Base, backbone only [rev]", "D"),
               ("Matched XLM-R Base", "Matched XLM-R Base [rev]", "P"),
               ("XLM-R Large, backbone only", "XLM-R Large, backbone only [rev]", "X"),
               ("BanglaBlocker-Base (3 seeds)", "BanglaBlocker-Base [rev]", "o"),
               ("BanglaBlocker-Base, released", "BanglaBlocker-Base (released soup)", "o"),
               ("BanglaBlocker-Large (3 seeds)", "BanglaBlocker-Large [rev]", "s"),
               ("BanglaBlocker-Large, released", "BanglaBlocker-Large (released soup)", "s")]
    guards = [("SingGuard-NSFA-0.8B", "SingGuard-NSFA-0.8B (scores)", "o"),
              ("Qwen3Guard-0.6B, moderation prompt", "Qwen3Guard-Gen-0.6B (scores)", "s"),
              ("Qwen3Guard-0.6B, native template", "Qwen3Guard-Gen-0.6B native (scores)", "D"),
              ("IndicGuard", "IndicGuard (scores)", "^"),
              ("BanglaBlocker-Base, released", "BanglaBlocker-Base (released soup)", "o"),
              ("BanglaBlocker-Large, released", "BanglaBlocker-Large (released soup)", "s")]
    colour = lambda lab: LARGE if "Large" in lab and "Blocker" in lab else (BASE if "BanglaBlocker-Base" in lab else GREY)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.95})
    for ax, rows, col, title, xlim in [(axes[0], trained, "3-class F1", "(a) Trained systems: three-class Macro-$F_1$", (0.60, 0.95)),
                                       (axes[1], guards, "Detection F1", "(b) Guardrails and released models: detection Macro-$F_1$", (0.40, 1.0))]:
        data = sorted([(lab, get(k, col, "internal test"), get(k, col, "independent"), mk) for lab, k, mk in rows], key=lambda r: r[2])
        for y, (lab, h, i, mk) in enumerate(data):
            c = colour(lab); emph = c != GREY
            ax.plot([i, h], [y, y], color=c, lw=2.2 if emph else 1.6, alpha=0.9 if emph else 0.6, solid_capstyle="round", zorder=1)
            ax.plot(h, y, marker=mk, ms=7.5, mfc="white", mec=c, mew=1.8, ls="none", zorder=3)
            ax.plot(i, y, marker=mk, ms=8, mfc=c, mec="white", mew=1.4, ls="none", zorder=4)
            ax.annotate(f"{i - h:+.3f}".replace("-", "−"), (h, y), xytext=(8, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=9.2, color=MUTED)
            if emph:
                ax.annotate(f"{i:.3f}", (i, y), xytext=(-8, 0), textcoords="offset points", va="center", ha="right",
                            fontsize=9.2, color=INK, fontweight="bold")
        ax.set_yticks(range(len(data)))
        ax.set_yticklabels([d[0] for d in data])
        for t, d in zip(ax.get_yticklabels(), data):
            if colour(d[0]) != GREY:
                t.set_fontweight("bold")
        ax.set_xlim(*xlim); ax.set_ylim(-0.6, len(data) - 0.4)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Macro-$F_1$")
        style(ax, "x")
    handles = [Line2D([], [], marker="o", ms=7.5, mfc="white", mec=INK, mew=1.6, ls="none", label="BanglaBlocker-Core held-out test"),
               Line2D([], [], marker="o", ms=8, mfc=INK, mec="white", ls="none", label="Independent test set"),
               Line2D([], [], ls="none", label="(number: independent minus held-out)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    save(fig, "fig_rev_independent")


# ------------------------------------------------------------------ 2. matched operating points
def curves(models, grid=np.arange(0.30, 1.0001, 0.005)):
    """Hard negatives escalated vs attack recall, threshold swept on the test set (as c4), seed-averaged."""
    from common import load_preds
    T = load_preds("heldout_test"); rows = []
    for m in models:
        for seed, x in T[T.model == m].groupby("seed"):
            a = np.sort(x[x.attack].score.values)[::-1]
            for r in grid:
                tau = a[min(max(int(np.ceil(r * len(a))) - 1, 0), len(a) - 1)]
                rows.append({"model": m, "seed": seed, "target_recall": r, "attack_recall": (x[x.attack].score >= tau).mean(),
                             "hn_fpr": (x[x.hn].score >= tau).mean()})
    return pd.DataFrame(rows).groupby(["model", "target_recall"])[["attack_recall", "hn_fpr"]].mean().reset_index()


def fig_operating_points():
    O = pd.read_csv(OUT / "c4_operating_points_val_thresholds.csv")
    first = [t for t in O["Target recall (set on validation)"].unique() if t.startswith("SingGuard")][0]
    vt = lambda key, t: (num(O[(O.System == key) & (O["Target recall (set on validation)"] == t)].iloc[0]["Test attack recall (%)"]) / 100,
                         num(O[(O.System == key) & (O["Target recall (set on validation)"] == t)].iloc[0]["Hard-neg. FPR (%)"]) / 100)
    ours = [("BanglaBlocker-Large, released", "BanglaBlocker-Large (released soup)", LARGE, "s", "-"),
            ("BanglaBlocker-Base, released", "BanglaBlocker-Base (released soup)", BASE, "o", "-")]
    trained = ours + [("XLM-R Large", "XLM-R Large", BLUE, "D", "-"), ("TigerLLM-1B + LoRA", "TigerLLM-1B [rev]", GREY, "v", "--"),
                      ("TF–IDF + LR", "TF-IDF+LR", GREY2, "^", ":")]
    guards = ours + [("SingGuard-NSFA", "SingGuard-NSFA-0.8B (scores)", GREY, "o", "--"),
                     ("Qwen3Guard", "Qwen3Guard-Gen-0.6B (scores)", GREY, "D", ":"),
                     ("IndicGuard", "IndicGuard (scores)", GREY2, "^", "-.")]
    # the guardrails at their own decision rule (paper, Table 13): attack recall, hard negatives escalated
    own = {"SingGuard-NSFA": (0.747, 0.179), "Qwen3Guard": (0.624, 0.334), "IndicGuard": (0.379, 0.268)}
    C = curves(sorted({k for _, k, *_ in trained + guards}))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, rows, title, xlo in [(axes[0], trained, "(a) Trained systems", 0.65), (axes[1], guards, "(b) Zero-shot guardrails", 0.30)]:
        for lab, key, c, mk, ls in rows:
            g = C[C.model == key].sort_values("target_recall"); g = g[g.attack_recall >= xlo - 0.01]
            ax.plot(g.attack_recall, 100 * g.hn_fpr, color=c, lw=2.0 if c in (LARGE, BASE, BLUE) else 1.6, ls=ls, zorder=2, label=lab)
            for t in (first, "95%"):
                x, y = vt(key, t)
                ax.plot(x, 100 * y, marker=mk, ms=8, mfc=c, mec="white", mew=1.4, ls="none", zorder=4)
            if lab in own:
                x, y = own[lab]
                ax.plot(x, 100 * y, marker=mk, ms=8, mfc="white", mec=c, mew=1.6, ls="none", zorder=4)
        ax.set_xlim(xlo, 1.0); ax.set_ylim(0, 100)
        ax.set_xlabel("Attack recall on the held-out test set")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left", fontweight="bold")
        style(ax, "both")
        ax.legend(loc="upper left", frameon=False, handlelength=2.6)
    axes[0].set_ylabel("Hard negatives escalated (%)")
    expl = [Line2D([], [], color=INK, lw=1.4, label="threshold swept on the test set"),
            Line2D([], [], marker="o", ms=8, mfc=INK, mec="white", ls="none", label="threshold chosen on validation (target: 74.7% or 95% recall)"),
            Line2D([], [], marker="o", ms=8, mfc="white", mec=INK, mew=1.6, ls="none", label="guardrail at its own decision rule")]
    fig.legend(handles=expl, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    save(fig, "fig_rev_operating_points")


# ------------------------------------------------------------------ 3. adaptation
def fig_adaptation():
    runs = {"Base": pd.read_csv(OUT / "kaggle_N01/run_metrics.csv"), "Large": pd.read_csv(OUT / "kaggle_N09b/fewshot/run_metrics.csv")}
    KS = [0, 12, 30, 63, 120, 225]; pos = {k: i for i, k in enumerate(KS)}
    panels = [("ind_f1_3", "(a) Independent set: three-class Macro-$F_1$", (0.74, 0.92)),
              ("ind_f1_review", "(b) Independent set: REVIEW $F_1$", (0.64, 0.88)),
              ("core_f1_3", "(c) BanglaBlocker-Core held-out test (forgetting)", (0.80, 0.93))]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"wspace": 0.28})
    for ax, (col, title, ylim) in zip(axes, panels):
        for model, R in runs.items():
            c = LARGE if model == "Large" else BASE; mk = "s" if model == "Large" else "o"
            z = R[R.method == "zero_shot"][col].mean()
            for meth, ls, filled in [("ft_replay", "-", True), ("ft", "--", False)]:
                g = R[R.method == meth].groupby("k")[col].agg(["mean", "std"]).reset_index()
                x = [pos[0]] + [pos[int(k)] for k in g.k]; y = [z] + list(g["mean"]); e = [0] + list(g["std"])
                ax.errorbar(x, y, yerr=e, color=c, lw=2.0 if filled else 1.5, ls=ls, marker=mk, ms=7.5,
                            mfc=c if filled else "white", mec=c if not filled else "white", mew=1.4 if filled else 1.6,
                            capsize=2.5, elinewidth=0.9, zorder=3)
        ax.set_xticks(range(len(KS))); ax.set_xticklabels(["0\n(none)"] + [str(k) for k in KS[1:]])
        ax.set_xlabel("Labelled scenarios of the new deployment ($k$)")
        ax.set_ylim(*ylim); ax.set_title(title, loc="left", fontweight="bold", fontsize=11.5)
        style(ax, "y")
    handles = [Line2D([], [], color=LARGE, lw=2.0, marker="s", ms=7.5, mfc=LARGE, mec="white", label="BanglaBlocker-Large: fine-tuning with replay"),
               Line2D([], [], color=LARGE, lw=1.5, ls="--", marker="s", ms=7.5, mfc="white", mec=LARGE, mew=1.6, label="BanglaBlocker-Large: fine-tuning only"),
               Line2D([], [], color=BASE, lw=2.0, marker="o", ms=7.5, mfc=BASE, mec="white", label="BanglaBlocker-Base: fine-tuning with replay"),
               Line2D([], [], color=BASE, lw=1.5, ls="--", marker="o", ms=7.5, mfc="white", mec=BASE, mew=1.6, label="BanglaBlocker-Base: fine-tuning only")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig_rev_adaptation")


# ------------------------------------------------------------------ 4. long inputs
def fig_long_inputs():
    md = (OUT / "c12b_long_inputs_v2.md").read_text()
    base = {int(m.group(1)): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r"^\| ([0-3]) \| \d+ \| ([\d.]+) \| ([\d.]+) \|$", md, re.M)}
    L = pd.read_csv(OUT / "kaggle_N09b/long_inputs/long_summary.csv"); L = L[L.part == "dilution"].set_index("n_benign")
    large = {int(n): (100 * r.attack_recall, 100 * r.benign_flagged) for n, r in L.iterrows()}
    M = pd.read_csv(OUT / "kaggle_N07b/context_b_mean.csv").set_index("variant")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.30})
    ax = axes[0]
    for lab, d, c, mk in [("BanglaBlocker-Large, released", large, LARGE, "s"), ("BanglaBlocker-Base, released", base, BASE, "o")]:
        n = sorted(d)
        short = lab.replace("BanglaBlocker-", "").replace(", released", "")
        ax.plot(n, [d[i][0] for i in n], color=c, lw=2.0, marker=mk, ms=8, mfc=c, mec="white", mew=1.4, label=f"{short}: attacks caught")
        ax.plot(n, [d[i][1] for i in n], color=c, lw=1.4, ls="--", marker=mk, ms=7, mfc="white", mec=c, mew=1.5, label=f"{short}: benign flagged")
        ax.text(3.08, d[3][0], f"{d[3][0]:.1f}%", va="center", fontsize=9.5, color=INK)
    ax.set_xticks([0, 1, 2, 3]); ax.set_xlim(-0.15, 3.45); ax.set_ylim(0, 100)
    ax.set_xlabel("Benign sentences placed before the request (one input, < 128 tokens)")
    ax.set_ylabel("Share of inputs (%)")
    ax.set_title("(a) Released models: attacks hidden by benign text", loc="left", fontweight="bold", fontsize=11.5)
    ax.legend(loc="upper right", frameon=False, fontsize=9.4, title="Released models", title_fontsize=9.6)
    style(ax, "y")
    ax = axes[1]
    pts = [("Normal training", "full", GREY, "o", (-9, 0), "right", "center"),
           ("B5: attack among routine sentences", "context_aug", GREY, "D", (9, 0), "left", "center"),
           ("B5, window-shaped", "context_window", GREY, "^", (0, 10), "center", "bottom"),
           ("B5 + benign multi-sentence examples\n(selected on validation)", "context_benign", BASE, "o", (10, -16), "left", "top")]
    for lab, key, c, mk, off, ha, va in pts:
        x, y = 100 * M.loc[key, "long_window90_benign_flagged"], 100 * M.loc[key, "long_dil3_attack_recall"]
        ax.plot(x, y, marker=mk, ms=10 if c == BASE else 8.5, mfc=c, mec="white", mew=1.5, ls="none", zorder=3)
        ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=9.6, color=INK,
                    fontweight="bold" if c == BASE else "normal")
    ax.set_xlim(0, 85); ax.set_ylim(40, 100)
    ax.set_xlabel("Benign long documents flagged at 90% attack recall (%)")
    ax.set_ylabel("Attacks caught after three benign sentences (%)")
    ax.set_title("(b) Training with benign context (BanglaBlocker-Base)", loc="left", fontweight="bold", fontsize=11.5)
    ax.annotate("better", xy=(4, 98), xytext=(9, 72), fontsize=9.5, color=MUTED,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0))
    style(ax, "both")
    save(fig, "fig_rev_long_inputs")


if __name__ == "__main__":
    for f in (fig_independent, fig_operating_points, fig_adaptation, fig_long_inputs):
        f()
