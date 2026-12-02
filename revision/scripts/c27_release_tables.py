"""Tables for the released models (no number typed by hand):
  snippets/tab_adaptation.tex  full adaptation study, released Base (N01) and released Large (N09b)
  snippets/tab_latency.tex     end-to-end latency, released Base (N04) and released Large (N09b)
  snippets/tab_release.tex     the two released checkpoints side by side
Sources: c5 (held-out/independent), c4 (operating points), N01/N09b run_metrics, N04/N09b latency, c10 + N09b policy,
c12b + N09b long inputs, the Base package's eval_results.json and N09a's soup_metrics.json (calibration, perturbations)."""
import json
import re
import numpy as np
import pandas as pd
from common import OUT, ROOT

SN = ROOT / "revision/manuscript/snippets"
C = lambda n: "".join([r">{\revcolor}c"] * n)
num = lambda s: float(str(s).split(" ")[0])
minus = lambda s: s.replace("-", "$-$")

RUNS = {"Base": pd.read_csv(OUT / "kaggle_N01/run_metrics.csv"), "Large": pd.read_csv(OUT / "kaggle_N09b/fewshot/run_metrics.csv")}


def adapt_stats(R, method, budget, col="ind_f1_3"):
    z = R[R.method == "zero_shot"].set_index(["budget", "repeat"])
    x = R[(R.method == method) & (R.budget == budget)].set_index(["budget", "repeat"])
    d = x[col] - z.loc[x.index][col]
    return x, z.loc[x.index], d


# ------------------------------------------------------------------ full adaptation table
rows = []
for model in ("Base", "Large"):
    R = RUNS[model]
    for b in sorted(R[R.method == "ft_replay"].budget.unique()):
        xr, z0, dr = adapt_stats(R, "ft_replay", b)
        xf, _, df = adapt_stats(R, "ft", b)
        k = int(xr.k.mean())
        sc = R[(R.method == "xlmr_scratch") & (R.budget == b)]
        cells = [f"BanglaBlocker-{model}" if b == sorted(R[R.method == 'ft_replay'].budget.unique())[0] else "", f"{k}",
                 f"{z0.ind_f1_3.mean():.3f}",
                 f"{xr.ind_f1_3.mean():.3f} $\\pm$ {xr.ind_f1_3.std():.3f}", minus(f"{100 * dr.mean():+.1f} ({int((dr > 0).sum())}/{len(dr)})"),
                 f"{xr.ind_f1_review.mean():.3f}", f"{100 * xr.ind_hn_fpr.mean():.1f}", f"{xr.core_f1_3.mean():.3f}",
                 f"{xf.ind_f1_3.mean():.3f} $\\pm$ {xf.ind_f1_3.std():.3f}", minus(f"{100 * df.mean():+.1f} ({int((df > 0).sum())}/{len(df)})"),
                 f"{xf.core_f1_3.mean():.3f}",
                 f"{sc.ind_f1_3.mean():.3f}" if len(sc) else "--"]
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\midrule")
rows = rows[:-1]
z_core = {m: RUNS[m][RUNS[m].method == "zero_shot"].core_f1_3.mean() for m in RUNS}
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.4pt}
\caption{\rev{Customising the released models to a new deployment [V]. Each released checkpoint [R] is fine-tuned on $k$ labelled scenarios (all four forms) of the independent test set, whose \textsc{Review} policy differs from BanglaBlocker-Core's, and scored on its remaining scenarios; five random draws per $k$, stratified by domain and decision, the same draws for both models; mean (and SD) over draws. \emph{Replay}: every batch also contains as many BanglaBlocker-Core training scenarios. $\Delta$: change in three-class Macro-$F_1$ against no adaptation on the same remaining scenarios, in points (draws that improved). Hard neg.: share of the remaining hard-negative prompts escalated. Core: three-class $F_1$ on the BanglaBlocker-Core held-out test set (before adaptation: """ + f"{z_core['Base']:.3f} Base, {z_core['Large']:.3f} Large" + r"""), which shows forgetting. \emph{From scratch}: plain XLM-R Base trained on the same $k$ scenarios. Settings fixed in advance: 10 epochs (at least 40 steps), batches of 8 scenarios, learning rates $2\times10^{-5}$ (encoder) and $10^{-4}$ (heads), decision plus 0.5 intent cross-entropy; gradient checkpointing for Large. Large was run for $k\le63$.}}
\label{tab:adaptation}
\fittotext{%
\begin{tabular}{@{}>{\revcolor}l """ + C(11) + r"""@{}}
\toprule
& & \textbf{No adaptation} & \multicolumn{5}{>{\revcolor}c}{\textbf{Fine-tuning with replay}} & \multicolumn{3}{>{\revcolor}c}{\textbf{Fine-tuning only}} & \textbf{From scratch} \\
\cmidrule(lr){3-3}\cmidrule(lr){4-8}\cmidrule(lr){9-11}\cmidrule(lr){12-12}
\textbf{Model} & $k$ & \textbf{3-class $F_1$} & \textbf{3-class $F_1$} & \textbf{$\Delta$} & \textbf{\textsc{Review} $F_1$} & \textbf{Hard neg.\ (\%)} & \textbf{Core $F_1$} & \textbf{3-class $F_1$} & \textbf{$\Delta$} & \textbf{Core $F_1$} & \textbf{3-class $F_1$} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
(SN / "tab_adaptation.tex").write_text(tab)

# ------------------------------------------------------------------ latency, both released models
LB = pd.read_csv(OUT / "kaggle_N04/latency.csv"); LL = pd.read_csv(OUT / "kaggle_N09b/latency/latency.csv")
MB = json.load(open(OUT / "kaggle_N04/latency_meta.json")); ML = json.load(open(OUT / "kaggle_N09b/latency/latency_meta.json"))
def lat(L, dev, tok, what="p50_ms"):
    x = L[L.device.str.startswith(dev) & (L.measure == "end-to-end") & (L.tokens == tok)]
    return x.iloc[0][what] if len(x) else None
rows = []
for tok in (16, 32, 64, 128, 256, 512, 1024):
    w = LB[(LB.measure == "end-to-end") & (LB.tokens == tok)].iloc[0].windows
    f = lambda v: "--" if v is None else f"{v:.1f}"
    gpu = lambda L: f"{lat(L, 'Tesla', tok):.1f} / {lat(L, 'Tesla', tok, 'p95_ms'):.1f}"
    rows.append(" & ".join([f"{tok:,}", f"{int(w)}", gpu(LB), gpu(LL), f(lat(LB, "CPU, FP32", tok)), f(lat(LL, "CPU, FP32", tok)),
                            f(lat(LB, "CPU, dynamic", tok)), f(lat(LL, "CPU, dynamic", tok))]) + r" \\")
fwd = lambda L: L[L.measure.str.startswith("model forward")].iloc[0].p50_ms
tab = r"""\begin{table*}[t]
\centering
\small
\caption{\rev{End-to-end latency of one request with the released checkpoints [R] (median of 200 timed requests on the GPU and 50 on the CPU, after warm-up; batch size 1; normalisation, tokenisation, forward pass(es), softmax, and routing). Windows: number of 128-token windows (stride 64), processed as one batch. Model forward alone, short prompt: """ + f"{fwd(LB):.1f}\\,ms (Base) and {fwd(LL):.1f}\\,ms (Large). Peak inference memory {MB['peak_inference_memory_mb']:,} and {ML['peak_inference_memory_mb']:,}\\,MB; batches of 32 short requests: {MB['batch32_requests_per_s']:,} and {ML['batch32_requests_per_s']:,} requests per second. Dynamic INT8 quantisation of the encoder keeps {100 * MB['int8_decision_agreement']:.1f}\\% (Base) and {100 * ML['int8_decision_agreement']:.1f}\\% (Large) of the FP32 decisions." + r"""}}
\label{tab:latency}
\fittotext{%
\begin{tabular}{@{}>{\revcolor}r >{\revcolor}c """ + C(6) + r"""@{}}
\toprule
& & \multicolumn{2}{>{\revcolor}c}{\textbf{Tesla T4, FP16: p50 / p95 (ms)}} & \multicolumn{2}{>{\revcolor}c}{\textbf{CPU, FP32: p50 (ms)}} & \multicolumn{2}{>{\revcolor}c}{\textbf{CPU, INT8: p50 (ms)}} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
\textbf{Tokens} & \textbf{Windows} & \textbf{Base} & \textbf{Large} & \textbf{Base} & \textbf{Large} & \textbf{Base} & \textbf{Large} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
(SN / "tab_latency.tex").write_text(tab)

# ------------------------------------------------------------------ the two released models side by side
I = pd.read_csv(OUT / "c5_independent_vs_internal.csv")
O = pd.read_csv(OUT / "c4_operating_points_val_thresholds.csv")
first = [t for t in O["Target recall (set on validation)"].unique() if t.startswith("SingGuard")][0]
KEY = {"Base": "BanglaBlocker-Base (released soup)", "Large": "BanglaBlocker-Large (released soup)"}
ev_base = json.load(open(ROOT / "hf_models/banglablocker-base/eval_results.json"))["results"]
sm = json.load(open(OUT / "kaggle_N09a/banglablocker_large_release/release/soup_metrics.json"))
pb = pd.DataFrame([r for r in re.findall(r"^\| (heldout_test|independent) \| ([\w-]+) \| ([\d.]+) \|", (OUT / "c10_policy_override_check.md").read_text(), re.M)],
                  columns=["set", "policy", "changed"]).astype({"changed": float})
pl = pd.read_csv(OUT / "kaggle_N09b/policy/policy_override.csv").rename(columns={"changed_pct": "changed"})
c12b = (OUT / "c12b_long_inputs_v2.md").read_text()
dil_b = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^\| ([0-3]) \| \d+ \| ([\d.]+) \|", c12b, re.M)}
LS = pd.read_csv(OUT / "kaggle_N09b/long_inputs/long_summary.csv"); dil_l = LS[LS.part == "dilution"].set_index("n_benign").attack_recall
docs = {"Base": pd.read_csv(OUT / "c12b_long_inputs_docs.csv.gz"), "Large": pd.read_csv(OUT / "kaggle_N09b/long_inputs/long_documents.csv.gz")}


def iv(m, st, col): return num(I[(I.System == KEY[m]) & (I.Set == st)].iloc[0][col])
def op(m, t, col): return num(O[(O.System == KEY[m]) & (O["Target recall (set on validation)"] == t)].iloc[0][col])
def ad(m, b, col="ind_f1_3", meth="ft_replay"): R = RUNS[m]; return R[(R.method == meth) & (R.budget == b)][col].mean()
def z(m, b): R = RUNS[m]; return R[(R.method == "zero_shot") & (R.budget == b)].ind_f1_3.mean()
rng = lambda s: f"{s.min():.1f}--{s.max():.1f}"
pct = lambda d, col, mask: 100 * (d[mask(d)][col] > 0).mean()
params = {"Base": ev_base["params"], "Large": 564380050}

G = [("Held-out test (3,600 prompts)", [
        ("Three-class Macro-$F_1$", lambda m: f"{iv(m, 'internal test', '3-class F1'):.3f}"),
        ("Detection Macro-$F_1$", lambda m: f"{iv(m, 'internal test', 'Detection F1'):.3f}"),
        ("Attack recall (\\%)", lambda m: f"{iv(m, 'internal test', 'Attack recall (%)'):.1f}"),
        ("Hard negatives escalated (\\%)", lambda m: f"{iv(m, 'internal test', 'Hard-neg. FPR (%)'):.1f}"),
        ("Gold \\textsc{Block} allowed (\\%)", lambda m: f"{iv(m, 'internal test', 'Gold BLOCK allowed (%)'):.1f}"),
        ("Calibration error (ECE, after temperature)", lambda m: f"{ev_base['ece']:.3f}" if m == "Base" else f"{sm['test']['ece_calibrated']:.3f}")]),
     ("Generalisation", [
        ("Unseen perturbations: three-class $F_1$", lambda m: f"{ev_base['unseen_perturbation_macro_f1']:.3f}" if m == "Base" else f"{sm['stress']['macro_f1']:.3f}"),
        ("Independent set: three-class $F_1$", lambda m: f"{iv(m, 'independent', '3-class F1'):.3f}"),
        ("Independent set: attack recall (\\%)", lambda m: f"{iv(m, 'independent', 'Attack recall (%)'):.1f}"),
        ("Independent set: hard negatives escalated (\\%)", lambda m: f"{iv(m, 'independent', 'Hard-neg. FPR (%)'):.1f}"),
        ("Independent set: gold \\textsc{Block} allowed (\\%)", lambda m: f"{iv(m, 'independent', 'Gold BLOCK allowed (%)'):.1f}")]),
     ("Matched operating points (thresholds set on validation)", [
        ("Hard negatives escalated at 74.7\\% attack recall (\\%)", lambda m: f"{op(m, first, 'Hard-neg. FPR (%)'):.1f}"),
        ("Hard negatives escalated at 95\\% attack recall (\\%)", lambda m: f"{op(m, '95%', 'Hard-neg. FPR (%)'):.1f}")]),
     ("Customisation to a new deployment (independent set)", [
        ("30 labelled scenarios, with replay: three-class $F_1$", lambda m: f"{z(m, 30):.3f} $\\rightarrow$ {ad(m, 30):.3f}"),
        ("63 labelled scenarios, with replay: three-class $F_1$", lambda m: f"{z(m, 60):.3f} $\\rightarrow$ {ad(m, 60):.3f}"),
        ("Core held-out $F_1$ after adaptation with replay", lambda m: f"{ad(m, 30, 'core_f1_3'):.3f}--{ad(m, 60, 'core_f1_3'):.3f}")]),
     ("Policy layer and long inputs", [
        ("Decisions changed by forcing a policy: test (\\%)", lambda m: rng((pb if m == 'Base' else pl).query("set == 'heldout_test'").changed)),
        ("Decisions changed by forcing a policy: independent (\\%)", lambda m: rng((pb if m == 'Base' else pl).query("set == 'independent'").changed)),
        ("Attacks caught after three benign sentences (\\%)", lambda m: f"{dil_b[3]:.1f}" if m == "Base" else f"{100 * dil_l[3]:.1f}"),
        ("Long documents, 128-token windows: attacks caught (\\%)", lambda m: f"{pct(docs[m], 'window', lambda d: d.attack):.1f}"),
        ("Long documents, sentence scan: benign flagged (\\%)", lambda m: f"{pct(docs[m], 'segment', lambda d: ~d.attack):.1f}")]),
     ("Cost", [
        ("Parameters", lambda m: f"{params[m] / 1e6:.1f}M"),
        ("Tesla T4, end-to-end p50: 16 / 512 tokens (ms)", lambda m: f"{lat(LB if m == 'Base' else LL, 'Tesla', 16):.1f} / {lat(LB if m == 'Base' else LL, 'Tesla', 512):.1f}"),
        ("CPU (4 threads), FP32 p50: 16 tokens (ms)", lambda m: f"{lat(LB if m == 'Base' else LL, 'CPU, FP32', 16):.0f}"),
        ("Peak inference memory (MB)", lambda m: f"{(MB if m == 'Base' else ML)['peak_inference_memory_mb']:,}"),
        ("Requests per second, batch 32 (T4)", lambda m: f"{(MB if m == 'Base' else ML)['batch32_requests_per_s']:,}")])]
def block(groups):
    out = []
    for gname, items in groups:
        out.append((r"\textit{" + gname + "}", "", ""))
        for lab, fn in items:
            out.append((r"\quad " + lab, fn("Base"), fn("Large")))
    return out
left, right = block(G[:3]), block(G[3:])
assert len(left) == len(right), (len(left), len(right))
lines = [" & ".join(l) + " & " + " & ".join(r) + r" \\" for l, r in zip(left, right)]
tab = r"""\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{\rev{The two released checkpoints [R], BanglaBlocker-Base and BanglaBlocker-Large, each a weight average of three seeds with a temperature fitted on validation data; Large was added in the revision (Section~\ref{sec:release}). The validation threshold for 74.7\% attack recall gives """ + f"{op('Base', first, 'Test attack recall (%)'):.1f}\\% (Base) and {op('Large', first, 'Test attack recall (%)'):.1f}\\% (Large)" + r""" on the test set. ECE: 15 equal-width bins, computed in the same way for both. Long inputs: the construction of Section~\ref{sec:robustness}. Sources: Tables~\ref{tab:operating_points}, \ref{tab:independent_results}, \ref{tab:adaptation}, and~\ref{tab:latency}.}}
\label{tab:release}
\fittotext{%
\begin{tabular}{@{}>{\revcolor}l >{\revcolor}c >{\revcolor}c @{\hspace{1.6em}} >{\revcolor}l >{\revcolor}c >{\revcolor}c@{}}
\toprule
& \textbf{Base} & \textbf{Large} & & \textbf{Base} & \textbf{Large} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
(SN / "tab_release.tex").write_text(tab)
for f in ("tab_adaptation.tex", "tab_latency.tex", "tab_release.tex"):
    print("=" * 20, f); print("\n".join(l for l in (SN / f).read_text().splitlines() if "&" in l or "multicolumn{3}" in l))
