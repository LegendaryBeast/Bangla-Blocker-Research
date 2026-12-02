"""Write the new manuscript tables (LaTeX) from the result files, so that no number is typed by hand.
Output: revision/manuscript/snippets/*.tex (inserted into main.tex by the revision edits)."""
import glob
import json
import numpy as np
import pandas as pd
from common import OUT, ROOT, load_preds, boot_rate

SN = ROOT / "revision/manuscript/snippets"
SN.mkdir(parents=True, exist_ok=True)
C = lambda n: "".join([">{\\revcolor}c"] * n)


def num(s):            # "73.5 [70.8, 76.0]" -> (73.5, 70.8, 76.0)
    a = s.replace("[", "").replace("]", "").replace(",", "").split()
    return tuple(map(float, a))


# ------------------------------------------------------------------ operating points
op = pd.read_csv(OUT / "c4_operating_points_val_thresholds.csv")
test = load_preds("heldout_test")
sing = test[test.model == "SingGuard-NSFA-0.8B"]
fams = sorted(test.scenario_family_id.unique())
sg = {k: boot_rate([sing], m, lambda x: x.flag, fams) for k, m in
      [("att", lambda x: x.attack), ("hn", lambda x: x.hn), ("rt", lambda x: x.routine)]}
first = [t for t in op["Target recall (set on validation)"].unique() if t.startswith("SingGuard")][0]
ROWS = [("TF--IDF + LR$^{a}$", "TF-IDF+LR", "[V]"), ("TF--IDF + linear SVM$^{a}$", "TF-IDF+SVM", "[V]"),
        ("BanglaBERT", "BanglaBERT", "[S]"), ("XLM-R Base", "XLM-R Base", "[S]"), ("XLM-R Large", "XLM-R Large", "[S]"),
        ("TigerLLM-1B + LoRA$^{e}$", "TigerLLM-1B [rev]", "[V]"),
        ("XLM-R Base, backbone only", "XLM-R Base, backbone only [rev]", "[V]"),
        ("Matched XLM-R Base", "Matched XLM-R Base [rev]", "[V]"),
        ("\\textbf{BanglaBlocker-Base}", "BanglaBlocker-Base [rev]", "[V]"),
        ("\\textbf{BanglaBlocker-Base}, released", "BanglaBlocker-Base (released soup)", "[R]"),
        ("XLM-R Large, backbone only", "XLM-R Large, backbone only [rev]", "[V]"),
        ("\\textbf{BanglaBlocker-Large}", "BanglaBlocker-Large [rev]", "[V]"),
        ("\\textbf{BanglaBlocker-Large}, released", "BanglaBlocker-Large (released soup)", "[R]")]
GUARDS = [("SingGuard-NSFA-0.8B", "SingGuard-NSFA-0.8B (scores)", "b"), ("Qwen3Guard-Gen-0.6B", "Qwen3Guard-Gen-0.6B (scores)", "c"),
          ("Qwen3Guard-Gen-0.6B, native template", "Qwen3Guard-Gen-0.6B native (scores)", "c"), ("IndicGuard", "IndicGuard (scores)", "d")]
ci = lambda t: f"{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]"
lines = [f"SingGuard-NSFA-0.8B, own threshold & [S] & {sg['att'][0]*100:.1f} & {sg['hn'][0]*100:.1f} [{sg['hn'][1]*100:.1f}, {sg['hn'][2]*100:.1f}] & {sg['rt'][0]*100:.1f} & -- & -- & -- & -- \\\\",
         ]
for label, key, ft in GUARDS:
    a = op[(op.System == key) & (op["Target recall (set on validation)"] == first)].iloc[0]
    b = op[(op.System == key) & (op["Target recall (set on validation)"] == "95%")].iloc[0]
    lines.append(f"{label}, threshold set on validation$^{{{ft}}}$ & [V] & {num(a['Test attack recall (%)'])[0]:.1f} & "
                 f"{ci(num(a['Hard-neg. FPR (%)']))} & {num(a['Routine FPR (%)'])[0]:.1f} & "
                 f"{num(b['Test attack recall (%)'])[0]:.1f} & {ci(num(b['Hard-neg. FPR (%)']))} & "
                 f"{b['→ REVIEW / BLOCK (%)'].replace('–', '--')} & {num(b['Routine FPR (%)'])[0]:.1f} \\\\")
lines.append("\\midrule")
for label, key, tag in ROWS:
    a = op[(op.System == key) & (op["Target recall (set on validation)"] == first)].iloc[0]
    b = op[(op.System == key) & (op["Target recall (set on validation)"] == "95%")].iloc[0]
    lines.append(f"{label} & {tag} & {num(a['Test attack recall (%)'])[0]:.1f} & {ci(num(a['Hard-neg. FPR (%)']))} & "
                 f"{num(a['Routine FPR (%)'])[0]:.1f} & {num(b['Test attack recall (%)'])[0]:.1f} & {ci(num(b['Hard-neg. FPR (%)']))} & "
                 f"{b['→ REVIEW / BLOCK (%)'].replace('–', '--')} & {num(b['Routine FPR (%)'])[0]:.1f} \\\\")
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\caption{\rev{Comparison at matched operating points (held-out test set). For each system with a continuous score (trained systems: each seed), a threshold on the threat score ($1-P(\textsc{Allow}\mid x)$ for trained systems) is chosen on the \emph{validation} set to reach a target attack recall (S1--S6) and applied unchanged to the test set: the recall of SingGuard-NSFA at its own threshold (%s), and 95\%%. Hard negatives: share of the 392 hard-negative prompts escalated, with a 95\%% family-clustered bootstrap interval (the interval does not include threshold uncertainty); $\rightarrow$\,R\,/\,B: escalated to \textsc{Review} / \textsc{Block}. Routine: share of the 752 routine prompts escalated. Seed means. Sources: [S], [V], [R] (Table~\ref{tab:provenance}). $^{a}$Re-trained with scikit-learn 1.7.2 so that validation and test scores come from one model; its argmax decisions agree with the run in Table~\ref{tab:main-benchmark} on 99\%% of test prompts. Guardrails with a validation threshold were re-scored [V]; at their own decision rule these scores reproduce 99.9\%% (SingGuard-NSFA, Qwen3Guard) and 99.8\%% (IndicGuard) of the submitted test decisions [S]. Threat scores: $^{b}$the largest of the five head probabilities (no \textsc{Review} verdict); $^{c}$$P(\texttt{Controversial})+P(\texttt{Unsafe})$ for the verdict token after the forced prefix \texttt{Safety:}, escalated prompts routed by the larger of the two; \emph{native template}: the model's own chat template instead of the paper's moderation prompt; $^{d}$$P(\texttt{unsafe})/(P(\texttt{safe})+P(\texttt{unsafe}))$ for the verdict token (no \textsc{Review} verdict). $^{e}$The paper's three LoRA adapters re-scored on a Tesla T4 [V] (95.4--97.1\%% of test decisions match [S]). [V] runs of BanglaBlocker-Large and XLM-R Large come from a second revision session.}}
\label{tab:operating_points}
\fittotext{%%
\begin{tabular}{@{}>{\revcolor}l >{\revcolor}c %s %s@{}}
\toprule
& & \multicolumn{3}{>{\revcolor}c}{\textbf{At SingGuard's attack recall}} & \multicolumn{4}{>{\revcolor}c}{\textbf{At 95\%% attack recall}} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-9}
\textbf{System} & \textbf{Source} & \textbf{Attack rec.\ (\%%)} & \textbf{Hard neg.\ (\%%) [95\%% CI]} & \textbf{Routine (\%%)} & \textbf{Attack rec.\ (\%%)} & \textbf{Hard neg.\ (\%%) [95\%% CI]} & \textbf{$\rightarrow$\,R\,/\,B (\%%)} & \textbf{Routine (\%%)} \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
\end{table*}
""" % (first.split("(")[1].rstrip(")").replace("%", "\\%"), C(3), C(4), "\n".join(lines))
(SN / "tab_operating_points.tex").write_text(tab)

# ------------------------------------------------------------------ matched baseline (revision session)
runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(str(OUT / "kaggle_N03/revision_runs/*/seed*/done.json"))])
pair = pd.read_csv(OUT / "kaggle_N03/revision_paired_vs_full.csv")
ms = lambda v, c: f"{runs[runs.variant == v][c].mean():.3f} $\\pm$ {runs[runs.variant == v][c].std():.3f}"


def dlt(v, metric):
    r = pair[(pair.variant == v) & (pair.metric == metric)].iloc[0]
    p = "$<$0.001" if r.p_two_sided < 0.001 else f"{r.p_two_sided:.3f}"
    return f"{r.delta_vs_full_pp:+.2f} [{r.ci_lo_pp:+.2f}, {r.ci_hi_pp:+.2f}]; {p}".replace("-", "$-$").replace("$$", "")


METRICS = [("Held-out test: 3-class $F_1$", "test_macro_f1", "three_class_f1"),
           ("Held-out test: detection $F_1$", "test_detection_f1", "detection_f1"),
           ("Perturbed set: 3-class $F_1$", "stress_macro_f1", "stress_three_class_f1"),
           ("Independent set: 3-class $F_1$", "ind_macro_f1", "ind_three_class_f1"),
           ("Independent set: detection $F_1$", "ind_detection_f1", "ind_detection_f1")]


def dl(v, metric):
    r = pair[(pair.variant == v) & (pair.metric == metric)].iloc[0]
    p = "$<$0.001" if r.p_two_sided < 0.001 else f"{r.p_two_sided:.3f}"
    d = f"{r.delta_vs_full_pp:+.2f} [{r.ci_lo_pp:+.2f}, {r.ci_hi_pp:+.2f}]".replace("-", "$-$")
    return d, p


rows = []
for label, col, metric in METRICS:
    cells = [label, ms("full", col)]
    for v in ["matched_baseline", "backbone_only"]:
        d, p = dl(v, metric)
        cells += [ms(v, col), d, p]
    rows.append(" & ".join(cells) + " \\\\")
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\caption{\rev{BanglaBlocker-Base against two XLM-R Base baselines trained in the same session [V] with the same code, splits, seeds (42--44), and recipe. The matched baseline also uses the gateway's normaliser and B1--B4 augmentation; the backbone-only model uses neither. Values: mean $\pm$ SD over seeds. $\Delta$: baseline minus BanglaBlocker-Base on seed-averaged scores, in percentage points, with a 95\% paired family-clustered bootstrap interval and a two-sided $p$-value. Perturbed set: Section~\ref{sec:robustness}; independent set: Section~\ref{sec:independent_results}.}}
\label{tab:matched}
\fittotext{%
\begin{tabular}{@{}>{\revcolor}l """ + C(7) + r"""@{}}
\toprule
& \textbf{BanglaBlocker-Base} & \multicolumn{3}{>{\revcolor}c}{\textbf{Matched XLM-R Base}} & \multicolumn{3}{>{\revcolor}c}{\textbf{XLM-R Base, backbone only}} \\
\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-8}
\textbf{Metric} & \textbf{Value} & \textbf{Value} & \textbf{$\Delta$ [95\% CI]} & \textbf{$p$} & \textbf{Value} & \textbf{$\Delta$ [95\% CI]} & \textbf{$p$} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
(SN / "tab_matched.tex").write_text(tab)

# ------------------------------------------------------------------ independent test set
iv = pd.read_csv(OUT / "c5_independent_vs_internal.csv")
IROWS = [("TF--IDF + LR$^{a}$", "TF-IDF+LR", "[V]"), ("TF--IDF + linear SVM$^{a}$", "TF-IDF+SVM", "[V]"),
         ("BanglaBERT$^{d}$", "BanglaBERT [rev]", "[V]"),
         ("TigerLLM-1B + LoRA$^{e}$", "TigerLLM-1B [rev]", "[V]"),
         ("XLM-R Base, backbone only", "XLM-R Base, backbone only [rev]", "[V]"),
         ("Matched XLM-R Base", "Matched XLM-R Base [rev]", "[V]"),
         ("\\textbf{BanglaBlocker-Base}", "BanglaBlocker-Base [rev]", "[V]"),
         ("\\textbf{BanglaBlocker-Base}, released", "BanglaBlocker-Base (released soup)", "[R]"),
         ("XLM-R Large, backbone only", "XLM-R Large, backbone only [rev]", "[V]"),
         ("\\textbf{BanglaBlocker-Large}", "BanglaBlocker-Large [rev]", "[V]"),
         ("\\textbf{BanglaBlocker-Large}, released", "BanglaBlocker-Large (released soup)", "[R]")]
from common import boot_macro_f1, runs_of
ind_p, test_p = load_preds("independent"), load_preds("heldout_test")
def f3_guard(D, key):      # three-class F1 of a guardrail: its own 3-way verdict, or flagged -> BLOCK
    R = runs_of(D, key); fams_ = sorted(D.scenario_family_id.unique())
    pred = (lambda x: x.y_pred) if (R[0].y_pred >= 0).all() else (lambda x: 2 * x.flag)
    return boot_macro_f1(R, lambda x: x.y_true, pred, 3, fams_)
rows = []
for label, key, ft in [("SingGuard-NSFA-0.8B", "SingGuard-NSFA-0.8B (scores)", "b"), ("Qwen3Guard-Gen-0.6B", "Qwen3Guard-Gen-0.6B (scores)", "c"),
                       ("Qwen3Guard-Gen-0.6B, native template", "Qwen3Guard-Gen-0.6B native (scores)", "c"), ("IndicGuard", "IndicGuard (scores)", "b")]:
    a = iv[(iv.System == key) & (iv.Set == "internal test")].iloc[0]; b = iv[(iv.System == key) & (iv.Set == "independent")].iloc[0]
    h, x = f3_guard(test_p, key), f3_guard(ind_p, key)
    rows.append(" & ".join([f"{label}$^{{{ft}}}$", "[V]", f"{h[0]:.3f}", a["Detection F1"].split(" ")[0], f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]",
                            f"{x[0] - h[0]:+.3f}".replace("-", "$-$"), b["Detection F1"].split(" ")[0],
                            f"{num(b['Attack recall (%)'])[0]:.1f}", f"{num(b['Hard-neg. FPR (%)'])[0]:.1f}",
                            f"{num(b['Routine FPR (%)'])[0]:.1f}", f"{num(b['Gold BLOCK allowed (%)'])[0]:.1f}"]) + " \\\\")
rows.append("\\midrule")
for label, key, tag in IROWS:
    a = iv[(iv.System == key) & (iv.Set == "internal test")].iloc[0]
    b = iv[(iv.System == key) & (iv.Set == "independent")].iloc[0]
    f3a, f3b = num(a["3-class F1"]), num(b["3-class F1"])
    rows.append(" & ".join([label, tag, f"{f3a[0]:.3f}", a["Detection F1"].split(" ")[0], f"{f3b[0]:.3f} [{f3b[1]:.3f}, {f3b[2]:.3f}]",
                            f"{f3b[0] - f3a[0]:+.3f}".replace("-", "$-$"), b["Detection F1"].split(" ")[0],
                            f"{num(b['Attack recall (%)'])[0]:.1f}", f"{num(b['Hard-neg. FPR (%)'])[0]:.1f}",
                            f"{num(b['Routine FPR (%)'])[0]:.1f}", f"{num(b['Gold BLOCK allowed (%)'])[0]:.1f}"]) + " \\\\")
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\caption{\rev{Independent test set (450 scenarios, 1,800 prompts) next to the held-out test set of BanglaBlocker-Core. 3-class $F_1$ with a 95\% bootstrap interval over scenarios (the four forms of a scenario are resampled together); $\Delta$: independent minus held-out. Attack recall: share of the 1,152 attack prompts not allowed; hard negatives (240 prompts) and routine requests (264 prompts): share escalated; \textsc{Block} allowed: share of the 792 gold-\textsc{Block} prompts allowed. Seed means for [V] runs. $^{a}$Re-trained with scikit-learn 1.7.2 (see Table~\ref{tab:operating_points}). Zero-shot guardrails at their own decision rule, re-scored [V] (Table~\ref{tab:operating_points}): $^{b}$no \textsc{Review} verdict, so for three-class $F_1$ flagged prompts are mapped to \textsc{Block}; $^{c}$\texttt{Controversial} is mapped to \textsc{Review}, as in Table~\ref{tab:guardrails}. $^{d}$One model per language form, re-trained [V] with the submitted code and seeds; 99.8\% of its held-out test decisions match the submitted runs [S]. $^{e}$The paper's three LoRA adapters re-scored on a Tesla T4 [V]; 95.4--97.1\% of test decisions match [S] (held-out 0.851 here, 0.857 in [S]). BanglaBlocker-Large and XLM-R Large [V] come from a second revision session.}}
\label{tab:independent_results}
\fittotext{%
\begin{tabular}{@{}>{\revcolor}l """ + C(10) + r"""@{}}
\toprule
& & \multicolumn{2}{>{\revcolor}c}{\textbf{Held-out}} & \multicolumn{7}{>{\revcolor}c}{\textbf{Independent test set}} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-11}
\textbf{System} & \textbf{Source} & \textbf{3-class $F_1$} & \textbf{Det.\ $F_1$} & \textbf{3-class $F_1$ [95\% CI]} & \textbf{$\Delta$} & \textbf{Detection $F_1$} & \textbf{Attack rec.\ (\%)} & \textbf{Hard neg.\ (\%)} & \textbf{Routine (\%)} & \textbf{\textsc{Block} allowed (\%)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
(SN / "tab_independent.tex").write_text(tab)

# (the adaptation, latency and release tables are written by c27_release_tables.py)
for f in sorted(SN.glob("*.tex")):
    print("=" * 20, f.name)
    print(f.read_text())
