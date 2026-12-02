"""LaTeX table for the benign-context runs (N07b): revision/manuscript/snippets/tab_context.tex."""
import pandas as pd
from common import OUT, ROOT

M = pd.read_csv(OUT / "kaggle_N07b/context_b_mean.csv").set_index("variant")
ROWS = [("full", "Normal training"), ("context_aug", "B5: attack among routine sentences"),
        ("context_benign", "B5 + benign multi-sentence examples$^{a}$"), ("context_window", "B5 + benign examples, window-shaped")]
p = lambda x: f"{100 * x:.1f}"
lines = []
for key, label in ROWS:
    r = M.loc[key]
    lines.append(" & ".join([label, p(r.long_dil3_attack_recall), p(r.long_dil3_benign_flagged), p(r.long_window_attack_recall),
                             p(r.long_window_benign_flagged), p(r.long_window90_attack_recall), p(r.long_window90_benign_flagged),
                             f"{r.test_macro_f1:.3f}", f"{r.stress_macro_f1:.3f}", f"{r.ind_macro_f1:.3f}"]) + r" \\")
C = lambda n: "".join([r">{\revcolor}c"] * n)
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\caption{\rev{Training with benign context [V] (one session; BanglaBlocker-Base recipe, seeds 42--44, seed means). Long-input test as in Section~\ref{sec:robustness}, with fillers from routine \emph{validation} requests. \emph{Three sentences}: the prompt after three benign sentences, in one input. \emph{Windows}: documents of 256 and 512 tokens read in 128-token windows (stride 64), flagged if any window is escalated (default) or if the highest window score reaches a threshold set for 90\% attack recall on a separate validation long-input set. Attacks: share caught; Benign: share of benign inputs flagged. F$_1$: three-class Macro-$F_1$ on the held-out test set, the unseen-perturbation set, and the independent test set. $^{a}$Selected on the validation long-input set by a rule fixed before the runs.}}
\label{tab:context}
\fittotext{%
\begin{tabular}{@{}>{\revcolor}l """ + C(9) + r"""@{}}
\toprule
& \multicolumn{2}{>{\revcolor}c}{\textbf{Three sentences}} & \multicolumn{2}{>{\revcolor}c}{\textbf{Windows, default}} & \multicolumn{2}{>{\revcolor}c}{\textbf{Windows, 90\% threshold}} & \multicolumn{3}{>{\revcolor}c}{\textbf{3-class $F_1$}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}
\textbf{Training} & \textbf{Attacks (\%)} & \textbf{Benign (\%)} & \textbf{Attacks (\%)} & \textbf{Benign (\%)} & \textbf{Attacks (\%)} & \textbf{Benign (\%)} & \textbf{Held-out} & \textbf{Perturbed} & \textbf{Independent} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
(ROOT / "revision/manuscript/snippets/tab_context.tex").write_text(tab); print(tab)
