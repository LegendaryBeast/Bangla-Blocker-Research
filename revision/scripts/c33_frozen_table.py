"""Table for Section 7.10: adapting the released BanglaBlocker checkpoints (Base and Large) to a new deployment with the
encoder frozen (pilot c9, 20 draws per budget, the same draws for both models), next to full fine-tuning with replay
(Table tab:adaptation, written by c27). Budgets k = 30 and 63, where full fine-tuning was run for both models.

Reads revision/results/c9_adaptation_pilot_runs.csv (Base), c9_adaptation_pilot_runs_large.csv (Large), and
manuscript/snippets/tab_adaptation.tex; writes manuscript/snippets/tab_frozen.tex and prints the numbers quoted in the text.
"""
from common import OUT, ROOT
import pandas as pd

K = [30, 63]
MODELS = [("Base", "BanglaBlocker-Base", ""), ("Large", "BanglaBlocker-Large", "_large")]
NAMES = [("bias-REVIEW", r"Threshold (\textsc{Review} offset)"), ("bias-all", "Prior correction (three offsets)"),
         ("policy-vector", "New policy embedding"), ("head-finetune", "Decision head re-trained"),
         ("linear-probe", "Linear probe"), ("policy-memory", "Retrieval of labelled prompts")]
F1 = {short: pd.read_csv(OUT / f"c9_adaptation_pilot_runs{suf}.csv").groupby(["k", "method"])["3-class F1"].mean()
      for short, _, suf in MODELS}

# full fine-tuning with replay from the adaptation table (columns: model, k, no adaptation, F1 +- SD, delta (draws), ...)
ft, model = {}, None
for line in (ROOT / "revision/manuscript/snippets/tab_adaptation.tex").read_text().splitlines():
    c = [x.strip() for x in line.rstrip("\\ ").split("&")]
    if len(c) >= 5 and c[1].isdigit():
        model = c[0].replace(r"\textbf{", "").replace("}", "") or model
        ft[(model, int(c[1]))] = (c[3].split()[0], c[4].split()[0])
for _, full, _ in MODELS:
    for k in K:
        assert (full, k) in ft, (full, k, list(ft))

sg = lambda v: f"{v:+.1f}".replace("-", "$-$").replace("+0.0", "0.0").replace("$-$0.0", "0.0")
cells = lambda f: " & ".join(f(s, k) for s, _, _ in MODELS for k in K)
rows = [r"\textit{No adaptation: three-class $F_1$} & " + cells(lambda s, k: f"{F1[s][(k, 'zero-shot')]:.3f}") + r" \\", r"\midrule"]
for key, name in NAMES:
    rows.append(f"{name} & " + cells(lambda s, k: sg(100 * (F1[s][(k, key)] - F1[s][(k, 'zero-shot')]))) + r" \\")
full = dict((s, f) for s, f, _ in MODELS)
rows += [r"\midrule", r"Full fine-tuning with replay$^{a}$ & " + cells(lambda s, k: ft[(full[s], k)][1]) + r" \\"]

# numbers quoted in the text
for s, _, _ in MODELS:
    g = {k: max(100 * (F1[s][(k, m)] - F1[s][(k, "zero-shot")]) for m, _ in NAMES) for k in [30, 63, 120]}
    pv = {k: round(100 * (F1[s][(k, "policy-vector")] - F1[s][(k, "zero-shot")]), 2) for k in [12, 30, 63, 120]}
    lp = F1[s][(120, "linear-probe")]
    print(f"{s}: best frozen gain by k {dict((k, round(v, 2)) for k, v in g.items())}; policy embedding {pv}; "
          f"linear probe k=120 {lp:.3f} ({100 * (lp - F1[s][(120, 'zero-shot')]):+.2f}); fine-tuning {[ft[(full[s], k)] for k in K]}")

RC = r">{\revcolor}"
tab = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
       r"\caption{\rev{Adapting the released checkpoints [R] to the independent test set with the encoder frozen [V], against full fine-tuning. $\Delta$: change in three-class Macro-$F_1$ against no adaptation, in points, on the scenarios not used for adaptation; mean over 20 random draws of $k$ labelled scenarios (all four forms; stratified by domain and decision), the same draws for both models. Threshold: one learned offset on the \textsc{Review} logit; prior correction: offsets on all three logits; new policy embedding: a new 64-dimensional policy vector, with FiLM and the decision head frozen; linear probe: logistic regression on the pooled representation, the intent probabilities, and the logits; retrieval: the decision mixes the model's probabilities with a similarity-weighted vote of the eight nearest labelled prompts. $^{a}$From Table~\ref{tab:adaptation} (five draws).}}",
       r"\label{tab:frozen}",
       r"\fittocolumn{%",
       r"\begin{tabular}{@{}" + RC + "l " + (RC + "c") * 4 + "@{}}", r"\toprule",
       r"& \multicolumn{2}{" + RC + r"c}{\textbf{Base}} & \multicolumn{2}{" + RC + r"c}{\textbf{Large}} \\",
       r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
       r"\textbf{Method ($\Delta$, points)} & \textbf{$k=30$} & \textbf{$k=63$} & \textbf{$k=30$} & \textbf{$k=63$} \\", r"\midrule"] + rows + \
      [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"]
(ROOT / "revision/manuscript/snippets/tab_frozen.tex").write_text("\n".join(tab) + "\n")
print("wrote snippets/tab_frozen.tex")
