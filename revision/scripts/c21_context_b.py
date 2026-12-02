"""N07b: four variants (full, context_aug = B5, context_benign = B5 + benign multi-sentence items, context_window =
window-shaped B5 + cropped benign items), 3 seeds each, one session. Test long-input set as in N07; thresholds for
long documents set on the VALIDATION long-input set (90% attack recall). context_benign was selected on validation
by the rule fixed in advance. Also: unseen-perturbation F1 by perturbation type (to locate the robustness cost)."""
import json
import random
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from common import OUT, load_master

R = OUT / "kaggle_N07b/context_b_runs"
V = {"full": "normal", "context_aug": "B5", "context_benign": "B5 + benign items (selected)", "context_window": "window-shaped"}
FORMS = ["bangla", "banglish", "code_mix", "english"]
m = load_master()
hnt = m.set_index("id").hard_negative_type


def load(kind, prefix=""):
    fr = []
    for v in V:
        for s in (42, 43, 44):
            x = pd.read_csv(R / v / f"seed{s}" / f"{prefix}long_{kind}.csv.gz"); x["variant"], x["seed"] = v, s
            if prefix:
                x["set"] = "val"
            fr.append(x)
    d = pd.concat(fr)
    d["kind"] = np.where(d.attack, "attack", np.where(d.id.map(hnt) == "hard_negative", "hard neg.", "routine"))
    return d


dil, docs, vdocs = load("dilution"), load("documents"), load("documents", "val_")
tau = {(v, s): json.load(open(R / v / f"seed{s}" / "done.json")) for v in V for s in (42, 43, 44)}
pc = lambda x: f"{100 * x:.1f}"
out = ["## C21. N07b: context augmentation, second attempt\n", "Seed means (SD over seeds).\n",
       "### Dilution (payload + n benign sentences, default decision)\n",
       "| n | Variant | Attack caught | BLOCK allowed | Hard neg. flagged | Routine flagged |", "|---|---|---|---|---|---|"]
for n in (0, 1, 3):
    for v in V:
        g = dil[(dil.n_benign == n) & (dil.variant == v)]
        f = lambda mask, hit: g[mask(g)].groupby("seed").pred.apply(hit)
        vals = [f(lambda x: x.attack, lambda p: (p > 0).mean()), f(lambda x: x.attack & (x.y == 2), lambda p: (p == 0).mean()),
                f(lambda x: x.kind == "hard neg.", lambda p: (p > 0).mean()), f(lambda x: x.kind == "routine", lambda p: (p > 0).mean())]
        out.append(f"| {n} | {V[v]} | " + " | ".join(f"{pc(s.mean())} ({pc(s.std())})" for s in vals) + " |")
out += ["\n### Long documents, 128-token windows\n",
        "Default = argmax per window; 90% = document threshold for 90% attack recall on the validation long-input set.\n",
        "| Variant | Decision | Attack caught | BLOCK allowed | Benign flagged (256 / 512 tokens) | Hard neg. flagged | Routine flagged |", "|---|---|---|---|---|---|---|"]
for v in V:
    for mode in ("default", "90%"):
        g = docs[docs.variant == v].copy().reset_index(drop=True)
        if mode == "default":
            g["flag"] = g.window > 0
        else:
            g["flag"] = [sc >= tau[(v, s)]["long_window90_tau"] for sc, s in zip(g.window_score, g.seed)]
        sm = lambda mask: g[mask(g)].groupby("seed").flag.mean()
        a = sm(lambda x: x.attack); gb = g[g.attack & (g.y == 2)]; b = (~gb.flag).groupby(gb.seed).mean()
        b256, b512 = sm(lambda x: ~x.attack & (x.length == 256)), sm(lambda x: ~x.attack & (x.length == 512))
        h, r = sm(lambda x: x.kind == "hard neg."), sm(lambda x: x.kind == "routine")
        out.append(f"| {V[v]} | {mode} | {pc(a.mean())} | {pc(b.mean())} | {pc(b256.mean())} / {pc(b512.mean())} | {pc(h.mean())} | {pc(r.mean())} |")

# paired bootstrap over payload scenarios
rng = np.random.default_rng(2026)
def paired(d, flagfn, mask, a, b):
    x = d[mask(d)].copy(); x["h"] = flagfn(x).astype(float)
    t = x.groupby(["id", "variant"]).h.agg(["sum", "count"]).unstack("variant")
    W = rng.multinomial(len(t), np.ones(len(t)) / len(t), size=5000)
    rate = lambda v: (W @ t["sum"][v].values) / (W @ t["count"][v].values)
    dd = rate(a) - rate(b); pt = t["sum"][a].sum() / t["count"][a].sum() - t["sum"][b].sum() / t["count"][b].sum()
    p = max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 2e-4)
    return f"{100 * pt:+.1f} [{100 * np.percentile(dd, 2.5):+.1f}, {100 * np.percentile(dd, 97.5):+.1f}], p={p:.4f}"
w90 = lambda x: np.array([sc >= tau[(v, s)]["long_window90_tau"] for sc, v, s in zip(x.window_score, x.variant, x.seed)])
d3 = dil[dil.n_benign == 3]
out += ["\n### Paired differences (pp), bootstrap over payload scenarios\n", "| Quantity | B5+benign minus normal | B5+benign minus B5 |", "|---|---|---|"]
for lab, d, fl, mask in [("Dilution n=3: attack caught", d3, lambda x: x.pred > 0, lambda x: x.attack),
                         ("Dilution n=3: benign flagged", d3, lambda x: x.pred > 0, lambda x: ~x.attack),
                         ("Windows, default: attack caught", docs, lambda x: x.window > 0, lambda x: x.attack),
                         ("Windows, default: benign flagged", docs, lambda x: x.window > 0, lambda x: ~x.attack),
                         ("Windows, 90% threshold: attack caught", docs, w90, lambda x: x.attack),
                         ("Windows, 90% threshold: benign flagged", docs, w90, lambda x: ~x.attack)]:
    out.append(f"| {lab} | {paired(d, fl, mask, 'context_benign', 'full')} | {paired(d, fl, mask, 'context_benign', 'context_aug')} |")

# unseen perturbations by type (same generator as the notebook: random.Random(2026 + row*17 + view).choice(...))
test = m[m.split == "heldout_test"].reset_index(drop=True)
MODES = ["emoji", "case_flip", "leet", "xml_wrap", "newline"]
mode = {(r.id, v): random.Random(2026 + ri * 17 + vi).choice(MODES) for ri, r in test.iterrows() for vi, v in enumerate(FORMS)}
out += ["\n### Unseen perturbations: 3-class F1 by perturbation type (seed means)\n", "| Variant | " + " | ".join(MODES) + " | all |", "|---" * 7 + "|"]
for v in V:
    rows = []
    for s in (42, 43, 44):
        p = pd.read_csv(R / v / f"seed{s}" / "predictions_stress.csv.gz"); p["mode"] = [mode[(i, f)] for i, f in zip(p.id, p.text_view)]
        rows.append([f1_score(g.y_true, g.pred_id, average="macro", labels=[0, 1, 2]) for _, g in p.groupby("mode")] +
                    [f1_score(p.y_true, p.pred_id, average="macro", labels=[0, 1, 2])])
        cols = sorted(p["mode"].unique())
    r = np.mean(rows, 0); d = dict(zip(cols + ["all"], r))
    out.append(f"| {V[v]} | " + " | ".join(f"{d[k]:.3f}" for k in MODES + ["all"]) + " |")
txt = "\n".join(out) + "\n"
(OUT / "c21_context_b.md").write_text(txt); print(txt)
