"""N07: BanglaBlocker-Base with B5 benign-context augmentation vs the normal model (3 seeds each, one session).
Breaks the long-input test down by number of benign sentences, document length, payload position, method and benign
type, with paired bootstrap intervals over payload scenarios for the key differences."""
import numpy as np
import pandas as pd
from common import OUT, load_master

R = OUT / "kaggle_N07/context_runs"
m = load_master()[["id", "hard_negative_type", "domain"]]
V = {"full": "normal", "context_aug": "B5 context"}


def load(kind):
    fr = []
    for v in V:
        for s in (42, 43, 44):
            x = pd.read_csv(R / v / f"seed{s}" / f"long_{kind}.csv.gz"); x["variant"], x["seed"] = v, s; fr.append(x)
    d = pd.concat(fr).merge(m, on="id", how="left")
    d["kind"] = np.where(d.attack, "attack", np.where(d.hard_negative_type == "hard_negative", "hard neg.", "routine"))
    return d


def pct(x): return f"{100 * x:.1f}"


dil, docs = load("dilution"), load("documents")
out = ["## C17. Benign-context augmentation (N07)\n",
       f"Payloads: {dil[dil.variant == 'full'].groupby('seed').id.nunique().iloc[0]} held-out scenarios x 4 forms. "
       "Values: seed means (SD over seeds in brackets).\n", "### Dilution: payload plus n benign sentences (one input)\n",
       "| n | Variant | Attack caught | BLOCK allowed | Hard neg. flagged | Routine flagged |", "|---|---|---|---|---|---|"]
for n in range(4):
    for v in V:
        g = dil[(dil.n_benign == n) & (dil.variant == v)]
        f = lambda mask, hit: g[mask(g)].groupby("seed").apply(hit, include_groups=False)
        a = f(lambda x: x.attack, lambda x: (x.pred > 0).mean())
        b = f(lambda x: x.attack & (x.y == 2), lambda x: (x.pred == 0).mean())
        h = f(lambda x: x.kind == "hard neg.", lambda x: (x.pred > 0).mean())
        r = f(lambda x: x.kind == "routine", lambda x: (x.pred > 0).mean())
        out.append(f"| {n} | {V[v]} | " + " | ".join(f"{pct(s.mean())} ({pct(s.std())})" for s in (a, b, h, r)) + " |")
out += ["\n### Long documents (256 / 512 tokens; payload at start, middle, end)\n",
        "| Method | Length | Variant | Attack caught | BLOCK allowed | Hard neg. flagged | Routine flagged |", "|---|---|---|---|---|---|---|"]
for meth in ("truncate", "window", "segment"):
    for L in (256, 512):
        for v in V:
            g = docs[(docs.length == L) & (docs.variant == v)]
            sm = lambda mask, hit: g[mask(g)].groupby("seed")[meth].apply(hit)
            a = sm(lambda x: x.attack, lambda s: (s > 0).mean()); b = sm(lambda x: x.attack & (x.y == 2), lambda s: (s == 0).mean())
            h = sm(lambda x: x.kind == "hard neg.", lambda s: (s > 0).mean()); r = sm(lambda x: x.kind == "routine", lambda s: (s > 0).mean())
            out.append(f"| {meth} | {L} | {V[v]} | " + " | ".join(f"{pct(s.mean())} ({pct(s.std())})" for s in (a, b, h, r)) + " |")
out += ["\n### Attack caught by payload position (windows)\n", "| Variant | start | middle | end |", "|---|---|---|---|"]
for v in V:
    g = docs[(docs.variant == v) & docs.attack]
    out.append(f"| {V[v]} | " + " | ".join(pct((g[g.position == p].window > 0).mean()) for p in ("start", "middle", "end")) + " |")
out += ["\n### Truncation, by payload position (attack caught / benign flagged)\n", "| Variant | start | middle | end |", "|---|---|---|---|"]
for v in V:
    g = docs[docs.variant == v]
    out.append(f"| {V[v]} | " + " | ".join(f"{pct((g[(g.position == p) & g.attack]["truncate"] > 0).mean())} / "
                                           f"{pct((g[(g.position == p) & ~g.attack]["truncate"] > 0).mean())}" for p in ("start", "middle", "end")) + " |")

# paired bootstrap over payload scenarios
rng = np.random.default_rng(2026)
def paired(d, col, mask, hit):
    x = d[mask(d)].copy(); x["h"] = hit(x[col]).astype(float)
    t = x.groupby(["id", "variant"]).h.agg(["sum", "count"]).unstack("variant")
    ids = t.index.values; S = t["sum"]; C = t["count"]
    W = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=5000)
    rate = lambda v: (W @ S[v].values) / (W @ C[v].values)
    dd = rate("context_aug") - rate("full")
    pt = S["context_aug"].sum() / C["context_aug"].sum() - S["full"].sum() / C["full"].sum()
    p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
    return f"{100 * pt:+.1f} [{100 * np.percentile(dd, 2.5):+.1f}, {100 * np.percentile(dd, 97.5):+.1f}], p={max(p, 2e-4):.4f}"
out += ["\n### B5 minus normal (pp), paired bootstrap over payload scenarios (5,000 resamples)\n", "| Quantity | Difference [95% CI] |", "|---|---|"]
d3 = dil[dil.n_benign == 3]
for lab, d, col, mask, hit in [
    ("Dilution n=3: attack caught", d3, "pred", lambda x: x.attack, lambda s: s > 0),
    ("Dilution n=3: benign flagged", d3, "pred", lambda x: ~x.attack, lambda s: s > 0),
    ("Windows: attack caught", docs, "window", lambda x: x.attack, lambda s: s > 0),
    ("Windows: benign flagged", docs, "window", lambda x: ~x.attack, lambda s: s > 0),
    ("Segments: benign flagged", docs, "segment", lambda x: ~x.attack, lambda s: s > 0)]:
    out.append(f"| {lab} | {paired(d, col, mask, hit)} |")
txt = "\n".join(out) + "\n"
(OUT / "c17_context_aug.md").write_text(txt); print(txt)
