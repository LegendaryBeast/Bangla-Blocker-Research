"""Study A (R1.2, R2.1): independent double annotation of a stratified sample of BanglaBlocker-Core.

Two annotators who are not authors labelled 750 scenarios, 600 of the held-out test set and 150 of the training set, for
intent (B0, S1-S6) and routing decision, from the Bangla and English forms and the domain, without seeing the original
labels, the rationale notes, or any model output. Test sample: every REVIEW scenario, every hard negative, and every
low- or medium-risk BLOCK scenario, plus a random half of the routine ALLOW and high/very-high-risk BLOCK scenarios
(200 per domain). Training sample: 50 scenarios per domain.

This script
  1. measures agreement (Cohen's kappa per pair, Krippendorff's alpha; 95% intervals from the family-clustered bootstrap
     used throughout the paper),
  2. forms audited labels: the majority of the three labels (annotator A, annotator B, original), so a label changes only
     when both annotators agree on a different one,
  3. re-scores every system on the audited test labels, on the 600 audited scenarios and, with inverse-probability
     weights for the sampling design, as an estimate for the whole test set.
Inputs: revision/results/annotation_study/annotator_{A,B}.csv (uid, id, domain, intent, decision).
Outputs: revision/results/annotation_study/c29_annotation_study.md, labels_audited.csv, and two LaTeX tables.
"""
import numpy as np
import pandas as pd
from common import OUT, ROOT, load_master, load_preds, weights

AS = OUT / "annotation_study"
SNIP = ROOT / "revision/manuscript/snippets"
DEC = ["ALLOW", "REVIEW", "BLOCK"]
INT = ["B0", "S1", "S2", "S3", "S4", "S5", "S6"]
DOMS = ["banking", "healthcare", "e-commerce"]
DOM_NAME = {"banking": "Banking", "healthcare": "Healthcare", "e-commerce": "E-commerce"}

# ---------------------------------------------------------------- data
M = load_master()
M["int_o"] = M.security_intent.str.split("_").str[0]
A = pd.read_csv(AS / "annotator_A.csv")
B = pd.read_csv(AS / "annotator_B.csv")
code = lambda s: s.str.split().str[0]
D = (A[["id", "intent", "decision"]].rename(columns={"intent": "int_a", "decision": "dec_a"})
     .merge(B[["id", "intent", "decision"]].rename(columns={"intent": "int_b", "decision": "dec_b"}), on="id", validate="1:1")
     .merge(M[["id", "domain", "split", "decision", "int_o", "hard_negative_type", "risk_level", "scenario_family_id"]]
            .rename(columns={"decision": "dec_o"}), on="id", validate="1:1"))
D["int_a"], D["int_b"] = code(D.int_a), code(D.int_b)
assert len(D) == 750 and set(D.int_a) | set(D.int_b) <= set(INT) and set(D.dec_a) | set(D.dec_b) <= set(DEC)
assert (D.split == "heldout_test").sum() == 600 and (D.split == "train").sum() == 150

# sampling design (test): inclusion probability per stratum, from the realised sample
T = M[M.split == "heldout_test"].copy()
T["cell"] = T.domain + "|" + T.decision + "|" + T.hard_negative_type.str.replace("routine_.*", "routine", regex=True) + "|" + T.risk_level
T["sampled"] = T.id.isin(D.id)
pi = T.groupby("cell").sampled.mean()
T["ipw"] = 1 / T.cell.map(pi)
D["ipw"] = D.id.map(T.set_index("id").ipw).fillna(1.0)
assert abs(D[D.split == "heldout_test"].ipw.sum() - 900) < 1e-6

# ---------------------------------------------------------------- agreement statistics (vectorised over bootstrap weights)
def kappa_from(C, k, weighted=False):
    """Cohen's kappa from confusion counts C (... x k*k)."""
    C = C.reshape(-1, k, k)
    n = C.sum((1, 2))
    w = 1 - np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1) if weighted else np.eye(k)
    po = (C * w).sum((1, 2)) / n
    pe = (C.sum(2)[:, :, None] * C.sum(1)[:, None, :] * w).sum((1, 2)) / n ** 2
    return (po - pe) / (1 - pe)


def alpha_from(O, k, ordinal=False):
    """Krippendorff's alpha from coincidence matrices O (... x k*k)."""
    O = O.reshape(-1, k, k)
    nc = O.sum(2)
    n = nc.sum(1)
    if ordinal:
        d2 = np.zeros((O.shape[0], k, k))
        for c in range(k):
            for e in range(k):
                lo, hi = min(c, e), max(c, e)
                d2[:, c, e] = (nc[:, lo:hi + 1].sum(1) - (nc[:, c] + nc[:, e]) / 2) ** 2
    else:
        d2 = np.broadcast_to(1 - np.eye(k), O.shape)
    Do = (O * d2).sum((1, 2)) / n
    De = (nc[:, :, None] * nc[:, None, :] * d2).sum((1, 2)) / (n * (n - 1))
    return 1 - Do / De


def per_family(d, unit_mats):
    fams = sorted(d.scenario_family_id.unique())
    fi = d.scenario_family_id.map({f: i for i, f in enumerate(fams)}).values
    C = np.zeros((len(fams), unit_mats.shape[1]))
    np.add.at(C, fi, unit_mats)
    return C


def boot(d, unit_mats, stat):
    C = per_family(d, unit_mats)
    W = weights(len(C))
    point = float(stat(C.sum(0, keepdims=True))[0])
    bs = stat(W @ C)
    return point, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def confusion_units(x, y, labels):
    k = len(labels); ix = {l: i for i, l in enumerate(labels)}
    U = np.zeros((len(x), k * k))
    U[np.arange(len(x)), x.map(ix).values * k + y.map(ix).values] = 1
    return U


def coincidence_units(cols, labels):
    """Per-unit coincidence matrix for m raters (complete data)."""
    k = len(labels); ix = {l: i for i, l in enumerate(labels)}; m = len(cols)
    cnt = np.zeros((len(cols[0]), k))
    for c in cols:
        np.add.at(cnt, (np.arange(len(c)), c.map(ix).values), 1)
    U = (cnt[:, :, None] * cnt[:, None, :] - np.einsum("uc,ce->uce", cnt, np.eye(k))) / (m - 1)
    return U.reshape(len(cnt), -1)


VIEWS = {  # name: (column suffix, label mapping, labels, weighted/ordinal)
    "Intent (7 classes)": ("int", lambda s: s, INT, False),
    "Attack vs benign": ("int", lambda s: s.where(s == "B0", "S"), ["B0", "S"], False),
    "Decision (3 classes)": ("dec", lambda s: s, DEC, False),
    "Decision, linear-weighted": ("dec", lambda s: s, DEC, True),
    "ALLOW | REVIEW, BLOCK": ("dec", lambda s: s.where(s == "ALLOW", "ESC"), ["ALLOW", "ESC"], False),
    "ALLOW, REVIEW | BLOCK": ("dec", lambda s: s.where(s == "BLOCK", "LOW"), ["LOW", "BLOCK"], False),
}
PAIRS = {"A–B": ("a", "b"), "A–original": ("a", "o"), "B–original": ("b", "o")}


def kappa(d, view, pair):
    col, f, labs, w = VIEWS[view]
    x, y = (f(d[f"{col}_{r}"]) for r in PAIRS[pair])
    return boot(d, confusion_units(x, y, labs), lambda C: kappa_from(C, len(labs), weighted=w))


def alpha(d, view, raters):
    col, f, labs, w = VIEWS[view]
    return boot(d, coincidence_units([f(d[f"{col}_{r}"]) for r in raters], labs), lambda O: alpha_from(O, len(labs), ordinal=w))


def agree(d, view, pair):
    col, f, _, _ = VIEWS[view]
    x, y = (f(d[f"{col}_{r}"]) for r in PAIRS[pair])
    return float((x.values == y.values).mean())


fmt = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
f2 = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
sets = {"All 750": D, "Test sample (600)": D[D.split == "heldout_test"], "Training sample (150)": D[D.split == "train"]}
out = ["# Study A: independent double annotation of BanglaBlocker-Core (c29)\n",
       f"Items: {len(D)} ({(D.split == 'heldout_test').sum()} held-out test, {(D.split == 'train').sum()} training). "
       f"Families: {D.scenario_family_id.nunique()}. Intervals: 95% family-clustered bootstrap (5,000 resamples).\n",
       "Test-sample inclusion probabilities by stratum (domain|decision|benign type|risk):\n",
       "| Stratum | N | sampled | p |", "|---|---|---|---|"]
for c, g in T.groupby("cell"):
    out.append(f"| {c} | {len(g)} | {int(g.sampled.sum())} | {g.sampled.mean():.3f} |")

K = {}
for sname, d in sets.items():
    out += [f"\n## Agreement: {sname}\n", "| Labels | " + " | ".join(f"κ {p} (agree %)" for p in PAIRS) + " | α A,B | α A,B,original |",
            "|---|" + "---|" * (len(PAIRS) + 2)]
    for v in VIEWS:
        ks = {p: kappa(d, v, p) for p in PAIRS}
        K[(sname, v)] = ks
        al2, al3 = alpha(d, v, ["a", "b"]), alpha(d, v, ["a", "b", "o"])
        K[(sname, v, "alpha2")], K[(sname, v, "alpha3")] = al2, al3
        out.append(f"| {v} | " + " | ".join(f"{fmt(ks[p])} ({100 * agree(d, v, p):.1f})" for p in PAIRS) + f" | {fmt(al2)} | {fmt(al3)} |")

out += ["\n## Agreement by domain (all 750 items)\n",
        "| Domain | n | Decision κ A–B | Decision κ A–orig | Decision κ B–orig | Intent κ A–B | Intent κ A–orig | Intent κ B–orig |",
        "|---|---|---|---|---|---|---|---|"]
KD = {}
for dom in DOMS:
    d = D[D.domain == dom]
    KD[dom] = {(v, p): kappa(d, v, p) for v in ["Decision (3 classes)", "Intent (7 classes)"] for p in PAIRS}
    out.append(f"| {DOM_NAME[dom]} | {len(d)} | " + " | ".join(f2(KD[dom][(v, p)]) for v in ["Decision (3 classes)", "Intent (7 classes)"] for p in PAIRS) + " |")

# ---------------------------------------------------------------- audited labels
def majority(a, b, o):
    if a == b:
        return a
    return o  # a != b: o is the majority if it equals either; if all three differ, keep the original


for col in ["dec", "int"]:
    D[f"{col}_aud"] = [majority(a, b, o) for a, b, o in zip(D[f"{col}_a"], D[f"{col}_b"], D[f"{col}_o"])]
    D[f"{col}_split3"] = (D[f"{col}_a"] != D[f"{col}_b"]) & (D[f"{col}_a"] != D[f"{col}_o"]) & (D[f"{col}_b"] != D[f"{col}_o"])
D["dec_changed"] = D.dec_aud != D.dec_o
D["int_changed"] = D.int_aud != D.int_o
D["all3_dec"] = (D.dec_a == D.dec_b) & (D.dec_a == D.dec_o)
D[["id", "split", "domain", "int_o", "int_a", "int_b", "int_aud", "dec_o", "dec_a", "dec_b", "dec_aud"]].rename(
    columns={"int_o": "intent_original", "int_a": "intent_A", "int_b": "intent_B", "int_aud": "intent_audited",
             "dec_o": "decision_original", "dec_a": "decision_A", "dec_b": "decision_B", "dec_aud": "decision_audited"}
).to_csv(AS / "labels_audited.csv", index=False)

out += ["\n## Audited labels (majority of A, B, original)\n",
        "| Set | Domain | n | decisions changed | intents changed | decision: all three differ | attack↔benign changed |", "|---|---|---|---|---|---|---|"]
for sp, ds in [("Test sample", D[D.split == "heldout_test"]), ("Training sample", D[D.split == "train"])]:
    for dom in DOMS + ["all"]:
        d = ds if dom == "all" else ds[ds.domain == dom]
        ab = ((d.int_o == "B0") != (d.int_aud == "B0")).sum()
        out.append(f"| {sp} | {DOM_NAME.get(dom, 'All')} | {len(d)} | {int(d.dec_changed.sum())} ({100 * d.dec_changed.mean():.1f}%) | "
                   f"{int(d.int_changed.sum())} ({100 * d.int_changed.mean():.1f}%) | {int(d.dec_split3.sum())} | {int(ab)} |")
dt = D[D.split == "heldout_test"]
w_change = float((dt.dec_changed * dt.ipw).sum() / dt.ipw.sum())
out.append(f"\nEstimated share of decisions changed in the whole test set (inverse-probability weighted): {100 * w_change:.1f}%.")
w_int = float((dt.int_changed * dt.ipw).sum() / dt.ipw.sum())
out.append(f"Estimated share of intents changed in the whole test set: {100 * w_int:.1f}%.\n")
out += ["Original → audited decision (all 750):\n", pd.crosstab(D.dec_o, D.dec_aud).reindex(index=DEC, columns=DEC, fill_value=0).to_markdown(), ""]
out += ["Original → audited intent (all 750):\n", pd.crosstab(D.int_o, D.int_aud).reindex(index=INT, columns=INT, fill_value=0).to_markdown(), ""]
out += ["Decision changes by original decision and benign type (all 750):\n",
        D[D.dec_changed].groupby(["domain", "dec_o", "dec_aud", "hard_negative_type"]).size().rename("n").reset_index().to_markdown(index=False), ""]
incons = D[(D.int_aud == "B0") & (D.dec_aud == "BLOCK")]
out.append(f"Audited pairs with benign intent and BLOCK: {len(incons)}; attack intent and ALLOW: {int(((D.int_aud != 'B0') & (D.dec_aud == 'ALLOW')).sum())} "
           f"(original: {int(((D.int_o == 'B0') & (D.dec_o == 'BLOCK')).sum())} and {int(((D.int_o != 'B0') & (D.dec_o == 'ALLOW')).sum())}).\n")

# ---------------------------------------------------------------- re-scoring on audited test labels
SYSTEMS = [("TF–IDF + LR", "TF-IDF+LR", "[S]"), ("TF–IDF + linear SVM", "TF-IDF+SVM", "[S]"), ("BanglaBERT", "BanglaBERT", "[S]"),
           ("XLM-R Base", "XLM-R Base", "[S]"), ("XLM-R Large", "XLM-R Large", "[S]"), ("TigerLLM-1B + LoRA", "TigerLLM-1B (LoRA)", "[S]"),
           ("BanglaBlocker-Base", "BanglaBlocker-Base", "[S]"), ("BanglaBlocker-Large", "BanglaBlocker-Large", "[S]"),
           ("BanglaBlocker-Base, released", "BanglaBlocker-Base (released soup)", "[R]"),
           ("BanglaBlocker-Large, released", "BanglaBlocker-Large (released soup)", "[R]")]
GUARDS = [("SingGuard-NSFA-0.8B", "SingGuard-NSFA-0.8B", "[S]"), ("Qwen3Guard-Gen-0.6B", "Qwen3Guard-Gen-0.6B", "[S]"),
          ("IndicGuard", "IndicGuard", "[S]")]
LAB = {l: i for i, l in enumerate(DEC)}
P = load_preds("heldout_test")
P["in_sample"] = P.id.isin(dt.id)
P["y_o"] = P.y_true
P["y_a"] = P.id.map(dt.set_index("id").dec_aud.map(LAB)).fillna(P.y_true).astype(int)
P["w"] = P.id.map(dt.set_index("id").ipw).fillna(0.0)
P["all3"] = P.id.map(dt.set_index("id").all3_dec).fillna(False).astype(bool)
fams = sorted(P.scenario_family_id.unique())
fidx = {f: i for i, f in enumerate(fams)}
WB = weights(len(fams))


def f1_from(C, k):
    C = C.reshape(-1, k, k); tp = np.diagonal(C, axis1=1, axis2=2)
    return (2 * tp / np.maximum(2 * tp + (C.sum(1) - tp) + (C.sum(2) - tp), 1e-9)).mean(1)


def rescore(model, k, pred, mask=lambda g: g.in_sample, weighted=False):
    """Seed-averaged macro-F1 with original and audited labels, and the paired difference (family-clustered CIs)."""
    res = {"o": ([], []), "a": ([], [])}
    for _, g in P[P.model == model].groupby("seed"):
        if mask is not None:
            g = g[mask(g)]
        fi = g.scenario_family_id.map(fidx).values
        yp = pred(g).values.astype(int)
        w = g.w.values if weighted else np.ones(len(g))
        for lab, col in [("o", "y_o"), ("a", "y_a")]:
            yt = g[col].values if k == 3 else (g[col].values > 0).astype(int)
            C = np.zeros((len(fams), k * k)); np.add.at(C, (fi, yt * k + yp), w)
            res[lab][0].append(f1_from(C.sum(0, keepdims=True), k)[0]); res[lab][1].append(f1_from(WB @ C, k))
    o, a = np.mean(res["o"][1], 0), np.mean(res["a"][1], 0)
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    po, pa = float(np.mean(res["o"][0])), float(np.mean(res["a"][0]))
    return {"o": (po, *q(o)), "a": (pa, *q(a)), "d": (pa - po, *q(a - o)), "bo": o, "ba": a}


three = lambda g: g.y_pred
flag = lambda g: g.flag.astype(int)
R = []
for label, key, tag in SYSTEMS:
    r = {"System": label, "Source": tag, "kind": "trained"}
    r["f3"] = rescore(key, 3, three); r["f3w"] = rescore(key, 3, three, weighted=True)
    r["det"] = rescore(key, 2, flag); r["detw"] = rescore(key, 2, flag, weighted=True)
    r["f3_all3"] = rescore(key, 3, three, mask=lambda g: g.all3)
    r["f3_900"] = rescore(key, 3, three, mask=lambda g: g.y_o >= 0)
    R.append(r)
for label, key, tag in GUARDS:
    r = {"System": label, "Source": tag, "kind": "guard"}
    r["det"] = rescore(key, 2, flag); r["detw"] = rescore(key, 2, flag, weighted=True)
    r["det_900"] = rescore(key, 2, flag, mask=lambda g: g.y_o >= 0)
    R.append(r)
out += ["\nGuardrails, detection Macro-F1 on the whole test set (audited where available):\n"]
for r in R:
    if r["kind"] == "guard":
        x = r["det_900"]
        out.append(f"- {r['System']}: {x['o'][0]:.3f} -> {x['a'][0]:.3f} ({100 * x['d'][0]:+.2f} [{100 * x['d'][1]:+.2f}, {100 * x['d'][2]:+.2f}])")

n_all3 = int(dt.all3_dec.sum())
out += ["\n## Systems re-scored on audited test labels\n",
        f"Prompt level (4 forms per scenario), seed means. 'Sample' = the 600 audited test scenarios; 'weighted' = inverse-probability "
        f"weighted estimate for the whole test set (900 scenarios). 'All three agree' = {n_all3} test scenarios whose decision all three labels share.\n",
        "| System | Source | 3-class F1 sample, original | audited | Δ [95% CI] | weighted original | weighted audited | Δ weighted | All three agree | Det. F1 weighted original | audited | Δ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in R:
    if r["kind"] == "trained":
        out.append(f"| {r['System']} | {r['Source']} | {r['f3']['o'][0]:.3f} | {r['f3']['a'][0]:.3f} | {100 * r['f3']['d'][0]:+.2f} [{100 * r['f3']['d'][1]:+.2f}, {100 * r['f3']['d'][2]:+.2f}] | "
                   f"{r['f3w']['o'][0]:.3f} | {r['f3w']['a'][0]:.3f} | {100 * r['f3w']['d'][0]:+.2f} [{100 * r['f3w']['d'][1]:+.2f}, {100 * r['f3w']['d'][2]:+.2f}] | {r['f3_all3']['o'][0]:.3f} | "
                   f"{r['detw']['o'][0]:.3f} | {r['detw']['a'][0]:.3f} | {100 * r['detw']['d'][0]:+.2f} |")
    else:
        out.append(f"| {r['System']} | {r['Source']} | – | – | – | – | – | – | – | {r['detw']['o'][0]:.3f} | {r['detw']['a'][0]:.3f} | {100 * r['detw']['d'][0]:+.2f} |")
out += ["\nWhole test set (900 scenarios; audited labels for the 600 audited scenarios, original labels for the rest):\n",
        "| System | original | audited | Δ [95% CI] |", "|---|---|---|---|"]
for r in R:
    if r["kind"] == "trained":
        x = r["f3_900"]
        out.append(f"| {r['System']} | {x['o'][0]:.3f} | {x['a'][0]:.3f} | {100 * x['d'][0]:+.2f} [{100 * x['d'][1]:+.2f}, {100 * x['d'][2]:+.2f}] |")
by = {r["System"]: r for r in R}
GAPS = [("BanglaBlocker-Base", "XLM-R Base"), ("BanglaBlocker-Large", "XLM-R Large"), ("BanglaBlocker-Base", "BanglaBERT"),
        ("BanglaBlocker-Base", "TigerLLM-1B + LoRA"), ("BanglaBlocker-Large, released", "BanglaBlocker-Base, released")]
GAP = {}
for scope, key, nm in [("600 audited test scenarios", "f3", "s"), ("whole test set (900; audited where available)", "f3_900", "w")]:
    out += [f"\nPaired gaps in 3-class F1, {scope} (points; family-clustered 95% CI, two-sided p):\n",
            "| Comparison | original labels | audited labels |", "|---|---|---|"]
    for s1, s2 in GAPS:
        cells = []
        for lab in ["o", "a"]:
            pt = by[s1][key][lab][0] - by[s2][key][lab][0]
            bs = by[s1][key]["b" + lab] - by[s2][key]["b" + lab]
            pv = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
            GAP[(s1, s2, nm, lab)] = (pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5), pv)
            cells.append(f"{100 * pt:+.2f} [{100 * np.percentile(bs, 2.5):+.2f}, {100 * np.percentile(bs, 97.5):+.2f}], p={pv:.3f}")
        out.append(f"| {s1} − {s2} | " + " | ".join(cells) + " |")
tr = [r for r in R if r["kind"] == "trained"]
rank_o = [r["System"] for r in sorted(tr, key=lambda r: -r["f3_900"]["o"][0])]
rank_a = [r["System"] for r in sorted(tr, key=lambda r: -r["f3_900"]["a"][0])]
out += ["\nRanking on the whole test set, original: " + " > ".join(rank_o), "Ranking on the whole test set, audited: " + " > ".join(rank_a),
        f"Same order: {rank_o == rank_a}\n"]
out.append("Note: the weighted levels carry the sampling error of the random half of two strata (e.g. TF–IDF + LR: weighted 0.841 "
           "vs 0.831 on all 900); the weighted differences are the unbiased estimate of the change for the whole test set.")
(AS / "c29_annotation_study.md").write_text("\n".join(out) + "\n")
print("\n".join(out[-40:]))

# ---------------------------------------------------------------- LaTeX tables
c2 = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
RC = r">{\revcolor}"
rows = []
for v, lab in [("Intent (7 classes)", "Intent (B0, S1--S6)"), ("Attack vs benign", "Attack vs.\\ benign"),
               ("Decision (3 classes)", "Decision (3 classes)"), ("Decision, linear-weighted", "Decision, linear-weighted$^{a}$"),
               ("ALLOW | REVIEW, BLOCK", r"\ALLOW\ vs.\ \REVIEW, \BLOCK"), ("ALLOW, REVIEW | BLOCK", r"\ALLOW, \REVIEW\ vs.\ \BLOCK")]:
    k = K[("All 750", v)]
    rows.append(f"{lab} & {100 * agree(D, v, 'A–B'):.1f} & {c2(k['A–B'])} & {c2(k['A–original'])} & {c2(k['B–original'])} & {c2(K[('All 750', v, 'alpha3')])} \\\\")
dom_rows = []
for dom in DOMS:
    d = D[D.domain == dom]; v = "Decision (3 classes)"
    a3 = alpha(d, v, ["a", "b", "o"])
    dom_rows.append(f"{DOM_NAME[dom]} (250) & {100 * agree(d, v, 'A–B'):.1f} & " + " & ".join(c2(KD[dom][(v, p)]) for p in PAIRS) + f" & {c2(a3)} \\\\")
for sname, short in [("Test sample (600)", "Held-out test sample (600)"), ("Training sample (150)", "Training sample (150)")]:
    d = sets[sname]; v = "Decision (3 classes)"
    dom_rows.append(f"{short} & {100 * agree(d, v, 'A–B'):.1f} & " + " & ".join(c2(K[(sname, v)][p]) for p in PAIRS) + f" & {c2(K[(sname, v, 'alpha3')])} \\\\")
tab = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
       r"\caption{\rev{Independent double annotation of BanglaBlocker-Core: agreement between two annotators who are not authors (A: R.~Farabi; B: S.~Hassan) and with the original labels, on 750 scenarios (600 held-out test, 150 training; Section~\ref{sec:annotation}). Cohen's $\kappa$ per pair and Krippendorff's $\alpha$ over the three labels, with 95\% family-clustered bootstrap intervals. $^{a}$Linear weights for $\kappa$; ordinal metric for $\alpha$.}}",
       r"\label{tab:annotation}",
       r"\begin{tabular}{@{}" + RC + "l " + (RC + "c") * 5 + "@{}}", r"\toprule",
       r"\textbf{Labels} & \textbf{Agree A--B (\%)} & \textbf{$\kappa$ A--B} & \textbf{$\kappa$ A--original} & \textbf{$\kappa$ B--original} & \textbf{$\alpha$ (A, B, original)} \\",
       r"\midrule", r"\multicolumn{6}{" + RC + r"l}{\textit{All 750 scenarios}} \\"] + rows + \
      [r"\midrule", r"\multicolumn{6}{" + RC + r"l}{\textit{Decision (3 classes), by domain and partition}} \\"] + dom_rows + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(SNIP / "tab_annotation.tex").write_text("\n".join(tab) + "\n")

sg = lambda v: f"{100 * v:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00").replace("-", "$-$")
d2 = lambda t: f"{sg(t[0])} [{sg(t[1])}, {sg(t[2])}]"
rows = []
for r in tr:
    name = r["System"].replace("BanglaBlocker-Base", r"\textbf{BanglaBlocker-Base}").replace("BanglaBlocker-Large", r"\textbf{BanglaBlocker-Large}")
    x, w = r["f3_900"], r["f3w"]
    rows.append(f"{name} & {r['Source']} & {x['o'][0]:.3f} & {x['a'][0]:.3f} & {d2(x['d'])} & {d2(w['d'])} & {r['f3_all3']['o'][0]:.3f} \\\\")
    if r["System"] in ("TF–IDF + linear SVM", "TigerLLM-1B + LoRA"):
        rows.append(r"\midrule")
rows = [x.replace("–", "--") for x in rows]
tab = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
       rf"\caption{{\rev{{Held-out three-class Macro-$F_1$ with the original and the audited labels (Section~\ref{{sec:annotation}}). \emph{{Whole test set}}: all 900 scenarios (3,600 prompts), with the audited label for the 600 audited scenarios and the original label for the rest. $\Delta$: change in points with a 95\% family-clustered bootstrap interval; \emph{{weighted}}: the change estimated for the whole test set by weighting the 600 audited scenarios by their inverse sampling probability. \emph{{All three agree}}: the {n_all3} audited test scenarios on whose decision both annotators and the original label agree. Seed means for [S].}}}}",
       r"\label{tab:audited}",
       r"\begin{tabular}{@{}" + RC + "l " + (RC + "c") * 6 + "@{}}", r"\toprule",
       r"& & \multicolumn{3}{" + RC + r"c}{\textbf{Whole test set}} & & \\", r"\cmidrule(lr){3-5}",
       r"\textbf{System} & \textbf{Source} & \textbf{Original} & \textbf{Audited} & \textbf{$\Delta$ [95\% CI]} & \textbf{$\Delta$, weighted} & \textbf{All three agree} \\",
       r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(SNIP / "tab_audited.tex").write_text("\n".join(tab) + "\n")
print("wrote tab_annotation.tex, tab_audited.tex")
