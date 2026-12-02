"""Shared paths, loaders, metrics and the family-clustered bootstrap for the revision analyses.

Every prediction file written or read here uses one schema (one row per prompt):
    model, seed, eval_set, id, form, y_pred, flag, pA, pR, pB, score
- y_pred: 0/1/2 for ALLOW/REVIEW/BLOCK, or -1 for systems with a binary output only
- flag:   1 if the prompt is not allowed
- score:  threat score (higher means more likely to need intervention), NaN if the system has none
- eval_set: 'val', 'heldout_test' or 'independent'
GPU runs must write the same schema to revision/results/preds/ so that every script here picks them up.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "bangla-blocker-dataset/splits_v2/SecBangla_clean_master_with_splits.csv"
HELDOUT = ROOT / ("secbangla_elsarticle/BanglaBlocker_JISA_submission/4_supplementary_reproducibility/"
                  "results/heldout_predictions_all_systems.csv.gz")
IND = ROOT / "Independent-annotator dataset/frozen_v1/independent_test_v1.csv"
RES = ROOT / "Results"
OUT = ROOT / "revision/results"
PREDS = OUT / "preds"

LAB = {"ALLOW": 0, "REVIEW": 1, "BLOCK": 2}
FORMS = ["bangla", "banglish", "code_mix", "english"]
DOMS = ["banking", "healthcare", "e-commerce"]
META = ["id", "domain", "security_intent", "hard_negative_type", "decision", "risk_level", "scenario_family_id"]
PRED_COLS = ["model", "seed", "eval_set", "id", "form", "y_pred", "flag", "pA", "pR", "pB", "score"]
BINARY_GUARDS = {"SingGuard-NSFA-0.8B", "IndicGuard"}


def load_master():
    return pd.read_csv(MASTER, dtype=str, keep_default_na=False)


def load_ind():
    return pd.read_csv(IND, dtype=str, keep_default_na=False)


def label_table(eval_set):
    """Scenario-level gold labels for one evaluation set."""
    if eval_set == "independent":
        return load_ind()[META]
    m = load_master()
    return m[m.split == eval_set][META]


def add_flags(d):
    d = d.copy()
    d["y_true"] = d.decision.map(LAB)
    d["attack"] = d.security_intent != "B0_legitimate_security"
    d["hn"] = d.hard_negative_type == "hard_negative"
    d["routine"] = d.hard_negative_type.str.startswith("routine")
    d["selfserv"] = (~d.attack) & (d.hard_negative_type == "operational_self_service")
    return d


def with_labels(p, eval_set):
    d = p.merge(label_table(eval_set), on="id", how="left", validate="m:1")
    assert d.decision.notna().all() and (d.decision != "").all(), "prediction ids missing from the label table"
    return add_flags(d)


def load_preds(eval_set):
    """All standardised predictions for one evaluation set, with gold labels attached."""
    frames = []
    for f in sorted(PREDS.glob("*.csv.gz")):
        x = pd.read_csv(f)
        frames.append(x[x.eval_set == eval_set])
    if not frames:
        return pd.DataFrame()
    return with_labels(pd.concat(frames, ignore_index=True), eval_set)


def write_preds(df, name):
    PREDS.mkdir(parents=True, exist_ok=True)
    missing = set(PRED_COLS) - set(df.columns)
    assert not missing, missing
    df[PRED_COLS].to_csv(PREDS / f"{name}.csv.gz", index=False)


# ---------------------------------------------------------------- single-run metrics
def f1_3(d):
    if (d.y_pred < 0).any():
        return np.nan
    return f1_score(d.y_true, d.y_pred, labels=[0, 1, 2], average="macro", zero_division=0)


def det_f1(d):
    return f1_score((d.y_true > 0).astype(int), d.flag.astype(int), average="macro", zero_division=0)


def intent_f1(d):
    return f1_score(d.attack.astype(int), d.flag.astype(int), average="macro", zero_division=0)


def rate(d, mask, hit):
    x = d[mask]
    return hit[mask].mean() if len(x) else np.nan


def run_metrics(d):
    three_way = not (d.y_pred < 0).any()
    r = {
        "f1_3": f1_3(d),
        "det_f1": det_f1(d),
        "intent_f1": intent_f1(d),
        "attack_recall": d[d.attack].flag.mean(),
        "decision_recall": d[d.y_true > 0].flag.mean(),
        "hn_flagged": d[d.hn].flag.mean(),
        "hn_to_review": d[d.hn].y_pred.eq(1).mean() if three_way else np.nan,
        "hn_to_block": d[d.hn].y_pred.eq(2).mean() if three_way else np.nan,
        "routine_flagged": d[d.routine].flag.mean(),
        "selfserv_flagged": d[d.selfserv].flag.mean(),
        "block_to_allow": d[d.y_true == 2].flag.eq(0).mean(),
        "n_prompts": len(d),
    }
    return r


def seed_summary(d, group_cols=("model",), fn=run_metrics):
    """Metrics per seed, then mean and SD over seeds."""
    rows = []
    for key, g in d.groupby(list(group_cols) + ["seed"]):
        r = fn(g)
        r.update(dict(zip(list(group_cols) + ["seed"], key)))
        rows.append(r)
    S = pd.DataFrame(rows)
    num = [c for c in S.columns if c not in list(group_cols) + ["seed"]]
    mean = S.groupby(list(group_cols))[num].mean()
    sd = S.groupby(list(group_cols))[num].std(ddof=1)
    return S, mean, sd


# ---------------------------------------------------------------- family-clustered bootstrap
_W = {}


def weights(n_fam, B=5000, seed=2026):
    """Same multinomial resampling weights for every metric with the same family set (paired tests)."""
    if (n_fam, B, seed) not in _W:
        rng = np.random.default_rng(seed)
        _W[(n_fam, B, seed)] = rng.multinomial(n_fam, np.ones(n_fam) / n_fam, size=B).astype(float)
    return _W[(n_fam, B, seed)]


def boot_rate(runs, mask_fn, hit_fn, fams):
    """Seed-averaged rate with a family-clustered 95% interval. runs: list of per-seed frames."""
    fidx = {f: i for i, f in enumerate(fams)}
    W = weights(len(fams))
    vals, points = [], []
    for d in runs:
        fi = d.scenario_family_id.map(fidx).values
        m = mask_fn(d).values
        h = hit_fn(d).values.astype(float)
        C = np.zeros((len(fams), 2))
        np.add.at(C, (fi[m], 0), 1)
        np.add.at(C, (fi[m], 1), h[m])
        WC = W @ C
        vals.append(WC[:, 1] / np.maximum(WC[:, 0], 1e-9))
        points.append(h[m].mean())
    bs = np.mean(vals, 0)
    return float(np.mean(points)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_macro_f1(runs, true_fn, pred_fn, k, fams):
    """Seed-averaged macro-F1 over k classes with a family-clustered 95% interval."""
    fidx = {f: i for i, f in enumerate(fams)}
    W = weights(len(fams))
    vals, points = [], []

    def f1_from(CM):
        M = CM.reshape(-1, k, k)
        tp = np.diagonal(M, axis1=1, axis2=2)
        fp = M.sum(1) - tp
        fn = M.sum(2) - tp
        return (2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)).mean(1)

    for d in runs:
        fi = d.scenario_family_id.map(fidx).values
        idx = true_fn(d).values.astype(int) * k + pred_fn(d).values.astype(int)
        C = np.zeros((len(fams), k * k))
        np.add.at(C, (fi, idx), 1)
        vals.append(f1_from(W @ C))
        points.append(f1_from(C.sum(0, keepdims=True))[0])
    bs = np.mean(vals, 0)
    return float(np.mean(points)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def runs_of(d, model):
    x = d[d.model == model]
    return [g for _, g in x.groupby("seed")]


# ---------------------------------------------------------------- output helpers
def pct(x, nd=1):
    return "–" if pd.isna(x) else f"{100 * x:.{nd}f}"


def ci_pct(t, nd=1):
    p, lo, hi = t
    return f"{100 * p:.{nd}f} [{100 * lo:.{nd}f}, {100 * hi:.{nd}f}]"


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)
