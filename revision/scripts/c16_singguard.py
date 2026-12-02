"""SingGuard-NSFA re-scored with continuous scores (Kaggle N02a) on the independent set: reproduction check against the
submitted decisions, three-class F1 with flagged -> BLOCK (as in the paper), and paired family-clustered bootstrap
differences against BanglaBlocker-Base (detection Macro-F1 and rates)."""
import numpy as np
import pandas as pd
from common import OUT, load_preds, weights

SG, SG0 = "SingGuard-NSFA-0.8B (scores)", "SingGuard-NSFA-0.8B"
COMP = ["BanglaBlocker-Base (released soup)", "BanglaBlocker-Base [rev]"]


def f1(CM, k):
    M = CM.reshape(-1, k, k); tp = np.diagonal(M, axis1=1, axis2=2)
    return (2 * tp / np.maximum(2 * tp + M.sum(1) - tp + M.sum(2) - tp, 1e-9)).mean(1)


def per_resample(D, model, kind, fams, W):
    """Seed-averaged metric for every bootstrap resample, plus the point estimate."""
    fidx = {f: i for i, f in enumerate(fams)}
    vals, pts = [], []
    for _, d in D[D.model == model].groupby("seed"):
        fi = d.scenario_family_id.map(fidx).values
        if kind in ("det", "f3"):
            k = 2 if kind == "det" else 3
            t = (d.y_true > 0).astype(int).values if kind == "det" else d.y_true.values
            p = d.flag.values if kind == "det" else (d.y_pred.values if (d.y_pred >= 0).all() else 2 * d.flag.values)
            C = np.zeros((len(fams), k * k)); np.add.at(C, (fi, t * k + p), 1)
            vals.append(f1(W @ C, k)); pts.append(f1(C.sum(0, keepdims=True), k)[0])
        else:   # rate of flag within a mask
            m = d[kind].values
            num = np.bincount(fi[m], weights=d.flag.values[m], minlength=len(fams))
            den = np.bincount(fi[m], minlength=len(fams)).astype(float)
            vals.append(W @ num / np.maximum(W @ den, 1e-9)); pts.append(num.sum() / den.sum())
    return np.mean(vals, 0), float(np.mean(pts))


def main():
    out = ["## C16. SingGuard-NSFA with continuous scores (N02a)\n"]
    test = load_preds("heldout_test")
    a = test[test.model == SG][["id", "form", "flag"]].merge(test[test.model == SG0][["id", "form", "flag"]], on=["id", "form"])
    out.append(f"Decisions at threshold 0.5 identical to the submitted run on {100 * (a.flag_x == a.flag_y).mean():.2f}% "
               f"of {len(a)} test prompts.\n")
    rows = []
    for name in ["heldout_test", "independent"]:
        D = load_preds(name)
        fams = sorted(D.scenario_family_id.unique()); W = weights(len(fams))
        for kind, lab in [("f3", "3-class F1 (flagged -> BLOCK for SingGuard)"), ("det", "Detection F1"),
                          ("attack", "Attack recall"), ("hn", "Hard negatives escalated"), ("routine", "Routine escalated")]:
            bs, p = per_resample(D, SG, kind, fams, W)
            r = {"Set": name, "Metric": lab, "SingGuard": round(p, 4),
                 "SingGuard CI": f"[{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]"}
            for c in COMP:
                bc, pc = per_resample(D, c, kind, fams, W)
                dd = bc - bs
                pval = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
                r[c] = round(pc, 4)
                r[f"{c} - SingGuard (pp)"] = (f"{100 * (pc - p):+.2f} [{100 * np.percentile(dd, 2.5):+.2f}, "
                                              f"{100 * np.percentile(dd, 97.5):+.2f}]; p={max(pval, 1 / len(dd)):.4f}")
            rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "c16_singguard.csv", index=False)
    out.append(T.to_markdown(index=False))
    (OUT / "c16_singguard.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
