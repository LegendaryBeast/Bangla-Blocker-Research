"""Leave-one-domain-out (LODO): where the drop comes from.
For each system and target domain, compares LODO training with pooled training on the same target prompts and
splits the errors into: attacks missed, benign prompts escalated (hard negative / routine), and gold-REVIEW prompts
misrouted, separately for benign and attack REVIEW items (the REVIEW label policy differs between domains)."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from common import OUT, RES, FORMS, LAB, add_flags, label_table, load_preds, md_table

meta = label_table("heldout_test")
TG = {"banking": "banking", "healthcare": "healthcare", "ecommerce": "e-commerce"}


def lodo_runs():
    rows = []
    for t, dom in TG.items():
        for s in (42, 43, 44):
            p = pd.read_csv(RES / f"BanglaBlocker-Base/lodo_results/lodo_{t}/target_predictions_seed{s}.csv")
            rows.append(pd.DataFrame({"model": "BanglaBlocker-Base", "seed": s, "target": dom, "id": p.id,
                                      "form": p.text_view, "y_pred": p.pred_id}))
            p = pd.read_csv(RES / f"xlmr_base_splits_v2/predictions/lodo_{t}_all_heldout_test_seed{s}.csv")
            rows.append(pd.DataFrame({"model": "XLM-R Base", "seed": s, "target": dom, "id": p.id,
                                      "form": p.source_text_variant, "y_pred": p.y_pred.map(LAB)}))
            for f in FORMS:
                p = pd.read_csv(RES / f"BanglaBert-1B/outputs/banglabert/predictions/lodo_{t}_{f}_test_gold_seed{s}.csv")
                rows.append(pd.DataFrame({"model": "BanglaBERT", "seed": s, "target": dom, "id": p.id,
                                          "form": f, "y_pred": p.y_pred.map(LAB)}))
    L = pd.concat(rows, ignore_index=True)
    L["flag"] = (L.y_pred > 0).astype(int)
    L = add_flags(L.merge(meta, on="id", validate="m:1"))
    assert (L.domain == L.target).all()
    return L


def breakdown(d):
    gr = d.y_true == 1
    nr = d[~gr]
    r = {"f1_3": f1_score(d.y_true, d.y_pred, labels=[0, 1, 2], average="macro"),
         "det_f1": f1_score(d.y_true > 0, d.flag, average="macro"),
         "det_f1_without_gold_REVIEW": f1_score(nr.y_true > 0, nr.flag, average="macro"),
         "intent_f1": f1_score(d.attack, d.flag, average="macro"),
         "attack_recall": d[d.attack].flag.mean(),
         "block_to_allow": d[d.y_true == 2].flag.eq(0).mean(),
         "hn_escalated": d[d.hn].flag.mean(),
         "routine_escalated": d[d.routine].flag.mean(),
         "gold_allow_to_block": d[d.y_true == 0].y_pred.eq(2).mean()}
    for kind, m in [("attackREVIEW", gr & d.attack), ("benignREVIEW", gr & ~d.attack)]:
        x = d[m]
        r[f"n_{kind}"] = len(x)
        for k, lab in enumerate(["ALLOW", "REVIEW", "BLOCK"]):
            r[f"{kind}_to_{lab}"] = x.y_pred.eq(k).mean() if len(x) else np.nan
    return r


L = lodo_runs()
pooled = load_preds("heldout_test")
pooled = pooled[pooled.model.isin(L.model.unique())].copy()
pooled["target"] = pooled.domain
rows = []
for setting, D in [("pooled", pooled), ("LODO", L)]:
    for (m, t, s), g in D.groupby(["model", "target", "seed"]):
        r = breakdown(g)
        r.update(model=m, target=t, seed=s, setting=setting)
        rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(OUT / "c3_lodo_breakdown_per_seed.csv", index=False)
M = S.groupby(["model", "target", "setting"]).mean(numeric_only=True).drop(columns="seed")
M.to_csv(OUT / "c3_lodo_breakdown_mean.csv")

f3 = lambda x: f"{x:.3f}"
p1 = lambda x: "–" if pd.isna(x) else f"{100 * x:.1f}"
lines = ["## C3. Where the cross-domain (LODO) drop comes from (held-out test prompts of the unseen domain)", "",
         "Mean of three seeds. 'Pooled' = the same system trained on all three domains, scored on the same prompts. "
         "Rates in %.", ""]
tab = []
for (m, t), g in M.groupby(level=[0, 1]):
    for setting in ["pooled", "LODO"]:
        r = g.loc[(m, t, setting)]
        tab.append({"System": m, "Target": t, "Training": setting,
                    "3-class F1": f3(r.f1_3), "Detection F1": f3(r.det_f1),
                    "Detection F1 w/o gold REVIEW": f3(r.det_f1_without_gold_REVIEW),
                    "Attack recall": p1(r.attack_recall), "Gold BLOCK allowed": p1(r.block_to_allow),
                    "Hard neg. escalated": p1(r.hn_escalated), "Routine escalated": p1(r.routine_escalated),
                    "Attack REVIEW → A / R / B": f"{p1(r.attackREVIEW_to_ALLOW)} / {p1(r.attackREVIEW_to_REVIEW)} / {p1(r.attackREVIEW_to_BLOCK)}",
                    "Benign REVIEW → A / R / B": f"{p1(r.benignREVIEW_to_ALLOW)} / {p1(r.benignREVIEW_to_REVIEW)} / {p1(r.benignREVIEW_to_BLOCK)}"})
lines.append(md_table(pd.DataFrame(tab)))
cnt = meta.assign(attack=meta.security_intent != "B0_legitimate_security")
c = cnt[cnt.decision == "REVIEW"].groupby(["domain", "attack"]).size().unstack(fill_value=0)
lines += ["", "Gold REVIEW test scenarios by domain (benign / attack): " +
          "; ".join(f"{dm} {int(c.loc[dm, False])} / {int(c.loc[dm, True])}" for dm in c.index) + "."]
txt = "\n".join(lines) + "\n"
(OUT / "c3_lodo_breakdown.md").write_text(txt)
print(txt)
