"""Put the predictions that already exist into the standard schema (revision/results/preds/).

- heldout_test: every system of the submitted paper, from the released predictions file
- val: XLM-R Base, XLM-R Large and BanglaBERT, the only systems whose validation predictions were saved
"""
import numpy as np
import pandas as pd
from common import HELDOUT, RES, FORMS, LAB, write_preds


def released_test():
    p = pd.read_csv(HELDOUT)
    # TF-IDF comes from c1_tfidf.py instead, so that its validation and test predictions are from the same model
    # (scikit-learn 1.7.2 here vs 1.8 in the paper: 99% identical test decisions). Re-run c1 with 1.8 before final numbers.
    p = p[~p.model.str.startswith("TF-IDF")]
    # The released soup comes from c6_bb_base_local.py (validated against these rows), so that its validation,
    # test and independent-set predictions come from one run of one checkpoint.
    p = p[p.model != "BanglaBlocker-Base (released soup)"]
    p["eval_set"] = "heldout_test"
    write_preds(p, "released_heldout_test")
    print("released test predictions:", p.groupby(["model"]).size().to_dict())


def from_prob_file(f, model, seed, form_col):
    x = pd.read_csv(f)
    o = pd.DataFrame({"model": model, "seed": seed, "eval_set": "val", "id": x.id, "form": x[form_col]})
    o["pA"], o["pR"], o["pB"] = x.p_ALLOW, x.p_REVIEW, x.p_BLOCK
    o["y_pred"] = x.y_pred.map(LAB).values
    o["flag"] = (o.y_pred > 0).astype(int)
    o["score"] = o.pR + o.pB
    return o


def validation_sets():
    out = []
    for s in (42, 43, 44):
        out.append(from_prob_file(RES / f"xlmr_base_splits_v2/predictions/main_all_val_seed{s}.csv",
                                  "XLM-R Base", s, "source_text_variant"))
        out.append(from_prob_file(RES / f"XLM-Large/outputs/xlmr_large_splits_v2/predictions/main_all_val_seed{s}.csv",
                                  "XLM-R Large", s, "source_text_variant"))
        for f in FORMS:  # BanglaBERT: one model per language form
            out.append(from_prob_file(RES / f"BanglaBert-1B/outputs/banglabert/predictions/main_{f}_val_seed{s}.csv",
                                      "BanglaBERT", s, "text_variant"))
    v = pd.concat(out, ignore_index=True)
    chk = v.groupby(["model", "seed"]).size()
    assert (chk == 1800).all(), chk
    write_preds(v, "existing_val")
    print("validation predictions:", chk.to_dict())


if __name__ == "__main__":
    released_test()
    validation_sets()
