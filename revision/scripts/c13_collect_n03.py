"""Put the N03 revision runs (Kaggle) into the standard prediction schema, so that c4 (operating points) and
c5 (independent set) include them. Input: revision/results/kaggle_N03/revision_runs/<variant>/seed<k>/predictions_*.csv.gz
Model names carry '[rev]': these runs were trained in the revision session, not the submitted runs of Table 9."""
import glob
import json
import pandas as pd
from common import OUT, write_preds

NAMES = {"full": "BanglaBlocker-Base [rev]", "matched_baseline": "Matched XLM-R Base [rev]",
         "backbone_only": "XLM-R Base, backbone only [rev]"}
SETS = {"val": "val", "test": "heldout_test", "ind": "independent"}
out = []
for done in sorted(glob.glob(str(OUT / "kaggle_N03/revision_runs/*/seed*/done.json"))):
    s = json.load(open(done))
    assert not s["smoke_run"], done
    for f, es in SETS.items():
        p = pd.read_csv(done.replace("done.json", f"predictions_{f}.csv.gz"))
        o = pd.DataFrame({"model": NAMES[s["variant"]], "seed": s["seed"], "eval_set": es, "id": p.id, "form": p.text_view,
                          "pA": p.p_ALLOW, "pR": p.p_REVIEW, "pB": p.p_BLOCK, "y_pred": p.pred_id})
        o["flag"] = (o.y_pred > 0).astype(int)
        o["score"] = 1 - o.pA
        out.append(o)
P = pd.concat(out, ignore_index=True)
chk = P.groupby(["model", "eval_set"]).size().unstack()
print(chk)
assert (chk["heldout_test"] == 3 * 3600).all() and (chk["val"] == 3 * 1800).all() and (chk["independent"] == 3 * 1800).all()
write_preds(P, "n03_revision_runs")
print("written: results/preds/n03_revision_runs.csv.gz")
