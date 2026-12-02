"""Put the N08 BanglaBERT re-training runs (Kaggle) into the standard prediction schema, so that c4 (operating points,
one threshold per form model) and c5 (independent set) include them.
Input: revision/results/kaggle_N08/runs/<form>/seed<k>/predictions_{val,heldout_test,independent}.csv.gz"""
import glob
import json
import pandas as pd
from common import OUT, write_preds

out = []
for done in sorted(glob.glob(str(OUT / "kaggle_N08/runs/*/seed*/done.json"))):
    s = json.load(open(done)); assert not s["smoke"] and s["normalizer"], done
    for es in ("val", "heldout_test", "independent"):
        p = pd.read_csv(done.replace("done.json", f"predictions_{es}.csv.gz"))
        o = pd.DataFrame({"model": "BanglaBERT [rev]", "seed": s["seed"], "eval_set": es, "id": p.id, "form": p.form,
                          "pA": p.p_ALLOW, "pR": p.p_REVIEW, "pB": p.p_BLOCK, "y_pred": p.y_pred})
        o["flag"] = (o.y_pred > 0).astype(int); o["score"] = 1 - o.pA
        out.append(o)
P = pd.concat(out, ignore_index=True)
chk = P.groupby("eval_set").size(); print(chk)
assert chk["heldout_test"] == 3 * 3600 and chk["val"] == 3 * 1800 and chk["independent"] == 3 * 1800
write_preds(P, "n08_banglabert_runs"); print("written: results/preds/n08_banglabert_runs.csv.gz")
