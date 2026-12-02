"""BanglaBlocker-Large release model (N09a: weight average of three seeds, temperature on validation) into the
standard schema as 'BanglaBlocker-Large (released soup)'. Probabilities are the raw ones (decisions do not depend on T)."""
import pandas as pd
from common import OUT, write_preds

D = OUT / "kaggle_N09a/banglablocker_large_release/release"
out = []
for f, es in [("val", "val"), ("test", "heldout_test"), ("ind", "independent")]:
    p = pd.read_csv(D / f"soup_predictions_{f}.csv.gz")
    o = pd.DataFrame({"model": "BanglaBlocker-Large (released soup)", "seed": 0, "eval_set": es, "id": p.id, "form": p.text_view,
                      "pA": p.p_ALLOW, "pR": p.p_REVIEW, "pB": p.p_BLOCK, "y_pred": p.pred_id})
    o["flag"] = (o.y_pred > 0).astype(int); o["score"] = 1 - o.pA; out.append(o)
P = pd.concat(out, ignore_index=True); print(P.groupby("eval_set").size().to_dict())
write_preds(P, "n09a_large_release"); print("written")
