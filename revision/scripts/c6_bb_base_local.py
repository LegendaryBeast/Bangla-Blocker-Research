"""Run the released BanglaBlocker-Base checkpoint (weight-averaged 'soup', hf_models/banglablocker-base) locally on
validation, held-out test and the independent set. The test predictions are first compared with the paper's
released soup predictions; the run is written only if they agree."""
import os
os.environ.setdefault("USE_TF", "0")          # transformers would import TensorFlow, which segfaults on this Mac
os.environ.setdefault("USE_FLAX", "0")
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer
from common import ROOT, HELDOUT, FORMS, LAB, load_master, load_ind, write_preds

MODEL_DIR = ROOT / "hf_models/banglablocker-base"
NAME = "BanglaBlocker-Base (released soup)"
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True).to(dev).eval()
print("device:", dev, "| max_length:", model.config.max_length, "| temperature:", round(float(model.config.temperature), 4))

master, ind = load_master(), load_ind()
sets = {"heldout_test": master[master.split == "heldout_test"], "val": master[master.split == "val"], "independent": ind}
out = []
for es, df in sets.items():
    L = df.melt(id_vars=["id"], value_vars=FORMS, var_name="form", value_name="text")
    t0 = time.time()
    res = model.predict(L.text.tolist(), tok, batch_size=64)
    P = np.array([[r["probabilities"]["ALLOW"], r["probabilities"]["REVIEW"], r["probabilities"]["BLOCK"]] for r in res])
    o = pd.DataFrame({"model": NAME, "seed": 0, "eval_set": es, "id": L.id, "form": L.form,
                      "pA": P[:, 0], "pR": P[:, 1], "pB": P[:, 2]})
    o["y_pred"] = P.argmax(1)
    o["flag"] = (o.y_pred > 0).astype(int)
    o["score"] = 1 - o.pA
    out.append(o)
    print(f"{es}: {len(o)} prompts in {time.time() - t0:.0f}s")
R = pd.concat(out, ignore_index=True)

# check: same decisions as the paper's released-soup test predictions?
rel = pd.read_csv(HELDOUT)
rel = rel[rel.model == NAME][["id", "form", "y_pred", "y_true"]]
a = R[R.eval_set == "heldout_test"].merge(rel, on=["id", "form"], suffixes=("", "_paper"))
agree = (a.y_pred == a.y_pred_paper).mean()
print(f"test: identical decisions on {100 * agree:.2f}% of {len(a)} prompts; macro-F1 local "
      f"{f1_score(a.y_true, a.y_pred, average='macro'):.4f} vs paper {f1_score(a.y_true, a.y_pred_paper, average='macro'):.4f}")
if agree < 0.99:
    sys.exit("Local run does not reproduce the released predictions; not written.")
write_preds(R, "bb_base_soup_local")
print("written: results/preds/bb_base_soup_local.csv.gz")
