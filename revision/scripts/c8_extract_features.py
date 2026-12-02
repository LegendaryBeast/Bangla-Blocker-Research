"""Cache the frozen parts of the released BanglaBlocker-Base checkpoint for every prompt of val, held-out test and the
independent set: the pooled representation h, the intent probabilities and the decision logits under the default
(predicted-domain) policy. h and p(intent) do not depend on the policy, so any adaptation of the policy layer or the
decision head can then be trained on the CPU in seconds. Also saves the policy/FiLM/decision-head weights."""
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from common import ROOT, OUT, FORMS, load_master, load_ind

MODEL = os.environ.get("BB_MODEL", "base")                      # base | large
SUF = "" if MODEL == "base" else f"_{MODEL}"
MODEL_DIR = ROOT / f"hf_models/banglablocker-{MODEL}"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True).to(dev).eval()
normalize = sys.modules[type(model).__module__].normalize_security_text

master, ind = load_master(), load_ind()
sets = {"val": master[master.split == "val"], "heldout_test": master[master.split == "heldout_test"], "independent": ind}
sets = {k: v for k, v in sets.items() if k in os.environ.get("BB_SETS", ",".join(sets)).split(",")}
feat = {}
with torch.no_grad():
    for es, df in sets.items():
        L = df.melt(id_vars=["id"], value_vars=FORMS, var_name="form", value_name="text")
        H, I, Z, D = [], [], [], []
        for i in range(0, len(L), 64):
            enc = tok([normalize(t) for t in L.text.iloc[i:i + 64]], padding=True, truncation=True,
                      max_length=model.config.max_length, return_tensors="pt").to(dev)
            o = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            H.append(o.hidden_state.float().cpu()); I.append(o.intent_logits.float().softmax(-1).cpu())
            Z.append(o.logits.float().cpu()); D.append(o.domain_logits.float().softmax(-1).cpu())
        feat[es] = dict(id=L.id.values, form=L.form.values, h=torch.cat(H).numpy(), p_int=torch.cat(I).numpy(),
                        z=torch.cat(Z).numpy(), p_dom=torch.cat(D).numpy())
        print(es, feat[es]["h"].shape)
OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / f"c8_features{SUF}.npz", **{f"{es}__{k}": v for es, f in feat.items() for k, v in f.items()})
torch.save({"policy": model.policy.weight.detach().cpu(), "film": model.film.state_dict(),
            "dec_head": model.dec_head.state_dict(), "temperature": float(model.config.temperature)},
           OUT / f"c8_policy_head_weights{SUF}.pt")
print("saved features and head weights")
