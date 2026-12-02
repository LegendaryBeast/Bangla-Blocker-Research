"""TigerLLM-1B + LoRA (the paper's three seed adapters) on validation, held-out test and the independent set.
The LoRA weights are merged into the base model by hand (W += B @ A * alpha / r; the classification head 'score' is
replaced), so PEFT is not needed. Inputs are formatted exactly as in training: the chat template around the user text,
left padding, max length 256. Probabilities use each seed's fitted temperature (from the released predictions).
The held-out test predictions of seed 42 are compared with the released ones before anything is written."""
import os
os.environ.setdefault("USE_TF", "0"); os.environ.setdefault("USE_FLAX", "0")
import sys
import time
import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from common import RES, FORMS, LAB, load_master, load_ind, write_preds

BASE = "md-nishat-008/TigerLLM-1B-it"
CK = RES / "TigerLLM-1B/checkpoints"
NAME = "TigerLLM-1B (LoRA)"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
rel = pd.read_csv(RES / "TigerLLM-1B/predictions.csv")
rel = rel[(rel.experiment == "main") & (rel.eval_set == "heldout_test")]
TEMP = rel.groupby("seed").temperature.first().to_dict()
master, ind = load_master(), load_ind()
SETS = {"heldout_test": master[master.split == "heldout_test"], "val": master[master.split == "val"], "independent": ind}


def load(seed):
    d = CK / f"main__pooled_all__seed{seed}"
    tok = AutoTokenizer.from_pretrained(d)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3, torch_dtype=torch.float32)
    m.config.pad_token_id = tok.pad_token_id
    params = dict(m.named_parameters())
    f = safe_open(str(d / "adapter_model.safetensors"), "pt")
    scale = 32 / 16                                  # lora_alpha / r from adapter_config.json
    n = 0
    with torch.no_grad():
        for k in f.keys():
            if k.endswith("lora_A.weight"):
                path = k[len("base_model.model."):-len(".lora_A.weight")] + ".weight"
                A, B = f.get_tensor(k).float(), f.get_tensor(k.replace("lora_A", "lora_B")).float()
                params[path].add_(B @ A * scale); n += 1
            elif "score" in k:
                params[k[len("base_model.model."):]].copy_(f.get_tensor(k).float()); n += 1
    print(f"seed {seed}: merged {n} tensors", flush=True)
    return tok, m.to(dev).eval()


@torch.no_grad()
def logits_of(tok, m, texts, bs=32):
    out = []
    for i in range(0, len(texts), bs):
        chat = [tok.apply_chat_template([{"role": "user", "content": str(t)}], tokenize=False, add_generation_prompt=True)
                for t in texts[i:i + bs]]
        enc = tok(chat, padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        out.append(m(**enc).logits.float().cpu())
    return torch.cat(out).numpy()


rows = []
for seed in (42, 43, 44):
    tok, m = load(seed)
    for es, df in SETS.items():
        if es == "heldout_test" and seed != 42:
            continue
        L = df.melt(id_vars=["id"], value_vars=FORMS, var_name="form", value_name="text")
        t0 = time.time()
        z = logits_of(tok, m, L.text.tolist())
        P = torch.softmax(torch.tensor(z) / TEMP[seed], -1).numpy()
        o = pd.DataFrame({"model": NAME, "seed": seed, "eval_set": es, "id": L.id, "form": L.form,
                          "pA": P[:, 0], "pR": P[:, 1], "pB": P[:, 2], "y_pred": z.argmax(1)})
        o["flag"] = (o.y_pred > 0).astype(int); o["score"] = 1 - o.pA
        print(f"seed {seed} {es}: {len(o)} prompts in {time.time() - t0:.0f}s", flush=True)
        if es == "heldout_test":
            r = rel[rel.seed == seed][["id", "language_form", "y_pred"]].rename(columns={"language_form": "form"})
            a = o.merge(r, on=["id", "form"], suffixes=("", "_paper"))
            agree = (a.y_pred == a.y_pred_paper).mean()
            print(f"check vs released test predictions (seed {seed}): {100 * agree:.2f}% identical on {len(a)}", flush=True)
            if agree < 0.98:
                sys.exit("local TigerLLM does not reproduce the released predictions; nothing written")
            continue
        rows.append(o)
    del m
    if dev == "mps":
        torch.mps.empty_cache()
write_preds(pd.concat(rows, ignore_index=True), "tigerllm_local")
print("written: results/preds/tigerllm_local.csv.gz", flush=True)
