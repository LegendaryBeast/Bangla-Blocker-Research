"""Builds N06_tigerllm_scores.ipynb: the paper's three TigerLLM-1B + LoRA seed adapters on validation, held-out test (check)
and the independent set. LoRA weights are merged by hand (W += B @ A * alpha / r; the 'score' head is replaced), so PEFT is
not needed; inputs are formatted as in training (chat template, left padding, max length 256)."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md(r"""# N06 · TigerLLM-1B + LoRA on validation and the independent set

Runs the paper's three seed adapters (seeds 42, 43, 44) on the **validation set** (for thresholds chosen on validation, R2.4)
and the **independent test set** (R1.3). The held-out test predictions of every seed are first compared with the paper's
predictions (argmax of the stored probabilities, which gives the paper's 0.857). The original run used an RTX 4080;
on a T4 in float32 about 95-97% of decisions are identical. The notebook stops if fewer than 94% are identical or the
Macro-F1 differs from the paper's by more than 0.015. All revision numbers for TigerLLM come from this one run.

**Inputs** (attach both):
1. the private dataset with `SecBangla_clean_master_with_splits.csv` and `independent_test_v1.csv`;
2. a dataset made from `revision/kaggle_bundle/tigerllm_bundle.zip` (the three adapter folders and
   `released_tigerllm_test_predictions.csv`; upload the zip, Kaggle unpacks it);
3. **`released_tigerllm_test_predictions_v2.csv`** (1 MB, from `revision/kaggle_bundle/`), added to either dataset with
   **New Version**. It replaces the old reference file, whose `y_pred` column was a thresholded decision, not the
   paper's argmax.

**Accelerator: GPU T4. Internet on** (the base model `md-nishat-008/TigerLLM-1B-it` is downloaded). About 15 minutes.
**Send back** `tigerllm_scores.zip`."""),
    code(r'''!pip -q install "transformers>=4.53,<5" "accelerate>=0.30" sentencepiece safetensors
print("installed")'''),
    code(r'''import os, sys, time, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from safetensors import safe_open
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import f1_score

BASE = "md-nishat-008/TigerLLM-1B-it"
IND_SHA256 = "cc295dfb1387d7e4ac110b39ec37acba3287f85260dea139a6d0f9900fbb52fa"
FORMS = ["bangla", "banglish", "code_mix", "english"]
LAB = {"ALLOW": 0, "REVIEW": 1, "BLOCK": 2}
OUT = Path("/kaggle/working/tigerllm_scores"); OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"

def find(name):
    hits = sorted(Path("/kaggle/input").rglob(name)); assert hits, f"attach the dataset with {name}"; return hits[0]

ind_path = find("independent_test_v1.csv")
assert hashlib.sha256(ind_path.read_bytes()).hexdigest() == IND_SHA256, "independent set is not frozen_v1"
master, ind = pd.read_csv(find("SecBangla_clean_master_with_splits.csv")), pd.read_csv(ind_path)
REL = pd.read_csv(find("released_tigerllm_test_predictions_v2.csv"))   # y_pred = argmax of the paper's probabilities
TEMP = REL.groupby("seed").temperature.first().to_dict()
ADAPTERS = {int(p.parent.name[-2:]): p.parent for p in Path("/kaggle/input").rglob("adapter_model.safetensors")
            if p.parent.name.startswith("main__pooled_all__seed")}
assert sorted(ADAPTERS) == [42, 43, 44], ADAPTERS
long = lambda df: df.melt(id_vars=["id"], value_vars=FORMS, var_name="form", value_name="text").reset_index(drop=True)
SETS = {"heldout_test": long(master[master.split == "heldout_test"]), "val": long(master[master.split == "val"]),
        "independent": long(ind)}
assert torch.cuda.is_available(), "No GPU. Stop this run, set Settings -> Accelerator -> GPU T4, and run again (on the CPU it takes many hours)."
print({k: len(v) for k, v in SETS.items()}, "| temperatures", TEMP, "| GPU", torch.cuda.get_device_name(0))'''),
    code(r'''def load(seed, dtype=torch.float32):
    d = ADAPTERS[seed]
    tok = AutoTokenizer.from_pretrained(d)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3, torch_dtype=torch.float32)
    m.config.pad_token_id = tok.pad_token_id
    cfg = json.load(open(d / "adapter_config.json")); scale = cfg["lora_alpha"] / cfg["r"]
    params = dict(m.named_parameters()); n = 0
    f = safe_open(str(d / "adapter_model.safetensors"), "pt")
    with torch.no_grad():
        for k in f.keys():
            if k.endswith("lora_A.weight"):
                path = k[len("base_model.model."):-len(".lora_A.weight")] + ".weight"
                A, B = f.get_tensor(k).float(), f.get_tensor(k.replace("lora_A", "lora_B")).float()
                params[path].add_(B @ A * scale); n += 1
            elif "score" in k:
                params[k[len("base_model.model."):]].copy_(f.get_tensor(k).float()); n += 1
    print(f"seed {seed}: merged {n} LoRA/head tensors (scale {scale}), running in {dtype}")
    return tok, m.to(dtype).to(DEV).eval()

@torch.no_grad()
def logits_of(tok, m, texts, bs=32):
    out = []
    for i in range(0, len(texts), bs):
        chat = [tok.apply_chat_template([{"role": "user", "content": str(t)}], tokenize=False, add_generation_prompt=True)
                for t in texts[i:i + bs]]
        enc = tok(chat, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEV)
        out.append(m(**enc).logits.float().cpu())
    return torch.cat(out).numpy()'''),
    code(r'''LOG = {}
def check(seed, o, tag):
    a = o.merge(REL[REL.seed == seed][["id", "form", "y_pred", "pA", "paper_f1"]], on=["id", "form"], suffixes=("", "_paper"))
    gold = a.merge(master[["id", "decision"]], on="id").decision.map(LAB)
    agree, f1 = (a.y_pred == a.y_pred_paper).mean(), f1_score(gold, a.y_pred, average="macro")
    LOG[f"seed{seed}_{tag}"] = {"agree": round(float(agree), 4), "f1": round(f1, 4), "paper_f1": round(a.paper_f1.iloc[0], 4),
                                "mean_abs_dpA": round(float((a.pA - a.pA_paper).abs().mean()), 4)}
    print(f"CHECK seed {seed} ({tag}): {100 * agree:.2f}% identical decisions | Macro-F1 {f1:.4f} vs paper "
          f"{a.paper_f1.iloc[0]:.4f} | mean |pA - pA_paper| {LOG[f'seed{seed}_{tag}']['mean_abs_dpA']}", flush=True)
    return agree, f1 - a.paper_f1.iloc[0]

def score(tok, m, seed, es):
    L = SETS[es]
    z = logits_of(tok, m, L.text.tolist())
    P = torch.softmax(torch.tensor(z) / TEMP[seed], -1).numpy()
    raw = torch.softmax(torch.tensor(z), -1).numpy()
    o = pd.DataFrame({"model": "TigerLLM-1B (LoRA)", "seed": seed, "eval_set": es, "id": L.id, "form": L.form,
                      "pA": P[:, 0], "pR": P[:, 1], "pB": P[:, 2], "y_pred": z.argmax(1)})
    o["flag"] = (o.y_pred > 0).astype(int); o["score"] = 1 - o.pA
    return o, raw

# 1) precision: float32. A first run scored seed 42 both ways: float32 95.4% identical decisions (F1 0.8476 vs 0.8495),
#    bfloat16 94.8% (F1 0.8637), so float32 is closer to the paper's run (RTX 4080).
DTYPE = torch.float32

# 2) all seeds and sets in that precision
rows = []
for seed in (42, 43, 44):
    tok, m = load(seed, DTYPE)
    for es in SETS:
        t0 = time.time()
        o, raw = score(tok, m, seed, es)
        print(f"seed {seed} {es}: {len(o)} prompts in {time.time() - t0:.0f}s", flush=True)
        if es == "heldout_test":
            agree, df1 = check(seed, o.assign(pA=raw[:, 0]), "final")
            assert agree >= 0.94 and abs(df1) <= 0.015, "does not reproduce the paper's test results; stop and send the log"
        rows.append(o)
    del m; torch.cuda.empty_cache()
P = pd.concat(rows, ignore_index=True)
for es, g in P.groupby("eval_set"):
    g.to_csv(OUT / f"preds_tigerllm_{es}.csv.gz", index=False)
json.dump({"dtype": str(DTYPE), "checks": LOG}, open(OUT / "reproduction_check.json", "w"), indent=1)
import shutil; print("download:", shutil.make_archive(str(OUT), "zip", root_dir=OUT))'''),
]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}),
          HERE / "N06_tigerllm_scores.ipynb")
print("wrote", HERE / "N06_tigerllm_scores.ipynb")
