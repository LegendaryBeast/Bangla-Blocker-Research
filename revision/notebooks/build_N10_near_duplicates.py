"""Builds N10_semantic_near_duplicates.ipynb (R2.2): do semantically similar scenarios cross the train/test boundary?

Every scenario of BanglaBlocker-Core (train, val, held-out test) and of the independent test set is embedded in all four
forms with two multilingual sentence encoders that cover Bangla (multilingual-E5-large, mean pooling with the
"query: " prefix; BGE-M3, CLS pooling). The similarity of two scenarios is the cosine similarity of their embeddings,
averaged over the four parallel forms. For every validation, test, independent, and training scenario the notebook
stores its five most similar TRAINING scenarios (a training scenario never matches itself). The analysis
(revision/scripts/c28_near_duplicates.py, local) uses the independent set, written by people outside the project, as
the reference for how close genuinely new writing gets to the training set, and re-scores every system on the
held-out scenarios that are, and are not, closer to the training set than that."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(r"""# N10 · Semantic near-duplicates between training and test scenarios (R2.2)

The split of BanglaBlocker-Core keeps *lexical* near-duplicates (and all four forms of a scenario) in one partition.
Reviewer 2 asks whether *semantically* similar scenarios still cross from training to test. This notebook measures it:

1. Every scenario (training, validation, held-out test, and the independent test set) is embedded in all four forms with
   two multilingual sentence encoders that cover Bangla: **multilingual-E5-large** (mean pooling, `query:` prefix, as
   recommended for symmetric similarity) and **BGE-M3** (CLS pooling).
2. The similarity of two scenarios is the cosine similarity of their embeddings, **averaged over the four parallel forms**.
3. For every scenario, the five most similar **training** scenarios are stored (a training scenario never matches itself).

The analysis runs locally (`revision/scripts/c28_near_duplicates.py`): the **independent set**, written by people outside
the project, shows how close genuinely new writing gets to the training set; held-out scenarios closer than that are
treated as semantic near-duplicates, and every system is re-scored on the held-out scenarios with and without them.

**Inputs:** the private dataset (`SecBangla_clean_master_with_splits.csv`, `independent_test_v1.csv`).
**GPU T4, Internet on** (the two encoders are downloaded). About 10–15 minutes. **Send back**
`/kaggle/working/near_duplicates_results.zip`."""),
    code(r'''import os, json, time, shutil, hashlib, gc
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

SMOKE = os.environ.get("BB_SMOKE", "0") == "1"            # local pipeline check only
assert torch.cuda.is_available() or SMOKE, "No GPU. Stop this run, set Settings -> Accelerator -> GPU T4, and run again."
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FORMS = ["bangla", "banglish", "code_mix", "english"]
IND_SHA256 = "cc295dfb1387d7e4ac110b39ec37acba3287f85260dea139a6d0f9900fbb52fa"
# name | pooling | prefix   (override with BB_MODELS="name|pool|prefix;name|pool|prefix" for a local check)
MODELS = [m.split("|") for m in os.environ.get("BB_MODELS", "intfloat/multilingual-e5-large|mean|query: ;BAAI/bge-m3|cls|").split(";")]
MAX_LEN, BATCH, TOPK = int(os.environ.get("BB_MAX_LEN", 128)), 64, 5
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./work")
OUT = WORK / "near_duplicates"; OUT.mkdir(parents=True, exist_ok=True)

def find(name):
    roots = [Path("/kaggle/input")] if Path("/kaggle/input").exists() else []
    roots += [Path(p) for p in os.environ.get("BB_DATA", "").split(":") if p]
    hits = sorted(h for r in roots for h in r.rglob(name)); assert hits, f"attach the dataset with {name}"; return hits[0]

master = pd.read_csv(find("SecBangla_clean_master_with_splits.csv"))
ind_path = find("independent_test_v1.csv")
assert hashlib.sha256(ind_path.read_bytes()).hexdigest() == IND_SHA256, "independent set is not frozen_v1"
ind = pd.read_csv(ind_path); ind["split"] = "independent"
cols = ["id", "split", "domain", "security_intent", "decision", "hard_negative_type", "scenario_family_id"] + FORMS
S = pd.concat([master[cols], ind[cols]], ignore_index=True)
assert S.id.is_unique
if SMOKE:
    n_of = {"train": 120, "heldout_test": 40, "val": 30, "independent": 40}
    S = pd.concat([g.sample(min(len(g), n_of[sp]), random_state=0) for sp, g in S.groupby("split")], ignore_index=True)
print(S.split.value_counts().to_dict(), "| device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")'''),
    code(r'''@torch.no_grad()
def embed(texts, tok, model, pooling, prefix):
    out = []
    for i in range(0, len(texts), BATCH):
        enc = tok([prefix + str(t) for t in texts[i:i + BATCH]], padding=True, truncation=True, max_length=MAX_LEN,
                  return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            H = model(**enc).last_hidden_state.float()
        if pooling == "mean":
            m = enc["attention_mask"].unsqueeze(-1).float(); v = (H * m).sum(1) / m.sum(1).clamp_min(1)
        else:
            v = H[:, 0]
        out.append(F.normalize(v, dim=-1).cpu())
    return torch.cat(out)

train_idx = np.where(S.split.values == "train")[0]
summary = {}
for name, pooling, prefix in MODELS:
    slug = name.split("/")[-1]; t0 = time.time()
    if (OUT / f"nn_{slug}.csv.gz").exists():
        print("[skip]", slug); continue
    tok = AutoTokenizer.from_pretrained(name); model = AutoModel.from_pretrained(name).to(DEV).eval()
    E = {f: embed(S[f].astype(str).tolist(), tok, model, pooling, prefix) for f in FORMS}     # N x d per form, unit norm
    np.savez_compressed(OUT / f"emb_{slug}.npz", ids=S.id.values, **{f: E[f].numpy().astype(np.float16) for f in FORMS})
    K = {f: E[f][train_idx].to(DEV) for f in FORMS}
    rows = []
    for q0 in range(0, len(S), 512):                                   # every scenario against all training scenarios
        q = np.arange(q0, min(q0 + 512, len(S)))
        per = {f: (E[f][q].to(DEV) @ K[f].T) for f in FORMS}            # cosine per form
        mean = torch.stack([per[f] for f in FORMS]).mean(0)
        is_self = torch.tensor(S.id.values[q][:, None] == S.id.values[train_idx][None, :], device=DEV)
        mean = mean.masked_fill(is_self, -2.0)                          # a training scenario never matches itself
        val, idx = mean.topk(TOPK, dim=1)
        for r in range(len(q)):
            for k in range(TOPK):
                j = int(idx[r, k]); row = {"query_id": S.id.values[q[r]], "query_split": S.split.values[q[r]], "rank": k + 1,
                                           "train_id": S.id.values[train_idx[j]], "sim": float(val[r, k])}
                row.update({f"sim_{f}": float(per[f][r, j]) for f in FORMS})
                rows.append(row)
    NN = pd.DataFrame(rows); NN.to_csv(OUT / f"nn_{slug}.csv.gz", index=False)
    top1 = NN[NN["rank"] == 1]
    summary[slug] = {sp: {p: round(float(g.sim.quantile(p / 100)), 4) for p in (5, 25, 50, 75, 95, 99)} | {"max": round(float(g.sim.max()), 4)}
                     for sp, g in top1.groupby("query_split")}
    print(f"{slug}: {len(S)} scenarios x 4 forms in {time.time() - t0:.0f}s")
    print(pd.DataFrame(summary[slug]).T.to_string())
    del model, K, E; gc.collect()
    if DEV == "cuda": torch.cuda.empty_cache()'''),
    code(r'''# ---- a first look: the closest held-out/training pairs (English form) ----
slug = MODELS[0][0].split("/")[-1]
NN = pd.read_csv(OUT / f"nn_{slug}.csv.gz"); top = NN[(NN["rank"] == 1) & (NN.query_split == "heldout_test")].nlargest(15, "sim")
txt = S.set_index("id")
for _, r in top.iterrows():
    a, b = txt.loc[r.query_id], txt.loc[r.train_id]
    print(f"{r.sim:.3f} | test {r.query_id} [{a.decision}/{a.security_intent}] {a.english[:110]}")
    print(f"      | train {r.train_id} [{b.decision}/{b.security_intent}] {b.english[:110]}")
json.dump({"models": MODELS, "max_len": MAX_LEN, "summary": summary, "smoke": SMOKE, "torch": torch.__version__},
          open(OUT / "near_duplicates_summary.json", "w"), indent=1)
print("download:", shutil.make_archive(str(WORK / "near_duplicates_results"), "zip", root_dir=OUT))'''),
]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}),
          HERE / "N10_semantic_near_duplicates.ipynb")
print("wrote", HERE / "N10_semantic_near_duplicates.ipynb")
