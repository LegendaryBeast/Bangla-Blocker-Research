"""Builds N08_banglabert_independent.ipynb: BanglaBERT re-trained exactly as in the paper (notebooks/01_baseline_banglabert,
main experiment only: one model per language form, seeds 42-44, 12 epochs, lr 2e-5, batch 32, class-weighted CE, best
epoch on validation Macro-F1, csebuetnlp normaliser), then scored on validation, held-out test, and the independent set.
The submitted weights were not saved, so the model must be re-trained. GPU training is not bit-for-bit repeatable, so
the check compares test Macro-F1 with the paper's runs instead of requiring identical decisions."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

# Paper's runs (Results/BanglaBert-1B/outputs/banglabert/predictions/main_<form>_test_gold_seed<s>.csv): test Macro-F1
PAPER_F1 = {('bangla', 42): 0.8844, ('bangla', 43): 0.8886, ('bangla', 44): 0.8937,
            ('banglish', 42): 0.8649, ('banglish', 43): 0.8712, ('banglish', 44): 0.8635,
            ('code_mix', 42): 0.8945, ('code_mix', 43): 0.8900, ('code_mix', 44): 0.8876,
            ('english', 42): 0.8429, ('english', 43): 0.8279, ('english', 44): 0.8305}

cells = [
    md(r"""# N08 · BanglaBERT re-trained, with predictions on the independent set

The submitted BanglaBERT weights were not saved, so this notebook re-trains BanglaBERT **exactly as in the paper**
(`notebooks/01_baseline_banglabert.ipynb`, main experiment): one model per language form (bangla, banglish, code_mix,
english), seeds 42, 43, 44; 12 epochs, learning rate 2e-5, batch 32, warm-up 10%, weight decay 0.01, class-weighted
cross-entropy, maximum length 128, best epoch on validation Macro-F1; inputs passed through the csebuetnlp normaliser.

Each of the 12 models predicts the **validation set**, the **held-out test set**, and the **independent test set**.
The paper's own runs scored 0.870 ± 0.001 test Macro-F1 (the four form models pooled). GPU training is not bit-for-bit
repeatable, so the notebook compares each model's test Macro-F1 with the paper's run of the same form and seed, and
the pooled mean with 0.870; it prints the comparison and stops if the pooled mean is more than 0.015 away.

**Inputs:** the private dataset with `SecBangla_clean_master_with_splits.csv` and `independent_test_v1.csv`.
**GPU T4, Internet on** (BanglaBERT and the normaliser are downloaded). About 1.5–2 hours. Finished models are skipped on a
re-run (attach this notebook's own output). **Send back** `/kaggle/working/banglabert_revision_results.zip`."""),
    code(r'''!pip -q install "transformers>=4.44,<5" "scikit-learn>=1.3" 2>/dev/null
!pip -q install git+https://github.com/csebuetnlp/normalizer 2>/dev/null || echo "normaliser install failed"
print("installed")'''),
    code(r'''import os, gc, json, math, time, random, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

SMOKE = os.environ.get("BB_SMOKE", "0") == "1"            # local pipeline check only
assert torch.cuda.is_available() or SMOKE, "No GPU. Stop this run, set Settings -> Accelerator -> GPU T4, and run again."
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_NAME = "csebuetnlp/banglabert"
FORMS, SEEDS = ["bangla", "banglish", "code_mix", "english"], [42, 43, 44]
LABELS = ["ALLOW", "REVIEW", "BLOCK"]; LABEL2ID = {l: i for i, l in enumerate(LABELS)}; ID2LABEL = {i: l for l, i in LABEL2ID.items()}
N_LABELS = 3
# ---- the paper's settings (Results/BanglaBert-1B/outputs/banglabert/run_meta.json) ----
MAX_LEN, EPOCHS, LR, BATCH, GRAD_ACCUM = 128, 12, 2e-5, 32, 1
WARMUP_RATIO, WEIGHT_DECAY, MAX_GRAD_NORM, EVAL_BATCH = 0.1, 0.01, 1.0, 64
PAPER_F1 = ''' + repr(PAPER_F1) + r'''
PAPER_POOLED = 0.870
IND_SHA256 = "cc295dfb1387d7e4ac110b39ec37acba3287f85260dea139a6d0f9900fbb52fa"

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./work")
OUT = WORK / "banglabert_revision"; RUNS = OUT / "runs"; RUNS.mkdir(parents=True, exist_ok=True)

def find(name):
    roots = [Path("/kaggle/input")] if Path("/kaggle/input").exists() else []
    roots += [Path(p) for p in os.environ.get("BB_DATA", "").split(":") if p]
    hits = sorted(h for r in roots for h in r.rglob(name)); assert hits, f"attach the dataset with {name}"; return hits[0]

master = pd.read_csv(find("SecBangla_clean_master_with_splits.csv"))
ind_path = find("independent_test_v1.csv")
assert hashlib.sha256(ind_path.read_bytes()).hexdigest() == IND_SHA256, "independent set is not frozen_v1"
ind = pd.read_csv(ind_path)
assert master.id.is_unique
# same rows and order as the paper's loader (splits_v2 has no duplicate texts, so nothing is dropped)
train_df = master[master.split == "train"].reset_index(drop=True)
val_df = master[master.split == "val"].reset_index(drop=True)
test_df = master[master.split == "heldout_test"].reset_index(drop=True)
for v in FORMS:
    assert set(train_df[v]).isdisjoint(val_df[v]) and set(train_df[v]).isdisjoint(test_df[v]) and set(train_df[v]).isdisjoint(ind[v])
if SMOKE:
    train_df, val_df, test_df, ind = (d.sample(n, random_state=0).reset_index(drop=True) for d, n in
                                      [(train_df, 64), (val_df, 32), (test_df, 32), (ind, 32)])
    FORMS, SEEDS, EPOCHS = ["bangla", "english"], [42], 1
print({"train": len(train_df), "val": len(val_df), "test": len(test_df), "independent": len(ind)}, "| device", DEVICE,
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

try:
    from normalizer import normalize as _bn_normalize
    NORMALIZER = True
except Exception:
    NORMALIZER = False
assert NORMALIZER or SMOKE, "the csebuetnlp normaliser did not install; the paper used it (check Internet is on)"
print("csebuetnlp normaliser:", NORMALIZER)
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)'''),
    code(r'''# ---- copied from notebooks/01_baseline_banglabert.ipynb (common block v1.0.1 and cells 5-6) ----
def set_all_seeds(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def preprocess_text(text):
    if NORMALIZER:
        try: return _bn_normalize(str(text))
        except Exception: return str(text)
    return str(text)

class GuardDataset(Dataset):
    def __init__(self, df, text_col):
        self.texts = [preprocess_text(t) for t in df[text_col].tolist()]
        self.labels = [LABEL2ID[d] for d in df["decision"].tolist()]
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return {"text": self.texts[i], "label": self.labels[i]}

def make_collate():
    def collate(batch):
        enc = TOKENIZER([b["text"] for b in batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc
    return collate

def class_weights_from(df):
    counts = np.array([(df["decision"] == lab).sum() for lab in LABELS], dtype=np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    return torch.tensor(counts.sum() / (N_LABELS * counts), dtype=torch.float32)

@torch.no_grad()
def predict_logits(model, df, text_col):
    model.eval(); out = []
    for batch in DataLoader(GuardDataset(df, text_col), batch_size=EVAL_BATCH, shuffle=False, collate_fn=make_collate()):
        batch.pop("labels"); batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(out, 0)

def build_model(seed):
    set_all_seeds(seed)
    return AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=N_LABELS, id2label=ID2LABEL,
                                                              label2id=LABEL2ID).to(DEVICE)

def train_one(model, train_df, val_df, text_col, seed):
    """Best = highest validation Macro-F1 (as in the paper)."""
    set_all_seeds(seed)
    dl = DataLoader(GuardDataset(train_df, text_col), batch_size=BATCH, shuffle=True, drop_last=False, collate_fn=make_collate())
    total_steps = max(1, math.ceil(len(dl) / GRAD_ACCUM)) * EPOCHS
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad: (no_decay if ("bias" in n or "norm" in n.lower()) else decay).append(p)
    optim = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}], lr=LR)
    sched = get_linear_schedule_with_warmup(optim, int(WARMUP_RATIO * total_steps), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_from(train_df).to(DEVICE))
    hist, best_f1, best_state, best_epoch, step, t0 = [], -1.0, None, -1, 0, time.time()
    for epoch in range(EPOCHS):
        model.train(); running, nb = 0.0, 0; optim.zero_grad(set_to_none=True)
        for i, batch in enumerate(dl):
            labels = batch.pop("labels").to(DEVICE); batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss = loss_fn(model(**batch).logits.float(), labels) / GRAD_ACCUM
            loss.backward(); running += float(loss.item()) * GRAD_ACCUM; nb += 1
            if (i + 1) % GRAD_ACCUM == 0 or (i + 1) == len(dl):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], MAX_GRAD_NORM)
                optim.step(); sched.step(); optim.zero_grad(set_to_none=True); step += 1
        vp = predict_logits(model, val_df, text_col).argmax(1)
        vf1 = float(f1_score([LABEL2ID[d] for d in val_df.decision], vp, average="macro", labels=[0, 1, 2], zero_division=0))
        hist.append({"epoch": epoch, "step": step, "train_loss": running / max(nb, 1), "val_macro_f1": vf1, "elapsed_s": time.time() - t0})
        print(f"    epoch {epoch} step {step:4d} loss {running / max(nb, 1):.4f} val_macroF1 {vf1:.4f}", flush=True)
        if vf1 > best_f1:
            best_f1, best_epoch = vf1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state, strict=False)
    return model, pd.DataFrame(hist), best_f1, best_epoch, time.time() - t0
print("training code ready")'''),
    code(r'''def softmax(z):
    z = np.asarray(z, dtype=np.float64); z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def import_previous():
    n = 0
    if SMOKE or not Path("/kaggle/input").exists(): return 0
    for done in Path("/kaggle/input").rglob("banglabert_revision/runs/*/seed*/done.json"):
        dst = RUNS / done.parent.parent.name / done.parent.name
        if not (dst / "done.json").exists(): shutil.copytree(done.parent, dst, dirs_exist_ok=True); n += 1
    return n
print("imported finished models:", import_previous())

SETS = {"val": val_df, "heldout_test": test_df, "independent": ind}
for form in FORMS:
    for seed in SEEDS:
        rdir = RUNS / form / f"seed{seed}"
        if (rdir / "done.json").exists():
            print(f"[skip] {form} seed {seed}"); continue
        rdir.mkdir(parents=True, exist_ok=True)
        print(f"\n=========== {form} | seed {seed} ===========", flush=True)
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        model, hist, best_val, best_epoch, secs = train_one(build_model(seed), train_df, val_df, form, seed)
        hist.to_csv(rdir / "history.csv", index=False)
        summary = {"form": form, "seed": seed, "best_val_macro_f1": best_val, "best_epoch": best_epoch, "train_seconds": secs,
                   "normalizer": NORMALIZER, "smoke": SMOKE, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}
        for es, df in SETS.items():
            P = softmax(predict_logits(model, df, form))
            o = pd.DataFrame({"id": df.id, "form": form, "seed": seed, "eval_set": es, "y_true": df.decision.map(LABEL2ID),
                              "y_pred": P.argmax(1), "p_ALLOW": P[:, 0], "p_REVIEW": P[:, 1], "p_BLOCK": P[:, 2]})
            o.to_csv(rdir / f"predictions_{es}.csv.gz", index=False)
            summary[f"{es}_macro_f1"] = float(f1_score(o.y_true, o.y_pred, average="macro", labels=[0, 1, 2], zero_division=0))
        ref = PAPER_F1.get((form, seed))
        summary["paper_test_macro_f1"] = ref
        json.dump(summary, open(rdir / "done.json", "w"), indent=1)
        print(f"    test F1 {summary['heldout_test_macro_f1']:.4f} (paper {ref}) | independent F1 {summary['independent_macro_f1']:.4f} | "
              f"best epoch {best_epoch} | {secs / 60:.1f} min", flush=True)
        del model; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
print("\nall models finished")'''),
    code(r'''# ---- reproduction check and summary ----
rows = [json.load(open(f)) for f in sorted(RUNS.glob("*/seed*/done.json"))]
R = pd.DataFrame(rows)
R["diff_vs_paper"] = R.heldout_test_macro_f1 - R.paper_test_macro_f1
print(R[["form", "seed", "best_epoch", "heldout_test_macro_f1", "paper_test_macro_f1", "diff_vs_paper", "independent_macro_f1"]].round(4).to_string(index=False))
pooled = {}
for split in ("heldout_test", "independent"):
    vals = []
    for seed in sorted(R.seed.unique()):
        d = pd.concat([pd.read_csv(RUNS / f / f"seed{seed}" / f"predictions_{split}.csv.gz") for f in FORMS])
        vals.append(f1_score(d.y_true, d.y_pred, average="macro", labels=[0, 1, 2]))
    pooled[split] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"))
print(f"\npooled (four form models) test Macro-F1 {pooled['heldout_test'][0]:.4f} ± {pooled['heldout_test'][1]:.4f} "
      f"(paper {PAPER_POOLED}) | independent {pooled['independent'][0]:.4f} ± {pooled['independent'][1]:.4f}")
R.to_csv(OUT / "banglabert_runs.csv", index=False)
json.dump({"pooled": pooled, "paper_pooled": PAPER_POOLED, "normalizer": NORMALIZER, "torch": torch.__version__},
          open(OUT / "banglabert_summary.json", "w"), indent=1)
import transformers; print("transformers", transformers.__version__, "| torch", torch.__version__)
print("download:", shutil.make_archive(str(WORK / "banglabert_revision_results"), "zip", root_dir=OUT))
if not SMOKE:
    assert abs(pooled["heldout_test"][0] - PAPER_POOLED) <= 0.015, "re-trained BanglaBERT is far from the paper's runs; send the log (the zip is saved)"'''),
]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}),
          HERE / "N08_banglabert_independent.ipynb")
print("wrote", HERE / "N08_banglabert_independent.ipynb")
