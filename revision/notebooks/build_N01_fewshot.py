"""Builds N01_fewshot_adaptation_independent.ipynb. Edit the cells here and re-run this script."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# N01 · Few-shot adaptation of BanglaBlocker-Base to a new deployment (independent set)

**Question.** A new deployment has its own routing policy: the independent test set's REVIEW policy differs from
BanglaBlocker-Core's. How many of its own labelled scenarios does it need to recover performance if the whole model
(encoder included) is fine-tuned? The frozen-encoder methods were piloted on CPU (`revision/scripts/c9`); this notebook
adds full fine-tuning.

**Design** (all settings fixed before running; nothing is tuned on the scenarios that are scored):
- For each budget *k* and repeat *r*, *k* independent-set scenarios (all four forms) are drawn, stratified by decision ×
  domain, with exactly the same draw as the CPU pilot (seed `1000·k + r`). The remaining scenarios are the test set.
- Methods:
  - `zero_shot`: the released checkpoint, unchanged.
  - `ft`: full fine-tuning of the released checkpoint on the *k* scenarios.
  - `ft_replay`: the same, but every batch also contains as many BanglaBlocker-Core training scenarios (replay), to
    keep what the model already knows.
  - `xlmr_scratch`: plain `xlm-roberta-base` fine-tuned on the same *k* scenarios: shows what starting from
    BanglaBlocker is worth.
- Scored on the held-out independent scenarios and, to measure forgetting, on BanglaBlocker-Core's held-out test set.

**Inputs.**
- A private Kaggle dataset made from `revision/kaggle_bundle/`: `independent_test_v1.csv` and
  `SecBangla_clean_master_with_splits.csv`.
- The model is downloaded from Hugging Face (public).

**Accelerator.** GPU T4. About 1.5 h for the default settings. Results are appended after every run, so an
interrupted session loses at most one run.

**Outputs** (`/kaggle/working/fewshot_adaptation/`): `run_metrics.csv`, `summary.csv`, `curve.png`,
`predictions_independent.csv.gz`, `predictions_internal_test.csv.gz`, `draws.json`, `settings.json`.
Download the folder to `revision/results/kaggle_N01/` and run `revision/scripts/c11_adaptation_curve.py`.
""")

code(r"""
import os
os.environ["USE_TF"] = "0"; os.environ["USE_FLAX"] = "0"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
env = lambda k, d: os.environ.get(k, d)

# ---- settings (fixed in advance) ----
MODEL_ID       = env("BB_MODEL_ID", "tanzim-hasan/banglablocker-base")
MODEL_REVISION = env("BB_MODEL_REVISION", "9ce892a169e4965b329d81b532d8ceef8921df8b")   # pin; None for a local path
DATA_DIR       = env("BB_DATA_DIR", "")   # empty: find the attached Kaggle dataset that holds independent_test_v1.csv
OUT_DIR        = env("BB_OUT_DIR", "/kaggle/working/fewshot_adaptation")
IND_SHA256     = "cc295dfb1387d7e4ac110b39ec37acba3287f85260dea139a6d0f9900fbb52fa"    # frozen_v1

BUDGETS   = [15, 30, 60, 120, 225]      # requested k; the stratified draw rounds per stratum (actual k is recorded)
REPEATS   = 5
METHODS   = ["ft", "ft_replay", "xlmr_scratch"]
EPOCHS, MIN_STEPS, BATCH_SCEN = 10, 40, 8          # BATCH_SCEN scenarios = 32 prompts per batch (+32 replay)
LR_ENC, LR_HEAD, WEIGHT_DECAY, WARMUP = 2e-5, 1e-4, 0.01, 0.1
INTENT_WEIGHT = 0.5                                 # decision CE + 0.5 x intent CE, as in the original objective
EVAL_INTERNAL_TEST = True                           # forgetting check on BanglaBlocker-Core held-out test

SMOKE = env("BB_SMOKE", "0") == "1"                 # tiny local check of the code path
if SMOKE:
    BUDGETS, REPEATS, METHODS, EPOCHS, MIN_STEPS = [15], 1, ["ft", "ft_replay"], 1, 3
if MODEL_REVISION in ("", "None"):
    MODEL_REVISION = None
print("smoke test" if SMOKE else "full run", "|", MODEL_ID, MODEL_REVISION)
""")

code(r"""
import sys, json, time, math, random, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
AMP = dev == "cuda"
print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if dev == "cuda": torch.cuda.manual_seed_all(s)

LAB = {"ALLOW": 0, "REVIEW": 1, "BLOCK": 2}
FORMS = ["bangla", "banglish", "code_mix", "english"]
if not DATA_DIR:
    hits = sorted(Path("/kaggle/input").rglob("independent_test_v1.csv"))
    assert hits, "attach the Kaggle dataset that contains independent_test_v1.csv"
    DATA_DIR = str(hits[0].parent)
print("data folder:", DATA_DIR)
ind_path = Path(DATA_DIR) / "independent_test_v1.csv"
sha = hashlib.sha256(ind_path.read_bytes()).hexdigest()
assert sha == IND_SHA256, f"independent set is not frozen_v1: {sha}"
ind = pd.read_csv(ind_path, dtype=str, keep_default_na=False)
master = pd.read_csv(Path(DATA_DIR) / "SecBangla_clean_master_with_splits.csv", dtype=str, keep_default_na=False)
print("independent:", len(ind), "scenarios | core:", master.split.value_counts().to_dict())
""")

code(r"""
# ---- the same stratified draw as the CPU pilot (revision/scripts/c9_adaptation_pilot.py) ----
scen = ind.set_index("id")
strata = scen.decision + "|" + scen.domain
def draw(k, r):
    rng = np.random.default_rng(1000 * k + r)
    chosen = []
    for s, g in scen.groupby(strata):
        n = int(round(k * len(g) / len(scen)))
        chosen += list(rng.choice(g.index.values, size=min(n, len(g)), replace=False))
    return chosen

draws = {f"{k}_{r}": draw(k, r) for k in BUDGETS for r in range(REPEATS)}
json.dump(draws, open(out / "draws.json", "w"))
print({k: len(v) for k, v in draws.items()})
""")

code(r"""
# ---- model, tokenizer, normaliser; prompts tokenised once ----
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
bb = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True)
normalize = sys.modules[type(bb).__module__].normalize_security_text
MAXLEN = bb.config.max_length
INTENTS = list(bb.config.intent_labels)
BASE_STATE = {k: v.detach().clone() for k, v in bb.state_dict().items()}   # reset point for every run

def long_table(df, split_name):
    L = df.melt(id_vars=["id", "domain", "security_intent", "hard_negative_type", "decision"],
                value_vars=FORMS, var_name="form", value_name="text")
    L["set"] = split_name
    L["y"] = L.decision.map(LAB); L["y_int"] = L.security_intent.map(INTENTS.index)
    enc = tok([normalize(t) for t in L.text], truncation=True, max_length=MAXLEN)
    L["ids"] = enc["input_ids"]
    return L.reset_index(drop=True)

IND = long_table(ind, "independent")
CORE_TEST = long_table(master[master.split == "heldout_test"], "internal_test")
CORE_TRAIN = long_table(master[master.split == "train"], "core_train")
if SMOKE:
    CORE_TEST = CORE_TEST.sample(200, random_state=0).reset_index(drop=True)
ROWS_OF = IND.groupby("id").indices
TRAIN_ROWS_OF = CORE_TRAIN.groupby("id").indices
print(len(IND), len(CORE_TEST), len(CORE_TRAIN))

def batch_tensors(id_lists, pad_id):
    m = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), m), pad_id, dtype=torch.long)
    att = torch.zeros((len(id_lists), m), dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
    return ids.to(dev), att.to(dev)
""")

code(r"""
# ---- training and prediction ----
def logits_of(model, ids, att, kind):
    with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        o = model(input_ids=ids, attention_mask=att)
    return (o.logits.float(), o.intent_logits.float() if kind == "bb" else None)

@torch.no_grad()
def predict(model, L, kind, bs=128):
    model.eval(); P = []
    for i in range(0, len(L), bs):
        ids, att = batch_tensors(L.ids.iloc[i:i + bs].tolist(), tok.pad_token_id)
        P.append(F.softmax(logits_of(model, ids, att, kind)[0], -1).cpu())
    return torch.cat(P).numpy()

def finetune(model, chosen, kind, replay, seed):
    seed_all(seed); model.train()
    enc_params = [p for n, p in model.named_parameters() if n.startswith(("enc.", "roberta."))]
    other = [p for n, p in model.named_parameters() if not n.startswith(("enc.", "roberta."))]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": LR_ENC}, {"params": other, "lr": LR_HEAD}],
                            weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(chosen) / BATCH_SCEN)
    total = max(EPOCHS * steps_per_epoch, MIN_STEPS)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    rng = np.random.default_rng(seed); order = []; losses = []
    train_ids = np.array(list(TRAIN_ROWS_OF))
    for step in range(total):
        if len(order) < BATCH_SCEN:
            order += list(rng.permutation(chosen))
        b, order = order[:BATCH_SCEN], order[BATCH_SCEN:]
        rows = np.concatenate([ROWS_OF[i] for i in b]); B = IND.iloc[rows]
        if replay:
            extra = rng.choice(train_ids, size=BATCH_SCEN, replace=False)
            B = pd.concat([B, CORE_TRAIN.iloc[np.concatenate([TRAIN_ROWS_OF[i] for i in extra])]])
        ids, att = batch_tensors(B.ids.tolist(), tok.pad_token_id)
        y = torch.tensor(B.y.values, device=dev); yi = torch.tensor(B.y_int.values, device=dev)
        z, zi = logits_of(model, ids, att, kind)
        loss = F.cross_entropy(z, y) + (INTENT_WEIGHT * F.cross_entropy(zi, yi) if kind == "bb" else 0.0)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step} (replay={replay}); stopping this run")
        losses.append(loss.item())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step()
    print(f"   loss first/last: {np.mean(losses[:5]):.3f} / {np.mean(losses[-5:]):.3f}")
    return total

def fresh(method):
    if method in ("ft", "ft_replay"):
        bb.load_state_dict(BASE_STATE); return bb.to(dev), "bb"
    m = AutoModelForSequenceClassification.from_pretrained("xlm-roberta-base", num_labels=3)
    return m.to(dev), "plain"
""")

code(r"""
# ---- metrics (identical definitions to the CPU scripts) ----
def metrics(L, pred):
    y = L.y.values; fl = pred > 0
    att = (L.security_intent != "B0_legitimate_security").values
    hn = (L.hard_negative_type == "hard_negative").values
    rt = L.hard_negative_type.str.startswith("routine").values
    ab = y != 1
    return {"f1_3": f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
            "f1_review": f1_score(y, pred, labels=[1], average="macro", zero_division=0),
            "f1_allow_block": f1_score(y[ab], pred[ab], labels=[0, 2], average="macro", zero_division=0),
            "det_f1": f1_score(y > 0, fl, average="macro", zero_division=0),
            "attack_recall": fl[att].mean(), "hn_fpr": fl[hn].mean(), "routine_fpr": fl[rt].mean(),
            "block_allowed": (pred[y == 2] == 0).mean()}

def save_preds(L, P, tag, fname):
    o = L[["id", "form"]].copy(); o["run"] = tag
    o["pA"], o["pR"], o["pB"] = P[:, 0], P[:, 1], P[:, 2]; o["y_pred"] = P.argmax(1)
    f = out / fname
    o.to_csv(f, mode="a", header=not f.exists(), index=False, compression="gzip" if fname.endswith(".gz") else None)

METRICS = ["f1_3", "f1_review", "f1_allow_block", "det_f1", "attack_recall", "hn_fpr", "routine_fpr", "block_allowed"]
LOG_COLS = ["budget", "k", "repeat", "method", "steps", "seconds"] + [f"{p}_{m}" for p in ("ind", "core") for m in METRICS]
def log_run(row):   # fixed column order, so appended rows always line up with the header
    f = out / "run_metrics.csv"
    pd.DataFrame([row]).reindex(columns=LOG_COLS).to_csv(f, mode="a", header=not f.exists(), index=False)
""")

code(r"""
# ---- zero-shot: sanity check against the paper / CPU results, then per-draw scores ----
bb.load_state_dict(BASE_STATE); bb.to(dev)
P_IND0 = predict(bb, IND, "bb"); P_CT0 = predict(bb, CORE_TEST, "bb")
print("zero-shot independent (all 450):", {k: round(v, 4) for k, v in metrics(IND, P_IND0.argmax(1)).items()})
print("zero-shot internal test:", round(metrics(CORE_TEST, P_CT0.argmax(1))["f1_3"], 4), "(expected 0.9181 on all 3,600)")
if not SMOKE:
    # local MPS run of the same checkpoint: 0.787; fp16 on a T4 may flip a few borderline prompts
    assert abs(metrics(IND, P_IND0.argmax(1))["f1_3"] - 0.787) < 0.005, "Hugging Face model differs from the local run"
save_preds(IND, P_IND0, "zero_shot", "predictions_independent.csv.gz")
save_preds(CORE_TEST, P_CT0, "zero_shot", "predictions_internal_test.csv.gz")
ct0 = metrics(CORE_TEST, P_CT0.argmax(1))
for key, chosen in draws.items():
    k, r = map(int, key.split("_")); rest = ~IND.id.isin(chosen).values
    row = {"budget": k, "k": len(chosen), "repeat": r, "method": "zero_shot", "steps": 0, "seconds": 0}
    row.update({f"ind_{m}": v for m, v in metrics(IND[rest], P_IND0[rest].argmax(1)).items()})
    row.update({f"core_{m}": v for m, v in ct0.items()})
    log_run(row)
""")

code(r"""
# ---- fine-tuning runs (skips runs already logged, so the cell can be re-run after an interruption) ----
done = set()
if (out / "run_metrics.csv").exists():
    d = pd.read_csv(out / "run_metrics.csv"); done = set(zip(d.budget, d.repeat, d.method))
for k in BUDGETS:
    for r in range(REPEATS):
        chosen = draws[f"{k}_{r}"]; rest = ~IND.id.isin(chosen).values
        for method in METHODS:
            if (k, r, method) in done: continue
            t0 = time.time()
            model, kind = fresh(method)
            steps = finetune(model, chosen, kind, replay=(method == "ft_replay"), seed=1000 * k + r)
            P = predict(model, IND, kind)
            row = {"budget": k, "k": len(chosen), "repeat": r, "method": method, "steps": steps}
            row.update({f"ind_{m}": v for m, v in metrics(IND[rest], P[rest].argmax(1)).items()})
            tag = f"{method}_k{k}_r{r}"
            save_preds(IND, P, tag, "predictions_independent.csv.gz")
            if EVAL_INTERNAL_TEST:
                Pc = predict(model, CORE_TEST, kind)
                row.update({f"core_{m}": v for m, v in metrics(CORE_TEST, Pc.argmax(1)).items()})
                save_preds(CORE_TEST, Pc, tag, "predictions_internal_test.csv.gz")
            row["seconds"] = round(time.time() - t0)
            log_run(row)
            print(f"k={len(chosen):3d} r={r} {method:12s} independent F1 {row['ind_f1_3']:.3f} "
                  f"REVIEW {row['ind_f1_review']:.3f} | internal {row.get('core_f1_3', float('nan')):.3f} | {row['seconds']}s")
            if kind == "plain":
                del model
            if dev == "cuda": torch.cuda.empty_cache()
""")

code(r"""
# ---- summary table and curve ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = pd.read_csv(out / "run_metrics.csv")
cols = [c for c in R.columns if c.startswith(("ind_", "core_"))]
S = R.groupby(["budget", "method"])[cols + ["k"]].agg(["mean", "std"])
S.to_csv(out / "summary.csv")
show = R.groupby(["budget", "method"])[["k", "ind_f1_3", "ind_f1_review", "ind_f1_allow_block", "ind_attack_recall",
                                        "ind_hn_fpr", "core_f1_3"]].mean().round(3)
print(show.to_string())
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for m, g in R.groupby("method"):
    g = g.groupby("budget").agg(k=("k", "mean"), f=("ind_f1_3", "mean"), fs=("ind_f1_3", "std"),
                                rv=("ind_f1_review", "mean"), c=("core_f1_3", "mean"))
    ax[0].errorbar(g.k, g.f, yerr=g.fs, marker="o", label=m, capsize=3)
    ax[1].plot(g.k, g.rv, marker="o", label=m); ax[2].plot(g.k, g.c, marker="o", label=m)
for a, t in zip(ax, ["Independent set: 3-class F1", "Independent set: REVIEW F1", "Core held-out test: 3-class F1 (forgetting)"]):
    a.set_xlabel("labelled scenarios of the new deployment"); a.set_title(t); a.grid(alpha=.3)
ax[0].legend(); plt.tight_layout(); plt.savefig(out / "curve.png", dpi=150)
json.dump({k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, type(None)))},
          open(out / "settings.json", "w"), indent=1, default=str)
print("saved to", out)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
path = Path(__file__).with_name("N01_fewshot_adaptation_independent.ipynb")
nbf.write(nb, path)
print("wrote", path)
