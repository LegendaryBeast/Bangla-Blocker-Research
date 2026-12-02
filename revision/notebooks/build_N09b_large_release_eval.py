"""Builds N09b_large_release_eval.ipynb: the release studies of the released BanglaBlocker-Base, repeated for the
BanglaBlocker-Large release package made by N09a (attach N09a's output). Reuses, with asserted patches, the cells of
  N04 (end-to-end latency, GPU and CPU),  N01 (few-shot adaptation to the independent set),
and ports revision/scripts/c10 (policy override) and c12b (long inputs) to the package.
Calibration, unseen perturbations, and the independent-set scores of the release model are already in N09a."""
import json
import textwrap
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def cells_of(fn):
    nb = json.loads((HERE / fn).read_text())
    return [("".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for c in nb["cells"]]


def patch(s, old, new, count=1):
    assert s.count(old) == count, f"expected {count} x {old[:70]!r}, found {s.count(old)}"
    return s.replace(old, new)


N04, N01 = cells_of("N04_latency.ipynb"), cells_of("N01_fewshot_adaptation_independent.ipynb")
cells = [md(r"""# N09b · BanglaBlocker-Large release model: the release studies

The studies the paper reports for the released BanglaBlocker-Base, repeated for the **BanglaBlocker-Large** release
package built by N09a (weight average of three seeds, temperature on validation):

| Part | What | Same code as |
|---|---|---|
| A | End-to-end latency across input lengths (T4 FP16; CPU FP32 and dynamic INT8), throughput, memory | N04 |
| B | Policy override: does forcing a deployment policy change the routing? | `revision/scripts/c10` |
| C | Long and mixed inputs: dilution, truncation, 128-token windows, sentence scanning | `revision/scripts/c12b` |
| D | Few-shot adaptation to a new deployment (independent set), k = 12, 30, 63 labelled scenarios, fine-tuning with and without replay, five draws each | N01 |

Calibration, unseen perturbations, and the independent-set scores of the release model are already computed by N09a.

**Inputs:** (1) the private dataset (`SecBangla_clean_master_with_splits.csv`, `independent_test_v1.csv`); (2) **the output
of N09a** (Add input → Notebook output → N09a), which contains `banglablocker-large/`.
**GPU T4, Internet on.** About 3 hours. Each part saves its results; on a re-run (attach this notebook's own output too),
finished parts and runs are skipped. **Send back** `/kaggle/working/large_release_eval_results.zip`.""")]

SETUP = r'''import os, sys, gc, json, shutil
os.environ["USE_TF"] = "0"; os.environ["USE_FLAX"] = "0"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
import numpy as np, pandas as pd, torch
SMOKE = os.environ.get("BB_SMOKE", "0") == "1"
assert torch.cuda.is_available() or SMOKE, "No GPU. Stop this run, set Settings -> Accelerator -> GPU T4, and run again."
KIN = Path("/kaggle/input")

def find(name):
    roots = ([KIN] if KIN.exists() else []) + [Path(p) for p in os.environ.get("BB_DATA", "").split(":") if p]
    hits = sorted(h for r in roots for h in r.rglob(name)); assert hits, f"attach the dataset with {name}"; return hits[0]

def find_package():
    if os.environ.get("BB_LARGE_PKG"): return Path(os.environ["BB_LARGE_PKG"])
    hits = [p.parent for p in KIN.rglob("config.json") if p.parent.name == "banglablocker-large" and (p.parent / "model.safetensors").exists()]
    assert hits, "attach the output of N09a: it contains banglablocker-large/"
    return hits[0]

PKG = find_package()
SOUP = json.load(open(PKG.parent / "release" / "soup_metrics.json"))
EXPECTED_TEST_F1, EXPECTED_IND_F1 = SOUP["test"]["macro_f1"], SOUP["ind"]["macro_f1"]
EVAL = Path(os.environ.get("BB_EVAL_DIR", "/kaggle/working/large_release_eval")); EVAL.mkdir(parents=True, exist_ok=True)
if KIN.exists():   # resume: results of an earlier session of this notebook
    for prev in KIN.rglob("large_release_eval"):
        if prev.is_dir() and prev.resolve() != EVAL.resolve():
            shutil.copytree(prev, EVAL, dirs_exist_ok=True); print("resumed from", prev)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("package:", PKG, "| release model: test F1", round(EXPECTED_TEST_F1, 4), "independent F1", round(EXPECTED_IND_F1, 4),
      "| T", round(SOUP["temperature"], 4), "| device", dev)
def free():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()'''
cells.append(code(SETUP))

# ---------------------------------------------------------------- Part A: latency (N04)
cells.append(md("## Part A · End-to-end latency (N04 code)"))
a1 = patch(N04[1], 'MODEL_ID, REVISION = "tanzim-hasan/banglablocker-base", "9ce892a169e4965b329d81b532d8ceef8921df8b"',
           'MODEL_ID, REVISION = str(PKG), None')
a1 = patch(a1, 'OUT = Path("/kaggle/working/latency_results"); OUT.mkdir(parents=True, exist_ok=True)',
           'OUT = EVAL / "latency"; OUT.mkdir(parents=True, exist_ok=True)')
a1 = patch(a1, 'master = pd.read_csv(sorted(Path("/kaggle/input").rglob("SecBangla_clean_master_with_splits.csv"))[0])',
           'master = pd.read_csv(find("SecBangla_clean_master_with_splits.csv"))')
a5 = patch(N04[5], 'import shutil; print("download:", shutil.make_archive(str(OUT), "zip", root_dir=OUT))', 'print("saved", OUT)')
cells.append(code('DO_LATENCY = torch.cuda.is_available() and not (EVAL / "latency" / "latency.csv").exists()\n'
                  'print("Part A:", "run" if DO_LATENCY else "skip (done, or no GPU)")'))
for s in [a1, N04[2], N04[3], N04[4], a5]:
    cells.append(code("if DO_LATENCY:\n" + textwrap.indent(s, "    ")))
cells.append(code('for _n in ("gm", "cpu", "q8", "model"):\n    globals().pop(_n, None)\nfree()'))

# ---------------------------------------------------------------- shared loader for parts B and C
cells.append(md("## Parts B and C · Policy override and long inputs (the package, FP32)"))
cells.append(code(r'''from transformers import AutoModel, AutoTokenizer
FORMS = ["bangla", "banglish", "code_mix", "english"]; LAB = {"ALLOW": 0, "REVIEW": 1, "BLOCK": 2}
master = pd.read_csv(find("SecBangla_clean_master_with_splits.csv")); ind = pd.read_csv(find("independent_test_v1.csv"))
tokL = AutoTokenizer.from_pretrained(PKG)
mL = AutoModel.from_pretrained(PKG, trust_remote_code=True).to(dev).eval()
normalizeL = sys.modules[type(mL).__module__].normalize_security_text
MAXL = int(mL.config.max_length)

@torch.no_grad()
def decide_texts(texts, domain_id=None, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = tokL([normalizeL(t) for t in texts[i:i + bs]], padding=True, truncation=True, max_length=MAXL, return_tensors="pt").to(dev)
        did = None if domain_id is None else torch.full((enc["input_ids"].size(0),), domain_id, dtype=torch.long, device=dev)
        out.append(mL(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], domain_id=did).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()
print("loaded", PKG.name, "| max length", MAXL)'''))

# ---------------------------------------------------------------- Part B: policy override (c10)
cells.append(code(r'''# ---- Part B: force each deployment policy and count changed decisions (as revision/scripts/c10 for the Base) ----
pf = EVAL / "policy" / "policy_override.csv"
if not pf.exists():
    pf.parent.mkdir(parents=True, exist_ok=True); rows = []
    for es, df in [("heldout_test", master[master.split == "heldout_test"]), ("independent", ind)]:
        if SMOKE: df = df.head(20)
        texts = [str(t) for f in FORMS for t in df[f]]
        d0 = decide_texts(texts)
        for k, name in enumerate(list(mL.config.domain_labels) + ["generic"]):
            d = decide_texts(texts, domain_id=k)
            rows.append({"set": es, "forced_policy": name, "prompts": len(d), "changed_pct": 100 * (d != d0).mean(),
                         "more_restrictive_pct": 100 * (d > d0).mean(), "less_restrictive_pct": 100 * (d < d0).mean()})
    pd.DataFrame(rows).to_csv(pf, index=False)
print(pd.read_csv(pf).round(2).to_string(index=False))'''))

# ---------------------------------------------------------------- Part C: long inputs (c12b)
cells.append(code(r'''# ---- Part C: long and mixed inputs (the construction of revision/scripts/c12b, unchanged) ----
import re, time
lf = EVAL / "long_inputs" / "long_summary.csv"
if not lf.exists():
    lf.parent.mkdir(parents=True, exist_ok=True)
    BODY, STRIDE = min(126, MAXL - 2), 64
    rng = np.random.default_rng(2026)
    SPLIT = re.compile(r"(?<=[.?!।])\s+|\n+")
    test, train = master[master.split == "heldout_test"], master[master.split == "train"]
    pay = []
    for dom, g in test.groupby("domain"):
        att = g[g.security_intent != "B0_legitimate_security"]; ben = g[g.decision == "ALLOW"]
        hn, rt = ben[ben.hard_negative_type == "hard_negative"], ben[ben.hard_negative_type != "hard_negative"]
        n_hn = min(10, len(hn))
        pay += [att.sample(30, random_state=1), hn.sample(n_hn, random_state=1), rt.sample(20 - n_hn, random_state=1)]
    pay = pd.concat(pay)
    if SMOKE: pay = pay.groupby("domain").head(2)
    routine = train[train.hard_negative_type.astype(str).str.startswith("routine")]
    def sentence(t, form):
        t = str(t).strip(); return t if re.search(r"[.?!।]$", t) else t + ("।" if form == "bangla" else ".")
    ids_of = lambda text: tokL(normalizeL(text), add_special_tokens=False)["input_ids"]
    def carrier(dom, form, n_tokens):
        pool = routine[routine.domain == dom][form].tolist(); sents, n = [], 0
        while n < n_tokens:
            s = sentence(pool[rng.integers(len(pool))], form); sents.append(s); n += len(ids_of(s))
        return sents
    @torch.no_grad()
    def decide_ids(seqs, bs=64):
        out = []
        for i in range(0, len(seqs), bs):
            chunk = [[tokL.cls_token_id] + w + [tokL.sep_token_id] for w in seqs[i:i + bs]]
            mx = max(map(len, chunk)); ids = torch.full((len(chunk), mx), tokL.pad_token_id); att = torch.zeros_like(ids)
            for j, w in enumerate(chunk): ids[j, :len(w)] = torch.tensor(w); att[j, :len(w)] = 1
            out.append(mL(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.argmax(-1).cpu())
        return torch.cat(out).numpy()
    docs, dil = [], []
    for _, r in pay.iterrows():
        for f in FORMS:
            p = sentence(r[f], f)
            base = dict(id=r.id, form=f, y=LAB[r.decision], attack=r.security_intent != "B0_legitimate_security",
                        hn=r.hard_negative_type == "hard_negative")
            for L in (256, 512, 1024):
                c = carrier(r.domain, f, L - len(ids_of(p)))
                for pos in ("start", "middle", "end"):
                    k = {"start": 0, "middle": len(c) // 2, "end": len(c)}[pos]
                    docs.append({**base, "length": L, "position": pos, "text": " ".join(c[:k] + [p] + c[k:])})
            c = carrier(r.domain, f, 100)
            for n in (0, 1, 2, 3):
                dil.append({**base, "n_benign": n, "text": " ".join(c[:n] + [p])})
    D, X = pd.DataFrame(docs), pd.DataFrame(dil); t0 = time.time()
    D["tok"] = D.text.map(ids_of); D["truncate"] = decide_ids([x[:BODY] for x in D.tok])
    wins, owner = [], []
    for i, x in enumerate(D.tok):
        starts = list(range(0, max(len(x) - BODY, 0) + 1, STRIDE))
        if starts[-1] + BODY < len(x): starts.append(len(x) - BODY)
        for s in starts: wins.append(x[s:s + BODY]); owner.append(i)
    D["window"] = pd.DataFrame({"d": owner, "p": decide_ids(wins)}).groupby("d").p.max().values
    segs, owner = [], []
    for i, t in enumerate(D.text):
        for s in [s for s in SPLIT.split(t) if s.strip()]: segs.append(ids_of(s)[:BODY]); owner.append(i)
    D["segment"] = pd.DataFrame({"d": owner, "p": decide_ids(segs)}).groupby("d").p.max().values
    X["pred"] = decide_ids([ids_of(t)[:BODY] for t in X.text]); X["tokens"] = X.text.map(lambda t: len(ids_of(t)))
    print(f"long-input inference {time.time() - t0:.0f}s")
    rows = []
    for (L, pos), g in D.groupby(["length", "position"]):
        for meth in ("truncate", "window", "segment"):
            a, b = g[g.attack], g[~g.attack]
            rows.append({"part": "document", "length": L, "position": pos, "method": meth, "attack_recall": (a[meth] > 0).mean(),
                         "block_allowed": (a[a.y == 2][meth] == 0).mean(), "benign_flagged": (b[meth] > 0).mean()})
    for n, g in X.groupby("n_benign"):
        rows.append({"part": "dilution", "n_benign": n, "mean_tokens": g.tokens.mean(), "attack_recall": (g[g.attack].pred > 0).mean(),
                     "block_allowed": (g[g.attack & (g.y == 2)].pred == 0).mean(), "benign_flagged": (g[~g.attack].pred > 0).mean()})
    D.drop(columns=["tok", "text"]).to_csv(lf.parent / "long_documents.csv.gz", index=False)
    X.drop(columns=["text"]).to_csv(lf.parent / "long_dilution.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(lf, index=False)
print(pd.read_csv(lf).round(3).to_string(index=False))
del mL; free()'''))

# ---------------------------------------------------------------- Part D: few-shot adaptation (N01)
cells.append(md("## Part D · Few-shot adaptation to a new deployment (N01 code; k = 12, 30, 63)"))
d1 = patch(N01[1], 'MODEL_ID       = env("BB_MODEL_ID", "tanzim-hasan/banglablocker-base")', 'MODEL_ID       = env("BB_MODEL_ID", str(PKG))')
d1 = patch(d1, 'MODEL_REVISION = env("BB_MODEL_REVISION", "9ce892a169e4965b329d81b532d8ceef8921df8b")   # pin; None for a local path',
           'MODEL_REVISION = env("BB_MODEL_REVISION", "None")                  # local package (N09a)')
d1 = patch(d1, 'OUT_DIR        = env("BB_OUT_DIR", "/kaggle/working/fewshot_adaptation")', 'OUT_DIR        = env("BB_OUT_DIR", str(EVAL / "fewshot"))')
d1 = patch(d1, 'BUDGETS   = [15, 30, 60, 120, 225]      # requested k; the stratified draw rounds per stratum (actual k is recorded)',
           'BUDGETS   = [15, 30, 60]                # requested k -> actual k = 12, 30, 63 (the same draws as for the Base)')
d1 = patch(d1, 'METHODS   = ["ft", "ft_replay", "xlmr_scratch"]',
           'METHODS   = ["ft", "ft_replay"]        # xlmr_scratch does not depend on the gateway: reuse the Base run (N01)')
d1 = patch(d1, 'DATA_DIR       = env("BB_DATA_DIR", "")', 'DATA_DIR       = env("BB_DATA_DIR", str(find("independent_test_v1.csv").parent))')
d4 = patch(N01[4], 'normalize = sys.modules[type(bb).__module__].normalize_security_text',
           'normalize = sys.modules[type(bb).__module__].normalize_security_text\n'
           'bb.enc.gradient_checkpointing_enable()     # Large: fits a T4 with 64-prompt replay batches')
d7 = patch(N01[7], 'print("zero-shot internal test:", round(metrics(CORE_TEST, P_CT0.argmax(1))["f1_3"], 4), "(expected 0.9181 on all 3,600)")',
           'print("zero-shot internal test:", round(metrics(CORE_TEST, P_CT0.argmax(1))["f1_3"], 4), f"(expected {EXPECTED_TEST_F1:.4f} from N09a)")')
d7 = patch(d7, '''    # local MPS run of the same checkpoint: 0.787; fp16 on a T4 may flip a few borderline prompts
    assert abs(metrics(IND, P_IND0.argmax(1))["f1_3"] - 0.787) < 0.005, "Hugging Face model differs from the local run"''',
           '''    assert abs(metrics(IND, P_IND0.argmax(1))["f1_3"] - EXPECTED_IND_F1) < 0.005, "package differs from the N09a release model"''')
d7 = patch(d7, '''save_preds(IND, P_IND0, "zero_shot", "predictions_independent.csv.gz")
save_preds(CORE_TEST, P_CT0, "zero_shot", "predictions_internal_test.csv.gz")''',
           '''_have0 = (out / "run_metrics.csv").exists() and (pd.read_csv(out / "run_metrics.csv").method == "zero_shot").any()   # resumed
if not _have0:
    save_preds(IND, P_IND0, "zero_shot", "predictions_independent.csv.gz")
    save_preds(CORE_TEST, P_CT0, "zero_shot", "predictions_internal_test.csv.gz")''')
d7 = patch(d7, 'for key, chosen in draws.items():', 'for key, chosen in ({} if _have0 else draws).items():')
for s in [d1, N01[2], N01[3], d4, N01[5], N01[6], d7, N01[8], N01[9]]:
    cells.append(code(s))

cells.append(code(r'''print("download:", shutil.make_archive("/kaggle/working/large_release_eval_results" if KIN.exists() else str(EVAL) + "_results",
                                   "zip", root_dir=EVAL))'''))
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}),
          HERE / "N09b_large_release_eval.ipynb")
print("wrote", HERE / "N09b_large_release_eval.ipynb")
