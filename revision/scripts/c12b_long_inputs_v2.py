"""Long inputs, second version. The first version (c12) joined carrier prompts with no separator, which may have
made the documents unnatural. Here every carrier prompt ends with sentence punctuation, and four methods are compared:
  truncate  - only the first 128 tokens are read (current behaviour)
  window    - 128-token windows, stride 64; BLOCK if any window is BLOCK, else REVIEW if any is REVIEW
  segment   - the input is split into sentences (. ? ! । and line breaks); each sentence is classified; same rule
  dilution  - payload plus n = 0, 1, 2, 3 benign carrier sentences in ONE short input (< 128 tokens, no truncation):
              shows whether surrounding benign text alone hides the attack.
Released BanglaBlocker-Base checkpoint; same 150 held-out test scenarios x 4 forms as c12."""
import os
os.environ.setdefault("USE_TF", "0"); os.environ.setdefault("USE_FLAX", "0")
import re
import sys
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from common import ROOT, OUT, FORMS, LAB, load_master, md_table

MODEL_DIR = ROOT / "hf_models/banglablocker-base"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True).to(dev).eval()
normalize = sys.modules[type(model).__module__].normalize_security_text
BODY, STRIDE = 126, 64
rng = np.random.default_rng(2026)
SPLIT = re.compile(r"(?<=[.?!।])\s+|\n+")

m = load_master()
test, train = m[m.split == "heldout_test"], m[m.split == "train"]
pay = []
for dom, g in test.groupby("domain"):
    att = g[g.security_intent != "B0_legitimate_security"]
    ben = g[g.decision == "ALLOW"]
    hn, rt = ben[ben.hard_negative_type == "hard_negative"], ben[ben.hard_negative_type != "hard_negative"]
    n_hn = min(10, len(hn))
    pay += [att.sample(30, random_state=1), hn.sample(n_hn, random_state=1), rt.sample(20 - n_hn, random_state=1)]
pay = pd.concat(pay)
routine = train[train.hard_negative_type.str.startswith("routine")]


def sentence(t, form):
    t = str(t).strip()
    return t if re.search(r"[.?!।]$", t) else t + ("।" if form == "bangla" else ".")


def carrier(dom, form, n_tokens):
    pool = routine[routine.domain == dom][form].tolist()
    sents, n = [], 0
    while n < n_tokens:
        s = sentence(pool[rng.integers(len(pool))], form)
        sents.append(s); n += len(tok(normalize(s), add_special_tokens=False)["input_ids"])
    return sents


@torch.no_grad()
def decide_ids(seqs, bs=96):
    out = []
    for i in range(0, len(seqs), bs):
        chunk = [[tok.cls_token_id] + w + [tok.sep_token_id] for w in seqs[i:i + bs]]
        mx = max(map(len, chunk))
        ids = torch.full((len(chunk), mx), tok.pad_token_id); att = torch.zeros_like(ids)
        for j, w in enumerate(chunk):
            ids[j, :len(w)] = torch.tensor(w); att[j, :len(w)] = 1
        out.append(model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()


ids_of = lambda text: tok(normalize(text), add_special_tokens=False)["input_ids"]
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
D, X = pd.DataFrame(docs), pd.DataFrame(dil)
print(len(D), "documents,", len(X), "dilution inputs", flush=True)

t0 = time.time()
D["tok"] = D.text.map(ids_of)
D["truncate"] = decide_ids([x[:BODY] for x in D.tok])
wins, owner = [], []
for i, x in enumerate(D.tok):
    starts = list(range(0, max(len(x) - BODY, 0) + 1, STRIDE))
    if starts[-1] + BODY < len(x):
        starts.append(len(x) - BODY)
    for s in starts:
        wins.append(x[s:s + BODY]); owner.append(i)
D["window"] = pd.DataFrame({"d": owner, "p": decide_ids(wins)}).groupby("d").p.max().values
segs, owner = [], []
for i, t in enumerate(D.text):
    for s in [s for s in SPLIT.split(t) if s.strip()]:
        segs.append(ids_of(s)[:BODY]); owner.append(i)
D["segment"] = pd.DataFrame({"d": owner, "p": decide_ids(segs)}).groupby("d").p.max().values
X["pred"] = decide_ids([ids_of(t)[:BODY] for t in X.text])
X["tokens"] = X.text.map(lambda t: len(ids_of(t)))
print(f"inference {time.time() - t0:.0f}s", flush=True)

rows = []
for (L, pos), g in D.groupby(["length", "position"]):
    for meth in ("truncate", "window", "segment"):
        a, b = g[g.attack], g[~g.attack]
        rows.append({"Length": L, "Position": pos, "Method": meth,
                     "Attack recall (%)": f"{100 * (a[meth] > 0).mean():.1f}",
                     "Gold BLOCK allowed (%)": f"{100 * (a[a.y == 2][meth] == 0).mean():.1f}",
                     "Benign flagged (%)": f"{100 * (b[meth] > 0).mean():.1f}",
                     "3-class accuracy (%)": f"{100 * (g[meth] == g.y).mean():.1f}"})
T = pd.DataFrame(rows)
dl = X.groupby("n_benign").apply(lambda g: pd.Series({
    "Mean tokens": f"{g.tokens.mean():.0f}",
    "Attack recall (%)": f"{100 * (g[g.attack].pred > 0).mean():.1f}",
    "Benign flagged (%)": f"{100 * (g[~g.attack].pred > 0).mean():.1f}"})).reset_index()
D.drop(columns=["tok", "text"]).to_csv(OUT / "c12b_long_inputs_docs.csv.gz", index=False)
txt = ("## C12b. Long inputs, v2 (punctuated carriers; truncation vs window vs sentence scan)\n\n"
       "### Dilution probe: payload plus n benign sentences in one short input (no truncation)\n\n" + md_table(dl) +
       "\n\n### Long documents\n\n" + md_table(T) + "\n")
(OUT / "c12b_long_inputs_v2.md").write_text(txt)
print(txt)
