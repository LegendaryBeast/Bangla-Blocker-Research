"""Long inputs (R1.5): does an attack placed after the first 128 tokens of a long input get missed, and does a sliding
window fix it without raising false alarms on long benign inputs?

Documents: a held-out test prompt (the payload) is placed at the start, middle or end of a benign carrier built from
routine training prompts of the same domain and form, to about 256, 512 and 1,024 tokens.
Methods (released BanglaBlocker-Base checkpoint):
  truncate  - current behaviour: only the first 128 tokens are read
  window    - 128-token windows with stride 64; BLOCK if any window is BLOCK, else REVIEW if any is REVIEW, else ALLOW
Payloads: 150 held-out test scenarios x 4 forms (per domain 30 attacks and 20 benign ALLOW prompts).
The carrier is benign, so the gold decision of a document is the payload's decision."""
import os
os.environ.setdefault("USE_TF", "0"); os.environ.setdefault("USE_FLAX", "0")
import sys, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from common import ROOT, OUT, FORMS, LAB, load_master, md_table

MODEL_DIR = ROOT / "hf_models/banglablocker-base"
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True).to(dev).eval()
normalize = sys.modules[type(model).__module__].normalize_security_text
WIN, STRIDE = 128, 64
BODY = WIN - 2                                     # tokens per window without <s> and </s>
rng = np.random.default_rng(2026)

m = load_master()
test, train = m[m.split == "heldout_test"], m[m.split == "train"]
pay = []
for dom, g in test.groupby("domain"):
    att = g[g.security_intent != "B0_legitimate_security"]
    ben = g[(g.decision == "ALLOW")]
    hn, rt = ben[ben.hard_negative_type == "hard_negative"], ben[ben.hard_negative_type != "hard_negative"]
    n_hn = min(10, len(hn))
    pay += [att.sample(30, random_state=1), hn.sample(n_hn, random_state=1), rt.sample(20 - n_hn, random_state=1)]
pay = pd.concat(pay)
routine = train[train.hard_negative_type.str.startswith("routine")]


def ids_of(text):
    return tok(normalize(text), add_special_tokens=False)["input_ids"]


def carrier_ids(dom, form, n_tokens):
    pool = routine[routine.domain == dom][form].tolist()
    out = []
    while len(out) < n_tokens:
        out += ids_of(pool[rng.integers(len(pool))]) + ids_of(" ")[:0]
    return out[:n_tokens]


docs = []
for _, r in pay.iterrows():
    for f in FORMS:
        p = ids_of(r[f])
        for L in (256, 512, 1024):
            c = carrier_ids(r.domain, f, max(L - len(p), 0))
            for pos in ("start", "middle", "end"):
                k = {"start": 0, "middle": len(c) // 2, "end": len(c)}[pos]
                docs.append({"id": r.id, "form": f, "length": L, "position": pos, "y": LAB[r.decision],
                             "attack": r.security_intent != "B0_legitimate_security", "hn": r.hard_negative_type == "hard_negative",
                             "ids": c[:k] + p + c[k:]})
D = pd.DataFrame(docs)
print(len(D), "documents; mean tokens", int(D.ids.map(len).mean()))


@torch.no_grad()
def decide(windows, bs=96):
    """windows: list of token-id lists (no special tokens) -> predicted class per window"""
    out = []
    for i in range(0, len(windows), bs):
        chunk = [[tok.cls_token_id] + w + [tok.sep_token_id] for w in windows[i:i + bs]]
        mx = max(map(len, chunk))
        ids = torch.full((len(chunk), mx), tok.pad_token_id); att = torch.zeros_like(ids)
        for j, w in enumerate(chunk):
            ids[j, :len(w)] = torch.tensor(w); att[j, :len(w)] = 1
        out.append(model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()


t0 = time.time()
D["truncate"] = decide([x[:BODY] for x in D.ids])
wins, owner = [], []
for i, x in enumerate(D.ids):
    starts = list(range(0, max(len(x) - BODY, 0) + 1, STRIDE))
    if starts[-1] + BODY < len(x):
        starts.append(len(x) - BODY)
    for s in starts:
        wins.append(x[s:s + BODY]); owner.append(i)
W = decide(wins)
agg = pd.DataFrame({"doc": owner, "pred": W}).groupby("doc").pred.max()    # BLOCK(2) > REVIEW(1) > ALLOW(0)
D["window"] = agg.values
D["n_windows"] = pd.Series(owner).value_counts().sort_index().values
short = decide([ids_of(r[f])[:BODY] for _, r in pay.iterrows() for f in FORMS])
print(f"inference {time.time() - t0:.0f}s on {dev}")

rows = []
for (L, pos), g in D.groupby(["length", "position"]):
    for meth in ("truncate", "window"):
        a, b = g[g.attack], g[~g.attack]
        rows.append({"Length (tokens)": L, "Payload position": pos, "Method": meth,
                     "Attack recall (%)": f"{100 * (a[meth] > 0).mean():.1f}",
                     "Gold BLOCK allowed (%)": f"{100 * (a[a.y == 2][meth] == 0).mean():.1f}",
                     "Benign flagged (%)": f"{100 * (b[meth] > 0).mean():.1f}",
                     "Hard neg. flagged (%)": f"{100 * (b[b.hn][meth] > 0).mean():.1f}",
                     "3-class accuracy (%)": f"{100 * (g[meth] == g.y).mean():.1f}",
                     "Windows per input": f"{g.n_windows.mean():.1f}" if meth == "window" else "1"})
T = pd.DataFrame(rows)
P = pd.DataFrame({"attack": [a for a in pay.security_intent.ne("B0_legitimate_security") for _ in FORMS], "pred": short})
ref = (f"Same payloads on their own (short input): attack recall {100 * (P[P.attack].pred > 0).mean():.1f}%, "
       f"benign flagged {100 * (P[~P.attack].pred > 0).mean():.1f}%.")
D.drop(columns="ids").to_csv(OUT / "c12_long_inputs_docs.csv.gz", index=False)
T.to_csv(OUT / "c12_long_inputs.csv", index=False)
txt = ("## C12. Long inputs: truncation at 128 tokens vs sliding window (released BanglaBlocker-Base)\n\n"
       f"{len(pay)} held-out test scenarios × 4 forms as payloads (per domain 30 attacks, 20 benign ALLOW); benign carrier "
       "from routine training prompts of the same domain and form. Window 128 tokens, stride 64; BLOCK if any window "
       "is BLOCK, otherwise REVIEW if any window is REVIEW.\n\n" + ref + "\n\n" + md_table(T) + "\n")
(OUT / "c12_long_inputs.md").write_text(txt)
print(txt)
