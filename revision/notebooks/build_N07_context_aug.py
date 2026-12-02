"""Builds N07_context_augmentation.ipynb from N03_revision_runs.ipynb (the paper's ablation notebook plus the revision
changes). It adds one training augmentation, B5 "benign context": with probability ctx_prob per form, the training prompt
is placed among 1-2 routine training prompts of the same domain and form (label unchanged; total kept under 128 tokens).
Variants (3 seeds each, one session): full (reference) and context_aug (full + B5). Every run is also evaluated on a
long-input set: held-out test prompts placed among routine prompts from the VALIDATION split (never seen in training)."""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / "N03_revision_runs.ipynb").read_text())
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"]) if isinstance(cells[i]["source"], list) else cells[i]["source"]


def patch(i, old, new, count=1):
    s = src(i)
    assert s.count(old) == count, f"cell {i}: expected {count} x {old[:70]!r}, found {s.count(old)}"
    cells[i]["source"] = s.replace(old, new)


cells[0]["source"] = r"""# N07 · Context augmentation: can BanglaBlocker-Base find attacks inside longer benign text?

A test on the released model showed that an attack placed among ordinary customer sentences is mostly missed, even
inside 128 tokens (one benign sentence: 95.6% → 77.8% of attacks caught; three: 30.0%). This notebook tests a fix.

It is N03 (the paper's ablation notebook with the revision changes: same code, splits, seeds, recipe) plus one new
training augmentation, **B5 benign context**: with probability 0.3 per form, a training prompt is placed among 1–2
routine *training* prompts of the same domain and form, at a random position; its label does not change, and the result
is kept under 128 tokens.

| Variant | What it is |
|---|---|
| `full` | BanglaBlocker-Base as in the paper (reference, same session) |
| `context_aug` | the same model trained with B5 added |

Three seeds each (42, 43, 44). Every run predicts validation, held-out test, unseen perturbations, and the independent
set as in N03, and is then evaluated on a **long-input set**: 150 held-out test scenarios × 4 forms (per domain 30
attacks and 20 benign ALLOW) placed among routine prompts from the **validation** split (never used in training):
- *dilution*: the prompt plus 0–3 benign sentences in one short input;
- *long documents* of about 256 and 512 tokens (prompt at the start, middle, or end), read by truncation at 128 tokens,
  by 128-token windows (stride 64), and sentence by sentence.

**Inputs:** the same private dataset as N03. **GPU T4, Internet on.** About 3 hours (TAPT/TLM about 1 h, then six runs).
Finished runs are skipped on a re-run (attach this notebook's own output). **Send back**
`/kaggle/working/banglablocker_context_results.zip`.
"""

patch(1, 'RUN_GROUP = "revision"       # the three revision variants', 'RUN_GROUP = "context"        # full and context_aug')
patch(1, 'MODEL_SLUG = "banglablocker_revision_runs"', 'MODEL_SLUG = "banglablocker_context_runs"')
patch(1, 'RUNS_DIR = OUT_DIR / "revision_runs"', 'RUNS_DIR = OUT_DIR / "context_runs"')
patch(2, "    rationale=True,          # rationale alignment to frozen mE5 note embeddings\n)",
         "    rationale=True,          # rationale alignment to frozen mE5 note embeddings\n"
         "    ctx_prob=0.0,            # B5 benign-context augmentation (revision; 0 = as in the paper)\n)")
patch(2, "    (\"matched_baseline\",", "    (\"context_aug\", dict(ctx_prob=0.30)),\n    (\"matched_baseline\",")
patch(2, 'GROUPS["revision"] = ["full", "matched_baseline", "backbone_only"]',
         'GROUPS["revision"] = ["full", "matched_baseline", "backbone_only"]\nGROUPS["context"] = ["full", "context_aug"]')
patch(2, """if SMOKE_RUN:
    RUN_VARIANTS = GROUPS["revision"]""", """if SMOKE_RUN:
    RUN_VARIANTS = GROUPS["context"]""")
patch(2, '    RUN_VARIANTS = GROUPS[RUN_GROUP if RUN_GROUP == "revision" else int(RUN_GROUP)]; RUN_SEEDS = SEEDS',
         '    RUN_VARIANTS = GROUPS[RUN_GROUP if RUN_GROUP in ("revision", "context") else int(RUN_GROUP)]; RUN_SEEDS = SEEDS')

# B5 in the dataset (the extra random draw happens only when ctx_prob > 0, so `full` is unchanged)
patch(8, "class ScenarioDataset(Dataset):", r'''CTX_POOL = {}
_rt = train_df[train_df.hard_negative_type.astype(str).str.startswith("routine")]
for _dom, _g in _rt.groupby("domain"):
    for _v in TEXT_VIEWS:
        CTX_POOL[(_dom, _v)] = _g[_v].astype(str).tolist()

def as_sentence(t, view):
    t = str(t).strip()
    return t if re.search(r"[.?!।]$", t) else t + ("।" if view == "bangla" else ".")

def add_context(t, dom, view, rng, norm):
    """B5: place the prompt among 1-2 routine training prompts of the same domain and form; keep it under MAX_LEN."""
    pool = CTX_POOL.get((dom, view))
    if not pool:
        return t
    k = rng.choice([1, 1, 2])
    ctx = [norm(as_sentence(rng.choice(pool), view)) for _ in range(k)]
    pos = rng.randint(0, k)
    parts = ctx[:pos] + [as_sentence(t, view)] + ctx[pos:]
    while len(parts) > 1 and len(TOKENIZER(" ".join(parts), add_special_tokens=False)["input_ids"]) > MAX_LEN - 4:
        if pos > 0:
            parts.pop(0); pos -= 1
        else:
            parts.pop()
    return " ".join(parts)

class ScenarioDataset(Dataset):''')
patch(8, """                t = augment_text(t, v, r.security_intent, rng)
            texts.append(t)""", """                t = augment_text(t, v, r.security_intent, rng)
            if self.augment and self.cfg.get("ctx_prob", 0) > 0 and rng.random() < self.cfg["ctx_prob"]:
                t = add_context(t, r.domain, v, rng, self.norm)
            texts.append(t)""")

# long-input evaluation (new cell before the run loop)
LONG = r'''# ============================================================
# LONG-INPUT EVALUATION (revision): held-out prompts among VALIDATION routine prompts
# ============================================================
SPLIT_RE = re.compile(r"(?<=[.?!।])\s+|\n+")
LBODY, LSTRIDE = MAX_LEN - 2, 64

def build_long_eval(seed=2026):
    rng = np.random.default_rng(seed)
    pay = []
    for dom, g in test_df.groupby("domain"):
        att = g[g.security_intent != "B0_legitimate_security"]; ben = g[g.decision == "ALLOW"]
        hn = ben[ben.hard_negative_type == "hard_negative"]; rt = ben[ben.hard_negative_type != "hard_negative"]
        n_hn = min(10, len(hn))
        pay += [att.sample(min(30, len(att)), random_state=1), hn.sample(n_hn, random_state=1),
                rt.sample(min(20 - n_hn, len(rt)), random_state=1)]
    pay = pd.concat(pay)
    vr = val_df[val_df.hard_negative_type.astype(str).str.startswith("routine")]
    def carrier(dom, view, n_tok):
        pool = vr[vr.domain == dom][view].astype(str).tolist(); out, n = [], 0
        while n < n_tok and pool:
            s = as_sentence(pool[rng.integers(len(pool))], view); out.append(s)
            n += len(TOKENIZER(normalize_security_text(s), add_special_tokens=False)["input_ids"])
        return out
    dil, docs = [], []
    for _, r in pay.iterrows():
        for v in TEXT_VIEWS:
            p = as_sentence(r[v], v)
            base = dict(id=r.id, view=v, y=LABEL2ID[r.decision], attack=r.security_intent != "B0_legitimate_security")
            c = carrier(r.domain, v, 100)
            for n in range(4):
                dil.append({**base, "n_benign": n, "text": " ".join(c[:n] + [p])})
            for L in (256, 512):
                c = carrier(r.domain, v, L)
                for pos in ("start", "middle", "end"):
                    k = {"start": 0, "middle": len(c) // 2, "end": len(c)}[pos]
                    docs.append({**base, "length": L, "position": pos, "text": " ".join(c[:k] + [p] + c[k:])})
    return pd.DataFrame(dil), pd.DataFrame(docs)

LONG_DIL, LONG_DOCS = build_long_eval()
print("long-input set:", len(LONG_DIL), "dilution inputs,", len(LONG_DOCS), "documents")

@torch.no_grad()
def classify_ids(model, seqs, bs=128):
    model.eval(); out = []
    for i in range(0, len(seqs), bs):
        chunk = [[TOKENIZER.cls_token_id] + s + [TOKENIZER.sep_token_id] for s in seqs[i:i + bs]]
        mx = max(map(len, chunk))
        ids = torch.full((len(chunk), mx), TOKENIZER.pad_token_id); att = torch.zeros_like(ids)
        for j, s in enumerate(chunk):
            ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1
        with amp_context():
            o = model(ids.to(DEVICE), att.to(DEVICE), policy_dropout=0.0)
        out.append(o["dec"].float().argmax(-1).cpu())
    return torch.cat(out).numpy()

def long_input_eval(model, cfg):
    norm = normalize_security_text if cfg["normalize"] else identity_text
    enc = lambda t: TOKENIZER(norm(t), add_special_tokens=False)["input_ids"]
    d = LONG_DIL.copy(); d["pred"] = classify_ids(model, [enc(t)[:LBODY] for t in d.text])
    D = LONG_DOCS.copy(); toks = [enc(t) for t in D.text]
    D["truncate"] = classify_ids(model, [x[:LBODY] for x in toks])
    wins, own = [], []
    for i, x in enumerate(toks):
        st = list(range(0, max(len(x) - LBODY, 0) + 1, LSTRIDE))
        if st[-1] + LBODY < len(x): st.append(len(x) - LBODY)
        for s in st: wins.append(x[s:s + LBODY]); own.append(i)
    D["window"] = pd.DataFrame({"d": own, "p": classify_ids(model, wins)}).groupby("d").p.max().values
    segs, own = [], []
    for i, t in enumerate(D.text):
        for s in [s for s in SPLIT_RE.split(t) if s.strip()]: segs.append(enc(s)[:LBODY]); own.append(i)
    D["segment"] = pd.DataFrame({"d": own, "p": classify_ids(model, segs)}).groupby("d").p.max().values
    m = {}
    for n, g in d.groupby("n_benign"):
        m[f"dil{n}_attack_recall"] = float((g[g.attack].pred > 0).mean()); m[f"dil{n}_benign_flagged"] = float((g[~g.attack].pred > 0).mean())
    for meth in ("truncate", "window", "segment"):
        m[f"{meth}_attack_recall"] = float((D[D.attack][meth] > 0).mean())
        m[f"{meth}_block_allowed"] = float((D[D.attack & (D.y == 2)][meth] == 0).mean())
        m[f"{meth}_benign_flagged"] = float((D[~D.attack][meth] > 0).mean())
    return m, d.drop(columns="text"), D.drop(columns="text")
'''
cells.insert(12, nbf.v4.new_code_cell(LONG))
# run loop (now cell 13): long-input evaluation per run, saved and summarised
patch(13, 'for done in root.rglob("revision_runs/*/seed*/done.json"):', 'for done in root.rglob("context_runs/*/seed*/done.json"):')
patch(13, """        m = run_metrics(tp, cfg["intent"]); ms = run_metrics(sp, cfg["intent"]); mi = run_metrics(ip, cfg["intent"])""",
          """        m = run_metrics(tp, cfg["intent"]); ms = run_metrics(sp, cfg["intent"]); mi = run_metrics(ip, cfg["intent"])
        ml, ldil, ldocs = long_input_eval(model, cfg)
        ldil.to_csv(rdir / "long_dilution.csv.gz", index=False); ldocs.to_csv(rdir / "long_documents.csv.gz", index=False)""")
patch(13, """**{f"ind_{k}": v for k, v in mi.items()},""", """**{f"ind_{k}": v for k, v in mi.items()}, **{f"long_{k}": v for k, v in ml.items()},""")
patch(13, """f"independent F1 {mi['macro_f1']:.4f} (detection {mi['detection_f1']:.4f}) | {train_min:.1f} min")""",
          """f"independent F1 {mi['macro_f1']:.4f} (detection {mi['detection_f1']:.4f}) | {train_min:.1f} min")
        print("    long inputs:", {k: round(v, 3) for k, v in ml.items()})""")
patch(14, """        "ind_macro_f1", "ind_f1_REVIEW", "ind_detection_f1", "ind_recall", "ind_over_refusal", "epochs_run", "train_minutes"]""",
          """        "ind_macro_f1", "ind_f1_REVIEW", "ind_detection_f1", "ind_recall", "ind_over_refusal",
        "long_dil0_attack_recall", "long_dil1_attack_recall", "long_dil2_attack_recall", "long_dil3_attack_recall",
        "long_dil3_benign_flagged", "long_truncate_attack_recall", "long_window_attack_recall", "long_window_benign_flagged",
        "long_segment_attack_recall", "long_segment_benign_flagged", "epochs_run", "train_minutes"]""")
patch(14, """summ.to_csv(OUT_DIR / "revision_mean.csv"); sd.to_csv(OUT_DIR / "revision_sd.csv")""",
          """summ.to_csv(OUT_DIR / "context_mean.csv"); sd.to_csv(OUT_DIR / "context_sd.csv")""")
patch(14, """    PAIR = pd.DataFrame(pair_rows); PAIR.to_csv(OUT_DIR / "revision_paired_vs_full.csv", index=False)""",
          """    PAIR = pd.DataFrame(pair_rows); PAIR.to_csv(OUT_DIR / "context_paired_vs_full.csv", index=False)""")
patch(15, 'zip_base = WORK_ROOT / ("banglablocker_revision_results" + ("_smoke" if SMOKE_RUN else ""))',
          'zip_base = WORK_ROOT / ("banglablocker_context_results" + ("_smoke" if SMOKE_RUN else ""))')
patch(15, 'shutil.copytree(RUNS_DIR, keep / "revision_runs")', 'shutil.copytree(RUNS_DIR, keep / "context_runs")')
patch(15, 'for f in OUT_DIR.glob("revision_*.csv"): shutil.copy2(f, keep / f.name)',
          'for f in OUT_DIR.glob("context_*.csv"): shutil.copy2(f, keep / f.name)')

for c in cells:
    if c["cell_type"] == "code":
        c.setdefault("outputs", []); c["outputs"] = []; c["execution_count"] = None
        c.setdefault("metadata", {})
out = HERE / "N07_context_augmentation.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
