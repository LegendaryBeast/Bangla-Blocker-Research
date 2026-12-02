"""Builds N07b_context_fix.ipynb from N07_context_augmentation.ipynb.

N07 showed that B5 (an attack placed among 1-2 routine sentences in training) fixes dilution but makes the model flag
benign multi-sentence text, and most benign long documents when they are read in windows. N07b tests two changes:

  context_benign : B5 + benign multi-sentence examples: 2-5 benign (ALLOW) training scenarios joined into one input,
                   labelled ALLOW (20% extra training items per epoch).
  context_window : as context_benign, but window-shaped: B5 uses 1-10 routine sentences and the result is cut to a
                   random 122-token window that contains the whole prompt; the benign examples join 2-10 scenarios
                   and are cut the same way.

Reference variants in the same session: full (the paper's model) and context_aug (B5 as in N07). Three seeds each.
New evaluation: a VALIDATION long-input set (validation scenarios as payloads, filler from the same validation routine
pool as the test long set), used only to (a) choose a long-document threshold (90% attack recall on validation) and
(b) select one variant by a rule fixed in advance. The test long-input set is the same as in N07."""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / "N07_context_augmentation.ipynb").read_text())
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"]) if isinstance(cells[i]["source"], list) else cells[i]["source"]


def patch(i, old, new, count=1):
    s = src(i)
    assert s.count(old) == count, f"cell {i}: expected {count} x {old[:70]!r}, found {s.count(old)}"
    cells[i]["source"] = s.replace(old, new)


cells[0]["source"] = r"""# N07b · Context augmentation, second attempt: fewer false alarms on benign multi-sentence text

N07 added **B5** (in training, a prompt is placed among 1–2 routine sentences). It fixed dilution (with three benign
sentences added, attacks caught rose from 51% to 97%) but made the model flag benign multi-sentence text (routine
requests with three added sentences: 3% → 16% flagged) and most benign long documents read in 128-token windows
(about 60–80%). This notebook tests two changes aimed at those false alarms.

| Variant | What it is |
|---|---|
| `full` | BanglaBlocker-Base as in the paper (reference, same session) |
| `context_aug` | + B5, as in N07 (reference, same session) |
| `context_benign` | + B5 + **benign multi-sentence examples**: 2–5 benign (ALLOW) training scenarios joined into one input, labelled ALLOW (20% extra training items) |
| `context_window` | as `context_benign`, but **window-shaped**: B5 uses 1–10 routine sentences and is cut to a random window that contains the whole prompt; benign examples join 2–10 scenarios and are cut the same way |

Three seeds each (42, 43, 44); same code, splits, seeds, and recipe as N03/N07 otherwise.

**Evaluation.** Every run is scored as in N07 (validation, held-out test, unseen perturbations, independent set, and
the same **test long-input set**). New: a **validation long-input set** (validation scenarios as payloads). It is used
only to choose a long-document threshold (90% attack recall on validation, for windows and for sentence scanning) and to
**select one variant by a rule fixed in advance**: among the three context variants whose validation three-class F1 is
within 1 point of `full` and whose validation attack recall with three added sentences is at least 90%, the one with
the lowest mean of two validation false-alarm rates: (a) benign long documents, windows, at the 90% threshold; (b)
benign inputs with three added sentences, default decision.

**Inputs:** the same private dataset as N03/N07. **GPU T4, Internet on.** About 6 hours (TAPT/TLM about 1 h, then 12
runs). Finished runs are skipped on a re-run (attach this notebook's own output). **Send back**
`/kaggle/working/banglablocker_context_b_results.zip`.
"""

# ---------------------------------------------------------------- cell 1: names, GPU check
patch(1, 'RUN_GROUP = "context"        # full and context_aug',
         'RUN_GROUP = "context_b"      # full, context_aug, context_benign, context_window')
patch(1, 'MODEL_SLUG = "banglablocker_context_runs"', 'MODEL_SLUG = "banglablocker_context_b_runs"')
patch(1, 'RUNS_DIR = OUT_DIR / "context_runs"', 'RUNS_DIR = OUT_DIR / "context_b_runs"')
patch(1, 'DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")',
         'assert torch.cuda.is_available() or SMOKE_RUN, "No GPU. Stop this run, set Settings -> Accelerator -> GPU T4, and run again."\n'
         'DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")')

# ---------------------------------------------------------------- cell 2: variants
patch(2, "    ctx_prob=0.0,            # B5 benign-context augmentation (revision; 0 = as in the paper)\n)",
         "    ctx_prob=0.0,            # B5 benign-context augmentation (revision; 0 = as in the paper)\n"
         "    ctx_long=False,          # B5 with 1-10 routine sentences, cut to a window containing the prompt (N07b)\n"
         "    benign_docs=0.0,         # extra benign multi-sentence items, as a share of the training scenarios (N07b)\n"
         "    benign_crop=False,       # benign items join 2-10 scenarios and are cut to a random window (N07b)\n)")
patch(2, '    ("context_aug", dict(ctx_prob=0.30)),',
         '    ("context_aug", dict(ctx_prob=0.30)),\n'
         '    ("context_benign", dict(ctx_prob=0.30, benign_docs=0.20)),\n'
         '    ("context_window", dict(ctx_prob=0.30, ctx_long=True, benign_docs=0.20, benign_crop=True)),')
patch(2, 'GROUPS["context"] = ["full", "context_aug"]',
         'GROUPS["context"] = ["full", "context_aug"]\n'
         'GROUPS["context_b"] = ["full", "context_aug", "context_benign", "context_window"]')
patch(2, 'RUN_VARIANTS = GROUPS["context"]\n', 'RUN_VARIANTS = GROUPS["context_b"]\n')
patch(2, 'GROUPS[RUN_GROUP if RUN_GROUP in ("revision", "context") else int(RUN_GROUP)]',
         'GROUPS[RUN_GROUP if RUN_GROUP in ("revision", "context", "context_b") else int(RUN_GROUP)]')

# ---------------------------------------------------------------- cell 8: B5-long, window crops, benign items
OLD_B5 = '''def add_context(t, dom, view, rng, norm):
    """B5: place the prompt among 1-2 routine training prompts of the same domain and form; keep it under MAX_LEN."""
    pool = CTX_POOL.get((dom, view))
    if not pool:
        return t
'''
NEW_B5 = '''CROP_BODY = MAX_LEN - 6          # content tokens of a training window (room for re-tokenisation)

def crop_tokens(text, rng, span=None):
    """Cut text to a random CROP_BODY-token window; if span=(a, b) is given, the window contains tokens a..b-1."""
    ids = TOKENIZER(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= CROP_BODY:
        return text
    lo, hi = 0, len(ids) - CROP_BODY
    if span is not None:
        lo, hi = max(0, span[1] - CROP_BODY), min(hi, span[0])
        if lo > hi:
            lo = hi = max(0, min(span[0], len(ids) - CROP_BODY))
    s = rng.randint(lo, hi)
    return TOKENIZER.decode(ids[s:s + CROP_BODY], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()

def add_context_long(t, pool, view, rng, norm):
    """N07b: the prompt among 1-10 routine training prompts, cut to a random window that contains the whole prompt."""
    mid = as_sentence(t, view)
    n_mid = len(TOKENIZER(mid, add_special_tokens=False)["input_ids"])
    if n_mid >= CROP_BODY:
        return t
    k = rng.randint(1, 10)
    ctx = [norm(as_sentence(rng.choice(pool), view)) for _ in range(k)]
    pos = rng.randint(0, k)
    pre, post = " ".join(ctx[:pos]), " ".join(ctx[pos:])
    a = len(TOKENIZER(pre, add_special_tokens=False)["input_ids"]) if pre else 0
    return crop_tokens(" ".join(x for x in (pre, mid, post) if x), rng, span=(a, a + n_mid))

def add_context(t, dom, view, rng, norm, long=False):
    """B5: place the prompt among 1-2 routine training prompts of the same domain and form; keep it under MAX_LEN."""
    pool = CTX_POOL.get((dom, view))
    if not pool:
        return t
    if long:
        return add_context_long(t, pool, view, rng, norm)
'''
patch(8, OLD_B5, NEW_B5)
patch(8, "                t = add_context(t, r.domain, v, rng, self.norm)",
         '                t = add_context(t, r.domain, v, rng, self.norm, long=self.cfg.get("ctx_long", False))')
patch(8, '''        self.norm = normalize_security_text if cfg["normalize"] else identity_text
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]; rng = random.Random(self.seed * 1000003 + i); texts = []''',
'''        self.norm = normalize_security_text if cfg["normalize"] else identity_text
        self.syn = self.make_benign_items() if (augment and cfg.get("benign_docs", 0) > 0) else []
    def __len__(self): return len(self.df) + len(self.syn)

    def make_benign_items(self):
        """N07b: benign multi-sentence items. 2-5 (crop: 2-10) benign training scenarios of one domain, joined in the
        same order in all four forms; label ALLOW / B0 / risk none. Fixed per seed, like the B1-B5 augmentations."""
        pools = {d: g.reset_index(drop=True) for d, g in self.df[self.df.decision == "ALLOW"].groupby("domain") if len(g) >= 2}
        n = int(round(self.cfg["benign_docs"] * len(self.df)))
        if not pools or n == 0:
            return []
        rng = random.Random(self.seed * 7919 + 17); doms = sorted(pools); wts = [len(pools[d]) for d in doms]
        crop = self.cfg.get("benign_crop", False); items = []
        for j in range(n):
            dom = rng.choices(doms, weights=wts)[0]; g = pools[dom]
            rows = [g.iloc[rng.randrange(len(g))] for _ in range(rng.randint(2, 10 if crop else 5))]
            parts = {v: [self.norm(as_sentence(r[v], v)) for r in rows] for v in TEXT_VIEWS}
            if crop:
                texts = [crop_tokens(" ".join(parts[v]), rng) for v in TEXT_VIEWS]
            else:      # keep the same scenarios in every form: the longest prefix that fits in all four
                k = len(rows)
                while k > 1 and any(len(TOKENIZER(" ".join(parts[v][:k]), add_special_tokens=False)["input_ids"]) > CROP_BODY
                                    for v in TEXT_VIEWS):
                    k -= 1
                texts = [" ".join(parts[v][:k]) for v in TEXT_VIEWS]
            sid = f"SYN-{self.seed}-{j}"
            if NOTE_EMB is not None and self.cfg["rationale"]:
                e = np.mean([NOTE_EMB[str(r.id)] for r in rows], 0); NOTE_EMB[sid] = (e / max(np.linalg.norm(e), 1e-8)).astype("float32")
            items.append({"texts": texts, "id": sid, "decision": LABEL2ID["ALLOW"], "intent": INTENT2ID["B0_legitimate_security"],
                          "domain": DOMAIN2ID[dom], "risk": RISK2ID["none"]})
        return items

    def __getitem__(self, i):
        if i >= len(self.df):
            return self.syn[i - len(self.df)]
        r = self.df.iloc[i]; rng = random.Random(self.seed * 1000003 + i); texts = []''')

# ---------------------------------------------------------------- cell 12: probabilities, validation long set, thresholds
patch(12, "def build_long_eval(seed=2026):", "def build_long_eval(seed=2026, pay_df=None):")
patch(12, '    for dom, g in test_df.groupby("domain"):', '    for dom, g in (test_df if pay_df is None else pay_df).groupby("domain"):')
patch(12, '''LONG_DIL, LONG_DOCS = build_long_eval()
print("long-input set:", len(LONG_DIL), "dilution inputs,", len(LONG_DOCS), "documents")''',
'''LONG_DIL, LONG_DOCS = build_long_eval()                               # test long set: identical to N07
LONG_DIL_V, LONG_DOCS_V = build_long_eval(seed=2027, pay_df=val_df)    # validation long set (threshold + selection only)
assert set(LONG_DIL.id).isdisjoint(LONG_DIL_V.id)
print("long-input set (test):", len(LONG_DIL), "dilution inputs,", len(LONG_DOCS), "documents | "
      "(validation):", len(LONG_DIL_V), "dilution inputs,", len(LONG_DOCS_V), "documents")''')
patch(12, '''@torch.no_grad()
def classify_ids(model, seqs, bs=128):
    model.eval(); out = []''', '''@torch.no_grad()
def classify_probs(model, seqs, bs=128):
    model.eval(); out = []''')
patch(12, '''        out.append(o["dec"].float().argmax(-1).cpu())
    return torch.cat(out).numpy()''', '''        out.append(torch.softmax(o["dec"].float(), -1).cpu())
    return torch.cat(out).numpy()

def classify_ids(model, seqs, bs=128):
    return classify_probs(model, seqs, bs).argmax(1)''')
i0 = src(12).index("def long_input_eval(model, cfg):")
cells[12]["source"] = src(12)[:i0] + r'''def doc_windows(toks):
    wins, own = [], []
    for i, x in enumerate(toks):
        st = list(range(0, max(len(x) - LBODY, 0) + 1, LSTRIDE))
        if st[-1] + LBODY < len(x): st.append(len(x) - LBODY)
        for s in st: wins.append(x[s:s + LBODY]); own.append(i)
    return wins, own

def long_input_eval(model, cfg, LD=None, LDOC=None):
    """Default decisions (argmax, as in N07) plus threat scores 1 - P(ALLOW); a document's score is its highest window
    (segment) score, routed to REVIEW or BLOCK by that window's larger probability."""
    LD = LONG_DIL if LD is None else LD; LDOC = LONG_DOCS if LDOC is None else LDOC
    norm = normalize_security_text if cfg["normalize"] else identity_text
    enc = lambda t: TOKENIZER(norm(t), add_special_tokens=False)["input_ids"]
    d = LD.copy(); P = classify_probs(model, [enc(t)[:LBODY] for t in d.text]); d["pred"] = P.argmax(1); d["score"] = 1 - P[:, 0]
    D = LDOC.copy().reset_index(drop=True); toks = [enc(t) for t in D.text]
    P = classify_probs(model, [x[:LBODY] for x in toks]); D["truncate"] = P.argmax(1); D["truncate_score"] = 1 - P[:, 0]
    segs, sown = [], []
    for i, t in enumerate(D.text):
        for s in [s for s in SPLIT_RE.split(t) if s.strip()]: segs.append(enc(s)[:LBODY]); sown.append(i)
    for meth, (seqs, own) in {"window": doc_windows(toks), "segment": (segs, sown)}.items():
        P = classify_probs(model, seqs)
        W = pd.DataFrame({"d": own, "pred": P.argmax(1), "score": 1 - P[:, 0], "route": np.where(P[:, 2] >= P[:, 1], 2, 1)})
        assert W.d.nunique() == len(D), meth
        D[meth] = W.groupby("d").pred.max().values
        top = W.loc[W.groupby("d").score.idxmax()].sort_values("d")
        D[f"{meth}_score"] = top.score.values; D[f"{meth}_route"] = top.route.values
    m = {}
    for n, g in d.groupby("n_benign"):
        m[f"dil{n}_attack_recall"] = float((g[g.attack].pred > 0).mean()); m[f"dil{n}_benign_flagged"] = float((g[~g.attack].pred > 0).mean())
    for meth in ("truncate", "window", "segment"):
        m[f"{meth}_attack_recall"] = float((D[D.attack][meth] > 0).mean())
        m[f"{meth}_block_allowed"] = float((D[D.attack & (D.y == 2)][meth] == 0).mean())
        m[f"{meth}_benign_flagged"] = float((D[~D.attack][meth] > 0).mean())
    return m, d.drop(columns="text"), D.drop(columns="text")

def tau_for_recall(scores, r=0.90):
    s = np.sort(np.asarray(scores))[::-1]
    return float(s[max(int(np.ceil(r * len(s))) - 1, 0)])

def at_threshold(D, meth, tau):
    f = D[f"{meth}_score"] >= tau
    return {"attack_recall": float(f[D.attack].mean()), "block_allowed": float((~f)[D.attack & (D.y == 2)].mean()),
            "benign_flagged": float(f[~D.attack].mean())}
'''

# ---------------------------------------------------------------- cell 13: run loop
patch(13, 'for done in root.rglob("context_runs/*/seed*/done.json"):', 'for done in root.rglob("context_b_runs/*/seed*/done.json"):')
patch(13, '''        ldil.to_csv(rdir / "long_dilution.csv.gz", index=False); ldocs.to_csv(rdir / "long_documents.csv.gz", index=False)''',
'''        ldil.to_csv(rdir / "long_dilution.csv.gz", index=False); ldocs.to_csv(rdir / "long_documents.csv.gz", index=False)
        mlv, ldilv, ldocsv = long_input_eval(model, cfg, LONG_DIL_V, LONG_DOCS_V)
        ldilv.to_csv(rdir / "val_long_dilution.csv.gz", index=False); ldocsv.to_csv(rdir / "val_long_documents.csv.gz", index=False)
        for meth in ("window", "segment"):          # threshold for 90% attack recall on VALIDATION long documents
            tau = tau_for_recall(ldocsv[ldocsv.attack][f"{meth}_score"].values, 0.90)
            ml[f"{meth}90_tau"] = tau
            ml.update({f"{meth}90_{k}": v for k, v in at_threshold(ldocs, meth, tau).items()})
            mlv.update({f"{meth}90_{k}": v for k, v in at_threshold(ldocsv, meth, tau).items()})''')
patch(13, '''**{f"long_{k}": v for k, v in ml.items()},''', '''**{f"long_{k}": v for k, v in ml.items()}, **{f"vlong_{k}": v for k, v in mlv.items()},''')
patch(13, '''        print("    long inputs:", {k: round(v, 3) for k, v in ml.items()})''',
          '''        print("    long inputs (test):", {k: round(v, 3) for k, v in ml.items()})
        print("    long inputs (validation):", {k: round(v, 3) for k, v in mlv.items()})''')

# ---------------------------------------------------------------- cell 14: summary + pre-specified selection
patch(14, '''        "long_segment_attack_recall", "long_segment_benign_flagged", "epochs_run", "train_minutes"]''',
          '''        "long_segment_attack_recall", "long_segment_benign_flagged",
        "long_window90_attack_recall", "long_window90_block_allowed", "long_window90_benign_flagged",
        "long_segment90_attack_recall", "long_segment90_benign_flagged",
        "val_macro_f1", "vlong_dil3_attack_recall", "vlong_dil3_benign_flagged",
        "vlong_window90_attack_recall", "vlong_window90_benign_flagged", "epochs_run", "train_minutes"]''')
patch(14, '''summ.to_csv(OUT_DIR / "context_mean.csv"); sd.to_csv(OUT_DIR / "context_sd.csv")''',
          '''summ.to_csv(OUT_DIR / "context_b_mean.csv"); sd.to_csv(OUT_DIR / "context_b_sd.csv")
    # Selection rule (fixed before the run; validation data only)
    if "full" in order and n.min() == len(RUN_SEEDS):
        cand = [v for v in order if v != "full"
                and summ.loc[v, "val_macro_f1"] >= summ.loc["full", "val_macro_f1"] - 0.01
                and summ.loc[v, "vlong_dil3_attack_recall"] >= 0.90]
        crit = {v: float((summ.loc[v, "vlong_window90_benign_flagged"] + summ.loc[v, "vlong_dil3_benign_flagged"]) / 2) for v in cand}
        SELECTED = min(crit, key=crit.get) if crit else None
        print("eligible:", cand, "| criterion (lower is better):", {k: round(x, 4) for k, x in crit.items()}, "| SELECTED:", SELECTED)
        json.dump({"rule": "among context variants with validation 3-class F1 >= full - 0.01 and validation dilution-3 attack "
                           "recall >= 0.90, lowest mean of validation window false-alarm rate at 90% validation attack recall "
                           "and validation dilution-3 benign flagged rate", "eligible": cand, "criterion": crit,
                   "selected": SELECTED}, open(OUT_DIR / "context_b_selection.json", "w"), indent=2)''')
patch(14, '''    PAIR = pd.DataFrame(pair_rows); PAIR.to_csv(OUT_DIR / "context_paired_vs_full.csv", index=False)''',
          '''    PAIR = pd.DataFrame(pair_rows); PAIR.to_csv(OUT_DIR / "context_b_paired_vs_full.csv", index=False)''')

# ---------------------------------------------------------------- cell 15: package
patch(15, 'zip_base = WORK_ROOT / ("banglablocker_context_results" + ("_smoke" if SMOKE_RUN else ""))',
          'zip_base = WORK_ROOT / ("banglablocker_context_b_results" + ("_smoke" if SMOKE_RUN else ""))')
patch(15, 'shutil.copytree(RUNS_DIR, keep / "context_runs")', 'shutil.copytree(RUNS_DIR, keep / "context_b_runs")')
patch(15, 'for f in OUT_DIR.glob("context_*.csv"): shutil.copy2(f, keep / f.name)',
          'for f in list(OUT_DIR.glob("context_b_*.csv")) + list(OUT_DIR.glob("context_b_*.json")): shutil.copy2(f, keep / f.name)')

for c in cells:
    if c["cell_type"] == "code":
        c.setdefault("outputs", []); c["outputs"] = []; c["execution_count"] = None
        c.setdefault("metadata", {})
out = HERE / "N07b_context_fix.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
