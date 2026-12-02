"""Builds N09a_large_release_train.ipynb from N05_large_runs.ipynb (run build_N05 first).

BanglaBlocker-Large is re-trained exactly as in N05 (XLM-R Large, TAPT/TLM, encoder lr 1.5e-5, three seeds), but this
time every seed's best weights are kept. The release model is made as the released Base was: a uniform weight average
("soup") of the three seeds, a temperature fitted on the validation set, and the same Hugging Face packaging (the
configuration and modelling code of tanzim-hasan/banglablocker-base, pinned revision). The package is re-loaded with
AutoModel(trust_remote_code=True) and must reproduce the soup's decisions before anything is kept."""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / "N05_large_runs.ipynb").read_text())
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"]) if isinstance(cells[i]["source"], list) else cells[i]["source"]


def patch(i, old, new, count=1):
    s = src(i)
    assert s.count(old) == count, f"cell {i}: expected {count} x {old[:70]!r}, found {s.count(old)}"
    cells[i]["source"] = s.replace(old, new)


cells[0]["source"] = r"""# N09a · BanglaBlocker-Large release model: re-train, keep the weights, average the seeds, package

The N05 runs kept only predictions. This notebook re-trains **BanglaBlocker-Large** exactly as in N05 (XLM-R Large,
TAPT/TLM, encoder learning rate 1.5e-5, same code, splits, and recipe; seeds 42, 43, 44) and keeps each seed's best weights.
The release model is then built **the same way as the released BanglaBlocker-Base**:

1. uniform weight average ("soup") of the three seeds (all seeds share the same head initialisation, so this is valid);
2. temperature fitted on the validation set (decisions do not change, only the probabilities);
3. scored on validation, held-out test, unseen perturbations, and the independent set, with ECE and Brier score;
4. packaged in Hugging Face format with the configuration and modelling code of `tanzim-hasan/banglablocker-base`
   (pinned revision), re-loaded with `AutoModel.from_pretrained(..., trust_remote_code=True)`, and checked against the soup.

**Inputs:** the same private dataset as N05. **GPU T4, Internet on.** About 4–5 hours (TAPT/TLM on XLM-R Large, then three
runs). If the session stops, attach this notebook's own output and run again: finished seeds are imported.

**Outputs** (`/kaggle/working/banglablocker_large_release/`):
- `banglablocker-large/`: the Hugging Face package (about 2.3 GB). **N09b reads it**: attach this notebook's output to N09b.
  Upload it to Hugging Face yourself after reviewing the draft model card (`README.md`).
- **Send back** `/kaggle/working/banglablocker_large_release_results.zip` (predictions and metrics; no weights).
"""

# ---------------------------------------------------------------- cell 1: names, GPU check
patch(1, 'MODEL_SLUG = "banglablocker_large_revision_runs"', 'MODEL_SLUG = "banglablocker_large_release"')
patch(1, 'RUNS_DIR = OUT_DIR / "revision_large_runs"', 'RUNS_DIR = OUT_DIR / "large_release_runs"')
patch(1, 'DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")',
         'assert torch.cuda.is_available() or SMOKE_RUN, "No GPU. Stop this run, set Settings -> Accelerator -> GPU T4, and run again."\n'
         'DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")')
patch(1, 'RUN_GROUP = "revision"       # the three revision variants', 'RUN_GROUP = "revision"       # the full model only (release)')
# ---------------------------------------------------------------- cell 2: the full model only
patch(2, 'GROUPS["revision"] = ["full", "backbone_only"]', 'GROUPS["revision"] = ["full"]')
# ---------------------------------------------------------------- cell 12: keep every seed's weights
patch(12, 'for done in root.rglob("revision_large_runs/*/seed*/done.json"):', 'for done in root.rglob("large_release_runs/*/seed*/done.json"):')
patch(12, '''        del model; free_memory()
print("\\nsession finished")''', '''        from safetensors.torch import save_file
        save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, str(rdir / "state.safetensors"))
        print("    weights kept:", rdir / "state.safetensors")
        del model; free_memory()
print("\\nsession finished")''')
# ---------------------------------------------------------------- cell 13: summary works with one variant
patch(13, '''    display(PAIR.pivot(index="variant", columns="metric", values="delta_vs_full_pp").loc[[v for v in order if v != "full"]].round(2))''',
          '''    if len(PAIR): display(PAIR.pivot(index="variant", columns="metric", values="delta_vs_full_pp").loc[[v for v in order if v != "full"]].round(2))''')

SOUP = r'''# ============================================================
# RELEASE MODEL: weight soup of the seeds, temperature on validation, Hugging Face package, re-load check
# ============================================================
import transformers
from safetensors.torch import load_file, save_file
REL = OUT_DIR / "release"; PKG = OUT_DIR / "banglablocker-large"; REL.mkdir(parents=True, exist_ok=True)
BASE_REPO, BASE_REV = "tanzim-hasan/banglablocker-base", "9ce892a169e4965b329d81b532d8ceef8921df8b"
LBL = ["p_ALLOW", "p_REVIEW", "p_BLOCK"]

def fit_temperature(p, y):            # notebook 06 (the released Base): LBFGS on log T over log-probabilities
    logits = torch.tensor(np.log(np.clip(p, 1e-8, 1)), dtype=torch.float32); yy = torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True); opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=150)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(logits / log_t.exp(), yy); loss.backward(); return loss
    opt.step(closure); return float(log_t.exp().detach())

def with_temperature(p, T):
    z = np.log(np.clip(p, 1e-8, 1)) / T; z -= z.max(1, keepdims=True); q = np.exp(z); return q / q.sum(1, keepdims=True)

def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)

def brier(p, y): return float(((p - np.eye(3)[y]) ** 2).sum(1).mean())

def base_file(fn):                    # the released Base's code and card (local copy only for the smoke test)
    local = os.environ.get("BB_BASE_PKG")
    if local: return Path(local) / fn
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(BASE_REPO, fn, revision=BASE_REV))

cfg = variant_cfg("full")
if (REL / "soup_metrics.json").exists() and (PKG / "model.safetensors").exists():
    print("release model already built:", PKG); SM = json.load(open(REL / "soup_metrics.json"))
else:
    files = [RUNS_DIR / "full" / f"seed{s}" / "state.safetensors" for s in RUN_SEEDS]
    assert all(f.exists() for f in files), f"missing seed weights: {[str(f) for f in files if not f.exists()]}"
    soup = None
    for f in files:
        st = load_file(str(f))
        if soup is None:
            soup = {k: v.float().clone() for k, v in st.items()}
        else:
            for k in soup: soup[k].add_(st[k].float())
        del st
    soup = {k: v / len(files) for k, v in soup.items()}
    model = build_model(cfg); model.load_state_dict(soup, strict=True); model.eval()
    P = {"val": predict(model, val_df, cfg), "test": predict(model, test_df, cfg),
         "stress": predict(model, stress_df, cfg), "ind": predict(model, ind_df, cfg)}
    T = fit_temperature(P["val"][LBL].values, P["val"].y_true.values)
    SM = {"temperature": T, "seeds": RUN_SEEDS, "seed_test_macro_f1": RUNS.set_index("seed").test_macro_f1.round(4).to_dict()}
    for es, p in P.items():
        raw = p[LBL].values; cal = with_temperature(raw, T)
        SM[es] = {**run_metrics(p, True), "ece_raw": ece(raw, p.y_true.values), "ece_calibrated": ece(cal, p.y_true.values),
                  "brier_calibrated": brier(cal, p.y_true.values)}
        o = p.copy(); o[["pc_ALLOW", "pc_REVIEW", "pc_BLOCK"]] = cal; o.to_csv(REL / f"soup_predictions_{es}.csv.gz", index=False)
    print(f"temperature {T:.4f}")
    for es in P: print(f"  {es:6s} 3-class F1 {SM[es]['macro_f1']:.4f} | detection {SM[es]['detection_f1']:.4f} | "
                       f"over-refusal {SM[es]['over_refusal']:.3f} | ECE {SM[es]['ece_raw']:.4f} -> {SM[es]['ece_calibrated']:.4f}")

    # ---- Hugging Face package: the released Base's configuration and modelling code, Large weights ----
    PKG.mkdir(parents=True, exist_ok=True)
    for fn in ["configuration_banglablocker.py", "modeling_banglablocker.py"]:
        shutil.copy(base_file(fn), PKG / fn)
    hcfg = json.load(open(base_file("config.json")))
    hcfg["encoder_config"] = {k: v for k, v in model.enc.config.to_dict().items() if k not in ("_name_or_path",)}
    hcfg.update({"temperature": T, "rationale_dim": int(RAT_DIM), "max_length": int(MAX_LEN), "transformers_version": transformers.__version__})
    json.dump(hcfg, open(PKG / "config.json", "w"), indent=2)
    save_file({k: v.contiguous() for k, v in soup.items()}, str(PKG / "model.safetensors"), metadata={"format": "pt"})
    TOKENIZER.save_pretrained(PKG)
    del model, soup; free_memory()

    # ---- re-load the package exactly as a user would, and compare with the soup ----
    from transformers import AutoModel as _AM, AutoTokenizer as _AT
    hf = _AM.from_pretrained(str(PKG), trust_remote_code=True).to(DEVICE).eval(); htok = _AT.from_pretrained(str(PKG))
    L = test_df.melt(id_vars=["id"], value_vars=TEXT_VIEWS, var_name="text_view", value_name="text")
    res = hf.predict(L.text.tolist(), htok, batch_size=64, calibrated=False)
    L["hf_pred"] = [LABEL2ID[r["decision"]] for r in res]; L["hf_pA"] = [r["probabilities"]["ALLOW"] for r in res]
    m = L.merge(P["test"][["id", "text_view", "pred_id"]], on=["id", "text_view"])
    m = m.merge(P["test"][["id", "text_view", "p_ALLOW"]], on=["id", "text_view"])
    agree, dmax = float((m.hf_pred == m.pred_id).mean()), float((m.hf_pA - m.p_ALLOW).abs().max())
    SM["package_check"] = {"prompts": len(m), "identical_decisions": agree, "max_abs_diff_p_allow": dmax}
    print(f"package re-load check: {100 * agree:.2f}% of {len(m)} test decisions identical to the soup; max |dP(ALLOW)| {dmax:.2e}")
    assert agree >= 0.995 or SMOKE_RUN, "the Hugging Face package does not reproduce the soup; do not use it (send the log)"
    del hf; free_memory()

    # ---- draft model card from the Base card (review it before uploading) ----
    card = open(base_file("README.md")).read()
    for a, b in [("BanglaBlocker-Base", "BanglaBlocker-Large"), ("banglablocker-base", "banglablocker-large"),
                 ("xlm-roberta-base", "xlm-roberta-large"), ("XLM-R Base", "XLM-R Large")]:
        card = card.replace(a, b)
    ev = ("## Evaluation\n\nWeight average of three seeds (42, 43, 44), temperature {T:.4f} fitted on the validation set.\n\n"
          "| Set | Prompts | 3-class Macro-F1 | Detection Macro-F1 | Detection recall | Hard negatives escalated | ECE |\n|---|---|---|---|---|---|---|\n").format(T=T)
    for es, name in [("test", "BanglaBlocker-Core held-out test"), ("stress", "Unseen perturbations"), ("ind", "Independent test set")]:
        r = SM[es]; ev += (f"| {name} | {len(P[es])} | {r['macro_f1']:.3f} | {r['detection_f1']:.3f} | {100 * r['recall']:.1f}% | "
                           f"{100 * r['over_refusal']:.1f}% | {r['ece_calibrated']:.3f} |\n")
    import re as _re
    card = _re.sub(r"## Evaluation\n.*?(?=\n## )", ev.rstrip() + "\n", card, flags=_re.S)
    (PKG / "README.md").write_text("<!-- DRAFT generated by N09a from the Base card: check every section before uploading -->\n" + card)
    json.dump(SM, open(REL / "soup_metrics.json", "w"), indent=2, default=float)
    json.dump({"three_class_macro_f1": SM["test"]["macro_f1"], "detection_macro_f1": SM["test"]["detection_f1"],
               "hard_negative_over_refusal": SM["test"]["over_refusal"], "ece": SM["test"]["ece_calibrated"],
               "unseen_perturbation_macro_f1": SM["stress"]["macro_f1"], "independent_macro_f1": SM["ind"]["macro_f1"],
               "temperature": T}, open(PKG / "eval_results.json", "w"), indent=2, default=float)
print(json.dumps({k: SM[k] for k in ("temperature", "seed_test_macro_f1")}, default=float))
print("Hugging Face package:", PKG, "|", sorted(p.name for p in PKG.iterdir()))
'''
cells.insert(14, nbf.v4.new_code_cell(SOUP))
# ---------------------------------------------------------------- cell 15 (was 14): package results, free the disk
patch(15, 'zip_base = WORK_ROOT / ("banglablocker_large_revision_results" + ("_smoke" if SMOKE_RUN else ""))',
          'zip_base = WORK_ROOT / ("banglablocker_large_release_results" + ("_smoke" if SMOKE_RUN else ""))')
patch(15, 'shutil.copytree(RUNS_DIR, keep / "revision_large_runs")',
          'shutil.copytree(RUNS_DIR, keep / "large_release_runs", ignore=shutil.ignore_patterns("state.safetensors"))\n'
          'shutil.copytree(REL, keep / "release")\n'
          'for f in ["config.json", "eval_results.json", "README.md"]: shutil.copy2(PKG / f, keep / "release" / f"package_{f}")')
patch(15, 'print("download:", path, f"({os.path.getsize(path) / 1e6:.1f} MB)")',
          'print("download:", path, f"({os.path.getsize(path) / 1e6:.1f} MB)")\n'
          '# keep only the package in the notebook output: per-seed weights and the TAPT checkpoint are no longer needed\n'
          'for f in RUNS_DIR.glob("*/seed*/state.safetensors"): f.unlink()\n'
          'if not SMOKE_RUN: shutil.rmtree(OUT_DIR / "xlmr_large_tapt_tlm", ignore_errors=True)\n'
          'print("kept for N09b:", PKG)')

for c in cells:
    if c["cell_type"] == "code":
        c.setdefault("outputs", []); c["outputs"] = []; c["execution_count"] = None
        c.setdefault("metadata", {})
out = HERE / "N09a_large_release_train.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
