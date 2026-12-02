"""Builds N03_revision_runs.ipynb from the paper's ablation notebook (notebooks/archive/BanglaBlocker_Base_Ablation_Kaggle.ipynb).
Every change is an exact, asserted text replacement, so the training code stays the paper's code."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "notebooks/archive/BanglaBlocker_Base_Ablation_Kaggle.ipynb"
nb = json.loads(SRC.read_text())
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"])


def patch(i, old, new, count=1):
    s = src(i)
    assert s.count(old) == count, f"cell {i}: expected {count} x {old[:60]!r}, found {s.count(old)}"
    cells[i]["source"] = s.replace(old, new)


# ---- cell 0: description ----
cells[0]["source"] = r"""# N03 · Revision runs: BanglaBlocker-Base vs a matched XLM-R baseline, with predictions on the independent set

This notebook is the paper's ablation notebook (`notebooks/archive/BanglaBlocker_Base_Ablation_Kaggle.ipynb`) with the
**same training code, splits, hyperparameters and seeds**. Only these things change:

| Variant | What it is | Why (reviewer comment) |
|---|---|---|
| `full` | BanglaBlocker-Base, re-trained in this session | reference for the comparisons; validation and independent-set scores |
| `matched_baseline` | XLM-R Base + [CLS] + decision head, **with** the same normaliser, B1–B4 augmentation and training recipe; no TAPT/TLM, auxiliary heads or losses, FiLM | R2.5: a matched XLM-R baseline with the same preprocessing and augmentation; R1.1 |
| `backbone_only` | XLM-R Base + [CLS] + decision head, without normaliser or augmentation (as in Table 12) | plain XLM-R on the independent set; R1.3 |

3 variants × seeds 42, 43, 44 = 9 runs, about 15 min each on a T4, plus TAPT/TLM (about 1 h) unless a TAPT checkpoint
folder named `xlmr_base_tapt_tlm` is attached.

Every run predicts the **validation set** (for thresholds chosen on validation, R2.4), the **held-out test set**, the
**unseen-perturbation set**, and the **independent test set** (R1.3).

**Inputs:** attach the private dataset with `SecBangla_clean_master_with_splits.csv` and `independent_test_v1.csv`
(`revision/kaggle_bundle/`). Train/validation/test are taken from the `split` column of the master file.
Internet must be on (XLM-R and multilingual-E5 are downloaded).

**Resume:** finished runs are skipped. If a session stops, attach this notebook's own output as an input and run again;
runs under `revision_runs/` are imported.

**Send back:** `/kaggle/working/banglablocker_revision_results.zip`.
"""

# ---- cell 1: run controls and output folder ----
patch(1, "SMOKE_RUN = False            # True = few-minute pipeline check on tiny data",
         'SMOKE_RUN = os.environ.get("BB_SMOKE", "0") == "1"   # True = few-minute pipeline check on tiny data')
patch(1, 'RUN_GROUP = 1                # 1, 2, 3 or "all"  (see the table above)',
         'RUN_GROUP = "revision"       # the three revision variants')
patch(1, 'MODEL_SLUG = "banglablocker_base_ablation"', 'MODEL_SLUG = "banglablocker_revision_runs"')
patch(1, 'RUNS_DIR = OUT_DIR / "ablation_runs"', 'RUNS_DIR = OUT_DIR / "revision_runs"')
# `os` is imported after the run controls in the original cell; move the controls' dependency up
patch(1, "# ---------------- Run controls ----------------", "import os\n# ---------------- Run controls ----------------")

# ---- cell 2: the matched baseline and the revision group ----
patch(2, """                           lambda_scl=0.0, rationale=False)),
])""", """                           lambda_scl=0.0, rationale=False)),
    # revision: backbone_only, but with the same normaliser and B1-B4 augmentation as BanglaBlocker (R2.5)
    ("matched_baseline", dict(normalize=True, tapt=False, augment_prob=AUGMENT_PROB_DEFAULT, attn_pool=False,
                              intent=False, film=False, lambda_ord=0.0, lambda_cons=0.0,
                              lambda_scl=0.0, rationale=False)),
])""")
patch(2, 'assert sorted(sum(GROUPS.values(), [])) == sorted(VARIANTS), "every variant must be in exactly one group"',
         'GROUPS["revision"] = ["full", "matched_baseline", "backbone_only"]')
patch(2, """if SMOKE_RUN:
    RUN_VARIANTS = list(VARIANTS)                         # exercise every switch""",
         """if SMOKE_RUN:
    RUN_VARIANTS = GROUPS["revision"]""")
patch(2, "    RUN_VARIANTS = GROUPS[int(RUN_GROUP)]; RUN_SEEDS = SEEDS",
         '    RUN_VARIANTS = GROUPS[RUN_GROUP if RUN_GROUP == "revision" else int(RUN_GROUP)]; RUN_SEEDS = SEEDS')

# ---- cell 3: splits from the master file; the independent set ----
patch(3, """def _valid_dir(p):
    p = Path(p); return p.is_dir() and (p / MASTER_FILENAME).exists() and (p / "train.csv").exists()""",
         """def _valid_dir(p):
    p = Path(p); return p.is_dir() and (p / MASTER_FILENAME).exists()""")
patch(3, """train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "val.csv")
test_df = pd.read_csv(DATA_DIR / "heldout_test.csv")""",
         """_master = pd.read_csv(DATA_DIR / MASTER_FILENAME)
if (DATA_DIR / "train.csv").exists():
    train_df = pd.read_csv(DATA_DIR / "train.csv"); val_df = pd.read_csv(DATA_DIR / "val.csv"); test_df = pd.read_csv(DATA_DIR / "heldout_test.csv")
else:   # same rows, taken from the split column of the master file
    train_df = _master[_master.split == "train"].reset_index(drop=True)
    val_df = _master[_master.split == "val"].reset_index(drop=True)
    test_df = _master[_master.split == "heldout_test"].reset_index(drop=True)

# independent test set (frozen_v1); never used for training or model selection
import hashlib
IND_SHA256 = "cc295dfb1387d7e4ac110b39ec37acba3287f85260dea139a6d0f9900fbb52fa"
_ind_hits = sorted(Path("/kaggle/input").rglob("independent_test_v1.csv")) if Path("/kaggle/input").exists() else []
_ind_hits += [p / "independent_test_v1.csv" for p in [DATA_DIR] if (p / "independent_test_v1.csv").exists()]
assert _ind_hits, "attach the dataset that contains independent_test_v1.csv"
assert hashlib.sha256(_ind_hits[0].read_bytes()).hexdigest() == IND_SHA256, "independent set is not frozen_v1"
ind_df = pd.read_csv(_ind_hits[0])
for v in TEXT_VIEWS:
    assert set(train_df[v]).isdisjoint(ind_df[v]), f"independent text found in training ({v})"
print("independent set:", len(ind_df), "scenarios")""")
patch(3, """    test_df = smoke_sample(test_df, SMOKE_TEST_N, 44)""",
         """    test_df = smoke_sample(test_df, SMOKE_TEST_N, 44)
    ind_df = smoke_sample(ind_df, SMOKE_TEST_N, 45)""")

# ---- cell 12: also predict validation and the independent set; import only revision runs ----
patch(12, 'for done in root.rglob("ablation_runs/*/seed*/done.json"):', 'for done in root.rglob("revision_runs/*/seed*/done.json"):')
patch(12, """        tp.to_csv(rdir / "predictions_test.csv.gz", index=False); sp.to_csv(rdir / "predictions_stress.csv.gz", index=False)
        m = run_metrics(tp, cfg["intent"]); ms = run_metrics(sp, cfg["intent"])""",
          """        tp.to_csv(rdir / "predictions_test.csv.gz", index=False); sp.to_csv(rdir / "predictions_stress.csv.gz", index=False)
        vp = predict(model, val_df, cfg); ip = predict(model, ind_df, cfg)
        vp.to_csv(rdir / "predictions_val.csv.gz", index=False); ip.to_csv(rdir / "predictions_ind.csv.gz", index=False)
        m = run_metrics(tp, cfg["intent"]); ms = run_metrics(sp, cfg["intent"]); mi = run_metrics(ip, cfg["intent"])""")
patch(12, """**{f"stress_{k}": v for k, v in ms.items()},""",
          """**{f"stress_{k}": v for k, v in ms.items()}, **{f"ind_{k}": v for k, v in mi.items()},""")
patch(12, """f"over-refusal {m['over_refusal']:.3f} | stress F1 {ms['macro_f1']:.4f} | {train_min:.1f} min")""",
          """f"over-refusal {m['over_refusal']:.3f} | stress F1 {ms['macro_f1']:.4f} | "
              f"independent F1 {mi['macro_f1']:.4f} (detection {mi['detection_f1']:.4f}) | {train_min:.1f} min")""")

# ---- cell 13: independent-set columns and paired tests ----
patch(13, """                                            "stress": pd.read_csv(done.parent / "predictions_stress.csv.gz")}""",
          """                                            "stress": pd.read_csv(done.parent / "predictions_stress.csv.gz"),
                                            "ind": pd.read_csv(done.parent / "predictions_ind.csv.gz")}""")
patch(13, """"test_matched_macro_f1", "test_intent_macro_f1", "stress_macro_f1", "epochs_run", "train_minutes"]""",
          """"test_matched_macro_f1", "test_intent_macro_f1", "stress_macro_f1",
        "ind_macro_f1", "ind_f1_REVIEW", "ind_detection_f1", "ind_recall", "ind_over_refusal", "epochs_run", "train_minutes"]""")
patch(13, """summ.to_csv(OUT_DIR / "ablation_mean.csv"); sd.to_csv(OUT_DIR / "ablation_sd.csv")""",
          """summ.to_csv(OUT_DIR / "revision_mean.csv"); sd.to_csv(OUT_DIR / "revision_sd.csv")""")
patch(13, """    PAIR = pd.DataFrame(pair_rows); PAIR.to_csv(OUT_DIR / "ablation_paired_vs_full.csv", index=False)""",
          """    # same paired bootstrap on the independent set (its scenarios are their own families)
    fams_i = np.array(sorted(ind_df.scenario_family_id.unique())); fidx_i = {f: i for i, f in enumerate(fams_i)}; Fi = len(fams_i)
    Wi = np.random.default_rng(2026).multinomial(Fi, np.ones(Fi) / Fi, size=N_BOOT).astype(float)
    def boot_i(v, kind):
        seeds = sorted(RUNS[RUNS.variant == v].seed); cs = [_counts(PREDS[(v, s)]["ind"], kind, fidx_i, Fi) for s in seeds]
        return np.mean([_score(Wi @ C, kind) for C in cs], 0), np.mean([_score(C.sum(0, keepdims=True), kind)[0] for C in cs])
    for v in order:
        if v == "full": continue
        for kind, label in [("3", "ind_three_class_f1"), ("bin", "ind_detection_f1"), ("or", "ind_over_refusal")]:
            bv, pv = boot_i(v, kind); bf, pf = boot_i("full", kind); d = bv - bf; pt = pv - pf
            p1 = (d >= 0).mean() if pt < 0 else (d <= 0).mean()
            pair_rows.append({"variant": v, "metric": label, "delta_vs_full_pp": 100 * pt,
                              "ci_lo_pp": 100 * np.percentile(d, 2.5), "ci_hi_pp": 100 * np.percentile(d, 97.5),
                              "p_two_sided": min(1.0, 2 * p1)})
    PAIR = pd.DataFrame(pair_rows); PAIR.to_csv(OUT_DIR / "revision_paired_vs_full.csv", index=False)""")

# ---- cell 14: package name ----
patch(14, 'zip_base = WORK_ROOT / ("banglablocker_ablation_results" + ("_smoke" if SMOKE_RUN else ""))',
          'zip_base = WORK_ROOT / ("banglablocker_revision_results" + ("_smoke" if SMOKE_RUN else ""))')
patch(14, 'shutil.copytree(RUNS_DIR, keep / "ablation_runs")', 'shutil.copytree(RUNS_DIR, keep / "revision_runs")')
patch(14, 'for f in OUT_DIR.glob("ablation_*.csv"): shutil.copy2(f, keep / f.name)',
          'for f in OUT_DIR.glob("revision_*.csv"): shutil.copy2(f, keep / f.name)')

for c in cells:                      # clear old outputs
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
out = Path(__file__).with_name("N03_revision_runs.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
