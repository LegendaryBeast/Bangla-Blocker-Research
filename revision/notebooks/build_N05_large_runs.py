"""Builds N05_large_runs.ipynb from N03_revision_runs.ipynb (itself the paper's ablation notebook plus asserted changes).
Same code, splits, seeds and recipe as N03, with the XLM-R Large backbone and the paper's Large encoder learning rate
(1.5e-5, Section 6.6). Variants: full BanglaBlocker-Large and the backbone-only XLM-R Large. Run build_N03 first."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / "N03_revision_runs.ipynb").read_text())
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"]) if isinstance(cells[i]["source"], list) else cells[i]["source"]


def patch(i, old, new, count=1):
    s = src(i)
    assert s.count(old) == count, f"cell {i}: expected {count} x {old[:70]!r}, found {s.count(old)}"
    cells[i]["source"] = s.replace(old, new)


cells[0]["source"] = r"""# N05 · Revision runs, Large: BanglaBlocker-Large and XLM-R Large, with predictions on the independent set

Identical to N03 (the paper's ablation notebook with the revision changes), except:
- the backbone is **XLM-R Large** (`FacebookAI/xlm-roberta-large`), with TAPT/TLM re-run on it;
- the encoder learning rate is **1.5e-5**, the value used for BanglaBlocker-Large in the paper (Section 6.6); everything else is unchanged;
- two variants, three seeds each (42, 43, 44):

| Variant | What it is |
|---|---|
| `full` | BanglaBlocker-Large, re-trained in this session |
| `backbone_only` | plain XLM-R Large + [CLS] + decision head in the same harness (no normaliser, augmentation, TAPT/TLM, auxiliary heads, or FiLM) |

Every run predicts the validation set, the held-out test set, the unseen-perturbation set, and the **independent test set**.

**Runtime:** TAPT/TLM on XLM-R Large plus six training runs, roughly 6–9 hours on a T4. Finished runs are skipped. If the
session stops, attach this notebook's own output as an input and run again; runs under `revision_large_runs/` are imported.
The optional `matched_baseline` can be added with `RUN_GROUP = "revision_plus_matched"`.

**Inputs:** the same private dataset as N03 (`SecBangla_clean_master_with_splits.csv`, `independent_test_v1.csv`); Internet on.

**Send back:** `/kaggle/working/banglablocker_large_revision_results.zip`.
"""

patch(1, 'BACKBONE = os.environ.get("BB_BACKBONE", "FacebookAI/xlm-roberta-base")',
         'BACKBONE = os.environ.get("BB_BACKBONE", "FacebookAI/xlm-roberta-large")')
patch(1, "LR_ENCODER = 3e-5", "LR_ENCODER = 1.5e-5            # BanglaBlocker-Large (paper, Section 6.6)")
patch(1, "TAPT_LR = 3e-5", "TAPT_LR = 1.5e-5               # TAPT/TLM uses the encoder learning rate (paper, Section 6.6)")
patch(1, 'MODEL_SLUG = "banglablocker_revision_runs"', 'MODEL_SLUG = "banglablocker_large_revision_runs"')
patch(1, 'RUNS_DIR = OUT_DIR / "revision_runs"', 'RUNS_DIR = OUT_DIR / "revision_large_runs"')
patch(2, 'GROUPS["revision"] = ["full", "matched_baseline", "backbone_only"]',
         'GROUPS["revision"] = ["full", "backbone_only"]\n'
         'GROUPS["revision_plus_matched"] = ["full", "backbone_only", "matched_baseline"]')
patch(2, '    RUN_VARIANTS = GROUPS[RUN_GROUP if RUN_GROUP == "revision" else int(RUN_GROUP)]; RUN_SEEDS = SEEDS',
         '    RUN_VARIANTS = GROUPS[RUN_GROUP if str(RUN_GROUP).startswith("revision") else int(RUN_GROUP)]; RUN_SEEDS = SEEDS')
# never reuse a Base TAPT checkpoint by mistake
patch(6, 'TAPT_DIR = OUT_DIR / "xlmr_base_tapt_tlm"', 'TAPT_DIR = OUT_DIR / "xlmr_large_tapt_tlm"')
patch(6, 'if c.parent.name == "xlmr_base_tapt_tlm" and any(c.parent.glob("*.safetensors")):',
         'if c.parent.name == "xlmr_large_tapt_tlm" and any(c.parent.glob("*.safetensors")):')
patch(12, 'for done in root.rglob("revision_runs/*/seed*/done.json"):',
          'for done in root.rglob("revision_large_runs/*/seed*/done.json"):')
patch(14, 'zip_base = WORK_ROOT / ("banglablocker_revision_results" + ("_smoke" if SMOKE_RUN else ""))',
          'zip_base = WORK_ROOT / ("banglablocker_large_revision_results" + ("_smoke" if SMOKE_RUN else ""))')
patch(14, 'shutil.copytree(RUNS_DIR, keep / "revision_runs")', 'shutil.copytree(RUNS_DIR, keep / "revision_large_runs")')

out = HERE / "N05_large_runs.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
