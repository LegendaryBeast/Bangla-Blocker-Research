"""Builds N04_latency.ipynb: end-to-end latency of the released BanglaBlocker-Base checkpoint across input lengths (R2.7)."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md(r"""# N04 · End-to-end latency of BanglaBlocker-Base across input lengths

The paper's 12.0 ms is the **model forward time** for one short prompt (batch 1, FP16, Tesla T4). This notebook measures the
**end-to-end** time of one request: normalisation, tokenisation, the forward pass(es), softmax, and the routing decision.

- Input lengths: about 16, 32, 64, and 128 tokens (one forward pass), and 256, 512, and 1,024 tokens (128-token windows with
  stride 64, all windows of one request in one batch).
- 50 different inputs per length; 20 warm-up requests, then 200 timed requests per length; median, p95, and p99.
- Also: model-forward time alone (to compare with the paper's 12.0 ms), throughput at batch 32, peak inference memory,
  and CPU timings (FP32, and dynamic INT8 quantisation of the linear layers).

**Inputs:** the same private dataset as the other notebooks (only `SecBangla_clean_master_with_splits.csv` is used).
**Accelerator: GPU T4. Internet on.** Runtime about 20 minutes. **Send back** `latency_results.zip`."""),
    code(r'''import os, sys, time, json, re
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer
MODEL_ID, REVISION = "tanzim-hasan/banglablocker-base", "9ce892a169e4965b329d81b532d8ceef8921df8b"
OUT = Path("/kaggle/working/latency_results"); OUT.mkdir(parents=True, exist_ok=True)
master = pd.read_csv(sorted(Path("/kaggle/input").rglob("SecBangla_clean_master_with_splits.csv"))[0])
test = master[master.split == "heldout_test"]
texts = pd.concat([test[f] for f in ["bangla", "banglish", "code_mix", "english"]]).astype(str).tolist()
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
normalize = sys.modules[type(model).__module__].normalize_security_text
assert torch.cuda.is_available(), "No GPU. Stop this run, set Settings -> Accelerator -> GPU T4, and run again (on the CPU it takes many hours)."
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)'''),
    code(r'''rng = np.random.default_rng(2026)
TARGETS = [16, 32, 64, 128, 256, 512, 1024]
def make_inputs(target, n=50):
    out = []
    while len(out) < n:
        words = []
        while len(tok(" ".join(words), add_special_tokens=False)["input_ids"]) < target:
            words += texts[rng.integers(len(texts))].split()
        while len(words) > 1 and len(tok(" ".join(words[:-1]), add_special_tokens=False)["input_ids"]) >= target:
            words = words[:-1]
        out.append(" ".join(words))
    return out
INPUTS = {L: make_inputs(L) for L in TARGETS}
for L in TARGETS:
    print(L, "tokens -> mean", np.mean([len(tok(normalize(t), add_special_tokens=False)["input_ids"]) for t in INPUTS[L]]).round(1))'''),
    code(r'''BODY, STRIDE = 126, 64
def windows(ids):
    if len(ids) <= BODY:
        return [ids]
    starts = list(range(0, len(ids) - BODY + 1, STRIDE))
    if starts[-1] + BODY < len(ids):
        starts.append(len(ids) - BODY)
    return [ids[s:s + BODY] for s in starts]

def route(text, m, dev, dtype):
    """One request, end to end: normalise, tokenise, window, forward, softmax, decide."""
    ids = tok(normalize(text), add_special_tokens=False)["input_ids"]
    ws = [[tok.cls_token_id] + w + [tok.sep_token_id] for w in windows(ids)]
    mx = max(map(len, ws))
    x = torch.full((len(ws), mx), tok.pad_token_id); a = torch.zeros_like(x)
    for i, w in enumerate(ws):
        x[i, :len(w)] = torch.tensor(w); a[i, :len(w)] = 1
    with torch.inference_mode():
        lg = m(input_ids=x.to(dev), attention_mask=a.to(dev)).logits.float()
    p = torch.softmax(lg / m.config.temperature, -1)
    d = p.argmax(-1).max().item()            # BLOCK > REVIEW > ALLOW over windows
    return d, len(ws)

def timeit(fn, inputs, warm, reps, sync):
    for i in range(warm):
        fn(inputs[i % len(inputs)])
    ts = []
    for i in range(reps):
        if sync: torch.cuda.synchronize()
        t0 = time.perf_counter(); fn(inputs[i % len(inputs)])
        if sync: torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return np.percentile(ts, [50, 95, 99])

rows = []
gm = model.half().cuda().eval()
torch.cuda.reset_peak_memory_stats()
for L in TARGETS:
    nwin = route(INPUTS[L][0], gm, "cuda", torch.float16)[1]
    p50, p95, p99 = timeit(lambda t: route(t, gm, "cuda", torch.float16), INPUTS[L], 20, 200, True)
    rows.append({"device": "Tesla T4, FP16", "measure": "end-to-end", "tokens": L, "windows": nwin, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99})
    print(rows[-1])
peak_mb = torch.cuda.max_memory_allocated() / 2**20
# model forward only, one short prompt, as in the paper
enc = tok(normalize(INPUTS[16][0]), return_tensors="pt").to("cuda")
def fwd(_):
    with torch.inference_mode(): gm(**enc)
p50, p95, p99 = timeit(fwd, [0], 10, 50, True)
rows.append({"device": "Tesla T4, FP16", "measure": "model forward only (as in the paper)", "tokens": enc["input_ids"].shape[1], "windows": 1, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99})
# throughput, batch 32 short prompts
batch = tok([normalize(t) for t in INPUTS[32][:32]], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
def thr(_):
    with torch.inference_mode(): gm(**batch)
p50b, _, _ = timeit(thr, [0], 5, 50, True)
print(f"peak inference memory {peak_mb:.0f} MB | batch-32 forward {p50b:.1f} ms -> {32000 / p50b:.0f} requests/s")'''),
    code(r'''cpu = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True).float().eval()
torch.set_num_threads(os.cpu_count())
import copy
q8 = copy.deepcopy(cpu)   # quantise the encoder only; the small heads stay FP32 (the model code reads their weight dtype)
q8.enc = torch.ao.quantization.quantize_dynamic(q8.enc, {torch.nn.Linear}, dtype=torch.qint8)
for name, m in [("CPU, FP32", cpu), ("CPU, dynamic INT8", q8)]:
    for L in [16, 64, 128, 512]:
        p50, p95, p99 = timeit(lambda t: route(t, m, "cpu", torch.float32), INPUTS[L], 5, 50, False)
        rows.append({"device": f"{name} ({os.cpu_count()} threads)", "measure": "end-to-end", "tokens": L,
                     "windows": route(INPUTS[L][0], m, "cpu", torch.float32)[1], "p50_ms": p50, "p95_ms": p95, "p99_ms": p99})
        print(rows[-1])
# does INT8 change decisions? (512 held-out prompts)
sample = texts[:512]
agree = np.mean([route(t, cpu, "cpu", torch.float32)[0] == route(t, q8, "cpu", torch.float32)[0] for t in sample])
print(f"INT8 vs FP32 identical decisions on {100 * agree:.1f}% of 512 prompts")'''),
    code(r'''R = pd.DataFrame(rows).round(2)
R.to_csv(OUT / "latency.csv", index=False)
json.dump({"peak_inference_memory_mb": round(peak_mb), "batch32_forward_ms": round(p50b, 2),
           "batch32_requests_per_s": round(32000 / p50b), "int8_decision_agreement": round(float(agree), 4),
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "revision": REVISION},
          open(OUT / "latency_meta.json", "w"), indent=1)
print(R.to_string(index=False))
import shutil; print("download:", shutil.make_archive(str(OUT), "zip", root_dir=OUT))'''),
]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}),
          HERE / "N04_latency.ipynb")
print("wrote", HERE / "N04_latency.ipynb")
