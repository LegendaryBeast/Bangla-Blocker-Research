"""TigerLLM-1B + LoRA re-scored on a T4 (N06; the paper's three adapters, float32) into the standard schema.
Named 'TigerLLM-1B [rev]' so that it does not mix with the submitted run [S]. Test decisions match [S] on 95.4-97.1%."""
import glob
import pandas as pd
from common import OUT, write_preds

P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "kaggle_N06/preds_tigerllm_*.csv.gz")))], ignore_index=True)
P["model"] = "TigerLLM-1B [rev]"
print(P.groupby(["eval_set", "seed"]).size().unstack())
write_preds(P, "n06_tigerllm_rescored"); print("written")
