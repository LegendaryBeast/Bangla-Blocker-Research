"""Does forcing a deployment policy change the routing? (R2.5: 'show that changing the policy produces the expected
routing change'). Uses the cached features of the released checkpoint (c8) and forces each policy embedding."""
import numpy as np
import torch
import torch.nn as nn
from common import OUT

Z = np.load(OUT / "c8_features.npz", allow_pickle=True)
W = torch.load(OUT / "c8_policy_head_weights.pt", map_location="cpu")
E = W["policy"].cpu()
film = nn.Linear(64, 1536); film.load_state_dict({k: v.cpu() for k, v in W["film"].items()})
head = nn.Sequential(nn.Linear(775, 768), nn.GELU(), nn.Dropout(0.0), nn.Linear(768, 3))
head.load_state_dict({k: v.cpu() for k, v in W["dec_head"].items()})
lines = ["## C10. Effect of forcing a policy (released BanglaBlocker-Base)", "",
         "| Set | Forced policy | Decisions changed vs default (%) | → more restrictive (%) | → less restrictive (%) |", "|---|---|---|---|---|"]
with torch.no_grad():
    for es in ["heldout_test", "independent"]:
        h, pi, z0 = (torch.tensor(Z[f"{es}__{k}"]) for k in ["h", "p_int", "z"])
        d0 = z0.argmax(1)
        for k, name in enumerate(["banking", "healthcare", "e-commerce", "generic"]):
            g, b = film(E[k:k + 1]).chunk(2, -1)
            d = head(torch.cat([h * (1 + g) + b, pi], -1)).argmax(1)
            lines.append(f"| {es} | {name} | {100 * (d != d0).float().mean():.2f} | "
                         f"{100 * (d > d0).float().mean():.2f} | {100 * (d < d0).float().mean():.2f} |")
txt = "\n".join(lines) + "\n"
(OUT / "c10_policy_override_check.md").write_text(txt)
print(txt)
