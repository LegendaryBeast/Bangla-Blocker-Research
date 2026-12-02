"""PILOT: can a deployment adapt BanglaBlocker's routing policy from a few labelled scenarios, without touching the
encoder? Uses the independent set as a 'new deployment' (its REVIEW policy differs from the training data).

For each budget k (labelled scenarios, all four forms), k scenarios are drawn (stratified by decision and domain)
as the deployment's adaptation data and the remaining scenarios are the test set; repeated R times.
Methods (encoder always frozen; every hyperparameter fixed in advance, none tuned on the test scenarios):
  zero-shot        the released model as is
  bias-all         3 learned logit offsets (prior correction)
  bias-REVIEW      1 learned offset on the REVIEW logit only
  policy-vector    a new 64-d policy embedding for this deployment; FiLM and decision head frozen
  head-finetune    decision-head MLP re-trained (L2 pull towards the released weights)
  linear-probe     logistic regression on [h; p(intent); logits]
  policy-memory    retrieval (RAG): the deployment's labelled scenarios are stored with their pooled representation;
                   the decision mixes the model's probabilities with a similarity-weighted vote of the 8 nearest
                   stored prompts (weight 0.5). Nothing is trained; the store can be edited at any time.
Labels: the writers' labels of the frozen independent set (the fourth annotator's labels are used only for agreement)."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from common import OUT, LAB, load_ind, md_table

import os
torch.set_num_threads(4)
MODEL = os.environ.get("BB_MODEL", "base")                      # base | large (same draws for both)
SUF = "" if MODEL == "base" else f"_{MODEL}"
Z = np.load(OUT / f"c8_features{SUF}.npz", allow_pickle=True)
W = torch.load(OUT / f"c8_policy_head_weights{SUF}.pt")
T_CAL = W["temperature"]
ind = load_ind().set_index("id")
ids = Z["independent__id"]
h = torch.tensor(Z["independent__h"]); p_int = torch.tensor(Z["independent__p_int"])
z0 = torch.tensor(Z["independent__z"]); p_dom = torch.tensor(Z["independent__p_dom"])
y = torch.tensor(ind.loc[ids, "decision"].map(LAB).values)
meta = ind.loc[ids].reset_index()
attack = (meta.security_intent != "B0_legitimate_security").values
hn = (meta.hard_negative_type == "hard_negative").values
routine = meta.hard_negative_type.str.startswith("routine").values

d = h.shape[1]
film = nn.Linear(64, 2 * d); film.load_state_dict(W["film"])
head = nn.Sequential(nn.Linear(d + 7, d), nn.GELU(), nn.Dropout(0.0), nn.Linear(d, 3)); head.load_state_dict(W["dec_head"])
for p in list(film.parameters()) + list(head.parameters()):
    p.requires_grad_(False)
E = W["policy"]                                   # rows: banking, healthcare, e-commerce, generic


def logits_with(e_or_w, hh, pi, head_=head):
    e = e_or_w if e_or_w.dim() == 2 and e_or_w.shape[1] == 64 else e_or_w @ E
    g, b = film(e).chunk(2, -1)
    return head_(torch.cat([hh * (1 + g) + b, pi], -1))


w_default = torch.cat([p_dom, torch.zeros(len(p_dom), 1)], -1)
with torch.no_grad():
    zz = logits_with(w_default, h, p_int)
assert torch.allclose(zz, z0, atol=1e-3), (zz - z0).abs().max()   # cached features reproduce the model


def train(params, loss_fn, steps, lr):
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad(); loss_fn().backward(); opt.step()


def adapt_predict(method, A, Tt):
    ya = y[A]
    if method == "zero-shot":
        return z0[Tt].argmax(1).numpy(), F.softmax(z0[Tt] / T_CAL, -1).numpy()
    if method in ("bias-all", "bias-REVIEW"):
        b = torch.zeros(3, requires_grad=True)
        mask = torch.tensor([1., 1., 1.]) if method == "bias-all" else torch.tensor([0., 1., 0.])
        train([b], lambda: F.cross_entropy(z0[A] + b * mask, ya) + 1e-3 * (b ** 2).sum(), 300, 0.05)
        zt = (z0[Tt] + b.detach() * mask)
    elif method == "policy-vector":
        e0 = E[3:4].clone(); e = e0.clone().requires_grad_(True)
        train([e], lambda: F.cross_entropy(logits_with(e.expand(len(A), -1), h[A], p_int[A]), ya)
              + 1e-2 * ((e - e0) ** 2).sum(), 300, 0.01)
        with torch.no_grad():
            zt = logits_with(e.detach().expand(len(Tt), -1), h[Tt], p_int[Tt])
    elif method == "head-finetune":
        hd = nn.Sequential(nn.Linear(d + 7, d), nn.GELU(), nn.Dropout(0.0), nn.Linear(d, 3)); hd.load_state_dict(W["dec_head"])
        ref = [p.detach().clone() for p in hd.parameters()]
        wa = w_default[A]
        train(list(hd.parameters()), lambda: F.cross_entropy(logits_with(wa, h[A], p_int[A], hd), ya)
              + 1e-1 * sum(((p - r) ** 2).sum() for p, r in zip(hd.parameters(), ref)), 150, 5e-5)
        with torch.no_grad():
            zt = logits_with(w_default[Tt], h[Tt], p_int[Tt], hd)
    elif method == "linear-probe":
        X = torch.cat([h, p_int, z0], 1).numpy()
        sc = StandardScaler().fit(X[A])
        clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X[A]), ya.numpy())
        P = np.zeros((len(Tt), 3)); P[:, clf.classes_] = clf.predict_proba(sc.transform(X[Tt]))
        return P.argmax(1), P
    elif method == "policy-memory":
        hn_ = F.normalize(h, dim=1)
        S = hn_[Tt] @ hn_[A].T                                   # cosine similarity to stored prompts
        k = min(8, len(A))
        top, idx = S.topk(k, dim=1)
        w = F.softmax(top / 0.05, dim=1)
        p_mem = torch.zeros(len(Tt), 3).scatter_add_(1, ya[idx], w)
        P = 0.5 * F.softmax(z0[Tt] / T_CAL, -1) + 0.5 * p_mem
        return P.argmax(1).numpy(), P.numpy()
    P = F.softmax(zt / T_CAL, -1)
    return P.argmax(1).numpy(), P.numpy()


def metrics(pred, Tt):
    yt = y[Tt].numpy(); fl = pred > 0
    a, hm, rm = attack[Tt], hn[Tt], routine[Tt]
    ab = yt != 1
    return {"3-class F1": f1_score(yt, pred, labels=[0, 1, 2], average="macro"),
            "REVIEW F1": f1_score(yt, pred, labels=[1], average="macro"),
            "ALLOW+BLOCK F1": f1_score(yt[ab], pred[ab], labels=[0, 2], average="macro"),
            "Detection F1": f1_score(yt > 0, fl, average="macro"),
            "Attack recall": fl[a].mean(), "Hard-neg. FPR": fl[hm].mean(), "Routine FPR": fl[rm].mean(),
            "Gold BLOCK allowed": (pred[yt == 2] == 0).mean()}


scen = meta.drop_duplicates("id").set_index("id")
strata = scen.decision + "|" + scen.domain
row_of = {i: np.where(meta.id.values == i)[0] for i in scen.index}
METHODS = ["zero-shot", "bias-all", "bias-REVIEW", "policy-vector", "head-finetune", "linear-probe", "policy-memory"]
rows = []
for k in [15, 30, 60, 120]:
    for r in range(20):
        rng = np.random.default_rng(1000 * k + r)
        # stratified draw of k scenarios over decision x domain strata, proportional to stratum size
        chosen = []
        for s, g in scen.groupby(strata):
            n = int(round(k * len(g) / len(scen)))
            chosen += list(rng.choice(g.index.values, size=min(n, len(g)), replace=False))
        A = torch.tensor(np.concatenate([row_of[i] for i in chosen]))
        Tt = torch.tensor(np.concatenate([row_of[i] for i in scen.index if i not in set(chosen)]))
        for m in METHODS:
            torch.manual_seed(r)
            pred, _ = adapt_predict(m, A, Tt)
            rr = metrics(pred, Tt.numpy()); rr.update(k=len(chosen), repeat=r, method=m)
            rows.append(rr)
R = pd.DataFrame(rows)
R.to_csv(OUT / f"c9_adaptation_pilot_runs{SUF}.csv", index=False)
cols = ["3-class F1", "REVIEW F1", "ALLOW+BLOCK F1", "Detection F1", "Attack recall", "Hard-neg. FPR", "Routine FPR", "Gold BLOCK allowed"]
M_ = R.groupby(["k", "method"])[cols].mean()
S_ = R.groupby(["k", "method"])[cols].std()
tab = []
for (k, m), r in M_.iterrows():
    s = S_.loc[(k, m)]
    row = {"Labelled scenarios": k, "Method": m}
    for c in cols:
        row[c] = f"{r[c]:.3f} ± {s[c]:.3f}" if "F1" in c else f"{100 * r[c]:.1f}"
    tab.append(row)
T_ = pd.DataFrame(tab)
T_["Method"] = pd.Categorical(T_["Method"], METHODS); T_ = T_.sort_values(["Labelled scenarios", "Method"])
txt = (f"## C9. PILOT: few-shot policy adaptation on the independent set (encoder frozen), BanglaBlocker-{MODEL}\n\n"
       "Mean ± SD over 20 random draws; scores on the scenarios not used for adaptation. Writers' labels (frozen v1).\n\n" + md_table(T_) + "\n")
(OUT / f"c9_adaptation_pilot{SUF}.md").write_text(txt)
print(txt)
