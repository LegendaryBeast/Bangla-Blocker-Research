"""Re-train the TF-IDF baselines exactly as in the paper and predict validation, held-out test and the
independent set. The held-out test predictions are compared with the released ones as a check."""
import numpy as np
import pandas as pd
from sklearn import __version__ as skv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from common import MASTER, HELDOUT, FORMS, LAB, load_ind, write_preds

master = pd.read_csv(MASTER)            # same reader as the paper's build_preds.py
ind = load_ind()


def flat(df):
    return pd.DataFrame([{"id": r.id, "form": f, "text": str(r[f]), "y": LAB[r.decision]}
                         for _, r in df.iterrows() for f in FORMS])


tr = flat(master[master.split == "train"])
sets = {"val": flat(master[master.split == "val"]),
        "heldout_test": flat(master[master.split == "heldout_test"]),
        "independent": flat(ind)}
vec = TfidfVectorizer(ngram_range=(1, 3), max_features=50000, sublinear_tf=True, analyzer="word",
                      token_pattern=r"(?u)\b\w+\b")
Xtr = vec.fit_transform(tr.text)
out = []
for name, clf in [("TF-IDF+LR", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
                  ("TF-IDF+SVM", LinearSVC(C=1.0, max_iter=2000, random_state=42))]:
    clf.fit(Xtr, tr.y)
    for es, d in sets.items():
        X = vec.transform(d.text)
        o = pd.DataFrame({"model": name, "seed": 0, "eval_set": es, "id": d.id, "form": d.form,
                          "y_pred": clf.predict(X)})
        o["flag"] = (o.y_pred > 0).astype(int)
        if name == "TF-IDF+LR":
            P = clf.predict_proba(X)
            o["pA"], o["pR"], o["pB"] = P[:, 0], P[:, 1], P[:, 2]
            o["score"] = P[:, 1] + P[:, 2]
        else:
            o["pA"] = o["pR"] = o["pB"] = np.nan
            o["score"] = clf.decision_function(X)[:, 1:].max(1)
        o["_y"] = d.y.values
        out.append(o)
P = pd.concat(out, ignore_index=True)

# check against the paper's released TF-IDF test predictions (scikit-learn 1.8 in the paper)
rel = pd.read_csv(HELDOUT)
print(f"scikit-learn {skv} (paper: 1.8)")
for name in ["TF-IDF+LR", "TF-IDF+SVM"]:
    a = P[(P.model == name) & (P.eval_set == "heldout_test")].merge(
        rel[rel.model == name][["id", "form", "y_pred"]], on=["id", "form"], suffixes=("", "_paper"))
    print(f"{name}: test macro-F1 {f1_score(a._y, a.y_pred, average='macro'):.4f} "
          f"(paper {f1_score(a._y, a.y_pred_paper, average='macro'):.4f}); "
          f"identical decisions on {100 * (a.y_pred == a.y_pred_paper).mean():.2f}% of {len(a)} prompts")
for (name, es), g in P.groupby(["model", "eval_set"]):
    print(f"  {name:11s} {es:13s} n={len(g):5d} 3-class macro-F1 {f1_score(g._y, g.y_pred, average='macro'):.3f}")
write_preds(P.drop(columns="_y"), "tfidf")
