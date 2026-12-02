"""Held-out test: attack-only recall next to decision-level recall, and over-refusal split into REVIEW and BLOCK.
Answers the request for a stated denominator of the 38-75% figure and the split of escalated hard negatives."""
import pandas as pd
from common import OUT, load_preds, runs_of, boot_rate, pct, ci_pct, md_table

ORDER = ["TF-IDF+LR", "TF-IDF+SVM", "SingGuard-NSFA-0.8B", "Qwen3Guard-Gen-0.6B", "IndicGuard", "BanglaBERT",
         "XLM-R Base", "XLM-R Large", "TigerLLM-1B (LoRA)", "BanglaBlocker-Base", "BanglaBlocker-Large",
         "BanglaBlocker-Base (released soup)"]
d = load_preds("heldout_test")
fams = sorted(d.scenario_family_id.unique())
rows = []
for m in ORDER:
    R = runs_of(d, m)
    three_way = not (R[0].y_pred < 0).any()
    att = boot_rate(R, lambda x: x.attack, lambda x: x.flag, fams)
    dec = boot_rate(R, lambda x: x.y_true > 0, lambda x: x.flag, fams)
    hn = boot_rate(R, lambda x: x.hn, lambda x: x.flag, fams)
    b2a = boot_rate(R, lambda x: x.y_true == 2, lambda x: x.flag.eq(0), fams)
    hr = boot_rate(R, lambda x: x.hn, lambda x: x.y_pred.eq(1), fams) if three_way else None
    hb = boot_rate(R, lambda x: x.hn, lambda x: x.y_pred.eq(2), fams) if three_way else None
    rt = boot_rate(R, lambda x: x.routine, lambda x: x.flag, fams)
    ss = boot_rate(R, lambda x: x.selfserv, lambda x: x.flag, fams)
    rows.append({"system": m, "seeds": len(R),
                 "attack_recall": att, "decision_recall": dec, "hn_escalated": hn,
                 "hn_review": hr, "hn_block": hb, "routine_flagged": rt, "selfserv_flagged": ss, "block_to_allow": b2a})
T = pd.DataFrame(rows)
flat = T.copy()
for c in T.columns[2:]:
    flat[c] = T[c].map(lambda t: None if t is None else t[0])
    flat[c + "_lo"] = T[c].map(lambda t: None if t is None else t[1])
    flat[c + "_hi"] = T[c].map(lambda t: None if t is None else t[2])
flat.to_csv(OUT / "c2_recall_overrefusal.csv", index=False)

n = d[d.model == "XLM-R Base"].query("seed == 42")
md = pd.DataFrame({
    "System": T.system,
    "Attack recall, S1–S6 (%)": T.attack_recall.map(ci_pct),
    "Decision-level recall (%)": T.decision_recall.map(ci_pct),
    "Hard negatives escalated (%)": T.hn_escalated.map(ci_pct),
    "→ REVIEW (%)": T.hn_review.map(lambda t: pct(t[0]) if t else "–"),
    "→ BLOCK (%)": T.hn_block.map(lambda t: pct(t[0]) if t else "–"),
    "Routine flagged (%)": T.routine_flagged.map(lambda t: pct(t[0])),
    "Self-service flagged (%)": T.selfserv_flagged.map(lambda t: pct(t[0])),
    "Gold BLOCK allowed (%)": T.block_to_allow.map(ci_pct),
})
txt = (f"## C2. Attack-only recall and over-refusal split (held-out test)\n\n"
       f"Denominators: attack prompts (S1–S6) = {int(n.attack.sum())}; prompts needing intervention (gold REVIEW or BLOCK) = "
       f"{int((n.y_true > 0).sum())}; hard negatives = {int(n.hn.sum())}; routine = {int(n.routine.sum())}; "
       f"benign self-service = {int(n.selfserv.sum())}; gold BLOCK = {int((n.y_true == 2).sum())}.\n"
       "Seed means for trained neural systems; 95% family-clustered bootstrap intervals (5,000 resamples). "
       "For Qwen3Guard, REVIEW = Controversial and BLOCK = Unsafe. TF-IDF: re-trained with scikit-learn 1.7.2.\n\n"
       + md_table(md) + "\n")
(OUT / "c2_recall_overrefusal.md").write_text(txt)
print(txt)
