"""Aggregate all 5 conditions x 3 splits, run McNemar + bootstrap CIs, plot 4 figures, and export 60-row audit."""

import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sacrebleu
import seaborn as sns

from eval_metrics import classify_row

#load japanese fonts
plt.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Yu Gothic")

#define baselines + tests
RUNS = [
    ("zeroshot", "Zero-Shot"),
    ("fewshot", "12-Shot ICL"),
    ("lora_r16_anchor", "LoRA r=16 (Anchor)"),
    ("lora_r16_no_anchor", "LoRA r=16 (No Anchor)"),
    ("lora_r8_anchor", "LoRA r=8 (Anchor)"),
]
SPLITS = ["test_seen", "test_unseen", "flores"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

#pair statistical significance test
def mcnemar_test(a_correct: list[bool], b_correct: list[bool]) -> dict:
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    c_only = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)
    n = b_only + c_only
    if n == 0:
        return {"b_only": 0, "c_only": 0, "p_value": 1.0}
    #if n <= 25, compute binomial p-value
    if n <= 25:
        k = min(b_only, c_only)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))
    #for n > 25, compute continuity corrected chi-squared p-value (yate's correction)
    else:
        chi2 = ((abs(b_only - c_only) - 1) ** 2) / n
        p = math.erfc(math.sqrt(chi2 / 2.0))
    return {"b_only": b_only, "c_only": c_only, "p_value": round(p, 6)}

#run paired bootstrap resampling on predictions a and b
def bootstrap_chrf_diff(preds_a: list[str], preds_b: list[str], refs: list[str], n_boot: int = 1000, seed: int = 42) -> dict:
    rng = random.Random(seed)
    n = len(refs)
    diffs = []
    metric = sacrebleu.metrics.CHRF(word_order=2, references=[refs])
    stats_a = np.asarray(metric._extract_corpus_statistics(preds_a, None), dtype=np.int64)
    stats_b = np.asarray(metric._extract_corpus_statistics(preds_b, None), dtype=np.int64)
    #repeat getting random index, comparing pa to pb's to reference translation sentence, then appending
    #the score difference of b to a into diff
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = stats_a[idx].sum(axis=0).tolist()
        sb = stats_b[idx].sum(axis=0).tolist()
        diffs.append(
            metric._compute_score_from_stats(sb).score
            - metric._compute_score_from_stats(sa).score
        )
    diffs.sort()
    #meaning: if interval crosses 0, B scored lower than A on some test sets
    return {
        "mean_diff": round(sum(diffs) / len(diffs), 2),
        "ci95_low": round(diffs[int(0.025 * n_boot)], 2),
        "ci95_high": round(diffs[int(0.975 * n_boot)], 2),
    }


def main() -> None:
    met_dir = Path("results/metrics")
    pred_dir = Path("results/predictions")
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    #Master comparison table
    table_rows = []
    cat_rows = []
    for run_id, label in RUNS:
        for split in SPLITS:
            s = json.loads((met_dir / f"{run_id}_{split}_summary.json").read_text(encoding="utf-8"))
            bleu_key = next((k for k in s if k.startswith("bleu_")), "bleu_char")
            table_rows.append({
                "run_id": run_id,
                "model": label,
                "split": split,
                "n_rows": s["n_rows"],
                "strict_acc": s.get("strict_accuracy"),
                "cond_acc": s.get("conditional_accuracy"),
                "chrf_pp": s["chrf_pp"],
                "bleu": s[bleu_key],
                "correct": s.get("counts", {}).get("Correct"),
                "distractor": s.get("counts", {}).get("Distractor"),
                "paraphrase": s.get("counts", {}).get("Paraphrase"),
            })
            for cat, cdata in s.get("by_category", {}).items():
                cat_rows.append({
                    "model": label,
                    "split": split,
                    "category": cat,
                    "strict_acc": cdata["strict_accuracy"],
                    "cond_acc": cdata["conditional_accuracy"],
                })

    master_df = pd.DataFrame(table_rows)
    master_df.to_csv(met_dir / "master_comparison.csv", index=False)
    (met_dir / "master_comparison.md").write_text(master_df.to_markdown(index=False), encoding="utf-8")
    print("Wrote master_comparison.csv and master_comparison.md", flush=True)

    #Statistical tests (vs zeroshot + anchor vs no_anchor + r16 vs r8)
    comparisons = [
        ("zeroshot", "fewshot"),
        ("zeroshot", "lora_r16_anchor"),
        ("lora_r16_no_anchor", "lora_r16_anchor"),
        ("lora_r8_anchor", "lora_r16_anchor"),
    ]
    stat_out = {}
    for split in SPLITS:
        stat_out[split] = {}
        for base_id, cand_id in comparisons:
            ra = load_jsonl(pred_dir / f"{base_id}_{split}.jsonl")
            rb = load_jsonl(pred_dir / f"{cand_id}_{split}.jsonl")
            key = f"{cand_id}_vs_{base_id}"
            print(f"Running stats: [{split}] {key}...", flush=True)
            entry = {"chrf_diff": bootstrap_chrf_diff([x["prediction"] for x in ra], [x["prediction"] for x in rb], [x["jp"] for x in ra])}
            if split != "flores":
                ca = [classify_row(x["prediction"], x["target_lemma"], x["distractor_lemmas"]) == "Correct" for x in ra]
                cb = [classify_row(x["prediction"], x["target_lemma"], x["distractor_lemmas"]) == "Correct" for x in rb]
                entry["mcnemar_strict"] = mcnemar_test(ca, cb)
            stat_out[split][key] = entry
    (met_dir / "stat_tests.json").write_text(json.dumps(stat_out, indent=2), encoding="utf-8")
    print("Wrote stat_tests.json; generating figures and manual audit...", flush=True)

    #Figures
    disamb_df = master_df[master_df["split"].isin(["test_seen", "test_unseen"])].melt(
        id_vars=["model", "split"], value_vars=["strict_acc", "cond_acc"], var_name="Metric", value_name="Accuracy"
    )
    g = sns.catplot(data=disamb_df, x="model", y="Accuracy", hue="Metric", col="split", kind="bar", height=4.5, aspect=1.2)
    g.set_xticklabels(rotation=25, ha="right")
    g.savefig(fig_dir / "fig_disambiguation_comparison.png", dpi=200)
    plt.close("all")

    cat_df = pd.DataFrame(cat_rows)
    g = sns.catplot(data=cat_df, x="category", y="strict_acc", hue="model", col="split", kind="bar", height=4.5, aspect=1.2)
    g.savefig(fig_dir / "fig_category_accuracy.png", dpi=200)
    plt.close("all")

    seen_df = master_df[master_df["split"] == "test_seen"][["model", "strict_acc"]].merge(
        master_df[master_df["split"] == "flores"][["model", "chrf_pp"]], on="model"
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=seen_df, x="chrf_pp", y="strict_acc", hue="model", s=140, ax=ax)
    ax.set_title("Disambiguation (Test-Seen) vs. General Quality (FLORES-200)")
    ax.set_xlabel("FLORES-200 chrF++")
    ax.set_ylabel("Test-Seen Strict Accuracy")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_forgetting_tradeoff.png", dpi=200)
    plt.close(fig)

    err_df = master_df[master_df["split"] == "test_seen"].melt(
        id_vars="model", value_vars=["correct", "distractor", "paraphrase"], var_name="Outcome", value_name="Count"
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=err_df, x="model", y="Count", hue="Outcome", ax=ax)
    ax.set_title("Test-Seen Outcome Breakdown (1,095 Sentences)")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_error_breakdown.png", dpi=200)
    plt.close(fig)

    #60-row stratified manual audit (15 per category A-D from test_seen)
    zs = load_jsonl(pred_dir / "zeroshot_test_seen.jsonl")
    fs = load_jsonl(pred_dir / "fewshot_test_seen.jsonl")
    lr = load_jsonl(pred_dir / "lora_r16_anchor_test_seen.jsonl")
    by_cat = {"A": [], "B": [], "C": [], "D": []}
    for z, f, l in zip(zs, fs, lr):
        by_cat[z["category"]].append((z, f, l))
    rng = random.Random(42)
    audit = []
    for cat in ("A", "B", "C", "D"):
        sample = rng.sample(by_cat[cat], min(15, len(by_cat[cat])))
        for z, f, l in sample:
            audit.append({
                "id": z["id"], "pair_id": z["pair_id"], "category": cat,
                "target_lemma": z["target_lemma"], "en": z["en"], "jp_ref": z["jp"],
                "zeroshot_pred": z["prediction"], "fewshot_pred": f["prediction"], "lora_r16_pred": l["prediction"],
                "human_judgment": "", "notes": "",
            })
    pd.DataFrame(audit).to_csv(met_dir / "manual_audit_sample.csv", index=False, encoding="utf-8-sig")
    print("Generated master_comparison, stat_tests.json, 4 figures, and manual_audit_sample.csv")


if __name__ == "__main__":
    main()
