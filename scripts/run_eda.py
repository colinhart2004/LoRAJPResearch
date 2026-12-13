"""Generate EDA tables and 3 figures"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Yu Gothic")


def load_jsonl(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def main() -> None:
    #define paths and make folders for results
    proc = Path("data/processed")
    fig_dir = Path("results/figures")
    met_dir = Path("results/metrics")
    fig_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    #load build_stats
    stats = json.loads((proc / "build_stats.json").read_text(encoding="utf-8"))
    f = stats["funnel"]

    #create dataframe from funnel to show filtering stage metrics
    funnel_df = pd.DataFrame([
        {"Stage": "Raw Streamed Pool of Datasets", "Rows_Remaining": f["raw_streamed"], "Rows_Dropped": 0},
        {"Stage": "Length & Script Filter", "Rows_Remaining": f["passed_clean_filter"], "Rows_Dropped": f["raw_streamed"] - f["passed_clean_filter"]},
        {"Stage": "Unique Normalized EN", "Rows_Remaining": f["unique_clean_en"], "Rows_Dropped": f["passed_clean_filter"] - f["unique_clean_en"]},
        {"Stage": "Single-Candidate Match", "Rows_Remaining": f["matched_single_candidate_rows"], "Rows_Dropped": f["unique_clean_en"] - f["matched_single_candidate_rows"]},
        {"Stage": "~50/50 Sense Balancing", "Rows_Remaining": f["balanced_pair_rows"], "Rows_Dropped": f["matched_single_candidate_rows"] - f["balanced_pair_rows"]},
    ])

    #save metrics to csv and print
    funnel_df.to_csv(met_dir / "eda_cleaning_funnel.csv", index=False)
    print("\n--- Cleaning Funnel ---\n", funnel_df.to_markdown(index=False))


    splits = {
        "Train": load_jsonl(proc / "train.jsonl"),
        "Validation": load_jsonl(proc / "val.jsonl"),
        "Test-Seen": load_jsonl(proc / "test_seen.jsonl"),
        "Test-Unseen": load_jsonl(proc / "test_unseen.jsonl"),
    }

    #create dataframe of split name and #of rows 
    split_summary = pd.DataFrame([{"Split": k, "Rows": len(df)} for k, df in splits.items()])
    split_summary.to_csv(met_dir / "eda_split_summary.csv", index=False)

    #eda_class_balance.png (top 15 pairs by raw total)
    bal_rows = []
    for item in stats["pair_balance_stats"]:
        raw_tot = sum(item["raw_counts"].values())
        bal_tot = sum(item["balanced_counts"].values())
        bal_rows.append({"pair_id": item["pair_id"], "Raw": raw_tot, "Balanced": bal_tot})
    bal_df = pd.DataFrame(bal_rows).sort_values("Raw", ascending=False).head(15)
    bal_melt = bal_df.melt(id_vars="pair_id", value_vars=["Raw", "Balanced"], var_name="Stage", value_name="Sentences")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=bal_melt, y="pair_id", x="Sentences", hue="Stage", ax=ax)
    ax.set_title("Top 15 Lexical Pairs: Raw vs. Balanced Sentence Counts")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_class_balance.png", dpi=200)
    plt.close(fig)

    #eda_length_distributions.png
    len_dfs = []
    for name, df in splits.items():
        tmp = pd.DataFrame({
            "Split": name,
            "EN_Words": df["en"].str.split().str.len(),
            "JA_Chars": df["jp"].str.len(),
        })
        len_dfs.append(tmp)
    len_all = pd.concat(len_dfs, ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(data=len_all, x="EN_Words", hue="Split", element="step", stat="density", common_norm=False, ax=axes[0])
    axes[0].set_title("English Word Count Distribution")
    sns.histplot(data=len_all, x="JA_Chars", hue="Split", element="step", stat="density", common_norm=False, ax=axes[1])
    axes[1].set_title("Japanese Character Count Distribution")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_length_distributions.png", dpi=200)
    plt.close(fig)

    #eda_category_breakdown.png
    seen_df = pd.concat([splits["Train"], splits["Validation"], splits["Test-Seen"]], ignore_index=True)
    seen_df = seen_df[seen_df["pair_id"] != "ANCHOR"].assign(Group="Seen")
    unseen_df = splits["Test-Unseen"].assign(Group="Unseen")
    cat_df = pd.concat([seen_df, unseen_df], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    pair_counts = cat_df.groupby(["category", "Group"])["pair_id"].nunique().reset_index(name="Pairs")
    sent_counts = cat_df.groupby(["category", "Group"]).size().reset_index(name="Sentences")
    sns.barplot(data=pair_counts, x="category", y="Pairs", hue="Group", ax=axes[0])
    axes[0].set_title("Curated Pairs by Category (Seen vs. Unseen)")
    sns.barplot(data=sent_counts, x="category", y="Sentences", hue="Group", ax=axes[1])
    axes[1].set_title("Balanced Sentences by Category (Seen vs. Unseen)")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_category_breakdown.png", dpi=200)
    plt.close(fig)
    print("Saved 3 EDA figures to results/figures/")


if __name__ == "__main__":
    main()