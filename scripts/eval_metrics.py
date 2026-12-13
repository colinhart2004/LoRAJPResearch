"""Evaluate translations with SudachiPy 4-way disambiguation, chrF++, and SacreBLEU."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import sacrebleu
from sudachipy import Dictionary, SplitMode

TOKENIZER = Dictionary(dict="full").create()


def ja_lemmas(text: str) -> set[str]:
    return {m.dictionary_form() for m in TOKENIZER.tokenize(text, SplitMode.C)}


def classify_row(pred: str, target: str, distractors: list[str]) -> str:
    lems = ja_lemmas(pred)
    has_target = target in lems
    has_dist = bool(set(distractors) & lems)
    if has_target and not has_dist:
        return "Correct"
    if has_dist and not has_target:
        return "Distractor"
    if not has_target and not has_dist:
        return "Paraphrase"
    return "Both_or_Malformed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-file", type=Path, default=Path("results/predictions/zeroshot_test_seen.jsonl"))
    parser.add_argument("--out-prefix", type=Path, default=Path("results/metrics/zeroshot_test_seen"))
    args = parser.parse_args()

    #count, category counts, and error counts
    rows = [json.loads(l) for l in args.pred_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = Counter()
    cat_counts: dict[str, Counter] = defaultdict(Counter)
    errors = []

    for r in rows:
        if r.get("target_lemma") is None:
            continue
        label = classify_row(r["prediction"], r["target_lemma"], r["distractor_lemmas"])
        counts[label] += 1
        cat_counts[r["category"]][label] += 1
        if label in ("Distractor", "Paraphrase"):
            errors.append({
                "id": r["id"],
                "pair_id": r["pair_id"],
                "category": r["category"],
                "error_type": label,
                "target_lemma": r["target_lemma"],
                "distractor_lemmas": ",".join(r["distractor_lemmas"]),
                "en": r["en"],
                "jp_ref": r["jp"],
                "prediction": r["prediction"],
            })

    preds = [r["prediction"] for r in rows]
    refs = [[r["jp"] for r in rows]]
    chrf = sacrebleu.metrics.CHRF(word_order=2).corpus_score(preds, refs).score
    try:
        bleu = sacrebleu.metrics.BLEU(tokenize="ja-mecab").corpus_score(preds, refs).score
        bleu_tok = "ja-mecab"
    except Exception:
        bleu = sacrebleu.metrics.BLEU(tokenize="char").corpus_score(preds, refs).score
        bleu_tok = "char"

    total = sum(counts.values())
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)

    if total == 0:
        summary = {
            "n_rows": len(rows),
            "n_evaluated": 0,
            "chrf_pp": round(chrf, 2),
            f"bleu_{bleu_tok}": round(bleu, 2),
        }
    else:
        #percentage of correct over total, or correct over correct + distractor rows
        strict_acc = counts["Correct"] / max(total, 1)
        cond_denom = counts["Correct"] + counts["Distractor"]
        cond_acc = counts["Correct"] / max(cond_denom, 1)

        by_cat = {}
        for k, c in sorted(cat_counts.items()):
            c_tot = sum(c.values())
            c_cond = c["Correct"] + c["Distractor"]
            by_cat[k] = {
                **dict(c),
                "n": c_tot,
                "strict_accuracy": round(c["Correct"] / max(c_tot, 1), 4),
                "conditional_accuracy": round(c["Correct"] / max(c_cond, 1), 4),
            }
        summary = {
            "n_rows": len(rows),
            "n_evaluated": total,
            "counts": dict(counts),
            "strict_accuracy": round(strict_acc, 4),
            "conditional_accuracy": round(cond_acc, 4),
            "chrf_pp": round(chrf, 2),
            f"bleu_{bleu_tok}": round(bleu, 2),
            "by_category": by_cat,
        }
        pd.DataFrame(errors).to_csv(f"{args.out_prefix}_errors.csv", index=False, encoding="utf-8-sig")

    Path(f"{args.out_prefix}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
