"""Stream Tatoeba + JParaCrawl v3.0 pairs, filter/stratify lexical pairs and build anti-leakage train-test split"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from sudachipy import Dictionary, SplitMode
from tqdm import tqdm

EN_PHRASE_LOWER_BOUND = 8
EN_PHRASE_UPPER_BOUND = 45

JA_EN_RATIO_LOWER_BOUND = 0.2
JA_EN_RATIO_UPPER_BOUND = 2.5

#jpara crawl settings
JPARA_MAX_LINES = 2_000_000

#seed for rng in main
SEED=42

###overfitting/balancing variables###
#too little sentences fitting any given sense will lead the model to 
#shortcut to other senses of a given EN->JP translation of a given word
MIN_PER_SENSE = 15
#too many sentences fitting any given sense will lead the model to 
#short to use this sense more than other senses to translate EN->JP for given word
MAX_PER_SENSE = 80
#to prevent catastrophic forgetting/overfit, add non-one lemma sentences to LoRA data
REGULARIZATION_POOL_CAP = 15_000


TOKENIZER = Dictionary(dict="full").create()
#regex to capture Hiragana + Katakana (\u3040 to \u30FF) and Kanji (\u4e00 to \u9fff)
JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
#regex for whitespace capture 1+
WS_RE = re.compile(r"\s+")

def normalize_en(text: str) -> str:
    return WS_RE.sub(" ", text.strip().lower())

def jp_lemmas(text: str) -> set[str]:
    return {m.dictionary_form() for m in TOKENIZER.tokenize(text, SplitMode.C)}

def is_clean_pair(en: str, ja: str) -> bool:
    #filter empty en,ja, or non-recognized ja chars
    if not en or not ja or not JA_CHAR_RE.search(ja):
        return False

    en_words = len(en.split())

    #filter too long or too short en phrases
    if not (EN_PHRASE_LOWER_BOUND <= en_words <= EN_PHRASE_UPPER_BOUND):
        return False

    #filter pairs where ja-en length comparison is too extreme
    ratio = len(ja) / max(len(en), 1)
    return JA_EN_RATIO_LOWER_BOUND <= ratio <= JA_EN_RATIO_UPPER_BOUND

def iter_tatoeba(path: Path):
    if not path.exists():
        return
    #open file with error replacing on unreadable chars
    with path.open("r", encoding="utf-8", errors="replace") as f:
        #add line numbers with enumerate
        for idx, line in enumerate(f):
            #capture TSV data
            parts = line.rstrip("\r\n").split("\t")

            #capture the two most common tatoeba formats into en,ja
            if len(parts) == 3:
                en,ja = parts[0].strip(), parts[1].strip()
            elif len(parts) == 4:
                en,ja = parts[1].strip(), parts[3].strip()
            else:
                continue
            #output each item to caller with yield, generate UID in dimension 0000000
            yield f"tatoeba_{idx:07d}", en, ja, "tatoeba"

def iter_jparacrawl(jparacrawl_dir: Path, max_lines: int):
    en_path = jparacrawl_dir / "JParaCrawl.en-ja.en"
    ja_path = jparacrawl_dir / "JParaCrawl.en-ja.ja"
    if not en_path.exists() or not ja_path.exists():
        raise FileNotFoundError(
            f"JParaCrawl files not found at {en_path} and {ja_path}. "
            "Extract en-ja.txt.zip into data/raw/en-ja.txt/."
        )
    with (
        en_path.open("r", encoding="utf-8", errors="replace") as enf,
        ja_path.open("r", encoding="utf-8", errors="replace") as jaf,
    ):
        for idx, (en_line, ja_line) in enumerate(zip(enf, jaf)):
            #abide by max_lines specified in parameter
            if max_lines > 0 and idx >= max_lines:
                break
            en, ja = en_line.strip(), ja_line.strip()
            #output each pair to caller with yield, generate UID in dimension 00000000
            yield f"jparacrawl_{idx:08d}", en, ja, "jparacrawl"

def load_flores_devtest(flores_dir: Path) -> list[dict]:
    rows = []

    #get english and japanese devtest sections from flores200
    en_path = flores_dir / "devtest" / "eng_Latn.devtest"
    jp_path = flores_dir / "devtest" / "jpn_Jpan.devtest"

    if not en_path.exists() or not jp_path.exists():
        raise FileNotFoundError(
            f"FLORES-200 files not found at {en_path} and {jp_path}. "
            "Extract flores200_dataset.tar.gz into data/raw/."
        )
    #open both files and write en-jp + metadata into one row item (UID in format 0000)
    with en_path.open("r", encoding="utf-8") as enf, jp_path.open("r",encoding="utf-8") as jpf:
        for idx, (en, jp) in enumerate(zip(enf, jpf)):
            rows.append({
                "id": f"flores_{idx:04d}",
                "pair_id": "FLORES",
                "category": "GENERAL",
                "target_lemma": None,
                "distractor_lemmas": [],
                "en": en.strip(),
                "jp": jp.strip(),
                "source": "flores200",
            })

    return rows

def write_jsonl(path: Path, rows: list[dict]) -> None:
    #write folder structure determined by path
    path.parent.mkdir(parents=True,exist_ok=True)
    #write rows to file
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False) + "\n")

def main() -> None:
    parser = argparse.ArgumentParser(description="Build Balanced EN->JP lexical-pair dataset.")
    parser.add_argument("--pairs-json", type=Path, default=Path("data/lexicon/pairs.json"))
    parser.add_argument("--tatoeba-path", type=Path, default=Path("data/raw/tatoeba/jpn.txt"))
    parser.add_argument("--jparacrawl-dir", type=Path, default=Path("data/raw/en-ja.txt"))
    parser.add_argument("--flores-dir", type=Path, default=Path("data/raw/flores200_dataset"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--jparacrawl-max-lines", type=int, default=JPARA_MAX_LINES)
    parser.add_argument("--min-per-sense", type=int, default=MIN_PER_SENSE)
    parser.add_argument("--max-per-sense", type=int, default=MAX_PER_SENSE)
    parser.add_argument("--regularization-pool-cap", type=int, default=REGULARIZATION_POOL_CAP)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    #load pairs and dictionary of key:id value:pair
    pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    pair_by_id = {p["pair_id"]: p for p in pairs}
    #key:candidate (kanji associated with reading) values:pairs
    lemma_to_pairs: dict[str,list[dict]] = defaultdict(list)
    for p in pairs:
        for candidate in p["candidates"]:
            lemma_to_pairs[candidate].append(p)

    flores_rows = load_flores_devtest(args.flores_dir)
    flores_en = {normalize_en(r["en"]) for r in flores_rows}

    #count data filtering stats
    funnel = {
        "raw_streamed": 0,
        "passed_clean_filter": 0,
        "unique_clean_en": 0,
        "matched_single_candidate_rows": 0,
        "balanced_pair_rows":0,
    }

    seen_en: set[str] = set()
    #pair_id -> lemma -> list[row]
    raw_buckets: dict[str,dict[str,list[dict]]] = defaultdict(lambda: defaultdict(list))
    regularization_pool: list[dict] = []

    stream = list(iter_tatoeba(args.tatoeba_path))
    print(f"Loaded {len(stream):,} Tatoeba lines; streaming JParaCrawl (max {args.jparacrawl_max_lines:,})...")

    def process_record(rec_id: str, en: str, jp: str, source: str) -> None:
        funnel["raw_streamed"] += 1

        if not is_clean_pair(en,jp):
            return
        funnel["passed_clean_filter"] += 1

        en_norm = normalize_en(en)

        #skip duplicate and flores-included lines
        if en_norm in seen_en or en_norm in flores_en:
            return
        seen_en.add(en_norm)
        funnel["unique_clean_en"] += 1

        #split jp sentence into lemmas
        lemmas = jp_lemmas(jp)
        touched_pairs: dict[str,dict] = {}
        #if in pairs.json, add pairs associated with each lemma into touched_pairs[pair_id]
        for l in lemmas:
            for p in lemma_to_pairs.get(l, ()):
                touched_pairs[p["pair_id"]] = p


        matched_any = False
        for pid, p in touched_pairs.items():
            #hits = True when a given kanji word in candidates exists in sentence's lemmas
            hits = lemmas & set(p["candidates"])
            if len(hits) == 1:
                #get target lemma from first item in hits
                target = next(iter(hits))
                #mark all other "candidate" found lemmas other than 
                #the one matching current p as distractors
                distractors = [c for c in p["candidates"] if c != target]
                raw_buckets[pid][target].append({
                    "id": rec_id,
                    "pair_id": pid,
                    "category": p["category"],
                    "target_lemma": target,
                    "distractor_lemmas": distractors,
                    "en": en,
                    "jp": jp,
                    "source": source,
                })

                matched_any = True
                funnel["matched_single_candidate_rows"] += 1

        #find passages not single_candidate matched and fill regularization_pool to cap
        if not matched_any and len(regularization_pool) < args.regularization_pool_cap:
            regularization_pool.append({
                "id": rec_id,
                "pair_id": "ANCHOR",
                "category": "GENERAL",
                "target_lemma": None,
                "distractor_lemmas": [],
                "en": en,
                "jp": jp,
                "source": source,
            })

    #process records in Tatoeba dataset and add progress bar via tqdm
    for rec in tqdm(stream, desc="Tatoeba"):
        process_record(*rec)

    #process records in OPUS JParaCrawl dataset and add progress bar
    for rec in tqdm(
        iter_jparacrawl(args.jparacrawl_dir, args.jparacrawl_max_lines),
        desc="JParaCrawl",
        total=args.jparacrawl_max_lines if args.jparacrawl_max_lines > 0 else None,
    ):
        process_record(*rec)

    #balance senses per pair (2,3, or 4 candidates)
    balanced_by_pair: dict[str,dict[str,list[dict]]] = {}
    pair_balance_stats = []
    #records pairs dropped due to not having >2 senses reach min_per_sense
    dropped_pairs = []

    for p in pairs:
        pid = p["pair_id"]
        #get all sentence pairs that match pid from raw_buckets
        buckets = raw_buckets.get(pid,{})
        #keep bucket items that have more sentence pairs than min_per_sense
        viable = {c: rows for c, rows in buckets.items() if len(rows) >= args.min_per_sense}
        #count all sentences for a given lemma found in current pair p's candidates
        raw_counts = {c: len(buckets.get(c,[])) for c in p["candidates"]}

        #cannot have in LoRA dataset if there's only 1 lemma that fulfills min_per_sense
        #as it wouldn't be helpful to test disambiguation accuracy when translating
        if len(viable) < 2:
            dropped_pairs.append({
                "pair_id":pid,
                "category":p["category"],
                "raw_counts":raw_counts
            })
            continue

        #set cap for a specific candidate's sentence pair count as either max_per_sense
        #or min found from all candidates in the current pair p
        cap = min(
            min(len(rows) for rows in viable.values()),
            args.max_per_sense)

        bal_buckets: dict[str,list[dict]] = {}
        bal_counts = {}

        #fill after-balanced buckets and counts for each pair in viable
        for c, rows in viable.items():
            sampled = rows.copy()
            rng.shuffle(sampled)
            #keep cap amount of sampled sentence pairs per viable lemma
            sampled = sampled[:cap]
            
            bal_buckets[c] = sampled
            bal_counts[c] = len(sampled)
            funnel["balanced_pair_rows"] += len(sampled)

        balanced_by_pair[pid] = bal_buckets

        pair_balance_stats.append({
            "pair_id":pid,
            "category":p["category"],
            "raw_counts":raw_counts,
            "balanced_counts":bal_counts,
        })

    #stratified 80/20 pair-level split by categories A-D
    by_cat: dict[str,list[str]] = defaultdict(list)

    #collect all pids in balanced_by_pair into categories A-D into by_cat[category]
    for pid in balanced_by_pair:
        by_cat[pair_by_id[pid]["category"]].append(pid)

    seen_pids, unseen_pids = [],[]
    #add 20% of pids to unseen and 80% to seen
    for _, pids in sorted(by_cat.items()):
        pids_shuffled = pids.copy()
        rng.shuffle(pids_shuffled)
        n_unseen = max(1, round(0.20 * len(pids_shuffled)))
        unseen_pids.extend(pids_shuffled[:n_unseen])
        seen_pids.extend(pids_shuffled[n_unseen:])

    train_pair_rows, val_rows, test_seen_rows, test_unseen_rows = [],[],[],[]
    used_en: set[str] = set()

    #populate test_unseen_rows with 20% of selected balanced pairs with unseen_pids
    for pid in unseen_pids:
        for rows in balanced_by_pair[pid].values():
            for r in rows:
                en_norm = normalize_en(r["en"])
                if en_norm not in used_en:
                    used_en.add(en_norm)
                    test_unseen_rows.append(r)

    #populate train, val, and test_seen with 80% of selected balanced pairs
    # with seen_pids in 80/10/10 split
    for pid in seen_pids:
        for _, rows in balanced_by_pair[pid].items():
            rows_shuffled = rows.copy()
            rng.shuffle(rows_shuffled)
            n = len(rows_shuffled)
            n_val = max(1, round(0.10 * n))
            n_test = max(1, round(0.10 * n))

            #add first 10% of sentence pairs found in seen-marked balanced pairs
            #to validate set
            for r in rows_shuffled[:n_val]:
                en_norm = normalize_en(r["en"])
                if en_norm not in used_en:
                    used_en.add(en_norm)
                    val_rows.append(r)

            #second 10% of sentence pairs found in seen-marked balanced pairs
            #to test_seen set
            for r in rows_shuffled[n_val : n_val + n_test]:
                en_norm = normalize_en(r["en"])
                if en_norm not in used_en:
                    used_en.add(en_norm)
                    test_seen_rows.append(r)

            #last 80% of sentence pairs found in seen-marked balanced pairs
            #to train_pair set
            for r in rows_shuffled[n_val + n_test :]:
                en_norm = normalize_en(r["en"])
                if en_norm not in used_en:
                    used_en.add(en_norm)
                    train_pair_rows.append(r)

    #25% general anchoring mix in train.jsonl (add to train_pairs)
    n_anchors = round(0.25 * len(train_pair_rows))
    rng.shuffle(regularization_pool)
    selected_anchors = []
    for r in regularization_pool:
        if len(selected_anchors) >= n_anchors:
            break
        en_norm = normalize_en(r["en"])
        if en_norm not in used_en and en_norm not in flores_en:
            used_en.add(en_norm)
            selected_anchors.append(r)

    train_rows = train_pair_rows + selected_anchors
    rng.shuffle(train_rows)
    rng.shuffle(train_pair_rows)

    #write all splits of final filtered data rows to .jsonl
    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "train_no_anchor.jsonl", train_pair_rows)
    write_jsonl(args.out_dir / "val.jsonl", val_rows)
    write_jsonl(args.out_dir / "test_seen.jsonl", test_seen_rows)
    write_jsonl(args.out_dir / "test_unseen.jsonl", test_unseen_rows)
    write_jsonl(args.out_dir / "flores_devtest.jsonl", flores_rows)

    #collect stats accumulated while building final dataset
    stats = {
        "funnel": funnel,
        "viable_pairs": len(balanced_by_pair),
        "seen_pairs": len(seen_pids),
        "unseen_pairs": len(unseen_pids),
        "dropped_pairs_count": len(dropped_pairs),
        "dropped_pairs": dropped_pairs,
        "pair_balance_stats": pair_balance_stats,
        "splits": {
            "train": len(train_rows),
            "train_no_anchor": len(train_pair_rows),
            "train_anchors": len(selected_anchors),
            "val": len(val_rows),
            "test_seen": len(test_seen_rows),
            "test_unseen": len(test_unseen_rows),
            "flores_devtest": len(flores_rows),
        },
    }
    (args.out_dir / "build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Build complete! Split sizes:", stats["splits"])


if __name__ == "__main__":
    main()


    