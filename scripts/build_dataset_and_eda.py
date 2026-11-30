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
BICLEANER_MIN_DEFAULT = 0.70
JPARA_MAX_LINES = 2_000_000

#seed for rng in main
SEED=42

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

def iter_jparacrawl(path: Path, bicleaner_min: float, max_lines: int):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="replace") as f:
        #add line numbers with enumerate
        for idx, line in enumerate(f):
            #abide by max_lines specified in parameter
            if max_lines > 0 and idx >= max_lines:
                break
            #TSV capture
            parts = line.rstrip("\r\n").split("\t")
            #skip malformed lines
            if len(parts) < 5:
                continue
            try:
                score = float(parts[2])
            except ValueError:
                continue
            #skip scores that are lower than bicleaner_min
            if score < bicleaner_min:
                continue
            en,ja = parts[3].strip(), parts[4].strip()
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
    parser.add_argument("--jparacrawl-path", type=Path, default=Path("data/raw/en-ja/en-ja.bicleaner05.txt"))
    parser.add_argument("--flores-dir", type=Path, default=Path("data/raw/flores200_dataset"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--bicleaner-min", type=float, default=BICLEANER_MIN_DEFAULT)
    parser.add_argument("--jparacrawl-max-lines", type=int, default=JPARA_MAX_LINES)
    parser.add_argument("--min-per-sense", type=int, default=15)
    parser.add_argument("--max-per-sense", type=int, default=80)
    parser.add_argument("--anchor-pool-cap", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    rnd = random.Random(args.seed)
    #load pairs and dictionary of key:id value:pair
    pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    pairs_by_id = {p["pair_id"]: p for p in pairs}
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
    anchor_pool: list[dict] = []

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

        #find passages not single_candidate matched and fill anchor_pool to cap
        if not matched_any and len(anchor_pool) < args.anchor_pool_cap:
            anchor_pool.append({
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

    #process records in JParaCrawl's devtest dataset and add progress bar
    for rec in tqdm(
        iter_jparacrawl(args.jparacrawl_path, args.bicleaner_min, args.jparacrawl_max_lines),
        desc="JParaCrawl",
        total=args.jparacrawl_max_lines if args.jparacrawl_max_lines > 0 else None,
    ):
        process_record(*rec)

    