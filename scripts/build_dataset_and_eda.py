"""Stream Tatoeba + JParaCrawl v3.0 pairs, filter/stratify lexical pairs and build anti-leakage train-test split"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from sudachi import Dictionary, SplitMode
from tqdm import tqdm

EN_PHRASE_LOWER_BOUND = 8
EN_PHRASE_UPPER_BOUND = 45
JA_EN_RATIO_LOWER_BOUND = 0.2
JA_EN_RATIO_UPPER_BOUND = 2.5

TOKENIZER = Dictionary(dict="full").create()
#regex to capture Hiragana + Katakana (\u3040 to \u30FF) and Kanji (\u4e00 to \u9fff)
JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
#regex for whitespace capture 1+
WS_RE = re.compile(r"\s+")

def normalize_en(text: str) -> str:
    return WS_RE.sub(" ", text.strip().lower())

def ja_lemmas(text: str) -> set[str]:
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
            #read max_lines specified in paramter
            if max_lines > 0 and idx >= max_lines:
                break
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 5:
                continue
            try:
                score = float(parts[2])
            except ValueError:
                continue
            en,ja = parts[3].strip(), parts[4].strip()
            yield f"jparacrawl_{idx:08d}", en, ja, "jparacrawl"

def load_flores_devtest(flores_dir: Path, use_hf: bool) -> list[dict]:
    rows = []
    if use_hf:
        from datasets import load_dataset