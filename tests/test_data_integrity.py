"""Verify SudachiPy lemmatizations, zero cross-split leakage, and invariance of lemmas"""

import json
import sys
from pathlib import Path

#number of rows we found when running splits with SEED=42
FLORES_ROWS = 1012

MIN_ANCHORS = 0.15
MAX_ANCHORS = 0.25

#add grandparent folder to import lookup
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_dataset_and_eda import JA_CHAR_RE, jp_lemmas, normalize_en

#load jsonl files as a list of dictionaries
def load_jsonl(path: Path) -> list[dict]:
    with path.open("r",encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

#test lemmatizations
def test_sudachi_inflections() -> None:
    assert "暑い" in jp_lemmas("今日はとても暑かった")
    assert "熱い" in jp_lemmas("このお茶は熱すぎる。")
    assert "聴く" in jp_lemmas("音楽を聴いている。")
    assert "撮る" in jp_lemmas("昨日、友達と写真を撮った。")
    assert "開ける" in jp_lemmas("窓を開けられた。")
    assert "治す" in jp_lemmas("医者が病気を治しました。")
    assert JA_CHAR_RE.search("日本語テスト")
    assert not JA_CHAR_RE.search("English only")


def test_splits_and_leakage() -> None:
    proc = Path("data/processed")
    required = [
        "train.jsonl",
        "train_no_anchor.jsonl",
        "val.jsonl",
        "test_seen.jsonl",
        "test_unseen.jsonl",
        "flores_devtest.jsonl",
        "build_stats.json",
    ]
    #make sure theres no missing test/train datasets
    for name in required:
        assert (proc / name).exists(), f"missing {proc / name}"

    train = load_jsonl(proc / "train.jsonl")
    val = load_jsonl(proc / "val.jsonl")
    test_seen = load_jsonl(proc / "test_seen.jsonl")
    test_unseen = load_jsonl(proc / "test_unseen.jsonl")
    flores = load_jsonl(proc / "flores_devtest.jsonl")

    assert len(flores) == FLORES_ROWS, f"Expected {FLORES_ROWS} rows, got {len(flores)}"

    split_map = {
        "train": train,
        "val": val,
        "test_seen": test_seen,
        "test_unseen": test_unseen,
        "flores": flores,
    }
    #zero normalized_en overlap across any pair of splits
    #get all english sentences normalized
    en_sets = {k: {normalize_en(r["en"]) for r in rows} for k, rows in split_map.items()}
    names = list(en_sets.keys())
    #compare every sentence with every other sentence
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = en_sets[names[i]] & en_sets[names[j]]
            assert not overlap, f"EN overlap between {names[i]} and {names[j]}: {len(overlap)}"

    #zero pair_id overlap between train/test_seen and test_unseen
    train_pids = {r["pair_id"] for r in train if r["pair_id"] != "ANCHOR"}
    seen_pids = {r["pair_id"] for r in test_seen}
    unseen_pids = {r["pair_id"] for r in test_unseen}
    assert not (train_pids & unseen_pids), "pair_id leakage between train and test_unseen"
    assert not (seen_pids & unseen_pids), "pair_id leakage between test_seen and test_unseen"

    #single candidate lemma invariance on non-anchor rows
    for split_name, rows in [("train", train), ("val", val), ("test_seen", test_seen),("test_unseen", test_unseen)]:
        for r in rows:
            #skip anchors
            if r["pair_id"] == "ANCHOR":
                continue
            lems = jp_lemmas(r["jp"])
            #test if target_lemma exists in each jp sentence
            assert r["target_lemma"] in lems, f"{split_name} {r['id']}: target {r['target_lemma']} missing"
            assert not (set(r["distractor_lemmas"]) & lems), f"{split_name} {r['id']}: distractor present"

    #anchor ratio within acceptable limits in train.jsonl
    anchors = sum(1 for r in train if r["pair_id"] == "ANCHOR")
    ratio = anchors / max(len(train), 1)
    assert MIN_ANCHORS <= ratio <= MAX_ANCHORS, f"Unexpected anchor ratio: {ratio:.3f}"


if __name__ == "__main__":
    test_sudachi_inflections()
    test_splits_and_leakage()
    print("ALL INTEGRITY CHECKS PASSED")

    