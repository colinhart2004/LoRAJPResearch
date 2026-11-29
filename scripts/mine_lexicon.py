"""jsonify a dictionary of key=vocab readings values=lemma (1st dictionary kanji reading) pairs & prefilter JMdict entries by common priority tags"""

import json
from collections import defaultdict
from lxml import etree

# tags separate from frequency-order, shows common words
PRIORITY_TAGS = {"news1", "ichi1", "spec1"}

def mine_jmdict(xml_path: str, output_path: str):
    gloss_to_lemmas = defaultdict(set)
    reading_to_lemmas = defaultdict(set)

    #look through JMdict_e entries and filter common high context vocab pairs
    for _, elem in etree.iterparse(xml_path, events=("end",), tag="entry"):
        kanji_elem = [k.text for k in elem.findall("k_ele/keb") if k.text]
        reading_elem = [r.text for r in elem.findall("r_ele/reb") if r.text]
        prio_tag = {p.text for p in elem.findall(".//ke_pri") + elem.findall(".//re_pri") if p.text}

        #elems must contain tags from PRIORITY TAGS and have kanji readings, not just kana
        if not (prio_tag & PRIORITY_TAGS) or not kanji_elem:
            elem.clear()
            continue

        #base dictionary form == lemma
        lemma = kanji_elem[0]

        #store all lemmas for a given reading r in [r]
        for r in reading_elem:
            reading_to_lemmas[r].add(lemma)
        #store all lemmas for a given english glossary meaning g in [g]
        for g in elem.findall("sense/gloss"):
            if g.text:
                gloss_to_lemmas[g.text.strip().lower()].add(lemma)

        elem.clear()

    #thresholds for shortlist
    gloss_thresh = 2
    reading_thresh = 2

    #add high context candidates on two criterion:
    #1. en definition has >= gloss_thresh # of jp lemmas that translate
    #2. jp reading has >= reading_thresh # of jp lemmas
    candidates = {
        "by_gloss": {g: sorted(w) for g,w in gloss_to_lemmas.items() if len(w) >= gloss_thresh},
        "by_reading": {r: sorted(w) for r,w in reading_to_lemmas.items() if len(w) >= reading_thresh},
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(candidates, file, ensure_ascii=False, indent=2)
        

if __name__ == "__main__":
    mine_jmdict("data/raw/JMdict_e.xml", "data/lexicon/candidates.json")
    print("Saved candidates to data/lexicon/candidates.json")