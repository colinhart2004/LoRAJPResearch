# COSC 461/561 Project 2: LoRA Fine-Tuning of Qwen 2.5 on Context-Dependent Japanese Lexical Pairs

Course project investigating whether LoRA fine-tuning of `Qwen2.5-3B-Instruct` improves disambiguation accuracy and semantic translation accuracy (EN→JA) on context-dependent Japanese lexical pairs.

**Key Takeaway:** LoRA fine-tuning of `Qwen/Qwen2.5-3B-Instruct` doubles in-distribution lexical disambiguation strict accuracy on seen pairs (**22.47% → 45.02–46.39%**, conditional accuracy **84.25% → 90.29–90.55%**) and boosts translation quality across every split (**+6.71 chrF++** on Test-Seen, **+6.10 chrF++** on Test-Unseen, and **+1.70 chrF++** on FLORES-200 without catastrophic forgetting). However, held-out unseen-pair disambiguation remains flat (**27.37% → 27.79%**), showing that lexical disambiguation gains are pair-specific while corpus-level translation style transfers broadly.

---

## 1. Project Goals, Taxonomy & Hypotheses

### Research Question
To what extent does LoRA fine-tuning of `Qwen2.5-3B-Instruct` on context-dependent Japanese lexical pairs improve EN→JA lexical disambiguation accuracy and overall semantic translation quality compared to zero-shot and 12-shot in-context learning (ICL) baselines?

### Lexical-Pair Taxonomy (100 Curated → 93 Viable)
Each lexical pair (or 3–4-way confusion set) in `data/lexicon/pairs.json` groups Japanese lemmas that require sentence-level context to disambiguate:

| Category | Description | Examples | Curated | Viable | Seen / Unseen |
| :--- | :--- | :--- | ---: | ---: | :---: |
| **A — *Dōkun-iji* (同訓異字)** | Same native Japanese reading, different kanji nuance | `暑い`/`熱い`, `会う`/`合う`, `聞く`/`聴く`/`効く`, `見る`/`観る`/`診る` | 25 | 24 | 19 / 5 |
| **B — *Dōon-igigo* (同音異義語)** | Sino-Japanese homophones | `保証`/`保障`/`補償`, `製作`/`制作`, `回答`/`解答`, `最後`/`最期` | 25 | 19 | 15 / 4 |
| **C — Semantic-Split EN→JA** | Distinct Japanese readings sharing an English gloss | *cold* → `寒い`/`冷たい`, *wear* → `着る`/`履く`/`被る`, *know* → `知る`/`分かる` | 25 | 25 | 20 / 5 |
| **D — Transitivity & Register** | Transitive/intransitive pairs and politeness/register verbs | `決める`/`決まる`, `言う`/`申す`/`仰る`, `食べる`/`頂く`/`召し上がる` | 25 | 25 | 20 / 5 |
| **Total** | | | **100** | **93** | **74 / 19** |

### Testable Hypotheses
- **$H_1$ (In-Distribution Disambiguation):** LoRA fine-tuning increases disambiguation accuracy on unseen sentences containing trained lexical pairs (`test_seen`) over the zero-shot baseline.
- **$H_2$ (Semantic Fidelity):** Disambiguation gains preserve or improve full-sentence EN→JA translation quality (`chrF++`, character-level `SacreBLEU`).
- **$H_3$ (Out-of-Distribution Generalization):** Evaluate whether LoRA transfers lexical disambiguation to completely held-out unseen pairs (`test_unseen`), distinguishing general context sensitivity from pair-specific memorization.
- **$H_4$ (Catastrophic Forgetting Control):** Test whether a 20% general-domain EN→JA anchor mix prevents translation quality degradation on `FLORES-200` compared to training without anchors.

### Evaluation Metrics (`scripts/eval_metrics.py` & `scripts/compare_models.py`)
- **4-Way SudachiPy Disambiguation (`sudachidict_full`, `SplitMode.C`):** Each generated Japanese sentence is lemmatized and classified into:
  - `Correct`: target lemma present, all distractor lemmas absent
  - `Distractor`: ≥1 distractor lemma present, target lemma absent
  - `Paraphrase`: neither target nor distractor lemma present
  - `Both_or_Malformed`: both target and distractor lemmas present
- **Strict Accuracy:** $\text{Correct} / \text{Total}$
- **Conditional Accuracy:** $\text{Correct} / (\text{Correct} + \text{Distractor})$ (accuracy given the model produced one of the candidate lemmas)
- **Semantic Quality:** Corpus `chrF++` (`word_order=2`) and character-level `SacreBLEU` (`bleu_char`).
- **Statistical Testing:** Paired McNemar's test on strict disambiguation outcomes + 1,000-sample paired bootstrap 95% confidence intervals on corpus `chrF++` differences.

---

## 2. Dataset Construction & EDA Findings

### Cleaning & Filtering Funnel (`results/metrics/eda_cleaning_funnel.csv`)

| Stage | Rows Remaining | Rows Dropped | Filter / Rule |
| :--- | ---: | ---: | :--- |
| Raw Streamed Pool of Datasets | 2,117,022 | 0 | Tatoeba (`jpn.txt`) + first 2,000,000 lines of JParaCrawl v3.0 |
| Length & Script Filter | 1,776,755 | 340,267 | 8–45 EN words, JA Kana/Kanji present, JA/EN char ratio 0.2–2.5 |
| Unique Normalized EN | 1,557,676 | 219,079 | Lowercased/whitespace-normalized dedup; excludes FLORES-200 overlap |
| Single-Candidate Match | 528,852 | 1,028,824 | SudachiPy lemmatization matches exactly 1 candidate lemma in a pair |
| ~50/50 Sense Balancing | 13,866 | 514,986 | Require ≥2 senses with ≥15 rows (`MIN_PER_SENSE=15`), equalized & capped at `MAX_PER_SENSE=80` |

### Key EDA Findings
1. **Severe Raw Class Imbalance:** Across the 93 viable pairs, raw frequency skew between majority and minority senses has a median ratio of **6.9:1**, reaching extreme ratios such as **914:1** (`言う` 19,195 vs. `仰る` 21 in `D_22_say_register`), **883:1** (`見る` 30,014 vs. `診る` 34 in `A_24_miru`), **270:1** (`最後` 8,379 vs. `最期` 31 in `B_08_saigo`), and **229:1** (`使う` 29,813 vs. `操る` 130 in `C_15_handle`). Equalizing each pair's senses to `min(minority_count, 80)` eliminates majority-sense shortcutting.
2. **Pair Viability & Attrition:** 7 of 100 curated pairs were dropped because fewer than 2 senses reached the 15-sentence minimum — 6 in Category B (`B_06_kyousou`, `B_09_saishou`, `B_14_shinkou`, `B_15_shindou`, `B_17_taisei`, `B_20_hanmen`) and 1 in Category A (`A_16_sawaru`), showing that rare Sino-Japanese homophones are sparsely attested in web parallel text.
3. **Anti-Leakage Stratified Splits & Length Distributions:** Stratified 80/20 pair split yields **74 seen pairs** (split 80/10/10 at the sentence level into Train/Val/Test-Seen) and **19 held-out unseen pairs** (Test-Unseen), with cross-pair English deduplication yielding 13,790 unique lexical-pair rows across splits. Adding 2,188 non-matching general-domain anchor rows (20.0% of `train.jsonl`) produces the full training set:

| Split | Rows | Pairs | Category Counts | Sources (JParaCrawl / Tatoeba / FLORES) | Mean EN Words | Mean JA Chars |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| `train.jsonl` | 10,938 | 74 | A: 2,065, B: 1,229, C: 2,838, D: 2,618, GENERAL: 2,188 | 8,559 / 2,379 / 0 | 20.0 | 52.4 |
| `train_no_anchor.jsonl` | 8,750 | 74 | A: 2,065, B: 1,229, C: 2,838, D: 2,618 | 8,559 / 191 / 0 | 22.7 | 60.9 |
| `val.jsonl` | 1,091 | 74 | A: 257, B: 157, C: 353, D: 324 | 1,063 / 28 / 0 | 22.3 | 59.4 |
| `test_seen.jsonl` | 1,095 | 74 | A: 256, B: 158, C: 354, D: 327 | 1,070 / 25 / 0 | 22.9 | 61.7 |
| `test_unseen.jsonl` | 2,854 | 19 | A: 880, B: 410, C: 764, D: 800 | 2,780 / 74 / 0 | 22.7 | 61.1 |
| `flores_devtest.jsonl` | 1,012 | — | GENERAL: 1,012 | 0 / 0 / 1,012 | 21.6 | 56.3 |

4. **Programmatic Verification (`tests/test_data_integrity.py`):** Verified zero normalized EN overlap across all splits, zero `pair_id` overlap between seen and unseen splits, single-candidate lemma invariance on all non-anchor rows, and valid anchor ratio (15–25%).

![Top 15 Lexical Pairs: Raw vs. Balanced Sentence Counts](results/figures/eda_class_balance.png)
![English Word Count and Japanese Character Count Distributions](results/figures/eda_length_distributions.png)
![Curated Pairs and Balanced Sentences by Category (Seen vs. Unseen)](results/figures/eda_category_breakdown.png)

---

## 3. Experimental Setup & Training Summary

All 5 conditions were evaluated across all 3 full test splits (15 total runs) using `Qwen/Qwen2.5-3B-Instruct` FP16 (`sdpa`) on an AMD Radeon RX 6900 XT (16 GB VRAM, Windows 11 Native ROCm) with deterministic greedy decoding (`do_sample=False`, `max_new_tokens=128`) and fixed system prompt (`"Translate the English sentence into natural Japanese. Output only the translation."`):

1. `zeroshot`: Base `Qwen2.5-3B-Instruct` FP16.
2. `fewshot`: 12-Shot curated ICL (`data/lexicon/few_shot_examples.json`, 3 examples per category A–D drawn from `train_no_anchor.jsonl`).
3. `lora_r16_anchor` (**Main LoRA**): `train.jsonl` (10,938 rows, 20% anchors), $r=16, \alpha=32$.
4. `lora_r16_no_anchor` (**Ablation 1 — Anchor Mix**): `train_no_anchor.jsonl` (8,750 rows, 0% anchors), $r=16, \alpha=32$.
5. `lora_r8_anchor` (**Ablation 2 — LoRA Rank**): `train.jsonl` (10,938 rows, 20% anchors), $r=8, \alpha=16$.

Shared LoRA hyperparameters (`scripts/train_lora.py`): all 7 linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), completion-only cross-entropy loss masking (prompt masked with `-100`), `lora_dropout=0.05`, 2 epochs, effective batch size 16 (`2 × 8`), cosine LR `1e-4` with 5% warmup, gradient checkpointing, seed 42, best checkpoint selected by `val.jsonl` eval loss.

| Run | Rank / α | Trainable Params | Train Rows | Train Loss | Best Val Loss | Peak VRAM | Runtime |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lora_r16_anchor` | r=16 / α=32 | 29.93M (0.96%) | 10,938 | 1.4345 | 1.4841 | 7.84 GB | 2h 09m (7,751 s) |
| `lora_r16_no_anchor` | r=16 / α=32 | 29.93M (0.96%) | 8,750 | 1.4850 | 1.4828 | 7.84 GB | 1h 50m (6,611 s) |
| `lora_r8_anchor` | r=8 / α=16 | 14.97M (0.48%) | 10,938 | 1.4707 | 1.4934 | 7.61 GB | 2h 07m (7,615 s) |

---

## 4. Master Comparisons & Key Findings

### Master Comparison Across All Splits (`results/metrics/master_comparison.md`)

*(Note: `Both_or_Malformed` counts remain minimal at 2–10 rows per split.)*

#### Test-Seen (`n = 1,095`)
| Model | Strict Acc | Cond Acc | chrF++ | BLEU (char) | Correct | Distractor | Paraphrase |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot | 0.2247 | 0.8425 | 17.30 | 25.65 | 246 | 46 | 801 |
| 12-Shot ICL | 0.2137 | 0.8509 | 17.95 | 25.99 | 234 | 41 | 818 |
| LoRA r=16 (Anchor) | 0.4502 | 0.9029 | 24.00 | 32.99 | 493 | 53 | 542 |
| **LoRA r=16 (No Anchor)** | **0.4639** | **0.9055** | **24.58** | **33.75** | **508** | 53 | **531** |
| LoRA r=8 (Anchor) | 0.4338 | 0.9013 | 23.40 | 32.64 | 475 | 52 | 561 |

#### Test-Unseen (`n = 2,854`)
| Model | Strict Acc | Cond Acc | chrF++ | BLEU (char) | Correct | Distractor | Paraphrase |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot | 0.2737 | 0.8905 | 17.96 | 26.52 | 781 | 96 | 1,967 |
| 12-Shot ICL | 0.2670 | 0.8923 | 18.83 | 27.35 | 762 | 92 | 1,992 |
| LoRA r=16 (Anchor) | **0.2779** | **0.8930** | 24.07 | 33.42 | **793** | 95 | 1,962 |
| LoRA r=16 (No Anchor) | 0.2705 | 0.8915 | **24.25** | **33.63** | 772 | 94 | 1,986 |
| LoRA r=8 (Anchor) | **0.2779** | 0.8900 | 23.83 | 33.17 | **793** | 98 | 1,961 |

#### FLORES-200 (`n = 1,012`, General-Domain Forgetting Control)
| Model | chrF++ | BLEU (char) |
| :--- | ---: | ---: |
| Zero-Shot | 23.14 | 33.85 |
| 12-Shot ICL | 23.48 | 33.61 |
| **LoRA r=16 (Anchor)** | **24.92** | **35.42** |
| LoRA r=16 (No Anchor) | 24.73 | 35.34 |
| LoRA r=8 (Anchor) | 24.58 | 34.83 |

### Statistical Significance (`results/metrics/stat_tests.json`)

| Comparison (Candidate vs. Baseline) | Split | chrF++ Mean Diff [95% CI] | McNemar `b_only` / `c_only` | McNemar `p`-value |
| :--- | :--- | :---: | :---: | :---: |
| 12-Shot ICL vs. Zero-Shot | `test_seen` | +0.64 [+0.17, +1.10] | 64 / 52 | 0.3071 |
| LoRA r=16 (Anchor) vs. Zero-Shot | `test_seen` | **+6.71 [+5.80, +7.65]** | 52 / 299 | **0.0000** |
| LoRA r=16 (Anchor) vs. LoRA r=16 (No Anchor) | `test_seen` | -0.58 [-1.15, -0.08] | 65 / 50 | 0.1917 |
| LoRA r=16 (Anchor) vs. LoRA r=8 (Anchor) | `test_seen` | **+0.59 [+0.03, +1.26]** | 25 / 43 | **0.0393** |
| 12-Shot ICL vs. Zero-Shot | `test_unseen` | +0.86 [+0.55, +1.20] | 182 / 163 | 0.3325 |
| LoRA r=16 (Anchor) vs. Zero-Shot | `test_unseen` | **+6.10 [+5.57, +6.67]** | 271 / 283 | 0.6403 |
| LoRA r=16 (Anchor) vs. LoRA r=16 (No Anchor) | `test_unseen` | -0.19 [-0.50, +0.12] | 121 / 142 | 0.2175 |
| LoRA r=16 (Anchor) vs. LoRA r=8 (Anchor) | `test_unseen` | **+0.24 [+0.01, +0.47]** | 78 / 78 | 0.9362 |
| 12-Shot ICL vs. Zero-Shot | `flores` | +0.30 [-1.15, +2.03] | — | — |
| LoRA r=16 (Anchor) vs. Zero-Shot | `flores` | **+1.70 [+0.41, +3.44]** | — | — |
| LoRA r=16 (Anchor) vs. LoRA r=16 (No Anchor) | `flores` | +0.17 [-0.24, +0.60] | — | — |
| LoRA r=16 (Anchor) vs. LoRA r=8 (Anchor) | `flores` | **+0.33 [+0.02, +0.64]** | — | — |

### Per-Category Disambiguation Breakdown (Strict / Conditional Accuracy)

| Split | Model | Cat A (*Dōkun-iji*) | Cat B (*Dōon-igigo*) | Cat C (Semantic-Split) | Cat D (Transitivity/Reg.) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `test_seen` | Zero-Shot | 0.2148 / 0.8730 | 0.2595 / 0.8913 | 0.2599 / 0.8519 | 0.1774 / 0.7733 |
| `test_seen` | 12-Shot ICL | 0.2344 / 0.8696 | 0.2595 / 0.9111 | 0.2203 / 0.8298 | 0.1682 / 0.8209 |
| `test_seen` | LoRA r=16 (Anchor) | 0.4805 / 0.9248 | 0.4430 / 0.9333 | 0.4492 / 0.8736 | 0.4312 / 0.9038 |
| `test_seen` | LoRA r=16 (No Anchor) | **0.4922** / 0.9065 | **0.4747** / **0.9615** | **0.4576** / **0.8804** | **0.4434** / **0.9062** |
| `test_seen` | LoRA r=8 (Anchor) | 0.4570 / **0.9286** | 0.4557 / 0.9351 | 0.4153 / 0.8698 | 0.4251 / 0.8968 |
| `test_unseen` | Zero-Shot | 0.3420 / 0.8932 | 0.2683 / 0.9402 | 0.2029 / 0.9337 | 0.2687 / 0.8366 |
| `test_unseen` | 12-Shot ICL | 0.3102 / 0.8806 | **0.2805** / 0.9274 | 0.1963 / 0.9317 | **0.2800** / **0.8649** |
| `test_unseen` | LoRA r=16 (Anchor) | 0.3455 / **0.9212** | 0.2756 / **0.9741** | **0.2212** / 0.9441 | 0.2587 / 0.7871 |
| `test_unseen` | LoRA r=16 (No Anchor) | 0.3375 / 0.9000 | 0.2683 / 0.9735 | 0.2186 / 0.9489 | 0.2475 / 0.8016 |
| `test_unseen` | LoRA r=8 (Anchor) | **0.3614** / 0.9191 | 0.2659 / 0.9397 | 0.2147 / **0.9535** | 0.2525 / 0.7860 |

### What the Master Comparisons Revealed
1. **$H_1$ Supported — LoRA doubles in-distribution disambiguation accuracy; 12-shot ICL fails to help:** On `test_seen`, `LoRA r=16 (Anchor)` jumps from **22.47% → 45.02%** strict accuracy (+22.55 pp; McNemar $p < 10^{-6}$, 299 wins vs. 52 losses) and **84.25% → 90.29%** conditional accuracy. `LoRA r=16 (No Anchor)` reaches **46.39%** strict / **90.55%** conditional. Crucially, the error breakdown shows the gain comes overwhelmingly from cutting `Paraphrase` outputs (**801 → 531–561**, ~32% reduction) while `Distractor` counts remain nearly flat (46–53) — meaning the base model rarely picks the *wrong* member of a pair when it attempts one, but LoRA teaches it to emit the context-appropriate target lemma instead of paraphrasing around it. Meanwhile, `12-Shot ICL` slightly decreases strict accuracy (**21.37%**, McNemar $p = 0.307$, n.s.).
2. **$H_2$ Supported — Large, consistent translation quality improvements:** `LoRA r=16 (Anchor)` improves `chrF++` by **+6.71** (`[+5.80, +7.65]`) and `BLEU` by **+7.34** on `test_seen`, and by **+6.10 chrF++** (`[+5.57, +6.67]`) and **+6.90 BLEU** on `test_unseen`.
3. **$H_3$ Not Supported for Lexical Selection — Pair-specific memorization vs. general style transfer:** On `test_unseen` (19 held-out pairs), strict accuracy is statistically unchanged (**27.37%** Zero-Shot vs. **27.79%** LoRA r=16 Anchor; McNemar $p = 0.640$, n.s.) and conditional accuracy stays flat (~89.0–89.3%), even while `chrF++` still rises **+6.10**. This isolates two distinct effects of LoRA: (a) **pair-specific lexical alignment** (explaining the +22.5 pp seen-pair strict gain) and (b) **general EN→JA corpus/style adaptation** (explaining the +6.1 chrF++ unseen-pair gain and +1.7 chrF++ FLORES gain).
4. **$H_4$ Nuanced — No catastrophic forgetting even without anchors:** Every LoRA variant beats Zero-Shot on out-of-domain **FLORES-200** (`LoRA r=16 Anchor`: **24.92 chrF++ / 35.42 BLEU**, +1.70 chrF++ over Zero-Shot, 95% CI `[+0.41, +3.44]`). Removing the 20% anchor mix (`LoRA r=16 No Anchor`) causes no statistically significant forgetting on FLORES (24.73 vs. 24.92; diff +0.17, 95% CI `[-0.24, +0.60]`) and slightly improves `test_seen` (`chrF++` 24.58 vs. 24.00, diff -0.58 `[-1.15, -0.08]`; strict acc 46.39% vs. 45.02%, McNemar $p = 0.192$, n.s.). Anchors give a slight (non-significant) tilt toward out-of-distribution robustness (+0.19 chrF++ on FLORES, +0.74 pp strict acc on `test_unseen`), whereas omitting anchors concentrates slightly more capacity on seen lexical pairs.
5. **Rank Ablation ($r=16$ vs. $r=8$):** $r=8$ (half the trainable parameters, 14.97M) captures over 92% of $r=16$'s seen-pair disambiguation gain (43.38% vs. 45.02%), but $r=16$ holds a statistically significant edge on `test_seen` strict accuracy (+1.64 pp, McNemar $p = 0.039$) and on `chrF++` across all three splits (`test_seen` +0.59, `test_unseen` +0.24, `flores` +0.33; all 95% CIs strictly positive) for just +0.23 GB peak VRAM.
6. **Category Insights (A–D):** On `test_seen`, LoRA delivers strong gains across all four categories, led by **Category D (Transitivity & Register)** — the weakest category zero-shot (**17.74% → 43.12%** strict, **77.33% → 90.38%** conditional for `r=16 Anchor`) — while **Category A (*Dōkun-iji*)** achieves the highest absolute strict accuracy (**48.05%** Anchor / **49.22%** No Anchor). On `test_unseen`, Category D exhibits the lowest conditional accuracy (~78.6–80.2% vs. 83.7% Zero-Shot), whereas Categories B and C reach **94–97%** conditional accuracy whenever a candidate lemma is produced.

![Disambiguation Accuracy Across Models and Splits](results/figures/fig_disambiguation_comparison.png)
![Per-Category Strict Disambiguation Accuracy](results/figures/fig_category_accuracy.png)
![Disambiguation vs. General Translation Quality Trade-off](results/figures/fig_forgetting_tradeoff.png)
![Test-Seen Outcome Breakdown](results/figures/fig_error_breakdown.png)

---

## 5. Prerequisites, Setup & Reproducing the Pipeline

### Prerequisites (Windows 11 Native ROCm)
- **OS:** Windows 11 (64-bit)
- **GPU & Driver:** AMD Radeon RDNA 2 GPU (`gfx103X-dgpu`, e.g., RX 6900 XT) with the latest **AMD Software: Adrenalin Edition** Windows driver
- **Python:** Python 3.12 (64-bit, with *"Add Python to PATH"* enabled)
- **Tools:** Git for Windows

---

### Setup & Installing Dependencies (PowerShell)

Clone the repository, move into the project root, create a Python 3.12 virtual environment, and install `requirements.txt`:

```powershell
git clone https://github.com/colinhart2004/LoRAJPResearch.git
cd <project-root>

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If script execution is blocked:
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install --upgrade pip wheel
pip install -r requirements.txt
```

---

### Verify Installation

Run the verification script to confirm PyTorch ROCm GPU support, FP16 matrix multiplication, SudachiPy (`sudachidict_full`), and all core package imports:

```powershell
python scripts/verify_install.py
```

#### Troubleshooting
- **CPU-only `torch` installed:** If `torch.__version__` does not show a ROCm build, reinstall `torch` directly from AMD's index:
  ```powershell
  pip install --force-reinstall --no-deps -i https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/ torch torchvision torchaudio --pre
  ```
- **NumPy 2.x conflicts:** If ROCm wheels fail with NumPy 2.x errors, run:
  ```powershell
  pip install "numpy<2.0"
  ```

---

### Raw Data & Pipeline Scripts
1. **Download Raw Corpora & JMdict:** Follow [RAW_CORPUS.md](RAW_CORPUS.md) to download and unpack JMdict, Tatoeba, JParaCrawl v3.0, and FLORES-200 into `data/raw/`.
2. **Build Dataset & Verify Integrity:**
   - `scripts/mine_lexicon.py` — mines JMdict candidates into `data/lexicon/candidates.json`
   - `scripts/build_dataset_and_eda.py` — streams, filters, balances, and splits into `data/processed/`
   - `tests/test_data_integrity.py` — verifies SudachiPy lemmatization, zero cross-split leakage, and anchor ratios
   - `scripts/run_eda.py` — generates `results/metrics/eda_*.csv` and the 3 EDA figures in `results/figures/`
3. **Train, Infer & Evaluate:**
   - `scripts/train_lora.py` — fine-tunes `Qwen2.5-3B-Instruct` with LoRA and saves adapters + `*_train_metrics.json`
   - `scripts/generate_translations.py` — runs deterministic batched EN→JA inference (`zeroshot`, `fewshot`, or LoRA)
   - `scripts/eval_metrics.py` — computes SudachiPy 4-way disambiguation, `chrF++`, and `SacreBLEU`
   - `scripts/compare_models.py` — aggregates `master_comparison.md`/`.csv`, `stat_tests.json`, the 4 comparison figures, and `manual_audit_sample.csv`
