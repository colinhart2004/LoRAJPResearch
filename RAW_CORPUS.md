# Raw Corpus & Lexicon Download Guide

For the project overview, environment setup, EDA findings, and experimental results, see [README.md](README.md).

---

## Downloading JMdict (`data/raw/JMdict_e.xml`)

1. Visit the official EDRDG JMdict page: https://www.edrdg.org/jmdict/j_jmdict.html
2. Under the **Downloading** section, download **`JMdict_e.gz`** (the English-only JMdict archive).
3. Create `data/raw/` (if it does not exist) and move `JMdict_e.gz` into `data/raw/`.
4. Decompress `data/raw/JMdict_e.gz` to `data/raw/JMdict_e.xml` (note that standard archive tools extract `JMdict_e` without an extension, whereas `scripts/mine_lexicon.py` expects `data/raw/JMdict_e.xml`):
   ```powershell
   New-Item -ItemType Directory -Force -Path data\raw | Out-Null
   python -c "import gzip, shutil; shutil.copyfileobj(gzip.open('data/raw/JMdict_e.gz', 'rb'), open('data/raw/JMdict_e.xml', 'wb'))"
   ```
5. Run the lexicon miner to generate `data/lexicon/candidates.json`:
   ```powershell
   python scripts/mine_lexicon.py
   ```

---

## Download Raw Corpus

All raw corpora live under `data/raw/`. Ensure the directory exists first.

### 1. Tatoeba (EN–JA)

- **Primary:**
  1. Download `jpn-eng.zip` from https://www.manythings.org/anki/jpn-eng.zip (use a web browser, or PowerShell with a browser `User-Agent`, since ManyThings blocks default script user agents) and save it to `data/raw/jpn-eng.zip`.
  2. Unpack into `data/raw/tatoeba/`:
     ```powershell
     Expand-Archive -Path "data\raw\jpn-eng.zip" -DestinationPath "data\raw\tatoeba" -Force
     ```
  3. Produces `data/raw/tatoeba/jpn.txt` (UTF-8 TSV, 3 columns: `English`, `Japanese`, `Attribution`).

- **Alternative:**
  1. Visit https://tatoeba.org/en/downloads → **Custom exports** → **Sentence pairs** (`eng` → `jpn`).
  2. Download (and unpack if archived) and save the TSV to `data/raw/tatoeba/tatoeba_eng_jpn.tsv` (UTF-8 TSV, 4 columns: `en_id`, `English`, `ja_id`, `Japanese`).
  3. When building the dataset with `scripts/build_dataset_and_eda.py`, pass `--tatoeba-path data/raw/tatoeba/tatoeba_eng_jpn.tsv` (both 3-column and 4-column TSV formats are supported).

### 2. JParaCrawl v3.0 (EN–JA)

- **Variant to download:** **JParaCrawl v3.0 — English–Japanese (`en-ja`, Moses format: `en-ja.txt.zip`)** from OPUS.
- **Download & Unpack:**
  1. Visit https://opus.nlpl.eu/datasets/JParaCrawl, choose **v3.0** (`en`–`ja`), and download the **Moses** archive (**`en-ja.txt.zip`**) into `data/raw/en-ja.txt.zip`.
  2. Unpack into `data/raw/en-ja.txt/`:
     ```powershell
     Expand-Archive -Path "data\raw\en-ja.txt.zip" -DestinationPath "data\raw\en-ja.txt" -Force
     ```
     *(Or extract `data\raw\en-ja.txt.zip` into `data\raw\en-ja.txt\` with an archive tool such as 7-Zip.)*
  3. Produces `data/raw/en-ja.txt/JParaCrawl.en-ja.en` and `data/raw/en-ja.txt/JParaCrawl.en-ja.ja` (line-aligned UTF-8 plain text, one sentence per line).

### 3. FLORES-200 (`devtest`, 1012 EN–JA rows)

- **Primary:**
  1. Download and unpack `flores200_dataset.tar.gz` into `data/raw/`:
     ```powershell
     Invoke-WebRequest -Uri "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz" -OutFile "data\raw\flores200_dataset.tar.gz"
     tar -xzf "data\raw\flores200_dataset.tar.gz" -C "data\raw"
     ```
  2. Produces `data/raw/flores200_dataset/devtest/eng_Latn.devtest` and `data/raw/flores200_dataset/devtest/jpn_Jpan.devtest` (1,012 aligned UTF-8 lines each).

- **Alternative (`openlanguagedata/flores_plus`):**
  - Accept the dataset terms on Hugging Face, run `hf auth login`, and pass `--use-hf-flores` when running `scripts/build_dataset_and_eda.py`.

### Verify Raw Corpus Files

Confirm all expected unpacked files exist (if using the alternative Tatoeba export, check `data\raw\tatoeba\tatoeba_eng_jpn.tsv` instead of `data\raw\tatoeba\jpn.txt`):

```powershell
Test-Path "data\raw\tatoeba\jpn.txt", "data\raw\en-ja.txt\JParaCrawl.en-ja.en", "data\raw\en-ja.txt\JParaCrawl.en-ja.ja", "data\raw\flores200_dataset\devtest\eng_Latn.devtest", "data\raw\flores200_dataset\devtest\jpn_Jpan.devtest"
```
