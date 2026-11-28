# COSC 461/561 Project 2: LoRA Fine-Tuning of Qwen 2.5 on Context-Dependent Japanese Lexical Pairs

Course project investigating whether LoRA fine-tuning of `Qwen2.5-3B-Instruct` (or `Qwen2.5-7B-Instruct`) improves disambiguation accuracy and semantic translation accuracy (EN→JA) on context-dependent Japanese lexical pairs.

---

## Prerequisites (Windows 11 Native ROCm)
- **OS:** Windows 11 (64-bit)
- **GPU & Driver:** AMD Radeon RDNA 2 GPU (`gfx103X-dgpu`, e.g., RX 6900 XT) with the latest **AMD Software: Adrenalin Edition** Windows driver
- **Python:** Python 3.12 (64-bit, with *"Add Python to PATH"* enabled)
- **Tools:** Git for Windows

---

## Setup & Installing Dependencies (PowerShell)

Clone the repository, move into the project root, create a Python 3.12 virtual environment, and install `requirements.txt`:

```powershell
git clone <repo-url>
cd <project-root>

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If script execution is blocked:
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install --upgrade pip wheel
pip install -r requirements.txt
```

---

## Verify Installation

Run the verification script to confirm PyTorch ROCm GPU support, FP16 matrix multiplication, SudachiPy (`sudachidict_full`), and all core package imports:

```powershell
python scripts/verify_install.py
```

### Troubleshooting
- **CPU-only `torch` installed:** If `torch.__version__` does not show a ROCm build, reinstall `torch` directly from AMD's index:
  ```powershell
  pip install --force-reinstall --no-deps -i https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/ torch torchvision torchaudio --pre
  ```
- **NumPy 2.x conflicts:** If ROCm wheels fail with NumPy 2.x errors, run:
  ```powershell
  pip install "numpy<2.0"
  ```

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

*(Note: `data/raw/` is listed in `.gitignore`, so large raw dictionary archives stay out of version control.)*
