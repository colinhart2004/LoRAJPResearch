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
