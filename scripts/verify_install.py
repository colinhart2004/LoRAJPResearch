"""Verify PyTorch ROCm GPU support, SudachiPy, and core project dependencies."""

import importlib
import sys


def main() -> int:
    ok = True

    import torch

    print(f"PyTorch version: {torch.__version__}")
    gpu_ok = torch.cuda.is_available()
    print(f"CUDA/ROCm available: {gpu_ok}")

    if gpu_ok:
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Device: {name} ({vram_gb:.1f} GB VRAM)")
        a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
        b = a @ a.T
        torch.cuda.synchronize()
        print(f"FP16 matmul OK (sum={float(b.sum()):.2f})")
    else:
        print("ERROR: No GPU detected by PyTorch.")
        ok = False

    from sudachipy import Dictionary

    tok = Dictionary(dict="full").create()
    lemmas = [m.dictionary_form() for m in tok.tokenize("音楽を聴いている")]
    print(f"SudachiPy lemmas: {lemmas}")
    if "聴く" not in lemmas:
        print("ERROR: Unexpected SudachiPy lemmatization output.")
        ok = False

    required_pkgs = [
        "transformers",
        "peft",
        "trl",
        "datasets",
        "accelerate",
        "hqq",
        "sacrebleu",
        "lxml",
        "pandas",
        "matplotlib",
        "seaborn",
    ]
    missing = []
    for pkg in required_pkgs:
        try:
            importlib.import_module(pkg)
        except Exception as exc:
            missing.append((pkg, str(exc)))

    if missing:
        print("ERROR: Failed to import packages:")
        for pkg, err in missing:
            print(f"  - {pkg}: {err}")
        ok = False
    else:
        print(f"All {len(required_pkgs)} core packages imported successfully.")

    print("Status:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
