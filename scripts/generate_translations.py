"""Deterministic batched EN->JP translation inference (Zero-Shot or LoRA)."""

import argparse
import json
import os
import sys
import types
from pathlib import Path

# Hide the integrated GPU (device 1) before PyTorch/HIP initializes so inference
# stays single-GPU on the RX 6900 XT (device 0).
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch

# Workaround for Windows PyTorch builds compiled without distributed/c10d support
if not torch.distributed.is_available():
    dummy_dtensor = types.ModuleType("torch.distributed.tensor")
    dummy_dtensor.DTensor = type("DTensor", (), {})
    sys.modules["torch.distributed.tensor"] = dummy_dtensor
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, HqqConfig

SYSTEM_PROMPT = "Translate the English sentence into natural Japanese. Output only the translation."

#build few shots into msg
def build_messages(en_text: str, few_shots: list[dict]) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in few_shots:
        msgs.append({"role": "user", "content": ex["en"]})
        msgs.append({"role": "assistant", "content": ex["jp"]})
    msgs.append({"role": "user", "content": en_text})
    return msgs



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=Path, default=Path("data/processed/test_seen.jsonl"))
    parser.add_argument("--output-file", type=Path, default=Path("results/predictions/zeroshot_test_seen.jsonl"))
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--few-shot-file", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    #load test data from input_file
    rows = [json.loads(l) for l in args.input_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    #fetch few_shot rows
    few_shots = []
    if args.few_shot_file is not None:
        few_shots = json.loads(args.few_shot_file.read_text(encoding="utf-8"))

    #initialize tokenizer and padding token
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"dtype": torch.float16, "attn_implementation": "sdpa", "device_map": {"": 0}}

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs)
    #attach LoRA if adapter is defined
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.output_file.open("w", encoding="utf-8") as out_f:
        for i in tqdm(range(0, len(rows), args.batch_size), desc="Generating"):
            batch = rows[i : i + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    build_messages(r["en"],few_shots),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=128, pad_token_id=tokenizer.pad_token_id)
            prompt_len = enc["input_ids"].shape[1]
            preds = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
            for r, pred in zip(batch, preds):
                rec = dict(r)
                rec["prediction"] = pred.strip()
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Saved {len(rows)} predictions to {args.output_file}")


if __name__ == "__main__":
    main()
