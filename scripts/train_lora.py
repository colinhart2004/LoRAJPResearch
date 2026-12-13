"""LoRA fine-tuning script for Qwen2.5-3B-Instruct FP16."""

import argparse
import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path

import sys
import types

# Hide the integrated GPU (device 1) before PyTorch/HIP initializes so Trainer
# stays single-GPU on the RX 6900 XT (device 0) and does not launch DataParallel.
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch

# Workaround for Windows PyTorch builds compiled without distributed/c10d support
if not torch.distributed.is_available():
    dummy_dtensor = types.ModuleType("torch.distributed.tensor")
    dummy_dtensor.DTensor = type("DTensor", (), {})  # Dummy class so isinstance() always returns False
    sys.modules["torch.distributed.tensor"] = dummy_dtensor


from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

SYSTEM_PROMPT = "Translate the English sentence into natural Japanese. Output only the translation."

@dataclass
class CausalLMCollator:
    pad_token_id: int

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            #pad input ids with pad_token_id, so stays in vocab
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            #pad attention mask with 0s, will be ignored at self-attention
            attention_mask.append(f["attention_mask"] + [0] * pad_n)
            #pad labels with -100, ignores pad on CrossEntropyLoss
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

#load jsonl datasets into list of dict
def load_jsonl(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit > 0 and len(rows) >= limit:
                    break
    return rows

#format raw pairs into qwen chat structure
def tokenize_example(tokenizer, en_text: str, ja_text: str, max_len: int = 512) -> dict:
    prompt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": en_text},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": ja_text}]
    prompt_ids = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    full_ids = tokenizer.apply_chat_template(
        full_msgs, tokenize=True, return_dict=False
    )[:max_len]
    #mask out prompt_ids in labels
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/smoke_adapter"))
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    #define model used and tokenizer
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    #target only first GPU using {"": 0}
    load_kwargs = {"dtype": torch.float16, "attn_implementation": "sdpa", "device_map": {"": 0}}

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    #disable KV cache
    model.config.use_cache = False
    model.enable_input_require_grads()

    #set rank to default 16, alpha to default 32, dropout to 0.05
    #target qkv + output and MLP layer gate/up/down
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_raw = load_jsonl(args.train_file, limit=200 if args.smoke_test else 0)
    train_tok = [tokenize_example(tokenizer, r["en"], r["jp"]) for r in train_raw]
    assert all(-100 in ex["labels"] and any(x != -100 for x in ex["labels"]) for ex in train_tok[:5]), "Loss masking check failed!"
    train_ds = Dataset.from_list(train_tok)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    #define training arguments
    #use gradient_checkpointing to allow for training within the 16GB budget
    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        max_steps=10 if args.smoke_test else -1,
        num_train_epochs=1 if args.smoke_test else args.epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        logging_steps=1 if args.smoke_test else 25,
        save_strategy="no" if args.smoke_test else "epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=CausalLMCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    train_out = trainer.train()
    #print peak_gb usage, loss, and peak_vram from train
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"Training finished | loss={train_out.training_loss:.4f} | peak_vram={peak_gb:.2f} GB")

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if args.smoke_test:
        Path("results/metrics").mkdir(parents=True, exist_ok=True)
        Path("results/metrics/smoke_test_metrics.json").write_text(
            json.dumps({"model_id": model_id, "steps": 10, "loss": train_out.training_loss, "peak_vram_gb": round(peak_gb, 2)}, indent=2),
            encoding="utf-8",
        )
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        reloaded = PeftModel.from_pretrained(base, str(args.output_dir))
        reloaded.eval()
        print("Adapter reload PASS!")


if __name__ == "__main__":
    main()