"""LoRA fine-tuning script for Qwen2.5-3B-Instruct FP16."""

import argparse
import gc
import json
import os
import sys
import types
import time
from dataclasses import dataclass
from pathlib import Path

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
    parser.add_argument("--output-dir", type=Path, default=Path("results/adapters/lora_r16_anchor"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    #define model used and tokenizer
    run_name = args.run_name or args.output_dir.name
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
    #get total and total trainable parameters of Qwen2.5 3B
    trainable_params, all_params = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    #load in defined train file and create tokenized version, then load into a dataset
    train_raw = load_jsonl(args.train_file, limit=200 if args.smoke_test else 0)
    train_tok = [tokenize_example(tokenizer, r["en"], r["jp"]) for r in train_raw]
    assert all(-100 in ex["labels"] and any(x != -100 for x in ex["labels"]) for ex in train_tok[:5]), "Loss masking check failed!"
    train_ds = Dataset.from_list(train_tok)

    #load the defined validation file and create tokenized version, then load into a dataset
    val_ds = None
    if not args.smoke_test and args.val_file.exists():
        val_raw = load_jsonl(args.val_file)
        val_ds = Dataset.from_list([tokenize_example(tokenizer, r["en"], r["jp"]) for r in val_raw])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    #define training arguments
    #use gradient_checkpointing to allow for training within the 16GB budget
    use_val = val_ds is not None
    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        max_steps=10 if args.smoke_test else -1,
        num_train_epochs=1 if args.smoke_test else args.epochs,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        logging_steps=1 if args.smoke_test else 25,
        eval_strategy="epoch" if use_val else "no",
        save_strategy="epoch" if use_val else "no",
        load_best_model_at_end=use_val,
        metric_for_best_model="eval_loss" if use_val else None,
        greater_is_better=False if use_val else None,
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=CausalLMCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )

    #start training and measure total seconds in elapsed_s
    t0 = time.time()
    train_out = trainer.train()
    elapsed_s = round(time.time() - t0, 1)
    #print peak_gb usage, loss, and peak_vram from train
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"Training finished | loss={train_out.training_loss:.4f} | peak_vram={peak_gb:.2f} GB | time={elapsed_s}s")

    #save weights
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    #write result of training to results/metrics
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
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
    else:
        #write evaluation metrics of the train
        eval_metrics = trainer.evaluate() if use_val else {}
        summary = {
            "run_name": run_name,
            "model_id": model_id,
            "train_file": str(args.train_file),
            "train_rows": len(train_ds),
            "val_rows": len(val_ds) if val_ds is not None else 0,
            "lora_r": args.lora_r,
            "lora_alpha": 2 * args.lora_r,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "seed": args.seed,
            "trainable_params": trainable_params,
            "all_params": all_params,
            "train_loss": round(float(train_out.training_loss), 4),
            "best_eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4) if eval_metrics else None,
            "peak_vram_gb": round(peak_gb, 2),
            "elapsed_seconds": elapsed_s,
        }
        Path(f"results/metrics/{run_name}_train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8") 


if __name__ == "__main__":
    main()