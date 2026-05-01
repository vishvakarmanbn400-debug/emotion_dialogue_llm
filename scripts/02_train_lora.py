from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from emotion_dialogue_utils import DEFAULT_ADAPTER_DIR, DEFAULT_MODEL_NAME, str2bool


DEFAULT_TARGET_MODULES = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA/LoRA SFT for Qwen3 emotional dialogue.")
    parser.add_argument("--model-name-or-path", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--train-file", default="data/processed/train.jsonl")
    parser.add_argument("--eval-file", default="data/processed/eval.jsonl")
    parser.add_argument("--output-dir", default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default=DEFAULT_TARGET_MODULES)
    parser.add_argument("--load-in-4bit", type=str2bool, default=True)
    parser.add_argument("--bf16", type=str2bool, default=None)
    parser.add_argument("--fp16", type=str2bool, default=None)
    parser.add_argument("--gradient-checkpointing", type=str2bool, default=True)
    parser.add_argument("--train-on-inputs", type=str2bool, default=False)
    parser.add_argument("--enable-thinking", type=str2bool, default=False)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--optim", default=None)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--deepspeed", default=None)
    parser.add_argument("--push-to-hub", type=str2bool, default=False)
    parser.add_argument("--hub-model-id", default=None)
    return parser.parse_args()


def auto_precision(args: argparse.Namespace) -> tuple[bool, bool, torch.dtype]:
    if args.bf16 is None:
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else:
        bf16 = args.bf16

    if args.fp16 is None:
        fp16 = torch.cuda.is_available() and not bf16
    else:
        fp16 = args.fp16

    if bf16:
        dtype = torch.bfloat16
    elif fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32
    return bf16, fp16, dtype


def load_messages(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        value = json.loads(value)
    messages: list[dict[str, str]] = []
    for message in value:
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", "")).strip()
        if role in {"system", "user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    return messages


def tokenize_full_text(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    max_seq_length: int,
    enable_thinking: bool,
) -> dict[str, list[int]]:
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    tokenized = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def tokenize_assistant_only(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    max_seq_length: int,
    enable_thinking: bool,
) -> dict[str, list[int]]:
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    tokenized = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
    )
    labels = [-100] * len(tokenized["input_ids"])

    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue

        prefix_messages = messages[:index]
        context_text = tokenizer.apply_chat_template(
            prefix_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        upto_text = tokenizer.apply_chat_template(
            messages[: index + 1],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
        start = len(tokenizer(context_text, add_special_tokens=False)["input_ids"])
        end = len(tokenizer(upto_text, add_special_tokens=False)["input_ids"])
        start = min(start, len(labels))
        end = min(end, len(labels))
        for token_index in range(start, end):
            labels[token_index] = tokenized["input_ids"][token_index]

    if all(label == -100 for label in labels):
        labels = tokenized["input_ids"].copy()
    tokenized["labels"] = labels
    return tokenized


def build_tokenized_dataset(args: argparse.Namespace, tokenizer):
    data_files = {"train": args.train_file}
    if args.eval_file and Path(args.eval_file).exists():
        data_files["eval"] = args.eval_file
    raw = load_dataset("json", data_files=data_files)

    def convert(row: dict[str, Any]) -> dict[str, list[int]]:
        messages = load_messages(row["messages"])
        if args.train_on_inputs:
            return tokenize_full_text(
                tokenizer,
                messages,
                max_seq_length=args.max_seq_length,
                enable_thinking=args.enable_thinking,
            )
        return tokenize_assistant_only(
            tokenizer,
            messages,
            max_seq_length=args.max_seq_length,
            enable_thinking=args.enable_thinking,
        )

    tokenized = raw.map(
        convert,
        remove_columns=raw["train"].column_names,
        desc="Tokenizing conversations",
    )
    return tokenized


def print_trainable_parameters(model) -> None:
    trainable = 0
    total = 0
    for _, parameter in model.named_parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    ratio = 100 * trainable / total if total else 0
    print(f"Trainable params: {trainable:,} / {total:,} ({ratio:.4f}%)")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bf16, fp16, dtype = auto_precision(args)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "cache_dir": args.cache_dir,
        "trust_remote_code": True,
        "torch_dtype": dtype,
        "device_map": args.device_map,
    }
    if args.load_in_4bit:
        compute_dtype = torch.bfloat16 if bf16 else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    model.config.use_cache = False

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=args.gradient_checkpointing,
        )

    target_modules = [item.strip() for item in args.target_modules.split(",") if item.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)

    tokenized = build_tokenized_dataset(args, tokenizer)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    eval_strategy = "steps" if "eval" in tokenized else "no"
    save_strategy = "steps"
    optim = args.optim or ("paged_adamw_8bit" if args.load_in_4bit else "adamw_torch")
    training_kwargs = {
        "output_dir": args.output_dir,
        "overwrite_output_dir": True,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.lr_scheduler_type,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "save_strategy": save_strategy,
        "save_total_limit": args.save_total_limit,
        "bf16": bf16,
        "fp16": fp16,
        "optim": optim,
        "gradient_checkpointing": args.gradient_checkpointing,
        "remove_unused_columns": False,
        "report_to": args.report_to if args.report_to == "none" else args.report_to.split(","),
        "deepspeed": args.deepspeed,
        "push_to_hub": args.push_to_hub,
        "hub_model_id": args.hub_model_id,
    }
    signature = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in signature:
        training_kwargs["eval_strategy"] = eval_strategy
    else:
        training_kwargs["evaluation_strategy"] = eval_strategy
    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["eval"] if "eval" in tokenized else None,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with (output_dir / "training_config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
