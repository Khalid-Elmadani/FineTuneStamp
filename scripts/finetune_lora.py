"""LoRA fine-tuning of the watermarked model M_w on unwatermarked OpenWebText.

This reproduces the OpenStamp durability setup (repo: finetuning/run_trainer_finetune.py,
ft_openwebtext.yaml, "config1"):
  LoRA r=16, alpha=32, dropout=0.1 on q/k/v/o/gate/up/down (+ lm_head),
  lr 2e-5, Adafactor, cosine schedule, warmup 10%, bf16, effective batch 12x4=48,
  OpenWebText packed into 512-token sequences (each doc gets BOS, no EOS, as in the repo).
One difference: we stop at --max_steps (default 2500, about 61M tokens = T_max) instead of a
full epoch over 500k docs.

Two stages:
  1. --prepare_data_only : stream OpenWebText, tokenize and pack just enough tokens,
                           save to --data_dir (CPU only; run once).
  2. (default)           : train, saving LoRA adapters every --save_steps steps.
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from finetunestamp.paths import BASELINE_SELECTOR, OPENSTAMP_REPO, WORK  # noqa: E402,F401
from finetunestamp.wm_utils import apply_selector_watermark, get_device, load_tokenizer  # noqa: E402

LORA_TARGETS = {
    "attn_mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "attn_mlp_lmhead": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # models / data
    p.add_argument("--model_name", default="openstamp/llama2-7b-openstamp-L254-delta1.0-gamma0.25",
                   help="Model to fine-tune (the released watermarked checkpoint M_w). Ignored with --selector.")
    p.add_argument("--selector", default=None,
                   help="Selector .pth or 'baseline' (released, downloaded). Selector .pth: fine-tune M_0 + G A instead (lm_head built in memory with the released "
                        "key delta 1.0, gamma 0.25, seed 15485863), so only the selector differs.")
    p.add_argument("--base_model", default="meta-llama/Llama-2-7b-hf", help="M_0, used with --selector.")
    p.add_argument("--tokenizer_name", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--dataset_name", default="Skylion007/openwebtext",
                   help="e.g. Skylion007/openwebtext or open-web-math/open-web-math")
    p.add_argument("--text_field", default="text", help="e.g. 'content' for bigcode/starcoderdata")
    p.add_argument("--hf_data_dir", default=None,
                   help="Subset folder of the HF dataset, e.g. 'python' for bigcode/starcoderdata.")
    p.add_argument("--skip_docs", type=int, default=0,
                   help="Skip the first N docs of the shuffled stream (same seed/buffer -> same order). "
                        "Set it to n_docs of an earlier prep (its prep_meta.json) for disjoint documents.")
    p.add_argument("--data_dir", default=f"{WORK}/data/owt_seq512",
                   help="Where the packed/tokenized dataset is saved/loaded.")
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--shuffle_buffer", type=int, default=10_000)
    p.add_argument("--data_seed", type=int, default=739)
    p.add_argument("--prepare_data_only", action="store_true")
    # LoRA
    p.add_argument("--lora_targets", default="attn_mlp_lmhead", choices=sorted(LORA_TARGETS))
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    # optimization
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--optim", default="adafactor")
    p.add_argument("--lr_scheduler_type", default="cosine")
    p.add_argument("--warmup_ratio", type=float, default=0.1, help="Fraction of --max_steps.")
    p.add_argument("--per_device_train_batch_size", type=int, default=12)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=2500)
    p.add_argument("--save_steps", type=int, default=250)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report_to", default="none", help="e.g. 'wandb' or 'none'")
    p.add_argument("--output_dir", default=f"{WORK}/ft/owt_baseline")
    p.add_argument("--no_resume", action="store_true", help="Ignore existing checkpoints in output_dir.")
    return p.parse_args()


# ------------------------------------------------------------------ data
def needed_sequences(args):
    return args.max_steps * args.per_device_train_batch_size * args.gradient_accumulation_steps


def prepare_data(args, tokenizer):
    """Stream docs, tokenize (BOS per doc, like the repo), concatenate, and cut into seq_len blocks."""
    from datasets import Dataset, load_dataset
    target = math.ceil(needed_sequences(args) * 1.02)  # small margin
    print(f"[data] need {needed_sequences(args)} sequences x {args.seq_len} tokens; collecting {target}")
    extra = {"data_dir": args.hf_data_dir} if args.hf_data_dir else {}
    ds = load_dataset(args.dataset_name, split="train", streaming=True, **extra)
    ds = ds.shuffle(seed=args.data_seed, buffer_size=args.shuffle_buffer)
    if args.skip_docs:
        print(f"[data] skipping the first {args.skip_docs:,} docs of the shuffled stream", flush=True)
        ds = ds.skip(args.skip_docs)

    blocks, buf, n_docs = [], [], 0
    batch = []
    for ex in ds:
        batch.append(ex[args.text_field])
        if len(batch) < 1000:
            continue
        for ids in tokenizer(batch)["input_ids"]:
            buf.extend(ids)
        n_docs += len(batch)
        batch = []
        n_full = len(buf) // args.seq_len
        blocks.extend(buf[i * args.seq_len:(i + 1) * args.seq_len] for i in range(n_full))
        buf = buf[n_full * args.seq_len:]
        print(f"  docs {n_docs:,}  sequences {len(blocks):,}/{target:,}", flush=True)
        if len(blocks) >= target:
            break
    blocks = blocks[:target]
    if len(blocks) < needed_sequences(args):
        raise RuntimeError(f"only {len(blocks)} sequences collected")

    out = Dataset.from_dict({"input_ids": blocks})
    out.save_to_disk(args.data_dir)
    meta = {"dataset": args.dataset_name, "n_docs": n_docs, "n_sequences": len(blocks), "seq_len": args.seq_len,
            "n_tokens": len(blocks) * args.seq_len, "shuffle_buffer": args.shuffle_buffer,
            "data_seed": args.data_seed, "tokenizer": args.tokenizer_name, "skip_docs": args.skip_docs,
            "text_field": args.text_field, "hf_data_dir": args.hf_data_dir}
    json.dump(meta, open(Path(args.data_dir) / "prep_meta.json", "w"), indent=2)
    print("[data] saved:", meta)


def collate(examples):
    ids = torch.tensor([e["input_ids"] for e in examples], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}


# ----------------------------------------------------------------- train
def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    print("config:", json.dumps(vars(args), indent=2), flush=True)

    tokenizer = load_tokenizer(args.tokenizer_name)

    if args.prepare_data_only:
        if (Path(args.data_dir) / "prep_meta.json").exists():
            print(f"[data] already prepared at {args.data_dir}")
        else:
            prepare_data(args, tokenizer)
            # The streaming parquet reader can hang at interpreter shutdown (seen with
            # datasets 5.0), so exit hard once the data is safely on disk.
            sys.stdout.flush(); sys.stderr.flush()
            os._exit(0)
        return

    from datasets import load_from_disk
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    device = get_device()
    print(f"torch {torch.__version__} | device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)

    if not (Path(args.data_dir) / "prep_meta.json").exists():
        raise FileNotFoundError(f"{args.data_dir} not prepared; run with --prepare_data_only first")
    train_ds = load_from_disk(args.data_dir)
    if len(train_ds) < needed_sequences(args):
        raise ValueError(f"dataset has {len(train_ds)} sequences < {needed_sequences(args)} needed")
    print(f"[data] {len(train_ds):,} sequences of {args.seq_len} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model if args.selector else args.model_name,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa", use_cache=False,
    ).to(device)
    if args.selector:
        apply_selector_watermark(model, tokenizer, args.selector)
        print(f"[model] M_0 + G A with selector {args.selector}", flush=True)
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          bias="none", target_modules=LORA_TARGETS[args.lora_targets], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    if args.gradient_checkpointing:
        model.enable_input_require_grads()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "run_config.json", "w"), indent=2)

    targs = TrainingArguments(
        output_dir=str(out),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        optim=args.optim,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=int(args.warmup_ratio * args.max_steps),
        bf16=(device == "cuda"),
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        report_to=args.report_to,
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, data_collator=collate)

    has_ckpt = any(out.glob("checkpoint-*"))
    resume = has_ckpt and not args.no_resume
    if resume:
        print("[train] resuming from the latest checkpoint in", out, flush=True)
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(out / "final"))
    print("[train] done; adapters in", out)


if __name__ == "__main__":
    main()
