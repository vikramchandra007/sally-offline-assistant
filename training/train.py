"""LoRA fine-tune of LFM2.5-1.2B-Instruct on google/mobile-actions.

Teaches the model to turn requests like "turn on the flashlight" into Android tool calls:
    <|tool_call_start|>[turn_on_flashlight()]<|tool_call_end|>

Quick test (a few steps):  python train.py --limit-train 64 --limit-eval 16 --max-steps 10 --output outputs/smoke
Full v5 run (~55 minutes): python train.py --output outputs/lfm25-mobile-actions-v5 --checkpointing on
Reproduce v4:              python train.py --rag-frac 0 --extra-data data/v4_train.jsonl --checkpointing on
Reproduce v3:              python train.py --memory-frac 0 --name-frac 0 --extra-data data/v3_train.jsonl --checkpointing on
Reproduce v2:              python train.py --layout original --operate-phone-frac 0 --memory-frac 0 --name-frac 0 --extra-data data/no_call_train.jsonl
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Unsloth prints emoji; Windows logs would crash on them
sys.stderr.reconfigure(encoding="utf-8")

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct", help="Base model on Hugging Face")
    p.add_argument("--output", default="outputs/lfm25-mobile-actions", help="Where to save the results")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-steps", type=int, default=-1, help="Stop after this many steps (for quick tests)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4,
                   help="Examples per GPU step. 8 overflows 16 GB without checkpointing.")
    p.add_argument("--grad-accum", type=int, default=4, help="Effective batch = batch-size x grad-accum")
    p.add_argument("--lora-r", type=int, default=16, help="LoRA rank: bigger = more capacity, more memory")
    p.add_argument("--max-len", type=int, default=2048, help="Max tokens per example")
    p.add_argument("--limit-train", type=int, default=None, help="Use only N training examples")
    p.add_argument("--limit-eval", type=int, default=200, help="Use only N eval examples for eval loss")
    p.add_argument("--extra-data", nargs="*", default=["data/v5_train.jsonl"],
                   help="Extra JSONL training files mixed into training (v3: build_v3_data.py; v2: build_no_call_data.py). "
                        "Pass the flag with no files to train on google/mobile-actions only (like v1).")
    p.add_argument("--layout", default="cached", choices=["original", "cached"],
                   help="Prompt layout: 'cached' (tool list first, date last; v3+) or 'original' (v1/v2)")
    p.add_argument("--operate-phone-frac", type=float, default=0.4,
                   help="Share of google/mobile-actions examples that also list operate_phone, "
                        "so the model learns to prefer the direct tool when one exists")
    p.add_argument("--memory-frac", type=float, default=0.4,
                   help="Share of google/mobile-actions examples that also list the memory tools (v4+), "
                        "so it doesn't call recall when the request already has what it needs")
    p.add_argument("--name-frac", type=float, default=0.7,
                   help="Share of google/mobile-actions examples whose prompt starts with 'Your name is …' (v4+)")
    p.add_argument("--rag-frac", type=float, default=0.6,
                   help="Share of google/mobile-actions examples with a retrieval block of unrelated info "
                        "to ignore (v5+; the app always retrieves)")
    p.add_argument("--checkpointing", choices=["off", "on", "unsloth"], default="off",
                   help="Gradient checkpointing saves GPU memory but slows training. "
                        "'unsloth' also offloads to system RAM (slowest). v1/v2 fit without it; "
                        "v3's longer conversations overflowed 16 GB in epoch 2, so use 'on' for v3.")
    p.add_argument("--save-steps", type=int, default=0,
                   help="Also save a checkpoint every N steps (so a long run can be stopped and --resume'd "
                        "without losing much). 0 = only at the end of each epoch.")
    p.add_argument("--no-merge", action="store_true", help="Skip saving the merged full model")
    p.add_argument("--resume", help="Continue from a saved checkpoint folder (e.g. outputs/.../checkpoint-794). "
                                    "Keep batch-size x grad-accum the same as the original run.")
    p.add_argument("--no-unsloth", action="store_true", help="Use plain Transformers + PEFT instead of Unsloth")
    return p.parse_args()


def load_model(args):
    """Returns (model, tokenizer, peft_config). peft_config is None when Unsloth already added LoRA."""
    if not args.no_unsloth:
        from unsloth import FastLanguageModel  # must be imported before transformers/trl

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_len,
            load_in_4bit=False,
            load_in_16bit=True,  # 1.2B fits easily in 16 GB; no need to quantize for training
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_r,
            lora_dropout=0,
            target_modules=LORA_TARGETS,
            use_gradient_checkpointing={"off": False, "on": True, "unsloth": "unsloth"}[args.checkpointing],
            random_state=42,
        )
        return model, tokenizer, None

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r, lora_dropout=0,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
    )
    return model, tokenizer, peft_config


def add_extra_data(train_ds, files):
    """Mix in examples whose right answer is not a tool call (see build_no_call_data.py)."""
    from pathlib import Path

    from datasets import concatenate_datasets, load_dataset

    here = Path(__file__).parent
    paths = [p if Path(p).is_absolute() else here / p for p in files]
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        print(f"WARNING: extra data not found, skipping: {missing} (run build_no_call_data.py)")
    paths = [str(p) for p in paths if Path(p).exists()]
    if not paths:
        return train_ds
    extra = load_dataset("json", data_files=paths, split="train").select_columns(["prompt", "completion"])
    print(f"adding {len(extra)} extra examples from {paths}")
    return concatenate_datasets([train_ds, extra.cast(train_ds.features)]).shuffle(seed=42)


def show_first_example(trainer, tokenizer):
    """Print what the model sees for one example, and which part it is trained to produce."""
    row = trainer.train_dataset[0]
    ids = row.get("input_ids")
    if ids is None:
        return
    print("\n===== one training example (full text) =====")
    print(tokenizer.decode(ids))
    # TRL marks the answer with `completion_mask`; Unsloth uses `labels` (-100 = not trained on).
    if row.get("completion_mask") is not None:
        trained = [t for t, m in zip(ids, row["completion_mask"]) if m]
    elif row.get("labels") is not None:
        trained = [t for t, lab in zip(ids, row["labels"]) if lab != -100]
    else:
        trained = None
    if trained is not None:
        print(f"===== the part the model learns to write ({len(trained)} of {len(ids)} tokens) =====")
        print(tokenizer.decode(trained))
    print("=" * 46 + "\n")


def main():
    args = parse_args()
    model, tokenizer, peft_config = load_model(args)

    from trl import SFTConfig, SFTTrainer

    from common import load_splits

    train_ds, eval_ds = load_splits(args.limit_train, args.limit_eval, layout=args.layout,
                                    operate_phone_frac=args.operate_phone_frac,
                                    memory_frac=args.memory_frac, name_frac=args.name_frac,
                                    rag_frac=args.rag_frac)
    # 'target' is only for evaluate.py; the trainer doesn't need it.
    train_ds, eval_ds = train_ds.remove_columns("target"), eval_ds.remove_columns("target")
    train_ds = add_extra_data(train_ds, args.extra_data)
    print(f"train examples: {len(train_ds)}, eval examples: {len(eval_ds)}")

    config = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        optim="adamw_8bit",
        bf16=True,
        gradient_checkpointing=args.no_unsloth and args.checkpointing != "off",
        max_length=args.max_len,
        # Unsloth compiles the model for each new input length. Examples are ~710-770 tokens,
        # so without this almost every batch has a new length and triggers a slow recompile.
        pad_to_multiple_of=128,
        completion_only_loss=True,  # learn only the assistant's answer, not the prompt
        logging_steps=10,
        eval_strategy="epoch" if args.max_steps < 0 else "no",
        save_strategy="steps" if args.save_steps else "epoch" if args.max_steps < 0 else "no",
        save_steps=args.save_steps or 500,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=0,  # Windows-friendly
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    show_first_example(trainer, tokenizer)

    trainer.train(resume_from_checkpoint=args.resume)
    import torch
    print(f"peak GPU memory used by training: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if args.max_steps > 0 and len(eval_ds):
        print("eval:", trainer.evaluate())

    adapter_dir = f"{args.output}/adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"saved LoRA adapter -> {adapter_dir}")

    if not args.no_merge:
        merged_dir = f"{args.output}/merged"
        if hasattr(trainer.model, "save_pretrained_merged"):  # Unsloth
            trainer.model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        else:
            trainer.model.merge_and_unload().save_pretrained(merged_dir)
            tokenizer.save_pretrained(merged_dir)
        print(f"saved merged model (ready for GGUF conversion) -> {merged_dir}")


if __name__ == "__main__":
    main()
