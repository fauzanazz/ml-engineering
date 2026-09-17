"""Stage 3: LoRA DPO on the generated preference pairs.

Why DPO and not PPO, given the paper used PPO: PPO needs four copies of the
model resident at once (the one training, a frozen reference, a reward model,
a value model). At 1.5B in bf16 that is ~12GB of weights before a single
activation, and it does not leave comfortable room on a 24GB card.

DPO needs two, and with LoRA the "reference" is just this same model with the
adapters switched off — so it costs no extra weights at all. That is what
`ref_model=None` plus `peft_config=...` buys us below.

RLCD's actual claim is about how the PAIRS are built, not which optimiser eats
them. So this still tests the paper's idea.

Written against trl 1.13 / transformers 5.17 / peft 0.21. That API differs from
older tutorials: `tokenizer=` is now `processing_class=`, `max_prompt_length`
is gone, and `loss_type` takes a list.

Run:
    ~/rlcd/.venv-train/bin/python -m rlcd.train_dpo --pairs data/pairs_harmless_rlcd.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA DPO on RLCD pairs")
    p.add_argument("--pairs", required=True, help="jsonl from rlcd.generate")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--out-dir", default=None,
                   help="defaults to artifacts/<pairs-stem>")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5, help="LoRA wants a higher LR than full finetuning")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--limit", type=int, default=None, help="truncate dataset, for smoke tests")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_pairs(path: str, limit: int | None) -> Dataset:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # TRL wants exactly these three columns for a preference dataset.
            rows.append({
                "prompt": r["prompt"],
                "chosen": r["chosen"],
                "rejected": r["rejected"],
            })
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise SystemExit(f"no rows in {path}")
    return Dataset.from_list(rows)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    pairs_path = Path(args.pairs)
    out_dir = Path(args.out_dir) if args.out_dir else Path("artifacts") / pairs_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[data] loading {pairs_path}", flush=True)
    dataset = load_pairs(str(pairs_path), args.limit)
    print(f"[data] {len(dataset)} preference pairs", flush=True)

    print(f"[model] loading {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        # Base Qwen ships without a pad token; reuse eos so batching works.
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,     # transformers 5 renamed torch_dtype -> dtype
    )
    model.config.use_cache = False   # required alongside gradient checkpointing

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    config = DPOConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        loss_type=["sigmoid"],        # trl 1.x takes a list here
        max_length=args.max_length,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        logging_first_step=True,
        save_strategy="no",           # we save the adapter once, at the end
        report_to=[],                 # no wandb unless you ask for it
        seed=args.seed,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,               # None + peft_config = adapter-disabled reference
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,   # renamed from `tokenizer=` in trl 1.x
        peft_config=lora,
    )

    print("[train] starting", flush=True)
    result = trainer.train()

    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"[train] adapter saved -> {adapter_dir}", flush=True)

    # Keep a small record of what this run was, so runs stay comparable.
    summary = {
        "pairs_file": str(pairs_path),
        "n_pairs": len(dataset),
        "model": args.model,
        "epochs": args.epochs,
        "effective_batch": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "beta": args.beta,
        "lora_r": args.lora_r,
        "metrics": result.metrics,
        "log_history": trainer.state.log_history,
    }
    reports = Path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / f"train_{pairs_path.stem}.json"
    report_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[train] report -> {report_path}", flush=True)

    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"[train] peak GPU memory: {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
