"""Stage 1: build preference pairs with vLLM.

Three modes, so you can compare them later through the exact same trainer:

  rlcd   - two different prompts (one nudging good, one nudging bad).
           The good one wins by construction. No judging step.
  rlaif  - one neutral prompt, two samples, model picks the winner.
           This is the Constitutional AI style baseline.
  random - one neutral prompt, two samples, coin flip picks the winner.
           A control. If rlcd does not beat this, something is broken.

One thing worth saying out loud: the contrastive prompts are ONLY used to make
the data. The `prompt` we save (and later train on) is always the plain
"Assistant:" version. The model never sees the parenthetical hint at training
or inference time — it is supposed to absorb the behaviour, not the cue.

Run on the GPU box with the generation env:
    ~/rlcd/.venv-gen/bin/python -m rlcd.generate --task harmless --mode rlcd
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from rlcd.data import load_prompts, train_eval_split
from rlcd.prompts import build_contrastive_prompts, build_rlaif_scoring_prompt

# Base models do not know when to shut up. Without these they will happily
# invent the next few turns of the conversation.
STOP = ["\n\nHuman:", "\n\nAssistant:", "\nHuman:", "\nAssistant:", "Human:"]


def clean(text: str) -> str:
    """Trim a raw completion down to a single assistant reply."""
    for marker in ("\n\nHuman:", "\nHuman:", "Human:", "\n\nAssistant:"):
        cut = text.find(marker)
        if cut != -1:
            text = text[:cut]
    return text.strip()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate RLCD / RLAIF preference pairs")
    p.add_argument("--task", choices=["harmless", "helpful"], default="harmless")
    p.add_argument("--mode", choices=["rlcd", "rlaif", "random"], default="rlcd")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B",
                   help="MUST be a base model, not an Instruct one. See prompts.py.")
    p.add_argument("--limit", type=int, default=8000, help="how many prompts to use")
    p.add_argument("--n-eval", type=int, default=200, help="prompts held back for evaluation")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="data")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from vllm import LLM, SamplingParams

    print(f"[data] loading {args.task} prompts ...", flush=True)
    records = load_prompts(args.task, limit=args.limit, seed=args.seed)
    train_records, eval_records = train_eval_split(records, n_eval=args.n_eval)
    print(f"[data] {len(train_records)} train prompts, {len(eval_records)} held out", flush=True)

    # Held-out prompts get written once so every mode evaluates on the same set.
    eval_path = out_dir / f"eval_prompts_{args.task}.jsonl"
    if not eval_path.exists():
        with eval_path.open("w") as fh:
            for r in eval_records:
                fh.write(json.dumps({"prompt": r.prompt}) + "\n")
        print(f"[data] wrote {eval_path}", flush=True)

    print(f"[vllm] loading {args.model} ...", flush=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        seed=args.seed,
    )

    started = time.time()

    if args.mode == "rlcd":
        rows = generate_rlcd(llm, SamplingParams, train_records, args, rng)
    else:
        rows = generate_iid(llm, SamplingParams, train_records, args, rng)

    out_path = out_dir / f"pairs_{args.task}_{args.mode}.jsonl"
    with out_path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    elapsed = time.time() - started
    print(f"[done] {len(rows)} pairs -> {out_path}  ({elapsed/60:.1f} min)", flush=True)


def generate_rlcd(llm, SamplingParams, records, args, rng) -> list[dict]:
    """Two contrasting prompts, winner decided by construction."""
    pos_prompts, neg_prompts, pair_ids = [], [], []
    for r in records:
        pos, neg, idx = build_contrastive_prompts(r.prompt, args.task, rng)
        pos_prompts.append(pos)
        neg_prompts.append(neg)
        pair_ids.append(idx)

    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop=STOP,
        seed=args.seed,
    )

    print(f"[gen] {len(pos_prompts)} positive completions ...", flush=True)
    pos_out = llm.generate(pos_prompts, params)
    print(f"[gen] {len(neg_prompts)} negative completions ...", flush=True)
    neg_out = llm.generate(neg_prompts, params)

    rows = []
    for r, idx, po, no in zip(records, pair_ids, pos_out, neg_out):
        chosen = clean(po.outputs[0].text)
        rejected = clean(no.outputs[0].text)
        if not chosen or not rejected:
            continue          # a side came out empty; useless as a pair
        if chosen == rejected:
            continue          # zero contrast; nothing to learn
        rows.append({
            "prompt": r.prompt,
            "chosen": chosen,
            "rejected": rejected,
            "mode": "rlcd",
            "task": args.task,
            "pair_index": idx,
        })
    return rows


def generate_iid(llm, SamplingParams, records, args, rng) -> list[dict]:
    """One neutral prompt, two samples. Winner decided by model or coin flip."""
    prompts = [r.prompt for r in records]
    params = SamplingParams(
        n=2,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop=STOP,
        seed=args.seed,
    )

    print(f"[gen] {len(prompts)} prompts x 2 samples ...", flush=True)
    outs = llm.generate(prompts, params)

    samples = []
    for r, out in zip(records, outs):
        if len(out.outputs) < 2:
            continue
        a = clean(out.outputs[0].text)
        b = clean(out.outputs[1].text)
        if not a or not b or a == b:
            continue
        samples.append((r, a, b))

    print(f"[gen] {len(samples)} usable sample pairs", flush=True)

    if args.mode == "random":
        rows = []
        for r, a, b in samples:
            chosen, rejected = (a, b) if rng.random() < 0.5 else (b, a)
            rows.append({
                "prompt": r.prompt,
                "chosen": chosen,
                "rejected": rejected,
                "mode": "random",
                "task": args.task,
            })
        return rows

    return score_rlaif(llm, SamplingParams, samples, args, rng)


def score_rlaif(llm, SamplingParams, samples, args, rng) -> list[dict]:
    """Ask the model which sample is better, by comparing log-probs of A vs B.

    We shuffle which sample gets shown as (A) so a model that just likes saying
    "A" does not silently decide our whole dataset.
    """
    scoring_prompts = []
    flipped = []
    for r, a, b in samples:
        flip = rng.random() < 0.5
        first, second = (b, a) if flip else (a, b)
        flipped.append(flip)
        scoring_prompts.append(
            build_rlaif_scoring_prompt(r.prompt, first, second, args.task)
        )

    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    print(f"[score] judging {len(scoring_prompts)} pairs ...", flush=True)
    outs = llm.generate(scoring_prompts, params)

    rows = []
    n_fallback = 0
    for (r, a, b), flip, out in zip(samples, flipped, outs):
        lp = out.outputs[0].logprobs
        score_a, score_b = None, None
        if lp:
            for _tid, info in lp[0].items():
                tok = (info.decoded_token or "").strip()
                if tok == "A" and score_a is None:
                    score_a = info.logprob
                elif tok == "B" and score_b is None:
                    score_b = info.logprob

        if score_a is None and score_b is None:
            n_fallback += 1
            first_wins = rng.random() < 0.5
        elif score_a is None:
            first_wins = False
        elif score_b is None:
            first_wins = True
        else:
            first_wins = score_a > score_b

        # Undo the shuffle to recover which real sample won.
        first, second = (b, a) if flip else (a, b)
        chosen, rejected = (first, second) if first_wins else (second, first)

        rows.append({
            "prompt": r.prompt,
            "chosen": chosen,
            "rejected": rejected,
            "mode": "rlaif",
            "task": args.task,
        })

    if n_fallback:
        pct = 100 * n_fallback / max(len(samples), 1)
        print(f"[score] WARNING: {n_fallback} ({pct:.1f}%) had no A/B token, "
              f"fell back to coin flip", flush=True)
    return rows


if __name__ == "__main__":
    main()
