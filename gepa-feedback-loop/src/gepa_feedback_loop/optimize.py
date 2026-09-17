import argparse
import json
from pathlib import Path

import gepa
import logfire

from .dataset import load_examples, split
from .llm import reflection_lm, task_lm
from .obs import init_observability
from .prompts import BASELINE_SYSTEM_PROMPT
from .scoring import score_case


def optimize_prompt(
    train: list[dict],
    val: list[dict],
    *,
    max_metric_calls: int,
    seed_prompt: str = BASELINE_SYSTEM_PROMPT,
):
    init_observability()
    with logfire.span("gepa_optimize", max_metric_calls=max_metric_calls):
        return gepa.optimize(
            seed_candidate={"system_prompt": seed_prompt},
            trainset=train,
            valset=val,
            task_lm=task_lm,
            evaluator=score_case,
            reflection_lm=reflection_lm,
            max_metric_calls=max_metric_calls,
            use_merge=True,
            track_best_outputs=True,
            display_progress_bar=True,
            seed=0,
        )


def write_optimization(result, out: str | Path) -> None:
    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result.best_candidate["system_prompt"], encoding="utf-8")
    scores = result.val_aggregate_scores
    metadata = {
        "best_score": scores[result.best_idx],
        "val_scores": scores,
    }
    (output.parent / "optimize_meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize the banking intent prompt.")
    parser.add_argument("--train", default="data/seed.jsonl")
    parser.add_argument("--val-frac", type=float, default=0.3)
    parser.add_argument("--max-metric-calls", type=int, default=60)
    parser.add_argument("--out", default="artifacts/optimized_prompt.txt")
    args = parser.parse_args()

    train, val = split(load_examples(args.train), args.val_frac)
    result = optimize_prompt(train, val, max_metric_calls=args.max_metric_calls)
    write_optimization(result, args.out)
    print(f"best_score: {result.val_aggregate_scores[result.best_idx]:.4f}")
    print(f"prompt: {args.out}")


if __name__ == "__main__":
    main()
