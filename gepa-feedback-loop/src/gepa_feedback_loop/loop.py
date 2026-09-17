import argparse
import json
from pathlib import Path

import logfire

from .dataset import load_examples, split
from .evaluate import run_eval
from .harvest import harvest
from .obs import init_observability
from .optimize import optimize_prompt, write_optimization
from .prompts import BASELINE_SYSTEM_PROMPT
from .traffic import run_traffic


def run_loop(max_metric_calls: int) -> dict:
    holdout = load_examples("data/holdout.jsonl")
    if not holdout:
        raise RuntimeError("data/holdout.jsonl is empty; cannot measure improvement")

    init_observability()
    with logfire.span("feedback_loop"):
        baseline = run_eval(holdout, BASELINE_SYSTEM_PROMPT)
        run_traffic("data/traffic.jsonl", BASELINE_SYSTEM_PROMPT)
        harvested = harvest()
        train, val = split(load_examples("data/seed.jsonl"))
        result = optimize_prompt(train, val, max_metric_calls=max_metric_calls)
        write_optimization(result, "artifacts/optimized_prompt.txt")
        optimized_prompt = result.best_candidate["system_prompt"]
        improved = run_eval(holdout, optimized_prompt)

    summary = {
        "baseline": baseline,
        "optimized": improved,
        "harvested": harvested,
        "delta_macro_f1": improved["macro_f1"] - baseline["macro_f1"],
    }
    output = Path("reports/loop_summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full GEPA feedback loop.")
    parser.add_argument("--max-metric-calls", type=int, default=60)
    args = parser.parse_args()

    summary = run_loop(args.max_metric_calls)
    print(f"baseline macro_f1:  {summary['baseline']['macro_f1']:.4f}")
    print(f"optimized macro_f1: {summary['optimized']['macro_f1']:.4f}")
    print(f"harvested: {summary['harvested']}")
    print(f"delta: {summary['delta_macro_f1']:+.4f}")
    print("report: reports/loop_summary.json")


if __name__ == "__main__":
    main()
