import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import logfire

from .dataset import load_examples
from .obs import init_observability
from .prompts import BASELINE_SYSTEM_PROMPT
from .scoring import confusion, macro_f1
from .task import classify


def run_eval(examples: list[dict], system_prompt: str) -> dict:
    init_observability()
    with logfire.span("eval", n=len(examples)):
        rows = []
        failures = []
        for example in examples:
            pred = classify(system_prompt, example["input"])
            gold = example["answer"]
            rows.append((pred, gold))
            if pred != gold:
                failures.append(
                    {"message": example["input"], "gold": gold, "pred": pred}
                )

        correct = sum(pred == gold for pred, gold in rows)
        return {
            "n": len(rows),
            "accuracy": correct / len(rows) if rows else 0.0,
            "macro_f1": macro_f1(rows),
            "confusion": confusion(rows),
            "failures": failures,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a banking intent prompt.")
    parser.add_argument("--data", default="data/holdout.jsonl")
    parser.add_argument("--prompt-file")
    parser.add_argument("--out")
    args = parser.parse_args()

    prompt = (
        Path(args.prompt_file).read_text(encoding="utf-8")
        if args.prompt_file
        else BASELINE_SYSTEM_PROMPT
    )
    report = run_eval(load_examples(args.data), prompt)
    output = Path(args.out) if args.out else Path(
        f"reports/eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"macro_f1: {report['macro_f1']:.4f}")
    print(f"accuracy: {report['accuracy']:.4f}")
    print(f"report: {output}")


if __name__ == "__main__":
    main()
