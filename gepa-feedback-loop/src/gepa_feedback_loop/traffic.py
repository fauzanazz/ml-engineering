import argparse
import json
from pathlib import Path

import logfire

from .obs import init_observability
from .prompts import BASELINE_SYSTEM_PROMPT
from .task import classify

TRAFFIC_RUN_PATH = Path("artifacts/traffic_run.jsonl")


def run_traffic(traffic_path: str | Path, system_prompt: str) -> list[dict]:
    init_observability()
    rows = []
    with logfire.span("production_traffic"):
        with Path(traffic_path).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                source = json.loads(line)
                rows.append(
                    {
                        "message": source["message"],
                        "gold": source["label"],
                        "pred": classify(system_prompt, source["message"]),
                    }
                )

    TRAFFIC_RUN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRAFFIC_RUN_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate traced production traffic.")
    parser.add_argument("--data", default="data/traffic.jsonl")
    parser.add_argument("--prompt-file")
    args = parser.parse_args()

    prompt = (
        Path(args.prompt_file).read_text(encoding="utf-8")
        if args.prompt_file
        else BASELINE_SYSTEM_PROMPT
    )
    rows = run_traffic(args.data, prompt)
    correct = sum(row["pred"] == row["gold"] for row in rows)
    accuracy = correct / len(rows) if rows else 0.0
    print(f"predictions: {len(rows)}")
    print(f"withheld_accuracy: {accuracy:.4f}")
    print(f"run: {TRAFFIC_RUN_PATH}")


if __name__ == "__main__":
    main()
