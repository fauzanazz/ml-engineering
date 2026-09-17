import argparse
import json
from pathlib import Path

from .dataset import append_dedup


def harvest(
    traffic_run_path: str | Path = "artifacts/traffic_run.jsonl",
    seed_path: str | Path = "data/seed.jsonl",
) -> int:
    selected = []
    with Path(traffic_run_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            # ponytail: gold-label mismatch is the failure oracle here — simulates
            # human/production feedback; swap for a real label/logprob signal if
            # this graduates past demo.
            if row["pred"] != row["gold"] or row["pred"] == "lainnya":
                selected.append({"message": row["message"], "label": row["gold"]})
    return append_dedup(seed_path, selected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest failed traced traffic.")
    parser.add_argument("--traffic-run", default="artifacts/traffic_run.jsonl")
    parser.add_argument("--seed", default="data/seed.jsonl")
    args = parser.parse_args()

    count = harvest(args.traffic_run, args.seed)
    print(f"harvested {count} cases into {args.seed}")


if __name__ == "__main__":
    main()
