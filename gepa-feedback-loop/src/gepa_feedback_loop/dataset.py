import json
import random
from pathlib import Path


def load_examples(path: str | Path) -> list[dict]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"dataset not found: {source}")

    examples = []
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                examples.append(
                    {
                        "input": row["message"],
                        "additional_context": {},
                        "answer": row["label"],
                    }
                )
    return examples


def split(
    examples: list[dict], val_frac: float = 0.3, seed: int = 0
) -> tuple[list[dict], list[dict]]:
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    val_size = int(len(shuffled) * val_frac)
    return shuffled[val_size:], shuffled[:val_size]


def append_dedup(path: str | Path, rows: list[dict]) -> int:
    target = Path(path)
    existing = set()
    if target.exists():
        with target.open(encoding="utf-8") as handle:
            existing = {
                json.loads(line)["message"] for line in handle if line.strip()
            }

    new_rows = []
    for row in rows:
        if row["message"] not in existing:
            new_rows.append({"message": row["message"], "label": row["label"]})
            existing.add(row["message"])

    if new_rows:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            for row in new_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(new_rows)
