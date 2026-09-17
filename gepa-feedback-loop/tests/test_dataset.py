import json
from pathlib import Path

from gepa_feedback_loop.dataset import append_dedup, load_examples, split


def test_load_examples_shape(tmp_path: Path) -> None:
    source = tmp_path / "rows.jsonl"
    source.write_text(
        json.dumps({"message": "halo", "label": "lainnya"}) + "\n",
        encoding="utf-8",
    )
    assert load_examples(source) == [
        {"input": "halo", "additional_context": {}, "answer": "lainnya"}
    ]


def test_append_dedup(tmp_path: Path) -> None:
    target = tmp_path / "rows.jsonl"
    target.write_text(
        json.dumps({"message": "lama", "label": "lainnya"}) + "\n",
        encoding="utf-8",
    )
    count = append_dedup(
        target,
        [
            {"message": "lama", "label": "lainnya"},
            {"message": "baru", "label": "transfer"},
        ],
    )
    assert count == 1
    assert [row["input"] for row in load_examples(target)] == ["lama", "baru"]


def test_split_is_deterministic() -> None:
    examples = [{"input": str(index)} for index in range(10)]
    assert split(examples, seed=7) == split(examples, seed=7)
