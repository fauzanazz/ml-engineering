import re

from gepa.adapters.default_adapter.default_adapter import EvaluationResult

from .labels import LABELS, LABEL_SET, parse_label


def score_case(data: dict, response: str) -> EvaluationResult:
    pred = parse_label(response)
    gold = data["answer"]
    score = 1.0 if pred == gold else 0.0
    if score:
        feedback = f"Benar: '{pred}'."
    else:
        feedback = (
            f'Salah. Pesan: "{data["input"]}". Model menjawab \'{pred}\' '
            f"tetapi label benar '{gold}'. Perjelas aturan yang membedakan "
            f"'{pred}' dan '{gold}'."
        )
        tokens = set(re.findall(r"[a-z_]+", response.lower()))
        if not tokens.intersection(LABEL_SET):
            feedback += (
                " Jawaban tidak berformat kategori tunggal; wajibkan output hanya "
                "satu kata kategori."
            )
    return EvaluationResult(score=score, feedback=feedback, objective_scores=None)


def macro_f1(rows: list[tuple[str, str]]) -> float:
    if not rows:
        return 0.0

    active_labels = [
        label
        for label in LABELS
        if any(pred == label or gold == label for pred, gold in rows)
    ]
    total = 0.0
    for label in active_labels:
        tp = sum(pred == label and gold == label for pred, gold in rows)
        fp = sum(pred == label and gold != label for pred, gold in rows)
        fn = sum(pred != label and gold == label for pred, gold in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return total / len(active_labels)


def confusion(rows: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    counts = {gold: {pred: 0 for pred in LABELS} for gold in LABELS}
    for pred, gold in rows:
        counts[gold][pred] += 1
    return counts
