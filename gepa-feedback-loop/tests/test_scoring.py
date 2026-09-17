from gepa_feedback_loop.labels import parse_label
from gepa_feedback_loop.scoring import macro_f1, score_case


def test_parse_label() -> None:
    assert parse_label("Kategori: TRANSFER.") == "transfer"
    assert parse_label("halo apa kabar") == "lainnya"


def test_score_case_feedback() -> None:
    data = {"input": "x", "additional_context": {}, "answer": "transfer"}
    assert score_case(data, "transfer").score == 1.0
    wrong = score_case(data, "keluhan")
    assert wrong.score == 0.0
    assert wrong.feedback


def test_macro_f1() -> None:
    assert macro_f1([("transfer", "transfer"), ("keluhan", "transfer")]) < 1.0
    assert macro_f1([("transfer", "transfer"), ("keluhan", "keluhan")]) == 1.0
