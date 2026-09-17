import re

LABELS: list[str] = [
    "transfer",
    "cek_saldo",
    "tagihan",
    "keluhan",
    "penipuan",
    "lainnya",
]
LABEL_SET = set(LABELS)


def parse_label(raw: str) -> str:
    """Return the first valid category in an LLM response."""
    text = re.sub(r"^\s*(?:label|kategori)\s*:\s*", "", raw.lower())
    return next((token for token in re.findall(r"[a-z_]+", text) if token in LABEL_SET), "lainnya")
