from collections.abc import Callable, Sequence

import logfire

from .labels import parse_label
from .llm import task_lm
from .obs import init_observability


def classify(
    system_prompt: str,
    message: str,
    lm: Callable[[Sequence[dict]], str] = task_lm,
) -> str:
    init_observability()
    with logfire.span("classify", message=message) as span:
        raw = lm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ]
        )
        label = parse_label(raw)
        span.set_attribute("predicted", label)
        return label
