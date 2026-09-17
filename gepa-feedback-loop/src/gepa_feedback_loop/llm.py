from collections.abc import Sequence
import re
import time

from openai import APIConnectionError, OpenAI, RateLimitError

from .config import Settings
from .obs import init_observability

_client: OpenAI | None = None
_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
    return _settings


def get_client() -> OpenAI:
    global _client
    if _client is None:
        init_observability()
        settings = get_settings()
        _client = OpenAI(
            base_url=settings.base_url, api_key=settings.api_key, max_retries=0
        )
    return _client

def _complete(*, model: str, messages: list[dict], temperature: float) -> str:
    for attempt in range(10):
        try:
            response = get_client().chat.completions.create(
                model=model, messages=messages, temperature=temperature
            )
            return response.choices[0].message.content or ""
        except RateLimitError as error:
            if attempt == 9:
                raise
            match = re.search(r"retry in ([\d.]+)s", str(error), re.IGNORECASE)
            time.sleep(float(match.group(1)) + 1 if match else 2**attempt)
        except APIConnectionError:
            if attempt == 9:
                raise
            time.sleep(min(2**attempt, 30))
    raise AssertionError("unreachable")


def task_lm(messages: Sequence[dict]) -> str:
    settings = get_settings()
    return _complete(
        model=settings.model, messages=list(messages), temperature=0
    )


def reflection_lm(prompt: str | list[dict]) -> str:
    settings = get_settings()
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    return _complete(
        model=settings.reflection_model, messages=messages, temperature=1.0
    )
