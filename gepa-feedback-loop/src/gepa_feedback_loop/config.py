import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    reflection_model: str

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("set LLM_API_KEY (or GEMINI_API_KEY)")
        return cls(
            base_url=os.environ.get(
                "LLM_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
            api_key=api_key,
            model=os.environ.get("LLM_MODEL", "gemini-2.5-flash"),
            reflection_model=os.environ.get("REFLECTION_MODEL", "gemini-2.5-pro"),
        )
