import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_MAX_STEPS = 5
DEFAULT_PROJECT = "eighth-task-agents"


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_base_url: str | None
    openai_model: str
    langsmith_tracing: bool
    langsmith_api_key: str | None
    langsmith_project: str
    max_steps: int


def _optional(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


def get_settings() -> Settings:
    load_dotenv(override=False)
    raw_steps = os.getenv("MAX_STEPS", "").strip()
    try:
        max_steps = int(raw_steps) if raw_steps else DEFAULT_MAX_STEPS
    except ValueError as error:
        raise ValueError("MAX_STEPS должен быть целым числом.") from error
    if max_steps < 1:
        raise ValueError("MAX_STEPS должен быть больше нуля.")
    return Settings(
        openai_api_key=_optional("OPENAI_API_KEY"),
        openai_base_url=_optional("OPENAI_BASE_URL"),
        openai_model=os.getenv("OPENAI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        langsmith_tracing=os.getenv("LANGSMITH_TRACING", "false").strip().lower() == "true",
        langsmith_api_key=_optional("LANGSMITH_API_KEY"),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", DEFAULT_PROJECT).strip()
        or DEFAULT_PROJECT,
        max_steps=max_steps,
    )
