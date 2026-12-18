"""Hosted language models, through any OpenAI-compatible chat API (Groq by default)."""

from __future__ import annotations

from collections.abc import Iterator

from voicerag.config import Settings
from voicerag.generation import GenerationError, Generator
from voicerag.limits import APP_LIMIT_MESSAGE, AppBudget
from voicerag.providers import PROVIDER_ERRORS, explain_error, make_client

# Groq counts the requested maximum against its 8,000 tokens a minute, so these are no larger than needed.
ANSWER_TOKENS = 1500
REWRITE_TOKENS = 400


class ApiChatModel:
    def __init__(
        self, model: str, client, max_tokens: int = ANSWER_TOKENS, temperature: float = 0.1, budget: AppBudget | None = None
    ) -> None:
        self.model = model
        self._client = client
        self._budget = budget  # each request takes one; none are sent once it is used up
        self._options: dict = {"model": model, "temperature": temperature, "max_completion_tokens": max_tokens}
        if "gpt-oss" in model:  # reasoning uses the same token budget as the answer
            self._options["reasoning_effort"] = "low"

    def _spend(self) -> None:
        if self._budget is not None and not self._budget.take():
            raise GenerationError(APP_LIMIT_MESSAGE)

    def complete(self, messages: list[dict]) -> str:
        self._spend()
        try:
            response = self._client.chat.completions.create(messages=messages, **self._options)
        except PROVIDER_ERRORS as exc:
            raise self._error(exc) from exc
        if not response.choices:
            return ""
        return response.choices[0].message.content or ""

    def stream(self, messages: list[dict]) -> Iterator[tuple[str, str]]:
        self._spend()
        try:
            for event in self._client.chat.completions.create(messages=messages, stream=True, **self._options):
                if not event.choices:  # for example a final usage report
                    continue
                delta = event.choices[0].delta
                if getattr(delta, "reasoning", None):
                    yield "thinking", ""
                if delta.content:
                    yield "token", delta.content
        except PROVIDER_ERRORS as exc:
            raise self._error(exc) from exc

    def _error(self, exc: Exception) -> GenerationError:
        return GenerationError(explain_error(exc, "answer", self.model))


def list_chat_models(settings: Settings, client=None) -> list[str]:
    """Chat models the key can use. Raises one of PROVIDER_ERRORS if the service can't be reached."""
    client = client or make_client(settings.llm_base_url, settings.llm_api_key, timeout=10)
    # Groq lists speech, moderation and very small models too; none of them can hold our prompt
    # (about 4,000 tokens plus the answer), so context size separates them from the chat models.
    return sorted(
        m.id for m in client.models.list().data
        if (getattr(m, "context_window", None) or 0) >= 8192 and "safeguard" not in m.id
    )


def make_generator(settings: Settings, model: str | None = None, budget: AppBudget | None = None) -> Generator:
    if not settings.llm_api_key:
        raise GenerationError("The answer service isn't configured (see .env.example).")
    client = make_client(settings.llm_base_url, settings.llm_api_key)
    return Generator(
        ApiChatModel(model or settings.llm_model, client, budget=budget),
        ApiChatModel(settings.rewrite_model, client, max_tokens=REWRITE_TOKENS, temperature=0, budget=budget),
    )
