"""The one place that talks to hosted AI services: client creation and readable errors."""

from __future__ import annotations

import logging
from urllib.parse import urlsplit

import httpx2 as httpx  # the HTTP library the openai package uses; its errors can surface while streaming
import openai

logger = logging.getLogger(__name__)

PROVIDER_ERRORS = (openai.OpenAIError, httpx.HTTPError)


def make_client(base_url: str, api_key: str, timeout: float = 30) -> openai.OpenAI:
    """Client for any OpenAI-compatible API. Retries brief failures twice, respecting Retry-After."""
    return openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)


def provider_name(base_url: str) -> str:
    """Company name to show in privacy notes."""
    host = urlsplit(base_url).hostname or "a hosted service"
    return {"api.groq.com": "Groq", "api.cloudflare.com": "Cloudflare"}.get(host, host)


def explain_error(exc: Exception, service: str, model: str) -> str:
    """A message that is safe to show to users: provider text can contain keys, URLs or account details."""
    status = getattr(exc, "status_code", None)
    logger.warning("%s call failed: %s (HTTP %s, model %s)", service, type(exc).__name__, status, model)
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return f"The {service} service rejected the app's API key. The app's owner needs to check its configuration."
    if isinstance(exc, openai.RateLimitError):
        # Groq says "per day" in the message; Cloudflare uses error code 3036 for its daily allowance.
        details = str(exc).lower()
        if "per day" in details or "3036" in details or "daily" in details:
            logger.warning("%s: the provider's daily quota is used up", service)  # for the owner, not for visitors
            return f"The {service} service isn't available right now. It should be back within a day."
        return f"The {service} service is busy or its per-minute limit was reached. Wait a minute and try again."
    if isinstance(exc, (openai.NotFoundError, openai.BadRequestError)) and "model" in str(exc).lower():
        return f"The {service} service could not use the model '{model}'."
    if isinstance(exc, openai.NotFoundError):  # Cloudflare's answer when the account ID is wrong
        return (
            f"The {service} service's address was not found. "
            "The app's owner needs to check its configuration, such as the account ID."
        )
    if status == 413:
        return f"The request was too large for the {service} service."
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return f"The {service} service took too long to respond. Please try again."
    if isinstance(exc, (openai.APIConnectionError, httpx.HTTPError)):
        return f"The {service} service could not be reached. Please try again in a moment."
    return f"The {service} service returned an error. Please try again in a moment."
