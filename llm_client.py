"""Reliable chat-completion client around mock_llm.py with live-mode switch."""

import os
import time
import requests
import mock_llm

MODEL_NAME = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

STATS = {
    "post_calls": 0,
    "rate_limits": 0,
    "last_finish_reason": None,
}


def reset_stats() -> None:
    """Reset local call and retry counters."""
    STATS["post_calls"] = 0
    STATS["rate_limits"] = 0
    STATS["last_finish_reason"] = None


def _build_headers() -> dict:
    """Build Authorization and Content-Type headers from environment or offline default."""
    live = os.environ.get("LLM_MODE", "").strip().lower() == "live"
    if live:
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "LLM_MODE=live requires OPENROUTER_API_KEY or OPENAI_API_KEY in the environment."
            )
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY", "offline-mock-key")
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _send_post(url: str, headers: dict, payload: dict):
    """Dispatch POST to requests.post when LLM_MODE=live, else mock_llm.post."""
    STATS["post_calls"] += 1
    if os.environ.get("LLM_MODE", "").strip().lower() == "live":
        return requests.post(url, headers=headers, json=payload, timeout=30)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 300,
) -> str:
    """Call chat completion API with exponential backoff on HTTP 429 and strict error handling."""
    url = os.environ.get("LLM_URL", mock_llm.URL)
    headers = _build_headers()
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        resp = _send_post(url, headers, payload)
        status = resp.status_code

        if status == 200:
            body = resp.json()
            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason")
            STATS["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                print(
                    f"[llm_client] Note: finish_reason='length' (output truncated at max_tokens={max_tokens})."
                )
            return choice["message"]["content"]

        if status == 429:
            STATS["rate_limits"] += 1
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError("Rate limit exceeded (HTTP 429) after 3 retries.")

        if status in (400, 401, 404):
            raise RuntimeError(f"Non-retryable client error HTTP {status}: {resp.text}")

        raise RuntimeError(f"Unexpected HTTP {status}: {resp.text}")

    raise RuntimeError("Exhausted retries unexpectedly.")
