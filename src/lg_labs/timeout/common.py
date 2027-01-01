"""Shared helpers: build a client against the local server and time one call."""

import os
import time

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

from langchain_openai import ChatOpenAI

KEY = "placeholder-api-key-0001"


def make_llm(server, **kwargs) -> ChatOpenAI:
    return ChatOpenAI(
        model="fake-model", base_url=server.base_url, api_key=KEY, **kwargs
    )


def timed(call):
    """Run `call()` and return (elapsed_seconds, 'ok' or the exception class name)."""
    start = time.perf_counter()
    try:
        call()
        outcome = "ok"
    except Exception as exc:
        outcome = type(exc).__name__
    return time.perf_counter() - start, outcome


def half(seconds: float) -> float:
    """Round to the nearest half second so jitter does not make recorded output unstable."""
    return round(seconds * 2) / 2
