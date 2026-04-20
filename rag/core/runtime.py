from __future__ import annotations

import os
from time import perf_counter
from typing import Any, Callable, TypeVar


T = TypeVar("T")


def get_env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def get_fast_model(default_model: str) -> str:
    """
    分层模型选择：
    1. 先看显式指定的 rewrite / critic 模型
    2. 再看统一的 fast model
    3. 最后回退到主回答模型
    """
    return get_env("OLLAMA_FAST_MODEL", default_model) or default_model


def get_rewrite_model(default_model: str, override: str = "") -> str:
    explicit = (override or "").strip()
    if explicit:
        return explicit
    return get_env("OLLAMA_REWRITE_MODEL", get_fast_model(default_model)) or default_model


def get_critic_model(default_model: str, override: str = "") -> str:
    explicit = (override or "").strip()
    if explicit:
        return explicit
    return get_env("OLLAMA_CRITIC_MODEL", get_fast_model(default_model)) or default_model


def measure_step(
    step_name: str,
    timings: dict[str, float],
    fn: Callable[..., T],
    *args: Any,
    **kwargs: Any,
) -> T:
    started = perf_counter()
    result = fn(*args, **kwargs)
    timings[step_name] = round(perf_counter() - started, 4)
    return result
