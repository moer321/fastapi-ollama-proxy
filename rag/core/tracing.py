from __future__ import annotations

from typing import Any, Callable

try:
    from langsmith import traceable as _traceable
except ImportError:
    _traceable = None


def traceable(*args: Any, **kwargs: Any) -> Callable:
    def decorator(fn: Callable) -> Callable:
        if _traceable is None:
            return fn
        return _traceable(*args, **kwargs)(fn)
    return decorator
