from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from threading import Lock
from typing import Callable, Generic, TypeVar


T = TypeVar("T")


class SimpleMemoryCache(Generic[T]):
    def __init__(self, maxsize: int = 128):
        self.maxsize = maxsize
        self._cache: OrderedDict[tuple, T] = OrderedDict()
        self._lock = Lock()

    def get_or_set(self, key: tuple, builder: Callable[[], T]) -> T:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return deepcopy(self._cache[key])

        value = builder()

        with self._lock:
            self._cache[key] = deepcopy(value)
            self._cache.move_to_end(key)
            while len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)

        return deepcopy(value)
