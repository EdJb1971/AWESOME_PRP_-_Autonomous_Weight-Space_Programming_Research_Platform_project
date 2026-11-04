"""Process-wide service singletons with a single reset point.

Every ``get_*()`` service accessor is decorated with ``@singleton``: the first call
builds the instance, later calls return it. ``reset_singletons()`` drops them all,
so tests (and future reload paths) get a fresh, consistent object graph.
"""
import functools
from typing import Callable, List, TypeVar

T = TypeVar("T")

_registry: List[Callable[..., object]] = []


def singleton(factory: Callable[[], T]) -> Callable[[], T]:
    cached = functools.cache(factory)
    _registry.append(cached)
    return cached


def reset_singletons() -> None:
    for cached in _registry:
        cached.cache_clear()  # type: ignore[attr-defined]
