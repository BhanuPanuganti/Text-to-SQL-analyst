"""Which conversations are alive, and a cap on how many are kept in memory."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class UnknownConversation(KeyError):
    """Never existed, or was dropped to make room (or by a restart)."""


class Conversations:
    """Least-recently-used conversations are forgotten once there are ``limit`` of them.

    The graph keeps each conversation's state in memory, so a public server would
    otherwise grow forever. One conversation handles one request at a time.
    """

    def __init__(self, forget: Callable[[str], None], limit: int = 200) -> None:
        self._forget = forget
        self._limit = limit
        self._locks: OrderedDict[str, threading.Lock] = OrderedDict()
        self._guard = threading.Lock()

    def __len__(self) -> int:
        return len(self._locks)

    def start(self, thread_id: str) -> None:
        with self._guard:
            self._locks[thread_id] = threading.Lock()
            idle = [t for t, lock in self._locks.items() if t != thread_id and not lock.locked()]
            for old in idle[: max(0, len(self._locks) - self._limit)]:
                del self._locks[old]
                self._forget(old)

    @contextmanager
    def use(self, thread_id: str) -> Iterator[None]:
        with self._guard:
            lock = self._locks.get(thread_id)
            if lock is None:
                raise UnknownConversation(thread_id)
            self._locks.move_to_end(thread_id)
        with lock:
            yield
