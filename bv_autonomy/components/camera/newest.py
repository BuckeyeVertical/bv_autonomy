"""Holds the newest of something that arrives faster than it's used."""

import asyncio


class Newest:
    """Keeps only the last item put in, so whoever takes from it is never behind."""

    def __init__(self):
        self._item = None
        self._arrived = asyncio.Event()

    def put(self, item) -> None:
        """Replaces whatever is there."""
        self._item = item
        self._arrived.set()

    def clear(self) -> None:
        """Forgets whatever is there."""
        self._item = None
        self._arrived.clear()

    async def take(self, timeout: float | None = None):
        """Returns the newest item not taken before, or None if none arrives within the timeout.

        asyncio.wait_for would be shorter, but on Python 3.10, which the Jetson has, it can ignore being
        cancelled.
        """
        waiting = asyncio.ensure_future(self._arrived.wait())
        try:
            await asyncio.wait({waiting}, timeout=timeout)
        finally:
            waiting.cancel()
        if not self._arrived.is_set():
            return None
        self._arrived.clear()
        return self._item
