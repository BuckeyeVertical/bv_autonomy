"""Holds the newest of something that arrives faster than it's used."""

import asyncio


class Newest:
    """Keeps only the last item put in, so whoever reads it is never behind.

    One reader takes items, each of them once. Any number of others can wait for the next item without taking it.
    `count` is how many have been put in so far.
    """

    def __init__(self):
        self.count = 0
        self._item = None
        self._taken = True
        self._arrival = asyncio.Event()

    def put(self, item) -> None:
        """Replaces whatever is there."""
        self.count += 1
        self._item, self._taken = item, False
        self._arrival.set()
        self._arrival = asyncio.Event()

    def clear(self) -> None:
        """Forgets whatever is there."""
        self._item, self._taken = None, True

    async def take(self, timeout: float | None = None):
        """Returns the newest item not taken before, or None if none arrives within the timeout."""
        if self._taken:
            await self.next(timeout)
        if self._taken:
            return None
        self._taken = True
        return self._item

    async def next(self, timeout: float | None = None):
        """Returns the next item to arrive without taking it, or None if none arrives within the timeout.

        asyncio.wait_for would be shorter, but on Python 3.10, which the Jetson has, it can ignore being
        cancelled.
        """
        waiting = asyncio.ensure_future(self._arrival.wait())
        try:
            arrived, _ = await asyncio.wait({waiting}, timeout=timeout)
        finally:
            waiting.cancel()
        return self._item if arrived else None
