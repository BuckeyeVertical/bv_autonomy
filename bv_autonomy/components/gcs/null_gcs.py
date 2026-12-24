"""GCS for missions flown without an operator: nobody answers and no button is ever pressed."""

import asyncio
from collections.abc import Sequence

from bv_autonomy.components.gcs.base import Gcs
from bv_autonomy.types import Answer, ApprovalRequest, Screen


class NullGcs(Gcs):
    def __init__(self):
        self._signals: dict[str, asyncio.Event] = {}

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def report(self, name: str, value) -> None:
        pass

    async def ask(self, requests: Sequence[ApprovalRequest], timeout: float,
                  rejected: Sequence[ApprovalRequest] = ()) -> Answer | None:
        return None

    def signal(self, name: str) -> asyncio.Event:
        return self._signals.setdefault(name, asyncio.Event())

    def screen(self) -> Screen | None:
        return None
