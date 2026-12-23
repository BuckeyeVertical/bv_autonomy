import asyncio
from abc import ABC, abstractmethod

from bv_autonomy.types import ApprovalRequest, WaypointSequence


class Gcs(ABC):
    """What a mission uses to talk to its operator.

    Reports and buttons go by name, so a mission can add its own without changing the GCS. Only the page that
    shows them has to know about them.
    """

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    def report(self, name: str, value) -> None:
        """Shows the operator the latest value of something, replacing the one before. It has to be valid JSON."""

    def report_progress(self, phase: str, route: WaypointSequence, reached: int) -> None:
        """Reports how far along a route the drone is."""
        self.report("path_progress", {
            "phase": phase,
            "completed": reached,
            "target": reached + 1 if reached < len(route) else None,
            "total": len(route),
            "segment_start": [route[reached - 1].lat, route[reached - 1].lon] if 0 < reached <= len(route) else None,
            "segment_end": [route[reached].lat, route[reached].lon] if reached < len(route) else None,
        })

    @abstractmethod
    async def ask(self, request: ApprovalRequest, timeout: float) -> bool | None:
        """Asks the operator to approve a target and returns their answer, or None if they don't answer in
        time. A timeout of 0 waits for as long as they take.
        """

    @abstractmethod
    def signal(self, name: str) -> asyncio.Event:
        """Returns the event the operator sets with the named button. Clearing it makes the button ready again."""
