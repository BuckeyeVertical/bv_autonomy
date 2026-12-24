import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict

from bv_autonomy.types import Answer, ApprovalRequest, Screen, WaypointSequence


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

    def report_progress(self, phase: str, route: WaypointSequence, reached: int, speed: float) -> None:
        """Reports how many points of a route the drone has reached, and how fast it's meant to fly it."""
        self.report("path_progress", {
            "phase": phase,
            "route": [asdict(point) for point in route],
            "completed": reached,
            "speed": speed,
        })

    @abstractmethod
    async def ask(self, requests: Sequence[ApprovalRequest], timeout: float,
                  rejected: Sequence[ApprovalRequest] = ()) -> Answer | None:
        """Shows the operator a list of targets and returns the first answer they give about one, or None if
        they don't give one in time. A timeout of 0 waits for as long as they take.

        They can also look through the ones they rejected before, and take one of those back. They see both lists
        as they are at each moment, so a mission can add targets while it waits.
        """

    @abstractmethod
    def signal(self, name: str) -> asyncio.Event:
        """Returns the event the operator sets with the named button. Clearing it makes the button ready again."""

    @abstractmethod
    def screen(self) -> Screen | None:
        """Returns everything the operator is shown at the moment, or None if there's no operator."""
