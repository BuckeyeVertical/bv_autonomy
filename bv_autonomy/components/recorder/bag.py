"""Reads the flights McapRecorder wrote, even one that was cut off by a crash."""

import contextlib
import json
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from mcap.exceptions import McapError
from mcap.reader import NonSeekingReader, make_reader
from mcap.writer import MCAP0_MAGIC


@dataclass(frozen=True)
class BagMessage:
    """One thing a flight recorded, and when, in seconds since 1970."""

    topic: str
    time: float
    data: bytes

    def value(self):
        """Returns what was recorded."""
        return json.loads(self.data)


class Bag:
    """One recorded flight."""

    def __init__(self, path: Path):
        self._path = Path(path)
        with open(self._path, "rb") as file:
            file.seek(-len(MCAP0_MAGIC), 2)
            self.finished = file.read() == MCAP0_MAGIC

    def about(self) -> dict[str, str]:
        """Returns what the recorder wrote about the flight when it started."""
        with open(self._path, "rb") as file:
            return next(NonSeekingReader(file).iter_metadata()).metadata

    def messages(self, topics: Sequence[str] | None = None, start: float = 0.0) -> Iterator[BagMessage]:
        """Yields what was recorded from a time on, in order, under some topics or all of them.

        One that was cut off comes in the order it was written, up to where it was cut.
        """
        cut_off = contextlib.nullcontext() if self.finished else contextlib.suppress(McapError, struct.error)
        with open(self._path, "rb") as file, cut_off:
            reader = make_reader(file) if self.finished else NonSeekingReader(file)
            messages = reader.iter_messages(topics, starting_at=int(start * 1e9), log_time_order=self.finished)
            for _, channel, message in messages:
                yield BagMessage(channel.topic, message.log_time / 1e9, message.data)
