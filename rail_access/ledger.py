"""Timestamped shift history with inclusive effective-cutoff queries."""
from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from .topology import Isolation


class Signal(str, Enum):
    UNKNOWN = 'unknown'
    VERIFIED = 'verified'
    FAILED = 'failed'


@dataclass
class SectionStatus:
    signal: Signal = Signal.UNKNOWN
    pending_handover: set[str] = field(default_factory=set)
    restored: bool = False


@dataclass
class Snapshot:
    permits: dict = field(default_factory=dict)
    transfers: dict = field(default_factory=dict)
    isolation: dict[str, Isolation] = field(default_factory=dict)
    sections: dict[str, SectionStatus] = field(default_factory=dict)
    reservations: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Event:
    sequence: int
    at: datetime
    action: str
    subject: tuple[str, ...]
    evidence: str | None = None


def check_time(at):
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError('effective time must be a timezone-aware datetime')


class Ledger:
    def __init__(self, initial):
        self._times = []
        self._events = []
        self._states = [deepcopy(initial)]

    def record(self, at, action, subject, evidence, state):
        check_time(at)
        if self._times and at < self._times[-1]:
            raise ValueError('effective time precedes the latest event')
        saved = deepcopy(state)
        self._events.append(Event(len(self._events) + 1, at, action, subject, evidence))
        self._times.append(at)
        self._states.append(saved)

    @property
    def latest(self):
        return self._times[-1] if self._times else None

    def _end(self, cutoff):
        if cutoff is None:
            return len(self._times)
        check_time(cutoff)
        return bisect_right(self._times, cutoff)

    def snapshot(self, cutoff=None):
        return deepcopy(self._states[self._end(cutoff)])

    def events(self, cutoff=None):
        return tuple(self._events[:self._end(cutoff)])
