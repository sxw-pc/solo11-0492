"""Crew footprints and the observable lifecycle of a maintenance permit."""
from dataclasses import dataclass, field
from enum import Enum


class CrewPhase(str, Enum):
    RESERVED = 'reserved'
    ON_SITE = 'on_site'
    CLEARED = 'cleared'


class PermitPhase(str, Enum):
    GRANTED = 'granted'
    ACTIVE = 'active'
    HANDOVER = 'handover'
    CLEARED = 'cleared'


def inventory(items):
    result = dict(items)
    if any(not key or type(count) is not int or count <= 0 for key, count in result.items()):
        raise ValueError('tool counts must be positive integers')
    return result


@dataclass
class Crew:
    sections: frozenset[str]
    tools: dict[str, int] = field(default_factory=dict)
    phase: CrewPhase = field(default=CrewPhase.RESERVED, init=False)
    issued: tuple[tuple[str, str], ...] = field(default=(), init=False)

    def __post_init__(self):
        self.sections = frozenset(self.sections)
        self.tools = inventory(self.tools)
        if not self.sections:
            raise ValueError('crew footprint cannot be empty')

    @property
    def issued_tools(self):
        """The physical slots this crew holds: category -> serials."""
        result = {}
        for category, serial in self.issued:
            result.setdefault(category, []).append(serial)
        return {category: tuple(serials) for category, serials in result.items()}


@dataclass
class Permit:
    crews: dict[str, Crew]
    handing_over: bool = False

    @property
    def phase(self):
        if all(crew.phase == CrewPhase.CLEARED for crew in self.crews.values()):
            return PermitPhase.CLEARED
        if self.handing_over:
            return PermitPhase.HANDOVER
        if any(crew.phase == CrewPhase.ON_SITE for crew in self.crews.values()):
            return PermitPhase.ACTIVE
        return PermitPhase.GRANTED

    @property
    def footprint(self):
        return frozenset(section for crew in self.crews.values()
                         if crew.phase != CrewPhase.CLEARED for section in crew.sections)

    @property
    def occupied(self):
        return frozenset(section for crew in self.crews.values()
                         if crew.phase == CrewPhase.ON_SITE for section in crew.sections)
