"""Directed pedestrian walkways and confirmed joint evacuation arrangements.

This is the optional walk layer of an offline :class:`rail_access.shift.Shift`
drill.  The configuration is purely local data:

* every :class:`WalkEdge` is directed and is paired with exactly one track
  section (``section``);
* every exit node has a simultaneous-person capacity;
* every walk crew has a start node and a headcount;
* a :class:`WalkRoute` is one crew's complete, continuous directed route from
  its start to one exit, carrying that crew's field confirmation credential.

The Shift asks :class:`rail_access.topology.Topology.conflicts` whether a walk
edge's paired section clashes with the vehicle's *actual* footprint (shared
section, isolation zone or protection boundary).  This module never invents
routes: it only validates routes that were explicitly confirmed.
"""
from dataclasses import dataclass, field
from typing import Iterable, Mapping


@dataclass(frozen=True)
class WalkEdge:
    """A directed pedestrian edge; ``section`` is the track section beside it."""

    edge_id: str
    source: str
    target: str
    section: str

    def __post_init__(self):
        for field_name, value in (
            ('edge_id', self.edge_id),
            ('source', self.source),
            ('target', self.target),
            ('section', self.section),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'walk edge {field_name} is required')


@dataclass(frozen=True)
class WalkCrewSpec:
    """A walk crew's starting node and its headcount."""

    start: str
    size: int

    def __post_init__(self):
        if not isinstance(self.start, str) or not self.start.strip():
            raise ValueError('walk crew start is required')
        if type(self.size) is not int or self.size <= 0:
            raise ValueError('walk crew headcount must be a positive integer')


@dataclass(frozen=True)
class WalkRoute:
    """One crew's complete confirmed evacuation route.

    ``edges`` are ``WalkEdge`` ids in travel order: the first edge leaves the
    crew's configured start, consecutive edges join head-to-tail, and the last
    edge ends at ``exit``.  ``credential`` is the field confirmation evidence
    given by that crew for exactly this route.
    """

    crew: str
    edges: tuple[str, ...]
    exit: str
    credential: str

    def __post_init__(self):
        if not isinstance(self.crew, str) or not self.crew.strip():
            raise ValueError('route crew is required')
        edges = tuple(self.edges)
        if not edges:
            raise ValueError('a walk route must contain at least one edge')
        if any(not isinstance(edge_id, str) or not edge_id.strip() for edge_id in edges):
            raise ValueError('route edge ids must be non-empty strings')
        if not isinstance(self.exit, str) or not self.exit.strip():
            raise ValueError('route exit is required')
        if not isinstance(self.credential, str) or not self.credential.strip():
            raise ValueError('field confirmation credential is required')
        object.__setattr__(self, 'edges', edges)


@dataclass(frozen=True)
class WalkPath:
    """A simple directed path from a crew start to a configured exit."""

    edges: tuple[str, ...]
    exit: str


@dataclass
class ArrangementRecord:
    """A jointly confirmed whole arrangement (one route per covered crew)."""

    arrangement_id: str
    routes: dict[str, WalkRoute]
    linked_from: str | None = None
    evidence: str | None = None


@dataclass
class WalkBook:
    """Walk state carried inside a :class:`rail_access.ledger.Snapshot`."""

    network: 'WalkNetwork | None' = None
    arrangements: dict[str, ArrangementRecord] = field(default_factory=dict)
    active_id: str | None = None


@dataclass(frozen=True)
class RouteView:
    """Public read model for one crew's route in the current arrangement."""

    crew: str
    edges: tuple[str, ...]
    sections: tuple[str, ...]
    exit: str
    size: int
    credential: str
    available: bool
    conflicts: tuple[str, ...]


@dataclass(frozen=True)
class JointArrangement:
    """The executable joint arrangement currently in force at a cutoff."""

    arrangement_id: str
    routes: tuple[RouteView, ...]
    capacities: Mapping[str, int]
    loads: Mapping[str, int]
    footprint: frozenset[str]
    feasible: bool


@dataclass(frozen=True)
class WalkEdgeStatus:
    """Availability of a single walk edge against a vehicle footprint."""

    edge_id: str
    section: str
    footprint: tuple[str, ...]
    available: bool
    conflicts: tuple[str, ...]


class WalkNetwork:
    """Immutable directed pedestrian graph with exit capacities and crew specs."""

    def __init__(
        self,
        edges: Iterable[WalkEdge],
        exits: Mapping[str, int],
        crews: Mapping[str, WalkCrewSpec],
    ):
        self._edges: dict[str, WalkEdge] = {}
        for edge in edges:
            if not isinstance(edge, WalkEdge):
                raise TypeError('walk edges must be WalkEdge instances')
            if edge.edge_id in self._edges:
                raise ValueError(f'duplicate walk edge {edge.edge_id}')
            self._edges[edge.edge_id] = edge

        self._exits: dict[str, int] = {}
        for exit_name, capacity in exits.items():
            if not isinstance(exit_name, str) or not exit_name.strip():
                raise ValueError('exit name is required')
            if type(capacity) is not int or capacity <= 0:
                raise ValueError(f'exit capacity for {exit_name} must be a positive integer')
            if exit_name in self._exits:
                raise ValueError(f'duplicate exit {exit_name}')
            self._exits[exit_name] = capacity

        self._crews: dict[str, WalkCrewSpec] = {}
        for crew_name, spec in crews.items():
            if not isinstance(crew_name, str) or not crew_name.strip():
                raise ValueError('walk crew name is required')
            if not isinstance(spec, WalkCrewSpec):
                raise TypeError(f'walk crew {crew_name} needs a WalkCrewSpec')
            if crew_name in self._crews:
                raise ValueError(f'duplicate walk crew {crew_name}')
            self._crews[crew_name] = spec

        nodes = set()
        for edge in self._edges.values():
            nodes.add(edge.source)
            nodes.add(edge.target)
        for crew_name, spec in self._crews.items():
            if spec.start not in nodes:
                raise ValueError(f'walk crew {crew_name} start {spec.start!r} is not a walk node')
        for exit_name in self._exits:
            if exit_name not in nodes:
                raise ValueError(f'exit {exit_name!r} is not a walk node')

    @property
    def edges(self) -> tuple[WalkEdge, ...]:
        return tuple(self._edges.values())

    @property
    def edge_ids(self) -> frozenset[str]:
        return frozenset(self._edges)

    @property
    def exits(self) -> Mapping[str, int]:
        return dict(self._exits)

    @property
    def exit_names(self) -> frozenset[str]:
        return frozenset(self._exits)

    @property
    def crews(self) -> Mapping[str, WalkCrewSpec]:
        return dict(self._crews)

    def edge(self, edge_id: str) -> WalkEdge:
        try:
            return self._edges[edge_id]
        except KeyError:
            raise KeyError(f'unknown walk edge {edge_id!r}') from None

    def capacity(self, exit_name: str) -> int:
        return self._exits[exit_name]

    def spec(self, crew: str) -> WalkCrewSpec:
        return self._crews[crew]

    def validate_route(self, route: WalkRoute) -> None:
        """Validate continuity, crew start and declared exit of a route."""
        spec = self._crews.get(route.crew)
        if spec is None:
            raise ValueError(f'unknown walk crew {route.crew!r}')
        if route.exit not in self._exits:
            raise ValueError(f'unknown exit {route.exit!r}')
        current = spec.start
        for edge_id in route.edges:
            edge = self._edges.get(edge_id)
            if edge is None:
                raise ValueError(f'unknown walk edge {edge_id!r}')
            if edge.source != current:
                raise ValueError(
                    f'route for crew {route.crew!r} is not continuous at edge {edge_id!r}: '
                    f'expected source {current!r}, found {edge.source!r}')
            current = edge.target
        if current != route.exit:
            raise ValueError(
                f'route for crew {route.crew!r} ends at node {current!r}, '
                f'but declares exit {route.exit!r}')

    def paths_for_crew(self, crew: str) -> tuple[WalkPath, ...]:
        """Enumerate all simple directed paths from the crew start to an exit."""
        spec = self._crews[crew]
        adjacency: dict[str, list[WalkEdge]] = {}
        for edge in self._edges.values():
            adjacency.setdefault(edge.source, []).append(edge)

        results: list[WalkPath] = []

        def visit(node: str, used: set[str], edge_ids: list[str]) -> None:
            if node in self._exits:
                results.append(WalkPath(tuple(edge_ids), node))
                return
            for edge in sorted(adjacency.get(node, ()), key=lambda item: item.edge_id):
                if edge.edge_id in used:
                    continue
                used.add(edge.edge_id)
                visit(edge.target, used, edge_ids + [edge.edge_id])
                used.discard(edge.edge_id)

        visit(spec.start, set(), [])
        return tuple(sorted(results, key=lambda path: (path.exit, path.edges)))
