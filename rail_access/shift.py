"""In-memory shift coordination for a standalone maintenance exercise."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock

from .ledger import Ledger, SectionStatus, Signal, Snapshot
from .permits import CrewPhase, Permit, PermitPhase, inventory
from .topology import Isolation
from .transfers import Transfer, TransferPhase
from .walk import (
    ArrangementRecord,
    JointArrangement,
    RouteView,
    WalkBook,
    WalkEdgeStatus,
    WalkNetwork,
    WalkRoute,
)


@dataclass(frozen=True, order=True)
class Blocker:
    code: str
    subject: str
    detail: str = ''


class Blocked(ValueError):
    def __init__(self, blockers):
        self.blockers = tuple(sorted(set(blockers)))
        super().__init__(', '.join(' '.join(filter(None, (b.code, b.subject, b.detail)))
                                   for b in self.blockers))


def require_clear(blockers):
    if blockers:
        raise Blocked(blockers)


def require_evidence(evidence):
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError('evidence is required')


class Shift:
    def __init__(self, topology, walk=None):
        self.topology = topology
        if walk is not None and not isinstance(walk, WalkNetwork):
            raise TypeError('walk must be a WalkNetwork or None')
        if walk is not None:
            # Every pedestrian edge is paired with exactly one known track section.
            for edge in walk.edges:
                topology.require(edge.section)
        self._walk_network = walk
        self._lock = RLock()
        self._ledger = Ledger(Snapshot(
            isolation=dict.fromkeys(topology.zones, Isolation.UNKNOWN),
            sections={name: SectionStatus() for name in topology.names},
            walk=WalkBook(network=walk),
        ))

    @property
    def walk_network(self):
        """The optional directed walk configuration, or ``None`` when absent."""
        return self._walk_network

    @contextmanager
    def _change(self, at, action, *subject, evidence=None):
        with self._lock:
            state = self._ledger.snapshot()
            yield state
            self._ledger.record(at, action, subject, evidence, state)

    def snapshot(self, cutoff=None):
        with self._lock:
            return self._ledger.snapshot(cutoff)

    def events(self, cutoff=None):
        with self._lock:
            return self._ledger.events(cutoff)

    # ------------------------------------------------------------------
    # Optional pedestrian evacuation arrangements
    # ------------------------------------------------------------------

    @staticmethod
    def _live_footprint(state, except_instruction=None, override=None):
        """Union of vehicle footprints at a state, honoring transfer phases.

        With ``except_instruction`` the named transfer's current footprint is
        replaced by ``override`` (used while evaluating a reroute).
        """
        footprint = frozenset()
        for key, transfer in state.transfers.items():
            if key == except_instruction and override is not None:
                footprint = footprint | override
            else:
                footprint = footprint | transfer.footprint
        return footprint

    @staticmethod
    def _crew_presence(state):
        """Map walk crew names (the permit crew keys) to their lifecycle phase."""
        presence = {}
        for permit in state.permits.values():
            for crew_name, team in permit.crews.items():
                presence[crew_name] = team.phase
        return presence

    def confirm_arrangement(self, at, arrangement_id, routes, *,
                            linked_from=None, activate=True, evidence=None):
        """Record a field-confirmed joint arrangement.

        ``routes`` maps every covered crew name to its complete :class:`WalkRoute`
        (with that crew's confirmation credential).  A ``linked_from`` package
        is a pre-confirmed paired switch: it must cover exactly the same crew
        set as the parent arrangement, so a switch can never be assembled from
        independently found per-crew detours.  Confirmation validates the walk
        geometry and credentials; capacity and vehicle-occupancy feasibility
        are evaluated at entry, dispatch and reroute.
        """
        if self._walk_network is None:
            raise ValueError('this shift has no walk network configured')
        if not isinstance(arrangement_id, str) or not arrangement_id.strip():
            raise ValueError('arrangement id is required')
        if not routes:
            raise ValueError('arrangement routes are required')
        normalized = {}
        for route in routes.values():
            if not isinstance(route, WalkRoute):
                raise TypeError('arrangement routes must be WalkRoute instances')
            self._walk_network.validate_route(route)
            normalized[route.crew] = route
        with self._change(at, 'arrangement_confirmed',
                          arrangement_id, *sorted(normalized), evidence=evidence) as state:
            book = state.walk
            if arrangement_id in book.arrangements:
                raise ValueError(f'duplicate arrangement {arrangement_id}')
            if linked_from is not None:
                parent = book.arrangements.get(linked_from)
                if parent is None:
                    raise ValueError(f'unknown linked arrangement {linked_from!r}')
                if set(parent.routes) != set(normalized):
                    raise Blocked([Blocker(
                        'linked_package_crew_mismatch', arrangement_id,
                        f'parent {linked_from} covers {sorted(parent.routes)}; '
                        f'package covers {sorted(normalized)}')])
            book.arrangements[arrangement_id] = ArrangementRecord(
                arrangement_id, normalized, linked_from=linked_from, evidence=evidence)
            if activate or book.active_id is None:
                book.active_id = arrangement_id

    def arrangement(self, cutoff=None):
        """Return the active joint arrangement at ``cutoff`` as a public view.

        The view carries each crew's complete route, exit and field credential
        plus per-edge availability against the vehicle occupancy effective at
        the cutoff and the jointly computed exit loads.  ``None`` when no walk
        network is configured or no arrangement is active.
        """
        state = self.snapshot(cutoff)
        book = state.walk
        network = book.network
        if network is None or not book.active_id:
            return None
        record = book.arrangements.get(book.active_id)
        if record is None:
            return None
        footprint = self._live_footprint(state)
        presence = self._crew_presence(state)
        blockers = self._arrangement_blockers(state, record, footprint, presence)
        route_views = []
        for crew_name, route in sorted(record.routes.items()):
            sections = tuple(network.edge(edge_id).section for edge_id in route.edges)
            reasons = set()
            for section in sections:
                for kind, value in self.topology.conflicts((section,), footprint):
                    reasons.add(f'{kind}:{value}')
            spec = network.crews.get(crew_name)
            route_views.append(RouteView(
                crew=crew_name,
                edges=tuple(route.edges),
                sections=sections,
                exit=route.exit,
                size=spec.size if spec is not None else 0,
                credential=route.credential,
                available=not reasons,
                conflicts=tuple(sorted(reasons)),
            ))
        loads = {}
        for crew_name, route in record.routes.items():
            spec = network.crews.get(crew_name)
            if spec is not None and presence.get(crew_name) == CrewPhase.ON_SITE:
                loads[route.exit] = loads.get(route.exit, 0) + spec.size
        return JointArrangement(
            arrangement_id=record.arrangement_id,
            routes=tuple(route_views),
            capacities=network.exits,
            loads=dict(sorted(loads.items())),
            footprint=frozenset(footprint),
            feasible=not blockers,
        )

    def arrangement_blockers(self, arrangement_id=None, cutoff=None, footprint=None):
        """Blockers for the active (or named) confirmed arrangement.

        ``footprint`` overrides the occupancy used for edge-conflict checks
        (e.g. the post-action footprint of a proposed dispatch).
        """
        if self._walk_network is None:
            return ()
        state = self.snapshot(cutoff)
        book = state.walk
        if arrangement_id is None:
            arrangement_id = book.active_id
        record = book.arrangements.get(arrangement_id) if arrangement_id else None
        if record is None:
            return (Blocker('arrangement_not_confirmed', arrangement_id or '-'),)
        effective = frozenset(footprint) if footprint is not None else self._live_footprint(state)
        return tuple(sorted(set(
            self._arrangement_blockers(state, record, effective))))

    def walk_assignment_blockers(self, routes, cutoff=None, footprint=None):
        """Evaluate an arbitrary whole-crew route assignment without adopting it.

        Used to prove that a piecemeal per-crew detour is infeasible (e.g. an
        exit capacity overflow).  The routes still must be geometrically valid
        and carry credentials; no confirmation state is changed.
        """
        if self._walk_network is None:
            raise ValueError('this shift has no walk network configured')
        normalized = {}
        for route in routes.values():
            if not isinstance(route, WalkRoute):
                raise TypeError('routes must be WalkRoute instances')
            self._walk_network.validate_route(route)
            normalized[route.crew] = route
        state = self.snapshot(cutoff)
        record = ArrangementRecord('candidate', normalized)
        effective = frozenset(footprint) if footprint is not None else self._live_footprint(state)
        return tuple(sorted(set(self._arrangement_blockers(state, record, effective))))

    def walk_edge_status(self, edge_id, cutoff=None, footprint=None):
        """Whether one directed walk edge is usable against vehicle occupancy."""
        if self._walk_network is None:
            raise ValueError('this shift has no walk network configured')
        edge = self._walk_network.edge(edge_id)
        if footprint is None:
            state = self.snapshot(cutoff)
            effective = self._live_footprint(state)
        else:
            effective = frozenset(footprint)
        conflicts = tuple(sorted(
            f'{kind}:{value}' for kind, value in self.topology.conflicts((edge.section,), effective)))
        return WalkEdgeStatus(
            edge_id=edge.edge_id,
            section=edge.section,
            footprint=tuple(sorted(effective)),
            available=not conflicts,
            conflicts=conflicts,
        )

    def _walk_entry_blockers(self, state, permit, crew):
        """Entry gate: a walk-configured crew needs a feasible whole arrangement."""
        book = state.walk
        network = book.network
        if network is None or crew not in network.crews:
            return ()
        record = book.arrangements.get(book.active_id) if book.active_id else None
        if record is None:
            return [Blocker('arrangement_not_confirmed', crew,
                            'no active joint evacuation arrangement')]
        blockers = []
        if crew not in record.routes:
            blockers.append(Blocker('arrangement_crew_unassigned', crew, record.arrangement_id))
        # The entering crew is on site once this entry commits; capacity counts
        # only crews actually present after the entry (reserved crews excluded).
        presence = self._crew_presence(state)
        presence[crew] = CrewPhase.ON_SITE
        footprint = self._live_footprint(state)
        blockers.extend(self._arrangement_blockers(state, record, footprint, presence))
        # The arrangement must cover every walk crew that is present afterwards.
        for crew_name in sorted(network.crews):
            if presence.get(crew_name) == CrewPhase.ON_SITE and crew_name not in record.routes:
                if not any(b.code == 'arrangement_crew_unassigned' and b.subject == crew_name
                           for b in blockers):
                    blockers.append(Blocker('arrangement_crew_unassigned', crew_name,
                                            record.arrangement_id))
        return blockers

    def _arrangement_blockers(self, state, record, footprint, presence=None):
        """Check every assigned route's edge conflicts and joint exit capacity."""
        network = state.walk.network
        if network is None:
            return []
        if presence is None:
            presence = self._crew_presence(state)
        blockers = []
        loads = {}
        for crew_name, route in sorted(record.routes.items()):
            spec = network.crews.get(crew_name)
            if spec is None:
                blockers.append(Blocker('walk_crew_not_configured', crew_name, record.arrangement_id))
                continue
            for edge_id in route.edges:
                edge = network.edge(edge_id)
                reasons = self.topology.conflicts((edge.section,), footprint)
                if reasons:
                    detail = ';'.join(f'{kind}={value}' for kind, value in sorted(reasons))
                    blockers.append(Blocker(
                        'walk_edge_conflict', edge_id,
                        f'paired section {edge.section} conflicts with vehicle footprint '
                        f'{sorted(footprint)} [{detail}]'))
            if presence.get(crew_name) == CrewPhase.ON_SITE:
                loads[route.exit] = loads.get(route.exit, 0) + spec.size
        for exit_name, load in sorted(loads.items()):
            capacity = network.exits.get(exit_name)
            if capacity is None:
                blockers.append(Blocker('walk_exit_not_configured', exit_name))
            elif load > capacity:
                blockers.append(Blocker(
                    'exit_capacity_exceeded', exit_name,
                    f'{load} persons simultaneously assigned vs exit capacity {capacity}'))
        return blockers

    def _walk_dispatch_decision(self, state, post_footprint, requested):
        """Choose the confirmed arrangement to enforce after a vehicle action.

        Returns ``(record_or_None, switched, blockers)``.  With no explicit
        arrangement the active arrangement is used when it stays feasible;
        otherwise the system may only move to a *linked* whole-package
        arrangement that every affected crew confirmed and that is feasible
        under the post-action occupancy.  It never searches for or assembles
        new per-crew routes.
        """
        book = state.walk
        network = book.network
        if network is None:
            return None, False, ()
        if requested is not None:
            record = book.arrangements.get(requested)
            if record is None:
                return None, False, [Blocker('arrangement_unknown', requested)]
            blockers = self._arrangement_blockers(state, record, post_footprint)
            return record, book.active_id != record.arrangement_id, blockers

        active = book.arrangements.get(book.active_id) if book.active_id else None
        if active is None:
            return None, False, [Blocker('arrangement_not_confirmed', 'shift')]
        active_blockers = self._arrangement_blockers(state, active, post_footprint)
        if not active_blockers:
            return active, False, ()

        linked = [record for record in book.arrangements.values()
                  if record.linked_from == active.arrangement_id]
        feasible = []
        for record in linked:
            if not self._arrangement_blockers(state, record, post_footprint):
                feasible.append(record)
        if len(feasible) == 1:
            return feasible[0], True, ()
        blockers = list(active_blockers)
        if len(feasible) > 1:
            blockers.append(Blocker(
                'arrangement_switch_ambiguous', active.arrangement_id,
                'multiple confirmed linked packages are feasible: '
                + ', '.join(sorted(record.arrangement_id for record in feasible))))
        else:
            blockers.append(Blocker(
                'no_confirmed_linked_switch', active.arrangement_id,
                'active arrangement is infeasible after the vehicle action and no '
                'jointly confirmed linked package covers the switch'))
        return None, False, blockers

    def _isolation_blockers(self, state, sections):
        zones = {self.topology.require(name).isolation_zone for name in sections}
        return [Blocker('isolation_' + state.isolation[zone].value, zone)
                for zone in zones if state.isolation[zone] != Isolation.ISOLATED]

    def _claims(self, state, sections, permit=None, transfer=None, reservations=True):
        blockers = []
        for key, candidate in state.permits.items():
            if key == permit:
                continue
            footprint = candidate.footprint if reservations else candidate.occupied
            blockers.extend(Blocker(code, key, detail)
                            for code, detail in self.topology.conflicts(sections, footprint))
        for key, candidate in state.transfers.items():
            if key != transfer:
                blockers.extend(Blocker('vehicle_channel', key, detail)
                                for _, detail in self.topology.conflicts(sections, candidate.footprint))
        return blockers

    def _evidence_blockers(self, state, sections, permit=None):
        return [Blocker('handover_evidence_missing', name, owner)
                for name, status in state.sections.items()
                if status.pending_handover and self.topology.conflicts(sections, (name,))
                for owner in status.pending_handover if owner != permit]

    @staticmethod
    def _invalidate(state, sections):
        for name in sections:
            status = state.sections[name]
            status.signal = Signal.UNKNOWN
            status.restored = False

    def observe_isolation(self, at, zone, status):
        status = Isolation(status)
        with self._change(at, 'isolation_observed', zone, status.value) as state:
            if zone not in state.isolation:
                raise ValueError(f'unknown isolation zone {zone}')
            if state.isolation[zone] != status:
                self._invalidate(state, (name for name in self.topology.names
                                         if self.topology.require(name).isolation_zone == zone))
            state.isolation[zone] = status

    def grant(self, at, permit, crews):
        crews = deepcopy(dict(crews))
        if not permit or not crews or any(not name for name in crews):
            raise ValueError('permit and named crews are required')
        if any(crew.phase != CrewPhase.RESERVED for crew in crews.values()):
            raise ValueError('new crews must be reserved')
        candidate = Permit(crews)
        with self._change(at, 'permit_granted', permit) as state:
            if permit in state.permits:
                raise ValueError(f'duplicate permit {permit}')
            require_clear(self._isolation_blockers(state, candidate.footprint)
                          + self._claims(state, candidate.footprint))
            state.permits[permit] = candidate

    def _entry_blockers(self, state, permit, crew):
        candidate = state.permits[permit]
        team = candidate.crews[crew]
        blockers = []
        if candidate.handing_over:
            blockers.append(Blocker('permit_in_handover', permit))
        if team.phase != CrewPhase.RESERVED:
            blockers.append(Blocker('crew_' + team.phase.value, crew))
        return (blockers + self._isolation_blockers(state, team.sections)
                + self._claims(state, team.sections, permit=permit)
                + self._evidence_blockers(state, team.sections, permit))

    def entry_blockers(self, permit, crew, cutoff=None):
        state = self.snapshot(cutoff)
        blockers = self._entry_blockers(state, permit, crew)
        blockers.extend(self._walk_entry_blockers(state, permit, crew))
        return tuple(sorted(set(blockers)))

    def enter(self, at, permit, crew):
        with self._change(at, 'crew_entered', permit, crew) as state:
            blockers = self._entry_blockers(state, permit, crew)
            blockers.extend(self._walk_entry_blockers(state, permit, crew))
            require_clear(blockers)
            team = state.permits[permit].crews[crew]
            team.phase = CrewPhase.ON_SITE
            self._invalidate(state, team.sections)
            for name in team.sections:
                state.sections[name].pending_handover.add(permit)

    def begin_handover(self, at, permit):
        with self._change(at, 'handover_started', permit) as state:
            candidate = state.permits[permit]
            if candidate.phase != PermitPhase.ACTIVE:
                raise Blocked([Blocker('permit_not_active', permit)])
            candidate.handing_over = True

    def clear_crew(self, at, permit, crew, returned_tools, evidence):
        require_evidence(evidence)
        returned_tools = inventory(returned_tools)
        with self._change(at, 'crew_cleared', permit, crew, evidence=evidence) as state:
            candidate = state.permits[permit]
            team = candidate.crews[crew]
            if team.phase != CrewPhase.ON_SITE:
                raise Blocked([Blocker('crew_not_on_site', crew)])
            if returned_tools != team.tools:
                raise Blocked([Blocker('tool_inventory_mismatch', crew)])
            team.phase = CrewPhase.CLEARED
            self._invalidate(state, team.sections)

    def withdraw_reservation(self, at, permit, crew, evidence):
        require_evidence(evidence)
        with self._change(at, 'reservation_withdrawn', permit, crew, evidence=evidence) as state:
            team = state.permits[permit].crews[crew]
            if team.phase != CrewPhase.RESERVED:
                raise Blocked([Blocker('crew_not_reserved', crew)])
            team.phase = CrewPhase.CLEARED

    def _dispatch_blockers(self, state, permit, route, transfer=None):
        candidate = state.permits[permit]
        blockers = self._isolation_blockers(state, route)
        if candidate.phase != PermitPhase.ACTIVE and not (
            transfer is not None and candidate.phase == PermitPhase.HANDOVER
        ):
            blockers.append(Blocker('permit_not_dispatchable', permit))
        if route[-1] not in candidate.occupied:
            blockers.append(Blocker('destination_not_occupied', route[-1], permit))
        blockers.extend(self._claims(state, route, permit=permit, transfer=transfer))
        blockers.extend(self._evidence_blockers(state, route, permit))
        return blockers

    def dispatch_blockers(self, permit, route, cutoff=None):
        route = self.topology.route(route)
        return tuple(sorted(set(self._dispatch_blockers(self.snapshot(cutoff), permit, route))))

    def dispatch(self, at, instruction, permit, route, materials, arrangement=None):
        route = self.topology.route(route)
        if not instruction or not isinstance(materials, str) or not materials.strip():
            raise ValueError('instruction and materials are required')
        with self._change(at, 'transfer_dispatched', instruction, permit) as state:
            if instruction in state.transfers:
                raise ValueError(f'duplicate instruction {instruction}')
            blockers = self._dispatch_blockers(state, permit, route)
            # Post-action occupancy: a dispatched vehicle occupies the whole route.
            post_footprint = self._live_footprint(state) | frozenset(route)
            chosen, switched, walk_blockers = self._walk_dispatch_decision(
                state, post_footprint, arrangement)
            blockers.extend(walk_blockers)
            require_clear(blockers)
            state.transfers[instruction] = Transfer(permit, route, materials)
            self._invalidate(state, route)
            self._commit_arrangement_switch(at, state, chosen, switched)

    def reroute(self, at, instruction, route, arrangement=None):
        route = self.topology.route(route)
        with self._change(at, 'transfer_rerouted', instruction) as state:
            transfer = state.transfers[instruction]
            if transfer.phase != TransferPhase.DISPATCHED:
                raise Blocked([Blocker('transfer_not_in_transit', instruction)])
            blockers = self._dispatch_blockers(state, transfer.permit, route, instruction)
            # The rerouted transfer stays in transit, so its new footprint is the new route.
            post_footprint = self._live_footprint(
                state, except_instruction=instruction, override=frozenset(route))
            chosen, switched, walk_blockers = self._walk_dispatch_decision(
                state, post_footprint, arrangement)
            blockers.extend(walk_blockers)
            require_clear(blockers)
            self._invalidate(state, transfer.footprint | set(route))
            transfer.route = route
            self._commit_arrangement_switch(at, state, chosen, switched)

    def _commit_arrangement_switch(self, at, state, chosen, switched):
        """Atomically move the active arrangement to a pre-confirmed linked package.

        The switch is committed inside the vehicle action's transaction (the
        surrounding ``_change`` records the vehicle event afterwards); a
        dedicated same-timestamp event leaves the field confirmation trail.
        """
        if chosen is None or not switched:
            return
        book = state.walk
        previous = book.active_id or ''
        book.active_id = chosen.arrangement_id
        self._ledger.record(at, 'arrangement_switched', (previous, chosen.arrangement_id), None, state)

    def confirm_arrival(self, at, instruction, receipt):
        require_evidence(receipt)
        with self._change(at, 'transfer_arrived', instruction, evidence=receipt) as state:
            transfer = state.transfers[instruction]
            if transfer.phase != TransferPhase.DISPATCHED:
                raise Blocked([Blocker('transfer_not_in_transit', instruction)])
            self._invalidate(state, transfer.footprint)
            transfer.receipt = receipt
            transfer.phase = TransferPhase.ARRIVED

    def close_transfer(self, at, instruction, evidence):
        require_evidence(evidence)
        with self._change(at, 'transfer_closed', instruction, evidence=evidence) as state:
            transfer = state.transfers[instruction]
            if transfer.phase != TransferPhase.ARRIVED:
                raise Blocked([Blocker('transfer_not_arrived', instruction)])
            self._invalidate(state, transfer.footprint)
            transfer.phase = TransferPhase.CLOSED

    def _handover_blockers(self, state, section):
        blockers = self._claims(state, (section,), reservations=False)
        return [Blocker('crew_still_on_site', b.subject, b.detail)
                if b.code != 'vehicle_channel' else b for b in blockers]

    def _evidence_recording_blockers(self, state, section, permit):
        status = state.sections[section]
        candidate = state.permits[permit]
        blockers = self._handover_blockers(state, section)
        if permit not in status.pending_handover:
            blockers.append(Blocker('handover_not_pending', section, permit))
        if section in candidate.footprint and section not in candidate.occupied:
            blockers.append(Blocker('crew_still_reserved', permit, section))
        return blockers

    def handover_blockers(self, section, permit, cutoff=None):
        return tuple(sorted(set(self._evidence_recording_blockers(
            self.snapshot(cutoff), section, permit))))

    def handover_ready_sections(self, permit, cutoff=None):
        state = self.snapshot(cutoff)
        if permit not in state.permits:
            raise KeyError(permit)
        return frozenset(name for name, status in state.sections.items()
                         if permit in status.pending_handover
                         and not self._evidence_recording_blockers(state, name, permit))

    def handover(self, at, section, permit, evidence):
        require_evidence(evidence)
        with self._change(at, 'section_handed_over', section, permit, evidence=evidence) as state:
            require_clear(self._evidence_recording_blockers(state, section, permit))
            state.sections[section].pending_handover.remove(permit)

    def observe_signal(self, at, section, status, evidence=None):
        status = Signal(status)
        if status != Signal.UNKNOWN:
            require_evidence(evidence)
        with self._change(at, 'signal_observed', section, status.value, evidence=evidence) as state:
            section_state = state.sections[section]
            section_state.signal = status
            if status != Signal.VERIFIED:
                section_state.restored = False

    def _restoration_blockers(self, state, section):
        zone = self.topology.require(section).isolation_zone
        status = state.sections[section]
        blockers = self._handover_blockers(state, section)
        for key, permit in state.permits.items():
            for crew, team in permit.crews.items():
                if team.phase == CrewPhase.RESERVED and self.topology.conflicts((section,), team.sections):
                    blockers.append(Blocker('crew_still_reserved', key, crew))
        blockers.extend(self._evidence_blockers(state, (section,)))
        if status.signal != Signal.VERIFIED:
            blockers.append(Blocker('signal_' + status.signal.value, section))
        if state.isolation[zone] != Isolation.OPEN:
            blockers.append(Blocker('isolation_' + state.isolation[zone].value, zone))
        return blockers

    def restoration_blockers(self, section, cutoff=None):
        return tuple(sorted(set(self._restoration_blockers(self.snapshot(cutoff), section))))

    def restore(self, at, section, evidence):
        require_evidence(evidence)
        with self._change(at, 'section_restored', section, evidence=evidence) as state:
            require_clear(self._restoration_blockers(state, section))
            if state.sections[section].restored:
                raise Blocked([Blocker('already_restored', section)])
            state.sections[section].restored = True
