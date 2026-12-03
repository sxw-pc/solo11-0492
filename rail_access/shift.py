"""In-memory shift coordination for a standalone maintenance exercise."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock

from .ledger import Ledger, SectionStatus, Signal, Snapshot
from .permits import CrewPhase, Permit, PermitPhase, inventory
from .toolstore import ToolStore
from .topology import Isolation
from .transfers import Transfer, TransferPhase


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
    def __init__(self, topology, tools=None):
        self.topology = topology
        self.tools = None if tools is None else ToolStore(tools)
        self.physical_tools = self.tools is not None
        self._lock = RLock()
        initial = Snapshot(
            isolation=dict.fromkeys(topology.zones, Isolation.UNKNOWN),
            sections={name: SectionStatus() for name in topology.names},
        )
        if self.physical_tools:
            initial.tools.catalog = self.tools.tools
        self._ledger = Ledger(initial)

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

    def _tool_blockers(self, state, crew, team):
        if not self.physical_tools or not team.tools:
            return []
        if self.tools.can_match(team.tools, state.tools.available()):
            return []
        return [Blocker('tool_unavailable', crew)]

    def _select_assignments(self, state, team):
        return self.tools.assignments(team.tools, state.tools.available())

    def _remaining_after(self, state, assignment):
        used = set(assignment)
        return tuple(serial for serial in state.tools.available() if serial not in used)

    def _fits(self, state, permit, crew, available):
        """Whether one reserved crew's whole kit fits in ``available``."""
        candidate = state.permits.get(permit)
        team = None if candidate is None else candidate.crews.get(crew)
        if team is None or team.phase != CrewPhase.RESERVED:
            return False
        return self.tools.can_match(team.tools, available)

    def _kept(self, state, available, alternatives):
        """Alternatives that can each still be fitted from ``available``.

        Naming an alternative reserves nothing and issues nothing, so each
        candidate is costed separately against the same remaining stock.
        """
        return frozenset((permit, crew) for permit, crew in set(alternatives)
                         if self._fits(state, permit, crew, available))

    def _better(self, left, right, alternatives):
        """Whether ``left`` is a strictly better preservation outcome.

        One outcome beats another only when it keeps every alternative the
        other keeps and at least one more.  Disjoint outcomes are therefore
        never forced to overwrite one another; ties keep the earlier,
        stable candidate.  Equal-size overlaps fall back to the order in
        which the desk reported the alternatives.
        """
        if not right <= left:
            return False
        if len(left) > len(right):
            return True
        if len(left) < len(right):
            return False
        order = {key: index for index, key in enumerate(alternatives)}
        return tuple(sorted(order[key] for key in left)) < \
            tuple(sorted(order[key] for key in right))

    def _choose(self, state, permit, crew, team, alternatives):
        """Pick this crew's assignment, preserving future crews if possible.

        An assignment is rejected when another keeps a strict superset of
        the alternatives it keeps.  Disjoint outcomes are both acceptable,
        so the default (the earliest stable assignment) stands; the desk
        can compare reported assignments across separate runs.
        """
        options = self._select_assignments(state, team)
        if not options:
            return (), frozenset()
        alternatives = tuple(key for key in alternatives
                             if tuple(key) != (permit, crew))
        if not alternatives:
            # An empty alternative list is a real dispatch order: nobody is
            # to be considered next, so pick the stable first assignment.
            return options[0], frozenset()
        best_assignment, best_kept = options[0], \
            self._kept(state, self._remaining_after(state, options[0]), alternatives)
        for assignment in options[1:]:
            kept = self._kept(state, self._remaining_after(state, assignment),
                              alternatives)
            if self._better(kept, best_kept, alternatives):
                best_assignment, best_kept = assignment, kept
        return best_assignment, best_kept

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
                + self._evidence_blockers(state, team.sections, permit)
                + self._tool_blockers(state, crew, team))

    def entry_blockers(self, permit, crew, cutoff=None):
        return tuple(sorted(set(self._entry_blockers(self.snapshot(cutoff), permit, crew))))

    def enter(self, at, permit, crew, alternatives=()):
        alternatives = tuple(alternatives)
        with self._change(at, 'crew_entered', permit, crew) as state:
            require_clear(self._entry_blockers(state, permit, crew))
            team = state.permits[permit].crews[crew]
            if self.physical_tools:
                assignment, kept = self._choose(state, permit, crew, team,
                                                alternatives)
                slots = tuple(zip(ToolStore.slots(team.tools), assignment))
                if slots:
                    state.tools.issue(permit, crew, slots)
                team.issued = slots
                state.tools.preserved[(permit, crew)] = frozenset(kept)
            team.phase = CrewPhase.ON_SITE
            self._invalidate(state, team.sections)
            for name in team.sections:
                state.sections[name].pending_handover.add(permit)

    def preserved_alternatives(self, permit, crew, cutoff=None):
        """Alternatives that could still be fitted after this crew entered."""
        state = self.snapshot(cutoff)
        return state.tools.preserved.get((permit, crew), frozenset())

    def issued_slots(self, permit, crew, cutoff=None):
        """The exact category/serial pair issued to every tool slot."""
        state = self.snapshot(cutoff)
        return tuple(state.permits[permit].crews[crew].issued)

    def issued_tools(self, permit, crew, cutoff=None):
        """Category -> serials for every tool slot this crew actually holds."""
        state = self.snapshot(cutoff)
        return dict(state.permits[permit].crews[crew].issued_tools)

    def tool_assignments(self, cutoff=None):
        """The public serial ledger: permit, crew, category and serial."""
        state = self.snapshot(cutoff)
        return dict(state.tools.by_serial)

    def free_tools(self, cutoff=None):
        """Serial numbers of instruments not held by any crew."""
        return self.snapshot(cutoff).tools.available()

    def begin_handover(self, at, permit):
        with self._change(at, 'handover_started', permit) as state:
            candidate = state.permits[permit]
            if candidate.phase != PermitPhase.ACTIVE:
                raise Blocked([Blocker('permit_not_active', permit)])
            candidate.handing_over = True

    def clear_crew(self, at, permit, crew, returned_tools, evidence):
        require_evidence(evidence)
        if not self.physical_tools:
            returned_tools = inventory(returned_tools)
        with self._change(at, 'crew_cleared', permit, crew, evidence=evidence) as state:
            candidate = state.permits[permit]
            team = candidate.crews[crew]
            if team.phase != CrewPhase.ON_SITE:
                raise Blocked([Blocker('crew_not_on_site', crew)])
            blockers = []
            if self.physical_tools:
                # A physical return must name the instruments themselves.
                # A category/count inventory, or a free instrument of the
                # right category, cannot stand in for the original stock.
                if not team.tools:
                    if state.tools.returned_serials(returned_tools) != ():
                        blockers.append(Blocker('tool_serial_mismatch', crew))
                elif state.tools.verify_return(permit, crew, returned_tools) is None:
                    blockers.append(Blocker('tool_serial_mismatch', crew))
            elif returned_tools != team.tools:
                blockers.append(Blocker('tool_inventory_mismatch', crew))
            require_clear(blockers)
            if self.physical_tools and team.tools:
                state.tools.release(permit, crew)
            team.issued = ()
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

    def dispatch(self, at, instruction, permit, route, materials):
        route = self.topology.route(route)
        if not instruction or not isinstance(materials, str) or not materials.strip():
            raise ValueError('instruction and materials are required')
        with self._change(at, 'transfer_dispatched', instruction, permit) as state:
            if instruction in state.transfers:
                raise ValueError(f'duplicate instruction {instruction}')
            require_clear(self._dispatch_blockers(state, permit, route))
            state.transfers[instruction] = Transfer(permit, route, materials)
            self._invalidate(state, route)

    def reroute(self, at, instruction, route):
        route = self.topology.route(route)
        with self._change(at, 'transfer_rerouted', instruction) as state:
            transfer = state.transfers[instruction]
            if transfer.phase != TransferPhase.DISPATCHED:
                raise Blocked([Blocker('transfer_not_in_transit', instruction)])
            require_clear(self._dispatch_blockers(state, transfer.permit, route, instruction))
            self._invalidate(state, transfer.footprint | set(route))
            transfer.route = route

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
