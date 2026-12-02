"""In-memory shift coordination for a standalone maintenance exercise."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from threading import RLock

from .ledger import Ledger, SectionStatus, Signal, Snapshot
from .permits import Crew, CrewPhase, Permit, PermitPhase, inventory
from .topology import Isolation
from .transfers import Transfer, TransferPhase


class ReservationPhase(str, Enum):
    BOOKED = 'booked'
    PUBLISHED = 'published'
    STARTED = 'started'
    MISSED = 'missed'


@dataclass
class Reservation:
    reference: str
    candidates: tuple[datetime, ...]
    duration: timedelta
    crew: Crew
    published_at: datetime | None = None
    started_at: datetime | None = None
    permit: str | None = None

    def __post_init__(self):
        if not self.reference:
            raise ValueError('reservation reference is required')
        if any(not isinstance(moment, datetime) or moment.utcoffset() is None
               for moment in self.candidates):
            raise ValueError('candidate starts must be timezone-aware datetimes')
        self.candidates = tuple(sorted(set(self.candidates)))
        if not self.candidates:
            raise ValueError('at least one candidate start is required')
        if not isinstance(self.duration, timedelta) or self.duration <= timedelta(0):
            raise ValueError('job duration must be a positive timedelta')
        if not isinstance(self.crew, Crew):
            raise ValueError('a single crew with sections and tools is required')

    @property
    def sections(self):
        return self.crew.sections

    @property
    def last_candidate(self):
        return self.candidates[-1]

    def interval(self, start):
        return start, start + self.duration

    def is_missed(self, now):
        return self.started_at is None and now is not None and self.last_candidate < now

    def phase_at(self, now):
        if self.started_at is not None:
            return ReservationPhase.STARTED
        if self.is_missed(now):
            return ReservationPhase.MISSED
        if self.published_at is not None:
            return ReservationPhase.PUBLISHED
        return ReservationPhase.BOOKED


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
    def __init__(self, topology):
        self.topology = topology
        self._lock = RLock()
        self._ledger = Ledger(Snapshot(
            isolation=dict.fromkeys(topology.zones, Isolation.UNKNOWN),
            sections={name: SectionStatus() for name in topology.names},
        ))

    def _now(self, state, cutoff):
        if cutoff is not None:
            return cutoff
        return self._ledger.latest

    @staticmethod
    def _overlaps(start_a, duration_a, start_b, duration_b):
        # Half-open intervals: overlap when each starts before the other ends.
        return start_a < start_b + duration_b and start_b < start_a + duration_a

    def _reservation_conflict(self, sections_a, start_a, duration_a,
                              sections_b, start_b, duration_b):
        if not self._overlaps(start_a, duration_a, start_b, duration_b):
            return None
        reasons = self.topology.conflicts(sections_a, sections_b)
        return reasons[0] if reasons else None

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

    def _live_reservations(self, state, now):
        return [reservation for reservation in state.reservations.values()
                if reservation.started_at is None and not reservation.is_missed(now)]

    def _reservation_schedule(self, state, now, pinned=None):
        """Backtracking assignment of one legal candidate start per live reservation.

        Published starts and started jobs are fixed; reservations whose last
        candidate has passed take no part and therefore block nothing.
        ``pinned`` demands one extra fixed placement and reports whether the
        rest of the live reservations can still each claim a legal slot.
        """
        fixed = {}
        for key, reservation in state.reservations.items():
            if reservation.started_at is not None:
                fixed[key] = reservation.started_at
            elif reservation.published_at is not None and not reservation.is_missed(now):
                fixed[key] = reservation.published_at
        if pinned is not None:
            reference, start = pinned
            if reference in fixed and fixed[reference] != start:
                return None
            fixed[reference] = start

        chosen = dict(fixed)
        for key, start_a in fixed.items():
            reservation = state.reservations[key]
            for other_key, start_b in fixed.items():
                if other_key <= key:
                    continue
                other = state.reservations[other_key]
                if self._reservation_conflict(
                        reservation.sections, start_a, reservation.duration,
                        other.sections, start_b, other.duration) is not None:
                    return None

        pending = [reservation for reservation in self._live_reservations(state, now)
                   if reservation.reference not in chosen]

        def domains(reservation):
            return [moment for moment in reservation.candidates if moment >= now]

        def conflicts_with_any_placed(reservation, start):
            for other in state.reservations.values():
                other_start = chosen.get(other.reference)
                if other_start is None or other.reference == reservation.reference:
                    continue
                if self._reservation_conflict(
                        reservation.sections, start, reservation.duration,
                        other.sections, other_start, other.duration) is not None:
                    return True
            return False

        def search(remaining):
            if not remaining:
                return True
            # 不修改调用方的列表：按候选数（MRV）选一个分支预约，其余原样下传。
            index = min(range(len(remaining)),
                        key=lambda i: len(domains(remaining[i])))
            reservation = remaining[index]
            rest = remaining[:index] + remaining[index + 1:]
            for start in domains(reservation):
                if conflicts_with_any_placed(reservation, start):
                    continue
                chosen[reservation.reference] = start
                if search(rest):
                    return True
                del chosen[reservation.reference]
            return False

        return chosen if search(list(pending)) else None

    def book_reservation(self, at, reference, candidates, duration, sections, tools=None):
        """Accept a booking only while every live reservation keeps a legal slot."""
        reservation = Reservation(reference, tuple(candidates), duration,
                                  Crew(sections, tools or {}))
        with self._change(at, 'reservation_booked', reference) as state:
            if reference in state.reservations:
                raise ValueError(f'duplicate reservation {reference}')
            now = self._now(state, None)
            if now is not None and reservation.last_candidate < now:
                raise Blocked([Blocker('reservation_missed', reference)])
            state.reservations[reference] = reservation
            if self._reservation_schedule(state, now) is None:
                raise Blocked([Blocker('reservation_overbooked', reference)])
        return deepcopy(reservation)

    def publish_schedule(self, at):
        """Fix a concrete start for every booked reservation at once.

        Issued starts become crew instructions: later bookings can never move
        them, and a re-publish never rewrites a start already sent out.
        """
        with self._lock:
            state = self._ledger.snapshot()
            now = self._now(state, None)
            schedule = self._reservation_schedule(state, now)
            if schedule is None:
                raise Blocked([Blocker('reservation_overbooked', 'schedule')])
            published = {
                reference: start for reference, start in schedule.items()
                if state.reservations[reference].started_at is None
                and state.reservations[reference].published_at is None
            }
            if not published:
                return {}
            with self._change(at, 'reservation_schedule_published', 'schedule') as record:
                for reference, start in published.items():
                    record.reservations[reference].published_at = start
            return dict(published)

    def start_reservation(self, at, reference, start=None):
        """Re-check scheduling and site access, then permit the crew on site.

        A refusal raises before any event is recorded, so the reservation,
        the site state and the successful event history all stay untouched.
        """
        with self._lock:
            state = self._ledger.snapshot()
            if reference not in state.reservations:
                raise KeyError(reference)
            reservation = state.reservations[reference]
            if reservation.started_at is not None:
                raise Blocked([Blocker('reservation_already_started', reference)])
            if reservation.is_missed(at):
                raise Blocked([Blocker('reservation_missed', reference)])
            if reservation.published_at is not None:
                if start is None:
                    start = reservation.published_at
                elif start != reservation.published_at:
                    raise Blocked([Blocker('reservation_published_time_locked', reference)])
            if start is None:
                raise ValueError('a concrete start is required before work can begin')
            if start not in reservation.candidates:
                raise ValueError('start must be one of the original candidate times')
            if start != at:
                raise Blocked([Blocker('reservation_wrong_time', reference)])
            if reference in state.permits:
                raise ValueError(f'duplicate permit {reference}')
            blockers = []
            if self._reservation_schedule(state, at, (reference, start)) is None:
                blockers.append(Blocker('reservation_overbooked', reference))
            blockers.extend(self._isolation_blockers(state, reservation.sections))
            blockers.extend(self._claims(state, reservation.sections, permit=reference))
            blockers.extend(self._evidence_blockers(state, reservation.sections, reference))
            require_clear(blockers)

            with self._change(at, 'permit_granted', reference) as granted:
                granted.permits[reference] = Permit(
                    {'crew': deepcopy(reservation.crew)})
            with self._change(at, 'crew_entered', reference, 'crew') as entered:
                team = entered.permits[reference].crews['crew']
                team.phase = CrewPhase.ON_SITE
                self._invalidate(entered, team.sections)
                for name in team.sections:
                    entered.sections[name].pending_handover.add(reference)
            with self._change(at, 'reservation_started', reference) as started:
                record = started.reservations[reference]
                record.started_at = start
                record.permit = reference
            return start

    def reservation(self, reference, cutoff=None):
        with self._lock:
            state = self.snapshot(cutoff)
            if reference not in state.reservations:
                raise KeyError(reference)
            return deepcopy(state.reservations[reference])

    def reservations(self, cutoff=None):
        with self._lock:
            return deepcopy(self.snapshot(cutoff).reservations)

    def reservation_status(self, reference, cutoff=None):
        with self._lock:
            state = self.snapshot(cutoff)
            if reference not in state.reservations:
                raise KeyError(reference)
            now = self._now(state, cutoff)
            return state.reservations[reference].phase_at(now)

    def reservation_fulfillable(self, reference, cutoff=None):
        with self._lock:
            state = self.snapshot(cutoff)
            if reference not in state.reservations:
                raise KeyError(reference)
            reservation = state.reservations[reference]
            now = self._now(state, cutoff)
            if reservation.started_at is not None:
                return True
            if reservation.is_missed(now):
                return False
            return self._reservation_schedule(state, now) is not None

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
        return tuple(sorted(set(self._entry_blockers(self.snapshot(cutoff), permit, crew))))

    def enter(self, at, permit, crew):
        with self._change(at, 'crew_entered', permit, crew) as state:
            require_clear(self._entry_blockers(state, permit, crew))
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
