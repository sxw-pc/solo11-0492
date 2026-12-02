"""In-memory shift coordination for a standalone maintenance exercise."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock

from .ledger import Ledger, SectionStatus, Signal, Snapshot, check_time
from .permits import CrewPhase, Permit, PermitPhase, inventory
from .topology import Isolation
from .transfers import Transfer, TransferPhase
from .review import (Case, CaseOutcome, ClockVoucher, Presence, ReviewError,
                     ReviewLogEntry, Transcript, Verdict, build_report,
                     minimal_joint_roster)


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
        self._reviews = {}
        self._transcripts = {}
        self._pins = {}
        self._cases = {}
        self._vouchers = {}
        self._review_log = []
        self._last_review_at = None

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

    # ------------------------------------------------------------------
    # Post-shift review.  Review evidence is kept outside the ledger: the
    # recorder transcripts, clock vouchers and cases never alter permits,
    # isolation observations or the states seen at any historical cutoff.
    # ------------------------------------------------------------------

    def _review_time(self, at):
        check_time(at)
        if self._last_review_at is not None and at < self._last_review_at:
            raise ReviewError('review actions must be recorded in time order')
        self._last_review_at = at

    def _review_logged(self, at, action, detail, evidence=None):
        self._review_log.append(ReviewLogEntry(
            len(self._review_log) + 1, at, action, tuple(detail), evidence))

    def _freeze_presences(self):
        """Build the review scope from successful ledger events only.

        On-site time runs from a successful ``crew_entered`` to the matching
        successful ``crew_cleared``.  Reservation withdrawals never count as a
        departure, and failed tool counts leave no event so they cannot end
        on-site time.
        """
        entered = {}
        presences = {}
        for event in self._ledger.events():
            if event.action == 'crew_entered':
                permit, crew = event.subject
                entered[(permit, crew)] = event.at
            elif event.action == 'crew_cleared':
                permit, crew = event.subject
                if (permit, crew) not in entered:
                    raise ReviewError(
                        f'crew_cleared without crew_entered for {permit}/{crew}')
                start = entered.pop((permit, crew))
                permit_state = self._ledger.snapshot(event.at).permits[permit]
                team = permit_state.crews[crew]
                sections = frozenset(team.sections)
                zones = frozenset(self.topology.require(name).isolation_zone
                                  for name in sections)
                presences[(permit, crew)] = Presence(
                    permit, crew, sections, zones, start, event.at)
        if entered:
            keys = ', '.join(f'{permit}/{crew}' for permit, crew in sorted(entered))
            raise ReviewError(f'crews entered without successful clearance: {keys}')
        return tuple(presences[key] for key in sorted(presences))

    def open_review(self, at, review_id, transcripts):
        """Freeze the review scope and register a batch of recorder transcripts."""
        require_evidence(review_id)
        transcripts = tuple(transcripts)
        if not transcripts:
            raise ReviewError('at least one transcript is required')
        with self._lock:
            if review_id in self._reviews:
                raise ReviewError(f'duplicate review {review_id}')
            seen = set()
            for transcript in transcripts:
                if not isinstance(transcript, Transcript):
                    raise ReviewError('transcripts must be Transcript objects')
                if transcript.transcript_id in seen:
                    raise ReviewError(
                        f'transcript {transcript.transcript_id} listed twice')
                if transcript.transcript_id in self._transcripts:
                    raise ReviewError(
                        f'transcript {transcript.transcript_id} already registered')
                if transcript.zone not in self.topology.zones:
                    raise ReviewError(f'unknown isolation zone {transcript.zone}')
                seen.add(transcript.transcript_id)
            # Freezing happens before anything is committed: a scope that
            # cannot be frozen leaves the review layer untouched.
            presences = self._freeze_presences()
            self._review_time(at)
            batch = {transcript.transcript_id: transcript
                     for transcript in transcripts}
            self._reviews[review_id] = presences
            self._transcripts.update(batch)
            self._review_logged(at, 'review_opened',
                                (review_id,) + tuple(sorted(batch)))
            return self.review_report(review_id)

    def _build_review_report(self, review_id):
        if review_id not in self._reviews:
            raise ReviewError(f'unknown review {review_id}')
        return build_report(review_id, self._reviews[review_id],
                            self._transcripts, self._pins)

    def review_report(self, review_id):
        with self._lock:
            return self._build_review_report(review_id)

    def review_presences(self, review_id):
        with self._lock:
            if review_id not in self._reviews:
                raise ReviewError(f'unknown review {review_id}')
            return tuple(self._reviews[review_id])

    def file_joint_case(self, at, review_id, case_id, crews, evidence):
        """File an "at least one of these crews was exposed" joint case.

        The roster is reduced to an inclusion-minimal set: every retained
        member must be exposed under some compatible interpretation and the
        claim must survive every interpretation.  A case cannot name a crew
        already confirmed exposed elsewhere, so one exposure never becomes
        two cases.
        """
        require_evidence(evidence)
        require_evidence(case_id)
        crews = tuple(crews)
        if not crews:
            raise ReviewError('a joint case needs at least one crew')
        with self._lock:
            if case_id in self._cases:
                raise ReviewError(f'duplicate case {case_id}')
            report = self._build_review_report(review_id)
            roster = minimal_joint_roster(report, crews)
            confirmed = {outcome.member
                         for existing in self._cases.values()
                         for outcome in existing.outcomes
                         if outcome.verdict == Verdict.CONFIRMED}
            overlap = tuple(sorted(set(roster) & confirmed))
            if overlap:
                raise ReviewError(
                    f'exposure already recorded under an existing case: {overlap}')
            if any(set(existing.roster) & set(roster)
                   for existing in self._cases.values()):
                raise ReviewError('roster members already belong to an open case')
            case = Case(case_id, review_id, roster, at, evidence,
                        tuple(report.interpretations),
                        dict(report.verdicts))
            self._review_time(at)
            self._cases[case_id] = case
            self._review_logged(at, 'joint_case_filed', (case_id, review_id, roster),
                                evidence)
            self._apply_case_outcomes(at, case, report, None)
            return case

    def _apply_case_outcomes(self, at, case, report, voucher):
        for member in case.roster:
            if any(outcome.member == member for outcome in case.outcomes):
                continue
            verdict = report.verdict(*member)
            if verdict in (Verdict.CONFIRMED, Verdict.RULED_OUT):
                case.outcomes += (CaseOutcome(
                    member, verdict, at,
                    case.evidence if voucher is None else voucher.evidence,
                    None if voucher is None else voucher.voucher_id),)
                if verdict == Verdict.CONFIRMED:
                    case.status = 'satisfied'

    def register_clock_voucher(self, at, voucher_id, transcript_id, offset, evidence):
        """Pin a transcript to one of its candidate clock offsets.

        A voucher that leaves zero compatible interpretations is rejected and
        changes nothing.  Confirmations produced by the narrowed evidence are
        appended to the case that already covers the crew; the original
        assertion and opening evidence stay intact.
        """
        require_evidence(evidence)
        require_evidence(voucher_id)
        with self._lock:
            if voucher_id in self._vouchers:
                raise ReviewError(f'duplicate voucher {voucher_id}')
            if transcript_id not in self._transcripts:
                raise ReviewError(f'unknown transcript {transcript_id}')
            transcript = self._transcripts[transcript_id]
            if offset not in transcript.offsets:
                raise ReviewError(
                    f'offset {offset} is not a candidate for transcript {transcript_id}')
            if transcript_id in self._pins:
                existing = next(voucher.voucher_id
                                for voucher in self._vouchers.values()
                                if voucher.transcript_id == transcript_id)
                raise ReviewError(
                    f'transcript {transcript_id} already pinned by voucher {existing}')
            trial_pins = dict(self._pins)
            trial_pins[transcript_id] = offset
            # Compatibility depends only on transcripts and pins, not on the
            # frozen presences, so any review report surfaces the same conflict.
            trial_report = build_report('trial', (), self._transcripts, trial_pins)
            if trial_report.conflict:
                raise ReviewError(
                    'voucher contradicts the evidence: '
                    + '; '.join(trial_report.conflict_detail))
            voucher = ClockVoucher(voucher_id, transcript_id, offset, at, evidence)
            self._review_time(at)
            self._pins = trial_pins
            self._vouchers[voucher_id] = voucher
            self._review_logged(at, 'clock_voucher_registered',
                                (voucher_id, transcript_id, offset), evidence)
            for review_id in self._reviews:
                report = self._build_review_report(review_id)
                for existing in self._cases.values():
                    if existing.review_id == review_id:
                        self._apply_case_outcomes(at, existing, report, voucher)
            return voucher

    def cases(self):
        with self._lock:
            return tuple(self._cases[key] for key in sorted(self._cases))

    def case(self, case_id):
        with self._lock:
            if case_id not in self._cases:
                raise ReviewError(f'unknown case {case_id}')
            return self._cases[case_id]

    def clock_vouchers(self):
        with self._lock:
            return tuple(self._vouchers[key] for key in sorted(self._vouchers))

    def review_log(self):
        with self._lock:
            return tuple(self._review_log)
