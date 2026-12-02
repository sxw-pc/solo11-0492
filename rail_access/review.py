"""Post-shift isolation review.

Recorder transcripts describe isolation state in recorder-local time.  A finite
set of clock offsets translates a transcript onto the dispatch clock; the whole
transcript (coverage boundary and every interruption) moves together.  Where two
transcripts cover the same isolation zone, only offset combinations that agree on
isolation state throughout their overlapping coverage are compatible.

All intervals are half-open: ``[start, end)``.  Exposure therefore needs a
positive-length intersection between an on-site interval and a translated
interruption; an interruption that only touches the exit instant never exposes.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from itertools import combinations, product


class Verdict(str, Enum):
    PENDING = 'pending'
    CONFIRMED = 'confirmed_exposure'
    RULED_OUT = 'ruled_out'


class ReviewError(ValueError):
    """A review request is invalid or unsupported by the evidence."""


class EvidenceConflict(ReviewError):
    """No compatible interpretation remains; nothing can be signed off."""


def _aware(value, label):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ReviewError(f'{label} must be a timezone-aware datetime')
    return value


def _shift_interval(interval, offset):
    return (interval[0] + offset, interval[1] + offset)


def _positive_overlap(left, right):
    lo = max(left[0], right[0])
    hi = min(left[1], right[1])
    return hi > lo


def _merge(intervals):
    """Normalize half-open intervals into sorted disjoint intervals."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _clipped(intervals, window):
    kept = []
    for start, end in intervals:
        lo = max(start, window[0])
        hi = min(end, window[1])
        if hi > lo:
            kept.append((lo, hi))
    return _merge(kept)


def _union_covers(intervals, target):
    """True when the merged union of half-open intervals covers target fully."""
    cursor = target[0]
    for start, end in _merge(intervals):
        if start > cursor:
            return False
        if end >= target[1]:
            return True
        if end > cursor:
            cursor = end
    return False


class Transcript:
    """One recorder transcript in recorder-local time."""

    def __init__(self, transcript_id, zone, coverage, interruptions, offsets):
        if not isinstance(transcript_id, str) or not transcript_id.strip():
            raise ReviewError('transcript id is required')
        if not isinstance(zone, str) or not zone.strip():
            raise ReviewError('isolation zone is required')
        coverage = tuple(coverage)
        if len(coverage) != 2:
            raise ReviewError('coverage must be a (start, end) pair')
        start, end = _aware(coverage[0], 'coverage start'), _aware(coverage[1], 'coverage end')
        if not start < end:
            raise ReviewError('coverage must have positive length')
        normalized = []
        for interval in interruptions:
            iv = tuple(interval)
            if len(iv) != 2:
                raise ReviewError('interruption must be a (start, end) pair')
            iv_start = _aware(iv[0], 'interruption start')
            iv_end = _aware(iv[1], 'interruption end')
            if not iv_start < iv_end:
                raise ReviewError('interruption must have positive length')
            if iv_start < start or iv_end > end:
                raise ReviewError(f'interruption {iv_start}..{iv_end} must lie within coverage')
            normalized.append((iv_start, iv_end))
        if len(_merge(normalized)) != len(normalized):
            raise ReviewError('interruptions must not overlap')
        offsets = tuple(sorted(set(offsets)))
        if not offsets:
            raise ReviewError('at least one candidate offset is required')
        if any(not isinstance(value, timedelta) for value in offsets):
            raise ReviewError('offsets must be timedelta values')
        self.transcript_id = transcript_id
        self.zone = zone
        self.coverage = (start, end)
        self.interruptions = tuple(normalized)
        self.offsets = offsets

    def __eq__(self, other):
        if not isinstance(other, Transcript):
            return NotImplemented
        return (self.transcript_id, self.zone, self.coverage,
                self.interruptions, self.offsets) == (
            other.transcript_id, other.zone, other.coverage,
            other.interruptions, other.offsets)

    def __hash__(self):
        return hash((self.transcript_id, self.zone, self.coverage,
                     self.interruptions, self.offsets))

    def __repr__(self):
        return f'Transcript({self.transcript_id!r}, {self.zone!r})'


class Presence:
    """A successful entry paired with its successful clearance (frozen scope)."""

    def __init__(self, permit, crew, sections, zones, entered_at, cleared_at):
        self.permit = permit
        self.crew = crew
        self.sections = frozenset(sections)
        self.zones = frozenset(zones)
        self.entered_at = entered_at
        self.cleared_at = cleared_at

    @property
    def key(self):
        return (self.permit, self.crew)

    @property
    def interval(self):
        return (self.entered_at, self.cleared_at)

    def __eq__(self, other):
        if not isinstance(other, Presence):
            return NotImplemented
        return self.key == other.key and self.interval == other.interval

    def __hash__(self):
        return hash((self.key, self.interval))

    def __repr__(self):
        return f'Presence({self.permit!r}, {self.crew!r}, {self.entered_at}..{self.cleared_at})'


def _agrees(left, left_offset, right, right_offset):
    """Two pinned transcripts agree on isolation state in shared coverage."""
    left_cover = _shift_interval(left.coverage, left_offset)
    right_cover = _shift_interval(right.coverage, right_offset)
    overlap = (max(left_cover[0], right_cover[0]),
               min(left_cover[1], right_cover[1]))
    if overlap[1] <= overlap[0]:
        return True
    left_open = _clipped(
        (_shift_interval(iv, left_offset) for iv in left.interruptions), overlap)
    right_open = _clipped(
        (_shift_interval(iv, right_offset) for iv in right.interruptions), overlap)
    return left_open == right_open


@dataclass(frozen=True)
class Interpretation:
    mapping: tuple[tuple[str, timedelta], ...]
    exposed: tuple[tuple[str, str], ...]
    proven_isolated: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ReviewReport:
    review_id: str
    presences: tuple[Presence, ...]
    interpretations: tuple[Interpretation, ...]
    verdicts: dict[tuple[str, str], Verdict]
    conflict: bool
    conflict_detail: tuple[str, ...]

    def verdict(self, permit, crew):
        return self.verdicts.get((permit, crew))

    def joint_exposure(self, crews):
        """True when every compatible interpretation exposes at least one crew."""
        keys = tuple(crews)
        if self.conflict or not self.interpretations:
            return False
        return all(set(interp.exposed) & set(keys) for interp in self.interpretations)


def _conflict_report(review_id, presences, transcripts, pins):
    detail = []
    by_zone = {}
    for transcript in transcripts.values():
        by_zone.setdefault(transcript.zone, []).append(transcript)
    for zone, group in by_zone.items():
        for left, right in combinations(group, 2):
            left_options = (pins[left.transcript_id],) if left.transcript_id in pins else left.offsets
            right_options = (pins[right.transcript_id],) if right.transcript_id in pins else right.offsets
            if not any(_agrees(left, lo, right, ro)
                       for lo in left_options for ro in right_options):
                detail.append(
                    f'{left.transcript_id} and {right.transcript_id} have no mutually '
                    f'consistent offsets in zone {zone}')
    return ReviewReport(review_id, tuple(presences), (), {}, True, tuple(detail))


def build_report(review_id, presences, transcripts, pins):
    """Enumerate compatible interpretations and derive every presence verdict."""
    ordered = sorted(transcripts)
    option_lists = []
    for transcript_id in ordered:
        transcript = transcripts[transcript_id]
        if transcript_id in pins:
            pinned = pins[transcript_id]
            if pinned not in transcript.offsets:
                return _conflict_report(review_id, presences, transcripts, pins)
            option_lists.append([pinned])
        else:
            option_lists.append(list(transcript.offsets))

    by_zone = {}
    for transcript_id in ordered:
        by_zone.setdefault(transcripts[transcript_id].zone, []).append(transcript_id)

    compatible = []
    for combo in product(*option_lists):
        mapping = dict(zip(ordered, combo))
        if all(_agrees(transcripts[a], mapping[a], transcripts[b], mapping[b])
               for group in by_zone.values()
               for a, b in combinations(group, 2)):
            compatible.append(mapping)

    if not compatible:
        return _conflict_report(review_id, presences, transcripts, pins)

    interpretations = []
    for mapping in compatible:
        exposed, proven = set(), set()
        for presence in presences:
            target = presence.interval
            is_exposed = False
            fully_proven = True
            for zone in presence.zones:
                covers, opens = [], []
                for transcript_id in ordered:
                    transcript = transcripts[transcript_id]
                    if transcript.zone != zone:
                        continue
                    offset = mapping[transcript_id]
                    covers.append(_shift_interval(transcript.coverage, offset))
                    opens.extend(_shift_interval(iv, offset)
                                 for iv in transcript.interruptions)
                touched = any(_positive_overlap(iv, target) for iv in opens)
                if touched:
                    is_exposed = True
                if touched or not _union_covers(covers, target):
                    fully_proven = False
            if is_exposed:
                exposed.add(presence.key)
            elif fully_proven:
                proven.add(presence.key)
        interpretations.append(Interpretation(
            tuple(sorted(mapping.items())),
            tuple(sorted(exposed)),
            tuple(sorted(proven))))

    verdicts = {}
    for presence in presences:
        if all(presence.key in interp.exposed for interp in interpretations):
            verdicts[presence.key] = Verdict.CONFIRMED
        elif all(presence.key in interp.proven_isolated for interp in interpretations):
            verdicts[presence.key] = Verdict.RULED_OUT
        else:
            verdicts[presence.key] = Verdict.PENDING
    return ReviewReport(review_id, tuple(presences),
                        tuple(interpretations), verdicts, False, ())


def minimal_joint_roster(report, candidates):
    """Reduce a joint-case candidate list to an inclusion-minimal hitting set.

    Every retained member must be exposed under at least one compatible
    interpretation, and the roster must intersect the exposed set of every
    interpretation.  Members whose removal leaves the joint claim intact are
    stripped.
    """
    if report.conflict:
        raise EvidenceConflict('evidence conflict prevents filing: '
                               + '; '.join(report.conflict_detail))
    keys = tuple(dict.fromkeys(candidates))
    scope = {presence.key for presence in report.presences}
    for key in keys:
        if key not in scope:
            raise ReviewError(f'{key} is not part of the review scope')
    exposure_sets = [set(interp.exposed) for interp in report.interpretations]
    for key in keys:
        if not any(key in exposed for exposed in exposure_sets):
            raise ReviewError(f'{key} has no supporting interpretation with exposure')
    if any(not (set(keys) & exposed) for exposed in exposure_sets):
        raise ReviewError(
            'joint exposure claim is not supported under every compatible interpretation')
    roster = list(keys)
    changed = True
    while changed:
        changed = False
        for key in list(roster):
            trial = [member for member in roster if member != key]
            if all(set(trial) & exposed for exposed in exposure_sets):
                roster = trial
                changed = True
                break
    return tuple(roster)


@dataclass(frozen=True)
class CaseOutcome:
    member: tuple[str, str]
    verdict: Verdict
    at: datetime
    evidence: str
    voucher_id: str | None = None


@dataclass
class Case:
    case_id: str
    review_id: str
    roster: tuple[tuple[str, str], ...]
    opened_at: datetime
    evidence: str
    opening_basis: tuple
    opening_verdicts: dict
    outcomes: tuple[CaseOutcome, ...] = ()
    status: str = 'open'

    @property
    def assertion(self):
        return {'kind': 'at_least_one_exposed', 'members': self.roster}


@dataclass(frozen=True)
class ClockVoucher:
    voucher_id: str
    transcript_id: str
    offset: timedelta
    at: datetime
    evidence: str


@dataclass(frozen=True)
class ReviewLogEntry:
    sequence: int
    at: datetime
    action: str
    detail: tuple
    evidence: str | None = None
