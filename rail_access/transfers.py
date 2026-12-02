"""Material instructions, sealed parcel packing and the live vehicle footprint."""
from dataclasses import dataclass
from enum import Enum


class TransferPhase(str, Enum):
    DISPATCHED = 'dispatched'
    ARRIVED = 'arrived'
    CLOSED = 'closed'


@dataclass(frozen=True)
class Parcel:
    """One physical package offered for loading: unique item, supply batch, volume."""
    item: str
    batch: str
    volume: int

    def __post_init__(self):
        if not isinstance(self.item, str) or not self.item.strip():
            raise ValueError('parcel item is required')
        if not isinstance(self.batch, str) or not self.batch.strip():
            raise ValueError('parcel batch is required')
        if type(self.volume) is not int or self.volume <= 0:
            raise ValueError('parcel volume must be a positive integer')


@dataclass(frozen=True)
class SealedPackage:
    """Parcels behind one seal; the seal is the indivisible handover unit."""
    seal: str
    parcels: tuple[Parcel, ...]

    def __post_init__(self):
        object.__setattr__(self, 'parcels', tuple(self.parcels))
        if not isinstance(self.seal, str) or not self.seal.strip() or not self.parcels:
            raise ValueError('a sealed package needs a seal and at least one parcel')

    @property
    def batches(self):
        return frozenset(parcel.batch for parcel in self.parcels)

    @property
    def volume(self):
        return sum(parcel.volume for parcel in self.parcels)


@dataclass
class Transfer:
    permit: str
    route: tuple[str, ...]
    materials: str
    phase: TransferPhase = TransferPhase.DISPATCHED
    receipt: str | None = None
    packages: tuple[SealedPackage, ...] = ()

    @property
    def footprint(self):
        if self.phase == TransferPhase.DISPATCHED:
            return frozenset(self.route)
        if self.phase == TransferPhase.ARRIVED:
            return frozenset((self.route[-1],))
        return frozenset()


def _assign(parcels, count, capacity):
    """Split parcels into exactly `count` capacity-bounded bins, or None."""
    bins = [[] for _ in range(count)]
    loads = [0] * count
    ordered = sorted(parcels, key=lambda parcel: (-parcel.volume, parcel.item))

    def visit(index):
        if index == len(ordered):
            return True
        parcel = ordered[index]
        tried = set()
        for slot in range(count):
            if loads[slot] in tried or loads[slot] + parcel.volume > capacity:
                continue
            tried.add(loads[slot])
            bins[slot].append(parcel)
            loads[slot] += parcel.volume
            if visit(index + 1):
                return True
            bins[slot].pop()
            loads[slot] -= parcel.volume
        return False

    return bins if visit(0) else None


def _minimal_cover(parcels, capacity):
    for count in range(1, len(parcels) + 1):
        bins = _assign(parcels, count, capacity)
        if bins is not None:
            return bins
    return None


def pack_parcels(parcels, seals, capacity):
    """Pack every parcel behind the available seals, or return None.

    The default loading keeps each supply batch in packages of its own, so a
    later recall only holds the recalled batch and the rest stays deliverable.
    When the seals or the package capacity cannot fit that grouping, the
    smallest mixed grouping that does fit is used instead. Every parcel ends
    up behind exactly one seal and no parcel is left over.
    """
    parcels = tuple(parcels)
    seals = tuple(seals)
    if not parcels or any(not isinstance(parcel, Parcel) for parcel in parcels):
        raise ValueError('parcels are required')
    if len({parcel.item for parcel in parcels}) != len(parcels):
        raise ValueError('parcel items must be unique')
    if not seals or len(set(seals)) != len(seals) or any(
            not isinstance(seal, str) or not seal.strip() for seal in seals):
        raise ValueError('distinct seal names are required')
    if type(capacity) is not int or capacity <= 0:
        raise ValueError('package capacity must be a positive integer')
    if any(parcel.volume > capacity for parcel in parcels):
        return None
    batches = {}
    for parcel in parcels:
        batches.setdefault(parcel.batch, []).append(parcel)
    grouped = [bin_ for batch in sorted(batches)
               for bin_ in _minimal_cover(batches[batch], capacity)]
    if len(grouped) <= len(seals):
        chosen = grouped
    else:
        chosen = None
        volume = sum(parcel.volume for parcel in parcels)
        for count in range(max(1, -(-volume // capacity)), len(seals) + 1):
            chosen = _assign(parcels, count, capacity)
            if chosen is not None:
                break
        if chosen is None:
            return None
    chosen = [bin_ for bin_ in chosen if bin_]
    order = sorted(seals)
    return tuple(SealedPackage(seal, tuple(bin_)) for seal, bin_ in zip(order, chosen))
