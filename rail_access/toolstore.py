"""Physical tool stock and matching against crew tool requests.

A crew keeps declaring its needs in ``Crew.tools`` as a category -> count
inventory.  When a shift verifies physical tools, every slot in that
inventory must be filled by a distinct instrument whose serial number
satisfies the slot's category.  One instrument may satisfy several
categories, but it can only fill one slot at a time.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Tool:
    serial: str
    categories: frozenset[str]

    def __post_init__(self):
        if not isinstance(self.serial, str) or not self.serial.strip():
            raise ValueError('tool serial is required')
        object.__setattr__(self, 'categories', frozenset(self.categories))
        if not self.categories:
            raise ValueError(f'tool {self.serial} must satisfy at least one category')

    def satisfies(self, category):
        return category in self.categories


@dataclass(frozen=True)
class ToolLoan:
    """What one crew physically holds: one category/serial pair per slot."""

    permit: str
    crew: str
    slots: tuple[tuple[str, str], ...]

    @property
    def serials(self):
        return tuple(serial for _, serial in self.slots)

    @property
    def by_category(self):
        return {category: serial for category, serial in self.slots}


@dataclass
class ToolState:
    """The mutable tool side of a shift snapshot."""

    catalog: dict[str, Tool] = field(default_factory=dict)
    loans: dict[tuple[str, str], ToolLoan] = field(default_factory=dict)
    holders: dict[str, tuple[str, str]] = field(default_factory=dict)
    preserved: dict[tuple[str, str], frozenset[tuple[str, str]]] = field(default_factory=dict)

    @property
    def by_serial(self):
        """Serial -> (permit, crew, category) for everything checked out."""
        located = {}
        for (permit, crew), loan in self.loans.items():
            for category, serial in loan.slots:
                located[serial] = (permit, crew, category)
        return located

    def available(self, exclude=()):
        excluded = set(exclude)
        return tuple(sorted(serial for serial in self.catalog
                            if serial not in self.holders and serial not in excluded))

    def issue(self, permit, crew, slots):
        key = (permit, crew)
        if key in self.loans:
            raise ValueError(f'crew {crew} already holds tools')
        seen = set()
        for category, serial in slots:
            if serial not in self.catalog:
                raise ValueError(f'unknown tool {serial}')
            if serial in self.holders:
                raise ValueError(f'tool {serial} is already issued')
            if serial in seen:
                raise ValueError(f'tool {serial} cannot fill two slots')
            if not self.catalog[serial].satisfies(category):
                raise ValueError(f'tool {serial} does not satisfy {category}')
            seen.add(serial)
        loan = ToolLoan(permit, crew, tuple(slots))
        self.loans[key] = loan
        for _, serial in loan.slots:
            self.holders[serial] = key
        return loan

    def release(self, permit, crew):
        key = (permit, crew)
        loan = self.loans.pop(key)
        for serial in loan.serials:
            self.holders.pop(serial, None)
        return loan

    def verify_return(self, permit, crew, returned):
        """Check that a physical return is exactly what this crew holds.

        ``returned`` names the instruments themselves: a serial, a
        serial -> count mapping, or an iterable of serials.  A category ->
        count inventory cannot prove an instrument's origin, so it is
        rejected.  A free instrument of a matching category therefore can
        not masquerade as the original, and no other crew's instrument is
        accepted.  Returns the loan only when every held serial and no
        other serial is presented.
        """
        loan = self.loans.get((permit, crew))
        if loan is None:
            return None
        serials = self.returned_serials(returned)
        if serials is None or sorted(serials) != sorted(loan.serials):
            return None
        return loan

    def returned_serials(self, returned):
        """Normalize a physical return to a tuple of serials, or ``None``.

        Category/count inventories are deliberately not accepted here: a
        count can not prove which physical instrument is being handed back.
        """
        if isinstance(returned, Tool):
            return (returned.serial,)
        if isinstance(returned, str):
            return (returned,) if returned in self.catalog else None
        if isinstance(returned, Mapping):
            if not returned:
                return ()
            if all(serial in self.catalog for serial in returned):
                # Serial -> count (each count must be exactly one).
                if any(type(count) is not int or count != 1
                       for count in returned.values()):
                    return None
                return tuple(sorted(returned))
            # A category -> serial form names the instrument for each slot.
            if all(isinstance(serial, str) and serial in self.catalog
                   for serial in returned.values()):
                return tuple(sorted(returned.values()))
            return None
        if isinstance(returned, (set, frozenset)):
            serials = tuple(sorted(returned))
        elif isinstance(returned, (list, tuple)):
            serials = tuple(returned)
        else:
            return None
        if any(not isinstance(serial, str) or serial not in self.catalog
               for serial in serials):
            return None
        return serials


class ToolStore:
    """Immutable exercise setup: the physical instruments of a shift."""

    def __init__(self, tools=None):
        self._tools = {}
        if tools is None:
            return
        if isinstance(tools, ToolStore):
            entries = list(tools.tools.values())
        elif isinstance(tools, Mapping):
            entries = [Tool(serial, categories) for serial, categories in tools.items()]
        else:
            entries = list(tools)
        for entry in entries:
            if isinstance(entry, Tool):
                self.add(entry.serial, entry.categories)
            elif isinstance(entry, Mapping):
                self.add(entry['serial'], entry['categories'])
            else:
                serial, categories = entry
                self.add(serial, categories)

    def add(self, serial, categories):
        tool = Tool(serial, categories)
        if serial in self._tools:
            raise ValueError(f'duplicate tool {serial}')
        self._tools[serial] = tool
        return tool

    @property
    def tools(self):
        return dict(self._tools)

    @property
    def serials(self):
        return tuple(sorted(self._tools))

    @staticmethod
    def slots(request):
        """Expand a category -> count request into one category per slot."""
        return tuple(category for category in sorted(request)
                     for _ in range(request[category]))

    def assignments(self, request, available):
        """Every distinct slot -> serial assignment filling ``request``.

        ``available`` is an iterable of currently free serial numbers.  The
        result is sorted so callers always choose deterministically.
        """
        categories = self.slots(request)
        if not categories:
            return ((),)
        eligible = [self._tools[serial] for serial in sorted(set(available))
                    if serial in self._tools]
        options = [tuple(tool.serial for tool in eligible if tool.satisfies(category))
                   for category in categories]
        if any(not choices for choices in options):
            return ()
        found = set()
        for picked in _product(options):
            # One instrument can fill only one slot, even if it satisfies
            # several categories in the request.
            if len(set(picked)) == len(picked):
                found.add(picked)
        return tuple(sorted(found))

    def can_match(self, request, available):
        """Whether the whole request can be filled from ``available``."""
        categories = self.slots(request)
        if not categories:
            return True
        eligible = [self._tools[serial] for serial in sorted(set(available))
                    if serial in self._tools]
        return _feasible(categories, eligible)


def _feasible(categories, tools):
    """Bipartite feasibility check; each tool covers at most one slot."""
    need = {}
    for category in categories:
        need[category] = need.get(category, 0) + 1
    if any(sum(1 for tool in tools if tool.satisfies(category)) < count
           for category, count in need.items()):
        return False
    owner = {}

    def assign(category, seen):
        for tool in tools:
            if not tool.satisfies(category) or tool.serial in seen:
                continue
            seen.add(tool.serial)
            if tool.serial not in owner or assign(owner[tool.serial], seen):
                owner[tool.serial] = category
                return True
        return False

    for category in sorted(need):
        for _ in range(need[category]):
            if not assign(category, set()):
                return False
    return True


def _product(option_lists):
    if not option_lists:
        yield ()
        return
    head, rest = option_lists[0], option_lists[1:]
    for option in head:
        for tail in _product(rest):
            yield (option,) + tail
