from datetime import datetime, timedelta, timezone
import unittest

from rail_access.permits import Crew, CrewPhase
from rail_access.shift import Blocked, Shift
from rail_access.topology import Isolation, Section, Topology


def yard():
    """Three sections in three independent isolation zones."""
    return Topology([
        Section('jia', 'zone_jia'),
        Section('yi', 'zone_yi'),
        Section('bing', 'zone_bing'),
    ], [])


def codes(blockers):
    return {blocker.code for blocker in blockers}


class PhysicalToolTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 3, 1, 7, tzinfo=timezone.utc)

    def at(self, minute):
        return self.start + timedelta(minutes=minute)

    def shift_with(self, tools):
        shift = Shift(yard(), tools)
        for zone in sorted(shift.topology.zones):
            shift.observe_isolation(self.start, zone, Isolation.ISOLATED)
        return shift

    def reserve(self, shift, permit, section, tools, minute=1):
        shift.grant(self.at(minute), permit, {'crew': Crew({section}, tools)})

    def test_scarce_shared_instrument_goes_to_the_versatile_crew(self):
        shift = self.shift_with({'X': {'A', 'B'}, 'Y': {'A'}})
        self.reserve(shift, 'work', 'jia', {'A': 1, 'B': 1})
        self.assertEqual(shift.entry_blockers('work', 'crew'), ())
        shift.enter(self.at(2), 'work', 'crew')

        # Y must fill the A slot and X the B slot: the other way round X
        # could not cover both slots with one instrument.
        self.assertEqual(shift.issued_slots('work', 'crew'),
                         (('A', 'Y'), ('B', 'X')))
        self.assertEqual(shift.issued_tools('work', 'crew'),
                         {'A': ('Y',), 'B': ('X',)})
        self.assertEqual(shift.free_tools(), ())
        self.assertEqual(shift.tool_assignments(),
                         {'Y': ('work', 'crew', 'A'),
                          'X': ('work', 'crew', 'B')})

    def test_one_instrument_cannot_fill_two_slots_even_when_each_category_matches(self):
        shift = self.shift_with({'X': {'A', 'B'}})
        self.reserve(shift, 'work', 'jia', {'A': 1, 'B': 1})
        self.assertEqual(codes(shift.entry_blockers('work', 'crew')),
                         {'tool_unavailable'})
        before = len(shift.events())
        with self.assertRaises(Blocked) as caught:
            shift.enter(self.at(2), 'work', 'crew')
        self.assertEqual(codes(caught.exception.blockers), {'tool_unavailable'})
        # Nothing was dispatched: still reserved, no loan, no new event.
        self.assertEqual(shift.snapshot().permits['work'].crews['crew'].phase,
                         CrewPhase.RESERVED)
        self.assertEqual(shift.tool_assignments(), {})
        self.assertEqual(len(shift.events()), before)
        self.assertEqual(shift.free_tools(), ('X',))

    def test_shortage_of_physical_stock_keeps_crew_reserved(self):
        shift = self.shift_with({'X': {'A', 'B'}, 'Y': {'A'}})
        self.reserve(shift, 'work', 'jia', {'B': 2})
        self.assertEqual(codes(shift.entry_blockers('work', 'crew')),
                         {'tool_unavailable'})
        with self.assertRaises(Blocked):
            shift.enter(self.at(2), 'work', 'crew')
        self.assertEqual(shift.tool_assignments(), {})
        self.assertEqual(shift.free_tools(), ('X', 'Y'))

    def test_isolation_failure_keeps_tools_in_the_store(self):
        shift = self.shift_with({'X': {'A', 'B'}, 'Y': {'A'}})
        self.reserve(shift, 'work', 'jia', {'A': 1, 'B': 1})
        shift.observe_isolation(self.at(2), 'zone_jia', Isolation.UNKNOWN)
        self.assertEqual(codes(shift.entry_blockers('work', 'crew')),
                         {'isolation_unknown'})
        with self.assertRaises(Blocked):
            shift.enter(self.at(2), 'work', 'crew')
        self.assertEqual(shift.tool_assignments(), {})
        self.assertEqual(shift.snapshot().permits['work'].crews['crew'].phase,
                         CrewPhase.RESERVED)

    def test_assignment_that_keeps_every_alternative_and_more_wins(self):
        tools = {'X': {'A', 'B'}, 'Y': {'A'}, 'P': {'B'}, 'Q': {'C'}, 'R': {'C'}}
        shift = self.shift_with(tools)
        self.reserve(shift, 'jia', 'jia', {'A': 1})
        self.reserve(shift, 'yi', 'yi', {'B': 2})
        self.reserve(shift, 'bing', 'bing', {'C': 2})

        # X would only leave P for yi's two B slots; Y leaves X and P.
        shift.enter(self.at(2), 'jia', 'crew',
                    alternatives=(('yi', 'crew'), ('bing', 'crew')))
        self.assertEqual(shift.issued_slots('jia', 'crew'), (('A', 'Y'),))
        self.assertEqual(shift.preserved_alternatives('jia', 'crew'),
                         {('yi', 'crew'), ('bing', 'crew')})

        shift.enter(self.at(3), 'yi', 'crew')
        shift.enter(self.at(3), 'bing', 'crew')
        self.assertEqual(shift.issued_slots('yi', 'crew'),
                         (('B', 'P'), ('B', 'X')))
        self.assertEqual(shift.issued_slots('bing', 'crew'),
                         (('C', 'Q'), ('C', 'R')))

    def test_naming_an_alternative_neither_issues_tools_nor_guarantees_entry(self):
        tools = {'X': {'A', 'B'}, 'Y': {'A', 'C'}, 'Z': {'A', 'B', 'C'}}
        shift = self.shift_with(tools)
        self.reserve(shift, 'jia', 'jia', {'A': 1})
        self.reserve(shift, 'yi', 'yi', {'B': 2})
        self.reserve(shift, 'bing', 'bing', {'C': 2})

        shift.enter(self.at(2), 'jia', 'crew',
                    alternatives=(('yi', 'crew'), ('bing', 'crew')))
        snapshot = shift.snapshot()
        self.assertEqual(snapshot.permits['yi'].crews['crew'].phase,
                         CrewPhase.RESERVED)
        self.assertIsNone(snapshot.tools.loans.get(('yi', 'crew')))
        self.assertEqual(shift.issued_slots('jia', 'crew'), (('A', 'X'),))
        # X is the stable default among two equally valid, disjoint
        # outcomes; it keeps bing, not yi.
        self.assertEqual(shift.preserved_alternatives('jia', 'crew'),
                         {('bing', 'crew')})

        shift.enter(self.at(3), 'bing', 'crew')
        self.assertEqual(shift.issued_slots('bing', 'crew'),
                         (('C', 'Y'), ('C', 'Z')))
        self.assertEqual(codes(shift.entry_blockers('yi', 'crew')),
                         {'tool_unavailable'})
        with self.assertRaises(Blocked):
            shift.enter(self.at(3), 'yi', 'crew')

    def test_masquerading_with_a_free_instrument_does_not_clear_the_crew(self):
        tools = {'X': {'A', 'B'}, 'Y': {'A', 'C'}, 'Z': {'A', 'B', 'C'}}
        shift = self.shift_with(tools)
        self.reserve(shift, 'jia', 'jia', {'A': 1})
        self.reserve(shift, 'yi', 'yi', {'B': 2})
        shift.enter(self.at(2), 'jia', 'crew')
        self.assertEqual(shift.issued_slots('jia', 'crew'), (('A', 'X'),))
        self.assertEqual(codes(shift.entry_blockers('yi', 'crew')),
                         {'tool_unavailable'})

        before = shift.snapshot(self.at(3))
        before_events = shift.events(self.at(3))
        # Z is free, same category A, and even capable of B and C - but it
        # is not the original instrument.
        with self.assertRaises(Blocked) as caught:
            shift.clear_crew(self.at(4), 'jia', 'crew', {'A': 'Z'}, 'false exit')
        self.assertEqual(codes(caught.exception.blockers),
                         {'tool_serial_mismatch'})
        after = shift.snapshot(self.at(4))
        self.assertEqual(after.permits['jia'].crews['crew'].phase,
                         CrewPhase.ON_SITE)
        self.assertEqual(after.tools.by_serial,
                         {'X': ('jia', 'crew', 'A')})
        self.assertEqual(after.tools.available(), ('Y', 'Z'))
        self.assertEqual(len(shift.events(self.at(4))), len(before_events))
        # The pre-clear snapshot still shows the crew on site with X.
        self.assertEqual(before.permits['jia'].crews['crew'].phase,
                         CrewPhase.ON_SITE)
        self.assertEqual(before.permits['jia'].crews['crew'].issued,
                         (('A', 'X'),))

        shift.clear_crew(self.at(5), 'jia', 'crew', {'A': 'X'}, 'actual return')
        self.assertEqual(shift.tool_assignments(), {})
        self.assertEqual(shift.free_tools(), ('X', 'Y', 'Z'))
        shift.enter(self.at(6), 'yi', 'crew')
        self.assertEqual(shift.issued_slots('yi', 'crew'),
                         (('B', 'X'), ('B', 'Z')))

    def test_shifts_without_physical_tools_keep_the_original_inventory_flow(self):
        shift = Shift(yard())
        for zone in sorted(shift.topology.zones):
            shift.observe_isolation(self.start, zone, Isolation.ISOLATED)
        self.reserve(shift, 'work', 'jia', {'wrench': 1})
        shift.enter(self.at(2), 'work', 'crew')
        self.assertEqual(shift.issued_slots('work', 'crew'), ())
        with self.assertRaises(Blocked) as caught:
            shift.clear_crew(self.at(3), 'work', 'crew', {}, 'exit')
        self.assertEqual(codes(caught.exception.blockers),
                         {'tool_inventory_mismatch'})
        shift.clear_crew(self.at(3), 'work', 'crew', {'wrench': 1}, 'exit')
        self.assertEqual(shift.snapshot().permits['work'].crews['crew'].phase,
                         CrewPhase.CLEARED)


if __name__ == '__main__':
    unittest.main()


class AlternativePreferenceTests(unittest.TestCase):
    """Equal, disjoint preservation outcomes need one stable default."""

    def setUp(self):
        self.start = datetime(2026, 3, 1, 7, tzinfo=timezone.utc)
        self.shift = Shift(yard(), {'X': {'A', 'B'}, 'Y': {'A', 'C'},
                                    'Z': {'A', 'B', 'C'}})
        for zone in sorted(self.shift.topology.zones):
            self.shift.observe_isolation(self.start, zone, Isolation.ISOLATED)
        self.shift.grant(self.start, 'jia', {'crew': Crew({'jia'}, {'A': 1})})
        self.shift.grant(self.start, 'yi', {'crew': Crew({'yi'}, {'B': 2})})
        self.shift.grant(self.start, 'bing', {'crew': Crew({'bing'}, {'C': 2})})

    def test_default_choice_is_stable_and_publicly_verifiable(self):
        self.shift.enter(self.start, 'jia', 'crew',
                         alternatives=(('yi', 'crew'), ('bing', 'crew')))
        # Two valid outcomes exist (keep yi by giving X, or keep bing by
        # giving Y); neither dominates.  The stable default is the first
        # assignment in sorted order - X - which happens to keep bing.
        self.assertEqual(self.shift.issued_slots('jia', 'crew'), (('A', 'X'),))
        self.assertEqual(self.shift.preserved_alternatives('jia', 'crew'),
                         {('bing', 'crew')})

        # The reported result matches what the desk can see: X is out and
        # Y, Z remain free.
        self.assertEqual(self.shift.tool_assignments(),
                         {'X': ('jia', 'crew', 'A')})
        self.assertEqual(self.shift.free_tools(), ('Y', 'Z'))

    def test_stable_choice_repeats_across_identical_runs(self):
        runs = []
        for _ in range(3):
            shift = Shift(yard(), {'X': {'A', 'B'}, 'Y': {'A', 'C'},
                                   'Z': {'A', 'B', 'C'}})
            for zone in sorted(shift.topology.zones):
                shift.observe_isolation(self.start, zone, Isolation.ISOLATED)
            shift.grant(self.start, 'jia', {'crew': Crew({'jia'}, {'A': 1})})
            shift.grant(self.start, 'yi', {'crew': Crew({'yi'}, {'B': 2})})
            shift.grant(self.start, 'bing', {'crew': Crew({'bing'}, {'C': 2})})
            shift.enter(self.start, 'jia', 'crew',
                        alternatives=(('yi', 'crew'), ('bing', 'crew')))
            runs.append((shift.issued_slots('jia', 'crew'),
                         shift.preserved_alternatives('jia', 'crew')))
        self.assertEqual(runs, [runs[0]] * 3)
