"""End-to-end offline drills for the optional pedestrian evacuation linkage.

The same local yard, two 2-person crews (甲/乙), the same main briefing
(甲 west via track F, 乙 east via track I) and the same dispatch request
F -> D are exercised under two briefings:

* ``main_only``: only the main arrangement is confirmed.  Dispatching F -> D
  must be rejected because the in-transit vehicle occupies F and blocks
  甲's confirmed west edge; the crews keep their original routes.
* ``paired``: the briefing additionally records a jointly confirmed paired
  switch (when F is occupied: 甲 moves east via H, 乙 moves west via G).
  The same F -> D dispatch commits together with the switch; the two exits
  each receive exactly 2 people.

A separate drill covers a successful F -> D dispatch followed by a rejected
F via G -> D reroute, the atomic snapshot invariants and the arrival/cutoff
history.
"""
from datetime import datetime, timedelta, timezone
import unittest

from rail_access.demo import demo_topology
from rail_access.permits import Crew, CrewPhase
from rail_access.shift import Blocked, Shift
from rail_access.topology import Isolation, Section, Topology
from rail_access.transfers import TransferPhase
from rail_access.walk import WalkCrewSpec, WalkEdge, WalkNetwork, WalkRoute


def codes(blockers):
    return {blocker.code for blocker in blockers}


# ---------------------------------------------------------------------------
# Local yard data: five mutually non-conflicting track sections F, G, D, H, I
# with rail links F-D and F-G-D.  The four walk edges map to four distinct
# sections.  (L/M + 丙 are only used by the third-crew capacity test.)
# ---------------------------------------------------------------------------

MAIN_ROUTES = {
    '甲': WalkRoute('甲', ('jia_west',), 'W',
                    '甲现场确认主安排：向西，步行边 jia_west 对应区段 F'),
    '乙': WalkRoute('乙', ('yi_east',), 'E',
                    '乙现场确认主安排：向东，步行边 yi_east 对应区段 I'),
}

PAIRED_ROUTES = {
    '甲': WalkRoute('甲', ('jia_east',), 'E',
                    '甲共同确认成对切换：车占 F 时改向东，jia_east 对应 H'),
    '乙': WalkRoute('乙', ('yi_west',), 'W',
                    '乙共同确认成对切换：车占 F 时同时改向西，yi_west 对应 G'),
}

CURRENT_EW_ROUTES = {
    '甲': WalkRoute('甲', ('jia_east',), 'E',
                    '甲确认当前安排：向东，jia_east 对应 H'),
    '乙': WalkRoute('乙', ('yi_west',), 'W',
                    '乙确认当前安排：向西，yi_west 对应 G'),
}


def make_yard(include_third=False):
    sections = [
        Section('F', 'zone_F'),   # 甲 west walk edge
        Section('G', 'zone_G'),   # 乙 west walk edge
        Section('D', 'zone_D'),   # engineering-train destination; 乙's work section
        Section('H', 'zone_H'),   # 甲 east walk edge
        Section('I', 'zone_I'),   # 乙 east walk edge
    ]
    edges = [
        WalkEdge('jia_west', 'A', 'W', 'F'),
        WalkEdge('jia_east', 'A', 'E', 'H'),
        WalkEdge('yi_west', 'B', 'W', 'G'),
        WalkEdge('yi_east', 'B', 'E', 'I'),
    ]
    crews = {
        '甲': WalkCrewSpec('A', 2),
        '乙': WalkCrewSpec('B', 2),
    }
    if include_third:
        sections.extend([Section('L', 'zone_L'), Section('M', 'zone_M')])
        edges.extend([
            WalkEdge('bing_west', 'C', 'W', 'L'),
            WalkEdge('bing_east', 'C', 'E', 'M'),
        ])
        crews['丙'] = WalkCrewSpec('C', 2)

    topology = Topology(sections, [('F', 'D'), ('F', 'G'), ('G', 'D')])
    network = WalkNetwork(edges, {'W': 2, 'E': 2}, crews)
    start = datetime(2026, 3, 1, 7, 0, tzinfo=timezone.utc)
    shift = Shift(topology, walk=network)
    for zone in sorted(topology.zones):
        shift.observe_isolation(start, zone, Isolation.ISOLATED)

    def at(minute, second=0):
        return start + timedelta(minutes=minute, seconds=second)

    return shift, at


def open_briefing_drill(briefing):
    """Same site/people/main plan/dispatch request; ``briefing`` selects the
    field confirmation package: ``'main_only'`` or ``'paired'``."""
    shift, at = make_yard()
    shift.grant(at(1), 'P', {'甲': Crew({'H'}), '乙': Crew({'D'})})
    shift.confirm_arrangement(
        at(2), 'main', MAIN_ROUTES,
        evidence='开工简报主安排：甲向西(F)、乙向东(I)，两队已听到并确认')
    if briefing == 'paired':
        shift.confirm_arrangement(
            at(2), 'paired_switch', PAIRED_ROUTES, linked_from='main', activate=False,
            evidence='进场简报追加的成对切换安排：车占 F 时甲向东(H)、乙同时向西(G)，两队共同确认')
    shift.enter(at(3), 'P', '甲')
    shift.enter(at(3), 'P', '乙')
    return shift, at


def open_reroute_drill():
    shift, at = make_yard()
    shift.grant(at(1), 'P', {'甲': Crew({'H'}), '乙': Crew({'D'})})
    shift.confirm_arrangement(
        at(2), 'ew', CURRENT_EW_ROUTES,
        evidence='当前安排：甲向东(H)、乙向西(G)，两队确认')
    shift.enter(at(3), 'P', '甲')
    shift.enter(at(3), 'P', '乙')
    shift.dispatch(at(4), 'T1', 'P', ('F', 'D'), '工程车运送器材到 D')
    return shift, at


class WalkNetworkTests(unittest.TestCase):
    def test_graph_enumerates_both_exits_for_each_crew(self):
        shift, _ = make_yard()
        paths_jia = shift.walk_network.paths_for_crew('甲')
        self.assertEqual({p.exit for p in paths_jia}, {'W', 'E'})
        self.assertEqual({p.edges for p in paths_jia}, {('jia_west',), ('jia_east',)})
        paths_yi = shift.walk_network.paths_for_crew('乙')
        self.assertEqual({p.exit for p in paths_yi}, {'W', 'E'})

    def test_route_must_be_continuous_and_end_at_declared_exit(self):
        shift, _ = make_yard()
        bad_gap = WalkRoute('甲', ('jia_east', 'jia_west'), 'W', 'x')
        with self.assertRaises(ValueError):
            shift.walk_network.validate_route(bad_gap)
        wrong_exit = WalkRoute('甲', ('jia_west',), 'E', 'x')
        with self.assertRaises(ValueError):
            shift.walk_network.validate_route(wrong_exit)
        with self.assertRaises(ValueError):
            WalkRoute('甲', (), 'W', 'x')
        with self.assertRaises(ValueError):
            WalkRoute('甲', ('jia_west',), 'W', '   ')

    def test_unknown_mapped_section_is_rejected_at_shift_construction(self):
        topology = Topology([Section('D', 'zD')], [])
        network = WalkNetwork([WalkEdge('e1', 'A', 'W', 'missing')],
                              {'W': 1}, {'x': WalkCrewSpec('A', 1)})
        with self.assertRaises(ValueError):
            Shift(topology, walk=network)

    def test_topology_conflicts_drive_edge_blocking_including_zone_and_boundary(self):
        topology = Topology([
            Section('occupied_track', 'same_zone', {'shared_boundary'}),
            Section('walk_zone_edge', 'same_zone'),
            Section('walk_boundary_edge', 'other_zone', {'shared_boundary'}),
            Section('walk_clean_edge', 'other_zone'),
        ], [])
        network = WalkNetwork([
            WalkEdge('ea', 'S1', 'W', 'walk_zone_edge'),
            WalkEdge('eb', 'S2', 'W', 'walk_boundary_edge'),
            WalkEdge('ec', 'S3', 'W', 'walk_clean_edge'),
        ], {'W': 9}, {
            'a': WalkCrewSpec('S1', 1),
            'b': WalkCrewSpec('S2', 1),
            'c': WalkCrewSpec('S3', 1),
        })
        shift = Shift(topology, walk=network)
        footprint = frozenset({'occupied_track'})
        zone_edge = shift.walk_edge_status('ea', footprint=footprint)
        self.assertFalse(zone_edge.available)
        self.assertIn('shared_isolation:same_zone', zone_edge.conflicts)
        boundary_edge = shift.walk_edge_status('eb', footprint=footprint)
        self.assertFalse(boundary_edge.available)
        self.assertIn('shared_boundary:shared_boundary', boundary_edge.conflicts)
        clean_edge = shift.walk_edge_status('ec', footprint=footprint)
        self.assertTrue(clean_edge.available)
        self.assertEqual(clean_edge.conflicts, ())

    def test_shift_without_walk_configuration_keeps_legacy_behavior(self):
        shift = Shift(demo_topology())
        self.assertIsNone(shift.walk_network)
        self.assertIsNone(shift.arrangement())
        self.assertEqual(shift.arrangement_blockers(), ())
        # The legacy flow (including dispatch) is unaffected by the new state.
        start = datetime(2026, 2, 2, 7, tzinfo=timezone.utc)
        for zone in sorted(shift.topology.zones):
            shift.observe_isolation(start, zone, Isolation.ISOLATED)
        shift.grant(start + timedelta(minutes=1), 'M1',
                    {'track': Crew({'platform'}, {'wrench': 1})})
        shift.enter(start + timedelta(minutes=2), 'M1', 'track')
        shift.dispatch(start + timedelta(minutes=3), 'T1', 'M1',
                       ('loading_track', 'west_approach', 'platform'), 'fasteners')
        self.assertIn('T1', shift.snapshot().transfers)


class EntryCapacityTests(unittest.TestCase):
    def _oversize_shift(self):
        topology = Topology(
            [Section('F', 'zF'), Section('J', 'zJ'), Section('D', 'zD')],
            [('F', 'D')])
        network = WalkNetwork([
            WalkEdge('big_west', 'S', 'W', 'F'),
            WalkEdge('big_east', 'S', 'E', 'J'),
        ], {'W': 2, 'E': 2}, {'big': WalkCrewSpec('S', 3)})
        start = datetime(2026, 3, 2, 8, tzinfo=timezone.utc)
        shift = Shift(topology, walk=network)
        for zone in sorted(topology.zones):
            shift.observe_isolation(start, zone, Isolation.ISOLATED)

        def at(minute):
            return start + timedelta(minutes=minute)

        shift.grant(at(1), 'P', {'big': Crew({'D'})})
        shift.confirm_arrangement(
            at(2), 'big_plan',
            {'big': WalkRoute('big', ('big_west',), 'W', '3 人班组确认可走到西出口')})
        return shift, at

    def test_three_person_crew_rejected_at_check_and_entry_permit_stays_reserved(self):
        shift, at = self._oversize_shift()
        # Connectivity is fine: the crew can reach either exit on paper.
        self.assertEqual({p.exit for p in shift.walk_network.paths_for_crew('big')},
                         {'W', 'E'})
        blockers = shift.entry_blockers('P', 'big')
        self.assertIn('exit_capacity_exceeded', codes(blockers))
        cap = next(b for b in blockers if b.code == 'exit_capacity_exceeded')
        self.assertEqual(cap.subject, 'W')
        self.assertIn('3 persons', cap.detail)
        self.assertIn('capacity 2', cap.detail)

        events_before = shift.events()
        with self.assertRaises(Blocked) as caught:
            shift.enter(at(3), 'P', 'big')
        self.assertIn('exit_capacity_exceeded', codes(caught.exception.blockers))
        # Atomic rejection: no entry event, crew still reserved, permit retained.
        self.assertEqual(shift.events(), events_before)
        snapshot = shift.snapshot()
        self.assertIn('P', snapshot.permits)
        self.assertEqual(snapshot.permits['P'].crews['big'].phase, CrewPhase.RESERVED)

    def test_third_crew_cannot_enter_when_both_exits_full_even_if_it_can_walk(self):
        shift, at = make_yard(include_third=True)
        shift.grant(at(1), 'P', {'甲': Crew({'H'}), '乙': Crew({'D'})})
        shift.grant(at(1), 'P3', {'丙': Crew({'L'})})
        shift.confirm_arrangement(at(2), 'main', MAIN_ROUTES)
        shift.enter(at(3), 'P', '甲')
        shift.enter(at(3), 'P', '乙')

        # 丙 alone can reach both exits and no vehicle occupies any edge section.
        self.assertEqual({p.exit for p in shift.walk_network.paths_for_crew('丙')},
                         {'W', 'E'})
        self.assertTrue(shift.walk_edge_status('bing_west').available)
        self.assertTrue(shift.walk_edge_status('bing_east').available)

        # Without a confirmed arrangement covering 丙 it cannot enter at all.
        self.assertIn('arrangement_crew_unassigned',
                       codes(shift.entry_blockers('P3', '丙')))

        # A new joint package that adds 丙 to the already-full west exit
        # (甲 2 already there) overloads W: 2 + 2 = 4 > 2.
        crowded = dict(MAIN_ROUTES)
        crowded['丙'] = WalkRoute('丙', ('bing_west',), 'W', '丙确认走西路')
        shift.confirm_arrangement(at(4), 'with_bing_w', crowded,
                                  evidence='新增丙班组后的联合安排（需全体相关班组确认）')
        blockers = shift.entry_blockers('P3', '丙')
        self.assertIn('exit_capacity_exceeded', codes(blockers))
        cap = next(b for b in blockers if b.code == 'exit_capacity_exceeded')
        self.assertEqual(cap.subject, 'W')
        self.assertIn('4 persons', cap.detail)

        with self.assertRaises(Blocked) as caught:
            shift.enter(at(5), 'P3', '丙')
        self.assertIn('exit_capacity_exceeded', codes(caught.exception.blockers))
        snapshot = shift.snapshot()
        self.assertEqual(snapshot.permits['P3'].crews['丙'].phase, CrewPhase.RESERVED)
        self.assertEqual(snapshot.permits['P'].crews['甲'].phase, CrewPhase.ON_SITE)
        self.assertEqual(snapshot.permits['P'].crews['乙'].phase, CrewPhase.ON_SITE)

    def test_not_yet_entered_crews_are_not_counted_in_exit_load(self):
        shift, at = make_yard()
        shift.grant(at(1), 'P', {'甲': Crew({'H'}), '乙': Crew({'D'})})
        shift.confirm_arrangement(at(2), 'main', MAIN_ROUTES)
        shift.enter(at(3), 'P', '甲')  # 乙 is still reserved

        plan = shift.arrangement()
        self.assertEqual(plan.arrangement_id, 'main')
        self.assertEqual(plan.loads, {'W': 2})  # only 甲's 2 counted
        self.assertTrue(plan.feasible)
        # 乙's entry check sees the post-entry joint load 2/2 and passes.
        self.assertEqual(codes(shift.entry_blockers('P', '乙')), set())
        shift.enter(at(4), 'P', '乙')
        self.assertEqual(shift.arrangement().loads, {'W': 2, 'E': 2})


class DeliveryChoiceTests(unittest.TestCase):
    """The chosen delivery: the duty officer records one extra joint, paired
    confirmation at the briefing.  Both briefings are replayed on identical
    site, people, main arrangement and F -> D request."""

    def test_main_only_briefing_blocks_F_to_D_and_keeps_original_routes(self):
        shift, at = open_briefing_drill('main_only')

        # At entry the public entry point yields the executable joint plan with
        # every crew's complete route, exit and field credential.
        plan = shift.arrangement()
        self.assertEqual(plan.arrangement_id, 'main')
        self.assertTrue(plan.feasible)
        self.assertEqual(dict(plan.capacities), {'W': 2, 'E': 2})
        by_crew = {route.crew: route for route in plan.routes}
        self.assertEqual((by_crew['甲'].edges, by_crew['甲'].exit,
                          by_crew['甲'].sections), (('jia_west',), 'W', ('F',)))
        self.assertTrue(by_crew['甲'].credential.startswith('甲现场确认'))
        self.assertEqual((by_crew['乙'].edges, by_crew['乙'].exit,
                          by_crew['乙'].sections), (('yi_east',), 'E', ('I',)))
        self.assertEqual(plan.loads, {'W': 2, 'E': 2})
        # Before the dispatch there is no vehicle occupancy: every edge is usable.
        self.assertTrue(all(route.available for route in plan.routes))
        self.assertIsNone(shift.arrangement(cutoff=at(1)))  # before confirmation

        events_before = shift.events()

        # Briefing A: F's rail path is kept for a later roll call.  The actual
        # F -> D attempt is rejected: in transit the train occupies the whole
        # route including F, so 甲's confirmed west edge is conflicted and no
        # confirmed linked switch exists.
        with self.assertRaises(Blocked) as caught:
            shift.dispatch(at(4), 'T1', 'P', ('F', 'D'), '工程车借用 F 旁通道轨道')
        blocker_codes = codes(caught.exception.blockers)
        self.assertIn('walk_edge_conflict', blocker_codes)
        self.assertIn('no_confirmed_linked_switch', blocker_codes)
        edge_blocker = next(b for b in caught.exception.blockers
                           if b.code == 'walk_edge_conflict')
        self.assertEqual(edge_blocker.subject, 'jia_west')
        self.assertIn('shared_section=F', edge_blocker.detail)

        # Nothing committed: no transfer, no new event, active plan unchanged.
        self.assertNotIn('T1', shift.snapshot().transfers)
        self.assertEqual(shift.events(), events_before)
        self.assertEqual(shift.snapshot().walk.active_id, 'main')

        # The crews still follow the original confirmed routes; with the
        # rejected dispatch there is no occupancy at all.
        current = shift.arrangement()
        self.assertEqual(current.arrangement_id, 'main')
        self.assertTrue(all(route.available for route in current.routes))

        # The would-be post-action occupancy is exactly what the checker rejects.
        predicted = shift.arrangement_blockers('main', footprint=frozenset({'F', 'D'}))
        self.assertTrue(any(b.code == 'walk_edge_conflict' and b.subject == 'jia_west'
                            for b in predicted))

    def test_paired_joint_confirmation_allows_same_F_to_D_and_switches_both(self):
        shift, at = open_briefing_drill('paired')
        snapshot = shift.snapshot()
        # The paired package is confirmed and stored, but the main plan stays
        # active until the vehicle action triggers the pre-confirmed switch.
        self.assertIn('paired_switch', snapshot.walk.arrangements)
        self.assertEqual(snapshot.walk.active_id, 'main')

        shift.dispatch(at(4), 'T1', 'P', ('F', 'D'), '工程车借用 F 旁通道轨道')

        snap = shift.snapshot()
        transfer = snap.transfers['T1']
        self.assertEqual(transfer.route, ('F', 'D'))
        self.assertEqual(transfer.phase, TransferPhase.DISPATCHED)
        # In-transit phase semantics: the whole route is occupied, F included.
        self.assertEqual(transfer.footprint, frozenset({'F', 'D'}))

        # Vehicle state and arrangement switch were committed together.
        self.assertEqual(snap.walk.active_id, 'paired_switch')
        plan = shift.arrangement()
        self.assertEqual(plan.arrangement_id, 'paired_switch')
        self.assertTrue(plan.feasible)
        by_crew = {route.crew: route for route in plan.routes}
        # 甲 switches east via H; 乙 simultaneously switches west via G.
        self.assertEqual((by_crew['甲'].edges, by_crew['甲'].exit,
                          by_crew['甲'].sections), (('jia_east',), 'E', ('H',)))
        self.assertEqual((by_crew['乙'].edges, by_crew['乙'].exit,
                          by_crew['乙'].sections), (('yi_west',), 'W', ('G',)))
        # F only blocks 甲's old west edge; H and G do not conflict with {F, D}.
        self.assertTrue(by_crew['甲'].available)
        self.assertTrue(by_crew['乙'].available)
        self.assertEqual(by_crew['甲'].conflicts, ())
        self.assertEqual(by_crew['乙'].conflicts, ())
        # Each exit receives exactly one 2-person crew: 2 + 2 within capacity 2.
        self.assertEqual(plan.loads, {'E': 2, 'W': 2})
        # The credentials are precisely the ones both crews gave for the switch.
        self.assertEqual(by_crew['甲'].credential, PAIRED_ROUTES['甲'].credential)
        self.assertEqual(by_crew['乙'].credential, PAIRED_ROUTES['乙'].credential)

        actions = {(event.action, event.subject) for event in shift.events()}
        self.assertIn(('transfer_dispatched', ('T1', 'P')), actions)
        self.assertIn(('arrangement_switched', ('main', 'paired_switch')), actions)

        # The old main arrangement remains on record with its original credentials.
        main_record = snap.walk.arrangements['main']
        self.assertEqual(main_record.routes['甲'].edges, ('jia_west',))
        self.assertEqual(main_record.routes['乙'].edges, ('yi_east',))

    def test_unilateral_jia_switch_overloads_east_where_paired_package_fits(self):
        shift, at = open_briefing_drill('main_only')
        post_dispatch = frozenset({'F', 'D'})

        # Naive per-crew fix: 甲 alone moves to the east exit while 乙 stays east.
        unilateral = {
            '甲': PAIRED_ROUTES['甲'],
            '乙': MAIN_ROUTES['乙'],
        }
        blockers = shift.walk_assignment_blockers(unilateral, footprint=post_dispatch)
        self.assertIn('exit_capacity_exceeded', codes(blockers))
        capacity_blocker = next(b for b in blockers
                                if b.code == 'exit_capacity_exceeded')
        self.assertEqual(capacity_blocker.subject, 'E')
        self.assertIn('4 persons', capacity_blocker.detail)  # 甲 2 + 乙 2

        # The jointly confirmed paired package moves 乙 west at the same time
        # and is fully feasible under the same post-action occupancy.
        self.assertEqual(
            shift.walk_assignment_blockers(PAIRED_ROUTES, footprint=post_dispatch), ())
        # The original main arrangement is infeasible because F blocks 甲-west.
        main_blockers = shift.walk_assignment_blockers(MAIN_ROUTES, footprint=post_dispatch)
        self.assertIn('walk_edge_conflict', codes(main_blockers))

    def test_dispatch_cannot_use_unconfirmed_or_capacity_violating_package(self):
        shift, at = open_briefing_drill('main_only')
        events_before = shift.events()

        # An arrangement the field never confirmed cannot be adopted.
        with self.assertRaises(Blocked) as caught:
            shift.dispatch(at(4), 'T1', 'P', ('F', 'D'), 'materials',
                           arrangement='never_confirmed')
        self.assertIn('arrangement_unknown', codes(caught.exception.blockers))
        self.assertNotIn('T1', shift.snapshot().transfers)

        # Even a freshly confirmed whole package is rejected if its exit load
        # violates capacity; no vehicle state is committed.
        unilateral = {
            '甲': WalkRoute('甲', ('jia_east',), 'E', '甲重新确认单独改走东口'),
            '乙': WalkRoute('乙', ('yi_east',), 'E', '乙仍确认走东口'),
        }
        shift.confirm_arrangement(at(4), 'unilateral_east', unilateral, activate=False)
        with self.assertRaises(Blocked) as caught:
            shift.dispatch(at(5), 'T1', 'P', ('F', 'D'), 'materials',
                           arrangement='unilateral_east')
        self.assertIn('exit_capacity_exceeded', codes(caught.exception.blockers))
        self.assertNotIn('T1', shift.snapshot().transfers)
        self.assertEqual(shift.snapshot().walk.active_id, 'main')
        self.assertEqual(len(shift.events()), len(events_before) + 1)  # only the confirmation

    def test_linked_package_must_cover_exactly_the_same_crews(self):
        shift, at = make_yard()
        shift.grant(at(1), 'P', {'甲': Crew({'H'}), '乙': Crew({'D'})})
        shift.confirm_arrangement(at(2), 'main', MAIN_ROUTES)
        partial = {'甲': PAIRED_ROUTES['甲']}  # 甲-only "switch" is not a paired package
        with self.assertRaises(Blocked) as caught:
            shift.confirm_arrangement(at(2), 'bad_link', partial, linked_from='main')
        self.assertIn('linked_package_crew_mismatch', codes(caught.exception.blockers))
        self.assertNotIn('bad_link', shift.snapshot().walk.arrangements)
        with self.assertRaises(ValueError):
            shift.confirm_arrangement(at(3), 'main', MAIN_ROUTES)
        self.assertEqual(shift.snapshot().walk.active_id, 'main')


class RerouteAndArrivalDrillTests(unittest.TestCase):
    def test_reroute_F_via_G_fails_and_snapshot_keeps_original_state(self):
        shift, at = open_reroute_drill()
        before_snapshot = shift.snapshot()
        events_before = shift.events()
        self.assertEqual(before_snapshot.transfers['T1'].route, ('F', 'D'))
        self.assertEqual(before_snapshot.walk.active_id, 'ew')

        # Reroute F -> G -> D puts G (乙's confirmed west edge section) into
        # the in-transit footprint; the east exit cannot hold both crews.
        with self.assertRaises(Blocked) as caught:
            shift.reroute(at(5), 'T1', ('F', 'G', 'D'))
        blocker_codes = codes(caught.exception.blockers)
        self.assertIn('walk_edge_conflict', blocker_codes)
        edge_blocker = next(b for b in caught.exception.blockers
                            if b.code == 'walk_edge_conflict')
        self.assertEqual(edge_blocker.subject, 'yi_west')
        self.assertIn('shared_section=G', edge_blocker.detail)
        self.assertIn('no_confirmed_linked_switch', blocker_codes)

        # Snapshot still shows the original rail path, both crews on site and
        # the confirmed arrangement; no success event was added.
        snapshot = shift.snapshot()
        self.assertEqual(snapshot.transfers['T1'].route, ('F', 'D'))
        self.assertEqual(snapshot.transfers['T1'].phase, TransferPhase.DISPATCHED)
        self.assertEqual(
            {name: team.phase for name, team in snapshot.permits['P'].crews.items()},
            {'甲': CrewPhase.ON_SITE, '乙': CrewPhase.ON_SITE})
        self.assertEqual(snapshot.walk.active_id, 'ew')
        self.assertEqual(shift.arrangement().arrangement_id, 'ew')
        self.assertEqual(shift.events(), events_before)

        # The only per-crew detour away from the blocked west edge would send
        # 乙 to the east exit already occupied by 甲's 2 people: 4 > 2.
        piecemeal_east = {
            '甲': CURRENT_EW_ROUTES['甲'],
            '乙': WalkRoute('乙', ('yi_east',), 'E', '临时想法：乙单独改东（未事先确认）'),
        }
        blockers = shift.walk_assignment_blockers(
            piecemeal_east, footprint=frozenset({'F', 'G', 'D'}))
        self.assertIn('exit_capacity_exceeded', codes(blockers))
        cap = next(b for b in blockers if b.code == 'exit_capacity_exceeded')
        self.assertEqual(cap.subject, 'E')
        self.assertIn('4 persons', cap.detail)

    def test_arrival_releases_F_west_edge_while_cutoff_keeps_in_transit_view(self):
        shift, at = open_reroute_drill()
        # The rejected reroute is part of the drill sequence but changes nothing.
        with self.assertRaises(Blocked):
            shift.reroute(at(5), 'T1', ('F', 'G', 'D'))

        cutoff = at(5, second=30)  # before the real arrival at minute 6

        # Historical cutoff: train still in transit on F-D -> F is occupied and
        # the then-valid arrangement is still 甲 east / 乙 west.
        old_snapshot = shift.snapshot(cutoff)
        self.assertEqual(old_snapshot.transfers['T1'].phase, TransferPhase.DISPATCHED)
        self.assertEqual(old_snapshot.transfers['T1'].route, ('F', 'D'))
        self.assertEqual(old_snapshot.transfers['T1'].footprint, frozenset({'F', 'D'}))
        old_plan = shift.arrangement(cutoff)
        self.assertEqual(old_plan.arrangement_id, 'ew')
        old_routes = {route.crew: route for route in old_plan.routes}
        self.assertEqual(old_routes['甲'].edges, ('jia_east',))
        self.assertEqual(old_routes['乙'].edges, ('yi_west',))
        self.assertEqual(old_routes['乙'].credential, CURRENT_EW_ROUTES['乙'].credential)
        f_before = shift.walk_edge_status('jia_west', cutoff=cutoff)
        self.assertFalse(f_before.available)
        self.assertTrue(any(conflict.startswith('shared_section:F')
                            for conflict in f_before.conflicts))
        g_before = shift.walk_edge_status('yi_west', cutoff=cutoff)
        self.assertTrue(g_before.available)

        # The original train truly arrives at D.
        shift.confirm_arrival(at(6), 'T1', 'T1 到达 D 并签收')
        now = shift.snapshot()
        self.assertEqual(now.transfers['T1'].phase, TransferPhase.ARRIVED)
        # Arrival phase semantics: only the destination D stays occupied.
        self.assertEqual(now.transfers['T1'].footprint, frozenset({'D'}))

        # F is released: the F-mapped west walk edge is usable again; the west
        # road used by 乙 (G) stays usable; the vehicle still occupies D.
        self.assertTrue(shift.walk_edge_status('jia_west').available)
        self.assertTrue(shift.walk_edge_status('yi_west').available)
        self.assertIn('D', now.transfers['T1'].footprint)

        # The pre-arrival cutoff query is unchanged by the later arrival.
        self.assertEqual(shift.snapshot(cutoff).transfers['T1'].phase,
                         TransferPhase.DISPATCHED)
        self.assertEqual(shift.arrangement(cutoff).arrangement_id, 'ew')
        self.assertFalse(shift.walk_edge_status('jia_west', cutoff=cutoff).available)


if __name__ == '__main__':
    unittest.main()
