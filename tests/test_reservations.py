from datetime import datetime, timedelta, timezone
import unittest

from rail_access.permits import CrewPhase
from rail_access.shift import Blocked, ReservationPhase, Shift
from rail_access.topology import Isolation, Section, Topology


def codes(blocked):
    return {blocker.code for blocker in blocked.blockers}


class ReservationCase(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
        self.ten = timedelta(minutes=10)

    def at(self, minute):
        return self.start + timedelta(minutes=minute)

    def isolated_shift(self, sections):
        shift = Shift(Topology(sections, []))
        for zone in sorted(shift.topology.zones):
            shift.observe_isolation(self.at(0), zone, Isolation.ISOLATED)
        return shift

    def track_shift(self):
        return self.isolated_shift([Section('track', 'yard')])

    def book(self, shift, reference, starts, section='track', tools=None, minute=0):
        return shift.book_reservation(
            self.at(minute), reference,
            [self.at(minute) for minute in starts], self.ten, {section}, tools)

    def clear_and_handover(self, shift, reference, section, minute, tools=None):
        shift.clear_crew(self.at(minute), reference, 'crew', tools or {}, 'exit register')
        shift.handover(self.at(minute), section, reference, 'section handover record')


class BookingPublishingTests(ReservationCase):
    def test_deferred_publish_keeps_all_three_bookings_and_orders_them(self):
        shift = self.track_shift()
        # 接单阶段只承诺可行性：三张依次到达都能接下，因为没有任何时刻被固定。
        self.book(shift, 'A', [60, 70])
        self.book(shift, 'B', [70, 80])
        self.book(shift, 'C', [60])
        for reference in ('A', 'B', 'C'):
            self.assertIs(shift.reservation_status(reference), ReservationPhase.BOOKED)
            self.assertIsNone(shift.reservation(reference).published_at)
            self.assertTrue(shift.reservation_fulfillable(reference))
        # 纯预约不产生现场许可、占用或进场事件。
        self.assertEqual(shift.snapshot().permits, {})
        self.assertFalse(any(status.pending_handover
                             for status in shift.snapshot().sections.values()))
        self.assertNotIn('crew_entered', {event.action for event in shift.events()})

        published = shift.publish_schedule(self.at(30))
        self.assertEqual(published, {'C': self.at(60), 'A': self.at(70), 'B': self.at(80)})
        self.assertEqual(shift.reservation('A').published_at, self.at(70))
        self.assertEqual(shift.reservation('B').published_at, self.at(80))
        self.assertEqual(shift.reservation('C').published_at, self.at(60))

        # 已发布时刻即开工指令：实际开工按发布时刻逐张兑现（半开区间可相邻，
        # 但现场进场仍须前一张完成人员撤离与区段交接）。
        shift.start_reservation(self.at(60), 'C', self.at(60))
        self.clear_and_handover(shift, 'C', 'track', 65)
        shift.start_reservation(self.at(70), 'A')
        self.clear_and_handover(shift, 'A', 'track', 75)
        shift.start_reservation(self.at(80), 'B')
        for reference in ('A', 'B', 'C'):
            self.assertIs(shift.reservation_status(reference), ReservationPhase.STARTED)
            self.assertEqual(shift.snapshot().permits[reference].crews['crew'].phase,
                             CrewPhase.ON_SITE if reference == 'B' else CrewPhase.CLEARED)

    def test_publishing_early_locks_times_and_rejects_the_late_booking(self):
        shift = self.track_shift()
        self.book(shift, 'A', [60, 70], minute=1)
        self.assertEqual(shift.publish_schedule(self.at(2)), {'A': self.at(60)})
        self.book(shift, 'B', [70, 80], minute=3)
        self.assertEqual(shift.publish_schedule(self.at(4)), {'B': self.at(70)})

        before = shift.events()
        with self.assertRaises(Blocked) as caught:
            self.book(shift, 'C', [60], minute=5)
        self.assertEqual(codes(caught.exception), {'reservation_overbooked'})
        # 被拒绝的接单不留下任何事件，也不改动既有预约。
        self.assertEqual(shift.events(), before)
        self.assertNotIn('C', shift.reservations())

        # 已发出的时刻拿不回来：甲乙仍按原时刻兑现。
        shift.start_reservation(self.at(60), 'A')
        self.clear_and_handover(shift, 'A', 'track', 65)
        shift.start_reservation(self.at(70), 'B')
        self.assertEqual(shift.reservation('A').started_at, self.at(60))
        self.assertEqual(shift.reservation('B').started_at, self.at(70))
        # 重复发布不重写已发出的时刻。
        self.assertEqual(shift.publish_schedule(self.at(75)), {})
        self.assertEqual(shift.reservation('A').published_at, self.at(60))

    def test_missed_reservation_is_queryable_and_stops_blocking_others(self):
        shift = self.track_shift()
        self.book(shift, 'late', [30], minute=20)
        self.assertIs(shift.reservation_status('late'), ReservationPhase.BOOKED)
        shift.observe_isolation(self.at(31), 'yard', Isolation.ISOLATED)
        self.assertIs(shift.reservation_status('late'), ReservationPhase.MISSED)
        self.assertFalse(shift.reservation_fulfillable('late'))

        # 错过的预约仍可查到，候选时刻原样保留，没有被悄悄移到候选以外。
        self.assertEqual(shift.reservation('late').candidates, (self.at(30),))
        self.assertIsNone(shift.reservation('late').published_at)
        self.assertIsNone(shift.reservation('late').started_at)
        # 它不再阻挡同区段的新预约（若仍参与排程，同区段 00:40 会被其区间挡住）。
        self.book(shift, 'fresh', [40], minute=31)
        self.assertIs(shift.reservation_status('fresh'), ReservationPhase.BOOKED)
        self.assertTrue(shift.reservation_fulfillable('fresh'))
        # 错过的预约不能被发布或开工；发布只覆盖仍可兑现的预约。
        self.assertEqual(shift.publish_schedule(self.at(32)), {'fresh': self.at(40)})
        self.assertIsNone(shift.reservation('late').published_at)
        with self.assertRaises(Blocked) as caught:
            shift.start_reservation(self.at(40), 'late', self.at(30))
        self.assertEqual(codes(caught.exception), {'reservation_missed'})

        # 接单时所有候选都已过期的预约直接被拒，不进入台账。
        before = shift.events()
        with self.assertRaises(Blocked) as caught:
            self.book(shift, 'born_late', [5], minute=41)
        self.assertEqual(codes(caught.exception), {'reservation_missed'})
        self.assertEqual(shift.events(), before)
        self.assertNotIn('born_late', shift.reservations())

    def test_overlap_rule_uses_topology_conflicts_and_half_open_intervals(self):
        shift = self.isolated_shift([
            Section('p', 'zone_one'),
            Section('q', 'zone_two'),
            Section('x', 'zone_three', {'fence'}),
            Section('y', 'zone_four', {'fence'}),
        ])
        shift.book_reservation(self.at(0), 'one', [self.at(60)], self.ten, {'p'})
        # 不同隔离区、不同区段、无共防护边界：同一时刻也不冲突。
        shift.book_reservation(self.at(0), 'two', [self.at(60)], self.ten, {'q'})
        # x 与 y 名称和隔离区都不同，但共用防护边界 fence：区间交叠时相斥。
        shift.book_reservation(self.at(0), 'three', [self.at(60)], self.ten, {'x'})
        with self.assertRaises(Blocked) as caught:
            shift.book_reservation(self.at(0), 'four', [self.at(60)], self.ten, {'y'})
        self.assertEqual(codes(caught.exception), {'reservation_overbooked'})
        # 半开区间：整点相邻不相交，同区段也能排下。
        shift.book_reservation(self.at(0), 'five', [self.at(70)], self.ten, {'p'})
        schedule = shift.publish_schedule(self.at(10))
        self.assertEqual(schedule['one'], self.at(60))
        self.assertEqual(schedule['five'], self.at(70))
        # 相邻时刻让共边界的两张也能各占一个合法位置。
        shift.book_reservation(self.at(11), 'six', [self.at(70)], self.ten, {'y'})
        schedule = shift.publish_schedule(self.at(12))
        self.assertEqual(schedule['six'], self.at(70))

    def test_booking_validates_its_inputs_and_rejects_duplicates(self):
        shift = self.track_shift()
        self.book(shift, 'A', [60])
        with self.assertRaises(ValueError):
            shift.book_reservation(self.at(1), 'A', [self.at(61)], self.ten, {'track'})
        with self.assertRaises(ValueError):
            shift.book_reservation(self.at(1), 'naive',
                                   [datetime(2026, 3, 1, 1, 0)], self.ten, {'track'})
        with self.assertRaises(ValueError):
            shift.book_reservation(self.at(1), 'zero', [self.at(61)],
                                   timedelta(0), {'track'})


class StartAndSiteAccessTests(ReservationCase):
    def setUp(self):
        super().setUp()
        # 同一隔离区内两个名称不同的区段。
        self.shift = self.isolated_shift([
            Section('north', 'shared_zone'),
            Section('south', 'shared_zone'),
        ])

    def book_pair(self):
        self.shift.book_reservation(self.at(0), 'C', [self.at(60)], self.ten,
                                    {'north'}, {'torch': 2})
        self.shift.book_reservation(self.at(1), 'A', [self.at(60), self.at(70)],
                                    self.ten, {'south'}, {'wrench': 1})

    def test_early_start_is_refused_while_it_would_steal_the_only_slot(self):
        self.book_pair()
        before = self.shift.events()
        with self.assertRaises(Blocked) as caught:
            self.shift.start_reservation(self.at(60), 'A', self.at(60))
        self.assertEqual(codes(caught.exception), {'reservation_overbooked'})
        self.assertEqual(self.shift.events(), before)
        self.assertNotIn('A', self.shift.snapshot().permits)
        self.assertIsNone(self.shift.reservation('A').started_at)
        self.assertIs(self.shift.reservation_status('A'), ReservationPhase.BOOKED)
        # 丙的安排仍可兑现，甲没有生成许可或进场事件。
        self.assertTrue(self.shift.reservation_fulfillable('C'))
        self.assertNotIn('crew_entered',
                         {event.action for event in self.shift.events()})

    def test_clearance_releases_occupancy_but_handover_evidence_still_guards_entry(self):
        self.book_pair()
        self.shift.start_reservation(self.at(60), 'C', self.at(60))
        self.assertEqual(
            self.shift.snapshot().permits['C'].crews['crew'].sections, frozenset({'north'}))
        self.assertEqual(
            self.shift.snapshot().permits['C'].crews['crew'].tools, {'torch': 2})
        # 排程足以把甲放在 01:10。
        self.assertEqual(self.shift.publish_schedule(self.at(65)), {'A': self.at(70)})

        # 到点时丙仍在场：排程不冲突，但现场占用与待交接同时拦下甲。
        with self.assertRaises(Blocked) as caught:
            self.shift.start_reservation(self.at(70), 'A')
        self.assertEqual(codes(caught.exception),
                         {'shared_isolation', 'handover_evidence_missing'})

        # 错误工具清单的撤离同样被拒绝且不改变状态。
        with self.assertRaises(Blocked) as caught:
            self.shift.clear_crew(self.at(70), 'C', 'crew', {'torch': 1}, 'wrong list')
        self.assertEqual(codes(caught.exception), {'tool_inventory_mismatch'})
        self.shift.clear_crew(self.at(70), 'C', 'crew', {'torch': 2}, 'tools returned')

        # permits.py 的班组阶段变化解除了现场占用……
        self.assertEqual(self.shift.snapshot().permits['C'].occupied, frozenset())
        # ……但 shift.py 的进场判断仍读取尚未完成的区段交接。
        with self.assertRaises(Blocked) as caught:
            self.shift.start_reservation(self.at(70), 'A')
        self.assertEqual(codes(caught.exception), {'handover_evidence_missing'})
        self.assertNotIn('A', self.shift.snapshot().permits)

        # 计划结束时刻（01:10）不能替代任何一步：交接完成后甲才能开工。
        self.shift.handover(self.at(70), 'north', 'C', 'handover pack signed')
        self.shift.start_reservation(self.at(70), 'A')
        self.assertIs(self.shift.reservation_status('A'), ReservationPhase.STARTED)
        self.assertEqual(self.shift.reservation('A').started_at, self.at(70))
        self.assertEqual(self.shift.snapshot().permits['A'].crews['crew'].phase,
                         CrewPhase.ON_SITE)
        self.assertEqual(self.shift.reservation('A').permit, 'A')

    def test_snapshot_before_start_shows_crew_inside_and_other_reservation_idle(self):
        self.book_pair()
        self.shift.start_reservation(self.at(60), 'C', self.at(60))
        self.shift.publish_schedule(self.at(65))
        # 尝试开工失败不留痕迹。
        with self.assertRaises(Blocked):
            self.shift.start_reservation(self.at(70), 'A')

        past = self.shift.snapshot(self.at(69))
        self.assertEqual(past.permits['C'].crews['crew'].phase, CrewPhase.ON_SITE)
        self.assertNotIn('A', past.permits)
        self.assertIs(self.shift.reservation_status('C', self.at(69)),
                      ReservationPhase.STARTED)
        self.assertIs(self.shift.reservation_status('A', self.at(69)),
                      ReservationPhase.PUBLISHED)
        actions = {event.action for event in self.shift.events(self.at(69))}
        self.assertIn('crew_entered', actions)
        entered = [event.subject for event in self.shift.events(self.at(69))
                   if event.action == 'crew_entered']
        self.assertEqual(entered, [('C', 'crew')])


class QueryAndStartRulesTests(ReservationCase):
    def test_statuses_distinguish_booking_published_time_and_actual_start(self):
        shift = self.track_shift()
        self.book(shift, 'job', [60, 90])
        self.assertIs(shift.reservation_status('job'), ReservationPhase.BOOKED)
        self.assertEqual(shift.publish_schedule(self.at(10)), {'job': self.at(60)})
        self.assertIs(shift.reservation_status('job'), ReservationPhase.PUBLISHED)
        # 已发布时刻被锁定：换时刻开工被拒绝，且不产生事件。
        before = shift.events()
        with self.assertRaises(Blocked) as caught:
            shift.start_reservation(self.at(60), 'job', self.at(90))
        self.assertEqual(codes(caught.exception),
                         {'reservation_published_time_locked'})
        self.assertEqual(shift.events(), before)
        # 没到点开工也被拒绝。
        with self.assertRaises(Blocked) as caught:
            shift.start_reservation(self.at(55), 'job')
        self.assertEqual(codes(caught.exception), {'reservation_wrong_time'})
        shift.start_reservation(self.at(60), 'job')
        self.assertIs(shift.reservation_status('job'), ReservationPhase.STARTED)
        with self.assertRaises(Blocked) as caught:
            shift.start_reservation(self.at(61), 'job')
        self.assertEqual(codes(caught.exception), {'reservation_already_started'})

    def test_unpublished_reservation_can_start_on_an_explicit_dispatch_order(self):
        shift = self.track_shift()
        self.book(shift, 'job', [60, 70])
        # 接单本身不发许可；值班员到点给出具体时刻的动作才核对并放行。
        self.assertNotIn('job', shift.snapshot().permits)
        shift.start_reservation(self.at(60), 'job', self.at(60))
        self.assertIn('job', shift.snapshot().permits)
        self.assertEqual(shift.reservation('job').started_at, self.at(60))
        actions = [event.action for event in shift.events()]
        self.assertEqual(actions.count('permit_granted'), 1)
        self.assertIn('crew_entered', actions)
        self.assertIn('reservation_started', actions)

    def test_start_inside_an_unisolated_zone_is_refused_without_side_effects(self):
        shift = self.track_shift()
        shift.observe_isolation(self.at(0), 'yard', Isolation.UNKNOWN)
        self.book(shift, 'job', [60])
        before = shift.events()
        with self.assertRaises(Blocked) as caught:
            shift.start_reservation(self.at(60), 'job', self.at(60))
        self.assertEqual(codes(caught.exception), {'isolation_unknown'})
        self.assertEqual(shift.events(), before)
        self.assertNotIn('job', shift.snapshot().permits)
        self.assertIsNone(shift.reservation('job').started_at)

    def test_unknown_references_are_key_errors(self):
        shift = self.track_shift()
        with self.assertRaises(KeyError):
            shift.reservation('ghost')
        with self.assertRaises(KeyError):
            shift.reservation_status('ghost')
        with self.assertRaises(KeyError):
            shift.start_reservation(self.at(0), 'ghost')


if __name__ == '__main__':
    unittest.main()
