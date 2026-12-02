from datetime import datetime, timedelta, timezone
import unittest

from rail_access.permits import Crew
from rail_access.review import (EvidenceConflict, ReviewError, Transcript,
                                Verdict, minimal_joint_roster)
from rail_access.shift import Blocked, Shift
from rail_access.topology import Isolation, Section, Topology

ZONE = 'zone_z'
TEN = timedelta(minutes=10)


def review_topology():
    return Topology([
        Section('north', ZONE),
        Section('south', ZONE),
        Section('sidings', 'zone_siding'),
    ], [
        ('north', 'south'), ('south', 'sidings'),
    ])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tz = timezone.utc
        self.shift = Shift(review_topology())
        self.shift.observe_isolation(
            datetime(2026, 3, 3, 7, 50, tzinfo=self.tz),
            ZONE, Isolation.ISOLATED)
        self.shift.observe_isolation(
            datetime(2026, 3, 3, 7, 50, tzinfo=self.tz),
            'zone_siding', Isolation.ISOLATED)

    def at(self, hour, minute):
        return datetime(2026, 3, 3, hour, minute, tzinfo=self.tz)

    def transcript(self, interruptions=(((8, 5), (8, 6)),),
                   coverage=((7, 50), (8, 30)), offsets=(timedelta(0), TEN),
                   transcript_id='rec-1', zone=ZONE):
        return Transcript(
            transcript_id, zone,
            (self.at(*coverage[0]), self.at(*coverage[1])),
            tuple((self.at(*start), self.at(*end)) for start, end in interruptions),
            offsets)

    def grant_two_crews(self, sections=('north', 'south'),
                        crews=(('A', 'jia'), ('B', 'yi'))):
        self.shift.grant(self.at(7, 58), 'P1', {
            crew: Crew({section})
            for (_, crew), section in zip(crews, sections)})

    def enter_clear(self, permit, crew, entered, cleared, tools=()):
        self.shift.enter(self.at(*entered), permit, crew)
        self.shift.clear_crew(self.at(*cleared), permit, crew, dict(tools),
                              f'{permit}/{crew} exit register')

    # ------------------------------------------------------------------
    # The full night shift: joint case first, clock voucher afterwards,
    # contradictory voucher rejected, historical cutoff untouched.
    # ------------------------------------------------------------------

    def test_night_shift_joint_case_then_clock_voucher(self):
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 4), (8, 6))
        self.enter_clear('P1', 'yi', (8, 14), (8, 16))

        review = self.shift.open_review(self.at(9, 0), 'RV-1', [self.transcript()])
        self.assertEqual(review.verdict('P1', 'jia'), Verdict.PENDING)
        self.assertEqual(review.verdict('P1', 'yi'), Verdict.PENDING)
        self.assertEqual(len(review.interpretations), 2)
        # The joint fact is available even before any case is signed.
        self.assertTrue(
            review.joint_exposure((('P1', 'jia'), ('P1', 'yi'))))
        self.assertFalse(review.joint_exposure((('P1', 'jia'),)))
        self.assertFalse(review.joint_exposure((('P1', 'yi'),)))

        # A singleton individual case cannot be supported yet.
        with self.assertRaises(ReviewError):
            self.shift.file_joint_case(
                self.at(9, 5), 'RV-1', 'C-yi', (('P1', 'yi'),),
                'premature individual filing')

        case = self.shift.file_joint_case(
            self.at(9, 5), 'RV-1', 'C-1',
            (('P1', 'jia'), ('P1', 'yi')),
            'at least one exposed per recorder rec-1')
        self.assertEqual(case.roster, (('P1', 'jia'), ('P1', 'yi')))
        self.assertEqual(case.assertion,
                         {'kind': 'at_least_one_exposed',
                          'members': (('P1', 'jia'), ('P1', 'yi'))})
        self.assertEqual(case.status, 'open')
        self.assertEqual(case.outcomes, ())
        # Neither crew is individually signed as confirmed at filing time.
        self.assertEqual(self.shift.review_report('RV-1').verdict('P1', 'jia'),
                         Verdict.PENDING)
        self.assertEqual(self.shift.review_report('RV-1').verdict('P1', 'yi'),
                         Verdict.PENDING)

        # Clock evidence locking the recorder to +10 minutes.
        voucher = self.shift.register_clock_voucher(
            self.at(9, 20), 'V-1', 'rec-1', TEN,
            'clock sync sheet pins rec-1 to +10min')
        self.assertEqual(voucher.offset, TEN)
        report = self.shift.review_report('RV-1')
        self.assertEqual(len(report.interpretations), 1)
        self.assertEqual(report.verdict('P1', 'yi'), Verdict.CONFIRMED)
        self.assertEqual(report.verdict('P1', 'jia'), Verdict.RULED_OUT)

        # The same exposure is recorded under the original joint case, not a new one.
        self.assertEqual(len(self.shift.cases()), 1)
        stored = self.shift.case('C-1')
        self.assertEqual(stored.status, 'satisfied')
        self.assertEqual(stored.evidence,
                         'at least one exposed per recorder rec-1')
        self.assertEqual(stored.opening_verdicts[('P1', 'jia')], Verdict.PENDING)
        self.assertEqual(stored.opening_verdicts[('P1', 'yi')], Verdict.PENDING)
        self.assertEqual(len(stored.opening_basis), 2)
        results = {outcome.member: outcome.verdict for outcome in stored.outcomes}
        self.assertEqual(results[('P1', 'yi')], Verdict.CONFIRMED)
        self.assertEqual(results[('P1', 'jia')], Verdict.RULED_OUT)
        self.assertTrue(all(outcome.voucher_id == 'V-1' for outcome in stored.outcomes))

        # Re-filing the same exposure as a new case is refused.
        with self.assertRaises(ReviewError):
            self.shift.file_joint_case(
                self.at(9, 25), 'RV-1', 'C-2', (('P1', 'yi'),),
                'duplicate exposure')

        # A contradictory voucher demanding offset 0 is rejected at validation
        # and changes nothing.
        with self.assertRaises(ReviewError):
            self.shift.register_clock_voucher(
                self.at(9, 30), 'V-bad', 'rec-1', timedelta(0),
                'conflicting sync sheet')
        self.assertEqual([v.voucher_id for v in self.shift.clock_vouchers()],
                         ['V-1'])
        self.assertEqual(self.shift.review_report('RV-1').verdict('P1', 'yi'),
                         Verdict.CONFIRMED)
        self.assertEqual(self.shift.case('C-1').status, 'satisfied')

        # Historical cutoff after jia's clearance and before yi's entry: the live
        # permit phases and isolation observations are exactly as they were.
        cutoff = self.at(8, 10)
        snap = self.shift.snapshot(cutoff)
        self.assertEqual(snap.isolation[ZONE], Isolation.ISOLATED)
        self.assertEqual(snap.permits['P1'].crews['jia'].phase.value, 'cleared')
        self.assertEqual(snap.permits['P1'].crews['yi'].phase.value, 'reserved')
        cutoff_events = self.shift.events(cutoff)
        self.assertEqual(
            [event.action for event in cutoff_events],
            ['isolation_observed', 'isolation_observed', 'permit_granted',
             'crew_entered', 'crew_cleared'])
        # The current view still shows what dispatch saw all shift: isolated.
        self.assertEqual(self.shift.snapshot().isolation[ZONE], Isolation.ISOLATED)
        self.assertEqual(self.shift.snapshot().permits['P1'].crews['yi'].phase.value,
                         'cleared')

    # ------------------------------------------------------------------
    # Boundary contacts: an interruption touching only an endpoint never
    # counts as exposure when full isolation coverage exists.
    # ------------------------------------------------------------------

    def test_interruption_touching_exit_only_is_ruled_out(self):
        self.grant_two_crews(sections=('north', 'south'))
        self.enter_clear('P1', 'jia', (8, 4), (8, 6))
        review = self.shift.open_review(self.at(9, 0), 'RV-boundary', [
            self.transcript(interruptions=(((8, 6), (8, 7)),))])
        self.assertEqual(review.verdict('P1', 'jia'), Verdict.RULED_OUT)

    def test_interruption_touching_entry_only_is_ruled_out(self):
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 6), (8, 8))
        review = self.shift.open_review(self.at(9, 0), 'RV-boundary-2', [
            self.transcript(interruptions=(((8, 5), (8, 6)),))])
        self.assertEqual(review.verdict('P1', 'jia'), Verdict.RULED_OUT)

    def test_positive_overlap_confirms_under_single_interpretation(self):
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 5), (8, 7))
        review = self.shift.open_review(self.at(9, 0), 'RV-hit', [
            self.transcript(offsets=(timedelta(0),))])
        self.assertEqual(review.verdict('P1', 'jia'), Verdict.CONFIRMED)

    # ------------------------------------------------------------------
    # Evidence conflicts: no crew may be signed off while the transcripts
    # disagree, and a voucher that creates a conflict is rejected wholesale.
    # ------------------------------------------------------------------

    def test_inconsistent_transcripts_report_conflict_and_block_filing(self):
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 10), (8, 20))
        first = Transcript('rec-1', ZONE,
                           (self.at(8, 0), self.at(8, 30)),
                           ((self.at(8, 10), self.at(8, 12)),),
                           (timedelta(0), TEN))
        second = Transcript('rec-2', ZONE,
                            (self.at(8, 0), self.at(8, 30)), (),
                            (timedelta(0), TEN))
        review = self.shift.open_review(self.at(9, 0), 'RV-conflict',
                                        [first, second])
        self.assertTrue(review.conflict)
        self.assertEqual(review.interpretations, ())
        self.assertIsNone(review.verdict('P1', 'jia'))
        with self.assertRaises(EvidenceConflict):
            self.shift.file_joint_case(
                self.at(9, 5), 'RV-conflict', 'C-x',
                (('P1', 'jia'),), 'cannot file on conflict')
        with self.assertRaises(ReviewError):
            self.shift.register_clock_voucher(
                self.at(9, 10), 'V-1', 'rec-1', timedelta(0),
                'still conflicting')
        self.assertEqual(self.shift.clock_vouchers(), ())

    def test_two_transcripts_keep_only_consistent_offset_combo(self):
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 20), (8, 22))
        first = Transcript('rec-1', ZONE,
                           (self.at(8, 0), self.at(8, 40)),
                           ((self.at(8, 10), self.at(8, 12)),),
                           (timedelta(0), TEN))
        second = Transcript('rec-2', ZONE,
                            (self.at(8, 10), self.at(8, 30)),
                            ((self.at(8, 20), self.at(8, 22)),),
                            (timedelta(0), TEN))
        review = self.shift.open_review(self.at(9, 0), 'RV-two',
                                        [first, second])
        self.assertFalse(review.conflict)
        self.assertEqual(len(review.interpretations), 1)
        mapping = dict(review.interpretations[0].mapping)
        self.assertEqual(mapping['rec-1'], TEN)
        self.assertEqual(mapping['rec-2'], timedelta(0))
        self.assertEqual(review.verdict('P1', 'jia'), Verdict.CONFIRMED)

    # ------------------------------------------------------------------
    # The frozen scope comes from successful ledger events only.
    # ------------------------------------------------------------------

    def test_withdrawal_and_failed_tool_count_are_not_departures(self):
        self.shift.grant(self.at(7, 58), 'P2', {
            'jia': Crew({'north'}, {'wrench': 1}),
            'bing': Crew({'south'}),
        })
        self.shift.withdraw_reservation(self.at(8, 2), 'P2', 'bing',
                                        'work cancelled')
        self.shift.enter(self.at(8, 4), 'P2', 'jia')
        with self.assertRaises(Blocked):
            self.shift.clear_crew(self.at(8, 5), 'P2', 'jia', {},
                                  'missing tools')
        self.shift.clear_crew(self.at(8, 6), 'P2', 'jia', {'wrench': 1},
                              'tools match')

        review = self.shift.open_review(self.at(9, 0), 'RV-scope',
                                        [self.transcript()])
        presences = {p.key: p for p in self.shift.review_presences('RV-scope')}
        self.assertEqual(set(presences), {('P2', 'jia')})
        self.assertEqual(presences[('P2', 'jia')].interval,
                         (self.at(8, 4), self.at(8, 6)))
        self.assertEqual(presences[('P2', 'jia')].zones, frozenset({ZONE}))
        # jia overlaps the 08:05-08:06 interruption under offset 0 only.
        self.assertEqual(review.verdict('P2', 'jia'), Verdict.PENDING)

    def test_uncleared_crew_blocks_review_opening(self):
        self.shift.grant(self.at(7, 58), 'P3', {'jia': Crew({'north'})})
        self.shift.enter(self.at(8, 4), 'P3', 'jia')
        with self.assertRaises(ReviewError):
            self.shift.open_review(self.at(9, 0), 'RV-open', [self.transcript()])
        self.assertEqual(self.shift.review_log(), ())

    def test_rejected_review_opening_commits_nothing(self):
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 5), (8, 7))
        first = self.transcript(transcript_id='r1')
        second = self.transcript(transcript_id='r2')
        with self.assertRaises(ReviewError):
            self.shift.open_review(self.at(9, 5), 'RV-bad', [first, first])
        # The failed 09:05 attempt left no timestamp or transcript behind.
        self.shift.open_review(self.at(9, 0), 'RV-good', [first, second])
        self.assertEqual(
            [entry.action for entry in self.shift.review_log()],
            ['review_opened'])
        self.assertEqual(
            sorted(self.shift.review_report('RV-good').verdicts),
            [('P1', 'jia')])

    # ------------------------------------------------------------------
    # Roster discipline: unsupported members are refused, redundant members
    # stripped; worst-case/best-case splicing never happens.
    # ------------------------------------------------------------------

    def test_joint_roster_rejects_unexposed_member_and_trims_redundancy(self):
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 4), (8, 6))
        self.enter_clear('P1', 'yi', (8, 14), (8, 16))
        self.shift.grant(self.at(9, 0), 'P4', {'ding': Crew({'sidings'})})
        self.shift.enter(self.at(9, 0), 'P4', 'ding')
        self.shift.clear_crew(self.at(9, 2), 'P4', 'ding', {}, 'ding exit')
        review = self.shift.open_review(self.at(9, 30), 'RV-roster',
                                        [self.transcript()])
        # ding is never exposed and cannot be carried on the case.
        with self.assertRaises(ReviewError):
            minimal_joint_roster(
                review, (('P1', 'jia'), ('P1', 'yi'), ('P4', 'ding')))
        # Duplicate members are collapsed and the minimal roster is exactly
        # the two crews needed to hit every interpretation.
        roster = minimal_joint_roster(
            review, (('P1', 'jia'), ('P1', 'yi'), ('P1', 'jia')))
        self.assertEqual(roster, (('P1', 'jia'), ('P1', 'yi')))
        with self.assertRaises(ReviewError):
            minimal_joint_roster(review, (('P1', 'yi'),))

    def test_review_layer_never_writes_the_ledger(self):
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 5), (8, 7))
        before = self.shift.events()
        self.shift.open_review(self.at(9, 0), 'RV-layer', [
            self.transcript(offsets=(timedelta(0),))])
        self.shift.register_clock_voucher(
            self.at(9, 10), 'V-1', 'rec-1', timedelta(0),
            'single offset pinned')
        self.assertEqual(self.shift.events(), before)
        self.assertEqual(
            [entry.action for entry in self.shift.review_log()],
            ['review_opened', 'clock_voucher_registered'])

    def test_transcript_validation_and_duplicate_registration(self):
        with self.assertRaises(ReviewError):
            Transcript('bad', ZONE, (self.at(8, 10), self.at(8, 10)), (),
                       (timedelta(0),))
        with self.assertRaises(ReviewError):
            Transcript('bad', ZONE,
                       (self.at(8, 0), self.at(8, 30)),
                       (((8, 40), (8, 41)),),
                       (timedelta(0),))
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 4), (8, 6))
        self.shift.open_review(self.at(9, 0), 'RV-dup', [self.transcript()])
        with self.assertRaises(ReviewError):
            self.shift.open_review(self.at(9, 1), 'RV-dup2',
                                   [self.transcript()])
        with self.assertRaises(ReviewError):
            self.shift.register_clock_voucher(
                self.at(9, 2), 'V-x', 'rec-1', timedelta(minutes=7),
                'offset not offered')

    def test_coverage_gap_keeps_crew_pending(self):
        # Without full coverage across on-site time, a crew cannot be ruled out.
        self.grant_two_crews()
        self.enter_clear('P1', 'jia', (8, 4), (8, 12))
        review = self.shift.open_review(self.at(9, 0), 'RV-gap', [
            self.transcript(coverage=((8, 0), (8, 10)))])
        self.assertEqual(review.verdict('P1', 'jia'), Verdict.PENDING)


if __name__ == '__main__':
    unittest.main()
