from datetime import datetime, timedelta, timezone
import unittest

from rail_access.demo import demo_topology
from rail_access.permits import Crew
from rail_access.shift import Blocked, Shift
from rail_access.topology import Isolation
from rail_access.transfers import Parcel, TransferPhase, pack_parcels


def codes(blockers):
    return {blocker.code for blocker in blockers}


ROUTE = ('loading_track', 'east_approach', 'platform')


class SealedTransferTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 3, 1, 7, tzinfo=timezone.utc)
        self.shift = Shift(demo_topology())
        for zone in sorted(self.shift.topology.zones):
            self.shift.observe_isolation(self.start, zone, Isolation.ISOLATED)

    def at(self, minute):
        return self.start + timedelta(minutes=minute)

    def prepare(self, permit='work', section='platform'):
        self.shift.grant(self.at(1), permit, {'crew': Crew({section})})
        self.shift.enter(self.at(2), permit, 'crew')

    def dispatch(self, parcels, seals, capacity, instruction='load', minute=3):
        self.shift.dispatch_sealed(self.at(minute), instruction, 'work', ROUTE,
                                   'fasteners', parcels, seals, capacity)
        return self.shift.snapshot().transfers[instruction]

    def arrive_and_close(self, instruction='load', seals=(), section='platform',
                         arrive=4, close=5):
        self.shift.confirm_arrival(self.at(arrive), instruction, 'delivery receipt',
                                   section=section, seals=seals)
        self.shift.close_transfer(self.at(close), instruction, 'counted and released')

    def test_overstuffed_seals_refuse_dispatch_and_leave_everything_in_place(self):
        self.prepare()
        parcels = [Parcel('p1', 'A', 2), Parcel('p2', 'A', 2), Parcel('p3', 'A', 2)]
        # total volume 6 equals total capacity 2x3, yet no parcel pair fits one seal
        self.assertIsNone(pack_parcels(parcels, ('S1', 'S2'), 3))
        before = self.shift.events()
        with self.assertRaises(Blocked) as caught:
            self.dispatch(parcels, ('S1', 'S2'), 3)
        self.assertEqual(codes(caught.exception.blockers), {'packing_infeasible'})
        self.assertEqual(self.shift.events(), before)
        self.assertNotIn('load', self.shift.snapshot().transfers)
        # parcels were not consigned: one seal each loads the same items
        transfer = self.dispatch(parcels, ('S1', 'S2', 'S3'), 3)
        self.assertEqual([package.parcels for package in transfer.packages],
                         [(parcels[0],), (parcels[1],), (parcels[2],)])

    def test_mixed_grouping_when_batches_cannot_stay_separate(self):
        self.prepare()
        parcels = ([Parcel(f'A{i}', 'A', 1) for i in (1, 2, 3)]
                   + [Parcel('B1', 'B', 1)]
                   + [Parcel(f'C{i}', 'C', 1) for i in (1, 2)])
        # three batches but only two seals: per-batch packing cannot fit
        transfer = self.dispatch(parcels, ('S1', 'S2'), 3)
        self.assertEqual(len(transfer.packages), 2)
        items = sorted(parcel.item for package in transfer.packages
                       for parcel in package.parcels)
        self.assertEqual(items, sorted(parcel.item for parcel in parcels))
        composition = sorted(tuple(sorted(package.batches))
                             for package in transfer.packages)
        self.assertEqual(composition, [('A',), ('B', 'C')])
        pure_a = next(package for package in transfer.packages
                      if package.batches == {'A'})
        self.assertEqual(sorted(parcel.item for parcel in pure_a.parcels),
                         ['A1', 'A2', 'A3'])

    def test_default_packing_keeps_batches_apart_so_recall_holds_only_that_batch(self):
        self.prepare()
        parcels = [Parcel('A1', 'A', 1), Parcel('A2', 'A', 1),
                   Parcel('B1', 'B', 1), Parcel('B2', 'B', 1)]
        # one shared seal would fit all four; the default still splits by batch
        transfer = self.dispatch(parcels, ('S1', 'S2'), 4)
        composition = {package.seal: sorted(package.batches)
                       for package in transfer.packages}
        self.assertEqual(composition, {'S1': ['A'], 'S2': ['B']})
        self.arrive_and_close(seals=('S1', 'S2'))
        self.shift.recall_batch(self.at(6), 'B', 'supplier notice B-7')
        self.assertEqual({standing.seal: standing.held
                          for standing in self.shift.stock_packages()},
                         {'S1': False, 'S2': True})
        with self.assertRaises(Blocked) as caught:
            self.shift.issue_package(self.at(7), 'S2', 'crew-beta')
        self.assertEqual(codes(caught.exception.blockers), {'batch_recalled'})
        self.shift.issue_package(self.at(7), 'S1', 'crew-alpha')
        self.assertEqual(self.shift.snapshot().packages['S1'].issued_to, 'crew-alpha')

    def test_receipt_needs_every_seal_at_the_destination_before_stock_exists(self):
        self.prepare()
        parcels = [Parcel('A1', 'A', 1), Parcel('A2', 'A', 1),
                   Parcel('B1', 'B', 1), Parcel('B2', 'B', 1)]
        self.dispatch(parcels, ('S1', 'S2'), 4)
        with self.assertRaises(Blocked) as caught:
            self.shift.grant(self.at(4), 'east', {'crew': Crew({'east_approach'})})
        self.assertIn('vehicle_channel', codes(caught.exception.blockers))
        since_dispatch = self.shift.events()
        # a receipt missing one seal verifies nothing and moves nothing
        with self.assertRaises(Blocked) as caught:
            self.shift.confirm_arrival(self.at(4), 'load', 'partial receipt',
                                       section='platform', seals=('S1',))
        self.assertEqual(codes(caught.exception.blockers), {'seal_report_mismatch'})
        # signing anywhere but the current destination is rejected too
        with self.assertRaises(Blocked) as caught:
            self.shift.confirm_arrival(self.at(4), 'load', 'wrong place',
                                       section='east_approach', seals=('S1', 'S2'))
        self.assertEqual(codes(caught.exception.blockers), {'receipt_section_mismatch'})
        self.assertEqual(self.shift.events(), since_dispatch)
        transfer = self.shift.snapshot().transfers['load']
        self.assertEqual(transfer.phase, TransferPhase.DISPATCHED)
        self.assertEqual(transfer.footprint, frozenset(ROUTE))
        self.assertEqual(self.shift.stock_packages(), ())
        with self.assertRaises(Blocked) as caught:
            self.shift.issue_package(self.at(4), 'S1', 'crew-alpha')
        self.assertEqual(codes(caught.exception.blockers), {'package_not_received'})
        with self.assertRaises(Blocked) as caught:
            self.shift.grant(self.at(4), 'east', {'crew': Crew({'east_approach'})})
        self.assertIn('vehicle_channel', codes(caught.exception.blockers))
        # the complete seal report at the destination signs the packages in
        self.shift.confirm_arrival(self.at(5), 'load', 'delivery receipt',
                                   section='platform', seals=('S2', 'S1'))
        transfer = self.shift.snapshot().transfers['load']
        self.assertEqual(transfer.phase, TransferPhase.ARRIVED)
        self.assertEqual(transfer.footprint, frozenset({'platform'}))
        self.shift.grant(self.at(5), 'east', {'crew': Crew({'east_approach'})})
        self.assertEqual({standing.seal for standing in self.shift.stock_packages()},
                         {'S1', 'S2'})
        # closing releases the vehicle; the received packages stay issuable
        self.shift.close_transfer(self.at(6), 'load', 'counted and released')
        self.assertEqual(self.shift.snapshot().transfers['load'].footprint, frozenset())
        self.assertEqual({standing.seal for standing in self.shift.stock_packages()},
                         {'S1', 'S2'})
        self.shift.issue_package(self.at(7), 'S1', 'crew-alpha')

    def test_issued_recalled_package_is_tracked_for_recovery_without_restocking(self):
        self.prepare()
        parcels = ([Parcel('A1', 'A', 1), Parcel('A2', 'A', 1)]
                   + [Parcel(f'B{i}', 'B', 1) for i in (1, 2, 3, 4)])
        transfer = self.dispatch(parcels, ('S1', 'S2', 'S3'), 2)
        packing = {package.seal: sorted(package.batches)
                   for package in transfer.packages}
        self.assertEqual(packing, {'S1': ['A'], 'S2': ['B'], 'S3': ['B']})
        self.arrive_and_close(seals=('S1', 'S2', 'S3'))
        self.assertEqual({standing.seal for standing in self.shift.stock_packages()},
                         {'S1', 'S2', 'S3'})
        # one package with B leaves with a crew; one B package and one pure A stay
        self.shift.issue_package(self.at(6), 'S2', 'crew-alpha')
        with self.assertRaises(Blocked) as caught:
            self.shift.issue_package(self.at(6), 'S2', 'crew-beta')
        self.assertEqual(codes(caught.exception.blockers), {'package_already_issued'})
        self.shift.recall_batch(self.at(7), 'B', 'supplier notice B-7')
        with self.assertRaises(Blocked) as caught:
            self.shift.issue_package(self.at(8), 'S3', 'crew-beta')
        self.assertEqual(codes(caught.exception.blockers), {'batch_recalled'})
        self.shift.issue_package(self.at(8), 'S1', 'crew-beta')
        # the issued package is listed for recovery with its crew and seal
        (recovery,) = self.shift.pending_recoveries()
        self.assertEqual(recovery.seal, 'S2')
        self.assertEqual(recovery.issued_to, 'crew-alpha')
        self.assertEqual(recovery.batches, frozenset({'B'}))
        self.assertEqual(recovery.instruction, 'load')
        self.assertEqual(recovery.section, 'platform')
        # it is not restocked and the original issue is not erased
        self.assertEqual({standing.seal: standing.held
                          for standing in self.shift.stock_packages()},
                         {'S3': True})
        self.assertIn(('package_issued', ('S2', 'crew-alpha')),
                      [(event.action, event.subject) for event in self.shift.events()])
        self.assertEqual(self.shift.snapshot().packages['S2'].issued_to, 'crew-alpha')
        # the grouping fixed at dispatch is not resealed by the recall
        self.assertEqual({package.seal: sorted(package.batches)
                          for package in self.shift.snapshot().transfers['load'].packages},
                         packing)
        # cutoff before the notice: the issue is visible, the recovery is not
        self.assertEqual(self.shift.pending_recoveries(self.at(6)), ())
        self.assertEqual(self.shift.snapshot(self.at(6)).packages['S2'].issued_to,
                         'crew-alpha')
        self.assertIn(('package_issued', ('S2', 'crew-alpha')),
                      [(event.action, event.subject)
                       for event in self.shift.events(self.at(6))])
        self.assertEqual({standing.seal: standing.held
                          for standing in self.shift.stock_packages(self.at(6))},
                         {'S1': False, 'S3': False})

    def test_dispatch_cannot_reuse_live_items_or_recalled_batches(self):
        self.prepare()
        self.dispatch([Parcel('p1', 'A', 1)], ('S1',), 1, instruction='first')
        # a second loading elsewhere in the yard still cannot borrow the parcel
        self.shift.grant(self.at(3), 'remote', {'crew': Crew({'remote_siding'})})
        self.shift.enter(self.at(3), 'remote', 'crew')
        with self.assertRaises(Blocked) as caught:
            self.shift.dispatch_sealed(self.at(4), 'second', 'remote', ('remote_siding',),
                                       'fasteners', [Parcel('p1', 'A', 1)], ('S2',), 1)
        self.assertEqual(codes(caught.exception.blockers), {'item_already_consigned'})
        self.arrive_and_close('first', seals=('S1',))
        # a closed order no longer occupies its parcels
        self.shift.dispatch_sealed(self.at(6), 'second', 'remote', ('remote_siding',),
                                   'fasteners', [Parcel('p1', 'A', 1)], ('S2',), 1)
        self.arrive_and_close('second', seals=('S2',), section='remote_siding',
                              arrive=7, close=8)
        self.shift.recall_batch(self.at(9), 'A', 'supplier notice A-3')
        with self.assertRaises(Blocked) as caught:
            self.shift.dispatch_sealed(self.at(10), 'third', 'remote', ('remote_siding',),
                                       'fasteners', [Parcel('p2', 'A', 1)], ('S3',), 1)
        self.assertEqual(codes(caught.exception.blockers), {'batch_recalled'})
        self.shift.dispatch_sealed(self.at(10), 'third', 'remote', ('remote_siding',),
                                   'fasteners', [Parcel('p2', 'B', 1)], ('S3',), 1)

    def test_plain_text_transfers_keep_the_original_interface(self):
        self.prepare()
        self.shift.dispatch(self.at(3), 'plain', 'work', ROUTE, 'ballast')
        with self.assertRaises(ValueError):
            self.shift.confirm_arrival(self.at(4), 'plain', 'receipt', seals=('S1',))
        self.shift.confirm_arrival(self.at(4), 'plain', 'delivery receipt')
        self.assertEqual(self.shift.snapshot().transfers['plain'].phase,
                         TransferPhase.ARRIVED)
        self.assertEqual(self.shift.stock_packages(), ())

    def test_packing_input_validation(self):
        with self.assertRaises(ValueError):
            pack_parcels([], ('S1',), 1)
        with self.assertRaises(ValueError):
            pack_parcels([Parcel('p1', 'A', 1), Parcel('p1', 'A', 1)], ('S1',), 2)
        with self.assertRaises(ValueError):
            pack_parcels([Parcel('p1', 'A', 1)], (), 1)
        with self.assertRaises(ValueError):
            pack_parcels([Parcel('p1', 'A', 1)], ('S1', 'S1'), 1)
        with self.assertRaises(ValueError):
            pack_parcels([Parcel('p1', 'A', 1)], ('S1',), 0)
        with self.assertRaises(ValueError):
            Parcel('p1', 'A', 0)
        self.assertIsNone(pack_parcels([Parcel('p1', 'A', 5)], ('S1',), 3))
        with self.assertRaises(KeyError):
            self.shift.issue_package(self.at(1), 'S9', 'crew')


if __name__ == '__main__':
    unittest.main()
