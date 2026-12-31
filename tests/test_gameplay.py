"""Game outcomes are measured from act changes and life counters, without a ROM."""

import unittest

from benchmark_gameplay import STARTS, GameplayLog


def observe(log, frame, zone, act, x, lives=3, rings=0):
    log.record(None, frame, dict(zone=zone, act=act, x_pos=x, lives=lives, rings=rings), act_max_x=x)


class GameplayLogTests(unittest.TestCase):
    def test_each_save_starts_with_zero_clears_even_when_legacy_reset_is_empty(self):
        self.assertEqual(len(STARTS), 17)
        log = GameplayLog("MarbleZone.Act1")
        log.record(None, 0, {})
        observe(log, 1, 2, 0, 140)
        self.assertEqual(log.clears, [])
        self.assertEqual(log.first_peak, 140)

    def test_screen_edge_and_respawn_are_not_finishes(self):
        log = GameplayLog("GreenHillZone.Act3")
        observe(log, 1, 0, 2, 10020, rings=12)
        observe(log, 2, 0, 2, 10050, lives=4)
        observe(log, 3, 0, 2, 300, lives=3)
        self.assertEqual(log.deaths, [3])
        self.assertFalse(log.clears)
        self.assertEqual(log.first_peak, 10050)
        self.assertEqual(log.first_rings, 12)

    def test_actual_zone_order_and_first_peak_isolation(self):
        log = GameplayLog("SpringYardZone.Act3")
        observe(log, 1, 4, 2, 100)
        observe(log, 2, 4, 2, 11000)
        observe(log, 3, 1, 0, 25)
        observe(log, 4, 1, 0, 12000)
        self.assertEqual(log.clears, [dict(zone=4, act=2, frame=3, peak_x=11000)])
        self.assertEqual(log.first_peak, 11000)

    def test_marble_clear_requires_all_three_ordered_transitions(self):
        log = GameplayLog("MarbleZone.Act1")
        observe(log, 1, 2, 0, 48)
        observe(log, 2, 2, 0, 6439)
        observe(log, 3, 2, 2, 6439)  # A skipped act is not a clear.
        observe(log, 4, 2, 1, 6439)
        observe(log, 5, 2, 1, 48)
        observe(log, 6, 2, 2, 6439)
        observe(log, 7, 2, 2, 6656)
        self.assertEqual(len(log.clears), 2)
        observe(log, 8, 4, 0, 6656)
        observe(log, 9, 4, 0, 48)
        self.assertEqual(
            [(c["zone"], c["act"], c["frame"]) for c in log.clears],
            [(2, 0, 4), (2, 1, 6), (2, 2, 8)],
        )
        self.assertEqual(log.first_peak, 6439)
        self.assertFalse(log.deaths)

    def test_unexpected_start_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "Unexpected starting act"):
            observe(GameplayLog("GreenHillZone.Act1"), 1, 0, 1, 10)
