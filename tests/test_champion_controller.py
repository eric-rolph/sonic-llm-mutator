"""Exercise the shipped controller through the same restricted loader as gameplay."""

import unittest
from pathlib import Path

from benchmark_gameplay import ACTS
from core.policy_loader import load_policy

CHAMPION = Path(__file__).resolve().parents[1] / "policies" / "champion_policy.py"
BUTTONS = {"R": "RIGHT", "J": "RIGHT,B", "L": "LEFT", "K": "LEFT,B", "B": "B", "D": "RIGHT,DOWN", "N": ""}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.player = load_policy(str(CHAMPION))
        if not hasattr(self.player, "_routes"):
            self.skipTest("Local training has replaced the route controller")

    def test_all_plans_play_the_exact_button_durations_from_an_empty_reset(self):
        routes = self.player._routes()
        self.assertEqual(set(routes), set(ACTS[:-1]))
        for start, (moves, checks) in routes.items():
            with self.subTest(start=start):
                player = load_policy(str(CHAMPION))
                expected = []
                for token in moves.split():
                    length = int(token[1:])
                    self.assertGreater(length, 0)
                    expected.extend([BUTTONS[token[0]]] * length)
                self.assertEqual(expected[0], "RIGHT")
                self.assertEqual(player.get_action({}), "RIGHT")
                samples = [tuple(map(int, p.split(","))) for p in checks.split()]
                self.assertEqual(samples[0][:2], start)
                self.assertEqual(len(samples), len(expected) // 180 + 1)
                for frame in range(1, len(expected)):
                    zone, act, x, y = samples[frame // 180]
                    state = dict(zone=zone, act=act, x_pos=x, y_pos=y, lives=3)
                    self.assertEqual(player.get_action(state), expected[frame], (start, frame))
                player.get_action(state)
                self.assertIsNone(player._drive["plan"])

    def test_losing_a_life_abandons_the_plan_immediately_even_after_an_extra_life(self):
        action = self.player.get_action
        action({})
        state = dict(zone=0, act=0, x_pos=80, y_pos=944, lives=3)
        action(state)
        action(dict(state, lives=4))
        self.assertIsNotNone(self.player._drive["plan"])
        action(state)
        self.assertIsNone(self.player._drive["plan"])

    def test_unknown_start_and_position_mismatch_use_live_recovery(self):
        for zone, act, x in [(99, 0, 80), (0, 0, 1500)]:
            player = load_policy(str(CHAMPION))
            player.get_action({})
            state = dict(zone=zone, act=act, x_pos=x, y_pos=944)
            actions = [player.get_action(state) for _ in range(145)]
            self.assertIsNone(player._drive["plan"])
            self.assertIn("LEFT", actions)
            self.assertIn("RIGHT,B", actions[actions.index("LEFT") :])

    def test_late_route_drift_uses_recovery(self):
        action = self.player.get_action
        action({})
        state = dict(zone=0, act=0, x_pos=80, y_pos=944)
        for _ in range(179):
            action(state)
        self.assertIsNotNone(self.player._drive["plan"])
        action(dict(state, y_pos=4000))
        self.assertIsNone(self.player._drive["plan"])
