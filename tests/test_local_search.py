"""Exercise the real restricted policy loader, evaluation and promotion loop."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from core.frontier import build_diagnosis_guard_candidate, build_llm_guard_candidate
from core.policy_loader import load_policy

BASE = "def get_action(state):\n    return 'RIGHT'\n"
FRONTIER = {"zone": 0, "act": 0, "x": 100}


class ScriptedEnv:
    """The episode reaches 200 only when B was pressed near x=52."""

    def __init__(self):
        self.closed = False
        self.calls = 0

    def reset(self):
        self.calls += 1
        self.x = 0
        self.jumped = False

    def get_state(self):
        return dict(x_pos=self.x, y_pos=0, zone=0, act=0, rings=0, score=0)

    def step(self, buttons):
        if buttons[0] and 46 <= self.x <= 58:
            self.jumped = True
        self.x += 10
        return None, 0, self.x >= (200 if self.jumped else 100), {}

    def get_screenshot(self, path=None):
        if path is not None:
            raise AssertionError("Unexpected vision poll")
        return None

    def close(self):
        self.closed = True


class LocalSearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        Path("policies").mkdir()
        self.champion = Path("policies/champion_policy.py")
        self.champion.write_text(BASE)

    def load(self, code):
        path = Path("policies/test.py")
        path.write_text(code)
        return load_policy(str(path)).get_action

    def test_end_to_end_no_models_no_video(self):
        env = ScriptedEnv()
        with patch("emulator.sonic_env.SonicEnvWrapper", return_value=env) as backend, patch.object(
            main, "MutatorClient", side_effect=AssertionError("model access")
        ), patch.object(main, "render_candidate_video") as renderer, patch("core.evaluation.poll_vision_label") as poll:
            main.main(["--model-free", "--no-video", "--frames", "30", "--generations", "1"])
        backend.assert_called_once_with(record_path=None)
        renderer.assert_not_called()
        poll.assert_not_called()
        self.assertTrue(env.closed)
        self.assertEqual(env.calls, 4)  # baseline, two candidates, one retest
        (entry,) = json.loads(Path("artifacts/history.json").read_text())
        self.assertTrue(entry["promoted"])
        self.assertEqual(entry["selection"]["threshold"], 200)
        self.assertEqual(entry["fitness"], 400)
        self.assertEqual(entry["selection"]["candidates"][0]["retest"], 400)
        self.assertIn("# SEARCH_GUARD", self.champion.read_text())
        self.assertEqual(self.champion.read_text(), Path(entry["archive_path"]).read_text())

    def test_hybrid_restart_recovers_after_failed_retest(self):
        policies = [[(BASE.replace("RIGHT", move), "mutation")] for move in ("LEFT", "B")]

        # First run crashes during confirmation. Next run's smaller improvement
        # must still win, with the correct archive and threshold.
        def episode(score):
            return score, 10, 100, "episode ended", None, [], {"distance": score}

        episodes = [episode(20), episode(100), RuntimeError("retest failed"), episode(20), episode(50), episode(45)]
        with patch("emulator.sonic_env.SonicEnvWrapper", side_effect=lambda **_: ScriptedEnv()), patch.object(
            main, "MutatorClient"
        ) as client, patch.object(main, "generate_candidates", side_effect=policies), patch.object(
            main, "evaluate_policy", side_effect=episodes
        ):
            # No retro installation or model endpoint required.
            for _ in range(2):
                main.run_evaluation_loop(generations=1, video=False)
        rejected, accepted = json.loads(Path("artifacts/history.json").read_text())
        self.assertFalse(rejected["promoted"])
        self.assertEqual(rejected["fitness"], 100)
        self.assertEqual(rejected["selection"]["candidates"][0]["decision"], "Retest unavailable")
        self.assertEqual(accepted["selection"]["threshold"], 20)
        self.assertEqual(accepted["fitness"], 45)
        self.assertTrue(accepted["promoted"])
        self.assertEqual(self.champion.read_text(), policies[1][0][0])
        self.assertEqual(self.champion.read_text(), Path(accepted["archive_path"]).read_text())
        client.return_value.extract_and_save_skills.assert_called_once_with(self.champion.read_text())

    def test_local_search_skips_prior_trials_only_at_the_same_budget(self):
        frontier = {"frontier": FRONTIER, "trace": []}
        batch = main.local_candidates(BASE, frontier, [], [], 10, 30)
        self.assertEqual(len(batch), 15)
        ids = [{"policy_id": main.policy_id(code)} for code, _ in batch]
        history = [{"max_frames": 10, "selection": {"candidates": ids}}]
        self.assertFalse(main.local_candidates(BASE, frontier, [], history, 10, 1))
        self.assertEqual(main.local_candidates(BASE, frontier, [], history, 20, 1), batch[:1])

    def test_local_sweep_miss_does_not_start_vision_diagnosis(self):
        with patch.object(main, "sweep_frontier_escapes", return_value=([], "miss")) as sweep, patch.object(
            main, "DiagnosisSession"
        ) as session, patch.dict(os.environ, SONIC_AGENTIC_DIAGNOSIS="1", SONIC_ESCAPE_SWEEP="1"):
            main.maybe_diagnose_frontier(
                None,
                {"failure_reason": "stuck", "window": "x"},
                {},
                window_loader=lambda _: {"failure": {}, "snapshots": []},
            )
        sweep.assert_called_once()
        session.assert_not_called()

    def test_without_backend_no_mock_generations_or_calls(self):
        with patch("emulator.sonic_env.SonicEnvWrapper", side_effect=ImportError("missing retro")), patch.object(
            main, "MutatorClient"
        ) as client, self.assertRaises(ImportError):
            main.run_evaluation_loop(generations=1)
        client.assert_not_called()
        self.assertFalse(Path("artifacts/history.json").exists())

    def test_timed_guards_return_to_base_on_exact_boundary(self):
        state = dict(zone=0, act=0, x_pos=100)
        action = self.load(build_llm_guard_candidate(BASE, dict(FRONTIER, action="B", hold_frames=1)))
        self.assertEqual([action(state) for _ in range(3)], ["B", "RIGHT", "RIGHT"])
        experiment = dict(
            zone=0,
            act=0,
            start_x=100,
            max_x=200,
            settle_frames=1,
            segments=[dict(actions="B", frames=2), dict(actions="LEFT", frames=1)],
        )
        action = self.load(build_diagnosis_guard_candidate(BASE, experiment))
        self.assertEqual([action(state) for _ in range(5)], ["B", "B", "LEFT", "LEFT", "RIGHT"])

    def test_replacing_old_guard_preserves_newer_move(self):
        exp = dict(zone=0, act=0, start_x=100, max_x=200, actions="B")
        first = build_diagnosis_guard_candidate(BASE, exp)
        both = build_llm_guard_candidate(first, dict(FRONTIER, x=300, action="DOWN"))
        action = self.load(build_diagnosis_guard_candidate(both, dict(exp, actions="LEFT")))
        self.assertEqual(action(dict(zone=0, act=0, x_pos=300)), "DOWN")
        self.assertEqual(action(dict(zone=0, act=0, x_pos=100)), "LEFT")

    def test_replacing_legacy_stacked_guard_targets_its_matching_body(self):
        exp = dict(zone=0, act=0, start_x=100, max_x=200, actions="B")
        first = build_diagnosis_guard_candidate(BASE, exp)
        both = build_llm_guard_candidate(first, dict(FRONTIER, x=300, action="DOWN"))
        marker = "    # DIAGNOSIS_GUARD zone=0 act=0 x=100\n"
        stacked = both.replace(marker, "").replace("def get_action(state):\n", "def get_action(state):\n" + marker)
        action = self.load(build_diagnosis_guard_candidate(stacked, dict(exp, actions="LEFT")))
        self.assertEqual(action(dict(zone=0, act=0, x_pos=300)), "DOWN")
        self.assertEqual(action(dict(zone=0, act=0, x_pos=100)), "LEFT")
