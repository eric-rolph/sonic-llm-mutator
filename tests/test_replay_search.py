"""Transport, survival, adaptive timing and cache checks for recovery search."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import main
from core.dashboard_data import sweep_caption
from core.diagnosis import VERIFY_SETTLE_FRAMES, DiagnosisSession, ProcessDiagnosisEnv
from core.escape_sweep import SEQUENCES, SINGLE_HOLDS, sweep_frontier_escapes
from core.frontier import build_diagnosis_guard_candidate
from tests._diagnosis_env_stub import StubDiagnosisEnv


class TimingEnv(StubDiagnosisEnv):
    """A synthetic gap requiring a B press after exactly 63 run-up frames."""

    def load_emulator_state(self, state_bytes):
        self.x = 0
        self.launch = None

    def step(self, action):
        if action[0] and self.launch is None:
            self.launch = self.x
        if action[7]:
            if self.launch is None:
                self.x = min(self.x + 1, 99)
            else:
                limit = 200 if self.launch == 63 else 100 - abs(self.launch - 63)
                if self.x < limit:
                    self.x += 1
        elif action[6]:
            self.x -= 1
        return None, 0, False, {}


class ReplaySearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        save = self.root / "frame.state"
        save.write_bytes(b"state-360")
        self.window = {
            "snapshots": [dict(frame=180, path=str(save), x_pos=360, frontier=True)],
            "failure": dict(frame=200, zone=0, act=1, frontier_x=100),
        }

    def session(self, env):
        return DiagnosisSession(self.window, env_factory=lambda: env, capture_screenshots=False)

    def test_one_worker_request_per_experiment_with_identical_evidence(self):
        worker = ProcessDiagnosisEnv(factory_spec="tests._diagnosis_env_stub:make_stub_env")
        self.addCleanup(worker.close)
        local = self.session(StubDiagnosisEnv())
        remote = self.session(worker)
        with patch.object(worker, "_call", wraps=worker._call) as calls:
            for action, frames in SINGLE_HOLDS:
                self.assertEqual(remote.try_actions(20, action, frames), local.try_actions(20, action, frames))
            for sequence in SEQUENCES:
                self.assertEqual(remote.try_action_sequence(20, sequence), local.try_action_sequence(20, sequence))
        self.assertEqual(calls.call_count, len(SINGLE_HOLDS) + len(SEQUENCES))
        self.assertTrue(all(call.args[0] == "replay" for call in calls.call_args_list))
        self.assertEqual(remote.verified_experiments, local.verified_experiments)

    def test_replay_rejects_out_of_budget_inputs_without_losing_worker(self):
        worker = ProcessDiagnosisEnv(factory_spec="tests._diagnosis_env_stub:make_stub_env")
        self.addCleanup(worker.close)
        with self.assertRaisesRegex(RuntimeError, "Invalid replay length"):
            worker.replay(b"state-1", [dict(actions="RIGHT", frames=601)])
        result = worker.replay(b"state-1", [dict(actions="RIGHT", frames=1)])
        self.assertEqual(result["end"]["x_pos"], 1 + 10 * (1 + VERIFY_SETTLE_FRAMES))

    def test_later_act_x_cannot_verify_an_escape(self):
        class Transition(StubDiagnosisEnv):
            def get_state(self):
                data = super().get_state()
                if self.x > 360:
                    data.update(act=2, x_pos=9000)
                return data

        self.window["failure"]["frontier_x"] = 400
        result = self.session(Transition()).try_actions(20, "RIGHT", 20)
        self.assertFalse(result["passed_frontier_x"])
        self.assertEqual(result["max_x"], 360)

    def test_refinement_finds_off_grid_jump_and_compiles_its_actual_launch(self):
        stats = {}

        def factory(*args, **kwargs):
            return self.session(TimingEnv())

        experiments, summary = sweep_frontier_escapes(self.window, session_factory=factory, stats=stats, verbose=False)
        self.assertEqual(stats["standard"], len(SINGLE_HOLDS) + len(SEQUENCES))
        self.assertTrue(0 < stats["refinements"] <= 12, summary)
        self.assertEqual(stats["verified"], 1)
        self.assertEqual(experiments[0]["segments"][1]["start_x"], 63)
        code = build_diagnosis_guard_candidate("def get_action(state):\n    return 'DOWN'\n", experiments[0])
        self.assertIn("63 <= _diag_x", code)
        # Replay the compiled policy through the normal restricted loader.
        from core.policy_loader import load_policy

        path = self.root / "candidate.py"
        path.write_text(code)
        policy = load_policy(str(path))
        self.assertEqual(policy.get_action(dict(zone=0, act=1, x_pos=62)), "RIGHT")
        self.assertEqual(policy.get_action(dict(zone=0, act=1, x_pos=63)), "RIGHT,B")
        self.assertIn("1 verified escape", sweep_caption({"sweep": stats}))

    def test_refinement_is_bounded_on_a_wall_and_does_not_mutate_templates(self):
        class Wall(TimingEnv):
            def step(self, action):
                return None, 0, False, {}

        original = repr(SEQUENCES)
        stats = {}
        experiments, _ = sweep_frontier_escapes(
            self.window, session_factory=lambda *a, **kw: self.session(Wall()), stats=stats, verbose=False
        )
        self.assertEqual(experiments, [])
        self.assertEqual(stats["refinements"], 12)
        self.assertEqual(repr(SEQUENCES), original)

    def test_inaccessible_snapshot_is_not_reported_as_a_negative_result(self):
        self.window["snapshots"][0]["path"] = str(self.root / "missing")
        stats = {}
        _, summary = sweep_frontier_escapes(
            self.window, session_factory=lambda *a, **kw: self.session(TimingEnv()), stats=stats, verbose=False
        )
        self.assertEqual(stats["standard"], 1)
        self.assertEqual(stats["errors"], 1)
        self.assertFalse(stats["complete"])
        self.assertIn("Incomplete", summary)
        self.assertNotIn("none beat", summary)

    def test_cache_reuses_work_but_refreshes_investigation_and_invalidates_new_snapshot(self):
        frontier = dict(failure_reason="stuck", window="stub", trace=[])
        model = Mock()
        model.diagnose_failure.return_value = {"report": "alternate"}
        cache = {}
        stats = {}

        def diagnose():
            return main.maybe_diagnose_frontier(
                model,
                frontier,
                cache,
                session_factory=lambda *a, **kw: self.session(TimingEnv()),
                window_loader=lambda _: self.window,
                report_path=str(self.root / "report.json"),
                sweep_stats=stats,
            )

        with patch.dict(os.environ, SONIC_AGENTIC_DIAGNOSIS="1", SONIC_ESCAPE_SWEEP="1"), patch.object(
            main, "sweep_frontier_escapes", wraps=sweep_frontier_escapes
        ) as sweep:
            first = diagnose()
            self.assertTrue(first["verified_experiments"])
            self.assertEqual(diagnose(), first)
            self.assertTrue(stats["cached"])
            self.assertEqual(diagnose(), first)
            model.diagnose_failure.assert_not_called()
            self.assertEqual(diagnose()["report"], "alternate")
            self.assertEqual(sweep.call_count, 1)
            self.window["created_ns"] = 1001
            self.assertTrue(diagnose()["verified_experiments"])
            self.assertEqual(sweep.call_count, 2)
            self.assertFalse(stats.get("cached"))

    def test_distinct_candidates_at_one_location_can_compete(self):
        base = "def get_action(state):\n    return 'RIGHT'\n"
        experiment = dict(zone=0, act=1, start_x=100, max_x=500, actions="RIGHT,B")
        alternate = dict(experiment, max_x=400, actions="RIGHT,DOWN")
        previous = build_diagnosis_guard_candidate(base, experiment)
        history = [
            dict(
                selection=dict(candidates=[dict(policy_id=main.policy_id(previous))]),
                components=dict(frontier_guard_marker="# DIAGNOSIS_GUARD zone=0 act=1 x=100"),
            )
        ]
        candidates = main.generate_candidates(
            None, base, "stuck", None, history, [], 1, [], verified_experiments=[experiment, alternate]
        )
        self.assertIn('return "RIGHT,DOWN"', candidates[0][0])
