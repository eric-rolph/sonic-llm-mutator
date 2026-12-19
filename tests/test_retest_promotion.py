import os
import tempfile
import unittest

from main import (
    promotion_confirmed,
    resolve_retest_outcome,
    retest_candidate_evaluation,
    retest_candidate_fitness,
)


class PromotionConfirmedTests(unittest.TestCase):
    def test_confirmed_only_when_both_runs_beat_the_bar(self):
        self.assertTrue(promotion_confirmed(60.0, 55.0, 50.0))
        self.assertTrue(promotion_confirmed(60.0, 60.0, 50.0))

    def test_rejected_when_retest_regresses_to_or_below_bar(self):
        # The fluke case we are guarding against: high original, retest at/below.
        self.assertFalse(promotion_confirmed(60.0, 50.0, 50.0))
        self.assertFalse(promotion_confirmed(60.0, 45.0, 50.0))

    def test_rejected_when_original_did_not_beat_bar(self):
        self.assertFalse(promotion_confirmed(50.0, 60.0, 50.0))


class RetestCandidateFitnessTests(unittest.TestCase):
    def test_returns_none_when_policy_cannot_load(self):
        # Missing file -> load fails -> None, so the caller keeps the original
        # single-eval decision rather than crashing the run.
        self.assertIsNone(
            retest_candidate_fitness(object(), None, "does/not/exist.py", 10, 1)
        )

    def test_retest_outcome_syncs_metadata_when_retest_scores_lower(self):
        original_ring = object()
        retest_ring = object()
        with tempfile.TemporaryDirectory() as tmp:
            retest_shot = os.path.join(tmp, "retest.png")
            dest_shot = os.path.join(tmp, "gen_1_best.png")
            with open(retest_shot, "wb") as f:
                f.write(b"retest-image")

            outcome = resolve_retest_outcome(
                original_fitness=54000.0,
                original_reason="stuck at x=4900",
                original_trace=[{"x": 4900}],
                original_components={
                    "frontier": {"zone": 0, "act": 1, "x": 4900},
                    "frontier_guard_marker": "# LLM_GUARD zone=0 act=1 x=4341",
                    "frontier_guard_markers": ["# LLM_GUARD zone=0 act=1 x=4341"],
                },
                original_screenshot="orig.png",
                original_ring=original_ring,
                retest_result=(
                    50500.0,
                    "lost a life at x=4200",
                    retest_shot,
                    [{"x": 4200}],
                    {"frontier": {"zone": 0, "act": 1, "x": 4200}},
                    retest_ring,
                ),
                working_fitness=48000.0,
                screenshot_destination=dest_shot,
            )

            self.assertTrue(outcome["confirmed"])
            self.assertTrue(outcome["promotable"])
            self.assertEqual(outcome["fitness"], 50500.0)
            self.assertEqual(outcome["reason"], "lost a life at x=4200")
            self.assertEqual(outcome["trace"], [{"x": 4200}])
            self.assertEqual(outcome["components"]["frontier"], {"zone": 0, "act": 1, "x": 4200})
            self.assertEqual(
                outcome["components"]["frontier_guard_marker"],
                "# LLM_GUARD zone=0 act=1 x=4341",
            )
            self.assertEqual(
                outcome["components"]["frontier_guard_markers"],
                ["# LLM_GUARD zone=0 act=1 x=4341"],
            )
            self.assertIs(outcome["ring"], retest_ring)
            self.assertEqual(outcome["screenshot"], dest_shot)
            self.assertTrue(os.path.exists(dest_shot))

    def test_retest_outcome_keeps_original_metadata_when_retest_scores_higher(self):
        original_ring = object()
        retest_ring = object()
        outcome = resolve_retest_outcome(
            original_fitness=50500.0,
            original_reason="stuck at x=4200",
            original_trace=[{"x": 4200}],
            original_components={"frontier": {"zone": 0, "act": 1, "x": 4200}},
            original_screenshot="orig.png",
            original_ring=original_ring,
            retest_result=(
                54000.0,
                "stuck at x=4900",
                "retest.png",
                [{"x": 4900}],
                {"frontier": {"zone": 0, "act": 1, "x": 4900}},
                retest_ring,
            ),
            working_fitness=48000.0,
        )

        self.assertTrue(outcome["confirmed"])
        self.assertEqual(outcome["fitness"], 50500.0)
        self.assertEqual(outcome["reason"], "stuck at x=4200")
        self.assertEqual(outcome["trace"], [{"x": 4200}])
        self.assertEqual(outcome["components"]["frontier"], {"zone": 0, "act": 1, "x": 4200})
        self.assertIs(outcome["ring"], original_ring)

    def test_retest_outcome_withholds_promotion_on_runtime_error(self):
        outcome = resolve_retest_outcome(
            original_fitness=100.0,
            original_reason="ok",
            original_trace=[],
            original_components={},
            original_screenshot=None,
            original_ring=None,
            retest_result=(0.0, "Policy code timeout", None, [], {"runtime_error": "PolicyTimeout"}, None),
            working_fitness=-1.0,
        )
        self.assertFalse(outcome["confirmed"])
        self.assertFalse(outcome["promotable"])

    def test_retest_candidate_evaluation_returns_none_on_missing_policy(self):
        self.assertIsNone(
            retest_candidate_evaluation(object(), None, "does/not/exist.py", 10, 1)
        )


if __name__ == "__main__":
    unittest.main()
