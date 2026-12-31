"""Selection, resume and evidence tests without retro or model endpoints."""

import itertools
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import main
from core.dashboard_data import champion_entry, chart_series, has_video, is_new_champion, selection_rows
from core.history import best_promotion
from core.selection import Candidate, select_candidate


def trial(slot, score):
    return Candidate(slot, "policy.py", "code", "mutation", score, "stuck", [], {}, None, None)


class SelectionTests(unittest.TestCase):
    def test_matches_exhaustive_search_for_all_three_candidate_score_pairs(self):
        # Six independent scores, each below, on, or at two levels above the bar.
        for scores in itertools.product(range(4), repeat=6):
            first = [trial(i, scores[i]) for i in range(3)]
            second = scores[3:]
            seen = []

            def retest(candidate):
                seen.append(candidate.slot)
                return trial(candidate.slot, second[candidate.slot])

            best, promoted, _ = select_candidate(first, 1, retest)
            expected = max((min(c.fitness, second[c.slot]), c.fitness, -c.slot) for c in first)
            self.assertEqual(promoted, expected[0] > 1, scores)
            if promoted:
                self.assertEqual((best.fitness, best.slot), (expected[0], -expected[2]), scores)
            self.assertEqual(len(seen), len(set(seen)))
            self.assertTrue(all(scores[i] > 1 for i in seen))

    def test_runner_up_wins_and_lower_bounds_are_skipped(self):
        scores = [110, 99, 80, 50]
        candidates = [trial(i, score) for i, score in enumerate(scores)]
        rerun = Mock(side_effect=[trial(0, 81), trial(1, 98)])
        best, promoted, rows = select_candidate(candidates, 60, rerun)
        self.assertTrue(promoted)
        self.assertEqual((best.slot, best.fitness), (1, 98))
        self.assertEqual(rerun.call_count, 2)
        self.assertEqual(
            [row["decision"] for row in rows], ["Confirmed", "Confirmed", "Cannot beat leader", "Below threshold"]
        )

    def test_unavailable_and_broken_retests_do_not_block_other_slots(self):
        rerun = Mock(side_effect=[None, replace(trial(2, 100), components={"runtime_error": "bug"}), trial(3, 75)])
        best, promoted, rows = select_candidate([trial(1, 100), trial(2, 90), trial(3, 80)], 70, rerun)
        self.assertTrue(promoted)
        self.assertEqual(best.slot, 3)
        self.assertEqual(rows[0]["decision"], "Retest unavailable")
        self.assertEqual(rows[1]["decision"], "Retest error")

    def test_rejected_score_never_becomes_a_record_on_resume_or_dashboard(self):
        failed = dict(generation=3, fitness=500, promoted=False, stagnation_counter=2)
        accepted = dict(generation=2, fitness=95, promoted=True, max_frames=500)
        other = dict(generation=1, fitness=150, promoted=True, max_frames=12000)
        history = [other, accepted, failed]
        state = main.derive_resume_state(history)
        self.assertEqual(state["start_generation"], 4)
        self.assertEqual(state["stagnation_counter"], 2)
        self.assertEqual(state["all_time_champion_fitness"], 150)
        self.assertEqual(best_promotion(history, 500), accepted)
        self.assertEqual(champion_entry(history), other)
        self.assertFalse(is_new_champion(history))
        self.assertEqual(chart_series(history, window=1)["champion"], [150])
        self.assertEqual(chart_series([failed])["champion"], [None])
        self.assertEqual(main.derive_resume_state([failed])["all_time_champion_fitness"], -1)

    def test_duplicate_work_and_unchanged_fallback_are_skipped(self):
        base = "def get_action(state):\n    return 'RIGHT'\n"
        new = base.replace("RIGHT", "LEFT")
        proposals = [(base, "Failed: offline"), (new, "mutation"), (new, "repeat")]
        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            try:
                os.chdir(tmp)
                with patch.object(main, "evaluate_policy", return_value=(10, 1, 5, "ok", None, [], {})) as evaluate:
                    best, promoted, rows = main.evaluate_generation(
                        object(), None, Mock(), base, proposals, 20, 100, 1, None, tmp
                    )
            finally:
                os.chdir(old)
        self.assertFalse(promoted)
        self.assertEqual(best.slot, 2)
        evaluate.assert_called_once()
        self.assertEqual(rows[0]["decision"], "Unchanged policy")
        self.assertEqual(rows[2]["decision"], "Duplicate of 2")

    def test_runner_up_preserves_its_own_retest_evidence(self):
        base = "def get_action(state):\n    return 'RIGHT'\n"
        proposals = [(base.replace("RIGHT", action), action) for action in ("LEFT", "B")]
        scores = iter([100, 95, 60, 90])

        def evaluate(*args, **kwargs):
            score = next(scores)
            Path("shared.png").write_text(str(score))
            return score, 1, score, str(score), "shared.png", [score], {"distance": score}

        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            try:
                os.chdir(tmp)
                with patch.object(main, "evaluate_policy", side_effect=evaluate):
                    best, promoted, rows = main.evaluate_generation(
                        object(), None, Mock(), base, proposals, 50, 100, 1, None, tmp
                    )
                self.assertEqual(Path(best.screenshot).read_text(), "90")
                self.assertEqual(Path(best.path).read_text(), proposals[1][0])
            finally:
                os.chdir(old)
        self.assertTrue(promoted)
        self.assertEqual((best.reason, best.trace, best.components), ("90", [90], {"distance": 90}))
        entry = dict(promoted=True, selection=dict(selected=2, video=False, candidates=rows))
        self.assertFalse(has_video(entry))
        self.assertEqual(selection_rows(entry)[1]["Decision"], "Promoted")

    def test_recording_flush_ignores_newly_opened_movie(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorded = Path(tmp, "episode.bk2")
            recorded.write_bytes(b"old")

            def flush():
                recorded.write_bytes(b"finished")
                Path(tmp, "next.bk2").write_bytes(b"empty")

            saved = main.finish_recording(Mock(reset=flush, flush_recording=Mock(return_value=False)), tmp, os.path.join(tmp, "saved.bk2"))
            self.assertEqual(Path(saved).read_bytes(), b"finished")
            self.assertTrue(Path(tmp, "next.bk2").exists())
