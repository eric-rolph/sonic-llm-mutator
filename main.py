"""Evolutionary pipeline orchestration: generations, promotion, archiving.

The separable pieces live in ``core``: the emulator episode loop in
``core.evaluation``, the FunSearch parent pool in ``core.pool``, and the
deterministic frontier guards in ``core.frontier``. This module wires them to
the LLM mutator and the persistent history/population archives.
"""

import argparse
import concurrent.futures
import glob
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace

sys.path.insert(0, os.path.abspath("."))

from core.diagnosis import (
    DiagnosisSession,
    FailureSnapshotRing,
    load_failure_window,
    window_key,
)
from core.escape_sweep import battery_description, sweep_frontier_escapes
from core.evaluation import build_policy_load_failure, evaluate_policy
from core.frontier import build_diagnosis_guard_candidate as build_diagnosis_guard_candidate
from core.frontier import build_frontier_guard_candidate as build_frontier_guard_candidate
from core.frontier import (
    new_guard_marker,
    recently_attempted_frontier_guard,
    recovery_candidates,
    search_candidates,
)
from core.fsio import atomic_write_text
from core.history import EvolutionHistory, best_promotion
from core.policy_loader import load_policy
from core.pool import load_pool_codes, update_pool
from core.population import PopulationArchive
from core.selection import Candidate, promotion_confirmed, select_candidate
from llm.mutator import MutatorClient


def evaluate_working_baseline(env, working_path, mutator, max_frames=5000, verbose=True, action_repeat=1, snapshot_sink=None):
    context = {
        "working_fitness": -1.0,
        "last_failure_reason": "Initial seed run",
        "last_screenshot": None,
        "last_trace": [],
        "components": {},
    }
    if env is None or not os.path.exists(working_path):
        return context

    try:
        policy = load_policy(working_path)
    except Exception as e:
        context["last_failure_reason"] = f"Failed to load working policy: {e}"
        return context

    if verbose:
        print("Evaluating current working policy baseline...")
    fitness, frames_alive, max_x, failure_reason, screenshot_path, trace, components = evaluate_policy(
        env,
        policy,
        mutator,
        max_frames=max_frames,
        verbose=verbose,
        action_repeat=action_repeat,
        snapshot_sink=snapshot_sink,
    )
    if verbose:
        print(f"Baseline Fitness: {fitness:.2f} (Max X: {max_x}, Frames: {frames_alive})")

    context.update(
        {
            "working_fitness": fitness,
            "last_failure_reason": failure_reason,
            "last_screenshot": screenshot_path,
            "last_trace": trace,
            "components": components,
        }
    )
    return context


def seed_population_baseline(archive, working_path, baseline_context):
    """Admit the evaluated working policy so early crossover has a strong parent."""
    if baseline_context.get("working_fitness", -1.0) < 0 or not os.path.exists(working_path):
        return False
    with open(working_path, "r", encoding="utf-8") as f:
        code = f.read()
    return record_candidate_evaluation(
        archive,
        code,
        baseline_context["working_fitness"],
        baseline_context.get("components", {}),
        baseline_context.get("last_failure_reason", "Working policy baseline"),
        baseline_context.get("last_trace", []),
        "Working policy baseline",
    )


def build_stagnation_escape_context(working_fitness, last_trace, last_screenshot):
    """Preserve the champion while asking mutations to explore a distinct strategy."""
    return {
        "working_fitness": working_fitness,
        "last_failure_reason": (
            "Stagnation plateau: preserve the current working policy, but try a distinct "
            "minimal strategy that is not already represented in recent candidates."
        ),
        "last_trace": last_trace,
        "last_screenshot": last_screenshot,
    }


def select_working_frontier_context(current_context, candidate_context, promoted):
    """Keep mutation feedback aligned with the code that will be mutated next."""
    return dict(candidate_context if promoted else current_context)


def diagnosable_failure(failure_reason):
    """Only real visual frontiers get agentic diagnosis.

    Timeouts are code bugs (local model territory) and the stagnation-escape
    pseudo-failure intentionally asks for a *different* strategy, so replaying
    the old frontier would anchor the model right back to it.
    """
    reason = str(failure_reason or "").lower()
    if "timeout" in reason:
        return False
    return "stuck" in reason or "fatal" in reason or "lost a life" in reason


DIAGNOSIS_REPORT_PATH = os.path.join("artifacts", "diagnosis", "latest_report.json")


def persist_diagnosis_report(result, failure_reason, report_path=DIAGNOSIS_REPORT_PATH):
    """Write the latest diagnosis where the dashboard can show it."""
    if not result or not result.get("report"):
        return
    try:
        atomic_write_text(
            report_path,
            json.dumps(
                {
                    "report": result.get("report", ""),
                    "evidence_screenshot": result.get("evidence_screenshot"),
                    "verified_experiments": result.get("verified_experiments", []),
                    "failure_reason": str(failure_reason or ""),
                    "created_at": int(time.time()),
                },
                indent=2,
            ),
        )
    except Exception as e:
        print(f"Failed to persist diagnosis report: {e}")


REDIAGNOSE_AFTER_STAGNANT_GENERATIONS = 3


def maybe_diagnose_frontier(
    mutator,
    frontier,
    cache,
    emulator_available=True,
    session_factory=None,
    report_path=DIAGNOSIS_REPORT_PATH,
    stagnation_counter=0,
    window_loader=None,
    sweep_stats=None,
):
    """Run agentic diagnosis on the frontier; reuse while it is unchanged.

    Returns ``{"report", "evidence_screenshot", "verified_experiments"}`` or
    ``None``. The cache also remembers failed attempts so a broken diagnosis
    setup is not retried every generation — but a frontier that stays stuck
    for ``REDIAGNOSE_AFTER_STAGNANT_GENERATIONS`` more generations gets a
    fresh experiment budget (live-observed: one no-escape diagnosis froze the
    investigation for the rest of the run while mutations stayed flat).
    """
    if not emulator_available or os.environ.get("SONIC_AGENTIC_DIAGNOSIS", "1") == "0":
        return None
    window_dir = frontier.get("window")
    if not window_dir or not diagnosable_failure(frontier.get("failure_reason")):
        return None
    window = (window_loader or load_failure_window)(window_dir)
    if window is None:
        return None

    sweep_enabled = os.environ.get("SONIC_ESCAPE_SWEEP", "1") != "0"
    key = (window_key(window), sweep_enabled)
    if sweep_stats is None:
        sweep_stats = {}
    else:
        sweep_stats.clear()
    if cache.get("key") != key:
        cache.clear()
    else:
        if cache.get("sweep"):
            sweep_stats.update(cache["sweep"], cached=True)
        if mutator is None and sweep_stats.get("complete"):
            return cache.get("result")
        # Staleness is OUR OWN monotonic serve-count. The loop's
        # stagnation_counter cycles (it resets on promotion and at the
        # stagnation-escape threshold), so deltas against it can go negative
        # and permanently suppress re-diagnosis (agency review, confirmed).
        # An unchanged window also means a cached "verified escape" never
        # actually promoted -- it is as stale as a no-escape result and gets
        # the same fresh budget instead of pinning the cache forever.
        cache["served"] = cache.get("served", 0) + 1
        if cache["served"] < REDIAGNOSE_AFTER_STAGNANT_GENERATIONS:
            return cache.get("result")
        print(
            f"Frontier unchanged after {cache['served']} more generations; "
            "refreshing diagnosis with a fresh experiment budget."
        )

    # Mechanical escape sweep first: dozens of canonical inputs replayed at the
    # frontier cost seconds of emulator compute and zero model calls. The vision
    # session (minutes of model time, ~6 experiments) is reserved for obstacles
    # the standard battery cannot beat.
    sweep_note = ""
    if sweep_enabled:
        if sweep_stats.get("complete"):
            # The same trials cannot produce new evidence. If a verified
            # sequence never promoted, ask for a different strategy.
            summary = cache["sweep_summary"]
            experiments = []
            if sweep_stats.get("verified"):
                summary += " These escapes have not improved the full run."
        else:
            sweep_stats.clear()
            experiments, summary = sweep_frontier_escapes(window, session_factory=session_factory, stats=sweep_stats)
            cache["sweep"] = dict(sweep_stats)
            cache["sweep_summary"] = summary
        if experiments:
            result = {
                "report": summary,
                "evidence_screenshot": None,
                "verified_experiments": experiments,
            }
            persist_diagnosis_report(result, frontier.get("failure_reason"), report_path=report_path)
            cache["key"] = key
            cache["result"] = result
            cache["served"] = 0
            return result
        if sweep_stats.get("complete"):
            # An early hit can end the sweep before the battery is exhausted.
            battery = "" if sweep_stats.get("verified") else f"The standard inputs were {battery_description()}. "
            sweep_note = (
                f"\n{summary} {battery}"
                "Try new timings, offsets, waits or a different approach."
            )
        else:
            sweep_note = f"\n{summary} Treat untested inputs as unknown."

    if mutator is None:
        # Local search can use the emulator sweep, never the vision tier.
        cache.update(key=key, result=None, served=0)
        return None

    session = None
    try:
        build_session = session_factory or DiagnosisSession
        session = build_session(window)
        print("Running agentic failure diagnosis on the working frontier...")
        result = mutator.diagnose_failure(
            session, str(frontier.get("failure_reason") or "") + sweep_note, frontier.get("trace")
        )
        if result:
            print("Diagnosis complete.")
            persist_diagnosis_report(result, frontier.get("failure_reason"), report_path=report_path)
    except Exception as e:
        print(f"Diagnosis skipped: {e}")
        result = None
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    cache["key"] = key
    cache["result"] = result
    cache["served"] = 0
    return result


def persist_frontier_window(ring, failure_reason, directory=None):
    """Persist the frontier run's savestate window; never fails the loop."""
    if ring is None:
        return None
    try:
        if directory is None:
            return ring.persist(failure_reason=failure_reason)
        return ring.persist(directory, failure_reason=failure_reason)
    except Exception as e:
        print(f"Failed to persist diagnosis window: {e}")
        return None


def preserve_frontier_screenshot(
    screenshot_path,
    destination="artifacts/failures/working_frontier.png",
):
    """Copy a frontier image away from shared screenshot paths."""
    if not screenshot_path or not os.path.exists(screenshot_path):
        return screenshot_path
    if os.path.abspath(screenshot_path) == os.path.abspath(destination):
        return destination
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copy2(screenshot_path, destination)
    return destination


def clear_candidate_recording(record_dir, candidate_idx):
    candidate_bk2_path = os.path.join(record_dir, f"candidate_{candidate_idx}.bk2")
    if os.path.exists(candidate_bk2_path):
        os.remove(candidate_bk2_path)


def record_candidate_evaluation(
    archive,
    code,
    fitness,
    components,
    failure_reason,
    trace,
    reasoning,
):
    """Record a candidate without allowing archive failures to stop training."""
    try:
        archive.record_evaluation(
            code,
            fitness=fitness,
            components=components,
            failure_reason=failure_reason,
            trace=trace,
            reasoning=reasoning,
        )
        return True
    except Exception as e:
        print(f"Failed to record candidate in population archive: {e}")
        return False


def prepare_candidate_policy(candidate_path, code, reasoning, mutator, archive):
    """Load a candidate, making at most one local repair after validation failure."""
    atomic_write_text(candidate_path, code)

    try:
        policy = load_policy(candidate_path)
        return {
            "code": code,
            "reasoning": reasoning,
            "policy": policy,
            "load_error": None,
        }
    except Exception as original_error:
        original_error_text = str(original_error)
        record_candidate_evaluation(
            archive,
            code,
            0.0,
            {"load_error": original_error_text, "repair_stage": "original"},
            f"Policy failed to load before repair: {original_error_text}",
            [],
            reasoning,
        )

    if mutator is None:
        return dict(code=code, reasoning=reasoning, policy=None, load_error=original_error_text)

    try:
        repaired_code, repair_reasoning = mutator.repair_policy(code, original_error_text)
    except Exception as repair_error:
        return {
            "code": code,
            "reasoning": reasoning,
            "policy": None,
            "load_error": repair_error,
        }

    repaired_code = str(repaired_code or "")
    repair_reasoning = str(repair_reasoning or "")
    combined_reasoning = f"{reasoning}\nValidator repair: {repair_reasoning}".strip()
    atomic_write_text(candidate_path, repaired_code)
    try:
        repaired_policy = load_policy(candidate_path)
        repaired_error = None
    except Exception as e:
        repaired_policy = None
        repaired_error = e

    return {
        "code": repaired_code,
        "reasoning": combined_reasoning,
        "policy": repaired_policy,
        "load_error": repaired_error,
    }


def generate_candidates(
    mutator,
    working_code,
    last_failure_reason,
    last_screenshot,
    recent_history,
    last_trace,
    n_candidates,
    pool_codes,
    crossover_probability=0.30,
    parent_selector=None,
    diagnosis_report=None,
    verified_experiments=None,
    frontier=None,
):
    """Request ``n_candidates`` new policies from the mutator.

    Most are mutations of the working policy; when the pool is large enough a
    fraction become FunSearch crossovers of two pooled parents. At most one
    slot goes to a deterministic candidate: a guard compiled from a VERIFIED
    diagnosis experiment when one exists, else the stationary-frontier guard.
    Returns a list of ``(code, reasoning)`` tuples. A request that errors
    falls back to the working policy so every slot is filled.
    """
    candidates_code = [None] * n_candidates
    first_llm_slot = 0

    if n_candidates > 0:
        # A marker denotes a location. Two different launch timings at
        # that location must still compete. Old logs only provide markers.
        legacy = [entry for entry in recent_history or [] if not entry.get("selection")]
        attempted = attempted_policy_ids(recent_history)
        for guard, label in recovery_candidates(working_code, last_trace, verified_experiments):
            if guard == working_code or policy_id(guard) in attempted:
                continue
            marker = new_guard_marker(working_code, guard)
            if marker and recently_attempted_frontier_guard(marker, legacy):
                continue
            print(f"Adding deterministic candidate: {label}.")
            candidates_code[0] = (guard, label)
            first_llm_slot = 1
            break

    # max_workers=1 serialises requests so we never hammer a local LLM that
    # cannot service concurrent completions.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        futures = {}
        for c in range(first_llm_slot, n_candidates):
            parent_pair = None
            can_attempt_crossover = parent_selector is not None or len(pool_codes) >= 2
            if can_attempt_crossover and random.random() < crossover_probability:
                print(f"Requesting Crossover {c+1}/{n_candidates} (FunSearch)...")
                if parent_selector is not None:
                    try:
                        parent_pair = parent_selector()
                    except Exception as e:
                        print(f"Population parent selection failed: {e}")
                if parent_pair is None and len(pool_codes) >= 2:
                    parent_pair = random.sample(pool_codes, 2)

            if parent_pair is not None:
                future = executor.submit(
                    mutator.crossover_policies,
                    parent_pair[0],
                    parent_pair[1],
                    recent_history,
                    temperature=0.7,
                )
            else:
                temperature = 0.7 if c == 0 else 0.9
                print(f"Requesting Mutation {c+1}/{n_candidates} (Temp: {temperature})...")
                future = executor.submit(
                    mutator.mutate_policy,
                    working_code,
                    last_failure_reason,
                    last_screenshot,
                    recent_history,
                    temperature,
                    last_trace,
                    diagnosis_report,
                    frontier=frontier,
                )
            futures[future] = c

        for future in concurrent.futures.as_completed(futures):
            c = futures[future]
            try:
                new_code, reasoning = future.result()
                candidates_code[c] = (new_code, reasoning)
                print(f"Mutation {c+1} received.")
            except Exception as e:
                print(f"Mutation {c+1} failed: {e}")
                candidates_code[c] = (working_code, f"Failed: {e}")
    return candidates_code


def resolve_end_generation(start_gen, max_generations, generations=None):
    if generations is None:
        return max_generations
    return start_gen + generations - 1


def derive_resume_state(history_entries):
    if not history_entries:
        return {
            "all_time_champion_fitness": -1.0,
            "start_generation": 1,
            "stagnation_counter": 0,
            "champion_max_frames": None,
        }
    def number(entry, key, default, converter):
        try:
            value = converter(entry.get(key, default))
            if isinstance(value, float) and not math.isfinite(value):
                return default
            return value
        except (OverflowError, TypeError, ValueError):
            return default

    champion_entry = best_promotion(history_entries) or {}

    return {
        "all_time_champion_fitness": number(champion_entry, "fitness", -1.0, float),
        "start_generation": number(history_entries[-1], "generation", 0, int) + 1,
        "stagnation_counter": number(
            history_entries[-1], "stagnation_counter", 0, int
        ),
        "champion_max_frames": number(champion_entry, "max_frames", None, int),
    }


def resolve_working_fitness_floor(
    baseline_fitness,
    champion_fitness,
    champion_max_frames,
    current_max_frames,
    verbose=True,
):
    """Pick the promotion bar for a (possibly resumed) run.

    Fitness scales with the frame budget, so flooring the bar at a historical
    champion measured under a *different* ``max_frames`` makes the bar
    unreachable (smaller budget) or trivial (larger budget) and the loop
    stagnates forever. Legacy histories without a recorded budget keep the old
    flooring behaviour.
    """
    if champion_max_frames is not None and int(champion_max_frames) != int(current_max_frames):
        if verbose and champion_fitness > baseline_fitness:
            print(
                f"Historical champion fitness {champion_fitness:.2f} was measured at "
                f"max_frames={champion_max_frames}, but this run uses max_frames={current_max_frames}. "
                f"Using the re-evaluated baseline {baseline_fitness:.2f} as the promotion bar."
            )
        return baseline_fitness
    return max(baseline_fitness, champion_fitness)


def retest_candidate_evaluation(env, mutator, candidate_path, max_frames, action_repeat):
    """Re-evaluate a candidate once to confirm a fitness gain reproduces.

    Returns ``(fitness, failure_reason, screenshot_path, trace, components, ring)``
    or ``None`` if it could not be run (the caller then withholds promotion).
    """
    try:
        policy = load_policy(candidate_path)
    except Exception as e:
        print(f"Retest load failed: {e}")
        return None
    ring = FailureSnapshotRing()
    try:
        fitness, _frames_alive, _max_x, failure_reason, screenshot_path, trace, components = evaluate_policy(
            env,
            policy,
            mutator,
            max_frames,
            action_repeat=action_repeat,
            snapshot_sink=ring,
        )
    except Exception as e:
        print(f"Retest eval failed: {e}")
        return None
    return fitness, failure_reason, screenshot_path, trace, components, ring


def retest_candidate_fitness(env, mutator, candidate_path, max_frames, action_repeat):
    """Re-evaluate a candidate once to confirm a fitness gain reproduces.

    Returns the retest fitness, or None if it could not be run (the caller then
    withholds promotion).
    """
    result = retest_candidate_evaluation(
        env, mutator, candidate_path, max_frames, action_repeat
    )
    return result[0] if result is not None else None


def resolve_retest_outcome(
    original_fitness,
    original_reason,
    original_trace,
    original_components,
    original_screenshot,
    original_ring,
    retest_result,
    working_fitness,
    screenshot_destination=None,
):
    """Confirm a candidate gain and keep metadata aligned with the min-fitness run."""
    if retest_result is None:
        return {
            "fitness": original_fitness,
            "reason": original_reason,
            "trace": original_trace,
            "components": original_components,
            "screenshot": original_screenshot,
            "ring": original_ring,
            "confirmed": False,
            "promotable": False,
        }

    (
        retest_fitness,
        retest_reason,
        retest_screenshot,
        retest_trace,
        retest_components,
        retest_ring,
    ) = retest_result
    retest_components = dict(retest_components or {})
    confirmed = (
        promotion_confirmed(original_fitness, retest_fitness, working_fitness)
        and not retest_components.get("runtime_error")
    )

    if retest_fitness < original_fitness:
        synced_components = dict(retest_components)
        for marker_key in ("frontier_guard_marker", "frontier_guard_markers"):
            if marker_key in (original_components or {}):
                synced_components[marker_key] = original_components[marker_key]
        if retest_screenshot and screenshot_destination:
            synced_screenshot = preserve_frontier_screenshot(
                retest_screenshot, screenshot_destination
            )
        else:
            synced_screenshot = retest_screenshot
        return {
            "fitness": retest_fitness,
            "reason": retest_reason,
            "trace": retest_trace,
            "components": synced_components,
            "screenshot": synced_screenshot,
            "ring": retest_ring,
            "confirmed": confirmed,
            "promotable": confirmed,
        }

    return {
        "fitness": original_fitness,
        "reason": original_reason,
        "trace": original_trace,
        "components": original_components,
        "screenshot": original_screenshot,
        "ring": original_ring,
        "confirmed": confirmed,
        "promotable": confirmed,
    }


def candidate_is_promotable(env, policy, components):
    return env is not None and policy is not None and not components.get("runtime_error")


def candidate_beats_current_best(fitness, promotable, best_fitness, best_promotable):
    return fitness > best_fitness or (
        fitness == best_fitness and promotable and not best_promotable
    )


def choose_generation_archive_path(best_candidate_path, working_path):
    return best_candidate_path or working_path


def render_candidate_video(bk2_path, mp4_path):
    if not os.path.exists(bk2_path):
        return False
    if os.path.exists(mp4_path):
        os.remove(mp4_path)
    try:
        result = subprocess.run(
            [sys.executable, "render_video.py", bk2_path, mp4_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0 and os.path.exists(mp4_path)


def policy_id(code):
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]  # same ID as PopulationArchive


def attempted_policy_ids(history):
    return {
        row["policy_id"]
        for entry in history or []
        for row in (entry.get("selection") or {}).get("candidates", [])
        if isinstance(row, dict) and row.get("policy_id")
        and row.get("decision") not in ("Retest unavailable", "Retest error")
    }


def local_candidates(working_code, frontier, experiments, history, max_frames, count):
    """Continue a finite local search across restarts at this frame budget."""
    seen = attempted_policy_ids(entry for entry in history if entry.get("max_frames") == max_frames)
    seen.add(policy_id(working_code))
    proposals = itertools.chain(
        recovery_candidates(working_code, frontier["trace"], experiments),
        search_candidates(working_code, frontier.get("frontier")),
    )
    result = []
    for code, label in proposals:
        key = policy_id(code)
        if key not in seen:
            result.append((code, label))
            seen.add(key)
            if len(result) >= count:
                break
    return result


def finish_recording(env, record_dir, destination):
    """Reset flushes the completed movie and may open another immediately."""
    if record_dir is None:
        return None
    try:
        pattern = os.path.join(record_dir, "*.bk2")
        if env.flush_recording(record_dir):
            movies = glob.glob(pattern)
        else:
            # A reset-only backend may open a new, empty episode immediately.
            movies = glob.glob(pattern)
            env.reset()
        if movies:
            path = max(movies, key=lambda name: (os.stat(name).st_mtime_ns, name))
            os.replace(path, destination)
            return destination
    except Exception as exc:
        print(f"Could not save recording: {exc}")
    return None


def evaluate_generation(
    env, mutator, population, working_code, proposals, bar, max_frames, action_repeat, record_dir, scratch
):
    """Keep each run's evidence separate until the final ranking is known."""
    evaluated = []
    seen = {}
    skipped = []
    markers = set()
    for slot, (code, reasoning) in enumerate(proposals, 1):
        path = os.path.join("policies", f"candidate_{slot - 1}.py")
        prepared = prepare_candidate_policy(path, code, reasoning, mutator, population)
        code, reasoning = prepared["code"], prepared["reasoning"]
        if code == working_code or code in seen:
            label = "Unchanged policy" if code == working_code else f"Duplicate of {seen[code]}"
            skipped.append(dict(slot=slot, first=None, retest=None, decision=label))
            print(f"Skipping candidate {slot}: {label}.")
            continue
        seen[code] = slot
        ring = FailureSnapshotRing()
        recording = None
        if prepared["policy"] is None:
            result = build_policy_load_failure(prepared["load_error"])
        else:
            print(f"Evaluating candidate {slot}...")
            result = evaluate_policy(
                env, prepared["policy"], mutator, max_frames, action_repeat=action_repeat, snapshot_sink=ring
            )
            recording = finish_recording(env, record_dir, os.path.join(scratch, f"{slot}.bk2"))
        fitness, _, _, reason, shot, trace, components = result
        print(f"Candidate {slot} fitness: {fitness:.2f}")
        marker = new_guard_marker(working_code, code)
        if marker:
            components = dict(components, frontier_guard_marker=marker)
            markers.add(marker)
        shot = preserve_frontier_screenshot(shot, os.path.join(scratch, f"{slot}.png"))
        evaluated.append(
            Candidate(slot, path, code, reasoning, fitness, reason, trace, components, shot, ring, recording)
        )

    def retest(first):
        result = retest_candidate_evaluation(env, mutator, first.path, max_frames, action_repeat)
        if result is None:
            return None
        fitness, reason, shot, trace, components, ring = result
        recording = finish_recording(env, record_dir, os.path.join(scratch, f"{first.slot}-retest.bk2"))
        shot = preserve_frontier_screenshot(shot, os.path.join(scratch, f"{first.slot}-retest.png"))
        if "frontier_guard_marker" in first.components:
            components = dict(components, frontier_guard_marker=first.components["frontier_guard_marker"])
        print(f"Candidate {first.slot} retest: {first.fitness:.2f} -> {fitness:.2f} (bar {bar:.2f})")
        return replace(
            first,
            fitness=fitness,
            reason=reason,
            screenshot=shot,
            trace=trace,
            components=components,
            ring=ring,
            recording=recording,
        )

    if evaluated:
        best, promoted, rows = select_candidate(evaluated, bar, retest)
        by_slot = {row["slot"]: row for row in rows}
        for trial in evaluated:
            row = by_slot[trial.slot]
            row["policy_id"] = policy_id(trial.code)
            record_candidate_evaluation(
                population, trial.code, trial.fitness, trial.components, trial.reason, trial.trace, trial.reasoning
            )
        if markers:
            best.components = dict(best.components, frontier_guard_markers=sorted(markers))
    else:
        best, promoted, rows = None, False, []
    return best, promoted, sorted(rows + skipped, key=lambda row: row["slot"])


def run_evaluation_loop(
    max_generations=500,
    max_frames=12000,
    n_candidates=2,
    stagnation_limit=5,
    action_repeat=1,
    generations=None,
    model_free=False,
    video=True,
):
    from emulator.sonic_env import SonicEnvWrapper

    os.makedirs("artifacts", exist_ok=True)
    with tempfile.TemporaryDirectory(dir="artifacts") as scratch:
        record_dir = os.path.join(scratch, "recordings") if video else None
        if record_dir:
            os.makedirs(record_dir)
        env = SonicEnvWrapper(record_path=record_dir)
        try:
            _evolve(
                env,
                max_generations,
                max_frames,
                n_candidates,
                stagnation_limit,
                action_repeat,
                generations,
                model_free,
                record_dir,
                scratch,
            )
        finally:
            env.close()


def _evolve(
    env,
    max_generations,
    max_frames,
    n_candidates,
    stagnation_limit,
    action_repeat,
    generations,
    model_free,
    record_dir,
    scratch,
):
    history = EvolutionHistory()
    mutator = None if model_free else MutatorClient()
    population = PopulationArchive()
    champion_path = os.path.join("policies", "champion_policy.py")
    working_path = os.path.join("policies", "working_policy.py")

    if not os.path.exists(champion_path):
        if model_free:
            raise FileNotFoundError("Model-free search needs policies/champion_policy.py")
        print("Creating initial seed policy.")
        mutator.write_seed_policy(champion_path)

    if not os.path.exists(working_path):
        shutil.copy(champion_path, working_path)

    resume_state = derive_resume_state(history.history)
    all_time_champion_fitness = resume_state["all_time_champion_fitness"]
    start_gen = resume_state["start_generation"]
    stagnation_counter = resume_state["stagnation_counter"]
    baseline_ring = FailureSnapshotRing()
    baseline_context = evaluate_working_baseline(
        env, working_path, mutator, max_frames, action_repeat=action_repeat, snapshot_sink=baseline_ring
    )
    comparable = best_promotion(history.history, max_frames=max_frames) or {}
    working_fitness = resolve_working_fitness_floor(
        baseline_context["working_fitness"],
        float(comparable.get("fitness", -1.0)),
        comparable.get("max_frames"),
        max_frames,
    )
    working_frontier = {
        "failure_reason": baseline_context["last_failure_reason"],
        "trace": baseline_context["last_trace"],
        "screenshot": preserve_frontier_screenshot(baseline_context["last_screenshot"]),
        "window": persist_frontier_window(baseline_ring, baseline_context["last_failure_reason"]),
        "frontier": baseline_context.get("components", {}).get("frontier"),
    }
    working_components = baseline_context["components"]
    seed_population_baseline(population, working_path, baseline_context)

    diagnosis_cache = {}
    end_gen = resolve_end_generation(start_gen, max_generations, generations)
    for gen in range(start_gen, end_gen + 1):
        print(f"\n--- Generation {gen} ---")

        mutation_frontier = working_frontier
        if not model_free and stagnation_counter >= stagnation_limit:
            print(
                f"Stagnation detected ({stagnation_counter} gens without improvement). "
                "Keeping the working champion and requesting a distinct strategy."
            )
            escape = build_stagnation_escape_context(
                working_fitness,
                working_frontier["trace"],
                working_frontier["screenshot"],
            )
            working_fitness = escape["working_fitness"]
            mutation_frontier = {
                "failure_reason": escape["last_failure_reason"],
                "trace": escape["last_trace"],
                "screenshot": escape["last_screenshot"],
            }
            stagnation_counter = 0

        with open(working_path, "r", encoding="utf-8") as f:
            working_code = f.read()

        # Diagnose the frontier once per generation (cached while unchanged):
        # the vision model replays the failure and experiments with inputs.
        sweep_stats = {}
        diagnosis = maybe_diagnose_frontier(
            mutator,
            mutation_frontier,
            diagnosis_cache,
            emulator_available=env is not None,
            stagnation_counter=stagnation_counter,
            sweep_stats=sweep_stats,
        )
        diagnosis_report = diagnosis.get("report") if diagnosis else None
        evidence_screenshot = diagnosis.get("evidence_screenshot") if diagnosis else None
        verified_experiments = diagnosis.get("verified_experiments") if diagnosis else None

        if model_free:
            proposals = local_candidates(
                working_code, working_frontier, verified_experiments, history.history, max_frames, n_candidates
            )
            if not proposals:
                print("No untried local moves at this frontier. Stopping local search.")
                break
        else:
            proposals = generate_candidates(
                mutator,
                working_code,
                mutation_frontier["failure_reason"],
                evidence_screenshot or mutation_frontier["screenshot"],
                history.get_recent_history(3),
                mutation_frontier["trace"],
                n_candidates,
                load_pool_codes(),
                parent_selector=population.select_parent_codes,
                diagnosis_report=diagnosis_report,
                verified_experiments=verified_experiments,
                frontier=mutation_frontier.get("frontier"),
            )

        with tempfile.TemporaryDirectory(dir=scratch) as generation_dir:
            best, promoted, rows = evaluate_generation(
                env,
                mutator,
                population,
                working_code,
                proposals,
                working_fitness,
                max_frames,
                action_repeat,
                record_dir,
                generation_dir,
            )
            if best is None:
                # Model failures can return the working code in every slot.
                # Record a non-promoting no-op without another emulator run.
                best = Candidate(
                    0,
                    working_path,
                    working_code,
                    "No new policy generated",
                    working_fitness,
                    working_frontier["failure_reason"],
                    working_frontier["trace"],
                    working_components,
                    working_frontier["screenshot"],
                    None,
                )
            best.screenshot = preserve_frontier_screenshot(
                best.screenshot, f"artifacts/failures/generation_{gen}_best.png"
            )
            rendered = False
            latest_mp4 = "artifacts/videos/latest.mp4"
            if best.recording:
                try:
                    os.makedirs("artifacts/videos", exist_ok=True)
                    rendered = render_candidate_video(best.recording, latest_mp4)
                except OSError as exc:
                    print(f"Could not render video: {exc}")

        selection = dict(
            threshold=working_fitness,
            candidates=rows,
            selected=best.slot or None,
            video=rendered,
            mode="local" if model_free else "hybrid",
        )
        if promoted:
            print(f"Candidate {best.slot} improved fitness from {working_fitness:.2f} -> {best.fitness:.2f}")
            atomic_write_text(working_path, best.code)
            working_fitness = best.fitness
            working_components = best.components
            working_frontier = {
                "failure_reason": best.reason,
                "trace": best.trace,
                "screenshot": preserve_frontier_screenshot(best.screenshot),
                "window": persist_frontier_window(best.ring, best.reason),
                "frontier": best.components.get("frontier"),
            }
            stagnation_counter = 0
            update_pool(best.code, best.fitness)
            if best.fitness > all_time_champion_fitness:
                print(f"NEW ALL-TIME CHAMPION! {all_time_champion_fitness:.2f} -> {best.fitness:.2f}")
                all_time_champion_fitness = best.fitness
                atomic_write_text(champion_path, best.code)
                if rendered:
                    try:
                        shutil.copy(latest_mp4, "artifacts/videos/champion.mp4")
                    except OSError as exc:
                        selection["champion_video"] = False
                        print(f"Failed to copy champion video: {exc}")
                if mutator is not None:
                    try:
                        mutator.extract_and_save_skills(best.code)
                    except Exception as exc:
                        print(f"Failed to extract skills: {exc}")
        else:
            stagnation_counter += 1
            print(f"No confirmed gain over {working_fitness:.2f}. Stagnation: {stagnation_counter}")
            if (
                best.slot
                and mutator is not None
                and any(token in best.reason.lower() for token in ("fatal", "stuck", "timeout", "lost a life"))
            ):
                try:
                    mutator.extract_lesson(best.reason, best.trace)
                except Exception as exc:
                    print(f"Failed to extract lesson: {exc}")

        if sweep_stats:
            selection["sweep"] = sweep_stats
        selection["working_components"] = working_components
        history.log_generation(
            gen,
            best.path,
            best.fitness,
            best.reason,
            best.screenshot,
            best.reasoning,
            stagnation_counter,
            best.components,
            max_frames=max_frames,
            promoted=promoted,
            selection=selection,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the Sonic policy evolution loop.")
    parser.add_argument("--generations", type=int, help="Number of additional generations to run.")
    parser.add_argument("--frames", type=int, default=12000, help="Maximum emulator frames per candidate.")
    parser.add_argument("--candidates", type=int, default=2, help="Candidates evaluated per generation.")
    parser.add_argument("--model-free", action="store_true", help="Search local recovery moves without model calls.")
    parser.add_argument("--no-video", action="store_true", help="Skip movie recording and rendering.")
    args = parser.parse_args(argv)
    if args.frames < 1 or args.candidates < 1 or (args.generations is not None and args.generations < 1):
        parser.error("frames, candidates and generations must be positive")
    options = {}
    if args.model_free:
        options["model_free"] = True
    if args.no_video:
        options["video"] = False
    try:
        run_evaluation_loop(
            generations=args.generations, max_frames=args.frames, n_candidates=args.candidates, **options
        )
    except ImportError as exc:
        parser.error(f"Missing training dependency ({exc}). Install the retro backend and import your ROM.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
