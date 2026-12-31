"""Mechanical escape sweep over the persisted frontier window.

The agentic diagnosis gives a vision model ~6 experiment tool-calls to find a
verified escape; each experiment is milliseconds of emulator compute. A stuck
frontier is usually beaten by a *standard* Sonic move with the right timing —
exactly the space a mechanical battery scans faster and more reliably than a
model guessing timings one call at a time (live-observed: an entire budget spent
hand-tuning one run-up length). The sweep tries a battery of canonical escapes
from every frontier-pinned savestate. Verified escapes flow into the SAME
``verified_experiments`` shape the diagnosis session produces, so the existing
guard compiler consumes them unchanged; the vision model is reserved for spots
where the battery fails.
"""

from core.diagnosis import SEQUENCE_MAX_FRAMES, DiagnosisSession

# Canonical single holds: (actions, hold_frames).
SINGLE_HOLDS = (
    ("RIGHT,B", 30),      # short hop forward
    ("RIGHT,B", 60),      # full jump forward
    ("RIGHT,UP,B", 45),   # high jump
    ("RIGHT,DOWN", 60),   # roll through
    ("RIGHT", 120),       # push through / momentum
)

# Canonical sequences: run-up length is the usual unknown at a pit or wall, and
# Sonic's jump fires on the B *press*, so "run then jump at the edge" needs
# segments. Each ends with a travel segment so a cleared obstacle is actually
# crossed (the verifier needs max_x past the frontier).
SEQUENCES = (
    ({"actions": "RIGHT", "frames": 30}, {"actions": "RIGHT,B", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
    ({"actions": "RIGHT", "frames": 60}, {"actions": "RIGHT,B", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
    ({"actions": "RIGHT", "frames": 120}, {"actions": "RIGHT,B", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
    # Long forward runways: from a standstill Sonic nears top speed in ~3s, and
    # a FORWARD B-less run-up compiles into the position-gated (replay-faithful)
    # guard, unlike back-up sequences which need band-anchored time replay.
    ({"actions": "RIGHT", "frames": 180}, {"actions": "RIGHT,B", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
    ({"actions": "RIGHT", "frames": 240}, {"actions": "RIGHT,B", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
    ({"actions": "RIGHT", "frames": 60}, {"actions": "RIGHT,UP,B", "frames": 50}, {"actions": "RIGHT", "frames": 100}),
    ({"actions": "RIGHT", "frames": 180}, {"actions": "RIGHT,UP,B", "frames": 50}, {"actions": "RIGHT", "frames": 100}),
    ({"actions": "RIGHT,DOWN", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
    # Back up for a longer runway, then jump at speed. Wide gaps need launch
    # SPEED: the runway length is the dominant unknown, so scan it too.
    ({"actions": "LEFT", "frames": 25}, {"actions": "RIGHT", "frames": 55}, {"actions": "RIGHT,B", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
    ({"actions": "LEFT", "frames": 60}, {"actions": "RIGHT", "frames": 120}, {"actions": "RIGHT,B", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
    ({"actions": "LEFT", "frames": 120}, {"actions": "RIGHT", "frames": 180}, {"actions": "RIGHT,B", "frames": 45}, {"actions": "RIGHT", "frames": 120}),
)


# Early-exit threshold: keep sweeping until an escape clears the frontier by
# this margin (px). Stopping on the first zero-margin verifies starved robust
# escapes behind marginal ones (agency review: short-hop-first ordering plus a
# stop-after-2 count let two +4px verifies end the sweep).
ROBUST_ESCAPE_MARGIN = 50


def battery_description():
    """One-line prose summary of the battery, GENERATED from the constants so
    the note handed to the vision model can never drift from what actually ran
    (agency review: a hardcoded copy had already drifted)."""
    holds = ", ".join(f"{actions} x{frames}" for actions, frames in SINGLE_HOLDS)
    sequences = "; ".join(
        "->".join(f"{s['actions']} x{s['frames']}" for s in seq) for seq in SEQUENCES
    )
    return f"single holds: {holds}. sequences: {sequences}"


def sweep_offsets(window, max_offsets=4):
    """Rewind offsets to sweep from, most runway first.

    Frontier-pinned savestates are the moments just before max-x stopped
    improving — the death/stall approach. Earliest pin first: it has the most
    runway to rebuild speed before the obstacle. Without pins (legacy windows),
    fall back to the largest-x snapshots.
    """
    try:
        failure_frame = int(window.get("failure", {}).get("frame", 0))
    except (TypeError, ValueError):
        return []
    snapshots = window.get("snapshots", [])
    pinned = [s for s in snapshots if s.get("frontier")]
    chosen = pinned or sorted(snapshots, key=lambda s: s.get("x_pos", 0), reverse=True)[:max_offsets]
    offsets = []
    for snapshot in sorted(chosen, key=lambda s: s.get("frame", 0))[:max_offsets]:
        try:
            offset = failure_frame - int(snapshot["frame"])
        except (KeyError, TypeError, ValueError):
            continue
        if offset >= 0:
            offsets.append(offset)
    return offsets


# Try two promising launches, at most six nearby timings each. Keeping
# the rollout horizon bounded matters even when no model calls are involved.
TIMING_DELTAS = (-8, 8, -3, 3, -1, 1)


def timing_variations(trials):
    """Shift the last run-up before B. Preserve the input and all later holds."""
    # A long run-up can reach the wall and then stall before B is
    # pressed. Prefer a jump that actually moved, even if that wall
    # would have given a slightly higher peak to a motionless jump.
    ranked = sorted(trials, key=lambda trial: trial[0], reverse=True)
    for delta in TIMING_DELTAS:
        for _, offset, segments, jump in ranked[:2]:
            run = segments[jump - 1]
            if run["frames"] + delta <= 0 or sum(s["frames"] for s in segments) + delta > SEQUENCE_MAX_FRAMES:
                continue
            adjusted = list(segments)
            adjusted[jump - 1] = dict(run, frames=run["frames"] + delta)
            yield offset, adjusted


def sweep_frontier_escapes(
    window,
    session_factory=None,
    max_offsets=4,
    stop_after=2,
    verbose=True,
    stats=None,
):
    """Run standard escapes, then refine the strongest measured jump timings.

    Returns (verified_experiments, summary). Optional stats describe the work
    actually performed, including incomplete sweeps and failed replays.
    """
    build = session_factory or DiagnosisSession
    session = None
    trials = []
    if stats is None:
        stats = {}
    stats.clear()
    stats.update(standard=0, refinements=0, errors=0, verified=0, complete=False)
    try:
        try:
            session = build(window, capture_screenshots=False)
        except TypeError:
            session = build(window)
        offsets = sweep_offsets(window, max_offsets=max_offsets)
        if not offsets:
            return [], "Escape sweep skipped: no usable savestates in the window."
        failure = window.get("failure", {})
        frontier_x = int(failure.get("frontier_x", failure.get("x_pos", 0)))
        stats["frontier_x"] = frontier_x

        def satisfied():
            verified = session.verified_experiments
            return len(verified) >= max(stop_after, 4) or any(
                e.get("max_x", 0) - frontier_x >= ROBUST_ESCAPE_MARGIN for e in verified
            )

        def record(result, kind):
            stats[kind] += 1
            if not result.get("ok"):
                stats["errors"] += 1
                return False
            if result.get("comparable") and "max_x" in result:
                peak = result["max_x"]
                stats["peak_x"] = max(stats.get("peak_x", peak), peak)
            return True

        for offset in offsets:
            # A broken state or backend should not trigger a process restart
            # for every action. Move to the next snapshot on the first error.
            for actions, hold in SINGLE_HOLDS:
                result = session.try_actions(offset, actions, hold)
                if not record(result, "standard") or satisfied():
                    break
            else:
                for segments in SEQUENCES:
                    result = session.try_action_sequence(offset, list(segments))
                    if not record(result, "standard") or satisfied():
                        break
                    if not result.get("comparable") or "max_x" not in result:
                        continue
                    jump = next((i for i, seg in enumerate(segments) if "B" in seg["actions"].split(",")), None)
                    if jump and segments[jump - 1]["actions"] == "RIGHT":
                        rank = (bool(result.get("jump_gain")), result["max_x"], result["survived"])
                        trials.append((rank, offset, segments, jump))
            if satisfied():
                break

        if not satisfied():
            for offset, adjusted in timing_variations(trials):
                result = session.try_action_sequence(offset, adjusted)
                if not record(result, "refinements") or satisfied():
                    break

        experiments = sorted(session.verified_experiments, key=lambda e: e.get("max_x", 0), reverse=True)
        stats["verified"] = len(experiments)
        stats["complete"] = not stats["errors"]
        summary = (
            f"Mechanical escape sweep: {stats['standard']} standard attempts and "
            f"{stats['refinements']} timing variations at x={frontier_x}. "
        )
        if stats["errors"]:
            summary += f"{stats['errors']} replay error(s). "
        if experiments:
            best = experiments[0]
            summary += (
                f"{len(experiments)} VERIFIED escape(s) found. Best from x={best.get('start_x')} "
                f"reached x={best.get('max_x')}."
            )
        elif stats["complete"]:
            summary += "Of the inputs tested, none beat it safely."
        else:
            summary += "Incomplete sweep. No escape verified."
        if verbose:
            print(summary)
        return experiments, summary
    except Exception as e:
        return [], f"Escape sweep failed: {type(e).__name__}: {e}"
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
