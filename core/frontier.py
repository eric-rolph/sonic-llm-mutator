"""Deterministic frontier-guard candidates.

When the working policy's trace proves it is repeatedly stationary at one
zone/act/x frontier, one candidate slot gets a narrow, mechanical recovery
guard prepended to the working code. This gives the search a hill-climbing
path around full-policy rewrites that would regress earlier acts.
"""

import ast
import re

from core.actions import GENESIS_BUTTONS
from core.policy_validator import validate_policy_source


def build_frontier_guard_candidate(working_code, trace, sample_count=3, x_radius=25):
    """Add one narrow recovery guard when the working policy repeatedly stalls."""
    samples = list(trace or [])[-sample_count:]
    if len(samples) < sample_count:
        return None

    zone = samples[-1].get("zone")
    act = samples[-1].get("act")
    xs = [int(sample.get("x", 0)) for sample in samples]
    velocities = [abs(float(sample.get("x_velocity", 0) or 0)) for sample in samples]
    if any((sample.get("zone"), sample.get("act")) != (zone, act) for sample in samples):
        return None
    if max(xs) - min(xs) > x_radius or max(velocities) >= 0.5:
        return None

    frontier_x = round(sum(xs) / len(xs))
    marker = f"# FRONTIER_GUARD zone={zone} act={act} x={frontier_x}"
    for existing_zone, existing_act, existing_x in re.findall(
        r"# FRONTIER_GUARD zone=(\S+) act=(\S+) x=(-?\d+)",
        working_code,
    ):
        if (
            existing_zone == str(zone)
            and existing_act == str(act)
            and abs(int(existing_x) - frontier_x) <= x_radius * 2
        ):
            return None

    last_action = str(samples[-1].get("action", ""))
    recovery_action = "RIGHT,B" if "DOWN" in last_action or "B" not in last_action else "RIGHT"

    lower = frontier_x - x_radius
    upper = frontier_x + x_radius
    return _insert_guard_lines(working_code, [
        marker,
        "if (",
        f'    state.get("zone") == {zone!r}',
        f'    and state.get("act") == {act!r}',
        f'    and {lower} <= state.get("x_pos", 0) <= {upper}',
        '    and abs(state.get("x_velocity", 0)) < 0.5',
        "):",
        f'    return "{recovery_action}"',
    ])


def frontier_guard_marker(code):
    match = re.search(r"# FRONTIER_GUARD zone=\S+ act=\S+ x=-?\d+", code or "")
    return match.group(0) if match else None


_ALL_MARKERS = re.compile(r"# (?:FRONTIER|DIAGNOSIS|LLM|SEARCH)_GUARD zone=\S+ act=\S+ x=-?\d+")


def guard_markers(code):
    """Every guard marker of every type present in ``code``."""
    return set(_ALL_MARKERS.findall(code or ""))


def new_guard_marker(base_code, candidate_code):
    """The marker a guard candidate INTRODUCED over the code it was built from.

    Candidates inherit every previously promoted guard marker, and markers of
    all types coexist, so searching the candidate by type priority (or by text
    position — insertion lands *below* the previous guard's marker comment)
    records a stale marker. That broke PR #17's retry dedupe: failed guards
    were re-built and re-evaluated every generation, and legitimate new
    frontier guards were spuriously suppressed by their promoted predecessor's
    marker (agency review, confirmed). The set difference is type- and
    position-independent.
    """
    introduced = guard_markers(candidate_code) - guard_markers(base_code)
    return sorted(introduced)[0] if introduced else None


def _insert_guard_lines(working_code, guard_body_lines):
    """Insert guard lines at the top of get_action, preserving indentation."""
    try:
        tree = ast.parse(working_code)
        function = next(
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "get_action"
        )
        first_body_line = function.body[0].lineno - 1
    except (SyntaxError, StopIteration, IndexError):
        return None

    lines = working_code.splitlines(keepends=True)
    indent = lines[first_body_line][:len(lines[first_body_line]) - len(lines[first_body_line].lstrip())]
    # AST line numbers skip comments. Insert before the first marker so
    # replacing an older guard cannot strip a different, newer guard.
    while first_body_line and _ALL_MARKERS.fullmatch(lines[first_body_line - 1].strip()):
        first_body_line -= 1
    guard = [f"{indent}{line}\n" for line in guard_body_lines] + ["\n"]
    candidate = "".join(lines[:first_body_line] + guard + lines[first_body_line:])
    try:
        validate_policy_source(candidate)
    except Exception:
        return None
    return candidate


def build_diagnosis_guard_candidate(working_code, experiment, x_radius=25):
    """Compile a VERIFIED diagnosis experiment into a mechanical guard.

    The diagnosis session *measured* that holding ``actions`` from around
    ``start_x`` beat the run's frontier. Injecting exactly that input over the
    verified traversal range removes the riskiest step — trusting an LLM to
    translate its own finding into code — from the loop.
    """
    if not isinstance(experiment, dict):
        return None
    try:
        zone = int(experiment["zone"])
        act = int(experiment["act"])
        start_x = int(experiment["start_x"])
        max_x = int(experiment["max_x"])
    except (KeyError, TypeError, ValueError):
        return None
    if max_x <= start_x:
        return None

    marker = f"# DIAGNOSIS_GUARD zone={zone} act={act} x={start_x}"
    for existing_zone, existing_act, existing_x in re.findall(
        r"# DIAGNOSIS_GUARD zone=(\S+) act=(\S+) x=(-?\d+)",
        working_code,
    ):
        if (
            existing_zone == str(zone)
            and existing_act == str(act)
            and abs(int(existing_x) - start_x) <= x_radius * 2
        ):
            # A newer verified escape at the same spot SUPERSEDES the old
            # guard (live-observed: a promoted x-threshold guard blocked its
            # own frame-replay replacement, freezing iteration at the dip).
            stripped = _strip_guard_block(
                working_code,
                f"# DIAGNOSIS_GUARD zone={existing_zone} act={existing_act} x={existing_x}",
                x_radius=x_radius,
            )
            if stripped is None:
                return None  # guard was hand-mangled by a mutation; stay safe
            working_code = stripped

    lower = start_x - x_radius
    # Apply the verified input through the measured traversal, then hand
    # control back to the existing policy at the new frontier.
    upper = max_x
    head = [
        marker,
        "if (",
        f"    state.get(\"zone\") == {zone!r}",
        f"    and state.get(\"act\") == {act!r}",
        f"    and {lower} <= state.get(\"x_pos\", 0) < {upper}",
        "):",
    ]

    segments = experiment.get("segments") or []
    if len(segments) >= 2:
        # Compile a timed sequence as FRAME REPLAY. The jump and everything
        # after it must be TIME-held (x-threshold dispatch releases B after the
        # few frames it takes to cross a band, turning a verified full jump
        # into a short hop). But anchoring the whole replay on band ENTRY is
        # position-sloppy: entering the +/-25 band early makes a timed run-up
        # fall short of the measured launch point (live-observed: verified
        # escape reached x=4272, the compiled replay peaked at 4263 and died).
        # So when the first segment is a plain B-less run-up and the second
        # segment's measured start_x is known, gate the run-up BY POSITION and
        # anchor the timed replay exactly at the measured launch x.
        cleaned = []
        for segment in segments:
            seg_actions = _valid_actions(segment.get("actions") if isinstance(segment, dict) else None)
            try:
                seg_frames = max(1, int(segment["frames"]))
            except (KeyError, TypeError, ValueError):
                return None
            if seg_actions is None:
                return None
            seg_start_x = None
            if isinstance(segment, dict):
                try:
                    seg_start_x = int(segment["start_x"])
                except (KeyError, TypeError, ValueError):
                    seg_start_x = None
            cleaned.append((seg_frames, seg_actions, seg_start_x))

        # The survival settle is part of the VERIFIED trajectory (the input was
        # held through it and Sonic lived): replay it too, instead of handing
        # control back to the base policy 90 frames early (live-observed: the
        # verified run reached x=4917 holding RIGHT through the settle; the
        # compiled guard handed back after the scripted input and the base
        # policy died at 4351).
        try:
            settle_extra = int(experiment.get("settle_frames", 0) or 0)
        except (TypeError, ValueError):
            settle_extra = 0
        settle_extra = max(0, min(settle_extra, 300))
        if settle_extra and cleaned:
            last_frames, last_actions, last_start = cleaned[-1]
            cleaned[-1] = (last_frames + settle_extra, last_actions, last_start)

        counter = f"_DIAG_REPLAY_{zone}_{act}_{start_x}"
        launch_x = cleaned[1][2]
        position_gated = (
            "B" not in cleaned[0][1]
            and launch_x is not None
            and launch_x > start_x
        )
        if position_gated:
            timed = cleaned[1:]
            total_frames = sum(frames for frames, _, _ in timed)
            body = [
                f"global {counter}",
                f"if {counter!r} not in globals():",
                f"    {counter} = -1",
                "if (",
                f"    state.get(\"zone\") == {zone!r}",
                f"    and state.get(\"act\") == {act!r}",
                f"    and {counter} < {total_frames}",
                "):",
                "    _diag_x = state.get(\"x_pos\", 0)",
                f"    if {counter} < 0 and {lower} <= _diag_x < {launch_x}:",
                f"        return \"{cleaned[0][1]}\"",  # position-gated run-up
                f"    if {counter} < 0 and {launch_x} <= _diag_x <= {launch_x + x_radius}:",
                f"        {counter} = 0",  # anchor exactly at the measured launch
                f"    if {counter} >= 0:",
                f"        {counter} = {counter} + 1",
            ]
            threshold = 0
            for seg_frames, seg_actions, _ in timed[:-1]:
                threshold += seg_frames
                body.append(f"        if {counter} <= {threshold}:")
                body.append(f"            return \"{seg_actions}\"")
            body.append(f"        return \"{timed[-1][1]}\"")
            guard_lines = [marker] + body
            return _insert_guard_lines(working_code, guard_lines)

        # General PHASE MACHINE for sequences whose leading segments are B-less
        # travel with measured boundaries (e.g. back-up-then-charge-then-jump):
        # each travel phase holds its input BY POSITION until the next
        # segment's measured start x, then the timed replay anchors at the
        # first B segment. Live-observed: the backward escape verified at
        # x=4917 but its band-anchored time replay peaked at 4258 -- entry slop
        # compounds across a back-up, so time alone cannot reproduce it.
        first_b = next((i for i, (_, acts, _) in enumerate(cleaned) if "B" in acts), None)
        phases_usable = (
            first_b is not None
            and first_b >= 1
            and all(cleaned[i][2] is not None for i in range(first_b + 1))
        )
        if phases_usable:
            phase_var = f"_DIAG_PHASE_{zone}_{act}_{start_x}"
            timed = cleaned[first_b:]
            total_frames = sum(frames for frames, _, _ in timed)
            body = [
                f"global {phase_var}, {counter}",
                f"if {phase_var!r} not in globals():",
                f"    {phase_var} = -1",
                f"    {counter} = -1",
                "if (",
                f"    state.get(\"zone\") == {zone!r}",
                f"    and state.get(\"act\") == {act!r}",
                f"    and {counter} < {total_frames}",
                "):",
                "    _diag_x = state.get(\"x_pos\", 0)",
                f"    if {phase_var} < 0 and {lower} <= _diag_x <= {start_x + x_radius}:",
                f"        {phase_var} = 0",
                f"    if {phase_var} >= 0:",
            ]
            for i in range(first_b):
                _, seg_actions, seg_start = cleaned[i]
                boundary = cleaned[i + 1][2]
                if boundary != seg_start:
                    comparison = ">" if boundary < seg_start else "<"
                    body += [
                        f"        if {phase_var} == {i}:",
                        f"            if _diag_x {comparison} {boundary}:",
                        f"                return \"{seg_actions}\"",
                        f"            {phase_var} = {i + 1}",
                    ]
                else:
                    body += [
                        f"        if {phase_var} == {i}:",
                        f"            {phase_var} = {i + 1}",
                    ]
            body += [
                f"        if {phase_var} == {first_b} and {counter} < 0:",
                f"            {counter} = 0",
                f"        if {counter} >= 0:",
                f"            {counter} = {counter} + 1",
            ]
            threshold = 0
            for seg_frames, seg_actions, _ in timed[:-1]:
                threshold += seg_frames
                body.append(f"            if {counter} <= {threshold}:")
                body.append(f"                return \"{seg_actions}\"")
            body.append(f"            return \"{timed[-1][1]}\"")
            return _insert_guard_lines(working_code, [marker] + body)

        total_frames = sum(frames for frames, _, _ in cleaned)
        body = [
            f"global {counter}",
            f"if {counter!r} not in globals():",
            f"    {counter} = 0",
            "if (",
            f"    state.get(\"zone\") == {zone!r}",
            f"    and state.get(\"act\") == {act!r}",
            f"    and {counter} < {total_frames}",
            f"    and ({counter} > 0 or {lower} <= state.get(\"x_pos\", 0) <= {start_x + x_radius})",
            "):",
            f"    {counter} = {counter} + 1",
        ]
        threshold = 0
        for seg_frames, seg_actions, _ in cleaned[:-1]:
            threshold += seg_frames
            body.append(f"    if {counter} <= {threshold}:")
            body.append(f"        return \"{seg_actions}\"")
        body.append(f"    return \"{cleaned[-1][1]}\"")
        guard_lines = [marker] + body
        return _insert_guard_lines(working_code, guard_lines)

    actions = _valid_actions(experiment.get("actions"))
    if actions is None:
        return None
    return _insert_guard_lines(working_code, head + [f"    return \"{actions}\""])


def _valid_actions(actions):
    """Keep only valid Genesis buttons — exactly what the emulator held."""
    tokens = [t.strip().upper() for t in str(actions or "").split(",")]
    valid_tokens = [t for t in tokens if t in GENESIS_BUTTONS]
    return ",".join(valid_tokens) if valid_tokens else None


def _strip_guard_block(code, marker_text, max_block_lines=40, x_radius=25):
    """Remove one generated guard block: its marker line through the blank
    line every insertion appends. Returns None when the block no longer has
    that shape (e.g. a mutation rewrote it), so callers can stay conservative.
    """
    lines = code.splitlines(keepends=True)
    start = next(
        (index for index, line in enumerate(lines) if line.strip() == marker_text),
        None,
    )
    if start is None:
        return None
    # Old policies stacked marker comments in insertion order, above the
    # bodies in reverse order. Walk past newer bodies and check the target
    # before removing anything. Keep all unrelated markers and bodies.
    body = start + 1
    while body < len(lines) and _ALL_MARKERS.fullmatch(lines[body].strip()):
        body += 1
    newer = body - start - 1
    for _ in range(newer + 1):
        end = body
        while end < len(lines) and lines[end].strip():
            if end - body >= max_block_lines or _ALL_MARKERS.fullmatch(lines[end].strip()):
                return None
            end += 1
        if end >= len(lines) or end == body:
            return None
        block_start = body
        block = "".join(lines[body:end])
        body = end + 1

    zone, act, x = re.search(r"zone=(-?\d+) act=(-?\d+) x=(-?\d+)", marker_text).groups()
    if not (f'state.get("zone") == {zone}' in block and f'state.get("act") == {act}' in block):
        return None
    if not (f"_DIAG_REPLAY_{zone}_{act}_{x}" in block or
            f'{int(x) - x_radius} <= state.get("x_pos", 0) < ' in block):
        return None
    del lines[block_start:end + 1]
    del lines[start]
    return "".join(lines)


def diagnosis_guard_marker(code):
    match = re.search(r"# DIAGNOSIS_GUARD zone=\S+ act=\S+ x=-?\d+", code or "")
    return match.group(0) if match else None


def experiment_position_gateable(experiment):
    """True when the experiment compiles into a position-faithful guard.

    B-less travel run-ups with measured boundaries (forward or backward) replay
    by POSITION (position gate / phase machine), which live testing showed is
    faithful; anything else falls back to band-anchored TIME replay, whose
    band-entry slop repeatedly missed precision jumps (verified x=4917 replayed
    as x=4258). Candidate selection prefers gateable experiments even at
    slightly lower verified max_x.
    """
    segments = (experiment or {}).get("segments") or []
    if len(segments) < 2:
        return True  # single holds compile to x-threshold guards (positional)
    first_b = None
    for index, segment in enumerate(segments):
        if "B" in str((segment or {}).get("actions", "")):
            first_b = index
            break
    if first_b is None or first_b < 1:
        return False  # all-travel or jump-first: time replay only
    for segment in segments[: first_b + 1]:
        try:
            int(segment["start_x"])
        except (KeyError, TypeError, ValueError):
            return False
    return True


def build_llm_guard_candidate(working_code, proposal, x_radius=25):
    """Compile an UNVERIFIED structured model proposal into a preserving guard.

    Unlike a free-form rewrite, a proposal can only PREPEND a narrow recovery
    guard to the working policy; it can never regress the code that already
    works. The model decides only WHAT to try (buttons, and optionally how many
    frames to hold them); the WHERE (zone/act/x) comes from authoritative
    emulator state, and the normal evaluation -- not the model -- confirms
    whether it helps. Marked distinctly from a VERIFIED diagnosis guard so the
    two never supersede each other.
    """
    return _build_action_guard(working_code, proposal, x_radius, "LLM")


def _build_action_guard(working_code, proposal, x_radius, kind):
    if not isinstance(proposal, dict):
        return None
    try:
        zone = int(proposal["zone"])
        act = int(proposal["act"])
        x = int(proposal["x"])
    except (KeyError, TypeError, ValueError):
        return None
    actions = _valid_actions(proposal.get("action", proposal.get("actions")))
    if actions is None:
        return None
    try:
        hold_frames = int(proposal.get("hold_frames", 0) or 0)
    except (TypeError, ValueError):
        hold_frames = 0
    hold_frames = max(0, min(hold_frames, 300))

    marker = f"# {kind}_GUARD zone={zone} act={act} x={x}"
    for existing_zone, existing_act, existing_x in re.findall(
        rf"# {kind}_GUARD zone=(\S+) act=(\S+) x=(-?\d+)",
        working_code,
    ):
        if (
            existing_zone == str(zone)
            and existing_act == str(act)
            and abs(int(existing_x) - x) <= x_radius * 2
        ):
            return None

    lower = x - x_radius
    upper = x + x_radius
    if hold_frames >= 1:
        # Hold the proposed action for hold_frames once Sonic first reaches the
        # band, mirroring the verified frame-replay guard (the deterministic
        # emulator makes the replay faithful).
        counter = f"_{kind}_REPLAY_" + f"{zone}_{act}_{x}".replace("-", "n")
        body = [
            marker,
            f"global {counter}",
            f"if {counter!r} not in globals():",
            f"    {counter} = 0",
            "if (",
            f'    state.get("zone") == {zone!r}',
            f'    and state.get("act") == {act!r}',
            f"    and {counter} < {hold_frames}",
            f'    and ({counter} > 0 or {lower} <= state.get("x_pos", 0) <= {upper})',
            "):",
            f"    {counter} = {counter} + 1",
            f'    return "{actions}"',
        ]
        return _insert_guard_lines(working_code, body)

    body = [
        marker,
        "if (",
        f'    state.get("zone") == {zone!r}',
        f'    and state.get("act") == {act!r}',
        f'    and {lower} <= state.get("x_pos", 0) <= {upper}',
        "):",
        f'    return "{actions}"',
    ]
    return _insert_guard_lines(working_code, body)


def llm_guard_marker(code):
    match = re.search(r"# LLM_GUARD zone=\S+ act=\S+ x=-?\d+", code or "")
    return match.group(0) if match else None


def recently_attempted_frontier_guard(marker, recent_history):
    for entry in recent_history or []:
        recorded_marker = entry.get("frontier_guard_marker")
        if recorded_marker is None:
            recorded_marker = entry.get("components", {}).get("frontier_guard_marker")
        recorded_markers = entry.get("components", {}).get("frontier_guard_markers", [])
        if marker in recorded_markers:
            return True
        if recorded_marker == marker:
            return True
    return False


def recovery_candidates(working_code, trace, verified_experiments):
    """Yield measured escapes first, then the stationary recovery."""
    for experiment in sorted(
        verified_experiments or [],
        key=lambda e: (experiment_position_gateable(e), e.get("max_x", 0)),
        reverse=True,
    ):
        guard = build_diagnosis_guard_candidate(working_code, experiment)
        if guard:
            yield guard, "Diagnosed guard (verified input)"
    guard = build_frontier_guard_candidate(working_code, trace)
    if guard:
        yield guard, "Deterministic frontier guard"


def search_candidates(working_code, frontier):
    """Explore launch positions and hold durations without any model calls.

    Target the peak x recorded by the evaluator, even after a respawn.
    Each proposal runs from the start and must pass the normal retest.
    """
    if not frontier:
        return
    for lead in (48, 96, 16, 160, 240, 320):
        x = frontier["x"] - lead
        if x < 0:
            continue
        for actions, frames in (("RIGHT,B", 45), ("RIGHT,DOWN", 60), ("RIGHT,B", 12),
                                ("RIGHT", 90), ("RIGHT,UP,B", 30)):
            proposal = dict(frontier, x=x, action=actions, hold_frames=frames)
            guard = _build_action_guard(working_code, proposal, 6, "SEARCH")
            if guard:
                yield guard, f"Local search at x={x}, hold {actions} for {frames} frames"
