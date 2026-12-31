"""Compare actual act transitions, lives lost and progress across Sonic save states."""

import argparse
import json
from pathlib import Path

from core.evaluation import evaluate_policy
from core.evaluator import DISTANCE_WEIGHT
from core.policy_loader import load_policy
from emulator.sonic_env import SonicEnvWrapper

# Order in the game differs from the internal zone IDs.
ZONES = ("GreenHill", "Labyrinth", "Marble", "StarLight", "SpringYard", "ScrapBrain")
ACTS = [(z, a) for z in (0, 2, 4, 1, 3, 5) for a in range(3)]
STARTS = [f"{ZONES[z]}Zone.Act{a + 1}" for z, a in ACTS[:-1]]


class GameplayLog:
    """Observe the evaluator's post-step states without changing its decisions."""

    def __init__(self, start):
        self.current = ACTS[STARTS.index(start)]
        self.previous_lives = None
        self.clears = []
        self.deaths = []
        self.peak = 0
        self.first_peak = 0
        self.first_rings = 0

    def record(self, env, frame, state, act_max_x=None):
        if frame == 0:
            return  # Legacy reset does not supply RAM until the first step.
        identity = (state["zone"], state["act"])
        lives = state["lives"]
        if self.previous_lives is not None and lives < self.previous_lives:
            self.deaths.append(frame)
        self.previous_lives = lives
        if frame == 1 and identity != self.current:
            raise ValueError(f"Unexpected starting act {identity}, expected {self.current}")
        if identity != self.current and identity in ACTS and ACTS.index(identity) == ACTS.index(self.current) + 1:
            self.clears.append(dict(zone=self.current[0], act=self.current[1], frame=frame, peak_x=self.peak))
            self.current = identity
            self.peak = 0
        if identity == self.current:
            self.peak = max(self.peak, int(act_max_x or 0))
            if not self.clears:
                self.first_peak = max(self.first_peak, int(state["x_pos"]))
                self.first_rings = max(self.first_rings, int(state["rings"]))


def run(path, start, frames, backend, *, allow_backtracking=True):
    policy = load_policy(path)
    log = GameplayLog(start)
    env = SonicEnvWrapper(state=start, backend=backend)
    try:
        score, elapsed, _, reason, _, _, comp = evaluate_policy(
            env,
            policy,
            None,
            max_frames=frames,
            verbose=False,
            snapshot_sink=log,
            allow_backtracking=allow_backtracking,
        )
    finally:
        env.close()
    if comp.get("runtime_error"):
        raise RuntimeError(comp["runtime_error"])
    return dict(
        start=start,
        backend=env.backend,
        frame_limit=frames,
        stall_mode="marble-exploration" if allow_backtracking else "x-only",
        frames=elapsed,
        fitness=round(score, 2),
        first_peak=log.first_peak,
        peak_rings=log.first_rings,
        clears=log.clears,
        deaths=log.deaths,
        frontier=comp.get("frontier"),
        distance=comp["distance"] / DISTANCE_WEIGHT,
        reason=reason,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default="policies/champion_policy.py")
    parser.add_argument("--frames", type=int, default=12000)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--x-only", action="store_true", help="Reproduce the original horizontal stall detector.")
    parser.add_argument("--states", nargs="+", choices=STARTS, default=STARTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if len(set(args.states)) != len(args.states):
        parser.error("each start may only be measured once")
    rows = []
    for start in args.states:
        row = run(args.policy, start, args.frames, args.backend, allow_backtracking=not args.x_only)
        rows.append(row)
        print(start, row["first_peak"], row["clears"], row["deaths"], row["frontier"], row["frames"], flush=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(
        f"{sum(bool(row['clears']) for row in rows)}/{len(rows)} starting acts cleared, "
        f"{sum(len(row['clears']) for row in rows)} total transitions, "
        f"{sum(len(row['deaths']) for row in rows)} lives lost"
    )


if __name__ == "__main__":
    main()
