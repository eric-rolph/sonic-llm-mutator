# Marble Zone gameplay benchmark

The champion cleared Marble Zone in one uninterrupted run from Act 1. It pushed blocks onto lava, rode them through geysers, climbed the passages, landed eight hits on the boss and opened the capsule. The game advanced to Spring Yard Act 1 with all three lives.

| Continuous run from Marble Act 1 | Frame from reset |
|---|---:|
| Entered Marble Act 2 | 5,636 |
| Entered Marble Act 3 | 14,337 |
| Entered Spring Yard Act 1 | 25,117 |
| End of replay in Spring Yard | 26,170 |

The longer replay ran twice. Both runs produced identical results. The transitions in this table are excluded from the 17-start totals below.

## Before and after

Each of the 17 installed starts ran independently for up to 12,000 frames. We counted a clear when the observed zone and act changed to the next pair in game order. A later start can repeat a clear from an earlier run. A screen edge, a score bonus or a respawn does not qualify.

| Outcome | Original 0b1ae80 | Previous d5d5a41 | Marble champion |
|---|---:|---:|---:|
| Total act transitions | 1 | 8 | 11 |
| Distinct acts cleared | 1 | 5 | 8 |
| Starts that reached the next act | 1 | 5 | 8 |
| Lives lost | 8 | 0 | 0 |
| Sum of starting-act peak x | 26,237 | 87,362 | 99,321 |
| Sum of peak x across acts played | 31,166 | 133,614 | 153,614 |
| Sum of starting-act peak rings | 80 | 299 | 311 |

The transition count increased **1,000%** from the original policy and **37.5%** from the [Green Hill champion](gameplay.md). The other 14 starts matched the previous champion on every recorded field. These measurements describe the same starts used for route search. They do not measure performance on unseen starts or an increase in playing speed.

| Independent start | Original peak x | Previous peak x | New peak x | New transition frame | New lives lost |
|---|---:|---:|---:|---:|---:|
| Marble Act 1 | 853 | 4,085 | 6,439 | 5,636 | 0 |
| Marble Act 2 | 821 | 1,653 | 6,439 | 9,483 | 0 |
| Marble Act 3 | 968 | 2,037 | 6,856 | 10,959 | 0 |

## Why the stall rule matters

The original evaluator stops after 500 frames without a new maximum x, except during transitions and bonuses. Marble Zone requires long sections of leftward travel and vertical climbing. With the old rule, **none of the three policies cleared a Marble start**. It stopped the new routes at frames 1,891, 1,009 and 928 respectively.

All three policies above used the same updated evaluator. In Marble Zone, entering a previously unvisited 64-by-64-pixel cell can reset the stall timer if Sonic is at least 128 pixels behind the furthest x or 128 pixels above or below the height at that frontier. Repeated visits do not reset the timer. This rule awards no distance or clears. Other zones keep the old behavior. The [raw measurements](marble-results.json) include both sets of Marble runs.

## Replay

Measured on Windows with Python 3.8.20, gym-retro 0.8.0 and the same local REV01 game as the prior benchmark (SHA-1 `1f1e480f768237eb0c0e725b622b0d791f47a7a9`). This differs from the standard integration hash. Supply your own game. Other versions and backends may play differently.

The controller uses timed button inputs found through offline emulator search. The continuous plan accounts for the different platform timing after act transitions. The policy checks the act and position every 180 frames and falls back to live steering on a large deviation, a lost life or the end of its plan. Evaluation starts once per run and uses one input per frame, with no mid-run state loads, RAM writes or model calls.

Run these commands from the repository root in a POSIX shell with the legacy environment active.

```sh
mkdir -p artifacts
git show 0b1ae802f2fadb8ff259cd1b485a9132e38dc6f0:policies/champion_policy.py > artifacts/original.py
git show d5d5a41d2a83a5f12a9dae640c3df341462ef033:policies/champion_policy.py > artifacts/previous.py
python benchmark_gameplay.py --backend legacy --policy artifacts/original.py --output artifacts/original.json
python benchmark_gameplay.py --backend legacy --policy artifacts/previous.py --output artifacts/previous.json
python benchmark_gameplay.py --backend legacy --output artifacts/champion.json
python benchmark_gameplay.py --backend legacy --states MarbleZone.Act1 --frames 26170 --output artifacts/zone.json
python benchmark_gameplay.py --backend legacy --x-only --states MarbleZone.Act1 MarbleZone.Act2 MarbleZone.Act3 --output artifacts/horizontal.json
```

For the historical rule, repeat the last command with each earlier `--policy` and a separate output path.
