# Green Hill gameplay benchmark (PR #24)

Starting in Green Hill Act 1, the new champion reached Marble Zone at frame 11,379 with no lives lost. The old champion lost a life in Green Hill Act 2. The first transition improved from 3,278 to 2,996 frames.

Across the suite, total act transitions increased by 700%. The starting-act peak x increased on 16 starts and tied on the other. The biggest gains were in Green Hill Acts 2 and 3, Spring Yard Act 1 and Star Light Act 1. The run from each of those starts reached over 11 times its old peak x.

The test runs each of the 17 installed Sonic starts independently. A clear requires a change to the next act in game order. A run can clear several acts, and the same act can be cleared again from a different start. The results describe these specific starting states, which were also used to find the routes.

| Outcome | Previous champion | New champion |
|---|---:|---:|
| Act transitions across 17 runs | 1 | 8 |
| Starts that reached the next act | 1 | 5 |
| Lives lost | 8 | 0 |
| Sum of peak x in the starting acts | 26,237 | 87,362 |
| Sum of peak x across all acts played | 31,166 | 133,614 |
| Sum of peak ring counts in the starting acts | 80 | 299 |

## Results by start

Peak x is the highest horizontal coordinate reached in the starting act. It includes the starting coordinate. Transition frames count from reset and include the end-of-act tally. A dash means the game never advanced.

| Starting act | Old peak x | New peak x | Old transition frames | New transition frames | Old lives lost | New lives lost |
|---|---:|---:|---:|---:|---:|---:|
| GreenHillZone.Act1 | 9,767 | 9,767 | 3278 | 2996, 6080, 11379 | 1 | 0 |
| GreenHillZone.Act2 | 203 | 8,231 | - | 2798, 8706 | 0 | 0 |
| GreenHillZone.Act3 | 269 | 11,304 | - | 5115 | 0 | 0 |
| MarbleZone.Act1 | 853 | 4,085 | - | - | 0 | 0 |
| MarbleZone.Act2 | 821 | 1,653 | - | - | 1 | 0 |
| MarbleZone.Act3 | 968 | 2,037 | - | - | 1 | 0 |
| SpringYardZone.Act1 | 238 | 6,901 | - | - | 1 | 0 |
| SpringYardZone.Act2 | 1,637 | 10,792 | - | 5203 | 0 | 0 |
| SpringYardZone.Act3 | 2,037 | 3,573 | - | - | 0 | 0 |
| LabyrinthZone.Act1 | 1,397 | 3,669 | - | - | 0 | 0 |
| LabyrinthZone.Act2 | 698 | 1,525 | - | - | 1 | 0 |
| LabyrinthZone.Act3 | 474 | 2,197 | - | - | 1 | 0 |
| StarLightZone.Act1 | 501 | 6,117 | - | - | 0 | 0 |
| StarLightZone.Act2 | 3,701 | 8,487 | - | 3861 | 1 | 0 |
| StarLightZone.Act3 | 423 | 2,805 | - | - | 1 | 0 |
| ScrapBrainZone.Act1 | 1,109 | 2,278 | - | - | 0 | 0 |
| ScrapBrainZone.Act2 | 1,141 | 1,941 | - | - | 0 | 0 |

## How the controller works

An offline search tried controller inputs in the emulator, retaining routes that gained ground and exploring different heights and approach speeds at obstacles. The champion stores button durations and sparse position checks. For example, R12 holds right for 12 frames and J20 holds right and B for 20. The first frame is common to every plan because the legacy backend supplies the first reliable position after stepping.

During an episode the policy receives the usual game observations. It checks the route on frame 1 and every 180 frames. An unexpected act at a checkpoint, a position error above 48 pixels horizontally or 64 vertically, a lost life or the end of the plan switches it to live steering. That controller uses velocity, jump releases and a short backward run to get another approach. There is no emulator access or state restoration in the policy.

## Reproduction

Measured on Windows with Python 3.8.20, gym-retro 0.8.0 and a local REV01 variant (SHA-1 `1f1e480f768237eb0c0e725b622b0d791f47a7a9`). Its hash differs from the standard gym-retro integration. Other revisions, backends and starting positions may put Sonic off the recorded routes. The repository includes no ROM.

Use the same installed game and backend for both commands. On a POSIX shell with the legacy environment active, run the following from the repository root.

```sh
mkdir -p artifacts
git show d5d5a41d2a83a5f12a9dae640c3df341462ef033:policies/champion_policy.py > artifacts/green-hill.py
git show 0b1ae802f2fadb8ff259cd1b485a9132e38dc6f0:policies/champion_policy.py > artifacts/before.py
python benchmark_gameplay.py --backend legacy --x-only --policy artifacts/before.py --output before.json
python benchmark_gameplay.py --backend legacy --x-only --policy artifacts/green-hill.py --output after.json
```

Both policies used the same evaluator, one input per frame, a 12,000-frame limit, the existing 500-frame stall threshold and no model calls. Each run starts fresh. The benchmark counts ordered transitions from observed zone and act IDs, ignoring the empty reset state. Training fitness can credit the initial appearance of a later act on the legacy backend, so it is excluded from the comparison.

The separate Green Hill Act 2 and Act 3 plans were refined after the full sweep, then replayed in the same evaluator. The other 15 plans stayed unchanged. Frames measure game time. No wall-clock throughput comparison is implied.

The baseline repeated identically across all starts. The three new Green Hill runs also repeated identically. See the raw [before](gameplay-before.json) and [after](gameplay-after.json) records for each run, including its last act and termination reason.
