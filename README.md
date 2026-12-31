# Sonic LLM Mutator

An AI model writes a Python program that plays Sonic the Hedgehog, watches it fail, and rewrites it. Over many generations the program gets further. The finished player is plain Python and needs no AI model to run.

[![Video: an evolved policy playing Sonic the Hedgehog](https://img.youtube.com/vi/5gRK_w-sXaI/0.jpg)](https://www.youtube.com/watch?v=5gRK_w-sXaI)

*Run 227: an evolved policy playing Sonic after 227 generations of automated mutation. [Watch the video](https://www.youtube.com/watch?v=5gRK_w-sXaI).*

> [!WARNING]
> This project runs Python code written by an AI model on your machine. The safeguards are layered defenses, not a complete sandbox. Run it only in an isolated environment, such as the Docker setup below, and review generated code before you reuse it anywhere else. Read [Security](#security) first.

**You need:**

- Your own Sonic the Hedgehog (Genesis) ROM. None is included.
- Linux, WSL or Docker with Python 3.10–3.12. Native Windows works only with an older setup.
- For AI mutations, a code model and a vision model. You can also [search for recovery moves without a model](#search-without-a-model).
- `ffmpeg`, if you want the dashboard to show videos of the runs.

## Setup

### Linux / WSL / Docker (recommended: Python 3.10-3.12 + stable-retro)

```bash
git clone https://github.com/eric-rolph/sonic-llm-mutator.git
cd sonic-llm-mutator
python -m venv venv && . venv/bin/activate
pip install -r requirements-linux.txt
python -m stable_retro.import /path/to/your/roms
```

See how the included champion does on Act 1. This needs the ROM but no AI model:

```bash
python benchmark_policies.py --states GreenHillZone.Act1 --policies policies/champion_policy.py
```

It prints one table row with the fitness, the furthest point reached and the reason the run ended.

To train in Docker instead, build the image and run it with a small writable area:

```bash
docker build -t sonic-llm-mutator .
docker run --rm --cap-drop=ALL --read-only --tmpfs /tmp \
    -v "$PWD/artifacts:/app/artifacts" -v "$PWD/policies:/app/policies" \
    -v /path/to/roms:/roms:ro --env-file .env \
    --add-host host.docker.internal:host-gateway sonic-llm-mutator \
    sh -c "python -m stable_retro.import /roms && python main.py"
```

The container reaches a model server on your own machine at `http://host.docker.internal:1234/v1` (LM Studio's port). The [Dockerfile](Dockerfile) header explains the flags.

### Windows (legacy: Python 3.8 + gym-retro)

`gym-retro` does not publish Windows wheels past Python 3.8 (EOL), so native Windows stays on the pinned legacy setup. Prefer WSL above for new installations.

1. Install dependencies:
   ```powershell
   uv venv --python 3.8 venv38
   .\venv38\Scripts\Activate.ps1
   uv pip install -r requirements.txt              # core training loop
   uv pip install -r requirements-dashboard.txt    # optional: Streamlit dashboard
   uv pip install -r requirements-dev.txt          # optional: tests + ruff
   ```
2. Import the Sonic the Hedgehog ROM:
   ```powershell
   python -m retro.import /path/to/your/roms
   ```

### Measure gameplay across all 17 starts

Run the champion with one controller decision per frame. Each episode gets up to 12,000 frames with the normal stall cutoff. No model server is needed.

```bash
python benchmark_gameplay.py --output gameplay.json
```

The champion cleared all three Marble Zone acts in one run on the tested REV01 game. To replay that route with the legacy backend, allow enough time for the boss fight and capsule release.

```bash
python benchmark_gameplay.py --backend legacy --states MarbleZone.Act1 --frames 26170 --output marble.json
```

Use `--policy path/to/policy.py` to test another player. The default stall detector allows backtracking into new areas of Marble Zone. Use `--x-only` to reproduce the earlier horizontal cutoff. See the [Marble Zone benchmark](docs/marble.md) for the comparison, ROM revision and route limitations, and the [Green Hill benchmark](docs/gameplay.md) for the earlier results.

### Search without a model

After installing the emulator and importing your ROM, try a short search with the included policy. This writes to the same working policy, champion, population and history as normal training. Use a separate checkout if you want an independent experiment.

```bash
python main.py --model-free --generations 5 --frames 12000 --candidates 4 --no-video
```

On the Windows setup, run `.\run_pipeline.ps1 -ModelFree -Generations 5 -Candidates 4 -NoVideo`.

- The loop measures where progress stopped. It first tries moves that worked in emulator replays and a recovery move for repeated stalls. It then varies where the policy starts a jump, roll or run and how long it holds the buttons.
- Each candidate changes one small section of the route. The loop tests it from the start and retests potential winners. It remembers tested policies for that frame budget across restarts and stops early when it runs out of moves.
- No model configuration, network inference, vision polling or model-generated repairs are needed. The policy receives `UNKNOWN` for vision context. The emulator and normal Python dependencies are still required. Leave out `--model-free` to continue with AI mutations.
- `--no-video` skips movie recording and rendering in either mode. Failure screenshots and diagnosis snapshots still work.

### Configure model endpoints

The loop uses two models, each behind any OpenAI-compatible `/v1` address. The `MICRO` model rewrites code. The `MACRO` model also looks at pictures of the failure.

Copy [.env.example](.env.example) to `.env` and fill in your values. `run_pipeline.ps1` loads `.env` automatically. On Linux run `set -a; . ./.env; set +a`. You can also set the variables directly (PowerShell example):

```powershell
# Cloud Vision Provider (OpenRouter, Gemini, Anthropic, OpenAI, Kimi)
$env:MACRO_API_KEY="your_api_key_here"
$env:MACRO_BASE_URL="https://openrouter.ai/api/v1" # Or https://generativelanguage.googleapis.com/v1beta/openai/ for Gemini
$env:MACRO_MODEL="anthropic/claude-sonnet-4-6"     # Or gemini-2.5-pro, gpt-4o, etc.

# Local Code Provider (LM Studio, Ollama, llama.cpp, vLLM, Apple MLX)
$env:MICRO_BASE_URL="http://localhost:11434/v1"    # Ollama default. Use 1234 for LM Studio.
$env:MICRO_MODEL="qwen2.5-coder"                   # Your locally loaded model
```

**Fully local (no cloud key):** Point the macro tier at the same local server if your model supports vision (e.g., Gemma or Qwen-VL in LM Studio), and disable proactive vision polling so it does not contend with code mutations on the shared endpoint (death-frame analysis still runs on failures):

```powershell
$env:MACRO_API_KEY="lm-studio"; $env:MACRO_BASE_URL="http://localhost:1234/v1"; $env:MACRO_MODEL="your-vision-model"
$env:SONIC_PROACTIVE_VISION="0"   # skip proactive polling on a shared local endpoint
```

### Run

Start with a few generations. With a cloud vision model, each one can make paid calls:

```bash
python main.py --generations 15 --frames 12000
```

`--generations` adds that many to where the last run stopped. Without it, `python main.py` carries on to generation 500. `--candidates` sets how many players are tried in each generation (default 2). On Windows, `.\run_pipeline.ps1 -Generations 15 -Frames 12000` does the same and loads `.env` for you.

Watch the progress in a second terminal:

```bash
pip install -r requirements-dashboard.txt
streamlit run dashboard.py
```

![The dashboard: videos of the champion and the latest attempt, a fitness graph over 240 generations and the change in the generated code](docs/dashboard.png)

### How recovery search works

When the policy gets stuck or loses a life, the emulator saves moments from the approach. The search replays up to 16 standard moves from each of four saved positions. If these moves fall short, it tries up to 12 timing variations across the two most promising jumps. It moves the button press 1, 3 or 8 frames earlier or later. An input must get past the previous limit and survive another 90 frames before it qualifies for a full run.

The dashboard shows the standard attempts, timing variations, verified escapes and replay errors for each new generation. Cached results are labeled. In model-assisted runs, if a replay succeeds but the resulting policy still fails to improve after three more generations at that obstacle, the vision model can investigate alternatives. This may make a paid request. Model-free runs never take that step.

Each experiment runs inside the emulator worker. On the 16 standard inputs with screenshots disabled, the test fixture required 16 worker requests, down from 10,023. Both runs produced identical escape records. This measures communication overhead only. Run the regression check without a ROM using `python -m unittest tests.test_replay_search`.

### How a candidate wins

A candidate has to beat the working policy twice. The loop retests candidates in descending order of first score and ranks them by the lower of their two scores. It skips a retest once the first score cannot beat the confirmed leader. For example, with a threshold of 80, a policy scoring 110 then 85 loses to one scoring 100 then 95. A third policy scoring 90 needs no retest.

The dashboard shows both scores, skipped duplicates, failed retests and the decision for each slot. The frontier follows the working policy. The latest attempt can differ from it. A missing emulator now stops the run before any model requests.

New entries in `artifacts/history.json` record `promoted` and a `selection` object. Only promotions can set records or raise the threshold after restart. The threshold uses the current baseline and promotions with a matching frame budget. Older entries without an explicit decision keep their historical ranking unless they record a policy error. Unknown frame budgets remain eligible for compatibility.

## How it works

An evaluation loop tests candidate policies against `stable-retro` or legacy `gym-retro`, scores progress across acts, and feeds failure traces and screenshots into the next mutation.

1. **Emulator Wrapper (`emulator/sonic_env.py`)**: Wraps `stable-retro` (or legacy `gym-retro`) and exposes Sonic's RAM state (velocity, coordinates, zone/act, rings) as a plain dict.
2. **LLM Mutator (`llm/`)**: Rewrites the control policy from failure context (trace, screenshot, semantic memory). Routes visual failures to a vision model (such as OpenRouter or Gemini) and pure code faults to a local LLM (such as Ollama or LM Studio).
3. **Orchestrator (`core/` and `main.py`)**: Runs candidate policies, computes speedrun fitness (penalizing stagnation), and manages promotion and population archives.
4. **Policies (`policies/`)**: Generated Python scripts that choose button presses each frame. `policies/champion_policy.py` and its extracted skill library (`policies/skills.py`) are committed so a fresh clone can inspect and benchmark the current best policy.
5. **Web Dashboard (`dashboard.py`)**: Streamlit app tracking fitness over generations and playing `.mp4` recordings of the champion and latest candidate runs.
6. **Agentic Failure Diagnosis (`core/diagnosis.py`)**: On visual failures, gives the vision model tools to rewind emulator savestates before the failure, inspect RAM state, and test counterfactual inputs (`RIGHT,B` from 2 seconds earlier). Verified escapes compile directly into the policy. See [Verified escapes](#verified-escapes-sweep-first-vision-second).
7. **MCP Debugging Sidecar (`emulator/mcp_server.py`)**: FastMCP server for interactive emulator control from an MCP client (`reset_game`, `get_game_state`, `get_screenshot`, `step_frames`) plus the failure-window tools used during diagnosis (`list_failure_window`, `view_failure_frame`, `try_failure_actions`). Install it with `pip install "mcp[cli]>=1.0"`; training does not need it.

## Two-tier LLM routing

`llm/mutator.py` routes mutation requests based on how the previous run failed, using the standard OpenAI Python SDK against any `/v1`-compatible endpoint:

- **Local LLMs (micro-mutations)**: Pure code faults (timeouts/infinite loops or failures with no screenshot) go to a local LLM with the coordinate trace to fix the code without visual context.
  - Works with **LM Studio, Ollama, llama.cpp, vLLM, SGLang, and Apple MLX** (any `/v1` server).
- **Vision LLMs (macro-mutations)**: Visual failures (Sonic stuck against level geometry or killed by a hazard) capture the failure frame and send it to a vision model to inspect the obstacle and rewrite the policy. This can be a cloud model or a local VLM (for example, Gemma or Qwen-VL in LM Studio).
  - Works with **Google Gemini, Anthropic Claude, OpenAI, Kimi (Moonshot), OpenRouter, or local vision models**.

> Earlier 30-generation runs treated "stuck" as a blind code bug and routed it to the code model. Without vision, the policy plateaued on Act 2 geometry it could not see. Routing stuck failures to the vision tier broke that plateau.

## Verified escapes: sweep first, vision second

A single death frame shows *where* Sonic failed, not *what input sequence clears the obstacle*. The pipeline verifies escapes experimentally before modifying the policy:

1. **Capture**: During evaluation, full emulator savestates are recorded every 60 frames into a ring buffer (~10 s of history, `core/diagnosis.py`). Savestates captured while the act's `max_x` is still rising are **pinned as frontier snapshots**, exempt from eviction. When Sonic dies at the frontier and respawns at a checkpoint, the pre-death savestates remain available. When a run becomes the working frontier, its window is saved to `artifacts/diagnosis/window/`.
2. **Mechanical escape sweep (`core/escape_sweep.py`)**: Before calling any model, the runner replays canonical Sonic moves (jumps, high-jump holds, rolls, and run-up jumps across several runway lengths) from every pinned savestate. Each attempt takes milliseconds of emulator time, so ~40 trials cost a few seconds and zero API calls. Disable with `SONIC_ESCAPE_SWEEP=0`.
3. **Agentic vision diagnosis (fallback)**: Only if the sweep fails does the vision model get an interactive tool-calling session over the same window, informed of the moves that already failed:
   - `view_frame(frames_before_failure)`: Rewind a separate non-recording emulator to a captured snapshot; returns authoritative RAM state and a screenshot.
   - `try_actions(frames_before_failure, actions, hold_frames)` / `try_action_sequence(...)`: Execute a counterfactual input and report movement, ring/life changes, and whether it passed the frontier.
   - `finish_diagnosis(report)`: Submit findings (capped at 10 tool calls before forcing a final report).
4. **Strict verification**: An escape only counts if it beats the run's frontier `x` **and Sonic survives** through a post-input settle window with no life loss. A jump that crosses the frontier while falling into a pit is rejected.
5. **Deterministic compilation**: Verified escapes compile directly into a guard prepended to the working policy (`core/frontier.py`), rather than asking the LLM to transcribe its own finding. Forward run-ups compile **position-gated** (hold the run-up until the measured launch `x`, then time-replay the jump), which replays more reliably than band-anchored timing on tight jumps.

One sweep or diagnosis is cached until the frontier moves, so most stagnant generations incur no repeat cost. If the run stays stuck there for three more generations, it tries again. `SONIC_AGENTIC_DIAGNOSIS=0` turns off both the sweep and the diagnosis. If the endpoint lacks tool calling, savestates are unavailable, or no vision key is set, the pipeline falls back to one-shot failure montage prompts.

The persisted window is also exposed through `emulator/mcp_server.py` (`list_failure_window`, `view_failure_frame`, `try_failure_actions`) so you can replay the exact failure interactively.

## How this differs from other LLM game agents

LLM game agents generally take one of two approaches:

- **LLM-in-the-loop**: A vision-language model sees the screen and picks an action every turn or frame, acting as the runtime policy. Examples include [GamingAgent](https://github.com/lmgame-org/GamingAgent), [lmgame-Bench](https://arxiv.org/abs/2505.15146), and [Orak](https://arxiv.org/abs/2506.03610). Play is bound by API latency and charges per decision.
- **LLM-as-code-evolver**: The LLM evolves a standalone program offline, and the resulting code runs at native speed. This follows [Evolution through Large Models (ELM)](https://arxiv.org/abs/2206.08896), [FunSearch](https://www.nature.com/articles/s41586-023-06924-6), and [Learning Game-Playing Agents with Generative Code Optimization](https://arxiv.org/abs/2508.19506).

This repo uses the **code-evolver** approach and combines four pieces in one loop:

1. **Real-time 60 fps platformer**: The evolved `get_action(state)` runs on a momentum-driven Genesis platformer via `stable-retro`/`gym-retro`, rather than turn-based games or static math problems.
2. **Failure-conditioned two-tier routing**: Vision models diagnose visual failure points instead of running per-frame perception, while local code models handle code faults.
3. **Mostly local training**: Most mutations run on a local model. The vision model is called for visual failures and, unless `SONIC_PROACTIVE_VISION=0`, about once every 300 frames to name the hazard ahead. Labels are cached by location, so a known spot costs no call.
4. **Combined search mechanisms**: Pairs a [Voyager](https://arxiv.org/abs/2305.16291)-style skill library, FunSearch-style crossover over a diversity-preserving population archive, and VLM failure diagnosis with continuous multi-act evaluation.

At runtime, the evolved policy is deterministic, readable Python with zero API cost per frame.

### Efficiency: evolved policy vs. in-loop VLM (measured)

Measured on `policies/champion_policy.py` clearing Green Hill Zone Act 1 (legacy `gym-retro` backend) compared against a projected in-loop VLM agent over the same frames:

| Scenario | API calls / run | $ / run | Wall-clock / run | Frames / $ |
|---|---|---|---|---|
| **Evolved policy (runtime)** | **0** | **$0** | **~1 s** | **∞** |
| In-loop VLM (1 call / 12 frames) | 274 | $0.82 | ~7 min | ~4,000 |
| In-loop VLM (1 call / 4 frames) | 822 | $2.47 | ~20 min | ~1,300 |

The evolved `get_action` clears Act 1 in ~3,300 frames (~1 s headless; ~55 s at real-time 60 fps) with zero API calls. An in-loop agent pays per decision on every run: at 1 decision per 12 frames with $0.003/call and 1.5 s latency, that works out to ~$0.82 and ~7 minutes per Act 1 run.

Because most mutations run on a local LLM, up-front evolution cost is near $0. Reproduce or adjust assumptions using the cost model in [`core/efficiency.py`](core/efficiency.py) (no paid API is called):

```bash
python efficiency_report.py --measure                          # measure the evolved side live
python efficiency_report.py --usd-per-call 0.005 --latency 2.0 # project in-loop at your prices
```

Trade-off: an in-loop VLM needs no training and generalizes zero-shot to new games. Evolving code trades up-front, game-specific search for a fast, deterministic, inspectable runtime. `--usd-per-call`, `--latency`, and `--frames-per-decision` are all configurable.

## Pipeline safeguards

1. **Policy preflight validation**: Before importing generated Python, an AST validator checks syntax, requires a top-level `get_action(state)`, restricts imports to `policies.skills`, rejects executable top-level statements, and blocks filesystem/code-execution builtins. Invalid candidates score `0.0`.
2. **Bounded validator repair**: A candidate failing preflight is archived with its validator error and sent to the local code model for one repair pass. The repaired code is validated once and never recurses or calls the vision tier.
3. **Runaway-policy timeout**: Each policy runs in its own child process (`core/policy_runner.py`) with a memory cap and a hard wall-clock timeout on every `get_action` call, so infinite loops fail cleanly instead of hanging.
4. **Video buffer flushing**: Closes each movie before ranking and renders the episode that supplied the selected score. Backends without explicit recording controls use a reset to flush the movie.
5. **Prompt cache breaking**: Seeds mutator prompts with a randomized token to prevent local LLMs from looping on cached prompt prefixes.

## Security

This pipeline executes model-generated code and reads model-influenced artifacts. Three inputs are untrusted:

1. Generated policy code (`get_action`), run under a restricted-builtins namespace in a memory-capped, timeout-bounded child process.
2. Generated skills code (`policies/skills.py`), run under the same restricted namespace.
3. Artifact files (diagnosis savestate windows in `artifacts/diagnosis/`, vision cache, semantic bank).

AST preflight, restricted builtins, path containment, and runtime timeouts are layered defenses, not a complete sandbox. Run only in an isolated environment, treat untrusted `policies/` or `artifacts/` as executable input, and review generated code before reusing it elsewhere.

**Containerized runs:** The [Dockerfile](Dockerfile) builds a non-root image. Harden runs with `--read-only --tmpfs /tmp`, `--cap-drop=ALL`, and `--network=none` (drop `--network=none` only if your model endpoint is remote). Mount only `artifacts/` and `policies/` writable; mount everything else read-only.

## Speedrun-first, continuous play-through

Training starts in Green Hill Zone Act 1 and continues across act transitions (`zone`/`act` read from emulator RAM). Fitness prioritizes, in order: **acts cleared**, total distance, and speed (fewer frames), with rings and score as small tie-breakers plus an act-completion bonus. Per-act progress resets on each act transition so the `x` coordinate resetting to ~0 does not trigger stuck detection.

Policies receive `state['zone']` and `state['act']` so they can branch per level (for example, Labyrinth Zone's water sections). The frame budget (`max_frames`) spans multiple acts, while weak candidates exit early via stuck detection.

Mutation prompts include compact frame traces (position, velocity, zone/act, rings, vision context, action taken) and a recent-frame montage on fatal visual failures.

Every evaluated candidate is stored in a deduplicated population archive under `artifacts/population/`, retaining best observed fitness, failure context, and obstacle specialists. Crossover parents are chosen with a P-UCB-style score balancing fitness and exploration, seeded with the evaluated working champion before generation 1. Stagnation resets exploration state without discarding the champion, while the smaller legacy policy pool acts as a fallback until the archive fills.

When traces show the working policy repeatedly stalling at one `zone`/`act`/`x` frontier, one candidate slot receives a deterministic narrow recovery guard while the remaining slot stays open for LLM mutation or crossover, preventing full-policy rewrites from regressing earlier acts.

## Emulator backends

Both `stable-retro` and legacy `gym-retro` are supported. The default backend (`auto`) imports `stable_retro` first and falls back to `retro`. Force one with `SONIC_RETRO_BACKEND` or `--backend`, using `stable`, `legacy` or `auto`:

```powershell
$env:SONIC_RETRO_BACKEND="legacy"  # or "stable" / "auto"
```

Native Windows Python 3.8 keeps `gym-retro` as the fallback because `stable-retro` 1.0.0 has no Windows wheel for that environment. Test `--backend stable` in WSL/Linux before switching training runs to `stable-retro`.

## Benchmark policies

These examples use the Windows setup. On Linux, use `python` in place of `.\venv38\Scripts\python.exe`.

```powershell
# Quick emulator smoke test
.\venv38\Scripts\python.exe benchmark_policies.py --backend legacy --max-frames 900 --states GreenHillZone.Act1 --policies policies/champion_policy.py

# Several acts
.\venv38\Scripts\python.exe benchmark_policies.py --max-frames 5000

# Hold each action for 3 frames
.\venv38\Scripts\python.exe benchmark_policies.py --max-frames 5000 --action-repeat 3
```

By default it tests five acts. Add `--json` for raw results.

## Development

Unit tests stub the emulator, so they run without `gym-retro` or `stable-retro` installed:

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests
ruff check .
```

CI runs lint and unit tests on Python 3.8, 3.11, and 3.12, plus a real `stable-retro` smoke test against the bundled homebrew Airstriker ROM (`.github/workflows/evaluate_policy.yml`).

## License

[MIT](LICENSE)
