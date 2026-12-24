# Engineering studies

Use Roverluna to compare choices under explicit simulation assumptions. The contact model,
sensor errors and energy estimates still need validation against a particular vehicle and test surface.
The study uses the same navigation weights across variants. A geometry change can put the controller
outside its training distribution.

## Start with a controlled comparison

From the checkout after `uv sync`, run the following. Use `uv run roverluna` if the virtual environment is inactive.

```bash
roverluna study examples/smoke.json --out runs/radio-check --sensors
roverluna study runs/radio-check/results.json --design Baseline --trial 1
roverluna study examples/relay.json
```

Each command writes a new folder. An explicit output directory must be empty.
Trials run sequentially on CUDA when available, otherwise CPU. CPU cave studies can take much
longer than the simulated duration. The comparison and results manifest are updated after every
complete set of paired runs. Each trial also produces a standalone HTML replay.

In the smoke test the radio is the only design difference. Observed coverage should agree and
the disabled radio should deliver zero. This checks the accounting. One trial says little about
reliability. In a two-seed CUDA run of [the short cave example](examples/relay.json), both designs
missed the 5% recovered cave target on both maps. The shared design recovered 8.97% and 10.87%
overall. The resilient design recovered 7.43% and 7.16% and brought both surviving scouts home
in both trials. A 90-second budget includes driving out and unloading. Inspect the timelines
before attributing those results to radio hardware.

## Headless experiments for agents and CI

The CLI and local MCP server use the same study validator, simulator and saved results.
For a first run, use the two-design radio check in a fresh output directory.

```bash
roverluna schema --json
roverluna validate examples/smoke.json --max-runs 2 --json
roverluna study examples/smoke.json --out runs/radio-agent --headless --json
roverluna history --query radio --json
roverluna results --experiment radio-agent --json
roverluna events --experiment radio-agent --type Offline --json
roverluna compare radio-agent radio-agent --right-design "Radio off" --json
```

Use `-` for a study or batch supplied on stdin. With `--json`, stdout contains one
`roverluna.agent.v1` object. Progress and simulator diagnostics go to stderr.
`--headless` skips the HTML index and frame storage while preserving metrics, events,
trace hashes and the `roverluna.results.v1` manifest. Omit it for human-readable replays,
or add `--sensors` to either mode for compressed readings and commands.

A completed study returns `experiment_id`, `completed_runs`, `expected_runs`, `all_passed`,
`comparison`, `leaders`, requirements, provenance and artifact paths. **Check the mission
outcomes before reporting success.** The radio-off control should miss its recovery target.

| Exit | Meaning with `--json` |
| --- | --- |
| 0 | Operation completed. Check `all_passed` for mission outcomes. |
| 1 | Execution or file error. Read `error.message`. |
| 2 | Invalid request, including exceeded preflight budgets. |
| 3 | `--fail-on-miss` was set and one or more missions failed. The study response is intact. |
| 124 | The worker reached its wall-time limit. Check `error.experiment_ids` for saved results. |

### Batches and budgets

[examples/batch.json](examples/batch.json) contains two studies with a shared seed.
The first expands one base design over two radio settings. The second tests a shorter
lidar range. Each study gets its own folder. The response lists `experiments` in input
order and provides a shared `batch_id` for history searches.

```bash
roverluna validate examples/batch.json --max-trials 2 --max-runs 3 --max-sim-seconds 120 --json
roverluna study examples/batch.json --headless --max-runs 3 --max-sim-seconds 120 --timeout 300 --json
```

A study can use `"sweep": {"roverlings": [3, 4], "strategy": ["shared", "resilient"]}`
to generate four paired variants. The first combination is the baseline. Supply at most
one base design. Each axis overrides its corresponding design field. Expanded names
must be unique and fit in 80 characters. The limit is 256 combinations per sweep.
Reruns use the expanded designs recorded in the manifest.

Preflight checks all inputs, applies `--trial` and `--design` to each study and sums the
cost before starting any simulation. One trial set is one sampled case in one study.
Each selected design adds one run and the full mission duration to `sim_seconds`.
These counts do not predict hardware cost. A planned fleet may take longer than a single
carrier. CLI limits are optional. `--timeout` covers worker startup, simulation and writes
across the batch, excluding parent preflight. Validation checks configuration and
reconstructs exported sites, which may fetch LOLA terrain. It does not test the policy,
device or feasibility of future generated worlds.

### Inspect and compare

- `--root` sets the experiment parent (default `runs`). Use the folder name as the ID.
  For a single custom `--out`, query with its parent as `--root`. History searches immediate
  children by ID, batch, design or terrain, newest update first. It skips invalid manifests
  and symlinks. Older manifests without status return `unknown`.
- Each finished set of designs atomically replaces `results.json`. During an interrupted
  study, `partial` covers only the sets saved so far. No manifest exists before the first
  complete set. A timed-out batch can leave completed studies and unstarted IDs.
- `results` returns the study-wide summary and a `runs` page. Filter the page by
  `--trial` and `--design`. Use `--offset` and `--limit` (1–500) with results, events or
  history, following `next_offset` until it is null.
- `events` accepts those trial filters plus `--robot` and `--type`. Event labels match
  case-insensitively. `Offline` includes a scout that starts disconnected.
  `loss_of_contact` requires a previously connected scout in the same mission.
- `compare LEFT RIGHT` uses each first recorded design unless `--left-design` or
  `--right-design` selects one. It pairs the shared seeds only and rejects differing
  recorded conditions, failure injections or pass criteria. Check `pairs` against
  `available` on each side, and check `same_provenance` before attributing a difference
  to a design. Software or weights may also have changed.

Report sample counts, the 95% Wilson intervals for each pass rate, and the paired changes
in percentage points. `median_paired_gain_pp` measures recovered coverage.
`success_change_pp` measures the pass-rate change. Positive values favor the alternative.
`mcnemar_exact_p` is a two-sided exact test of the discordant pass outcomes, with 1 when
there are none. These tests assume independent pairs and have no multiple-testing correction.
Treat sweeps as exploratory and verify promising designs on fresh seeds. Include simulation
limitations and link the manifest when handing results to another agent or a human.

### Local MCP server

Run `uv sync --extra agent` in the checkout. Configure a stdio client with absolute paths,
replacing `/path/to/roverluna` throughout.

```json
{
  "mcpServers": {
    "roverluna": {
      "command": "/path/to/roverluna/.venv/bin/python",
      "args": ["-m", "roverluna.mcp_server", "--root", "/path/to/roverluna/runs"]
    }
  }
}
```

Call `schema` for the JSON Schema, example and active budgets. Pass an inline object such as
`{"data":{"schema":"roverluna.study.v1","size":32,"seconds":40,"seed":5}}` to `validate`
and then `study`. Use `history`, `results`, `events` and `compare` to review the results.
For events, the MCP filter is `event_type`. Configure the client's request timeout to
accommodate the simulation. The tools return structured content and JSON text.

The server permits one active headless simulation batch at a time. It defaults to 100
trial sets, 100 runs, 36,000 simulated seconds and 1,800 wall seconds per request.
Use the corresponding CLI limit flags at server startup to change the caps. There is a
256 KiB input limit for study requests. The server operator chooses `--root` and `--policy`.
Tools accept no arbitrary file paths, shell commands, training jobs or hardware controls.
Use a dedicated root to limit which saved results a client can read.

## Plan a site

Run `roverluna plan --serve` and open the printed loopback URL. Expand **Physics study**, set
the recovery and battery targets and trial count, and choose a coordination method. **Shared vs
resilient** runs both on each draw. **Evaluate deployment** runs one study at a time in the
local process. Follow progress in the terminal. The result link opens the comparison and replays.
Ctrl+C ends the local server. The pages are also saved under `runs/planner-*/study/`.

The offline alternative is **Export JSON**, then `roverluna study path/to/plan.json`.
**Import plan or results** on the same terrain restores the layout and accepts `results.json`.
Imported advanced settings are retained until you explicitly replace them with the form.
The preview remains a fast grid model. Its estimated area and paths do not enter the physics score.

All planned carriers face +X and unload at their placements. Each runs a separate physics scene
on the same world. Other parked carriers are obstacles on the navigation map. Scouts on
different teams do not physically collide or sense one another. Radio connectivity spans teams
and recovered ground is counted once even if two carriers receive it. For a one-carrier video
or inspection, use `roverluna mission --plan plan.json --carrier 1 --report mission.json`.
That command uses its own driver flags and ignores the study section.

## Specify a study

Copy [examples/cave.json](examples/cave.json) and edit the JSON. A generated study uses
`"schema": "roverluna.study.v1"`. Alternatively supply an exported planner file directly
and edit its `study` object. The planner fixes terrain, layout and duration.

| Input | Meaning |
| --- | --- |
| `trials`, `seed` | Trial numbers start at 1. Trial i uses seed + i − 1. |
| `terrain`, `size`, `seconds` | Generated maps use surface, cave, lola or lola-cave. Width is 32–128 m in 16 m steps, at least 48 m for caves. Duration is whole seconds. |
| `difficulty`, `charge`, `sun_elevation` | A number or an independent uniform [minimum, maximum] draw per trial. Charge is a fraction, elevation is in degrees. Difficulty applies only to generated maps. |
| `soil_spread` | Fractional uniform perturbation of soil parameters, 0–0.9. Friction angle varies by 0.35 times this spread. |
| `failure` | Optional object with 1-based `carrier` and `scout` and integer `at_s`. Disables commands, sensing, upload and relay duty for that scout. Its body stays in the scene. |
| `requirements` | Pass criteria below. |
| `designs` | Array of uniquely named variants. First is the comparison baseline. |

Each pair uses the same terrain, initial positions, sampled conditions, support software and
random seeds. Changing team size changes the shape of the sensor noise draws. On an exported
plan only the uncertain conditions and simulation noise vary. Generated cases sample new terrain
and select a feasible start. Cave generation retries sites without a usable entrance, so the
study is conditional on site feasibility.

### Designs

All fields are optional. Each design applies to every scout in that variant and leaves the
carrier unchanged. The accepted fields and limits are in [design.py](src/roverluna/design.py).

| Settings | Defaults and units |
| --- | --- |
| `roverlings` | 1–4 per carrier. Omit to preserve planned counts or use four on a generated site. |
| `battery_wh`, `hotel_w`, `panel_area` | 80 Wh, 6 W base draw, 0.12 m² of cells |
| `wheel_radius`, `wheel_width`, `payload_kg` | 0.10 m, 0.08 m, 0 kg added to the chassis box |
| `max_torque`, `max_speed` | 2.5 Nm per wheel, 0.5 m/s |
| `radio_m`, `lidar_m` | 60 m free-space range, 12 m lidar cutoff. Zero radio range isolates scouts. Mapping still ignores rays beyond 7 m. |
| `noise`, `drift` | 1× sensor noise multiplier and 0.015 odometry scale standard deviation before that multiplier. Yaw drift has a separate fixed model. |
| `strategy`, `outage_s`, `recall_s` | shared, 20 seconds before courier duty, no fixed recall |

**Independent** scouts upload through the radio network but do not merge navigation maps
or split targets. **Shared** scouts exchange maps and spread their frontier targets among
connected peers. **Resilient** also biases assignments toward distinct angular sectors
within each team, recalculating on loss or return. It holds a directly connected scout
when it is the only direct neighbour bridging another scout to its own carrier. A disconnected
scout heads home after `outage_s` and resumes work on reconnection. The deadline rule
reserves 1.3 times straight-line distance at up to 0.2 m/s plus three seconds. That estimate
can understate a winding cave route. The resilient strategy always budgets time for return,
even if the score permits leaving scouts in the field. A positive `recall_s` orders all
strategies home in the last part of the run. Decisions normally update every two seconds.

### Pass criteria and data accounting

The default criteria require completed deployment, powered carriers, at least 10% recovered
coverage and zero lost scouts. Every enabled threshold must pass. Example settings for a
surface science site follow.

```json
{
  "recovered_pct": 12,
  "verified_pct": 5,
  "cave_pct": 0,
  "reserve_pct": 15,
  "max_losses": 1,
  "return_home": true,
  "science": {"x_m": 20, "y_m": 18, "radius_m": 4, "layer": "outside", "min_pct": 30}
}
```

- A radio exchange, including one at the deadline, records the mapped ground available on
  scouts and the subset connected to a powered carrier. Receipt is instantaneous and has
  unlimited bandwidth. A scout can upload stored data on reconnection. Tipped, disabled
  or unpowered scouts cannot upload or relay. Previously delivered evidence survives a loss.
- **Observed** and **recovered** count reachable 25 cm cells across both layers, deduplicated
  before filling gaps in the lidar rings. The same 1 m layer tolerance and two-neighbour
  rule as the coverage scorer apply. **Cave** uses only reachable, roofed tube floor.
  No reachable cave gives a null score. The ordinary mission's live exploration score uses
  the current maps and can differ from the study's cumulative archive.
- **Verified** additionally requires a received mapped floor height within 10 cm of the
  simulator surface at that cell at least once. This is a height consistency check. It
  cannot establish horizontal accuracy on a flat plain. Ground truth is only used for scoring.
- **Science** uses the verified fraction of reachable cells inside the specified circle on
  `outside` or `cave`. The centre is a planning hint. An empty target fails explicitly.
- **Reserve** is the minimum final charge of surviving scouts. **Home** requires each
  survivor within 3.2 horizontal metres of its own carrier and less than 1.5 m vertical
  separation. Set `recall_s` independently of `return_home` for CLI studies. Losses count
  each disabled, tipped or depleted scout once at the deadline. The report distinguishes
  these outcomes from missed thresholds. It does not diagnose their mechanical root causes.

The report lists the designs with the most passes, breaking ties by the lowest frequency
of any scout loss. If all fail it selects none. Wins and setbacks are paired changes in
pass status against the first design. Coverage changes are medians of within-trial differences
in percentage points. Wilson intervals describe binomial sampling uncertainty under the
assumed scenario distribution. They do not include model bias or establish flight reliability.

## Investigate a failure

Select **Failures only**, open **Replay** and jump to an event. Playback uses saved frames
at 5 Hz, so scrubbing does not rerun a solver. Each frame includes position, status, charge,
radio links, odometry, nearest beam, command and navigation target. **--sensors** also saves
a compressed JSON Lines stream per trial with the full input frame, waypoint, goal, requested
commands and resulting generalized positions. These logs can be large.

The manifest stores the source, policy and terrain hashes, dependency versions, seeds,
actual sampled inputs and trace hashes. Keep the source tree, weights and terrain data with
the manifest. Running `study` on the manifest regenerates trials with the installed code
and selected weights. The report shows the prior comparison and flags any changed trace.
Replay is exact for stored frames. Independent recomputation can differ across devices,
software revisions or parallel solver schedules.

## Compare a physical log

```bash
roverluna bench measured.csv --slope 5 --gravity 9.80665 --out residuals.json
```

Use independent position measurements aligned to the course, +X uphill, +Y left, yaw
in radians. Start stationary facing +X. Record every 0.2 seconds from zero. The exact header
is `time_s,v_m_s,w_rad_s,x_m,y_m,yaw_rad`. Commands apply from their timestamp up to the next
sample. The last row supplies the final measurement. An optional `--design` file contains one
design object. The tool settles a simulated scout for three seconds on a uniform 64 m incline,
replays the commands, subtracts initial offsets and reports position RMSE, 95th percentile,
endpoint error, wrapped yaw RMSE and per-sample residuals. Earth gravity is the default for
this command. The soil still uses the simulator's contact law. Compare variants on one set
of logs and check the selected settings on held-out runs across loads, grades and soils.

## Connect a controller

`python -m roverluna.hardware.loop --steps 300 --slope 5 --gravity 1.62` exposes the
simulated scout over standard I/O for an isolated controller or bench adapter. Read one
JSON line containing `step`, `time_s`, `period_s` and `sensors` in the units of
[SensorFrame](src/roverluna/sensors.py). Return one line such as
`{"step":0,"v_m_s":0.2,"w_rad_s":0.0}`. Step numbers must match. EOF ends the run.
This is a lockstep simulation and does not test real-time deadlines or actuate hardware.
No physical rover or controller has been validated here.
