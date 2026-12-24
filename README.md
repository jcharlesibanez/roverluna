# roverluna

A training environment where autonomous robots learn to drive and explore on the Moon, on the surface and
inside lava tubes. A six-wheeled rover drives out and lowers up to four small roverlings. The roverlings explore
as a team while they are in radio contact, and on their own when they are not.

It runs thousands of roverlings at once on one GPU, and is written so that a trained policy can move to real hardware.

## Start

Use Linux and [uv](https://docs.astral.sh/uv/). Training needs an NVIDIA GPU. The surface planner runs in a browser, and single missions can also run on CPU at reduced speed.

```bash
uv sync
ln -s "$PWD/.venv/bin/roverluna" ~/.local/bin/roverluna    # once, so that the command works by itself
roverluna
```

`roverluna` opens the interface in your terminal. Everything can be done from there.

1. **Generate a world.** It starts with all the generator can do: 128 m of ground with a lava tube under it. Change the size
   (32 to 128 m), the noise (flat and empty to broken ground full of craters and rocks), the ground (generated, or the real
   south pole from NASA data) and whether there is a tube. The tube shows through the map in blue. R gives a different world,
   and V shows it in 3D, in the terminal: from above, at the way in, inside the tube and on the ground.
2. **Create rovers.** A adds one, up to six. Each has its own color and one to four roverlings. Left and right set how many,
   C changes the color, and shift with the arrows or a click on the map moves the rover. The first one parks at the cave.
3. **Launch.** The rovers unload and their roverlings explore, in the full physics simulation. Ground lights up in the color
   of the team that saw it first. Space pauses, left and right change the speed. V changes between the map and a 3D view that
   follows a robot, and Tab goes to the next robot.

A short speech bubble follows the scout that makes a terrain observation for 12 simulated seconds. The terminal sidebar retains the latest three findings. Live surveys and the 3D watch window save timestamped field logs under `runs/observations/`. Each line identifies the team and scout, estimated position in metres, label and supporting measurements. The `mission --report` JSON includes `summary.observations`. Study replays let you jump to observations from the event list.

Every second the detector checks levelled LiDAR returns for slope, roughness and raised rims. On the lower map layer it also checks elevated returns, opposing wall distances and openings for cave passages, narrow sections, wide chambers and possible junctions. Labels are geometric estimates. Confirmation takes two consecutive scans and matching features within 8 m are suppressed per team. The offline browser planner uses local elevation samples inside its surface scan, lists findings under **Observations** and exports them in `preview.observations`.

Teams share maps when they are in radio contact. Robots of different rovers do not collide with or see each other, but
they do drive around each other's parked rovers. Many rovers run slower than the chosen speed, and the real rate is shown.
Two full teams on a 128 m map run at about 2.5 times real time on the 8 GB GPU it was written on.

The other entries in the menu are the commands below, as forms with every option. From a world, W, D and F open the forms to
watch, drive or film a mission on that same world. A command's output appears in the interface, S stops it, and O opens the
page or video that it made.

### Commands

The same things from the command line:

```bash
roverluna watch                          # watch one rover live in 3D on new random terrain
roverluna drive                          # drive a roverling yourself (add --rover for the big one)
roverluna mission --video mission.mp4    # rover, four roverlings and a cave, as a video
roverluna plan                           # create lunar-planner.html for your browser
roverluna plan --serve                   # evaluate the whole fleet from a local browser
roverluna study examples/smoke.json       # compare a connected scout with a radio outage
roverluna evaluate                       # score the policy on maps it has never seen
roverluna train --minutes 14             # train your own
```

`--terrain` is `cave`, `surface`, `lola` (NASA south pole) or `lola-cave`, and `--size` goes up to 128 m, the default.
The first use of NASA terrain downloads a 40 MB elevation map. Every command has `--help`.

### Compare engineering designs

Run `roverluna study examples/smoke.json` for a small end-to-end check. The two designs
see the same terrain. Only the connected scout can deliver data. Open the printed
`index.html` to compare recovered area, reserve, losses, and pass rates. Select **Replay**
to inspect a trial or jump to five seconds before a loss of contact. The output stays
under `runs/`, even after you close the browser.

Use [the engineering guide](ENGINEERING.md) for custom vehicles, paired trials,
failure injection, science objectives, replay, physical drive logs and controller testing.
The [short cave study](examples/relay.json) compares two strategies after a scout
fails. The [longer study](examples/cave.json) also varies team size and environmental
conditions. Each simulated mission is one trial, regardless of how many goals it reached.

### Run experiments from an agent or CI

```bash
roverluna validate examples/smoke.json --max-runs 2 --json
roverluna study examples/smoke.json --headless --json
roverluna history --json
```

The study returns an experiment ID, pass rates, uncertainty, missed requirements and a
path to the saved evidence. Use `roverluna schema --json` to discover study inputs.
The [agent guide](ENGINEERING.md#headless-experiments-for-agents-and-ci) covers parameter
sweeps, budgets, event queries, paired comparisons and the optional local MCP server.

### Plan a lunar deployment

Open `lunar-planner.html` in a browser. The file works offline and contains a 64 × 64 m patch
of NASA LOLA Site01 and a synthetic highland alternative. Pick the site at the upper left.
Select a carrier by name or marker, then click the terrain to move it. **+ Carrier** adds
another team. Select one to four roverlings per carrier, then press **Deploy**.
Use the slope layer to inspect local grades. Pan by dragging, zoom with the wheel,
and use **2D** to see the map from above. The ruler measures horizontal distance along X.

The planner snaps clicks to eligible half-metre cells within 1 m. It checks edge clearance,
local relief, smoothed slopes and 6 m carrier spacing. These are screening heuristics.
Coordinates are local grid metres from the lower left in overhead view. The LOLA coordinates
are approximate. Elevation comes from a 5 m grid with generated subpixel detail, rocks and
craters. Shadows are illustrative. To select a specific patch within Site01, supply its
center in degrees north and east. The generator picks the nearest source pixel.

```bash
roverluna plan --terrain lola --center -89.35658 -123.72468 --seed 17 --out pole.html
roverluna plan --terrain surface --seed 42 --out highlands.html
```

**Preview model.** Up to four stationary carriers release scouts at five-second intervals.
Scouts search known, traversable cells for the nearest unexplored boundaries, penalizing
targets close to other assignments. They move one 0.5 m grid edge per second. Scouts share
all observations instantly. Each 2.5 m scan counts cells once across the 4096 m² patch,
including obstacles. The preview omits occlusion, wheel physics, collisions, batteries and
radio loss. Use it to compare layouts. Its coverage is a different metric from the
physics simulator's lidar coverage of reachable ground.

**Export JSON** saves the deployment, terrain fingerprint and any preview tracks at 1 Hz.
**Import plan or results** restores starting positions on matching terrain. Plans saved before the terrain generator changed on
24 December 2026 no longer match, and must be made again. Completed surveys are
listed for this page session. Export each run you want to retain before resetting it.

```bash
roverluna mission --plan survey.json --carrier 2 --report carrier-2.json
```

Use the downloaded file in place of `survey.json`. To evaluate **all carriers**, run
`roverluna study survey.json`, or use `roverluna plan --serve` and select **Physics study**
then **Evaluate deployment**. The direct browser workflow runs on your machine and
requires the server to stay open. The offline page can import the resulting `results.json`.

The `mission --plan` command simulates one selected carrier at a time, facing +X, with the initial drive-out disabled. The terrain, roverling count and
duration come from the plan. Override duration with `--minutes`. The physics clock includes
unloading. The policy drives independently of preview tracks. The report records inputs,
policy and terrain fingerprints, the mission summary and samples every 20 s and at the end.
Position and charge arrays list the carrier first, followed by its roverlings in bay order.
Both models are experimental and have not been validated for flight decisions.

### Watching live

`roverluna watch` opens a window on a random cave. The rover drives out, lowers its roverlings, and they explore.
Beside the 3D view are the map, the share of the terrain explored, and each robot's battery, solar power and status.
Click a robot in the list to follow it.

| Key | |
|---|---|
| Drag, scroll | Look around, zoom |
| 0, 1 to 4 | Follow the rover or a roverling |
| A, O | Automatic camera, view from above |
| Space, Up, Down | Pause, faster, slower |
| N | New random terrain |

Use `--terrain surface`, `lola` or `lola-cave` for other places, and `--seed` to see the same terrain again.

**Share explored** counts only ground that a roverling could drive to from the rover (`coverage.py`). A cave and the
surface above it count separately. It uses the simulator's true terrain, which the robots never see.

## What is simulated

| Part | How |
|---|---|
| Terrain | Generated highlands, or NASA LOLA 5 m south pole maps with generated detail below 5 m |
| Craters | Number falls with the square of the size. Every age, from sharp bowls to faint dips, by diffusion. Clusters, uneven rims |
| Rocks | Angular and half buried. Small ones far outnumber large ones, and most lie around fresh craters |
| Caves | Winding lava tubes, wider than high, with side passages, loops around pillars, ledges, ripples and rubble heaps |
| Pits | A slumped pit with a ramp as the way in, and skylights with a funnel of soil above a cliff |
| Wheels and soil | Bekker pressure, Janosi-Hanamoto shear and slip-sinkage on 26 points per wheel, at 250 Hz |
| Sunlight | Real Sun position by date and place, ray-traced shadows, the distant skyline, one bounce of reflected light |
| Energy | Solar panels, battery, motors, computer, lidar, lamps and heaters, for each robot |
| Heat | Radiation, sunlight, waste heat and contact with the ground |
| Sensors | 288-beam lidar, IMU, wheel speed and torque, with noise, lost returns and odometry drift |
| Radio | Limited by range and by the amount of rock in the way |

## How the driving works

1. **Mapping** (`mapping.py`): each roverling builds its own map from lidar, and swaps it with roverlings it can hear.
2. **Exploring** (`mapping.py`, `mission.py`): roverlings head for the edge of the known map. Linked roverlings split up targets.
   The map has two levels, so a cave and the surface above it do not get mixed up. In caves the team knows the lie of the
   land from orbit and where the ramp is, and nothing else.
3. **Driving** (`ppo.py`): a small neural network, trained with PPO, turns lidar and a nearby waypoint into wheel commands.
4. **Safety** (`safety.py`): a separate layer can slow, stop or turn any driver near walls, ledges and rocks.

The policy only ever sees onboard sensor data, never the simulator's true state.

## Results

These historical navigation numbers predate the experiment manifests. The archived
`runs/final_cave.json` has different counts, and its exact settings cannot be recovered
from the file. Treat these figures as historical observations. Use `roverluna evaluate --out scores.json`
for a fresh run with a companion `scores.json.meta.json`. Navigation success divides goals
by goals plus recorded failure events. Use `study` for mission success.

Measured on maps that were not used for training or tuning, at medium to high difficulty. Each row is 384 roverlings
driving to one goal after another for 90 seconds.

| Terrain | Driver | Goals reached | Goals per minute | Tipped over | Stuck |
|---|---|---|---|---|---|
| Surface | Learned + safety layer | 99.9% | 2.26 | 1 | 1 |
| Surface | Learned alone | 99.6% | 2.51 | 6 | 0 |
| Surface | Classical planner + safety layer | 99.7% | 1.51 | 0 | 3 |
| Cave | Learned + safety layer | 99.6% | 3.11 | 5 | 2 |
| Cave | Learned alone | 99.6% | 3.53 | 8 | 0 |
| Cave | Classical planner + safety layer | 99.3% | 2.13 | 5 | 3 |
| NASA south pole | Learned + safety layer | 99.8% | 2.17 | 0 | 3 |
| NASA south pole | Learned alone | 99.8% | 2.50 | 2 | 1 |
| NASA south pole | Classical planner + safety layer | 99.8% | 1.40 | 1 | 1 |

- The policy was trained on an earlier, simpler terrain generator, and was not retrained for these maps.
- With the safety layer, the learned driver is 46 to 55% faster than the classical planner, and tips over as often (6 each).
- The safety layer cuts the learned driver's tip-overs from 16 to 6. In return it is slower, and gets stuck a little more.
- **Teamwork:** in six unseen 64 m caves, four linked roverlings explored 71% of the terrain in 5 minutes, and 84% of the cave
  itself. Working alone they all head for the cave and repeat each other's work: 24% of the terrain, 93% of the cave.
  4 of 24 linked roverlings tipped over, all in pits, and 2 of 24 working alone.
- **Open surface:** on six unseen maps, a linked team explored 96% in 8 minutes, and none of 24 tipped over.
- **Learned exploration** (`policies/explore.pt`): a lone roverling saw 400 m² of surface in 100 seconds, against 365 m² for
  map-based exploration. In caves they were even, 272 and 269 m². Missions use the map-based method.

## Moving to real hardware

```bash
roverluna export                         # policies/nav.onnx, runs on a CPU
source /opt/ros/<distro>/setup.bash
roverluna pilot 5.0 0.0                  # drive to a point through ROS 2
```

`hardware/ros2.py` lists the topics it needs. For a robot without ROS, implement the three methods of
`RobotInterface` in `hardware/interface.py`. `SimRobot` puts a simulated roverling behind the same interface,
so you can rehearse the exact code that will run on the robot.

Before driving real hardware:

- The bridge has been tested on simulated messages only. ROS 2 was not installed on the machine it was written on.
- Mass, wheel size, motor limits and sensor position are design values for an imagined roverling. Study variants
  only affect simulation. Update the training and robot models for your hardware, then retrain.
- On Earth, gravity is six times stronger. For tests on Earth, change gravity in `robots.py` and retrain.
- Start with the wheels off the ground, and keep a physical stop button.

## Limits

- Soil is a contact model. It does not simulate grains, dust, or tracks left behind for the next robot.
- Terrain is 2.5D: one floor under one roof. Tubes cannot cross over each other, and cliffs cannot overhang.
- Tubes are about 3 to 9 m wide, sized for the robots. Those on the Moon are thought to be far larger.
- Roverlings see other robots as spheres and push apart gently. They do not collide in detail.
- Roverlings recharge beside the rover, but are not lifted back on board.
- Pose is modelled as lidar odometry with about 1.5% drift. Real software must provide that estimate.

## Tests

```bash
uv run pytest
```

They check the physics against hand calculations and published values: free fall, sinkage, slope slip, shadow
length, Sun position (Meeus), day and night temperature (Diviner), and more. Others check the shape of the ground, that caves
can be driven through, and the interface.

## Sources

- Crater numbers and wear: Minton et al. (2019), [The equilibrium size-frequency distribution of small craters](https://arxiv.org/pdf/1902.07746)
- Pit shapes: [LROC Lunar Pits Atlas](https://www.lroc.asu.edu/atlases/pits/3)
- A cave below a lunar pit: Carrer et al. (2024), [Nature Astronomy 8, 1119](https://ui.adsabs.harvard.edu/abs/2024NatAs...8.1119C)
- Lava tubes on Earth, the Moon and Mars: Sauro et al. (2020), Earth-Science Reviews
- Elevation maps: Barker et al. (2021), [NASA PGDA](https://pgda.gsfc.nasa.gov/products/78)
- Regolith heat properties: Hayne et al. (2017), J. Geophys. Res. Planets 122
- Reflectance: McEwen (1991), lunar-Lambert function
- Sun position: Meeus, *Astronomical Algorithms*, chapters 25, 47 and 53

## Driving benchmark

Run the existing drivers first. Add the four fresh training runs with the second command. Both commands reuse finished trials in the same folder.

```bash
roverluna benchmark
roverluna benchmark --drivers classical existing ppo td3 mapless-td3 dqn
roverluna benchmark --replay runs/benchmark/ppo-0-0-standard.npz
```

For a small pilot, append `--out runs/pilot --worlds 1 --seconds 100 --seeds 1 --updates 100 --envs 256` to both benchmark commands. The replay command writes an HTML file beside the trajectory. Open it locally to play at 4× speed or scrub through positions, headings and discovery credit.

The full configuration runs 840 missions. Each uses four scouts for 600 seconds including deployment. Thirty 64 m worlds starting at seed 980000 alternate between surface (difficulty 0.4), cave (0.6) and rough surface (1.0). Every driver runs each world with the standard shield and with a risk variant that also slows down when two nearby LiDAR returns show an unusually large height change. This experimental rule draws on [terrain traversability filters](https://github.com/leggedrobotics/traversability_estimation). The default mission shield stays unchanged.

Fresh models use three training seeds with the same navigation environment, 16 training maps per seed, reward, velocity limits and number of interactions (24 × updates × envs). PPO uses its native sensor encoder. The [DRL Robot Navigation](https://github.com/reiniscimurs/DRL-robot-navigation) adaptation uses 20 forward sectors, goal distance and angle, previous action, and an 800/600 TD3 actor. The [Mapless DRL](https://github.com/0-Aadithya-0/mapless-drl-navigation) adaptations use 24 sectors plus the goal, 256/256 hidden layers and either continuous TD3 or a four-action DQN. These are local implementations. Differences include observations and action spaces, so results measure whole drivers. The existing checkpoint has a separate training history.

### Reading results

- `report.md` shows means and 95% Student t intervals over world averages. A single world has no interval. Missing denominators appear as a dash. `results.json` contains the trials and `scouts.csv` lists individual contributions. Reports cover the selected drivers and shields in the latest command.
- Coverage counts reachable cells directly hit by LiDAR on each layer, without the viewer's gap filling. First hits share credit equally within a tick, before radio exchange. Contribution uses all reachable cells as the denominator, so the shares add up to coverage. Motor Wh includes the whole mission. Distance counts active exploration only.
- Mobility requires entering exploration, surviving, and avoiding an unresolved 15-second stall within 40 cm. A stuck scout regains mobility by leaving that radius. Tip-overs are tracked separately.
- Once a second, inspect the last 30 continuous exploration seconds. Exclude deployment, relay duty, charging and return trips. Less than 0.5 m displacement and less than 0.5 m² new credit trigger a movement check. After at least 3 m of travel, flag 300° net rotation, three reversals of at least 150° over 25 cm legs, or repeated returns after leaving a 75 cm radius. Under 0.5 m travel, flag spinning or immobility regardless of LiDAR credit. Count the union of flagged intervals once, giving oscillation and circling equal weight. A recovery requires moving 1 m and earning fresh credit within 30 active seconds after an incident.
- Use a new output directory when changing code, budgets, device or checkpoints. Rerun an interrupted command to reuse completed models and trials. Interrupted training restarts from the seed. Existing checkpoints and driving rewards are unchanged.
