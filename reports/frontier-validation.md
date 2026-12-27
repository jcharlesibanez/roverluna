# Cave frontier autonomy validation

Phase 3 is reported first. The Phase 2 and Phase 1 reports follow unchanged.

# Phase 3: residual GRU

**The residual driver was not published.** Generation 0 passed the promotion gate, but failed it again on 16 new worlds and tipped more scouts in the stress missions. `policies/nav.pt` and `policies/nav.onnx` are unchanged.

The driver is `(frozen_mlp(x) + 0.25 * tanh(gru(h))).clamp(-1, 1)`. The installed MLP stays frozen and a GRU corrects it from the 593 navigation features. It trains on the `nav` task, not `frontier`.

## Paired missions

Each row covers 64 scouts on 16 worlds (96 m, 420 s). Gate worlds use seeds 990000 to 990015 and new worlds 1010000 to 1010015. Area, rate, score and shield share are means. Tipped, mobile and returned count scouts.

| Worlds | Driver | Cave m² delivered | Cave m²/min | Score | Shield share | Tipped | Mobile | Returned |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gate | Installed MLP, run 1 | 80.5 | 33.0 | 26.2 | 0.37 | 4 | 57 | 35 |
| Gate | Installed MLP, run 2 | 70.0 | 28.9 | 24.7 | 0.37 | 1 | 61 | 39 |
| Gate | Residual generation 0 | 88.4 | 38.7 | 31.4 | 0.33 | 4 | 60 | 41 |
| Gate | Residual generation 1 | 84.7 | 37.7 | 31.8 | 0.33 | 2 | 61 | 46 |
| Gate | Residual generation 2 | 81.7 | 35.1 | 28.6 | 0.33 | 1 | 60 | 43 |
| New | Installed MLP | 66.5 | 29.2 | 23.4 | 0.38 | 6 | 56 | 36 |
| New | Residual generation 0 | 71.3 | 31.6 | 25.3 | 0.31 | 4 | 60 | 39 |

| Candidate | Against | Mean gain | Wins | Gate | Reason |
|---|---|---:|---:|---|---|
| Generation 0 | installed, run 1 | +5.17 | 12/16 | passed |  |
| Generation 1 | generation 0 | +0.43 | 7/16 | failed | paired consistency too weak (win_rate=0.44) |
| Generation 2 | generation 0 | -2.75 | 5/16 | failed | composite gain -2.75 <= threshold 0.25; paired consistency too weak (win_rate=0.31) |
| **Generation 0, new worlds** | installed | +1.88 | 8/16 | failed | paired consistency too weak (win_rate=0.50) |
| Generation 0 | installed, run 2 | +6.70 | 14/16 | failed | tipped_pct regressed (1.6% -> 6.2%); mobile_pct regressed (95.3% -> 93.8%) |
| Installed, run 2 | installed, run 1 | -1.53 | 6/16 | failed | composite gain -1.53 <= threshold 0.25; paired consistency too weak (win_rate=0.38) |
| Installed, run 1 | installed, run 2 | +1.53 | 10/16 | failed | tipped_pct regressed (1.6% -> 6.2%); mobile_pct regressed (95.3% -> 89.1%); returned_pct regressed (60.9% -> 54.7%) |

The first three rows are the improvement run. The others were run afterwards as checks. The installed driver tipped 4 scouts in one run of the gate worlds and 1 in the other, so the gate's 0.5-point tipping limit partly depends on which run is used. Generation 0 scored higher than the installed driver in all three paired comparisons and used the shield less. The gain on new worlds was too uneven to count as proven.

## Independent 540-second checks

Four scouts per run, difficulty 0.4, on the same seeds as Phase 2.

| Driver | Terrain | Radio m | Cave m² delivered | Score | Tipped | Returned |
|---|---|---:|---:|---:|---:|---:|
| Installed | cave | 60 | 107.7 | 25.4 | 0/4 | 1/4 |
| Installed | deep-cave | 60 | 188.4 | 37.2 | 1/4 | 1/4 |
| Installed | hub-cave | 60 | 106.0 | 26.1 | 0/4 | 2/4 |
| Installed | hub-cave | 24 | 128.4 | 28.9 | 0/4 | 1/4 |
| Residual generation 0 | cave | 60 | 90.4 | 24.8 | 0/4 | 2/4 |
| Residual generation 0 | deep-cave | 60 | 190.4 | 35.7 | 1/4 | 0/4 |
| Residual generation 0 | hub-cave | 60 | 114.4 | 31.9 | 1/4 | 2/4 |
| Residual generation 0 | hub-cave | 24 | 134.4 | 29.5 | 1/4 | 1/4 |

## Ordinary navigation

`compare` from `evaluate.py` with the shield on, 384 roverlings per terrain for 90 seconds.

| Terrain | Goals/min installed | Goals/min residual | Tipped installed | Tipped residual | Stuck installed | Stuck residual | Shield installed | Shield residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| surface | 2.18 | 2.15 | 0 | 0 | 0 | 1 | 0.47 | 0.44 |
| cave | 3.03 | 2.98 | 4 | 3 | 2 | 4 | 0.52 | 0.49 |
| lola | 2.07 | 1.99 | 3 | 0 | 1 | 3 | 0.51 | 0.47 |

## Training

Stage 1 ran 12 million steps on 2,048 roverlings at a learning rate of 3e-4, in about 10 minutes. Each generation added 4 million steps at 1e-4 with mined failures. A first Stage 1 run learned to push past the ±1 command limit, where the correction has no effect, so residual training now penalises that. The ONNX exports of all three generations match PyTorch within 8.3e-07 over 200 driving steps.

Two differences between training and missions may limit the result, though neither was tested. Missions cap speed with a caution ceiling most of the time, and `nav` training has no such cap. In missions the previous-action input is the capped command, while in training it is the raw one.

The [run data](frontier-validation.json) hold every mission under `phase3`.

# Phase 2: blended driving and anti-tipping

**No Phase 2 driver passed the promotion gate, so none was published.** `policies/nav.pt` and `policies/nav.onnx` are unchanged. All three generations were rejected for bringing fewer scouts home than the installed driver.

The safety layer, which protects every driver, did change. With it, the installed driver brought 35 of 48 scouts home over three runs of the gate worlds. In the last two Phase 1 runs of the same worlds it brought home 15 of 32.

## Paired promotion results

Each row covers 16 scouts on the same four worlds (seeds 990000 to 990003, 96 m, 420 s). The baseline is the installed driver under the new safety layer, measured again for each generation. Area, rate and score are means over the worlds. Tipped, mobile and returned count scouts.

| Generation | Driver | Cave m² delivered | Cave m²/min | Score | Tipped | Mobile | Returned |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Baseline | 87.5 | 35.6 | 32.8 | 0 | 16 | 12 |
| 0 | Blended GRU | 63.5 | 26.3 | 25.1 | 0 | 16 | 11 |
| 1 | Baseline | 67.6 | 28.9 | 25.7 | 1 | 14 | 12 |
| 1 | Blended GRU | 79.2 | 31.8 | 25.9 | 0 | 16 | 9 |
| 2 | Baseline | 80.6 | 35.4 | 29.8 | 2 | 14 | 11 |
| 2 | Blended GRU | 79.5 | 33.3 | 26.5 | 0 | 15 | 8 |

Mean gains were -7.70, +0.22 and -3.36, with 0, 3 and 1 wins out of 4. The gate needs a gain above 0.25, at least 2 wins, and no loss of safety. The blended drivers tipped none of 48 scouts and the baseline tipped 3, but the blended drivers returned 28 of 48 against 35.

The gate is noisy. The baseline is the same network on the same seeds each time, and its mean score ranged from 25.7 to 32.8. Differences of a few points mean little.

## Independent 540-second checks

Four scouts per run, difficulty 0.4. The hub runs with 60 m and 24 m radios. Phase 1 candidates on the old code are in the Phase 1 table below.

| Driver | Code | Terrain | Radio m | Cave m² delivered | Local leader s | Notes received | Tipped | Docked |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Installed | old | cave | 60 | 100.4 | 0.0 | 18/18 | 0/4 | 2/4 |
| Installed | old | deep-cave | 60 | 217.8 | 0.0 | 19/19 | 1/4 | 0/4 |
| Installed | old | hub-cave | 60 | 122.1 | 104.2 | 18/18 | 1/4 | 2/4 |
| Installed | old | hub-cave | 24 | 112.1 | 191.6 | 17/17 | 0/4 | 2/4 |
| Installed | new | cave | 60 | 99.6 | 0.0 | 17/17 | 0/4 | 3/4 |
| Installed | new | deep-cave | 60 | 213.7 | 0.0 | 17/17 | 1/4 | 2/4 |
| Installed | new | hub-cave | 60 | 106.8 | 82.4 | 15/15 | 0/4 | 2/4 |
| Installed | new | hub-cave | 24 | 124.9 | 155.6 | 16/16 | 0/4 | 2/4 |
| Phase 1 gen 2 | new | cave | 60 | 83.4 | 0.0 | 21/21 | 0/4 | 2/4 |
| Phase 1 gen 2 | new | deep-cave | 60 | 233.3 | 0.0 | 19/19 | 1/4 | 2/4 |
| Phase 1 gen 2 | new | hub-cave | 60 | 36.8 | 9.6 | 10/10 | 1/4 | 2/4 |
| Phase 1 gen 2 | new | hub-cave | 24 | 88.9 | 306.2 | 12/12 | 2/4 | 0/4 |
| Phase 2 gen 0 | new | cave | 60 | 116.0 | 38.4 | 17/17 | 1/4 | 1/4 |
| Phase 2 gen 0 | new | deep-cave | 60 | 207.8 | 0.0 | 17/17 | 0/4 | 1/4 |
| Phase 2 gen 0 | new | hub-cave | 60 | 69.8 | 293.0 | 13/15 | 1/4 | 0/4 |
| Phase 2 gen 0 | new | hub-cave | 24 | 92.2 | 198.6 | 13/13 | 1/4 | 0/4 |
| Phase 2 gen 2 | new | cave | 60 | 91.1 | 0.0 | 17/17 | 1/4 | 0/4 |
| Phase 2 gen 2 | new | deep-cave | 60 | 178.2 | 0.0 | 17/17 | 0/4 | 0/4 |
| Phase 2 gen 2 | new | hub-cave | 60 | 113.9 | 145.8 | 16/16 | 0/4 | 1/4 |
| Phase 2 gen 2 | new | hub-cave | 24 | 96.8 | 204.6 | 15/15 | 0/4 | 1/4 |

Over the four runs, the installed driver went from 2 tips and 6 docked on the old code to 1 tip and 9 docked on the new. One run of each is too few to call that proven. Phase 2 generation 2 also tipped 1, but docked only 2 of 16. The target of no tips was not met. The Phase 1 report counts four tips on deep-cave 88102 for its last candidate. A rerun on the same code tipped one, so that seed also varies from run to run.

## How often the network drives

In the gate missions the attention value α averaged 0.90 to 0.92. It was above 0.5 for 90 to 93% of driving time, and below 0.1 for about 1%. In a cave there is nearly always a wall, slope or turn nearby, so the cruise controller hardly ever drives. The blend works as designed on flat ground, but these missions contain little of it.

## What differs from the plan

- **Slope sign.** `gravity[0]` is positive with the nose *uphill*. The plan and an old comment in `safety.py` had it reversed, so the old layer braked gently and ignored ledges on the way *down*. The new code uses the measured sign, and a test checks it.
- **Rearing guard.** Four traced tip-overs all went over backwards on slopes of 30 degrees or more, mostly while turning. None was the forward tumble that the plan describes. The layer now backs a scout down from a climb that steep.
- **Slip memory.** The map marked ground as slippery whenever the layer limited acceleration. It now does so only when the terrain caused the intervention.
- **Learning rate.** The training loop could raise the learning rate to 1.5e-3 whatever rate was asked for. Over long frontier runs the driver forgot how to steer at its waypoints and circled them. Frontier training now never exceeds the requested rate. Older tasks are unchanged.
- **Explorer settings** were not tuned, to keep the comparison about the driver.

## Training

Stage 1 used 1,000 imitation updates and 158,400 PPO steps at 5e-5 on 64 m maps. Six full-length runs were made. Two failed because of a fault in the new imitation lesson, two because of the learning rate, and the better of the last two was chosen on four development worlds that are not in the gate. Stage 2 ran three generations of 8 minutes on 96 m maps, each starting from the previous candidate, with a bank of up to 96 mined failures.

The ONNX exports of generations 0 and 2 match PyTorch within 1.3e-6 over 32 steps, half with α below 0.1 and half above 0.8.

## Ordinary navigation

The new safety layer costs some speed. This is `compare` from `evaluate.py` with 384 roverlings per terrain for 90 seconds on unseen maps.

| Terrain | Driver | Goals/min old | Goals/min new | Tipped old | Tipped new | Stuck old | Stuck new |
|---|---|---:|---:|---:|---:|---:|---:|
| surface | Learned | 2.29 | 2.18 | 1 | 0 | 0 | 0 |
| surface | Classical | 1.44 | 1.44 | 0 | 0 | 3 | 3 |
| cave | Learned | 3.15 | 3.03 | 3 | 4 | 7 | 2 |
| cave | Classical | 2.1 | 2.14 | 3 | 3 | 1 | 2 |
| lola | Learned | 2.19 | 2.07 | 1 | 3 | 1 | 1 |
| lola | Classical | 1.41 | 1.39 | 1 | 0 | 4 | 2 |

The [run data](frontier-validation.json) hold every mission under `phase2`.

# Phase 1

**No GRU passed the promotion gate.** The original `policies/nav.pt` and `policies/nav.onnx` are byte-for-byte unchanged. There is no newly installed explorer configuration. Each of the three trained candidates has a PyTorch checkpoint, ONNX export and explorer configuration in its local run directory.

The last driver scored higher than its baseline on all four paired missions, with a mean gain of 5.616 points. It brought **13 of 16** scouts home compared with **7 of 16** for the baseline. It also tipped two scouts compared with one, left 14 mobile compared with 15, and delivered less cave floor on average (76.50 versus 88.64 m²). The extra tip and mobility loss each independently blocked publication.

The longer tests revealed bigger safety problems. On three independent seeds with the standard 60 m radio, only **5 of 12** scouts docked. All four returned on the cave site. All four tipped on deep-cave seed 88102, and three tipped on hub-cave seed 88103. All 53 field notes reached the carrier. In the hub, local leaders drove for a combined 95.8 s on the lower level during outages. The field notes included three narrow passages there, the narrowest measured at 3.62 m. These outcomes show why the score alone cannot establish safe return.

The last experimental driver is in `runs/frontier-gate/gen-002/train/policy.pt`, with `policy.onnx` beside it and `explorer.json` one directory up. The ONNX model passed validation. In a 32-step CPU comparison using exploration and relocation inputs, maximum absolute errors were 1.79 × 10⁻⁷ in actions and 6.86 × 10⁻⁷ in recurrent state. The full regression suite passed all 231 tests.

## Paired promotion results

Each row covers 16 deployments. Area, expansion rate and composite score are means over four missions. The other columns count scouts. Each generation has its own baseline from the installed feedforward policy.

| Generation | Driver | Cave m² delivered | Cave m²/min | Score | Tipped | Mobile | Returned |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Baseline | 83.45 | 34.82 | 25.02 | 2 | 14 | 6 |
| 0 | GRU | 96.91 | 53.13 | 31.85 | 6 | 8 | 5 |
| 1 | Baseline | 80.48 | 35.93 | 26.86 | 1 | 13 | 8 |
| 1 | GRU | 69.06 | 30.71 | 27.40 | 6 | 10 | 7 |
| 2 | Baseline | 88.64 | 40.57 | 28.17 | 1 | 15 | 7 |
| 2 | GRU | 76.50 | 34.53 | 33.79 | 2 | 14 | 13 |

## Independent 540-second checks

| Generation | Terrain | Seed | Radio m | Cave m² delivered | Cave travel m | Narrow reports | Local leader s | Handoffs | Notes received | Docked |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | cave | 88101 | 60 | 158.9 | 191.7 | 3 | 0.0 | 0 | 22/22 | 3/4 |
| 0 | deep-cave | 88102 | 60 | 236.7 | 207.3 | 1 | 0.0 | 0 | 19/19 | 0/4 |
| 0 | hub-cave | 88103 | 60 | 148.8 | 152.0 | 3 | 145.0 | 24 | 16/16 | 1/4 |
| 0 | hub-cave | 88103 | 24 | 149.3 | 115.0 | 3 | 412.8 | 6 | 13/14 | 0/4 |
| 1 | cave | 88101 | 60 | 61.6 | 43.2 | 1 | 0.0 | 0 | 13/13 | 0/4 |
| 1 | deep-cave | 88102 | 60 | 205.9 | 83.0 | 1 | 0.0 | 0 | 21/21 | 0/4 |
| 1 | hub-cave | 88103 | 60 | 96.8 | 65.1 | 2 | 0.2 | 7 | 14/14 | 0/4 |
| 2 | cave | 88101 | 60 | 102.6 | 123.7 | 0 | 0.0 | 0 | 17/17 | 4/4 |
| 2 | deep-cave | 88102 | 60 | 155.0 | 168.8 | 1 | 0.0 | 0 | 19/19 | 0/4 |
| 2 | hub-cave | 88103 | 60 | 108.9 | 247.4 | 3 | 95.8 | 38 | 17/17 | 1/4 |
| 2 | hub-cave | 88103 | 24 | 116.1 | 239.5 | 2 | 226.6 | 13 | 15/15 | 2/4 |

## Method

Every simulated mission used four scouts and one carrier on a 96 m lunar site. The promotion gate compared the same seeds, difficulties and 420 s deadlines within each generation. Its inputs were radio-delivered passable floor, the union of scouts' mapped cave floor per active exploration minute, return rate, stagnation, unproductive motion, shield interventions and motor energy per delivered square metre. Reachable-territory percentages were excluded. The [run data](frontier-validation.json) include checkpoint hashes, individual mission metrics and promotion decisions.

A promotion required a mean gain above 0.25 and wins on at least two of the four sites. The tolerances were 0.5 percentage points for tips, 1 point for mobility and 2 points for returns. With 16 scouts across the four worlds, one additional loss exceeds each tolerance. Repeat runs varied even with the same seeds. For example, the unchanged baseline completed four returns on seed 990000 in generation 1 and three in generation 2. This small gate measures performance on the chosen missions. It cannot establish reliability on other sites.

The first GRU used 850 steering transfer updates from the original navigation checkpoint, followed by 46,080 PPO steps. The curriculum reached level 1.0 at 22,464 steps. Mining seed 700000 supplied eight failure cases for a further 14,592 steps under energy stress. A trial of perturbed explorer settings on the mining world retained the initial settings, including a cave depth weight of 22. The gate rejected this candidate despite a +6.83 score gain. Tip-overs rose from 2 to 6, mobile scouts fell from 14 to 8 and returns fell from 6 to 5. The first gate evaluated both drivers before the berth displacement fix. Its return metric counts only scouts physically inside the surface berth on the last tick.

The second run reset the speed ramp while scouts waited to launch, required a reachable parking target and removed the arbitrary compass direction on an unreachable route. A displaced scout must now park and sync again. Both the incumbent and candidate were evaluated again with these changes. The second GRU learned from 12-tick steering sequences with a lower target speed in turns, using 1,100 transfer updates and 23,040 PPO steps under energy stress. It reached level 1.0 at 11,520 steps. Mining seed 700100 added nine cases, including a pre-tip pose and a failed climb. The second generation used all 17 cases alongside 12 procedural maps over 8,832 fine-tuning steps. It kept the same explorer settings to isolate the driver change.

## Reading the field checks

Independent missions used a 540 s deadline and difficulty 0.4. Cave distance sums scout odometry on the lower map level, including the lower part of the entrance ramp. Narrow passages count distinct field reports based on opposing LiDAR returns under 4.5 m apart. A 1 m mouth is tested separately on a synthetic map. Leader time sums seconds spent driving as a local leader on the lower level. A handoff counts each moving scout whose leader changed to a local scout underground, so one election may affect several scouts. Finished scouts reached a surface berth, uploaded their maps and stopped.

## Training the final candidate

The third GRU used 1,200 updates from the forward-only pure pursuit controller. It reached level 1.0 halfway through 23,040 PPO steps. Mining seed 700200 added eight more cases. Fine-tuning ran 13,440 steps with the resulting bank of 25 cases and 12 procedural maps. Every stage trained with the safety shield on. The original navigation checkpoint remains in `runs/frontier-base/teacher/nav.pt` in this workspace. Its SHA-256 digest appears in the run data. The work ran on a GeForce RTX 5060 Laptop GPU. Timing, GPU execution order and the recorded history of the failure bank can affect reruns.

```python
from roverluna.ppo import train

train(
    "runs/frontier-pursuit", task="frontier", recurrent=True,
    seed=37, nenv=16, n_maps=18,
    world_size=96, shielded=1.0, start_level=0.76, imitate_updates=1200,
    horizon=24, epochs=2, batches=1, lr=0.00001, target_kl=0.001,
    max_steps=23040, log_every=3, energy_stress=True,
)
```

The following command resumed the ledger and hard-case bank from the preceding two generations. To reproduce that stage, start from the ledger and bank as they stood at the end of generation 1. A fresh directory starts at generation 0 with different mining and training seeds. The command omits publication so a rerun leaves the installed policy untouched.

```bash
uv run roverluna improve --out runs/frontier-gate \
  --init runs/frontier-base/teacher/nav.pt --candidate-init runs/frontier-pursuit/policy.pt \
  --world-size 96 --energy-stress --generations 1 --mine-worlds 1 --gate-worlds 4 \
  --mission-seconds 420 --minutes-per-gen 0.6 --maps 12 --envs 16 --skip-explorer
```
