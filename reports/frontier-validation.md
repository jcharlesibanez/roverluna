# Cave frontier autonomy validation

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
