"""Paired full-physics driving trials. Keep scoring independent of flight software."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .mission import EXPLORE, Mission, mission_world, yaw_of
from .movement import Discoveries, behavior, ratio, score

DRIVERS = ("classical", "existing", "ppo", "td3", "mapless-td3", "dqn")
TERRAINS = (("surface", 0.4), ("cave", 0.6), ("surface", 1.0))


@torch.no_grad()
def trial(policy, index, risk, seconds, path):
    seed = 980000 + index
    torch.manual_seed(seed)
    kind, difficulty = TERRAINS[index % 3]
    world, start = mission_world(kind, seed, difficulty)
    m = Mission([world], [start], policy, n_roverlings=4, seed=seed)
    m.shield.terrain_risk = risk
    discoveries = Discoveries(m)
    dt = m.sim.control_dt
    trace = []
    for _ in range(round(seconds / dt)):
        m.step()
        pos, quat = m.sim.pose()
        active = (
            (m.phase[0] == EXPLORE)
            & (m.explore_t[0] > m.launch_t)
            & ~(m.lost | m.homing | m.finished | m.relay | m.charging)
        )
        trace.append(
            torch.column_stack(
                (pos[0, 1:, :2], yaw_of(quat)[0, 1:], discoveries.credit, active, m.sim.motor_energy[0, 1:])
            )
        )
    data = torch.stack(trace).cpu().numpy().astype(float)
    np.savez_compressed(path, track=data, dt=dt, start=start, seed=seed, observations=json.dumps(m.notes.events))
    scouts = [score(data[:, i], dt, discoveries.total, m.lost[i], m.tipped[i]) for i in range(m.K)]
    return {
        "terrain": ("surface", "cave", "rough")[index % 3],
        "seed": seed,
        "scouts": scouts,
        "observations": m.notes.events,
        "metrics": aggregate(scouts),
    }


def aggregate(scouts):
    def total(key):
        return sum(row[key] for row in scouts)

    area = total("area_m2")
    return {
        "coverage_pct": total("contribution_pct"),
        "mobile_pct": 100 * total("mobile") / len(scouts),
        "tipped_pct": 100 * total("tipped") / len(scouts),
        "m2_per_m": ratio(area, total("distance_m")),
        "wh_per_m2": ratio(total("motor_wh"), area),
        "unproductive_pct": ratio(100 * total("unproductive_s"), total("active_s")),
        "recovery_pct": ratio(100 * total("recoveries"), total("incidents")),
    }


def report(rows, out):
    from collections import defaultdict

    from scipy.stats import t

    groups = defaultdict(list)
    with (out / "scouts.csv").open("w", newline="") as stream:
        writer = None
        for row in rows:
            groups[(row["driver"], row["shield"])].append(row)
            for i, scout in enumerate(row["scouts"]):
                entry = dict(run=row["run"], terrain=row["terrain"], scout=i + 1, **scout)
                for key, value in entry.pop("behavior_s").items():
                    entry[key + "_s"] = value
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=entry.keys())
                    writer.writeheader()
                writer.writerow(entry)
    summary = {}
    lines = [
        "# Driving benchmark",
        "",
        "Means with 95% t intervals across worlds. Training seeds averaged within world.",
        "",
        "|Driver / shield|Worlds|Coverage %|Mobile %|Tipped %|m²/m|Wh/m²|Unproductive %|Recovery %|",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    config = out / "config.json"
    settings = json.loads(config.read_text()) if config.exists() else {}
    if settings:
        steps = settings["updates"] * settings["envs"] * 24
        seeds = {r["training_seed"] for r in rows if r["training_seed"] is not None}
        details = f"{len(rows)} missions of {settings['seconds']} seconds each, with four scouts per mission."
        if seeds:
            details += f" Fresh drivers used {len(seeds)} training seed(s) and {steps:,} interactions per seed."
        lines[2:2] = [details, ""]
    for (name, shield), runs in groups.items():
        label = name + " / " + shield
        stats = summary[label] = {}
        cells = [label, str(len({r["seed"] for r in runs}))]
        for key in runs[0]["metrics"]:
            by_world = defaultdict(list)
            for r in runs:
                value = r["metrics"][key]
                if value is not None:
                    by_world[r["seed"]].append(value)
            values = [np.mean(v) for v in by_world.values()]
            n = len(values)
            mean = float(np.mean(values)) if n else None
            margin = float(t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else None
            stats[key] = {"mean": mean, "margin95": margin, "worlds": n}
            cells.append("—" if n == 0 else f"{mean:.3g}" + (f" ± {margin:.2g}" if margin is not None else ""))
        lines.append("|" + "|".join(cells) + "|")
    lines += [
        "",
        (
            "Coverage is the percentage of reachable ground directly observed. "
            "A dash means no eligible observations. Intervals require at least two worlds."
        ),
        "",
    ]
    for row in rows:
        for i, scout in enumerate(row["scouts"], 1):
            if not scout["mobile"] or scout["incidents"]:
                key = row["run"]
                lines.append(
                    f"- {key}, scout {i} had {scout['incidents']} movement incidents. "
                    f'Replay with `roverluna benchmark --replay "{out / (key + ".npz")}"`.'
                )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(
        json.dumps({"settings": settings, "summary": summary, "trials": rows}, indent=2, allow_nan=False)
    )


def run(a):
    import hashlib

    from .ppo import load

    if a.replay:
        replay(Path(a.replay))
        print(Path(a.replay).with_suffix(".html"))
        return
    out = Path(a.out)
    if min(a.worlds, a.seconds, a.seeds, a.updates, a.envs) < 1:
        raise SystemExit("Counts must be positive")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    manifest = {
        "seconds": a.seconds,
        "updates": a.updates,
        "envs": a.envs,
        "existing": hashlib.sha256(Path(a.policy).read_bytes()).hexdigest(),
        "device": device,
    }
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise SystemExit("Settings changed. Choose a new --out directory.")
    config.write_text(json.dumps(manifest))
    rows = []
    for name in DRIVERS:
        if name not in a.drivers:
            continue
        baseline = name in DRIVERS[:2]
        for seed in range(1 if baseline else a.seeds):
            if baseline:
                policy = None if name == "classical" else load(a.policy, device)
                if policy is not None and policy.explore and not getattr(policy, "frontier", False):
                    raise SystemExit("Expected a navigation checkpoint")
            else:
                from .competitors import trained

                policy = trained(name, seed, out / f"{name}-{seed}", a.envs, a.updates, device)
            for i in range(a.worlds):
                for guard in a.shields:
                    key = f"{name}-{seed}-{i}-{guard}"
                    result = out / (key + ".json")
                    track = out / (key + ".npz")
                    if not result.exists() or not track.exists():
                        print("Running", key, flush=True)
                        row = trial(policy, i, guard == "risk", a.seconds, track)
                        row.update(run=key, driver=name, training_seed=None if baseline else seed, shield=guard)
                        tmp = result.with_suffix(".tmp")
                        tmp.write_text(json.dumps(row, allow_nan=False))
                        tmp.replace(result)
                    rows.append(json.loads(result.read_text()))
                    print(key, rows[-1]["metrics"], flush=True)
            report(rows, out)


def replay(path):
    """Generate an offline, scrubbable trajectory replay from a saved trial."""
    with np.load(path) as archive:
        data = archive["track"]
        dt = float(archive["dt"])
        notes = json.loads(str(archive["observations"])) if "observations" in archive else []
    bubbles = (Path(__file__).parent / "planner/bubbles.js").read_text()
    encoded_notes = json.dumps(notes, allow_nan=False).replace("<", r"\u003c")
    flags = json.dumps([behavior(scout, dt).tolist() for scout in data.transpose(1, 0, 2)])
    payload = json.dumps(data[:, :, :5].round(4).tolist(), allow_nan=False)
    html = """<!doctype html><meta charset="utf-8"><title>RoverLuna trajectory</title>
<style>
body{background:#101821;color:#ecf3fd;margin:2rem auto;width:min(90vw,72vh);font:16px system-ui}
canvas,input{width:100%} canvas{background:#172532} h1{font-size:1.3rem} pre{line-height:1.6}
</style>
<h1>RoverLuna · trajectory replay</h1>
<canvas width="800" height="800"></canvas>
<input aria-label="Mission time" type="range" min="0" value="0">
<button>Play</button> <output></output><pre></pre>
<script>
BUBBLES
const notes=NOTES;
const frames=DATA, flags=FLAGS, dt=PERIOD, ctx=document.querySelector("canvas").getContext("2d"),
 slider=document.querySelector("input"), button=document.querySelector("button"),
 colors=["#74e7da","#ffbe77","#b1aaff","#ff8297"];
slider.max=frames.length-1;
const x=p=>p[0]*12.5, y=p=>800-p[1]*12.5;
function draw(){
 const n=+slider.value;
 ctx.clearRect(0,0,800,800);
 ctx.strokeStyle="#273a49";ctx.lineWidth=1;
 for(let i=0;i<800;i+=100){ctx.strokeRect(0,i,800,100);ctx.strokeRect(i,0,100,800)}
 document.querySelector("output").textContent=((n+1)*dt).toFixed(1)+" s · 64 × 64 m";
 document.querySelector("pre").innerHTML=frames[n].map((p,j)=>{
  ctx.strokeStyle=ctx.fillStyle=colors[j];ctx.lineWidth=2;ctx.beginPath();
  for(let i=0;i<=n;i++)ctx.lineTo(x(frames[i][j]),y(frames[i][j]));
  ctx.stroke();ctx.beginPath();ctx.arc(x(p),y(p),6,0,2*Math.PI);ctx.fill();
  ctx.beginPath();ctx.moveTo(x(p),y(p));ctx.lineTo(x(p)+16*Math.cos(p[2]),y(p)-16*Math.sin(p[2]));ctx.stroke();
  return '<span style="color:'+colors[j]+'">Scout '+(j+1)+'   '+(p[3]/16).toFixed(2)+' m²   '+(flags[j][n] || (p[4]?'exploring':'inactive'))+'</span>';
 }).join('<br>');
 const time=(n+1)*dt;
 const occupied=frames[n].map(p=>[x(p)-9,y(p)-9,x(p)+9,y(p)+9]);
 bubbles(ctx,occupied,notes.filter(o=>time>=o.time_s && time-o.time_s<12).reverse().map(o=>{
   const p=frames[n][o.scout-1];
   return {x:x(p),y:y(p),text:o.label,color:colors[o.scout-1],offset:10};
 }));
}
let timer;
slider.oninput=draw;
button.onclick=()=>{
 if(timer){clearInterval(timer);timer=null;button.textContent="Play";return}
 if(+slider.value===frames.length-1)slider.value=0;
 button.textContent="Pause";
 timer=setInterval(()=>{slider.stepUp();draw();if(+slider.value===frames.length-1)button.click()},dt*250);
};
draw();
</script>"""
    path.with_suffix(".html").write_text(
        html.replace("FLAGS", flags)
        .replace("DATA", payload)
        .replace("PERIOD", str(dt))
        .replace("BUBBLES", bubbles)
        .replace("NOTES", encoded_notes)
    )
