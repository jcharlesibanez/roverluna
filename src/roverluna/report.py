"""Offline comparison and deterministic playback of recorded physics states."""

import base64
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from .coverage import Delivery

ASSETS = Path(__file__).with_name("planner")


def encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")


class Recorder:
    def __init__(self, sensors=None, *, replay=True):
        self.sensors = sensors
        self.events = []
        self.maps = []
        self.frames = [] if replay else None
        self.last = {}
        self.recovered = 0
        self.digest = sha256()

    def capture(self, teams, fleet):
        first = teams[0]
        time = round(first.t * first.sim.control_dt, 4)
        if self.sensors:
            raw = [dict(readings={k: v[0].tolist() for k, v in vars(m.frame).items()},
                        command=m.sim.cmd[0].tolist(), goal=m.goal.tolist() if m.V is not None else None,
                        waypoint=m.way.tolist(), pose=m.sim.qpos[0].tolist()) for m in teams]
            self.sensors.write(encode(dict(end_s=time, teams=raw)) + "\n")
        if first.radio_tick >= first.t - 1:
            self.recovered = float(Delivery.scores([m.delivery for m in teams])["recovered_pct"][0])
        robots = []
        for i, m in enumerate(teams, 1):
            xyz = m.sim.pose()[0][0].tolist()
            status, soc = m._status(), m.power.soc[0].tolist()
            command, odom = m.sim.cmd[0].tolist(), m.frame.position[0].tolist()
            connected = [None, *m.with_rover.tolist()]
            near = m.frame.ranges[0].amin(-1).tolist()
            for j, state in enumerate(status):
                label = f"C{i}" + (f" · S{j}" if j else "")
                link = connected[j] if m.radio_tick >= 0 else None
                prev, online = self.last.get(label, (None, None))
                if state != prev:
                    self.events.append(dict(time_s=time, robot=label, event=state))
                if link != online and link is not None:
                    self.events.append(dict(time_s=time, robot=label, event="Connected" if link else "Offline"))
                self.last[label] = state, link
                goal = m.goal[j-1].tolist() if j and m.V is not None else None
                robots.append(dict(label=label, leader=bool(j and m.is_leader[j-1]), xyz=xyz[j], soc=soc[j], status=state, connected=link, cmd=command[j],
                                   odometry=odom[j], nearest=near[j], goal=goal))
        link = getattr(fleet, "links", first.links)[0]
        edges = link.triu(1).nonzero().tolist()
        frame = dict(time=time, robots=robots, edges=edges, recovered=self.recovered)
        self.digest.update(encode(frame).encode())
        if self.frames is not None:
            if not self.maps or first.t % 10 == 1:
                self.maps.append(self._map_frame(teams))
            frame["map"] = len(self.maps) - 1
            self.frames.append(frame)

    @staticmethod
    def _map_frame(teams):
        from .panel import COLORS, EDGE, TABOO

        rgba = np.zeros((*teams[0].seen_by().shape, 4), np.uint8)
        points, openings = [], 0
        for mission in teams:
            overlay = mission.frontier_overlay()
            for i, color in enumerate(COLORS, 1):
                rgba[(overlay & 63) == i] = (*color, 145)
            rgba[overlay & 64 != 0] = (*EDGE, 255)
            rgba[overlay & 128 != 0] = (*TABOO, 255)
            telemetry = mission.frontier_telemetry()
            points.extend(telemetry["rallies"])
            openings += telemetry["open_frontiers"]
        png = iio.imwrite("<bytes>", rgba[::-1], extension=".png")
        fraction = Delivery.scores([m.delivery for m in teams])["observed_pct"][0]
        return dict(png=base64.b64encode(png).decode(), rallies=points, openings=openings, discovered=float(fraction))

    def write(self, path, world, row):
        gy, gx = np.gradient(world.ground, world.res)
        gray = np.clip(88 + (gx - gy)*105, 26, 180)
        rgb = np.repeat(gray[..., None], 3, axis=-1)
        tube = (world.C - world.F > 0.5) & (world.hole < 0.5)
        rgb[tube] *= [0.55, 1, 1.5]
        png = iio.imwrite("<bytes>", rgb[::-1].astype("uint8"), extension=".png")
        data = dict(row=row, size=world.size, frames=self.frames, maps=self.maps, terrain=base64.b64encode(png).decode())
        template = (ASSETS / "replay.html").read_text()
        path.write_text(template.replace("{{bubbles.js}}", (ASSETS / "bubbles.js").read_text()).replace("{{css}}", (ASSETS / "report.css").read_text()).replace("{{data}}", encode(data)))


def table(headings, rows):
    heading = "".join(f"<th>{x}</th>" for x in headings)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<div class=scroll><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>"


def pct(value):
    return "—" if value is None else f"{value:.2f}%"


def index(path, report):
    rows = []
    for r in report["comparison"]:
        m = r["median"]
        rows.append([escape(r["name"]), f'{r["successes"]} / {r["trials"]}', pct(r["success_pct"]),
                     " – ".join(map(pct, r["interval95_pct"])), pct(m["observed_pct"]), pct(m["recovered_pct"]),
                     f'{r["median_paired_gain_pp"]:+.2f} pp', pct(m["verified_pct"]), pct(m["recovered_cave_pct"]), pct(m["science_pct"]),
                     pct(m["reserve_pct"]), pct(r["any_loss_pct"]), f'{r["wins"]} / {r["setbacks"]}'])
    comparison = table(["Design", "Passed", "Pass rate", "95% Wilson interval", "Observed", "Recovered", "Paired Δ",
                        "Verified", "Cave", "Science", "Reserve", "Any loss", "Wins / setbacks"], rows)
    trials = []
    for r in report["runs"]:
        m = r["metrics"]
        details = ", ".join(m["failures"] + [f"{v} {k}" for k, v in m["loss_causes"].items()])
        previous = "—"
        if "previous_metrics" in r:
            gain = m["recovered_pct"] - r["previous_metrics"]["recovered_pct"]
            previous = "Trace matched" if r["matches_previous_trace"] else f"Changed · {gain:+.2f} pp"
        trials.append([r["trial"], escape(r["design"]), r["inputs"]["seed"], "Pass" if m["success"] else "Fail",
                       pct(m["recovered_pct"]), f'{m["recovered_m2"]:.1f} m²', f'{m["home"]}/{m["scouts"]}',
                       escape(details), previous, f'<a href="{r["replay"]}">Replay ↗</a>'])
    trials = table(["Trial", "Design", "Seed", "Result", "Recovered", "Area", "Home", "Misses and losses", "Prior run", ""], trials)
    spec = escape(json.dumps(report["study"]["requirements"], indent=2))
    leaders = ", ".join(map(escape, report["leaders"]))
    finding = (f"Most passes, then lowest frequency of scout loss — {leaders}" if leaders
               else "No design passed a trial. Inspect the missed criteria before selecting one.")
    css = (ASSETS / "report.css").read_text()
    path.write_text(f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Roverluna · Mission study</title><style>{css}</style><main>
<header>ROVERLUNA　/　PHYSICS STUDY</header><h1>Mission comparison</h1>
<p>Simulation only · {len(report["runs"])} runs · <a href="results.json">Results and provenance ↗</a></p>
<details><summary>Pass criteria</summary><pre>{spec}</pre>Deployment must finish and all carriers must have power.</details>
<h2>Designs</h2><strong>{finding}</strong>{comparison}
<p>Coverage and reserve are medians. Paired differences in recovered coverage and changes in pass status
use the first design as the baseline. Intervals describe sampling uncertainty under this model only.</p>
<h2>Trial log</h2><label><input type=checkbox onchange="document.querySelectorAll('table')[1].querySelectorAll('tbody tr').forEach(r=>r.hidden=this.checked&&r.cells[3].textContent==='Pass')"> Failures only</label>
{trials}</main>""")
