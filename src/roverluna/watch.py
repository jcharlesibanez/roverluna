"""What the window shows: a mission as it runs, a recorded one, or a robot that you drive. The window itself is in app.py."""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import blackbox
from .bodies import body_from_dict
from .diagnosis import Diagnosis
from .film import boom, is_open, lamps_on, pick_shot
from .mission import Mission, mission_world
from .observations import Journal, inbox
from .panel import HEIGHT, TROUBLE, Panel, names
from .physics import Sim, yaw_of
from .render import Renderer
from .robots import build_scene
from .sun import direction
from .tape import Tape, fingerprint, load_tape

HELP = [
    "Drag  look around", "Scroll  zoom", "0  follow the rover", "1 to 4  follow a roverling", "A  automatic camera", "O  view from above", "D  diagnosis",
    "Space  pause", ", and .  one step back, on", "Up / Down  speed", "N  new terrain", "M  hide messages", "H  hide this", "Esc  back",
]
REPLAY_HELP = [h for h in HELP if h[0] != "N"][:-3] + ["M  hide messages", "Left / Right  skip 10 s", "H  hide this", "Esc  back"]
RIDE_HELP = ["WASD  drive", "Drag  look around", "Scroll  zoom", "+ / -  speed of time", "Space  pause", "O  view from above", "Bksp  back to the start", "H  hide this", "Esc  back"]
PIT_HELP = ["P  look into the pit"]  # only where there is a sheer pit
SPEEDS = [1, 2, 4, 6, 8]
SHOT_S = 10.0


def blend(model, a, b, t):
    """Joint positions a share t of the way from a to b."""
    q = a + (b - a) * t
    for j in np.nonzero(model.jnt_type == 0)[0]:
        i = model.jnt_qposadr[j] + 3
        u, v = a[i : i + 4], b[i : i + 4]
        w = u * (1 - t) + v * t * (1 if u @ v >= 0 else -1)
        q[i : i + 4] = w / max(np.linalg.norm(w), 1e-9)
    return q


class Show:
    """A running mission and the camera on it. Knows nothing about windows, so it can be tested without one."""

    help = HELP

    def __init__(self, policy, terrain="cave", seed=0, difficulty=0.4, n_roverlings=4, coordinate=True, charge=1.0, sun_elevation=12.0, speed=4, size=64, cave_only=None, directives=None, body=None, site=None):
        """site is the (world, start) that seed stands for, if it has been made already."""
        from .bodies import resolve_body

        self.policy, self.terrain, self.difficulty, self.size = policy, terrain, difficulty, size
        self.body = resolve_body(body)
        self.n, self.coordinate, self.charge, self.sun_elevation, self.cave_only, self.directives = n_roverlings, coordinate, charge, sun_elevation, cave_only, directives
        self.speed, self.paused = speed, False
        self.focus, self.mode = 0, "auto"  # auto, follow, above or pit
        self.wants_new, self.nudge = False, 0
        self.az, self.el, self.dist = 0.5, 0.35, 1.0
        self.load(seed, site)

    def load(self, seed, site=None):
        self.seed = seed
        self.world, start = site or mission_world(self.terrain, seed, self.difficulty, self.size, body=self.body)
        self.start, self.diagnosis = start, None
        self.sun = direction(np.degrees(start[2]) + 140, self.sun_elevation)
        self.mission = Mission([self.world], [start], self.policy, self.n, self.coordinate, self.sun, self.charge, seed, cave_only=self.cave_only, directives=self.directives, body=self.body)
        self.journal = Journal(self.world.name)
        self.scene = self.mission.sim.scene
        self.renderer, self.panel = Renderer(self.scene, self.world, body=self.body), None
        self.trails = deque(maxlen=400)
        self.recorder = blackbox.Recorder(self.mission)
        self.box = self.recorder.box
        self.mission.step()
        self.recorder.add()
        self.now = self.before = self.mission.snapshot()
        self.seen, self.clock = self.mission.frontier_overlay(), self.now["t"]
        self.tape = Tape(self.world, dict(terrain=self.terrain, seed=seed, difficulty=self.difficulty, size=self.size, crew=self.n,
                                          sun_elevation=self.sun_elevation, body=self.body.to_dict()))
        self.tape.notes, self.tape.box = self.mission.notes.events, self.box
        self.tape.add(self.now, self.seen)
        self._with_pit()
        self._reset_camera()

    def _with_pit(self, more=()):
        """Offer the keys for a sheer pit, if the world has one."""
        self.help = type(self).help
        if self.world.landing is not None:
            self.help = [*self.help[:-2], *PIT_HELP, *more, *self.help[-2:]]

    def _over_pit(self):
        """A place to look down into the pit from, and what to look at."""
        w = self.world
        y, x = np.nonzero(w.hole > 0.5)
        c, r, top = np.array([x.mean(), y.mean()]) * w.res, np.sqrt(len(x) / np.pi) * w.res, float(w.S[y, x].mean())
        a, far = self.az + np.pi, r * self.dist
        eye = np.array([c[0] + 1.3 * far * np.cos(a), c[1] + 1.3 * far * np.sin(a), top + 2.0 + 1.5 * far])
        return eye, np.array([*c, top - 0.9 * r])

    def _reset_camera(self):
        self.heading, self.cam, self.last_focus, self.shot_t, self.shot = None, None, None, 0.0, 0

    @property
    def messages(self):
        """The latest messages of the team, as (event, whether the rover has it)."""
        return inbox(self.tape.notes if self.tape else (), self.now["t"])

    @property
    def done(self):
        """Whether there is nothing left to happen."""
        return self.now["phase"] == 3 and all(s in TROUBLE + ("Finished",) for s in self.now["status"][1:])

    def advance(self, dt, budget=0.05):
        """Run the simulation for dt seconds of real time, but never spend more than budget seconds doing it."""
        if self.nudge and not self.done:
            self.paused = True
            for _ in range(self.nudge):  # none when it is negative, since a mission that runs cannot go back
                self._step()
            self.clock = self.now["t"]
        self.nudge = 0
        if self.paused or self.done:
            return
        self.clock += dt * self.speed
        t0 = time.perf_counter()
        while self.now["t"] < self.clock:
            if time.perf_counter() - t0 > budget:
                self.clock = self.now["t"]  # The computer cannot keep up, so slow down and stay smooth.
                break
            self._step()
            if self.done:
                self.clock = self.now["t"]
                break

    def _step(self):
        """One control step of the mission, recorded."""
        self.mission.step()
        self.recorder.add()
        self.journal.update([self.mission])
        self.before, self.now = self.now, self.mission.snapshot()
        if self.mission.t % 5 == 0:
            self.trails.append(self.now["pos"][:, :2])
        if self.mission.t % 10 == 0:
            self.seen = self.mission.frontier_overlay()
        self.tape.add(self.now, self.seen)

    def follow(self, robot):
        self.mode, self.focus = "follow", robot

    def view(self, size, dt=0.03, spp=2):
        """The 3D picture at this moment."""
        a, b = self.before, self.now
        t = float(np.clip(1 - (b["t"] - self.clock) / max(b["t"] - a["t"], 1e-6), 0, 1))
        qpos, pos = blend(self.scene.model, a["qpos"], b["qpos"], t), a["pos"] + (b["pos"] - a["pos"]) * t
        if self.mode == "auto":
            self.shot_t += dt
            if self.shot_t > SHOT_S or b["phase"] < 3 or self.focus == 0:
                self.shot, self.shot_t = self.shot + (self.shot_t > SHOT_S), 0.0
                self.focus = pick_shot(b, self.shot, self.focus)
        who = self.focus
        small = self.scene.specs[who].kind == "roverling"
        seat = (who, self.mode if self.mode in ("above", "pit") else None)
        cut, self.last_focus, lamp = seat != self.last_focus, seat, 0.0
        if self.mode == "above":
            c = self.world.size / 2
            eye, look, up, fov = np.array([c, c, self.world.S.max() + self.world.size * 0.95 * self.dist]), np.array([c, c, 0.0]), (0, 1, 0), 58.0
        elif self.mode == "pit":
            (eye, look), up, fov, lamp = self._over_pit(), (0, 0, 1), 65.0, 6000.0  # sunlight seldom gets to the bottom
        else:
            yaw = b["yaw"][who]
            turn = 0.0 if cut or self.heading is None else np.angle(np.exp(1j * (yaw - self.heading)))
            self.heading = yaw if cut or self.heading is None else self.heading + turn * min(dt * 1.5, 1.0)
            head = pos[who] + np.array([0, 0, 0.3 if small else 0.7])
            d = (2.2 if small else 6.0) * self.dist
            ang = self.heading + np.pi + self.az
            eye, _ = boom(self.world, head, d * np.array([np.cos(ang) * np.cos(self.el), np.sin(ang) * np.cos(self.el), np.sin(self.el)]))
            look, up, fov = pos[who] + [0, 0, 0.1 if small else 0.3], (0, 0, 1), 60.0
            if not cut and self.cam is not None:
                k = min(dt * 8.0, 1.0)
                eased = self.cam[0] + (eye - self.cam[0]) * k + (pos[who] - self.cam[2]) * (1 - k)
                eye = eased if is_open(self.world, eased) else eye
            if np.linalg.norm(eye - look) < 0.35:
                eye = look + np.array([-0.3 * np.cos(yaw), -0.3 * np.sin(yaw), 0.35])
            self.cam = (eye, look, pos[who].copy())
        return self.renderer(qpos, eye, look, self.sun, self.lamps(b), size, fov, spp, up=up, cut=cut, torch=lamp)

    def lamps(self, row):
        return lamps_on(row)

    def draw_panel(self, height):
        scale = height / HEIGHT
        if self.panel is None or self.panel.scale != scale:
            self.panel = Panel(self.world, self.n, scale, body=self.body)
        trails = np.array(self.trails) if self.trails else np.zeros((0, self.n + 1, 2))
        return self.panel.draw(self.now, self.seen, trails, self.focus)

    def draw_diagnosis(self, width, height):
        """The real cave, what each roverling believes, and what it is doing about it."""
        if self.diagnosis is None:
            self.diagnosis = Diagnosis(self.world, self.start, self.n)
        return self.diagnosis.draw(self, width, height)

    def caption(self):
        who = names(self.n)[self.focus]
        if self.mode == "above":
            who = "From above"
        elif self.mode == "auto":
            who += " (automatic camera)"
        if self.journal and self.journal.error:
            return f"Observation log unavailable · {self.journal.error}"
        return f"{who}    {'Paused' if self.paused else f'{self.speed}x speed'}    {self.body.name} · {self.world.name}"

    def key(self, name):
        """Act on a key. Returns False for keys it does not know."""
        i = SPEEDS.index(self.speed) if self.speed in SPEEDS else 2
        if name.isdigit() and int(name) <= self.n:
            self.follow(int(name))
        elif name == "a":
            self.mode, self.shot_t = "auto", SHOT_S
        elif name == "o":
            self.mode, self.dist = ("above", 1.0) if self.mode != "above" else ("follow", 1.0)
        elif name == "p" and self.world.landing is not None:
            self.mode, self.dist = ("pit", 1.0) if self.mode != "pit" else ("follow", 1.0)
        elif name == "space":
            self.paused = not self.paused
        elif name in ("up", "+", "="):
            self.speed = SPEEDS[min(i + 1, len(SPEEDS) - 1)]
        elif name in ("down", "-"):
            self.speed = SPEEDS[max(i - 1, 0)]
        elif name in (",", "."):
            self.nudge += 1 if name == "." else -1
        elif name == "n":
            self.wants_new = True
        else:
            return False
        return True


class Replay(Show):
    """A recorded mission, seen with the same free camera as a live one."""

    help = REPLAY_HELP

    def __init__(self, folder):
        self.info, self.rows, self.maps = load_tape(folder)
        self.box = blackbox.load(folder)
        i = self.info
        self.body = body_from_dict(i["body"])
        self.terrain, self.difficulty, self.size, self.n, self.seed = i["terrain"], i["difficulty"], i["size"], i["crew"], i["seed"]
        self.world, start = mission_world(self.terrain, self.seed, self.difficulty, self.size, body=self.body)
        self.start, self.diagnosis = start, None
        if fingerprint(self.world) != i["fingerprint"]:
            raise ValueError("This run was recorded on terrain that the generator no longer makes.")
        self.sun = direction(np.degrees(start[2]) + 140, i["sun_elevation"])
        self.scene = build_scene(True, self.n, gravity=self.body.gravity_m_s2)
        self.renderer, self.panel, self.tape = Renderer(self.scene, self.world, body=self.body), None, None
        self.journal = None
        self.speed, self.paused, self.wants_new, self.nudge = 4, False, False, 0
        self.focus, self.mode = 0, "auto"
        self.az, self.el, self.dist = 0.5, 0.35, 1.0
        self.times = np.array([r["t"] for r in self.rows])
        self._with_pit()
        self._reset_camera()
        self.seek(0.0)

    @property
    def messages(self):
        return inbox(self.info.get("notes", ()), self.now["t"])

    @property
    def length(self):
        return float(self.times[-1])

    @property
    def done(self):
        return self.clock >= self.length

    def seek(self, t):
        self.clock = float(np.clip(t, self.times[0], self.length))
        k = int(np.searchsorted(self.times, self.clock))
        self.now, self.before = self.rows[k], self.rows[max(k - 1, 0)]
        self.seen = self.maps.at(self.clock)
        self.trails = [r["pos"][:, :2] for r in self.rows[max(k - 2000, 0) : k + 1 : 5]]

    def advance(self, dt, budget=0.05):
        if self.nudge:
            self.paused = True
            k = int(np.searchsorted(self.times, self.clock)) + self.nudge
            self.nudge = 0
            self.seek(self.times[min(max(k, 0), len(self.times) - 1)])
        if not self.paused and not self.done:
            self.seek(self.clock + dt * self.speed)

    def caption(self):
        return super().caption() + "    Replay"

    def key(self, name):
        if name in ("left", "right"):
            self.seek(self.clock + (10 if name == "right" else -10))
            return True
        if name == "space" and self.done:
            self.seek(0.0)
            self.paused = False
            return True
        return name != "n" and super().key(name)


class Ride(Show):
    """One robot, driven by hand."""

    help = RIDE_HELP

    def __init__(self, terrain="cave", seed=0, difficulty=0.4, size=64, body=None, rover=False, site=None):
        self.rover, self.held = rover, set()
        super().__init__(None, terrain, seed, difficulty, 0, speed=2, size=size, body=body, site=site)
        self.mode, self.az = "follow", 0.0

    def load(self, seed, site=None):
        self.seed = seed
        self.world, start = site or mission_world(self.terrain, seed, self.difficulty, self.size, body=self.body)
        self.sun = direction(np.degrees(start[2]) + 140, self.sun_elevation)
        self.scene = build_scene(self.rover, 0 if self.rover else 1, gravity=self.body.gravity_m_s2)
        self.sim = Sim(self.scene, [self.world], 1, body=self.body)
        self.start = torch.as_tensor(np.asarray(start, np.float32)).reshape(1, 3)
        self.renderer, self.panel, self.tape = Renderer(self.scene, self.world, body=self.body), None, None
        self._with_pit(["L  go to the floor of the pit"])
        self._restart()

    def _restart(self, at=None):
        self.sim.reset([0], [0], self.start if at is None else at)
        self.ticks = 0
        self.now = self.before = self._look()
        self.clock = self.now["t"]
        self._reset_camera()

    def _look(self):
        p, q = self.sim.pose()
        n = lambda v: v[0].cpu().numpy().copy()
        return dict(t=self.ticks * self.sim.control_dt, qpos=n(self.sim.qpos), pos=n(p), yaw=n(yaw_of(q)), phase=3)

    @property
    def done(self):
        return False

    def command(self):
        """(forward speed, turn rate) for the keys that are down."""
        on = lambda *k: float(any(x in self.held for x in k))
        spec = self.scene.specs[0]
        ahead, left = on("w", "up") - on("s", "down"), on("a", "left") - on("d", "right")
        return ahead * spec.max_speed, left * spec.max_yaw_rate * 0.7

    def advance(self, dt, budget=0.05):
        if self.paused:
            return
        self.clock += dt * self.speed
        t0 = time.perf_counter()
        while self.now["t"] < self.clock:
            if time.perf_counter() - t0 > budget:
                self.clock = self.now["t"]
                break
            self.sim.step(torch.tensor(self.command(), dtype=torch.float32, device=self.sim.tdev).view(1, 1, 2))
            self.ticks += 1
            self.before, self.now = self.now, self._look()

    def lamps(self, row):
        """The lamps come on under a roof."""
        w, p = self.world, row["pos"][0]
        x, y = np.clip((p[:2] / w.res).astype(int), 0, len(w.S) - 1)
        return [bool(w.hole[y, x] < 0.5 and p[2] < w.C[y, x] and w.C[y, x] - w.F[y, x] > 0.5)]

    def draw_panel(self, height):
        return None

    def caption(self):
        a, b = self.before, self.now
        v = np.linalg.norm(b["pos"][0] - a["pos"][0]) / max(b["t"] - a["t"], 1e-6)
        far = np.linalg.norm(b["pos"][0, :2] - self.start[0, :2].numpy())
        state = "Paused" if self.paused else f"{v:.1f} m/s"
        return f"{'Rover' if self.rover else 'Roverling'}    {state}    {far:.0f} m from the start    {self.speed}x time    {self.body.name}"

    def key(self, name):
        i = SPEEDS.index(self.speed)
        if name in ("+", "="):
            self.speed = SPEEDS[min(i + 1, 2)]
        elif name == "-":
            self.speed = SPEEDS[max(i - 1, 0)]
        elif name == "space":
            self.paused = not self.paused
        elif name == "o":
            self.mode, self.dist = ("above", 1.0) if self.mode != "above" else ("follow", 1.0)
        elif name == "p" and self.world.landing is not None:
            self.mode, self.dist = ("pit", 1.0) if self.mode != "pit" else ("follow", 1.0)
        elif name == "l" and self.world.landing is not None:
            self._restart(torch.tensor([[*self.world.landing.tolist(), float(self.start[0, 2])]]))
        elif name == "backspace":
            self._restart()
        else:
            return False
        return True


def overlay(show, width, height, scale, with_help):
    """Caption and key list, as a see-through layer over the 3D view."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d, p = ImageDraw.Draw(img), lambda v: int(v * scale)
    font, big = ImageFont.load_default(p(14)), ImageFont.load_default(p(17))
    text = "Building new terrain..." if show.wants_new else show.caption()
    d.rectangle([0, height - p(34), d.textlength(text, font=big) + p(28), height], fill=(0, 0, 0, 150))
    d.text((p(14), height - p(27)), text, font=big, fill=(240, 240, 240, 255))
    if with_help:
        d.rectangle([0, 0, p(250), p(20 + 21 * len(show.help))], fill=(0, 0, 0, 150))
        for i, line in enumerate(show.help):
            key, what = line.split("  ")
            d.text((p(12), p(10 + 21 * i)), key, font=font, fill=(255, 205, 120, 255))
            d.text((p(100), p(10 + 21 * i)), what, font=font, fill=(235, 235, 235, 255))
    return img
