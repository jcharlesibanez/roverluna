"""The window that `roverluna` opens: run an experiment in a cave you choose, drive a robot, or watch a past run.

The simulator takes seconds to import, so it is only imported by background jobs, and the window appears at once.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from .bodies import available_body_names, resolve_body
from .sites import mission_world
from .sun import direction
from .tape import tapes

RED, INK, SOFT, NIGHT = (229, 50, 45), (240, 238, 233), (172, 170, 178), (12, 12, 16)
PIXELS = [120_000, 180_000, 270_000, 400_000, 600_000, 900_000]  # ray traced per frame, then scaled up to the window
VIEW_MS = 24.0  # time to aim for per ray-traced frame
PANEL = 400 / 720  # width of the side panel for each unit of window height
UI = 810  # window height that sizes in this file are given for

PLACES = [("cave", "Lava tube"), ("hub-cave", "The great hub"), ("deep-cave", "Deep cave"), ("skylight-cave", "Skylight pit"), ("lola-cave", "Cave at the south pole"), ("surface", "Open ground"), ("lola", "South pole ground")]
SIZES = [(48, "48 m"), (64, "64 m"), (96, "96 m"), (128, "128 m")]
GROUND = [(0.15, "Smooth"), (0.4, "Uneven"), (0.7, "Rough"), (1.0, "Broken")]
CREW = [(k, f"{k} roverling{'s' * (k > 1)}") for k in (1, 2, 3, 4)]
VEHICLES = [(False, "Roverling"), (True, "Rover")]


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


# --------------------------------------------------------------------------- drawing


class Ink:
    """A see-through layer over the 3D view. Remembers what can be clicked."""

    def __init__(self, width, height):
        self.img, self.s, self.hits = Image.new("RGBA", (width, height), (0, 0, 0, 0)), height / UI, []
        self.d, self.w, self.h = ImageDraw.Draw(self.img), width / self.s, UI

    def text(self, x, y, words, size=18, fill=INK, anchor="la"):
        self.d.text((x * self.s, y * self.s), words, font=ImageFont.load_default(max(size * self.s, 6)), fill=fill, anchor=anchor)

    def box(self, x, y, w, h, fill, hit=None, outline=None, round_=10):
        s = self.s
        if fill or outline:  # Pillow draws a white outline when it is given neither
            self.d.rounded_rectangle([x * s, y * s, (x + w) * s, (y + h) * s], round_ * s, fill=fill, outline=outline, width=max(int(3 * s), 1))
        if hit is not None:
            self.hits.append(((x * s, y * s, (x + w) * s, (y + h) * s), hit))

    def paste(self, picture, x, y, w, h):
        self.img.paste(picture.convert("RGBA").resize((max(int(w * self.s), 1), max(int(h * self.s), 1))), (int(x * self.s), int(y * self.s)))

    def note(self, words, y=None):
        """A line of text in the middle, on a dark plate."""
        w = self.d.textlength(words, font=ImageFont.load_default(20 * self.s)) / self.s + 48
        y = self.h / 2 if y is None else y
        self.box(self.w / 2 - w / 2, y - 24, w, 48, (*NIGHT, 215))
        self.text(self.w / 2, y, words, 20, anchor="mm")

    def at(self, x, y):
        """What is at a point in pixels."""
        for (x0, y0, x1, y1), hit in reversed(self.hits):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return hit
        return None


class Layer:
    """An image drawn as a textured rectangle."""

    def __init__(self):
        from OpenGL import GL

        self.gl, self.tex, self.shape = GL, GL.glGenTextures(1), None

    def put(self, img):
        GL, a = self.gl, np.ascontiguousarray(img)
        kind = GL.GL_RGBA if a.shape[2] == 4 else GL.GL_RGB
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        if self.shape != a.shape:
            for k in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, k, GL.GL_LINEAR)
            for k in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, k, GL.GL_CLAMP_TO_EDGE)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, a.shape[1], a.shape[0], 0, kind, GL.GL_UNSIGNED_BYTE, a)
            self.shape = a.shape
        else:
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, a.shape[1], a.shape[0], kind, GL.GL_UNSIGNED_BYTE, a)

    def draw(self, x0, x1):
        """Fill the window's full height between x0 and x1, given as shares of its width."""
        if self.shape is None:
            return
        GL = self.gl
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glBegin(GL.GL_QUADS)
        for u, v in ((0, 1), (1, 1), (1, 0), (0, 0)):
            GL.glTexCoord2f(u, v)
            GL.glVertex2f(2 * (x0 + (x1 - x0) * u) - 1, 1 - 2 * v)
        GL.glEnd()


# --------------------------------------------------------------------------- places to choose from


class Cave:
    """One generated world, with a map of it and cameras that move by themselves."""

    def __init__(self, terrain, seed, difficulty, size, body, turn):
        """turn() waits for the graphics card."""
        from .render import Renderer

        self.body = resolve_body(body)
        self.site = self.world, self.start = mission_world(terrain, seed, difficulty, size, body=self.body)
        w, c = self.world, self.world.centerline
        with turn():
            self.renderer = Renderer([], w, body=self.body)
        self.sun = direction(np.degrees(self.start[2]) + 140, 12.0)
        self.tube = (w.hole < 0.5) & (w.C - w.F > 0.5)
        self.views = ["From above", "On the ground"] if c is None else ["The way in"] + ["The pit"] * (w.landing is not None) + ["Inside"] + ["The hub"] * bool(w.marks) + ["From above"]
        self.map = self._map()
        self.facts = f"{w.size:.0f} m wide"
        if c is not None:
            i = np.clip((c[:, :2] / w.res).astype(int), 0, len(w.S) - 1)
            inside = self.tube[i[:, 1], i[:, 0]]
            self.mouth = int(np.argmax(inside))
            path = c[self.mouth :]
            along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))])
            self.length = float(along[-1])
            self.along = np.arange(0, self.length, 0.5)
            xy = np.stack([np.interp(self.along, along, path[:, k]) for k in (0, 1)], 1)
            j = np.clip((xy / w.res).astype(int), 0, len(w.S) - 1)
            z = w.F[j[:, 1], j[:, 0]] + 1.2
            self.path = gaussian_filter1d(np.column_stack([xy, z]), 3.0, axis=0, mode="nearest")
            self.facts = f"{self.length:.0f} m of main tube, {self.tube.sum() * w.res**2:,.0f} sq m of cave floor"

    def _ground(self, x, y):
        w = self.world
        i, j = np.clip((np.array([y, x]) / w.res).astype(int), 0, len(w.S) - 1)
        return float(w.ground[i, j])

    def _map(self, n=420):
        """The world from above, with the cave showing through in blue."""
        w = self.world
        at = ((np.arange(n) + 0.5) / n * len(w.S)).astype(int)
        at = np.ix_(at[::-1], at)

        def lit(z):
            gy, gx = np.gradient(z, w.res)
            return np.clip(0.45 - 0.5 * gx - 0.3 * gy, 0.08, 1)[at][..., None]

        tint = np.array(self.body.appearance.surface_rgb, float)
        img = lit(w.ground) * 170 * tint / tint.mean()
        img = np.where(self.tube[at][..., None], 0.2 * img + lit(w.F) * np.array([110, 175, 255]), img)
        img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(img)
        for name, x, y in w.marks:
            at_ = (float(np.clip(x / w.size * n, 45, n - 45)), n - y / w.size * n)
            d.text(at_, name.removeprefix("The "), font=ImageFont.load_default(19), fill=(255, 255, 255), stroke_width=3, stroke_fill=(10, 14, 24), anchor="mm")
        x, y = self.start[0] / w.size * n, n - self.start[1] / w.size * n
        d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=RED, outline=(255, 255, 255), width=2)
        return img

    def picture(self, view, t, size, cut):
        """The world from one of its views, t seconds after the camera started to move."""
        w, lamp, fov = self.world, 0.0, 60.0
        if view == "Inside":
            reach = max(self.length - 6.0, 1.0)
            s = min(t * 2.5 % (reach + 4.0), reach)
            at = lambda q: np.array([np.interp(q, self.along, self.path[:, k]) for k in range(3)])
            eye, target, lamp, fov = at(s), at(s + 4.0) - [0, 0, 0.25], 1500.0, 85.0
        elif w.landing is not None and view in ("The way in", "The pit"):
            y, x = np.nonzero(w.hole > 0.5)
            c, r, top = np.array([x.mean(), y.mean()]) * w.res, np.sqrt(len(x) / np.pi) * w.res, float(w.S[y, x].mean())
            a = self.start[2] + np.pi + 0.8 * np.sin(0.1 * t)
            # Over the rim, or from the floor up to the sky.
            if view == "The way in":
                eye, target = np.array([c[0] + 1.8 * r * np.cos(a), c[1] + 1.8 * r * np.sin(a), top + 1.4 * r]), np.array([*c, top - 0.6 * r])
            else:
                eye = np.array([*w.landing, self._ground(*w.landing) + 1.3])
                target = np.array([*(c - 0.6 * r * np.array([np.cos(a), np.sin(a)])), eye[2] + 5.0])
                fov = 85.0
            lamp = 6000.0
        elif view == "The hub":
            x, y = w.marks[0][1:]
            z = float(w.F[int(y / w.res), int(x / w.res)])
            a = 0.12 * t
            eye, target = np.array([x + 4 * np.cos(a), y + 4 * np.sin(a), z + 2.6]), np.array([x - 8 * np.cos(a), y - 8 * np.sin(a), z + 1.6])
            lamp, fov = 6000.0, 85.0
        elif view == "From above":
            target = np.array([w.size / 2, w.size / 2, 0.0])
            a = 0.06 * t - 1.6
            eye = target + 0.95 * w.size * np.array([np.cos(a) * 0.7, np.sin(a) * 0.7, 0.7])
        else:
            target = self.start.astype(float).copy()
            if view == "The way in":
                target[:2] = w.centerline[self.mouth // 2, :2]
            target[2] = self._ground(*target[:2]) + 0.8
            a = self.start[2] + np.pi + 0.8 * np.sin(0.1 * t)
            eye = target + np.array([np.cos(a) * 19, np.sin(a) * 19, 8.0])
            eye[2] = max(eye[2], self._ground(*eye[:2]) + 1.5)
        return self.renderer([], eye, target, self.sun, None, size, fov, 3, cut=cut, torch=lamp)


class Caves:
    """The cave on show, and the ones before and after it. They are made in the background, the next one ahead of time."""

    def __init__(self, app):
        self.app, self.made, self.failed, self.job = app, {}, {}, None
        self.seeds, self.k = [self._seed()], 0
        self.pick = dict(place="cave", body="moon", size=128, ground=0.4, crew=4, rover=False)
        self.view, self.t, self.last = 0, 0.0, None

    @staticmethod
    def _seed():
        return int(np.random.default_rng().integers(1_000_000))

    def key(self, k=None):
        p = self.pick
        return p["place"], self.seeds[self.k if k is None else k], p["ground"], p["size"], p["body"]

    @property
    def cave(self):
        return self.made.get(self.key())

    @property
    def error(self):
        return self.failed.get(self.key())

    def turn(self, step):
        self.k = max(self.k + step, 0)
        while len(self.seeds) < self.k + 2:
            self.seeds.append(self._seed())

    def tick(self, ahead):
        """Collect a finished cave and start on the next one that is needed."""
        if self.job and self.job[1].done():
            key, job = self.job
            self.job = None
            if job.exception():
                self.failed[key] = str(job.exception()) or type(job.exception()).__name__
            else:
                self.made[key] = job.result()
                for old in [k for k in self.made if k not in (key, self.key())][:-6]:
                    del self.made[old]
        if self.job is None:
            self.turn(0)
            for key in [self.key()] + [self.key(self.k + 1)] * ahead:
                if key not in self.made and key not in self.failed:
                    self.job = key, self.app.background(lambda key=key: Cave(*key, self.app.gpu_turn))
                    break

    def retry(self):
        self.failed.pop(self.key(), None)

    def picture(self, size, dt):
        cave = self.cave
        if cave is None:
            return None
        view = cave.views[self.view % len(cave.views)]
        cut = self.last != (cave, view)
        self.t = 0.0 if cut else self.t + dt
        self.last = cave, view
        return cave.picture(view, self.t, size, cut)


# --------------------------------------------------------------------------- screens


class Screen:
    """One page of the window. state() says what draw() depends on, so that it is only drawn again when that changes."""

    panel = False
    diagnosing = False  # whether the diagnosis view takes the right half of the window

    def __init__(self, app):
        self.app = app

    def tick(self, dt): ...
    def picture(self, size, dt): ...
    def state(self): ...
    def draw(self, ink): ...
    def key(self, name): ...
    def click(self, hit): ...
    def hover(self, hit): ...
    def hover_side(self, spot): ...
    def drag(self, dx, dy): ...
    def scroll(self, dy): ...
    def close(self): ...


class Home(Screen):
    ITEMS = [("Run an experiment", "Choose a cave and watch the team explore it"), ("Drive", "Take a roverling or the rover into a cave yourself"),
             ("Past experiments", "Watch any run again, from any side")]

    def __init__(self, app):
        super().__init__(app)
        self.on = 0

    def tick(self, dt):
        self.app.caves.tick(False)

    def picture(self, size, dt):
        self.app.caves.view = 0
        return self.app.caves.picture(size, dt)

    def state(self):
        return self.on, self.app.caves.cave is None

    def draw(self, ink):
        ink.d.rectangle([0, 0, ink.img.width, ink.img.height], fill=(*NIGHT, 70))
        x, y, a = 90, 96, 54
        for line in ([(x, y), (x + a, y), (x + a, y + a), (x, y + a), (x, y)], [(x + a, y), (x, y + a)]):
            ink.d.line([(p * ink.s, q * ink.s) for p, q in line], fill=RED, width=max(int(6 * ink.s), 1), joint="curve")
        ink.text(170, y + a / 2, "roverluna", 54, anchor="lm")
        for i, (name, what) in enumerate(self.ITEMS):
            on, y = i == self.on, 330 + 124 * i
            ink.box(90, y, 560, 106, (*RED, 235) if on else (*NIGHT, 190), hit=i)
            ink.text(118, y + 20, name, 30)
            ink.text(118, y + 64, what, 18, (255, 226, 222) if on else SOFT)

    def key(self, name):
        if name in ("up", "down"):
            self.on = (self.on + (1 if name == "down" else -1)) % 3
        elif name in ("1", "2", "3"):
            self.click(int(name) - 1)
        elif name == "enter":
            self.click(self.on)

    def hover(self, hit):
        self.on = self.on if hit is None else hit

    def click(self, hit):
        self.on = hit
        self.app.push(Past(self.app) if hit == 2 else Choose(self.app, drive=hit == 1))


class Choose(Screen):
    """Flip through caves in 3D and set up the run."""

    def __init__(self, app, drive=False):
        super().__init__(app)
        self.drive, self.on = drive, 0
        bodies = []
        for name in available_body_names():
            try:
                bodies.append((name, resolve_body(name).name))
            except (ValueError, OSError):
                continue  # a custom body whose file is broken
        self.rows = [("place", "Place", PLACES), ("body", "World", bodies), ("size", "Size", SIZES), ("ground", "Ground", GROUND),
                     ("rover", "Robot", VEHICLES) if drive else ("crew", "Team", CREW)]

    def tick(self, dt):
        self.app.caves.tick(True)

    def picture(self, size, dt):
        return self.app.caves.picture(size, dt)

    def state(self):
        c = self.app.caves
        return self.on, c.key(), c.view, c.error, c.cave is None and int(time.time() * 3) % 4, tuple(c.pick.values())

    def _value(self, name, options):
        return [v for v, _ in options].index(self.app.caves.pick[name])

    def draw(self, ink):
        c = self.app.caves
        cave, x, wide = c.cave, ink.w - 400, 372
        ink.box(x - 20, 16, wide + 32, ink.h - 32, (*NIGHT, 225))
        ink.text(x, 34, "Drive in this cave" if self.drive else "Choose a cave", 26)
        if cave:
            ink.paste(cave.map, x + 40, 78, wide - 88, wide - 88)
            ink.text(x, 372, cave.facts, 15, SOFT)
        else:
            ink.box(x, 78, wide - 8, wide - 88, (30, 30, 38, 255))
            ink.text(x + wide / 2, 220, "" if c.error else "Making the cave" + "." * (int(time.time() * 3) % 4), 18, SOFT, "mm")
        self._row(ink, 0, x, 404, wide, "Cave", f"No. {c.seeds[c.k]}")
        for i, (name, label, options) in enumerate(self.rows, 1):
            self._row(ink, i, x, 404 + 46 * i, wide, label, options[self._value(name, options)][1])
        ink.box(x, 700, wide - 8, 66, (*RED, 255) if cave else (70, 50, 52, 255), hit="go")
        ink.text(x + wide / 2 - 4, 733, "Drive" if self.drive else "Start the experiment", 24, INK if cave else SOFT, "mm")
        views = cave.views if cave else []
        for i, name in enumerate(views):
            on = i == c.view % len(views)
            ink.box(24 + 156 * i, 24, 146, 42, (*INK, 235) if on else (*NIGHT, 190), hit=("view", i))
            ink.text(24 + 156 * i + 73, 45, name, 17, NIGHT if on else INK, "mm")
        for px, step, points in ((56, -1, ((14, -22), (-12, 0), (14, 22))), (x - 72, 1, ((-14, -22), (12, 0), (-14, 22)))):
            if step < 0 and c.k == 0:
                continue
            ink.box(px - 32, ink.h / 2 - 44, 64, 88, (*NIGHT, 190), hit=("cave", step))
            ink.d.line([((px + a) * ink.s, (ink.h / 2 + b) * ink.s) for a, b in points], fill=INK, width=max(int(5 * ink.s), 1), joint="curve")
        ink.text(24, ink.h - 34, "Arrows: choose     Tab: other view     Enter: start     Esc: back", 15, INK)
        if c.error:
            ink.note(c.error)

    def _row(self, ink, i, x, y, wide, label, value):
        on = i == self.on
        ink.box(x - 8, y, wide + 8, 42, (46, 46, 56, 255) if on else None, hit=("row", i, 1), round_=6)
        ink.text(x + 4, y + 21, label, 17, INK if on else SOFT, "lm")
        ink.text(x + 230, y + 21, value, 17, anchor="mm")
        for px, step, sign in ((x + 108, -1, "‹"), (x + 352, 1, "›")):
            ink.text(px, y + 19, sign, 26, RED if on else SOFT, "mm")
            ink.box(px - 16, y, 32, 42, None, hit=("row", i, step))

    def change(self, i, step):
        c = self.app.caves
        if i == 0:
            return c.turn(step)
        name, _, options = self.rows[i - 1]
        c.pick[name] = options[(self._value(name, options) + step) % len(options)][0]
        c.retry()

    def key(self, name):
        if name in ("up", "down"):
            self.on = (self.on + (1 if name == "down" else -1)) % (len(self.rows) + 1)
        elif name in ("left", "right"):
            self.change(self.on, 1 if name == "right" else -1)
        elif name in ("tab", "v"):
            self.app.caves.view += 1
        elif name == "enter":
            self.go()

    def hover(self, hit):
        if isinstance(hit, tuple) and hit[0] == "row":
            self.on = hit[1]

    def click(self, hit):
        if hit == "go":
            self.go()
        elif hit[0] == "view":
            self.app.caves.view = hit[1]
        elif hit[0] == "cave":
            self.app.caves.turn(hit[1])
        else:
            self.on = hit[1]
            self.change(*hit[1:])

    def go(self):
        c = self.app.caves
        if c.cave is None:
            return
        (terrain, seed, rough, size, body), site, p = c.key(), c.cave.site, dict(c.pick)

        def make():
            from .watch import Ride, Show

            if self.drive:
                return Ride(terrain, seed, rough, size, body, p["rover"], site)
            return Show(self.app.policy(), terrain, seed, rough, p["crew"], size=size, body=body, site=site)

        self.app.push(Spectate(self.app, make, "Getting the robots ready"))


class Past(Screen):
    """Pictures of the experiments that were run, newest first."""

    COLS, ROWS = 3, 2

    def __init__(self, app):
        super().__init__(app)
        self.folders, self.on, self.cards = tapes(), 0, {}

    def picture(self, size, dt):
        return self.app.caves.picture(size, dt)

    def state(self):
        return self.on

    def _card(self, folder):
        if folder not in self.cards:
            info = json.loads((folder / "info.json").read_text())
            path = folder / "picture.jpg"
            picture = Image.open(path).convert("RGB") if path.exists() else None
            place = dict(PLACES).get(info["terrain"], info["terrain"])
            when = datetime.fromisoformat(info["when"])
            self.cards[folder] = picture, f"{place}, {info['body']['name']}", f"{100 * info['explored']:.0f}% explored in {clock(info['seconds'])}", f"{when:%d %b %H:%M}"
        return self.cards[folder]

    def draw(self, ink):
        ink.d.rectangle([0, 0, ink.img.width, ink.img.height], fill=(*NIGHT, 215))
        ink.text(60, 44, "Past experiments", 34)
        if not self.folders:
            ink.note("Nothing here yet. Every experiment you run is kept, and shows up here.")
            return
        each = self.COLS * self.ROWS
        first = self.on // each * each
        gap, w, h = 24, (ink.w - 120 - 24 * (self.COLS - 1)) / self.COLS, 310
        for k, folder in enumerate(self.folders[first : first + each]):
            i, x, y = first + k, 60 + (w + gap) * (k % self.COLS), 112 + (h + gap) * (k // self.COLS)
            picture, name, result, when = self._card(folder)
            ink.box(x, y, w, h, (30, 30, 38, 255), hit=i, outline=RED if i == self.on else None)
            if picture:
                pw, ph = picture.size
                want = (w - 12) / (h - 88)
                cw, ch = min(pw, ph * want), min(ph, pw / want)
                ink.paste(picture.crop(((pw - cw) / 2, (ph - ch) / 2, (pw + cw) / 2, (ph + ch) / 2)), x + 6, y + 6, w - 12, h - 88)
            ink.text(x + 16, y + h - 70, name, 20)
            ink.text(x + 16, y + h - 38, result, 16, SOFT)
            ink.text(x + w - 16, y + h - 38, when, 16, SOFT, "ra")
        pages = (len(self.folders) - 1) // each + 1
        ink.text(ink.w - 60, 56, f"Page {first // each + 1} of {pages}" if pages > 1 else "", 18, SOFT, "ra")

    def key(self, name):
        step = {"left": -1, "right": 1, "up": -self.COLS, "down": self.COLS}.get(name)
        if step and self.folders:
            self.on = min(max(self.on + step, 0), len(self.folders) - 1)
        elif name == "enter" and self.folders:
            self.click(self.on)

    def hover(self, hit):
        self.on = self.on if hit is None else hit

    def scroll(self, dy):
        if self.folders:
            self.on = min(max(self.on - int(np.sign(dy)) * self.COLS * self.ROWS, 0), len(self.folders) - 1)

    def click(self, hit):
        folder = self.folders[hit]

        def make():
            from .watch import Replay

            return Replay(folder)

        self.app.push(Spectate(self.app, make, "Loading the run"))


class Spectate(Screen):
    """A show in the window: a live experiment, a replay, or a robot you drive."""

    def __init__(self, app, make, doing):
        super().__init__(app)
        self.show, self.doing, self.error, self.help, self.last = None, doing, None, True, None
        self.chat = True  # whether to show messages
        self.job = app.background(make, gpu=True)
        self.fresh = False  # whether the job is new terrain for the show there is
        self.over = None  # where the mouse is in the side panel

    @property
    def panel(self):
        return self.show is not None and not self.error and (self.show.tape is not None or hasattr(self.show, "rows"))

    def tick(self, dt):
        if self.job:
            if not self.job.done():
                return
            job, self.job = self.job, None
            if job.exception():
                self.error = f"{job.exception()}" or type(job.exception()).__name__
                return
            if self.fresh:
                self.show.wants_new = self.fresh = False
            else:
                self.show = job.result()
        if self.show is None or self.error:
            return
        if self.show.wants_new:
            self.save()
            self.fresh = True
            self.job = self.app.background(lambda: self.show.load(Caves._seed()), gpu=True)
            return
        if hasattr(self.show, "held"):
            self.show.held = self.app.held
        self.show.advance(dt, budget=0.015)  # about one step of physics, so that the picture stays smooth

    def picture(self, size, dt):
        if self.show is None or self.job or self.error:
            return None
        self.last = self.show.view(size, dt)
        return self.last

    def side(self, width, height):
        if self.job:
            return None
        if not self.diagnosing:
            return self.show.draw_panel(height)
        if self.show.diagnosis is not None:
            self.show.diagnosis.mouse = self.over
        return self.show.draw_diagnosis(width, height)

    def state(self):
        s = self.show
        if s is None or self.job or self.error:
            return self.error, int(time.time() * 3) % 4
        return s.caption(), self.diagnosing, self.help, self.chat and [(e["text"], ok) for e, ok in s.messages], s.done, round(s.clock) if hasattr(s, "rows") else None

    def draw(self, ink):
        s = self.show
        if self.error:
            return ink.note(self.error + "    (Esc to go back)")
        if s is None or self.job:
            return ink.note(("Making new terrain" if self.fresh else self.doing) + "." * (int(time.time() * 3) % 4))
        from .watch import overlay

        wide = self.app.edge() / ink.s
        ink.img.paste(overlay(s, int(wide * ink.s), ink.img.height, ink.s, self.help), (0, 0))
        if self.chat and s.messages:
            self._messages(ink, s.messages, ink.h - (90 if hasattr(s, "rows") else 50), min(740, wide - 28))
        if hasattr(s, "rows"):
            ink.box(24, ink.h - 62, wide - 48, 8, (90, 90, 100, 220), round_=4)
            ink.box(24, ink.h - 62, max((wide - 48) * s.clock / s.length, 8), 8, (*RED, 255), round_=4)
            ink.box(24, ink.h - 74, wide - 48, 32, None, hit="seek")
        elif s.done and s.tape is not None:
            t, share = s.now["t"], s.now["explored"][0]
            ink.box(wide / 2 - 250, 300, 500, 170, (*NIGHT, 230))
            ink.text(wide / 2, 344, f"{100 * share:.0f}% explored in {clock(t)}", 32, anchor="mm")
            ink.text(wide / 2, 388, "The team is done. This run is kept under Past experiments.", 16, SOFT, "mm")
            ink.box(wide / 2 - 110, 412, 220, 44, (*RED, 255), hit="again")
            ink.text(wide / 2, 434, "Choose another cave", 18, anchor="mm")

    def _messages(self, ink, messages, bottom, wide):
        """What the roverlings wrote, and whether it has reached the rover yet."""
        from .panel import COLORS

        top = bottom - 42 - 25 * len(messages)
        ink.box(14, top, wide, bottom - top, (*NIGHT, 190))
        ink.text(28, top + 9, "Messages from the team", 14, SOFT)
        for i, (e, received) in enumerate(messages):
            y = top + 33 + 25 * i
            ink.text(28, y, clock(e["time_s"]), 14, SOFT)
            ink.text(70, y, f"Roverling {e['scout']}", 14, COLORS[e["scout"] - 1] if received else SOFT)
            words, room = e["text"], (wide - 158 - (68 if received else 118)) * ink.s
            font = ImageFont.load_default(14 * ink.s)
            while words and font.getlength(words) > room:
                words = words[:-2].rstrip(". …") + "…" if len(words) > 2 else ""
            ink.text(158, y, words, 14, INK if received else SOFT)
            ink.text(wide, y, "Received" if received else "Waiting for radio", 13, (120, 210, 130) if received else (235, 170, 80), "ra")

    def key(self, name):
        if name == "h":
            self.help = not self.help
        elif name == "m":
            self.chat = not self.chat
        elif name == "d" and self.panel:
            self.diagnosing = not self.diagnosing
        elif self.show and not self.job:
            if name == "enter" and self.show.done and self.show.tape is not None:
                self.app.back()
            else:
                known = self.show.key(name)
                if known and name.isdigit() and self.diagnosing and self.show.diagnosis is not None:
                    self.show.diagnosis.scout = int(name) or None

    def hover_side(self, spot):
        self.over = spot

    def click(self, hit):
        if hit == "again":
            self.app.back()
        elif hit == "seek":
            wide = self.app.edge() / self.app.size[1] * UI
            self.show.seek(self.show.length * (self.app.mouse[0] / self.app.size[1] * UI - 24) / (wide - 48))

    def click_side(self, x, y):
        """x and y are pixels in the panel."""
        if self.diagnosing:
            scout = self.show.diagnosis.click(x, y) if self.show.diagnosis is not None else False
            if scout:
                self.show.follow(scout)
            return
        row = self.show.panel.row_at(y) if self.show.panel else None
        if row is not None:
            self.show.follow(row)

    def drag(self, dx, dy):
        s = self.show
        if s and s.mode != "above":
            s.az -= dx * 0.006
            s.el = float(np.clip(s.el + dy * 0.005, -0.1, 1.5))

    def scroll(self, dy):
        if self.diagnosing and self.over is not None and self.show.diagnosis is not None:
            self.show.diagnosis.scroll(dy)
        elif self.show:
            self.show.dist = float(np.clip(self.show.dist * 0.9**dy, 0.35, 6.0))

    def save(self):
        if self.show is not None and self.show.tape is not None:
            self.show.tape.save(self.last)

    def close(self):
        if not self.fresh:
            self.save()


# --------------------------------------------------------------------------- window


class App:
    def __init__(self, policy_path):
        self.policy_path, self._policy = policy_path, None
        self.gpu = threading.Lock()  # one thread at a time starts up or draws
        self.waiting, self.pool = [], ThreadPoolExecutor(2)
        self.caves, self.screens = Caves(self), [Home(self)]
        self.held, self.mouse, self.size = set(), (0.0, 0.0), (1440, 810)
        self.ink, self.look, self.dragging = None, None, None
        self.quality, self.view_ms, self.side_t = 3, VIEW_MS, 0.0

    # -- for the screens

    def background(self, fn, gpu=False):
        """Run fn away from the window. With gpu, the 3D view stands still meanwhile."""

        def run():
            if not gpu:
                return fn()
            with self.gpu_turn():
                return fn()

        return self.pool.submit(run)

    @contextmanager
    def gpu_turn(self):
        self.waiting.append(1)  # so that the window does not take the card again first
        try:
            with self.gpu:
                yield
        finally:
            self.waiting.pop()

    def policy(self):
        if self._policy is None:
            import warp as wp

            from .ppo import load

            if not self.policy_path.exists():
                raise FileNotFoundError(f"No driver at {self.policy_path}. Train one with: roverluna train")
            self._policy = load(self.policy_path, "cuda:0" if wp.is_cuda_available() else "cpu")
        return self._policy

    @property
    def screen(self):
        return self.screens[-1]

    def push(self, screen):
        self.screens.append(screen)
        self.look = None

    def back(self):
        """Leave the screen. False on the first one."""
        if len(self.screens) == 1:
            return False
        self.screens.pop().close()
        self.look = None
        return True

    # -- what the user does. Points are in pixels.

    def press(self, name):
        if name == "escape":
            return self.back()
        self.screen.key(name)
        self.side_t = 0.0
        return True

    def edge(self):
        """Where the 3D view ends and the side panel begins."""
        w, h = self.size
        return w - int(min(max(w / 2, 0.85 * h), 0.7 * w) if self.screen.diagnosing else min(PANEL * h, w / 2)) * bool(self.screen.panel)

    def point(self, x, y):
        self.mouse = (x, y)
        if self.dragging:
            self.screen.drag(x - self.dragging[0], y - self.dragging[1])
            self.dragging = (x, y)
        elif self.ink:
            self.screen.hover(self.ink.at(x, y))
            self.screen.hover_side((x - self.edge(), y) if x >= self.edge() else None)

    def button(self, down):
        self.dragging = None
        if not down:
            return
        x, y = self.mouse
        hit = self.ink.at(x, y) if self.ink else None
        if hit is not None:
            self.screen.click(hit)
        elif x < self.edge():
            self.dragging = (x, y)
        else:
            self.screen.click_side(x - self.edge(), y)
            self.side_t = 0.0

    # -- one frame

    def frame(self, dt):
        """Move on by dt seconds. Returns new images for the (view, side panel, top layer), None for those that stay."""
        screen, now = self.screen, time.perf_counter()
        view = side = top = None
        # A background job may be using the graphics card. Then the last picture stays.
        if not self.waiting and self.gpu.acquire(blocking=False):
            try:
                screen.tick(dt)
                w, h = max(self.edge(), 8), self.size[1]
                shrink = min(1.0, (PIXELS[self.quality] / (w * h)) ** 0.5)
                t = time.perf_counter()
                view = screen.picture((max(int(w * shrink), 8), max(int(h * shrink), 8)), dt)
                if view is not None:
                    self._adapt(1000 * (time.perf_counter() - t))
                if screen.panel and now - self.side_t > (0.2 if screen.diagnosing else 0.12):
                    side, self.side_t = screen.side(self.size[0] - w, h), now
            finally:
                self.gpu.release()
        look = (screen, self.size, screen.state())
        if look != self.look:
            self.look, self.ink = look, Ink(*self.size)
            screen.draw(self.ink)
            top = np.asarray(self.ink.img)
        return view, side, top

    def _adapt(self, ms):
        """Trade sharpness for smoothness, so the picture keeps up on slower and faster graphics cards."""
        self.view_ms += 0.1 * (min(ms, 4 * VIEW_MS) - self.view_ms)
        step = -1 if self.view_ms > VIEW_MS * 1.25 else 1 if self.view_ms < VIEW_MS * 0.55 else 0
        if step and 0 <= self.quality + step < len(PIXELS):
            self.quality, self.view_ms = self.quality + step, VIEW_MS

    def close(self):
        """Keep what is running, and stop working."""
        while self.back():
            pass
        self.pool.shutdown(wait=False, cancel_futures=True)

    def run(self, visible=True, on_frame=None):
        """Open the window until it is closed. on_frame(window) is for tests."""
        import glfw
        from OpenGL import GL

        sorry = "Could not open a window. This needs a desktop session. Without one, use: roverluna --terminal"
        if not glfw.init():
            raise SystemExit(sorry)
        try:
            glfw.window_hint(glfw.VISIBLE, visible)
            win = glfw.create_window(*self.size, "roverluna", None, None)
            if not win:
                raise SystemExit(sorry)
            glfw.make_context_current(win)
            glfw.swap_interval(1 if visible else 0)
            glfw.set_window_size_limits(win, 960, 540, glfw.DONT_CARE, glfw.DONT_CARE)
            special = {glfw.KEY_SPACE: "space", glfw.KEY_UP: "up", glfw.KEY_DOWN: "down", glfw.KEY_LEFT: "left", glfw.KEY_RIGHT: "right",
                       glfw.KEY_ENTER: "enter", glfw.KEY_KP_ENTER: "enter", glfw.KEY_ESCAPE: "escape", glfw.KEY_TAB: "tab",
                       glfw.KEY_BACKSPACE: "backspace", glfw.KEY_KP_ADD: "+", glfw.KEY_KP_SUBTRACT: "-"}
            down = {}

            def on_key(w, k, _code, action, _mods):
                if action == glfw.RELEASE:
                    self.held.discard(down.pop(k, None))
                    return
                digit = k - glfw.KEY_0 if glfw.KEY_0 <= k <= glfw.KEY_9 else k - glfw.KEY_KP_0 if glfw.KEY_KP_0 <= k <= glfw.KEY_KP_9 else None
                # Letters go by what is printed on the key, so this works on any keyboard layout.
                name = str(digit) if digit is not None else special.get(k) or (glfw.get_key_name(k, 0) or "").lower()
                if not name or action == glfw.REPEAT and name not in ("left", "right", "up", "down"):
                    return
                down[k] = name
                self.held.add(name)
                if action == glfw.REPEAT and isinstance(self.screen, Spectate) and name in ("up", "down"):
                    return
                if not self.press(name):
                    glfw.set_window_should_close(w, True)

            def on_focus(_w, focused):
                if not focused:  # The release of a key would go to another window.
                    self.held.clear()
                    down.clear()

            def on_move(w, x, y):
                ww, wh = glfw.get_window_size(w)
                self.point(x * self.size[0] / max(ww, 1), y * self.size[1] / max(wh, 1))

            glfw.set_key_callback(win, on_key)
            glfw.set_window_focus_callback(win, on_focus)
            glfw.set_cursor_pos_callback(win, on_move)
            glfw.set_mouse_button_callback(win, lambda _w, b, action, _m: self.button(action == glfw.PRESS) if b == glfw.MOUSE_BUTTON_LEFT else None)
            glfw.set_scroll_callback(win, lambda _w, _dx, dy: self.screen.scroll(dy))
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            layers, last = [Layer(), Layer(), Layer()], time.perf_counter()
            while not glfw.window_should_close(win):
                t = time.perf_counter()
                dt, last = min(t - last, 0.1), t
                glfw.poll_events()
                size = glfw.get_framebuffer_size(win)
                if size[0] < 10 or size[1] < 10:  # minimised
                    time.sleep(0.05)
                    continue
                self.size = size
                images = self.frame(dt)
                for layer, img in zip(layers, images):
                    if img is not None:
                        layer.put(img)
                if images[0] is None:
                    time.sleep(0.01)
                share = self.edge() / size[0]
                GL.glViewport(0, 0, *size)
                GL.glClearColor(*(v / 255 for v in NIGHT), 1)
                GL.glClear(GL.GL_COLOR_BUFFER_BIT)
                GL.glDisable(GL.GL_BLEND)
                layers[0].draw(0, share)
                if share < 1:
                    layers[1].draw(share, 1)
                GL.glEnable(GL.GL_BLEND)
                layers[2].draw(0, 1)
                if on_frame:
                    on_frame(win)
                glfw.swap_buffers(win)
        finally:
            self.close()
            glfw.terminate()


def run(policy_path):
    App(policy_path).run()


def watch(make, policy_path):
    """Open the window straight on a show. Escape leads to the menu."""
    app = App(policy_path)
    app.push(Spectate(app, make, "Getting the robots ready"))
    app.run()
