"""Watch a mission live: a ray-traced view you can steer, beside the map, share explored and batteries."""

from __future__ import annotations

import time
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .film import boom, is_open, lamps_on, pick_shot
from .mission import Mission, mission_world
from .observations import Journal
from .panel import HEIGHT, WIDTH, Panel, names
from .render import Renderer
from .sun import direction

HELP = [
    "Drag  look around", "Scroll  zoom", "0  follow the rover", "1 to 4  follow a roverling", "A  automatic camera", "O  view from above",
    "Space  pause", "Up / Down  speed", "N  new terrain", "H  hide this", "Esc  quit",
]
SPEEDS = [1, 2, 4, 6, 8]
PIXELS = [120_000, 180_000, 270_000, 400_000, 600_000, 900_000]  # ray traced per frame, then scaled up to the window
VIEW_MS = 24.0  # time to aim for per ray-traced frame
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

    def __init__(self, policy, terrain="cave", seed=0, difficulty=0.4, n_roverlings=4, coordinate=True, charge=1.0, sun_elevation=12.0, speed=4, size=64, cave_only=None, directives=None, body=None):
        from .bodies import resolve_body

        self.policy, self.terrain, self.difficulty, self.size = policy, terrain, difficulty, size
        self.body = resolve_body(body)
        self.n, self.coordinate, self.charge, self.sun_elevation, self.cave_only, self.directives = n_roverlings, coordinate, charge, sun_elevation, cave_only, directives
        self.speed, self.paused = speed, False
        self.focus, self.mode = 0, "auto"  # auto, follow or above
        self.quality, self.view_ms, self.wants_new = 3, VIEW_MS, False
        self.az, self.el, self.dist = 0.5, 0.35, 1.0
        self.load(seed)

    def load(self, seed):
        self.seed = seed
        self.world, start = mission_world(self.terrain, seed, self.difficulty, self.size, body=self.body)
        self.sun = direction(np.degrees(start[2]) + 140, self.sun_elevation)
        self.mission = Mission([self.world], [start], self.policy, self.n, self.coordinate, self.sun, self.charge, seed, cave_only=self.cave_only, directives=self.directives, body=self.body)
        self.journal = Journal(self.world.name)
        self.renderer, self.panel = Renderer(self.mission.sim.scene, self.world, body=self.body), None
        self.trails = deque(maxlen=400)
        self.mission.step()
        self.now = self.before = self.mission.snapshot()
        self.seen, self.clock = self.mission.seen_by(), self.now["t"]
        self.heading, self.cam, self.last_focus, self.shot_t, self.shot = None, None, None, 0.0, 0

    def advance(self, dt, budget=0.05):
        """Run the simulation for dt seconds of real time, but never spend more than budget seconds doing it."""
        if self.paused:
            return
        self.clock += dt * self.speed
        t0 = time.perf_counter()
        while self.now["t"] < self.clock:
            if time.perf_counter() - t0 > budget:
                self.clock = self.now["t"]  # The computer cannot keep up, so slow down and stay smooth.
                break
            self.mission.step()
            self.journal.update([self.mission])
            self.before, self.now = self.now, self.mission.snapshot()
            if self.mission.t % 5 == 0:
                self.trails.append(self.now["pos"][:, :2])
            if self.mission.t % 10 == 0:
                self.seen = self.mission.seen_by()

    def adapt(self, ms):
        """Trade sharpness for smoothness, so the picture keeps up on slower and faster graphics cards."""
        self.view_ms += 0.1 * (ms - self.view_ms)
        step = -1 if self.view_ms > VIEW_MS * 1.25 else 1 if self.view_ms < VIEW_MS * 0.55 else 0
        if step and 0 <= self.quality + step < len(PIXELS):
            self.quality, self.view_ms = self.quality + step, VIEW_MS

    def follow(self, robot):
        self.mode, self.focus = "follow", robot

    def view(self, size, dt=0.03, spp=2):
        """The 3D picture at this moment."""
        a, b = self.before, self.now
        t = float(np.clip(1 - (b["t"] - self.clock) / max(b["t"] - a["t"], 1e-6), 0, 1))
        qpos, pos = blend(self.mission.sim.scene.model, a["qpos"], b["qpos"], t), a["pos"] + (b["pos"] - a["pos"]) * t
        if self.mode == "auto":
            self.shot_t += dt
            if self.shot_t > SHOT_S or b["phase"] < 3 or self.focus == 0:
                self.shot, self.shot_t = self.shot + (self.shot_t > SHOT_S), 0.0
                self.focus = pick_shot(b, self.shot, self.focus)
        who = self.focus
        cut = (who, self.mode == "above") != self.last_focus
        self.last_focus = (who, self.mode == "above")
        if self.mode == "above":
            c = self.world.size / 2
            eye, look, up, fov = np.array([c, c, self.world.S.max() + self.world.size * 0.95 * self.dist]), np.array([c, c, 0.0]), (0, 1, 0), 58.0
        else:
            yaw = b["yaw"][who]
            turn = 0.0 if cut or self.heading is None else np.angle(np.exp(1j * (yaw - self.heading)))
            self.heading = yaw if cut or self.heading is None else self.heading + turn * min(dt * 1.5, 1.0)
            head = pos[who] + np.array([0, 0, 0.3 if who else 0.7])
            d = (2.2 if who else 6.0) * self.dist
            ang = self.heading + np.pi + self.az
            eye, _ = boom(self.world, head, d * np.array([np.cos(ang) * np.cos(self.el), np.sin(ang) * np.cos(self.el), np.sin(self.el)]))
            look, up, fov = pos[who] + [0, 0, 0.1 if who else 0.3], (0, 0, 1), 60.0
            if not cut and self.cam is not None:
                k = min(dt * 8.0, 1.0)
                eased = self.cam[0] + (eye - self.cam[0]) * k + (pos[who] - self.cam[2]) * (1 - k)
                eye = eased if is_open(self.world, eased) else eye
            if np.linalg.norm(eye - look) < 0.35:
                eye = look + np.array([-0.3 * np.cos(yaw), -0.3 * np.sin(yaw), 0.35])
            self.cam = (eye, look, pos[who].copy())
        return self.renderer(qpos, eye, look, self.sun, lamps_on(b), size, fov, spp, up=up, cut=cut)

    def draw_panel(self, height):
        scale = height / HEIGHT
        if self.panel is None or self.panel.scale != scale:
            self.panel = Panel(self.world, self.n, scale, body=self.body)
        trails = np.array(self.trails) if self.trails else np.zeros((0, self.n + 1, 2))
        return self.panel.draw(self.now, self.seen, trails, self.focus)

    def caption(self):
        who = names(self.n)[self.focus]
        if self.mode == "above":
            who = "From above"
        elif self.mode == "auto":
            who += " (automatic camera)"
        if self.journal.error:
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
        elif name == "space":
            self.paused = not self.paused
        elif name == "up":
            self.speed = SPEEDS[min(i + 1, len(SPEEDS) - 1)]
        elif name == "down":
            self.speed = SPEEDS[max(i - 1, 0)]
        elif name == "n":
            self.wants_new = True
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
        d.rectangle([0, 0, p(224), p(20 + 21 * len(HELP))], fill=(0, 0, 0, 150))
        for i, line in enumerate(HELP):
            key, what = line.split("  ")
            d.text((p(12), p(10 + 21 * i)), key, font=font, fill=(255, 205, 120, 255))
            d.text((p(92), p(10 + 21 * i)), what, font=font, fill=(235, 235, 235, 255))
    return img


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
        GL = self.gl
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glBegin(GL.GL_QUADS)
        for u, v in ((0, 1), (1, 1), (1, 0), (0, 0)):
            GL.glTexCoord2f(u, v)
            GL.glVertex2f(2 * (x0 + (x1 - x0) * u) - 1, 1 - 2 * v)
        GL.glEnd()


def watch(show: Show, size=(1440, 810), visible=True, max_seconds=None, on_frame=None):
    """Open the window and run until it is closed. on_frame(window, seconds) is for tests."""
    import glfw
    from OpenGL import GL

    if not glfw.init():
        raise SystemExit("Could not open a window. This needs a desktop session.")
    try:
        glfw.window_hint(glfw.VISIBLE, visible)
        win = glfw.create_window(*size, "roverluna", None, None)
        if not win:
            raise SystemExit("Could not open a window. This needs a desktop session.")
        glfw.make_context_current(win)
        glfw.swap_interval(1 if visible else 0)
        glfw.set_window_size_limits(win, 900, 500, glfw.DONT_CARE, glfw.DONT_CARE)
        state = dict(help=True, mouse=None, stale=True)
        special = {glfw.KEY_SPACE: "space", glfw.KEY_UP: "up", glfw.KEY_DOWN: "down", glfw.KEY_EQUAL: "up", glfw.KEY_KP_ADD: "up", glfw.KEY_MINUS: "down", glfw.KEY_KP_SUBTRACT: "down"}

        def on_key(w, k, _code, action, _mods):
            if action != glfw.PRESS:
                return
            state["stale"] = True
            if k == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(w, True)
                return
            digit = k - glfw.KEY_0 if glfw.KEY_0 <= k <= glfw.KEY_9 else k - glfw.KEY_KP_0 if glfw.KEY_KP_0 <= k <= glfw.KEY_KP_9 else None
            # Letters go by what is printed on the key, so this works on any keyboard layout.
            name = str(digit) if digit is not None else special.get(k) or (glfw.get_key_name(k, 0) or "").lower()
            if name == "h":
                state["help"] = not state["help"]
            elif name:
                show.key(name)

        def panel_share():
            w, h = glfw.get_framebuffer_size(win)
            return min(WIDTH / HEIGHT * h / max(w, 1), 0.5)

        def on_button(w, button, action, _mods):
            x, y = glfw.get_cursor_pos(w)
            ww, wh = glfw.get_window_size(w)
            state["mouse"] = None
            if button != glfw.MOUSE_BUTTON_LEFT or action != glfw.PRESS:
                return
            if x < ww * (1 - panel_share()):
                state["mouse"] = (x, y)
            elif show.panel is not None:
                row = show.panel.row_at(y / wh * show.panel.h)
                if row is not None:
                    show.follow(row)
                    state["stale"] = True

        def on_move(_w, x, y):
            if state["mouse"] and show.mode != "above":
                dx, dy = x - state["mouse"][0], y - state["mouse"][1]
                state["mouse"] = (x, y)
                show.az -= dx * 0.006
                show.el = float(np.clip(show.el + dy * 0.005, -0.1, 1.5))

        def on_scroll(_w, _dx, dy):
            show.dist = float(np.clip(show.dist * 0.9**dy, 0.35, 6.0))

        glfw.set_key_callback(win, on_key)
        glfw.set_mouse_button_callback(win, on_button)
        glfw.set_cursor_pos_callback(win, on_move)
        glfw.set_scroll_callback(win, on_scroll)
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        view, side, top = Layer(), Layer(), Layer()
        begin = last = time.perf_counter()
        panel_t, caption, shape = 0.0, None, None
        while not glfw.window_should_close(win):
            t = time.perf_counter()
            dt, last = min(t - last, 0.1), t
            if max_seconds is not None and t - begin > max_seconds:
                break
            glfw.poll_events()
            fw, fh = glfw.get_framebuffer_size(win)
            if fw < 10 or fh < 10:  # minimised
                time.sleep(0.05)
                continue
            if show.wants_new and caption and caption[0] is None:
                show.load(int(np.random.default_rng().integers(1_000_000)))
                show.wants_new, last, state["stale"] = False, time.perf_counter(), True
            show.advance(0.0 if show.wants_new else dt)
            share = panel_share()
            vw = max(int(fw * (1 - share)), 8)
            shrink = min(1.0, (PIXELS[show.quality] / (vw * fh)) ** 0.5)
            t1 = time.perf_counter()
            view.put(show.view((max(int(vw * shrink), 8), max(int(fh * shrink), 8)), dt))
            show.adapt(1000 * (time.perf_counter() - t1))
            if state["stale"] or shape != (fw, fh) or t - panel_t > 0.12:
                side.put(show.draw_panel(fh))
                panel_t = t
            key = (None if show.wants_new else show.caption(), state["help"], vw, fh)
            if caption != key:
                top.put(overlay(show, vw, fh, fh / HEIGHT * 0.95, state["help"]))
            caption, shape, state["stale"] = key, (fw, fh), False
            GL.glViewport(0, 0, fw, fh)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            GL.glDisable(GL.GL_BLEND)
            view.draw(0, 1 - share)
            side.draw(1 - share, 1)
            GL.glEnable(GL.GL_BLEND)
            top.draw(0, 1 - share)
            if on_frame:
                on_frame(win, t - begin)
            glfw.swap_buffers(win)
    finally:
        glfw.terminate()
