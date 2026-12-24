"""The terminal interface: generate a world, create rovers, watch them survey it, and run every other command."""

from __future__ import annotations

import threading
import time

import numpy as np
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, Vertical
from textual.message import Message
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Footer, OptionList, Static
from textual.widgets.option_list import Option

from .fleet import MAX_ROVERLINGS, MAX_ROVERS, SIZES, SUN_AZIMUTH, SUN_ELEVATION, Rover, Site, add_rover, next_color
from .forms import TITLES, CommandScreen
from .widgets import FAINT, INK, NIGHT, RED, SOFT, Choice, Column, MapView, Raster, Slider, bar, hexed, logo

SPEEDS = [1, 2, 4, 8]
FRAME = 0.15  # s between pictures of a running survey


# --------------------------------------------------------------------------- home


class Menu(OptionList):
    BINDINGS = [Binding("enter", "select", "Select")]


class Home(Screen):
    BINDINGS = [Binding("q", "app.quit", "Quit")]

    def compose(self) -> ComposeResult:
        with Vertical(id="home"):
            yield Center(Static(logo(), id="logo"))
            yield Center(Static("r o v e r l u n a", id="title"))
            yield Center(Menu(Option("Generate a world", id="world"), *(Option(text, id=name) for name, text in TITLES.items()), id="menu"))
        yield Footer(show_command_palette=False)

    def on_option_list_option_selected(self, event):
        name = event.option.id
        self.app.push_screen(WorldScreen() if name == "world" else CommandScreen(name))


# --------------------------------------------------------------------------- world


def size_hint(m):
    return "Small, quick to explore" if m < 64 else "Medium" if m < 96 else "Large, takes longer to explore"


def noise_hint(v):
    names = ["Flat and nearly empty", "Gentle, a few craters", "Rolling, cratered", "Rugged, craters and rocks", "Broken ground, full of craters and rocks"]
    return names[min(v // 20, 4)]


class WorldScreen(Screen):
    """Starts with all that the generator can do: the largest map, with a lava tube under it."""

    BINDINGS = [Binding("up", "app.focus_previous", "Move", key_display="↑↓"), Binding("down", "app.focus_next", show=False),
                Binding("enter", "accept", "Place rovers", priority=True), Binding("r", "reroll", "Different world"), Binding("v", "look", "See it in 3D"),
                Binding("u", "under", "Hide cave"), Binding("w", "command('watch')", "Watch"), Binding("d", "command('drive')", "Drive"),
                Binding("f", "command('mission')", "Film"), Binding("escape", "app.pop_screen", "Back")]

    def __init__(self):
        super().__init__()
        self.seed, self.site = int(np.random.default_rng().integers(1_000_000)), None
        self.busy = False

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Column(classes="side"):
                yield Static("New world", classes="heading")
                yield Slider("Size", "m", SIZES, SIZES[-1], size_hint, id="size")
                yield Slider("Noise", "%", range(0, 101, 5), 50, noise_hint, id="noise")
                yield Choice("Ground", {"surface": "Generated", "lola": "NASA south pole"}, "surface", id="ground")
                yield Choice("Lava tube", {True: "Yes", False: "No"}, True, id="cave")
                yield Static(id="facts")
                yield Static(id="error")
            yield MapView()
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query_one("#size").focus()
        self.build()

    def on_slider_changed(self, _event):
        self.build()

    def on_choice_changed(self, _event):
        self.build()

    def action_reroll(self):
        self.seed = int(np.random.default_rng().integers(1_000_000))
        self.build()

    def _wanted(self):
        """What Site needs to make the world that is set."""
        ground, cave = self.query_one("#ground", Choice).value, self.query_one("#cave", Choice).value
        kind = {("surface", True): "cave", ("lola", True): "lola-cave"}.get((ground, cave), ground)
        return self.query_one("#size", Slider).value, self.query_one("#noise", Slider).value / 100, self.seed, kind

    def build(self):
        """Make the world in the background. A large one takes seconds, so only the latest request is worth making."""
        if self.site and self._made(self.site) != self._wanted():
            self.site = None
        if self.busy:
            return
        self.busy = True
        self.query_one("#error", Static).update(Text("Generating...", style=SOFT))
        self._build(self._wanted())

    @staticmethod
    def _made(site):
        return site.size, site.noise, site.seed, site.kind

    @work(thread=True)
    def _build(self, want):
        try:
            site, error = Site(*want), ""
        except (ValueError, OSError) as e:  # OSError: the NASA map could not be downloaded
            site, error = None, str(e)
        try:
            self.app.call_from_thread(self._built, want, site, error)
        except RuntimeError:
            pass  # The interface has closed.

    def _built(self, want, site, error):
        self.busy = False
        if not self.is_attached:
            return
        if want != self._wanted():
            self.build()  # The sliders have moved on.
            return
        self.site = site
        self.query_one("#error", Static).update(error)
        if site is None:
            self.query_one("#facts", Static).update("")
            self.query_one(MapView).say("No world")
            return
        self.query_one(MapView).show(site)
        rows = [("Height range", f"{site.relief:.1f} m"), ("Drivable", f"{100 * site.drivable:.0f}%")]
        if site.tube_area:
            rows.append(("Lava tube", f"{site.tube_area:,.0f} m²"))
        if "lola" in site.kind:
            rows.append(("Latitude", f"{site.world.lat:.2f}°"))
        rows.append(("World number", f"{site.seed}"))
        self.query_one("#facts", Static).update(Text("\n").join(Text.assemble((f"{a:<15}", SOFT), (b, INK)) for a, b in rows))

    def _ready(self):
        for s in self.query(Slider):
            s.commit()
        if self.site is None or self._made(self.site) != self._wanted():
            if not self.query_one("#error", Static).content or self.busy:
                self.notify("The world is still being made.")
            return False
        return True

    def action_accept(self):
        if self._ready():
            self.app.push_screen(FleetScreen(self.site))

    def action_look(self):
        if self._ready():
            self.app.push_screen(LookScreen(self.site))

    def action_under(self):
        self.query_one(MapView).toggle_cave()

    def action_command(self, name):
        """Open the form of another command, filled in with this world."""
        if self._ready():
            s = self.site
            self.app.push_screen(CommandScreen(name, dict(terrain=s.kind, seed=s.world_seed, difficulty=s.noise, size=s.size)))


# --------------------------------------------------------------------------- look


class LookScreen(Screen):
    """The bare world in 3D: from above, at the way into the cave, inside the tube, and on the ground."""

    BINDINGS = [Binding("tab,v", "place(1)", "Next place", key_display="tab", priority=True), Binding("left", "turn(-1)", "Turn", key_display="←→"), Binding("right", "turn(1)", show=False),
                Binding("up", "go(1)", "Tilt, or walk in the tube", key_display="↑↓"), Binding("down", "go(-1)", show=False),
                Binding("plus,equals_sign", "zoom(0.8)", "Zoom", key_display="+-"), Binding("minus", "zoom(1.25)", show=False), Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, site):
        super().__init__()
        self.site = site
        w = site.world
        c = w.centerline
        self.places = ["From above", "The way in", "In the tube", "On the ground"] if c is not None else ["From above", "On the ground"]
        self.place = 0
        self._stand()
        self.stop, self.dirty = threading.Event(), threading.Event()

    def _stand(self):
        self.name_ = self.places[self.place]
        self.turn, self.tilt, self.far = 0.0, {"From above": 0.75, "The way in": 0.35}.get(self.name_, 0.0), 1.0
        c = self.site.world.centerline
        self.at = 0 if c is None else self._mouth(c) + 6

    def _mouth(self, c):
        """Where along the main tube the roof begins."""
        i = (c[:, :2] / self.site.world.res).astype(int)
        return int(np.argmax(self.site.tube[i[:, 1], i[:, 0]]))

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="caption")
            yield Raster()
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query_one(Raster).say("Starting the renderer. The first time can take a minute.")
        self._caption()
        self.dirty.set()
        self.draw()

    def on_unmount(self):
        self.stop.set()
        self.dirty.set()

    def on_resize(self):
        self.dirty.set()

    def _caption(self):
        self.query_one("#caption", Static).update(Text.assemble((self.name_, f"bold {INK}"), (f"   {self.place + 1} of {len(self.places)}", SOFT)))

    def camera(self):
        """(eye, target, strength of a lamp at the camera)"""
        w = self.site.world
        ground = lambda x, y: float(w.ground[tuple(np.clip((np.array([y, x]) / w.res).astype(int), 0, len(w.S) - 1))])
        ahead = lambda a, t: np.array([np.cos(a) * np.cos(t), np.sin(a) * np.cos(t), np.sin(t)])
        if self.name_ == "From above":
            mid = np.array([w.size / 2, w.size / 2, 0.0])
            return mid - ahead(np.pi / 2 + self.turn, -max(self.tilt, 0.15)) * 1.05 * w.size * self.far, mid, 0.0
        if self.name_ == "On the ground":
            x, y = self.site.spot([])
            eye = np.array([x, y, ground(x, y) + 1.5 * self.far])
            return eye, eye + ahead(self.turn, self.tilt - 0.08), 0.0
        c = w.centerline
        if self.name_ == "The way in":
            k = self._mouth(c)
            mid = np.array([*c[k // 2, :2], c[k // 2, 2] + 1.0])
            a = np.arctan2(*(c[4, :2] - c[0, :2])[::-1]) + self.turn
            eye = mid - ahead(a, -max(self.tilt, 0.1)) * 22 * self.far
            eye[2] = max(eye[2], ground(*eye[:2]) + 1.0)
            return eye, mid, 0.0
        k = int(np.clip(self.at, 0, len(c) - 5))
        d = c[k + 4] - c[k]
        eye = np.array([*c[k, :2], ground(*c[k, :2])])
        if self.site.world.hole[tuple((c[k, 1::-1] / w.res).astype(int))] < 0.5:
            eye[2] = w.F[tuple((c[k, 1::-1] / w.res).astype(int))]
        eye[2] += 1.1
        return eye, eye + ahead(np.arctan2(d[1], d[0]) + self.turn, 0.0), 1500.0

    @work(thread=True)
    def draw(self):
        """Make a new picture whenever the camera has moved."""
        try:
            from .render import Renderer
            from .sun import direction

            with self.app.gpu:
                renderer = Renderer([], self.site.world)
            while not self.stop.is_set():
                self.dirty.wait()
                self.dirty.clear()
                size = self.query_one(Raster).size
                if self.stop.is_set() or size.width < 4 or size.height < 4:
                    continue
                eye, target, lamp = self.camera()
                fov = {"From above": 55.0, "In the tube": 85.0}.get(self.name_, 65.0)
                with self.app.gpu:
                    img = renderer([], eye, target, direction(SUN_AZIMUTH, SUN_ELEVATION), None, (size.width, 2 * size.height), fov, 8, torch=lamp)
                if not self.stop.is_set():
                    self.app.call_from_thread(self._show, img)
        except Exception as e:  # Show it here, since the terminal is not free to print on.
            if not self.stop.is_set():
                self.app.call_from_thread(self.query_one(Raster).say, f"{type(e).__name__}: {e}")

    def _show(self, img):
        if self.is_attached:
            self.query_one(Raster).put(img)

    def action_place(self, step):
        self.place = (self.place + step) % len(self.places)
        self._stand()
        self._caption()
        self.dirty.set()

    def action_turn(self, step):
        self.turn -= 0.2 * step
        self.dirty.set()

    def action_go(self, step):
        if self.name_ == "In the tube":
            self.at = int(np.clip(self.at + 3 * step, 0, len(self.site.world.centerline) - 5))
        else:
            self.tilt = float(np.clip(self.tilt + 0.1 * step, -1.0, 1.5))
        self.dirty.set()

    def action_zoom(self, by):
        self.far = float(np.clip(self.far * by, 0.2, 2.0))
        self.dirty.set()


# --------------------------------------------------------------------------- fleet


class RoverList(Widget, can_focus=True):
    """One row for each rover: its color and how many roverlings it carries."""

    DEFAULT_CSS = "RoverList { height: auto; }"
    ROW = 3
    # These belong here and not on the screen, or the scrolling panel around the list would take the arrow keys.
    BINDINGS = [Binding("up", "screen.select(-1)", "Choose", key_display="↑↓"), Binding("down", "screen.select(1)", show=False),
                Binding("left", "screen.count(-1)", "Roverlings", key_display="←→"), Binding("right", "screen.count(1)", show=False)]

    class Picked(Message):
        def __init__(self, row):
            super().__init__()
            self.row = row

    def __init__(self):
        super().__init__()
        self.rovers, self.selected = [], 0

    def show(self, rovers, selected):
        self.rovers, self.selected = rovers, selected
        self.refresh(layout=True)

    def render(self):
        lines = []
        for i, r in enumerate(self.rovers):
            on, color = i == self.selected, hexed(r.color)
            head = Text.assemble(("▌ " if on else "  ", RED), (f" {i + 1} ", f"bold #101014 on {color}"), (f"  {r.color} rover", f"bold {INK}" if on else SOFT))
            dots = Text.assemble("       ", ("‹ " if on and r.roverlings > 1 else "  ", SOFT), ("● " * r.roverlings, color), ("○ " * (MAX_ROVERLINGS - r.roverlings), FAINT),
                                 ("› " if on and r.roverlings < MAX_ROVERLINGS else "  ", SOFT), (f"{r.roverlings} roverling{'s' * (r.roverlings > 1)}", INK if on else SOFT))
            lines += [head, dots, Text("")]
        return Text("\n").join(lines) if lines else Text("No rovers yet.\nPress A to create one.", style=SOFT)

    def on_click(self, event: events.Click):
        if event.y // self.ROW < len(self.rovers):
            self.post_message(self.Picked(event.y // self.ROW))


class FleetScreen(Screen):
    BINDINGS = [
        Binding("a", "add", "Add rover"), Binding("enter", "launch", "Launch"), Binding("c", "color", "Color"),
        Binding("d,delete", "remove", "Remove", key_display="d"), Binding("shift+up", "move(0,1)", "Move", key_display="shift+arrows"), Binding("shift+down", "move(0,-1)", show=False),
        Binding("shift+left", "move(-1,0)", show=False), Binding("shift+right", "move(1,0)", show=False),
        Binding("v", "look", "3D"), Binding("escape", "app.pop_screen", "Back"),
    ]

    def __init__(self, site):
        super().__init__()
        self.site, self.rovers, self.selected = site, [], 0

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Column(classes="side"):
                yield Static("Rovers", classes="heading")
                yield RoverList()
                yield Static(id="fleet-hint")
            yield MapView()
        yield Footer(show_command_palette=False)

    def on_mount(self):
        add_rover(self.site, self.rovers)
        self.query_one(RoverList).focus()
        self.update()

    def update(self):
        self.selected = min(max(self.selected, 0), max(len(self.rovers) - 1, 0))
        self.query_one(RoverList).show(self.rovers, self.selected)
        side = self.query_one(".side", Column)
        side.call_after_refresh(side.scroll_to, y=max(RoverList.ROW * (self.selected + 2) + 1 - side.size.height, 0), animate=False)
        self.query_one(MapView).show(self.site, self.rovers, self.selected)
        self.query_one("#fleet-hint", Static).update("Click the map to move the chosen rover." if self.rovers else "")

    @property
    def current(self) -> Rover | None:
        return self.rovers[self.selected] if self.rovers else None

    def action_add(self):
        if add_rover(self.site, self.rovers) is None:
            self.notify(f"A fleet has at most {MAX_ROVERS} rovers." if len(self.rovers) >= MAX_ROVERS else "No room for another rover on this world.", severity="warning")
            return
        self.selected = len(self.rovers) - 1
        self.update()

    def action_remove(self):
        if self.rovers:
            self.rovers.pop(self.selected)
            self.update()

    def action_select(self, step):
        if self.rovers:
            self.selected = (self.selected + step) % len(self.rovers)
            self.update()

    def action_count(self, step):
        if self.current:
            self.current.roverlings = min(max(self.current.roverlings + step, 1), MAX_ROVERLINGS)
            self.update()

    def action_color(self):
        if self.current:
            self.current.color = next_color(self.current, self.rovers)
            self.update()

    def action_look(self):
        self.app.push_screen(LookScreen(self.site))

    def _place(self, spot):
        if spot:
            self.current.x, self.current.y = spot
            self.update()

    def action_move(self, dx, dy):
        if self.current:
            self._place(self.site.toward(self.current, dx, dy, [r for r in self.rovers if r is not self.current]))

    def on_map_view_picked(self, event):
        if self.current:
            self._place(self.site.nearest(event.x, event.y, [r for r in self.rovers if r is not self.current]))

    def on_rover_list_picked(self, event):
        self.selected = event.row
        self.update()

    def action_launch(self):
        if not self.rovers:
            self.notify("Create a rover first: press A.", severity="warning")
            return
        self.app.push_screen(SurveyScreen(self.site, [Rover(r.x, r.y, r.color, r.roverlings) for r in self.rovers]))


# --------------------------------------------------------------------------- survey


class SurveyScreen(Screen):
    """The simulation at work: the map or a 3D view, and how every robot is doing."""

    BINDINGS = [Binding("space", "pause", "Pause"), Binding("left,minus", "speed(-1)", "Slower", key_display="←"),
                Binding("right,plus,equals_sign", "speed(1)", "Faster", key_display="→"), Binding("v", "view", "3D or map"),
                Binding("tab,n", "robot(1)", "Next robot", key_display="tab", priority=True), Binding("u", "under", "Hide cave"),
                Binding("a", "turn(0.25,0)", "Turn", key_display="wasd"), Binding("d", "turn(-0.25,0)", show=False), Binding("w", "turn(0,0.12)", show=False),
                Binding("s", "turn(0,-0.12)", show=False), Binding("z", "zoom(0.8)", "Zoom", key_display="zx"), Binding("x", "zoom(1.25)", show=False),
                Binding("escape", "leave", "Back"),
                Binding("up", "scroll(-3)", show=False), Binding("down", "scroll(3)", show=False)]

    def __init__(self, site, rovers):
        super().__init__()
        self.site, self.rovers = site, rovers
        self.speed, self.paused, self.leaving = 4, False, False
        self.now, self.rate, self.failed = None, 0.0, None
        self.stop, self.moved = threading.Event(), False
        self.solid, self.who = False, 1  # whether to show 3D, and which robot, counting through all the teams
        self.angle, self.tilt, self.dist = 0.5, 0.35, 1.0

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Column(classes="side"):
                yield Static(id="summary")
                yield Static(id="teams")
            yield MapView()
            yield Raster(id="solid")
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query_one(MapView).show(self.site, self.rovers)
        self.update()
        self.simulate()

    def on_unmount(self):
        self.stop.set()

    @work(thread=True)
    def simulate(self):
        """Run the fleet until the screen closes, sending a picture to the interface now and then."""
        try:
            from .fleet import Fleet
            from .observations import Journal

            policy = self.app.simulator()
            with self.app.gpu:
                fleet = Fleet(self.site, self.rovers, policy)
            journal = Journal(self.site.world.name)
            begin = last = time.perf_counter()  # begin: when the clock would have read zero at this speed
            speed, shown, rate_t = self.speed, 0.0, 0.0
            while not self.stop.is_set():
                t = time.perf_counter()
                if self.paused or (self.now and self.now["done"]):
                    begin, last, rate_t = t - fleet.time / speed, t, fleet.time
                    if self.solid and self.moved:
                        self._film(fleet)
                    self.stop.wait(0.05)
                    continue
                if speed != self.speed:
                    speed, begin = self.speed, t - fleet.time / self.speed
                ahead = fleet.time / speed - (t - begin)
                if ahead > 0.02:
                    self.stop.wait(min(ahead, 0.05))
                elif ahead < -0.5:
                    begin = t - fleet.time / speed  # The computer cannot keep up, so do not try to catch up later.
                    fleet.step()
                else:
                    fleet.step()
                t = time.perf_counter()
                journal.update(fleet.missions)
                if t - shown > FRAME:
                    if t - last > 1.0:
                        self.rate, last, rate_t = (fleet.time - rate_t) / (t - last), t, fleet.time
                    shown = t
                    self._send(dict(fleet.snapshot(), journal=str(journal.path), log_error=journal.error))
                    if self.solid:
                        self._film(fleet)
        except Exception as e:  # Show it here, since the terminal is not free to print on.
            self.failed = f"{type(e).__name__}: {e}"
            self._send(None)

    def _film(self, fleet):
        """Send a 3D picture of the chosen robot."""
        self.moved = False
        size = self.query_one("#solid", Raster).size
        if size.width < 4 or size.height < 4:
            return
        img = fleet.picture(*self.robot, (size.width, 2 * size.height), self.angle, self.tilt, self.dist)
        if not self.stop.is_set():
            self.app.call_from_thread(self._show, img)

    def _show(self, img):
        if self.is_attached:
            self.query_one("#solid", Raster).put(img)

    @property
    def robot(self):
        """The followed robot, as its team and its place in the team. 0 is the rover."""
        k = self.who
        for i, r in enumerate(self.rovers):
            if k <= r.roverlings:
                return i, k
            k -= r.roverlings + 1

    def _send(self, now):
        if not self.stop.is_set():
            self.app.call_from_thread(self._receive, now)

    def _receive(self, now):
        if not self.is_attached:
            return
        self.now = now or self.now
        if now:
            self.query_one(MapView).show(self.site, self.rovers, live=now)
        self.update()

    def _headline(self):
        if self.failed:
            return "The simulation stopped", RED
        if self.leaving:
            return "Escape again to end", RED
        if self.now is None:
            return "Starting the simulator", SOFT
        if self.now["done"]:
            return "Survey finished", INK
        if self.paused:
            return "Paused", INK
        return ("Surveying" if any(t["out"] for t in self.now["teams"]) else "Unloading roverlings"), INK

    def update(self):
        w = max(self.query_one("#summary").size.width or 32, 20)
        words, color = self._headline()
        now = self.now
        t = int(now["t"]) if now else 0
        clock = f"{t // 60}:{t % 60:02d}"
        top = Text.assemble((words, f"bold {color}"), " " * max(w - len(words) - len(clock), 1), (clock, SOFT))
        share = now["explored"] if now else 0.0
        lines = [top, Text(""), Text.assemble((f"{100 * share:.0f}%", f"bold {INK}"), (" explored", SOFT)), bar(share, w, RED)]
        if now and now["cave"] is not None:
            lines.append(Text.assemble((f"{100 * now['cave']:.0f}%", INK), (" of the lava tube", SOFT)))
        if self.failed:
            lines.append(Text(self.failed, style=SOFT))
        elif now is None:
            lines.append(Text("The first start can take a minute.", style=SOFT))
        else:
            slow = self.rate and self.rate < 0.85 * self.speed and not self.paused and not now["done"]
            lines.append(Text(f"{self.speed}x speed" + (f", running at {self.rate:.1f}x" if slow else ""), style=SOFT))
        self.query_one("#summary", Static).update(Text("\n").join(lines))
        out = []
        for i, r in enumerate(self.rovers):
            c, team = hexed(r.color), now["teams"][i] if now else None
            area = f"{team['area']:,.0f} m²" if team else ""
            chosen = self.robot if self.solid else None
            head = Text.assemble((f" {i + 1} ", f"bold #101014 on {c}"), (f" {r.color} rover", f"bold {INK}" + " reverse" * (chosen == (i, 0))))
            out.append(head.append(" " * max(w - head.cell_len - len(area), 1)).append(area, SOFT))
            for s in range(r.roverlings):
                status = team["status"][s + 1] if team else "On the rover"
                charge = team["charge"][s + 1] if team else 1.0
                bad = status in ("Tipped over", "Out of power")
                line = Text.assemble((" ● ", c), (f"{status:<{max(w - 14, 8)}}", (RED if bad else SOFT) + " reverse" * (chosen == (i, s + 1))))
                out.append(line.append_text(bar(charge, 6, RED if charge < 0.2 else c)).append(f"{100 * charge:4.0f}%", SOFT))
            out.append(Text(""))
        if now:
            count = sum(team["recorded"] for team in now["teams"])
            out.append(Text(f"{count} observations", style=f"bold {INK}"))
            if now["log_error"]:
                out.append(Text("Could not save log · " + now["log_error"], style=RED))
            elif count:
                latest = [(note, i) for i, team in enumerate(now["teams"]) for note in team["latest"]]
                for note, i in sorted(latest, key=lambda item: -item[0]["time_s"])[:3]:
                    stamp = int(note["time_s"])
                    out.append(Text.assemble((f"{stamp // 60}:{stamp % 60:02d} ", SOFT),
                                             (f"{i+1}.{note['scout']} ", hexed(self.rovers[i].color)), (note["label"], INK)))
                out.append(Text(now["journal"], style=SOFT))
        self.query_one("#teams", Static).update(Text("\n").join(out))

    def action_pause(self):
        if self.leaving:
            self.leaving = self.paused = False
        else:
            self.paused = not self.paused
        self.update()

    def action_speed(self, step):
        self.speed = SPEEDS[min(max(SPEEDS.index(self.speed) + step, 0), len(SPEEDS) - 1)]
        self.update()

    def action_view(self):
        """Change between the map and a 3D view that follows one robot."""
        self.solid = self.moved = not self.solid
        self.query_one(MapView).display, self.query_one("#solid").display = not self.solid, self.solid
        if self.solid and self.query_one("#solid", Raster).pixels is None:
            self.query_one("#solid", Raster).say("Starting the 3D view")
        self.update()

    def action_robot(self, step):
        self.who = (self.who + step) % sum(r.roverlings + 1 for r in self.rovers)
        self.moved = True
        if not self.solid:
            self.action_view()
        self.update()

    def action_turn(self, angle, tilt):
        self.angle, self.tilt, self.moved = self.angle + angle, min(max(self.tilt + tilt, -0.1), 1.5), True

    def action_zoom(self, by):
        self.dist, self.moved = min(max(self.dist * by, 0.35), 8.0), True

    def action_under(self):
        self.query_one(MapView).toggle_cave()

    def action_scroll(self, rows):
        self.query_one(".side").scroll_relative(y=rows, animate=False)

    def action_leave(self):
        """Ask once before throwing away a survey that is under way."""
        if self.leaving or self.failed or self.now is None or self.now["done"]:
            self.stop.set()
            self.app.pop_screen()
            return
        self.leaving = self.paused = True
        self.update()


# --------------------------------------------------------------------------- app


class RoverLuna(App):
    TITLE = "roverluna"
    ENABLE_COMMAND_PALETTE = False
    CSS = f"""
    Screen {{ background: {NIGHT}; color: {INK}; }}
    #home {{ align: center middle; }}
    #home > Center {{ height: auto; margin-bottom: 1; }}
    #logo {{ width: 18; height: 9; }}
    #title {{ width: auto; color: {INK}; text-style: bold; }}
    #menu {{ width: 40; height: auto; max-height: 100%; border: none; background: transparent; padding: 0; }}
    #menu > .option-list--option {{ padding: 0 2; }}
    #menu > .option-list--option-highlighted {{ background: {RED}; color: #ffffff; text-style: bold; }}
    .side {{ width: 38; padding: 1 2; scrollbar-size-vertical: 1; }}
    .heading {{ text-style: bold; color: {INK}; margin-bottom: 1; }}
    MapView {{ margin: 1 2 1 0; }}
    Choice {{ margin-bottom: 1; }}
    #solid {{ display: none; margin: 1 2 1 0; }}
    #caption {{ padding: 0 2; height: 1; }}
    #form {{ padding: 1 3; }}
    #form > VerticalScroll {{ height: auto; max-height: 1fr; scrollbar-size-vertical: 1; }}
    #about {{ color: {SOFT}; margin-bottom: 1; }}
    #help {{ color: {SOFT}; margin-top: 1; height: 2; }}
    #output {{ background: {NIGHT}; height: 1fr; scrollbar-size-vertical: 1; }}
    #state {{ margin-top: 1; }}
    #error {{ color: {RED}; margin-top: 1; }}
    #fleet-hint {{ color: {SOFT}; }}
    #teams {{ margin-top: 1; }}
    Footer {{ background: #15151b; }}
    FooterKey {{ background: #15151b; color: {SOFT}; }}
    FooterKey .footer-key--key {{ background: #15151b; color: {INK}; }}
    """

    def __init__(self, policy_path):
        super().__init__()
        self.policy_path, self.policy = policy_path, None
        self.loading = threading.Lock()
        self.gpu = threading.Lock()  # one thread at a time starts up or draws

    def on_mount(self):
        self.push_screen(Home())
        self.warm_up()

    @work(thread=True)
    def warm_up(self):
        """Load the simulator while the user is choosing, so that launching is quick."""
        try:
            self.simulator()
        except Exception:
            pass  # It is reported when a survey starts and tries again.

    def simulator(self):
        """The driving policy, loaded once."""
        with self.loading:
            if self.policy is None:
                import warp as wp

                wp.config.quiet = True
                from . import mission  # noqa: F401
                from .ppo import load

                if not self.policy_path.exists():
                    raise FileNotFoundError(f"no policy at {self.policy_path}. Train one with: roverluna train")
                self.policy = load(self.policy_path, "cuda:0" if wp.is_cuda_available() else "cpu")
            return self.policy


def run(policy_path):
    RoverLuna(policy_path).run()
