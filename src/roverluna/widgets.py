"""Building blocks of the terminal interface: pictures made of characters, sliders and choices."""

from __future__ import annotations

import numpy as np
from rich.color import Color
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from scipy.ndimage import gaussian_filter
from textual import events
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.message import Message
from textual.reactive import reactive
from textual.strip import Strip
from textual.widget import Widget

from .fleet import PALETTE, SUN_AZIMUTH

RED, INK, SOFT, FAINT, NIGHT = "#e5322d", "#ece9e4", "#97949c", "#4a4850", "#0c0c10"


def hexed(name):
    return "#%02x%02x%02x" % PALETTE[name]


def logo(n=18, line=2):
    """A red square with a red line along its antidiagonal, two pixels to each character."""
    y, x = np.mgrid[:n, :n]
    on = (np.minimum(x, y) < line) | (np.maximum(x, y) >= n - line) | (np.abs(x + y - (n - 1)) < line)
    glyph = {(True, True): "█", (True, False): "▀", (False, True): "▄", (False, False): " "}
    return Text("\n".join("".join(glyph[bool(a), bool(b)] for a, b in zip(on[k], on[k + 1])) for k in range(0, n, 2)), style=RED, no_wrap=True)


def bar(share, width, color, back=FAINT):
    """A thin horizontal meter."""
    k = int(round(min(max(share, 0.0), 1.0) * width))
    return Text.assemble(("━" * k, color), ("━" * (width - k), back))


# --------------------------------------------------------------------------- pictures


class Raster(Widget):
    """An image, two pixels to each character, in the middle of the space there is. Marks are characters on top of it."""

    DEFAULT_CSS = "Raster { width: 1fr; height: 1fr; }"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.pixels, self.marks, self.note = None, {}, ""

    def put(self, pixels):
        """Show an (h, w, 3) uint8 image. h must be even."""
        self.pixels = pixels
        self.refresh()

    def say(self, note):
        """Text to show while there is no picture."""
        self.note, self.pixels = note, None
        self.refresh()

    def _origin(self):
        h, w = self.pixels.shape[:2]
        return max((self.size.width - w) // 2, 0), max((self.size.height - h // 2) // 2, 0)

    def render_line(self, y):
        blank = Style(color=SOFT, bgcolor=NIGHT)
        if self.pixels is None:
            text = self.note.center(self.size.width)[: self.size.width] if y == self.size.height // 2 else " " * self.size.width
            return Strip([Segment(text, blank)], self.size.width)
        h, n = self.pixels.shape[:2]
        left, top = self._origin()
        row = y - top
        if not 0 <= row < h // 2:
            return Strip([Segment(" " * self.size.width, blank)], self.size.width)
        a, b = self.pixels[2 * row].tolist(), self.pixels[2 * row + 1].tolist()
        out = [Segment(" " * left, blank)]
        for x in range(n):
            mark = self.marks.get((row, x))
            if mark is None:
                out.append(Segment("▀", Style(color=Color.from_rgb(*a[x]), bgcolor=Color.from_rgb(*b[x]))))
            else:
                ch, style, keep = mark
                out.append(Segment(ch, style + Style(bgcolor=Color.from_rgb(*a[x])) if keep else style))
        out.append(Segment(" " * max(self.size.width - left - n, 0), blank))
        return Strip(out, left + n + max(self.size.width - left - n, 0)).crop(0, self.size.width)


class MapView(Raster):
    """The world from above, with robots drawn on top. The tube shows through the ground, in blue."""

    DEFAULT_CSS = "MapView { width: 1fr; height: 1fr; }"

    class Picked(Message):
        def __init__(self, x, y):
            super().__init__()
            self.x, self.y = x, y

    def __init__(self, **kw):
        super().__init__(**kw)
        self.site, self.rovers, self.selected, self.live = None, [], None, None
        self.base, self.inside, self.see_through = None, None, True

    def show(self, site, rovers=(), selected=None, live=None):
        if site is not self.site:
            self.site, self.base = site, None
        self.rovers, self.selected, self.live = list(rovers), selected, live
        self._paint()
        self.refresh()

    def toggle_cave(self):
        self.see_through, self.base = not self.see_through, None
        self._paint()
        self.refresh()

    def on_resize(self):
        self.base = None
        self._paint()

    def _shade(self, n):
        """Sunlit relief at n x n pixels. The contrast is absolute, so a flat world looks flat."""
        w = self.site.world
        step = w.size / n
        a = np.radians(SUN_AZIMUTH)
        c, s = np.cos(a), np.sin(a)
        at = ((np.arange(n) + 0.5) * step / w.res).astype(int)
        at = np.ix_(at[::-1], at)

        gain = min(max(step / 0.5, 1.0), 2.2)  # coarse pixels average slopes away

        def lit(z):
            z = gaussian_filter(z, max(0.45 * step / w.res, 0.8))
            broad = gaussian_filter(z[::4, ::4], 3.0 / w.res / 4)
            broad = np.kron(broad, np.ones((4, 4), np.float32))[: len(z), : len(z)]
            gy, gx = np.gradient(z, w.res)
            # A weaker light from the side keeps ridges that point at the Sun visible. Hollows are darker than rises.
            v = 0.48 - gain * ((gx * c + gy * s) + 0.35 * (gx * s - gy * c)) + 0.55 * gain * np.clip(z - broad, -0.25, 0.25)
            return v[at]

        height = w.ground[at]
        v = np.clip(lit(w.ground) + 0.05 * np.clip(height - np.median(height), -3, 3), 0.1, 1.0)[..., None]
        body = getattr(self.site, "body", None)
        hi = np.array([214.0, 208.0, 198.0])
        if body is not None and body.id != "moon":
            tint = np.array(body.appearance.surface_rgb, float)
            tint = tint / max(tint.mean(), 1e-3)
            hi = np.clip(hi * tint, 40.0, 250.0)
        img = (1 - v) * np.array([14.0, 14, 19]) + v * hi
        self.inside = self.site.tube[at] & self.see_through
        if self.inside.any():
            v = np.clip(lit(w.F), 0.1, 1.0)[..., None]
            cave = (1 - v) * np.array([8.0, 14, 30]) + v * np.array([105.0, 150, 215])
            img = np.where(self.inside[..., None], 0.2 * img + 0.75 * cave, img)
        return img

    def _paint(self):
        self.pixels, self.marks = None, {}
        n = min(self.size.width, 2 * self.size.height) // 2 * 2
        if self.site is None or n < 8:
            return
        if self.base is None or len(self.base) != n:
            self.base = self._shade(n)
        img, size = self.base.copy(), self.site.size
        if self.live:
            colors = np.array([(0, 0, 0)] + [PALETTE[r.color] for r in self.rovers], float)
            owner, trail = self.live["owner"], self.live["trail"]
            cells = owner.shape[-1]
            res = size / cells
            c = np.minimum(((np.arange(n) + 0.5) * size / n / res).astype(int), cells - 1)
            who = np.where(self.inside, *(owner[k][np.ix_(c[::-1], c)] for k in (1, 0)))
            light = img.mean(-1, keepdims=True) / 210
            # Ground lights up in the color of the team that saw it first.
            img = np.where((who > 0)[..., None], 0.45 * img + 0.62 * colors[who] * (0.25 + light), 0.55 * img)
            px = lambda v: np.minimum(((v + 0.5) * res / size * n).astype(int), n - 1)
            for layer in (0, 1)[: 1 + self.see_through]:
                y, x = np.nonzero(trail[layer])
                img[n - 1 - px(y), px(x)] = 0.25 * 255 + 0.75 * colors[trail[layer][y, x]]
            for team in self.live["teams"]:
                if "overlay" in team:
                    for bit, color in ((64, (90, 245, 255)), (128, (255, 75, 75))):
                        y, x = np.nonzero(team["overlay"] & bit)
                        img[n - 1 - px(y), px(x)] = color
        self.pixels = np.clip(img, 0, 255).astype(np.uint8)
        for i, r in enumerate(self.rovers):
            color, team = hexed(r.color), self.live["teams"][i] if self.live else None
            if team and team["out"]:
                for x, y, _ in team.get("rallies", ()):
                    self._mark(x, y, "◆", Style(color="#ffd564", bold=True), keep=True)
                for s, (x, y) in enumerate(team["pos"][1:]):
                    lost = team["status"][s + 1] in ("Tipped over", "Out of power")
                    leader = team.get("leaders") and team["leaders"][s] == s + 1
                    self._mark(x, y, "✕" if lost else ("★" if leader else "●"), Style(color="#ff5040" if lost else "#ffffff", bold=True), keep=True)
            x, y = team["pos"][0] if team else (r.x, r.y)
            picked = self.selected == i
            self._mark(x, y, f"[{i + 1}]" if picked else f" {i + 1} ", Style(color="#101014", bgcolor=color, bold=True))
        if self.live:
            notes = [(note, team, hexed(rover.color)) for team, rover in zip(self.live["teams"], self.rovers)
                     for note in team.get("observations", ())]
            for note, team, color in sorted(notes, key=lambda item: -item[0]["time_s"]):
                scout = note["scout"]
                x, y = team["pos"][scout]
                self._bubble(x, y, note["label"], color)

    def _bubble(self, x, y, label, color):
        """Anchor the tail to the scout, keeping robot markers and newer bubbles visible."""
        n = len(self.pixels)
        row = int((1 - y / self.site.size) * n / 2)
        col = int(x / self.site.size * n)
        text = f" {label} "
        if len(text) > n:
            return
        for direction, tip in ((-1, "▼"), (1, "▲")):
            tail = (row + direction, col)
            line = row + 2 * direction
            if not (0 <= line < n // 2 and 0 <= col < n) or tail in self.marks:
                continue
            for offset in (len(text) // 2, 1, len(text) - 2):
                left = max(0, min(col - offset, n - len(text)))
                if any((line, left + i) in self.marks for i in range(len(text))):
                    continue
                self.marks[tail] = (tip, Style(color=color), True)
                style = Style(color=NIGHT, bgcolor=color, bold=True)
                for i, ch in enumerate(text):
                    self.marks[line, left + i] = (ch, style, False)
                return

    def _mark(self, x, y, text, style, keep=False):
        """Put text on the map at a place in metres. keep leaves the ground colour behind it."""
        n, size = len(self.pixels), self.site.size
        row, col = int((1 - y / size) * n / 2), int(x / size * n) - len(text) // 2
        for k, ch in enumerate(text):
            if 0 <= row < n // 2 and 0 <= col + k < n:
                self.marks[row, col + k] = (ch, style, keep)

    def on_click(self, event: events.Click):
        if self.pixels is None:
            return
        n, (left, top) = len(self.pixels), self._origin()
        x, y = event.x - left, event.y - top
        if 0 <= x < n and 0 <= y < n // 2:
            self.post_message(self.Picked((x + 0.5) / n * self.site.size, (1 - (y + 0.5) / (n / 2)) * self.site.size))


# --------------------------------------------------------------------------- controls


class Slider(Widget, can_focus=True):
    """A number to set with the arrow keys, by typing, or with the mouse."""

    DEFAULT_CSS = "Slider { height: 4; }"
    BINDINGS = [Binding("left", "nudge(-1)", "Change", key_display="←→"), Binding("right", "nudge(1)", show=False),
                Binding("home", "edge(0)", show=False), Binding("end", "edge(1)", show=False), Binding("backspace", "rub", show=False)]
    value = reactive(0)

    class Changed(Message):
        def __init__(self, control):
            super().__init__()
            self._control = control

        @property
        def control(self):
            return self._control

    def __init__(self, title, unit, values, value, hint, **kw):
        super().__init__(**kw)
        self.title, self.unit, self.values, self.hint = title, unit, list(values), hint
        self.typed = ""
        self.set_reactive(Slider.value, value)

    def render(self):
        w, on = max(self.size.width, 10), self.has_focus
        k = round(self.values.index(self.value) / (len(self.values) - 1) * (w - 1))
        number = f"{self.typed}▏" if self.typed else f"{self.value}"
        top = Text.assemble((self.title, f"bold {INK}" if on else SOFT))
        right = Text.assemble((number, f"bold {INK}" if on else INK), (f" {self.unit}", SOFT))
        top.append(" " * max(w - top.cell_len - right.cell_len, 1))
        color = RED if on else SOFT
        track = Text.assemble(("━" * k, color), ("●", color), ("━" * (w - 1 - k), FAINT))
        return Text("\n").join([top.append_text(right), track, Text(self.hint(self.value), style=SOFT)])

    def watch_value(self):
        self.post_message(self.Changed(self))

    def _set(self, v):
        self.value = min(self.values, key=lambda x: (abs(x - v), x))

    def action_nudge(self, step):
        self.commit()
        i = self.values.index(self.value) + step
        self.value = self.values[min(max(i, 0), len(self.values) - 1)]

    def action_edge(self, end):
        self.typed = ""
        self.value = self.values[-1 if end else 0]

    def action_rub(self):
        self.typed = self.typed[:-1]
        self.refresh()

    def commit(self):
        """Accept a typed number, moved to the nearest one that is allowed."""
        if self.typed:
            raw, self.typed = self.typed, ""
            try:
                self._set(float(raw) if "." in raw or any(isinstance(v, float) for v in self.values) else int(raw))
            except ValueError:
                pass
            self.refresh()

    def on_key(self, event: events.Key):
        if event.character and (event.character.isdigit() or event.character == ".") and event.character.isascii():
            event.stop()
            is_float = any(isinstance(v, float) for v in self.values)
            if event.character == "." and (not is_float or "." in self.typed):
                return
            self.typed = (self.typed + event.character)[-5:]
            if not is_float and len(self.typed) == len(str(self.values[-1])):
                self.commit()
            self.refresh()

    def on_blur(self):
        self.commit()

    def on_click(self, event: events.Click):
        if event.y == 1:
            self.typed = ""
            self.value = self.values[round(min(max(event.x / max(self.size.width - 1, 1), 0), 1) * (len(self.values) - 1))]


class Column(VerticalScroll, can_focus=False, inherit_bindings=False):
    """Scrolls to whatever has the focus, and leaves the arrow keys for moving between controls."""


class Choice(Widget, can_focus=True):
    """One of a few things, picked with the arrow keys or the mouse."""

    DEFAULT_CSS = "Choice { height: 3; }"
    BINDINGS = [Binding("left", "nudge(-1)", "Change", key_display="←→"), Binding("right", "nudge(1)", show=False)]
    value = reactive(None)

    class Changed(Message):
        def __init__(self, control):
            super().__init__()
            self._control = control

        @property
        def control(self):
            return self._control

    def __init__(self, title, options, value, *, compact=False, **kw):
        """options is a dict of value: label."""
        super().__init__(**kw)
        self.title, self.options, self.compact = title, options, compact
        self.set_reactive(Choice.value, value)

    def set_options(self, options, value=None):
        self.options = dict(options)
        if value is not None and value in self.options:
            self.value = value
        elif self.value not in self.options and self.options:
            self.value = next(iter(self.options))
        self.refresh()

    def render(self):
        on = self.has_focus
        if self.compact:
            keys = list(self.options)
            idx = keys.index(self.value) if self.value in keys else 0
            label = self.options.get(self.value, str(self.value))
            line = Text.assemble(
                ("‹ " if idx > 0 else "  ", RED if on else SOFT),
                (f" {label} ", f"bold #ffffff on {RED}" if on else f"bold {INK} on {FAINT}"),
                (" ›" if idx < len(keys) - 1 else "  ", RED if on else SOFT),
                (f"  {idx + 1}/{len(keys)}", SOFT),
            )
            return Text("\n").join([Text(self.title, style=f"bold {INK}" if on else SOFT), line])
        line = Text()
        for v, label in self.options.items():
            style = (f"bold #ffffff on {RED}" if on else f"bold {INK} on {FAINT}") if v == self.value else SOFT
            line.append(f" {label} ", style).append(" ")
        return Text("\n").join([Text(self.title, style=f"bold {INK}" if on else SOFT), line])

    def watch_value(self):
        self.post_message(self.Changed(self))

    def action_nudge(self, step):
        names = list(self.options)
        if not names:
            return
        i = (names.index(self.value) if self.value in names else 0) + step
        self.value = names[min(max(i, 0), len(names) - 1)]

    def on_click(self, event: events.Click):
        if self.compact:
            if event.y == 1:
                self.action_nudge(-1 if event.x < 3 else 1)
            return
        at = 0
        for v, label in self.options.items():
            at += len(label) + 3
            if event.y == 1 and event.x < at:
                self.value = v
                return


class TextLine(Widget, can_focus=True):
    """A compact single-line text field matching Slider and Choice styling."""

    DEFAULT_CSS = "TextLine { height: 3; }"
    value = reactive("")

    class Changed(Message):
        def __init__(self, control):
            super().__init__()
            self._control = control

        @property
        def control(self):
            return self._control

    def __init__(self, title, value="", placeholder="", max_len=48, **kw):
        super().__init__(**kw)
        self.title, self.placeholder, self.max_len = title, placeholder, max_len
        self.set_reactive(TextLine.value, value)

    def render(self):
        on = self.has_focus
        body = Text(self.value or self.placeholder, style=(f"bold {INK}" if on else INK) if self.value else FAINT)
        if on:
            body.append("▏", RED)
        return Text("\n").join([Text(self.title, style=f"bold {INK}" if on else SOFT), Text.assemble(("▌ " if on else "  ", RED), body)])

    def watch_value(self):
        self.post_message(self.Changed(self))

    def on_key(self, event: events.Key):
        if event.key == "backspace":
            self.value = self.value[:-1]
        elif event.key == "ctrl+u":
            self.value = ""
        elif event.is_printable and event.character and len(self.value) < self.max_len:
            self.value += event.character
        else:
            return
        event.stop()
        self.refresh()
