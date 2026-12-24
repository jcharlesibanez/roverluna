"""Every roverluna command as a form in the terminal, and a screen that runs it and shows what it prints.

The forms are made from the command line's own list of options (cli.build_parser), so the two cannot drift apart.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import webbrowser
from pathlib import Path

from rich.text import Text
from textual import events, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Footer, RichLog, Static

from .widgets import FAINT, INK, RED, SOFT, Column

TITLES = {
    "watch": "Watch a mission in a 3D window",
    "drive": "Drive a robot yourself",
    "mission": "Run or film a mission",
    "bench": "Compare a measured drive",
    "study": "Compare mission designs",
    "schema": "Show study inputs",
    "validate": "Check a study and its budget",
    "history": "Find past experiments",
    "results": "Read experiment results",
    "events": "Inspect robot events",
    "compare": "Compare two experiments",
    "plan": "Plan a deployment in the browser",
    "body": "Inspect or design a celestial body",
    "train": "Train a driver",
    "improve": "Continuously improve a driver",
    "benchmark": "Compare exploration drivers",
    "evaluate": "Score a driver",
    "export": "Export a driver for a robot",
    "pilot": "Drive a real robot",
}


def as_text(value):
    """A default as it would be typed."""
    if value is None:
        return ""
    return " ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


class Field(Widget, can_focus=True):
    """One option of a command: on or off, one of several, or typed."""

    DEFAULT_CSS = "Field { height: 1; }"
    BINDINGS = [Binding("left", "turn(-1)", "Change", key_display="←→"), Binding("right", "turn(1)", show=False)]

    def __init__(self, action: argparse.Action, value=None):
        super().__init__()
        self.action = action
        self.name_ = action.dest.replace("_", " ")
        self.flag, self.many = action.nargs == 0, action.nargs not in (None, 0)
        self.options = [] if self.flag or self.many or not action.choices else [str(c) for c in action.choices]
        self.default = False if self.flag else as_text(action.default)
        self.value = self.default if value is None else value if self.flag else as_text(value)

    def argv(self):
        """What to put on the command line, which is nothing while the value is the default."""
        if self.flag:
            return [self.action.option_strings[0]] if self.value else []
        if self.value == self.default or not self.value.strip():
            return []
        words = shlex.split(self.value) if self.many else [self.value.strip()]
        return [*self.action.option_strings[-1:], *words]

    @property
    def help(self):
        extra = f" Any of: {', '.join(map(str, self.action.choices))}." if self.many and self.action.choices else ""
        text = self.action.help or ""
        return text[:1].upper() + text[1:].rstrip(".") + "." * bool(text) + extra

    def render(self):
        on = self.has_focus
        value = ("yes" if self.value else "no") if self.flag else self.value
        body = Text(value or ("needed" if not self.action.option_strings else "not set"), style=(f"bold {INK}" if on else INK) if value else FAINT)
        if on:
            body = Text.assemble(("‹ ", RED), body, (" ›", RED)) if self.flag or self.options else body.append("▏", RED)
        return Text.assemble(("▌ " if on else "  ", RED), (f"{self.name_:<16}", INK if on else SOFT), body)

    def action_turn(self, step):
        if self.flag:
            self.value = not self.value
        elif self.options:
            i = self.options.index(self.value) + step if self.value in self.options else 0
            self.value = self.options[min(max(i, 0), len(self.options) - 1)]
        self.refresh()

    def on_key(self, event: events.Key):
        if self.flag or self.options:
            if event.key == "space":
                event.stop()
                self.action_turn(1)
            return
        if event.key == "backspace":
            self.value = self.value[:-1]
        elif event.key == "ctrl+u":
            self.value = ""
        elif event.is_printable and event.character:
            self.value += event.character
        else:
            return
        event.stop()
        self.refresh()

    def on_paste(self, event: events.Paste):
        if not (self.flag or self.options):
            self.value += event.text.strip().replace("\n", " ")
            self.refresh()

    def on_click(self):
        if self.flag:
            self.action_turn(1)


class CommandScreen(Screen):
    """A form for one command. given fills in some of its options."""

    BINDINGS = [Binding("up", "app.focus_previous", "Move", key_display="↑↓"), Binding("down", "app.focus_next", show=False),
                Binding("enter", "run", "Run", priority=True), Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, name, given=None):
        super().__init__()
        from .cli import build_parser

        self.command, self.given = name, given or {}
        self.parser = build_parser().commands[name]

    def compose(self) -> ComposeResult:
        with Vertical(id="form"):
            yield Static(TITLES.get(self.command, self.command), classes="heading")
            yield Static(self.parser.description or "", id="about")
            with Column():
                for a in self.parser._actions:
                    if not isinstance(a, argparse._HelpAction):
                        yield Field(a, self.given.get(a.dest))
            yield Static(id="help")
            yield Static(id="error")
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query(Field).first().focus()

    def on_descendant_focus(self, event):
        if isinstance(event.widget, Field):
            self.query_one("#help", Static).update(event.widget.help)

    def argv(self):
        fields = sorted(self.query(Field), key=lambda f: bool(f.action.option_strings))  # those without a flag come first
        return [w for f in fields for w in f.argv()]

    def action_run(self):
        try:
            argv = self.argv()
        except ValueError as e:  # an open quote
            return self.query_one("#error", Static).update(str(e))
        said = io.StringIO()
        try:
            with contextlib.redirect_stderr(said):
                self.parser.parse_args(argv)
        except SystemExit:
            return self.query_one("#error", Static).update(said.getvalue().strip().split("error: ")[-1])
        self.query_one("#error", Static).update("")
        self.app.push_screen(RunScreen(self.command, argv))


def tidy(line):
    """Make a line of output easier to read. None for lines that only report the simulator starting up."""
    line = line.rstrip()
    if line.startswith(("Warp ", "Module ", "   CUDA", "   Devices", "   Kernel", '     "c')):
        return None
    if line.startswith("{") and line.endswith("}"):
        with contextlib.suppress(ValueError):
            return "   ".join(f"{k} {v}" for k, v in json.loads(line).items())
    return line


class RunScreen(Screen):
    """A command at work, as a separate process, so that it cannot disturb the interface."""

    BINDINGS = [Binding("s", "halt", "Stop"), Binding("o", "open", "Open the result"), Binding("escape", "leave", "Back")]

    def __init__(self, command, argv):
        super().__init__()
        self.command, self.words = command, [command, *argv]
        self.process, self.code, self.halted, self.asked = None, None, False, False
        self.result = None  # the last file the command said it made

    def compose(self) -> ComposeResult:
        with Vertical(id="form"):
            yield Static(TITLES.get(self.command, self.command), classes="heading")
            yield Static(Text("roverluna " + shlex.join(self.words), style=SOFT), id="about")
            yield RichLog(id="output", wrap=True)
            yield Static(id="state")
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query_one(RichLog).focus()
        self.process = subprocess.Popen([sys.executable, "-m", "roverluna.cli", *self.words], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        self._state()
        self.follow()

    def on_unmount(self):
        self.halt()

    @work(thread=True)
    def follow(self):
        for line in self.process.stdout:
            text = tidy(line)
            if text is not None:
                self._tell(self._line, text)
        self._tell(self._done, self.process.wait())

    def _tell(self, fn, *args):
        # The screen, or the whole interface, may be gone by the time the process says something.
        with contextlib.suppress(RuntimeError):
            if self.is_attached:
                self.app.call_from_thread(fn, *args)

    def _line(self, text):
        first, _, rest = text.partition(" ")
        if first in ("Open", "Saved"):
            self.result = rest if rest.startswith(("file:", "http://127.0.0.1:")) else Path(rest).resolve().as_uri()
        if self.is_attached:
            self.query_one(RichLog).write(Text(text))

    def _done(self, code):
        self.code = code
        if self.is_attached:
            self._state()

    def _state(self):
        if self.code is None:
            text = Text("Running. Press Escape again to stop it and go back." if self.asked else "Running", style=RED if self.asked else INK)
        elif self.halted:
            text = Text("Stopped", style=INK)
        else:
            text = Text("Finished", style=INK) if self.code == 0 else Text(f"Failed (exit code {self.code})", style=RED)
        self.query_one("#state", Static).update(text)

    def halt(self):
        """Ask the process to end, and make it if it does not."""
        if self.process and self.process.poll() is None:
            self.halted = True
            self.process.terminate()
            try:
                self.process.wait(3)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def action_open(self):
        """Show the page or film that the command made, in the browser."""
        if self.result:
            webbrowser.open(self.result)
        else:
            self.notify("There is no file to open yet.")

    def action_halt(self):
        self.halt()

    def action_leave(self):
        """Ask once before ending a command that is still at work."""
        if self.code is None and not self.asked:
            self.asked = True
            self._state()
            return
        self.app.pop_screen()
