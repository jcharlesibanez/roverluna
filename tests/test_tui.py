"""Worlds, rover placement, several rovers on one world, and the terminal interface."""

import argparse
import asyncio
import time

import numpy as np
import pytest

from roverluna.cli import DEFAULT_POLICY, build_parser
from roverluna.fleet import MAX_ROVERS, PALETTE, SPACING, Fleet, Rover, Site, add_rover, next_color
from roverluna.forms import TITLES, CommandScreen, Field, RunScreen, tidy
from roverluna.sites import mission_world
from roverluna.tui import FleetScreen, Home, LookScreen, RoverLuna, SurveyScreen, WorldScreen
from roverluna.widgets import MapView, Raster, logo


def test_noise_makes_a_world_rougher():
    flat, mid, rough = (Site(64, v, 7) for v in (0.0, 0.5, 1.0))
    step = lambda s: np.abs(np.diff(s.world.S)).mean()
    assert flat.relief < mid.relief < rough.relief
    assert 3 * step(flat) < step(rough)
    assert flat.world.rock.sum() < mid.world.rock.sum() < rough.world.rock.sum()
    assert np.array_equal(Site(64, 0.5, 7).world.S, mid.world.S)


@pytest.mark.parametrize("seed", range(6))
def test_even_a_small_rough_world_has_somewhere_to_park(seed):
    site = Site(32, 1.0, seed)
    assert site.world.size == pytest.approx(32) and site.spot([]) is not None


def test_rovers_get_their_own_color_and_place():
    site, rovers = Site(96, 0.4, 1), []
    while add_rover(site, rovers):
        pass
    assert len(rovers) == MAX_ROVERS == len({r.color for r in rovers})
    gaps = [np.hypot(a.x - b.x, a.y - b.y) for a in rovers for b in rovers if a is not b]
    assert min(gaps) >= SPACING
    assert next_color(rovers[0], rovers) in set(PALETTE) - {r.color for r in rovers}
    x, y = site.nearest(rovers[1].x, rovers[1].y, rovers[1:])
    assert min(np.hypot(x - r.x, y - r.y) for r in rovers[1:]) >= SPACING
    assert site.toward(rovers[0], 1, 0, rovers[1:])[0] > rovers[0].x


def test_teams_of_different_sizes_share_one_map():
    site = Site(48, 0.1, 5)
    fleet = Fleet(site, [Rover(14, 24, "Red", 1), Rover(34, 24, "Blue", 3)], None)
    for _ in range(int(45 / fleet.dt)):
        fleet.step()
    now = fleet.snapshot()
    assert [len(t["pos"]) for t in now["teams"]] == [2, 4]
    assert set(np.unique(now["owner"])) == {0, 1, 2} and set(np.unique(now["trail"])) == {0, 1, 2}
    assert 0.2 < now["explored"] <= 1 and not now["done"]
    # Each team knows ground that only the other one has seen.
    fleet._share()
    a, b = fleet.missions
    for m, other in ((a, 2), (b, 1)):
        theirs = fleet.owner == other
        assert float((m.map.known[0].any(0) & theirs).sum() / theirs.sum()) > 0.9


def test_logo_is_a_square_with_its_antidiagonal():
    rows = logo().plain.split("\n")
    assert len(rows) == 9 and {len(r) for r in rows} == {18}  # characters are twice as tall as wide
    assert set(rows[0]) == set(rows[-1]) == {"█"}
    assert rows[2][13] != " " and rows[6][4] != " " and rows[2][4] == rows[6][13] == " "


def test_a_survey_goes_into_the_cave_and_counts_it_apart():
    site, rovers = Site(48, 0.2, 3, "cave"), []
    add_rover(site, rovers)
    door = site.world.centerline[0, :2]
    assert np.hypot(rovers[0].x - door[0], rovers[0].y - door[1]) < 8, "the first rover parks at the way in"
    fleet = Fleet(site, rovers, None)
    for _ in range(int(150 / fleet.dt)):
        fleet.step()
    now = fleet.snapshot()
    assert now["cave"] > 0.1 and 0.1 < now["explored"] < 1
    assert now["owner"][1].any() and now["trail"][1].any()
    assert not (now["owner"][1].astype(bool) & ~fleet.roofed.cpu().numpy()).any(), "the lower layer is only for roofed ground"
    a, b = fleet.picture(0, 0, (64, 40)), fleet.picture(0, 1, (64, 40))
    assert a.shape == b.shape == (40, 64, 3) and (a != b).any() and a.std() > 5


def test_commands_see_the_same_world_as_the_interface():
    for kind in ("surface", "cave"):
        s = Site(64, 0.4, 9, kind)
        w, _ = mission_world(kind, s.world_seed, s.noise, s.size)
        assert np.array_equal(w.S, s.world.S) and np.array_equal(w.F, s.world.F)
    with pytest.raises(ValueError, match="48"):
        Site(32, 0.4, 9, "cave")


# --------------------------------------------------------------------------- the interface


async def until(p, check, seconds=60):
    """Wait for something that happens in the background."""
    end = time.time() + seconds
    while not check():
        assert time.time() < end, "took too long"
        await p.pause(0.05)


def interface(steps, size=(100, 34)):
    async def go():
        app = RoverLuna(DEFAULT_POLICY)
        async with app.run_test(size=size) as p:
            await p.pause()
            await steps(app, p)

    asyncio.run(go())


def test_every_command_is_in_the_menu():
    assert set(TITLES) == set(build_parser().commands)


def test_a_new_world_has_everything_by_default():
    async def steps(app, p):
        await p.press("enter")
        s = app.screen
        assert isinstance(s, WorldScreen)
        await until(p, lambda: s.site)
        assert s.site.size == 128 and s.site.kind == "cave" and s.site.tube_area > 200
        view = s.query_one(MapView)
        assert view.inside.any()
        with_cave = view.pixels.copy()
        await p.press("u")
        assert not view.inside.any() and (view.pixels != with_cave).any()
        # The forms of other commands start from this world.
        await p.press("w")
        form = app.screen
        assert isinstance(form, CommandScreen) and form.command == "watch"
        a = form.parser.parse_args(form.argv())
        assert (a.terrain, a.seed, a.difficulty, a.size) == ("cave", s.site.world_seed, 0.5, 128)

    interface(steps)


def test_only_the_last_world_asked_for_is_shown():
    async def steps(app, p):
        await p.press("enter")
        s = app.screen
        await p.press("4", "8", "tab", "2", "0", "tab", "tab", "right")
        await until(p, lambda: s.site)
        assert s._made(s.site) == s._wanted() == (48, 0.2, s.seed, "surface")
        await p.press("shift+tab", "shift+tab", "shift+tab", "3", "2", "tab", "tab", "tab", "left")
        await until(p, lambda: not s.busy)
        await p.press("enter")
        assert app.screen is s and s.site is None, "a cave does not fit on 32 m"

    interface(steps)


def test_the_world_can_be_seen_in_3d():
    async def steps(app, p):
        app.push_screen(LookScreen(Site(48, 0.3, 3, "cave")))
        await p.pause()
        s = app.screen
        picture = s.query_one(Raster)
        await until(p, lambda: picture.pixels is not None or "Error" in picture.note, 150)
        assert picture.note.startswith("Starting"), picture.note
        seen = []
        for name in ("From above", "The way in", "In the tube", "On the ground"):
            assert s.name_ == name
            await p.pause(0.2)
            await until(p, lambda: not s.dirty.is_set() and not app.gpu.locked())
            await p.pause(0.1)
            seen.append(picture.pixels.astype(float))
            assert seen[-1].std() > 8, name
            before = picture.pixels
            await p.press("right")
            await until(p, lambda: picture.pixels is not before)
            await p.press("tab")
        assert all(np.abs(a - b).mean() > 5 for i, a in enumerate(seen) for b in seen[:i])

    interface(steps)


@pytest.mark.parametrize("name", list(TITLES))
def test_forms_offer_every_option_and_leave_defaults_alone(name):
    async def steps(app, p):
        app.push_screen(CommandScreen(name))
        await p.pause()
        form = app.screen
        fields = {f.action.dest: f for f in form.query(Field)}
        assert set(fields) == {a.dest for a in form.parser._actions if not isinstance(a, argparse._HelpAction)}
        assert form.argv() == []
        if name == "pilot":
            await p.press("enter")
            assert app.screen is form and "required" in str(form.query_one("#error").content)
            await p.press("-", "3", "down", "2")
            assert form.argv() == ["-3", "2"]
        if name == "mission":
            fields["independent"].focus()
            await p.press("space")
            fields["minutes"].focus()
            await p.press("x", "enter")
            assert app.screen is form and "invalid float" in str(form.query_one("#error").content)
            await p.press("backspace", "2")
            fields["roverlings"].focus()
            await p.press("left")
            a = form.parser.parse_args(form.argv())
            assert a.independent and a.minutes == 2 and a.roverlings == 3
        if name == "evaluate":
            fields["terrain"].focus()
            await p.press("ctrl+u", *"cave", "space", *"lola")
            assert form.parser.parse_args(form.argv()).terrain == ["cave", "lola"]

    interface(steps)


def test_a_command_runs_and_can_be_stopped(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    page = tmp_path / "plan.html"

    async def steps(app, p):
        app.push_screen(CommandScreen("plan", dict(out=page, terrain="surface")))
        await p.pause()
        await p.press("enter")
        run = app.screen
        assert isinstance(run, RunScreen)
        await until(p, lambda: run.code is not None)
        assert run.code == 0 and page.exists()
        await p.pause()
        await p.press("o")
        assert opened == [page.as_uri()]
        await p.press("escape")
        assert isinstance(app.screen, CommandScreen)
        # A command that is still at work is not ended by one key press.
        app.push_screen(RunScreen("evaluate", ["--seconds", "9999"]))
        await p.pause()
        run = app.screen
        await p.press("escape")
        assert app.screen is run and run.process.poll() is None
        await p.press("escape")
        assert app.screen is not run
        assert run.process.poll() is not None

    interface(steps)


def test_output_is_tidied():
    assert tidy('{"driver": "policy", "goals": 3}\n') == "driver policy   goals 3"
    assert tidy("Module roverluna.field load on device") is None and tidy("{not json}") == "{not json}"


def test_from_the_logo_to_a_running_survey(monkeypatch):
    monkeypatch.setattr(RoverLuna, "simulator", lambda self: None)  # the classical driver needs no policy file

    async def steps(app, p):
        assert isinstance(app.screen, Home)
        await p.press("enter")
        world = app.screen
        assert isinstance(world, WorldScreen)
        await p.press("4", "8", "down", "2", "3", "down", "down", "right")  # 23 goes to the nearest step
        await until(p, lambda: world.site)
        await p.press("enter")
        s = app.screen
        assert isinstance(s, FleetScreen) and (s.site.size, s.site.noise, s.site.kind) == (48, 0.25, "surface")
        await p.press("a", "left", "left", "c")
        assert [r.roverlings for r in s.rovers] == [4, 2] and s.rovers[1].color == "Yellow"
        before = s.rovers[1].x, s.rovers[1].y
        await p.click(MapView, offset=(12, 9))
        assert (s.rovers[1].x, s.rovers[1].y) != before
        # The arrow keys choose rovers even when the list is too long for the window.
        await p.press("a", "a", "a", "a", "a", "up", "up")
        assert len(s.rovers) == MAX_ROVERS and s.selected == MAX_ROVERS - 3
        await p.press("d", "d", "d", "d")
        assert len(s.rovers) == 2
        await p.press("enter")
        run = app.screen
        assert isinstance(run, SurveyScreen)
        await until(p, lambda: run.failed or run.now and run.now["t"] > 1)
        assert run.failed is None
        # A 3D view of each robot in turn, also while paused.
        await p.press("space", "v")
        picture = run.query_one("#solid", Raster)
        await until(p, lambda: run.failed or picture.pixels is not None)
        assert run.failed is None and run.robot == (0, 1)
        before = picture.pixels
        await p.press("tab", "a")
        await until(p, lambda: run.failed or picture.pixels is not before)
        assert run.robot == (0, 2)
        await p.press("v")
        assert run.query_one(MapView).display and not picture.display
        await p.press("space", "escape")
        assert app.screen is run and run.paused, "one key press must not throw a survey away"
        await p.press("space")
        assert not run.paused
        await p.press("escape", "escape")
        assert app.screen is s and len(s.rovers) == 2

    interface(steps, (80, 24))
