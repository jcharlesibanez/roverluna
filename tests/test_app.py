"""The window's screens, frame by frame, without opening a window."""

import time

import numpy as np
import pytest
from PIL import Image

from roverluna import app as module
from roverluna import tape
from roverluna.app import App, Choose, Home, Past, Spectate
from roverluna.tape import tapes
from roverluna.watch import Replay, Ride, Show


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setattr(tape, "ROOT", tmp_path / "experiments")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(App, "policy", lambda self: None)  # the classical driver needs no policy file
    a = App(None)
    a.size = (960, 540)
    a.caves.pick.update(size=48, ground=0.15)
    yield a
    a.close()


def until(a, check, seconds=120, dt=0.05):
    """Draw frames until something has happened. Returns the last picture."""
    end, view = time.time() + seconds, None
    while not check():
        assert time.time() < end, "took too long"
        new = a.frame(dt)[0]
        view = new if new is not None else view
        time.sleep(0.002)
    return view


def hit(a, what):
    """Click on something that is drawn."""
    a.frame(0.0)
    x0, y0, x1, y1 = next(box for box, h in a.ink.hits if h == what)
    a.point((x0 + x1) / 2, (y0 + y1) / 2)
    a.button(True)
    a.button(False)


def test_run_an_experiment_then_watch_it_again(window):
    a = window
    assert isinstance(a.screen, Home) and len(Home.ITEMS) == 3
    a.press("enter")
    assert isinstance(a.screen, Choose)
    a.press("enter")
    assert isinstance(a.screen, Choose), "there is no cave to start in yet"
    until(a, lambda: a.caves.cave)
    first = a.caves.cave
    seen = []
    for _ in first.views:
        seen.append(a.frame(0.1)[0].astype(float))
        assert seen[-1].std() > 8
        a.press("tab")
    assert np.abs(seen[0] - seen[1]).mean() > 5
    # Another cave, and back to the same one.
    a.press("right")
    until(a, lambda: a.caves.cave)
    assert a.caves.cave is not first
    hit(a, ("cave", -1))
    assert a.caves.cave is first
    hit(a, "go")
    s = a.screen
    assert isinstance(s, Spectate)
    until(a, lambda: s.show or s.error)
    assert s.error is None and type(s.show) is Show and s.show.world is first.world
    s.show.speed = 8
    until(a, lambda: s.show.now["t"] > 45, 200, 0.1)
    assert s.panel and a.edge() < a.size[0]
    a.press("2")
    assert s.show.focus == 2 and s.show.mode == "follow"
    # The diagnosis view takes half of the window, and gives it back.
    edge = a.edge()
    a.press("d")
    assert s.diagnosing and a.edge() < edge
    a.side_t = 0.0
    until(a, lambda: s.show.diagnosis and s.show.diagnosis.img)
    a.press("1")
    assert s.show.diagnosis.scout == 1
    a.point(a.edge() + 60, 100)
    span, far = s.show.diagnosis.span, s.show.dist
    a.screen.scroll(1)
    assert s.show.diagnosis.span < span and s.show.dist == far
    a.press("d")
    assert a.edge() == edge
    a.press("2")
    end = s.show.now
    assert a.press("escape") and isinstance(a.screen, Choose)

    a.press("escape")
    hit(a, 2)
    assert isinstance(a.screen, Past) and len(a.screen.folders) == 1
    hit(a, 0)
    r = a.screen
    until(a, lambda: r.show or r.error)
    assert r.error is None and isinstance(r.show, Replay)
    assert r.show.length == pytest.approx(end["t"])
    until(a, lambda: r.show.clock > 1)
    r.show.seek(1e9)
    np.testing.assert_allclose(r.show.now["qpos"], end["qpos"])
    assert r.show.now["status"] == end["status"] and r.show.done
    a.press("left")
    assert r.show.clock == pytest.approx(r.show.length - 10)
    hit(a, "seek")
    assert r.show.clock == pytest.approx(r.show.length / 2, rel=0.05)
    assert a.frame(0.05)[0].std() > 5
    a.press("escape")
    assert len(tapes(tape.ROOT)) == 1, "watching again must not record again"
    a.press("escape")
    assert isinstance(a.screen, Home) and not a.press("escape")


def test_drive_a_scout(window):
    a = window
    a.press("2")
    assert a.screen.drive
    until(a, lambda: a.caves.cave)
    a.press("enter")
    s = a.screen
    until(a, lambda: s.show or s.error)
    assert s.error is None and isinstance(s.show, Ride) and not s.panel
    start = s.show.now["pos"][0].copy()
    a.held.add("w")
    until(a, lambda: s.show.now["t"] > 8)
    assert np.linalg.norm(s.show.now["pos"][0, :2] - start[:2]) > 1.0
    assert a.frame(0.05)[0].std() > 5
    a.press("backspace")
    assert np.linalg.norm(s.show.now["pos"][0, :2] - start[:2]) < 0.1


def test_every_option_can_be_changed_and_errors_are_shown(window, monkeypatch):
    monkeypatch.setattr(module, "Cave", lambda *a: (_ for _ in ()).throw(ValueError("No cave fits")))
    a = window
    a.press("1")
    before = dict(a.caves.pick)
    for _ in a.screen.rows:
        a.press("down")
        a.press("right")
    assert all(a.caves.pick[name] != before[name] for name, *_ in a.screen.rows)
    until(a, lambda: a.caves.error)
    a.frame(0.0)
    assert a.caves.error == "No cave fits"
    a.press("enter")
    assert isinstance(a.screen, Choose)


def test_short_runs_are_not_kept_and_bad_terrain_is_refused(tmp_path):
    s = Show(None, "surface", 5, 0.1, 1, size=32)
    assert s.tape.save(root=tmp_path) is None and not tapes(tmp_path)
    s.tape.rows[-1]["t"] = 30.0
    s.tape.info["fingerprint"] += 1
    folder = s.tape.save(np.zeros((90, 160, 3), np.uint8), tmp_path)
    assert tapes(tmp_path) == [folder] and Image.open(folder / "picture.jpg").size == (160, 90)
    with pytest.raises(ValueError, match="terrain"):
        Replay(folder)
