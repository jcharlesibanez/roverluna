"""The live view, without opening a window."""

import numpy as np
import pytest

from roverluna.panel import HEIGHT, ROW_H, ROWS_Y, Panel, headline
from roverluna.watch import HELP, Show, overlay


@pytest.fixture(scope="module")
def show():
    s = Show(None, "surface", 5, 0.1, 3, sun_elevation=25.0, speed=8)
    for _ in range(60):
        s.advance(0.1, budget=9.0)
    return s


def test_clock_runs_at_the_chosen_speed_and_pauses(show):
    show.key("a")
    t = show.now["t"]
    assert t == pytest.approx(60 * 0.1 * 8, abs=0.5)
    show.key("space")
    show.advance(1.0)
    assert show.now["t"] == t
    show.key("space")
    show.key("up")
    assert show.speed == 8
    show.key("down")
    assert show.speed == 6


def test_every_camera_gives_a_picture(show):
    seen = []
    for key in ("0", "1", "3", "o", "a"):
        assert show.key(key)
        img = show.view((160, 120))
        assert img.shape == (120, 160, 3) and img.std() > 10, key
        seen.append(img.astype(float))
    assert np.abs(seen[0] - seen[3]).mean() > 10
    assert not show.key("z") and not show.key("9")


def test_panel_shows_state_and_rows_can_be_clicked(show):
    img = np.asarray(show.draw_panel(HEIGHT))
    assert img.shape == (720, 400, 3)
    p = show.panel
    assert [p.row_at(ROWS_Y + ROW_H * k + 10) for k in range(5)] == [0, 1, 2, 3, None]
    low = dict(show.now, soc=np.array([1.0, 0.1, 1.0, 1.0]))
    assert (np.asarray(p.draw(low, show.seen, np.zeros((0, 4, 2)))) != img).any()
    layer = np.asarray(overlay(show, 900, 700, 1.0, True))
    assert layer.shape == (700, 900, 4) and len(HELP) > 5


def test_headline_reports_how_it_ends(show):
    row = dict(show.now, phase=3, status=["Parked", "Finished", "Tipped over", "Finished"])
    assert headline(row) == "Exploration finished"
    assert headline(dict(row, status=["Parked"] + ["Tipped over"] * 3)) == "All roverlings are out of action"
