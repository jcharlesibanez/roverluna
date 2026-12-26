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



def test_frontier_map_and_legacy_tape(show, tmp_path):
    import json
    from roverluna.panel import EDGE, RALLY, TABOO
    from roverluna.tape import Tape, load_tape

    seen = show.mission.frontier_overlay()
    assert seen.dtype == np.uint8
    assert np.array_equal(seen & 63, show.mission.seen_by())
    row = dict(show.now, leaders=[1, 1, 1], rallies=[[12, 12, 0]], open_frontiers=2)
    seen[12:18, 10:18] = 64
    seen[12:18, 20:28] = 128
    panel = Panel(show.world, 3)
    img = np.asarray(panel.draw(row, seen, np.zeros((0, 4, 2))))
    for color in EDGE, TABOO, RALLY:
        assert (img == color).all(-1).any()
    tape = Tape(show.world, dict(body=show.body.to_dict()))
    tape.add(row, seen)
    folder = tape.save(root=tmp_path)
    _, rows, maps = load_tape(folder)
    assert rows[0]["leaders"] == [1, 1, 1] and np.array_equal(maps.at(row["t"]), seen)
    file = folder / "info.json"
    data = json.loads(file.read_text())
    del data["telemetry"]
    file.write_text(json.dumps(data))
    _, rows, _ = load_tape(folder)
    assert panel.draw(rows[0], seen & 63, np.zeros((0, 4, 2))).size == (400, 720)
