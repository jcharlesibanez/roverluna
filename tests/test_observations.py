import json
from types import SimpleNamespace

import numpy as np
import pytest

from roverluna.observations import FieldNotes, Journal, describe, inbox, openings
from roverluna.sensors import MAX_RANGE, N_AZ
from roverluna.widgets import MapView


def scan():
    angles = np.arange(N_AZ) * 2 * np.pi / N_AZ
    radii = np.linspace(0.45, 2.5, 9)[:, None]
    p = np.zeros((9, N_AZ, 3))
    p[..., 0] = radii * np.cos(angles)
    p[..., 1] = radii * np.sin(angles)
    p[..., 2] = -0.17
    ranges = np.linalg.norm(p, axis=2)
    return p, ranges


def test_local_terrain_geometry_and_missing_returns():
    p, r = scan()
    assert describe(p, r, False)[0] == "Level ground"
    p[..., 2] += 0.2 * p[..., 0]
    label, data = describe(p, r, False)
    assert label == "Hillside"
    assert data["slope_deg"] == 11.3
    assert describe(p, r * 0 + MAX_RANGE, False) is None
    p, r = scan()
    p[6:, :, 2] += 0.27
    assert describe(p, r, False)[0] == "Possible crater"
    p, r = scan()
    p[::2, :, 2] += 0.22
    assert describe(p, r, False)[0] == "Rough ground"


@pytest.mark.parametrize("width,label", [(3, "Narrow passage"), (6, "Cave passage"), (10, "Wide chamber")])
def test_cave_inference_requires_surrounding_high_returns(width, label):
    p, r = scan()
    p[-2, :, :2] *= width / (2 * np.linalg.norm(p[-2, 0, :2]))
    p[-2, :, 2] = 0.15
    assert describe(p, r, True)[0] != label
    p[-1, :, 2] = 1.2
    name, measures = describe(p, r, True)
    assert name == label and measures["span_m"] == width
    assert describe(p, r, False)[0] != label


def test_openings_crossing_forward_direction_count_once():
    mask = np.zeros(N_AZ, bool)
    mask[[-1, 0, 1, 10, 11, 12, 21, 22, 23, 26]] = True
    assert openings(mask) == 3
    p, r = scan()
    p[-1, :, 2] = 1.2
    p[-2, :, 2] = 0.15
    p[-2, mask, :2] *= 4
    assert describe(p, r, True)[0] == "Possible junction"


def test_log_survives_bubbles_and_deduplicates(tmp_path):
    notes = FieldNotes()
    finding = ("Cave passage", {"span_m": 6.2})
    for t in range(3):
        notes.sample(t, 1, np.zeros(3), finding)
        notes.sample(t, 2, np.ones(3), finding)
    assert len(notes.events) == 1
    assert notes.recent(12)[0]["scout"] == 1
    assert not notes.recent(13)
    journal = Journal("tube", tmp_path)
    for _ in range(2):
        journal.update([SimpleNamespace(notes=notes)])
    entry = json.loads(journal.path.read_text())
    assert entry["team"] == 1 and entry["time_s"] == 1 and entry["measurements"]["span_m"] == 6.2


def test_bubble_clamps_at_edges_and_preserves_scout():
    view = MapView()
    view.site = SimpleNamespace(size=40)
    view.pixels = np.zeros((40, 40, 3))
    view.marks[0, 0] = ("●", None, True)
    view._bubble(0, 40, "Hillside", "#ffffff")
    assert view.marks[0, 0][0] == "●"
    assert view.marks[1, 0][0] == "▲"
    assert "".join(view.marks[2, i][0] for i in range(10)) == " Hillside "
    view._bubble(39, 1, "Cave passage", "#ffffff")
    assert all(0 <= y < 20 and 0 <= x < 40 for y, x in view.marks)


def test_messages_wait_for_radio_and_can_be_carried_by_others(tmp_path):
    notes = FieldNotes()
    for t in range(3):
        notes.sample(t, 1, np.array([30.0, 40, -12]), ("Narrow passage", {"span_m": 3.14}), np.zeros(3))
    (event,) = notes.events
    assert event["text"] == "The cave narrows to 3.1 m. 50 m from the rover, 12 m below it."
    journal, team = Journal("tube", tmp_path), [SimpleNamespace(notes=notes)]
    notes.exchange(4, [0, 1, 2, 3], [False, True, True, True])
    assert event["received_s"] is None, "it is out of contact, whoever else is not"
    notes.exchange(6, [0, 0, 2, 3], [False, False, True, True])  # it meets roverling 2, deep in the cave
    journal.update(team)
    assert inbox(notes.events, 7) == [(event, False)]
    notes.exchange(8, [0, 1, 2, 3], [False, True, False, False])  # and 2 drives out
    assert event["received_s"] == 8 and event["sent_by"] == 2
    assert inbox(notes.events, 7) == [(event, False)] and inbox(notes.events, 8) == [(event, True)] and not inbox(notes.events, 0)
    journal.update(team)
    journal.update(team)
    first, receipt = map(json.loads, journal.path.read_text().splitlines())
    assert first["received_s"] is None and receipt["received_s"] == 8 and receipt["receipt"] == 1
