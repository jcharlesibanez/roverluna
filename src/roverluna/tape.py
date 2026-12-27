"""Recordings of experiments, so that a run can be watched again from any side. Needs only numpy and Pillow."""

from __future__ import annotations

import json
import zlib
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2] / "runs" / "experiments"
ARRAYS = ("t", "qpos", "phase", "pos", "yaw", "soc", "solar", "light", "links", "area", "explored")
MAP_EVERY = 5.0  # s between recorded maps of what has been seen
SHORTEST = 20.0  # s. Less than this is not worth keeping.


def fingerprint(world):
    """Tells whether the generator still makes the terrain that a run was recorded on."""
    return zlib.crc32(world.C.tobytes(), zlib.crc32(world.F.tobytes(), zlib.crc32(world.S.tobytes())))


class Maps:
    """Who saw what, over time. Kept compressed, since a long run has hundreds of nearly equal maps."""

    def __init__(self, times=(), packed=(), n=0):
        self.times, self.packed, self.n = list(times), list(packed), n

    def add(self, t, seen):
        self.n = len(seen)
        self.times.append(t)
        self.packed.append(zlib.compress(seen.tobytes(), 1))

    def at(self, t):
        k = max(bisect_right(self.times, t) - 1, 0)
        return np.frombuffer(zlib.decompress(self.packed[k]), np.uint8).reshape(self.n, self.n)


class Tape:
    def __init__(self, world, info):
        self.info = dict(info, world=world.name, fingerprint=fingerprint(world))
        self.rows, self.maps, self.saved = [], Maps(), False
        self.box = None  # the BlackBox with everything the roverlings worked with, if it is kept
        self.notes = []  # every message of the team, with when it was written and received

    def add(self, row, seen):
        self.rows.append(row)
        if not self.maps.times or row["t"] - self.maps.times[-1] >= MAP_EVERY:
            self.maps.add(row["t"], seen)

    def save(self, picture=None, root=None):
        """Write the run to a new folder and return it, or None if it was too short or is saved already."""
        if self.saved or self.rows[-1]["t"] < SHORTEST:
            return None
        self.saved, now = True, datetime.now()
        folder = Path(root or ROOT) / now.strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True)
        blob = np.frombuffer(b"".join(self.maps.packed), np.uint8)
        np.savez_compressed(folder / "tape.npz", map_t=self.maps.times, map_len=[len(p) for p in self.maps.packed], maps=blob,
                            **{k: np.array([r[k] for r in self.rows]) for k in ARRAYS})
        if picture is not None:
            img = Image.fromarray(picture)
            img.thumbnail((640, 400))
            img.save(folder / "picture.jpg")
        if self.box is not None:
            self.box.save(folder)
        last = self.rows[-1]
        info = dict(self.info, when=now.isoformat(timespec="seconds"), seconds=float(last["t"]), explored=float(last["explored"][0]), map_n=self.maps.n,
                    telemetry=[{k: r[k] for k in ("leaders", "rallies", "open_frontiers") if k in r} for r in self.rows],
                    ended=last["status"], status=[r["status"] for r in self.rows], observations=[r["observations"] for r in self.rows], notes=self.notes)
        # Written last, so that a folder with this file is a complete recording.
        (folder / "info.json").write_text(json.dumps(info))
        return folder


def load_tape(folder):
    """(info, rows like Mission.snapshot(), maps)"""
    info = json.loads((Path(folder) / "info.json").read_text())
    with np.load(Path(folder) / "tape.npz") as z:
        data = {k: z[k] for k in z.files}
    body = dict(body=info["body"]["name"], body_id=info["body"]["id"])
    rows = [dict({k: data[k][i] for k in ARRAYS}, status=s, observations=o, **body) for i, (s, o) in enumerate(zip(info["status"], info["observations"]))]
    for row, telemetry in zip(rows, info.get("telemetry", ())):
        row.update(telemetry)
    ends = np.cumsum(data["map_len"])
    blob = data["maps"].tobytes()
    return info, rows, Maps(data["map_t"].tolist(), [blob[e - n : e] for e, n in zip(ends, data["map_len"])], info["map_n"])


def tapes(root=None):
    """The folders of all recordings, newest first."""
    return sorted((p.parent for p in Path(root or ROOT).glob("*/info.json")), reverse=True)
