"""Turn a recorded mission into a video: a chase camera beside a live map and power readouts."""

from __future__ import annotations

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .panel import HEIGHT, TROUBLE, WIDTH, Panel, names
from .render import Renderer
from .terrain import World

W, H = 1280, HEIGHT


def is_open(world: World, p):
    """True if a camera at p is in open space, with some margin."""
    i = np.clip((p[:2] / world.res).astype(int), 0, world.S.shape[0] - 1)
    y, x = i[1], i[0]
    if world.hole[y, x] > 0.5:
        return p[2] > world.F[y, x] + 0.25
    if p[2] > 0.5 * (world.S[y, x] + world.C[y, x]):
        return p[2] > world.S[y, x] + 0.25
    return world.F[y, x] + 0.25 < p[2] < world.C[y, x] - 0.2


def boom(world, head, offset):
    """Reach out from head along offset until something solid is in the way. Returns the point and the share reached."""
    reach = 0.0
    for k in np.linspace(0.05, 1.0, 24):
        if not is_open(world, head + offset * k):
            break
        reach = k
    return head + offset * reach, reach


def chase(world, pos, yaw, back, up):
    """A camera behind a robot, pulled in until nothing solid is in the way."""
    head = pos + np.array([0, 0, 0.35])
    for ang in (0.35, 0.0, -0.35, 0.8, -0.8):
        eye, reach = boom(world, head, np.array([-np.cos(yaw + ang) * back, -np.sin(yaw + ang) * back, up]))
        if reach > 0.55:
            return eye
    return head + np.array([0, 0, 0.4]) - 0.5 * np.array([np.cos(yaw), np.sin(yaw), 0])


def pick_shot(row, shot, current=0):
    """Which robot to film: the rover while it unloads, then the roverlings in turn, with the deepest one every other shot."""
    if row["phase"] < 3:
        return 0
    K = len(row["pos"]) - 1
    able = [s for s in range(1, K + 1) if row["status"][s] not in TROUBLE] or list(range(1, K + 1))
    others = [s for s in able if s != current] or able
    if shot % 2:
        return min(others, key=lambda s: row["pos"][s, 2])
    return others[(shot // 2) % len(others)]


def lamps_on(row):
    return [False] + [bool(l < 5.0 and row["phase"] == 3) for l in row["light"][1:]]


def make_film(mission, world: World, path, sun, fps=20, speedup=6.0, shots=8.0, spp=3, max_frames=None, body=None):
    rows, maps = mission.record.rows, mission.record.maps
    b = body if body is not None else getattr(mission, "body", None)
    R, K = Renderer(mission.sim.scene, world, body=b), mission.K
    ids = np.arange(0, len(rows), max(speedup / fps / mission.sim.control_dt, 1e-6))
    ids = np.unique(np.minimum(ids.astype(int), len(rows) - 1))[:max_frames]
    pts = np.array([r["pos"][:, :2] for r in rows])
    lo = np.clip(pts.reshape(-1, 2).min(0) - 7, 0, world.size)
    hi = np.clip(pts.reshape(-1, 2).max(0) + 7, 0, world.size)
    span = min(max((hi - lo).max(), 20.0), world.size)
    lo = np.clip((lo + hi) / 2 - span / 2, 0, world.size - span)
    panel, font = Panel(world, K, window=(lo[0], lo[1], span), body=b), ImageFont.load_default(22)
    writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=6, macro_block_size=8)
    cam, who, last_who, last_shot = None, 0, None, -1
    try:
        for f, i in enumerate(ids):
            r = rows[i]
            pos, yaw, shot = r["pos"], r["yaw"], int(f / (shots * fps))
            if r["phase"] < 3 or shot != last_shot or who == 0:
                who = pick_shot(r, shot, who)
            last_shot = shot
            if who == 0:
                a = yaw[0] + 0.9 + 0.004 * f
                eye, look = pos[0] + np.array([np.cos(a) * 5.2, np.sin(a) * 5.2, 2.0]), pos[0] + [0, 0, -0.1]
            else:
                eye = chase(world, pos[who], yaw[who], 1.9, 0.75)
                look = pos[who] + np.array([np.cos(yaw[who]), np.sin(yaw[who]), 0.0]) * 0.8
            cut = who != last_who
            cam = (eye, look) if cut or cam is None else (cam[0] * 0.85 + eye * 0.15, cam[1] * 0.75 + look * 0.25)
            if not is_open(world, cam[0]):
                cam = (eye, cam[1])
            last_who = who
            frame = Image.new("RGB", (W, H))
            frame.paste(Image.fromarray(R(r["qpos"], *cam, sun, lamps_on(r), (W - WIDTH, H), 62, spp, cut=cut)), (0, 0))
            frame.paste(panel.draw(r, maps[min(i // 10, len(maps) - 1)], pts[max(0, i - 900) : i + 1 : 5], who), (W - WIDTH, 0))
            ImageDraw.Draw(frame).text((16, H - 34), names(K)[who], font=font, fill=(230, 230, 230))
            writer.append_data(np.asarray(frame))
    finally:
        writer.close()
    return path
