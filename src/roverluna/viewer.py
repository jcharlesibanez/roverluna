"""Interactive 3D view: drive a robot with the keyboard, or watch a mission live."""

from __future__ import annotations

import time

import mujoco
import numpy as np
import torch
from scipy.ndimage import binary_dilation

from .physics import Sim
from .robots import build_scene
from .terrain import World

HELP = """  Arrow keys  drive and turn (each press changes speed)
  Space       stop
  Backspace   put the roverling back at the start
  Drag with the mouse to look around. Close the window to quit."""


def _sheet(z, keep, res, step=2, down=False):
    """Triangles for one height layer, leaving out cells where keep is False. Only one side can be seen: down is from below."""
    z, keep = z[::step, ::step], keep[::step, ::step]
    n = z.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    v = np.stack([x * res * step, y * res * step, z], -1).reshape(-1, 3).astype(np.float32)
    i = (y[:-1, :-1] * n + x[:-1, :-1])[keep[:-1, :-1] & keep[1:, :-1] & keep[:-1, 1:] & keep[1:, 1:]].ravel()
    f = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)])
    return v, (f[:, ::-1] if down else f).astype(np.int32)


def _walls(world):
    """Triangles down the sides of a sheer pit, from the ground to its floor or to the roof of a tube."""
    hole, res = world.hole > 0.5, world.res
    low = np.where(world.C - world.F > 0.05, world.C, world.F)
    quads = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y, x = np.nonzero(hole & ~np.roll(hole, (-dy, -dx), (0, 1)))  # a cell of the hole with rock on this side
        cx, cy = (x + 0.5 * dx) * res, (y + 0.5 * dy) * res
        ax, ay, bx, by = cx + 0.5 * dy * res, cy - 0.5 * dx * res, cx - 0.5 * dy * res, cy + 0.5 * dx * res
        top, foot = world.S[y + dy, x + dx], low[y + dy, x + dx]
        quads.append(np.stack([np.stack(p, -1) for p in ((ax, ay, foot), (ax, ay, top), (bx, by, top), (bx, by, foot))], 1))
    v = np.concatenate(quads).astype(np.float32)
    i = 4 * np.arange(len(v))
    return v.reshape(-1, 3), np.concatenate([np.stack([i, i + 1, i + 2], 1), np.stack([i, i + 2, i + 3], 1)]).astype(np.int32)


def view_model(scene, world: World, sun, body=None):
    """The scene's model plus terrain meshes and a Sun, for MuJoCo's own renderer."""
    from .bodies import resolve_body

    b = resolve_body(body if body is not None else getattr(world, "body_id", "moon"))
    rgb = np.clip(np.array(b.appearance.surface_rgb, float) * 0.92, 0.15, 1.0)
    spec = mujoco.MjSpec.from_string(_scene_xml(scene))
    tube = (world.C - world.F > 0.05) & (world.hole < 0.5)
    hole = world.hole > 0.5
    # The layers reach a little past where they meet, so that no gap shows between them.
    past = lambda keep, k: binary_dilation(keep, np.ones((3, 3)), iterations=k)
    trench = hole & (world.S - world.F < 0.01) & past(tube, 6)  # the way in. The surface must not hang down to it like a curtain
    floor, roof = past(tube | hole, 3), past(tube, 3) & ~hole
    sheets = {"surface": (world.S, past(~hole, 2) & ~trench), "floor": (np.minimum(world.F, world.S), floor), "roof": (np.minimum(world.C, world.S), roof)}
    meshes = {}
    for name, (z, keep) in sheets.items():
        v, f = _sheet(z, keep, world.res, down=name == "roof")
        if len(f):
            meshes[name] = v, f
    if world.landing is not None:
        meshes["wall"] = _walls(world)
    for name, (v, f) in meshes.items():
        mesh = spec.add_mesh()
        mesh.name, mesh.uservert, mesh.userface = name, v.ravel(), f.ravel()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        g = spec.worldbody.add_geom()
        g.name, g.type, g.meshname = name, mujoco.mjtGeom.mjGEOM_MESH, name
        g.contype = g.conaffinity = 0
        g.rgba = [*rgb.tolist(), 1] if name != "roof" else [*(rgb * 0.74).tolist(), 1]
    light = spec.worldbody.add_light()
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.dir, light.pos, light.diffuse, light.specular, light.castshadow = -np.asarray(sun, float), [0, 0, 60], [1.0, 1.0, 0.97], [0, 0, 0], True
    spec.visual.headlight.ambient = [0.2, 0.2, 0.21]
    return spec.compile()


def _scene_xml(scene):
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.xml")
        mujoco.mj_saveLastXML(path, scene.model)
        return open(path).read()


def drive(world: World, start, rover=False, sun=(0.8, 0.3, 0.4), max_seconds=None, body=None):
    """Open a window and drive with the arrow keys."""
    import mujoco.viewer

    from .bodies import resolve_body

    b = resolve_body(body if body is not None else getattr(world, "body_id", "moon"))
    scene = build_scene(rover, 0 if rover else 1, gravity=b.gravity_m_s2)
    sim = Sim(scene, [world], 1, body=b)
    pose = torch.as_tensor(np.asarray(start, np.float32)).reshape(1, 3)
    sim.reset([0], [0], pose)
    spec = scene.specs[0]
    cmd = np.zeros(2)

    def key(k):
        if k == 265:
            cmd[0] = min(cmd[0] + 0.1, spec.max_speed)
        elif k == 264:
            cmd[0] = max(cmd[0] - 0.1, -spec.max_speed)
        elif k == 263:
            cmd[1] = min(cmd[1] + 0.2, spec.max_yaw_rate)
        elif k == 262:
            cmd[1] = max(cmd[1] - 0.2, -spec.max_yaw_rate)
        elif k == 32:
            cmd[:] = 0
        elif k == 259:
            cmd[:] = 0
            sim.reset([0], [0], pose)

    model = view_model(scene, world, sun, body=b)
    data = mujoco.MjData(model)
    print(HELP, flush=True)
    t0 = time.time()
    with mujoco.viewer.launch_passive(model, data, key_callback=key, show_left_ui=False, show_right_ui=False) as v:
        v.cam.type, v.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, int(scene.body[0])
        v.cam.distance, v.cam.elevation = 7.0 if rover else 3.0, -20
        while v.is_running() and (max_seconds is None or time.time() - t0 < max_seconds):
            t = time.time()
            sim.step(torch.tensor(cmd, dtype=torch.float32, device=sim.tdev).view(1, 1, 2))
            with v.lock():
                data.qpos[:] = sim.qpos[0].cpu().numpy()
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_camlight(model, data)
            v.sync()
            time.sleep(max(0.0, sim.control_dt - (time.time() - t)))
