"""Robot models: a six-wheeled rover with rocker-bogie suspension, and four-wheeled roverlings.

MuJoCo solves the joints. Contact with the ground is computed in physics.py, so every geom here
is only for mass and looks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass(frozen=True)
class RobotSpec:
    kind: str
    wheel_radius: float
    wheel_width: float
    track: float  # distance between left and right wheels
    wheelbase: float
    n_wheels: int
    n_steer: int
    max_speed: float  # m/s
    max_yaw_rate: float  # rad/s
    max_torque: float  # Nm per wheel
    ride_height: float  # chassis origin above flat ground
    hull: tuple  # points (x, y, z) that collide with the ground and roof
    sensor: tuple  # lidar position on the chassis
    radius: float  # bounding circle, for robot-to-robot contact
    # Energy and heat
    panel_area: float  # m^2 of cells in total
    panels: tuple  # (normal, position, share of area)
    battery_wh: float
    hotel_w: float  # computer, radio and sensors
    lidar_w: float
    lamp_w: float
    heater_w: float
    copper_loss: float  # W per Nm^2 per wheel
    heat_capacity: float  # J/K
    radiator_area: float  # m^2
    hull_area: float  # m^2 seen by the Sun
    mli_conductance: float  # W/K to the ground
    gear_eff: float = 0.7
    panel_eff: float = 0.29
    v_nom: float = 14.8  # nominal pack voltage (V)
    r_int: float = 0.12  # internal pack resistance at 293 K (ohm)
    charge_eff: float = 0.94  # coulombic / charge efficiency
    radio_tx_w: float = 2.0  # incremental radio TX/relay draw (W)
    standby_w: float = 1.5  # stowed low-power draw (W)
    mass: float = 0.0
    payload_kg: float = 0.0
    color: tuple = (0.8, 0.8, 0.8)


def _box_points(x, y, z0, z1):
    p = [(sx * x, sy * y, z) for sx in (-1, 0, 1) for sy in (-1, 1) for z in (z0,)]
    return tuple(p + [(0, 0, z0)] + [(sx * x, sy * y, z1) for sx in (-1, 1) for sy in (-1, 1)])


ROVERLING = RobotSpec(
    kind="roverling", wheel_radius=0.10, wheel_width=0.08, track=0.42, wheelbase=0.36, n_wheels=4, n_steer=0,
    max_speed=0.5, max_yaw_rate=1.2, max_torque=2.5, ride_height=0.17,
    hull=_box_points(0.23, 0.13, -0.05, 0.10) + ((0.16, 0.0, 0.26),), sensor=(0.16, 0.0, 0.25), radius=0.33,
    panel_area=0.12, panels=(((0, 0, 1), (0, 0, 0.12), 0.4), ((0, 1, 0), (0, 0.14, 0.06), 0.3), ((0, -1, 0), (0, -0.14, 0.06), 0.3)),
    battery_wh=80.0, hotel_w=6.0, lidar_w=4.0, lamp_w=5.0, heater_w=6.0, copper_loss=1.2,
    heat_capacity=5500.0, radiator_area=0.03, hull_area=0.08, mli_conductance=0.012,
    v_nom=14.8, r_int=0.12, charge_eff=0.94, radio_tx_w=2.0, standby_w=1.5, color=(0.85, 0.55, 0.15),
)
ROVER = RobotSpec(
    kind="rover", wheel_radius=0.25, wheel_width=0.22, track=1.5, wheelbase=1.7, n_wheels=6, n_steer=4,
    max_speed=0.4, max_yaw_rate=0.4, max_torque=45.0, ride_height=0.62,
    hull=_box_points(0.80, 0.42, -0.14, 0.30), sensor=(0.75, 0.0, 0.95), radius=1.25,
    panel_area=2.4, panels=(((0, 0, 1), (0, 0, 0.75), 0.25), ((0, 1, 0), (0, 0.45, 0.6), 0.375), ((0, -1, 0), (0, -0.45, 0.6), 0.375)),
    battery_wh=2400.0, hotel_w=45.0, lidar_w=12.0, lamp_w=30.0, heater_w=60.0, copper_loss=0.05,
    heat_capacity=90000.0, radiator_area=0.35, hull_area=1.0, mli_conductance=0.15,
    v_nom=29.6, r_int=0.03, charge_eff=0.94, radio_tx_w=8.0, standby_w=15.0, color=(0.85, 0.85, 0.88),
)


def _wheel(name, r, w, mass, xyz):
    x, y, z = xyz
    lugs = "".join(
        f'<geom type="box" size="{0.012 * r / 0.1:.4f} {w / 2:.4f} {0.07 * r:.4f}" pos="{r * np.sin(a):.4f} 0 {r * np.cos(a):.4f}" '
        f'euler="0 {np.degrees(a):.1f} 0" material="tread" mass="0"/>' for a in np.arange(10) * 2 * np.pi / 10)
    return (f'<body name="{name}" pos="{x} {y} {z}"><joint name="{name}" type="hinge" axis="0 1 0" damping="0.01" armature="{(0.6 if r > 0.2 else 0.012)}"/>'
            f'<geom type="cylinder" size="{r} {w / 2}" euler="90 0 0" mass="{mass}" material="wheel"/>{lugs}</body>')


def roverling_xml(name, pos, s=ROVERLING):
    r, hb, ty = s.wheel_radius, s.wheelbase / 2, s.track / 2
    wz = r - s.ride_height
    sides = ""
    for tag, sy in (("l", 1), ("r", -1)):
        y = sy * ty
        sides += (f'<body name="{name}_rk{tag}" pos="0 {sy * 0.15} 0"><joint name="{name}_rk{tag}" type="hinge" axis="0 1 0" range="-28 28" limited="true" damping="0.15"/>'
                  f'<geom type="capsule" size="0.013" fromto="{hb} 0 {wz + 0.02} 0 0 0.0" mass="0.09" material="frame"/>'
                  f'<geom type="capsule" size="0.013" fromto="{-hb} 0 {wz + 0.02} 0 0 0.0" mass="0.09" material="frame"/>'
                  + _wheel(f"{name}_w{tag}f", r, s.wheel_width, 0.45, (hb, y - sy * 0.15, wz))
                  + _wheel(f"{name}_w{tag}r", r, s.wheel_width, 0.45, (-hb, y - sy * 0.15, wz)) + "</body>")
    return f'''<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}"><freejoint name="{name}"/>
      <geom type="box" size="0.21 0.115 0.065" pos="0 0 0.02" mass="{5.4 + s.payload_kg}" material="roverlingbody"/>
      <geom type="box" size="0.19 0.118 0.004" pos="0 0 0.092" mass="0.2" material="solar"/>
      <geom type="box" size="0.16 0.003 0.045" pos="0 0.119 0.025" mass="0.1" material="solar"/>
      <geom type="box" size="0.16 0.003 0.045" pos="0 -0.119 0.025" mass="0.1" material="solar"/>
      <geom type="cylinder" size="0.012 0.06" pos="0.16 0 0.15" mass="0.05" material="frame"/>
      <geom type="cylinder" size="0.035 0.025" pos="0.16 0 0.235" mass="0.25" material="dark"/>
      <geom type="box" size="0.012 0.05 0.014" pos="0.212 0 0.045" mass="0.05" material="lamp"/>
      <geom type="capsule" size="0.004" fromto="-0.17 0.08 0.09 -0.17 0.08 0.32" mass="0.02" material="dark"/>
      <site name="{name}_sensor" pos="{s.sensor[0]} {s.sensor[1]} {s.sensor[2]}"/>{sides}</body>'''


def roverling_joint_eq(name):
    return f'<joint joint1="{name}_rkl" joint2="{name}_rkr" polycoef="0 -1 0 0 0" solref="0.02 1"/>'


BAY = [(0.42, 1), (-0.42, 1), (0.42, -1), (-0.42, -1)]  # x position and side of each roverling bay


def bay_pos(i):
    x, sy = BAY[i]
    return np.array([x * 1.45, sy * 1.42, 0.30])


def rover_xml(name, n_bays):
    s = ROVER
    r, wz, ty, hb = s.wheel_radius, s.wheel_radius - s.ride_height, s.track / 2, s.wheelbase / 2
    out = ""
    for tag, sy in (("l", 1), ("r", -1)):
        w = lambda pos_name, xyz: _wheel(f"{name}_w{tag}{pos_name}", r, s.wheel_width, 3.0, xyz)
        steer = lambda pn, x, rel: (f'<body name="{name}_s{tag}{pn}" pos="{x} {sy * (ty - 0.5)} {rel}"><joint name="{name}_s{tag}{pn}" type="hinge" axis="0 0 1" range="-75 75" limited="true" damping="4" armature="0.05"/>'
                                    f'<geom type="cylinder" size="0.04 0.09" pos="0 0 0.34" mass="1.2" material="frame"/><geom type="capsule" size="0.022" fromto="0 0 0.3 0 {-sy * 0.16} 0.2" mass="0.3" material="frame"/>'
                                    f'<geom type="capsule" size="0.022" fromto="0 {-sy * 0.16} 0.2 0 {-sy * 0.13} 0" mass="0.3" material="frame"/>' + w(pn, (0, 0, 0)) + "</body>")
        bx = -hb / 2
        # Rocker carries the front wheel; the bogie on its rear end carries the middle and rear wheels.
        out += (f'<body name="{name}_rk{tag}" pos="0 {sy * 0.5} 0"><joint name="{name}_rk{tag}" type="hinge" axis="0 1 0" range="-25 25" limited="true" damping="6"/>'
                f'<geom type="capsule" size="0.03" fromto="{hb} 0 {wz + 0.36} 0 0 0" mass="2" material="frame"/><geom type="capsule" size="0.03" fromto="0 0 0 {bx} 0 {wz + 0.30}" mass="1.4" material="frame"/>'
                + steer("f", hb, wz)
                + f'<body name="{name}_bg{tag}" pos="{bx} 0 {wz + 0.30}"><joint name="{name}_bg{tag}" type="hinge" axis="0 1 0" range="-35 35" limited="true" damping="4"/>'
                f'<geom type="capsule" size="0.026" fromto="{-hb - bx} 0 0.06 0 0 0" mass="1.2" material="frame"/><geom type="capsule" size="0.026" fromto="{-bx} {sy * 0.06} -0.1 0 0 0" mass="1.2" material="frame"/>'
                + w("m", (-bx, sy * (ty - 0.5), -0.30)) + steer("r", -hb - bx, -0.30) + "</body></body>")
    bays = ""
    for i in range(n_bays):
        x, y, z = bay_pos(i)
        sy = np.sign(y)
        # A davit arm lowers the roverling to the ground, then lets go.
        bays += (f'<body name="{name}_bay{i}" pos="{x:.3f} {y:.3f} {z:.3f}"><joint name="{name}_bay{i}" type="slide" axis="0 0 1" range="-0.95 0.05" limited="true" damping="120"/>'
                 f'<geom type="box" size="0.03 {0.45:.3f} 0.015" pos="0 {-sy * 0.45:.3f} 0.36" mass="1.5" material="frame"/><geom type="box" size="0.10 0.03 0.012" pos="0 0 0.345" mass="0.4" material="frame"/></body>'
                 )
        out += f'<geom type="box" size="0.03 0.03 0.45" pos="{x:.3f} {sy * 0.46:.3f} 0.32" mass="1" material="frame"/>'
    return f'''<body name="{name}" pos="0 0 {s.ride_height}"><freejoint name="{name}"/>
      <geom type="box" size="0.78 0.40 0.17" pos="0 0 0.05" mass="82" material="foil"/>
      <geom type="box" size="0.74 0.38 0.012" pos="0 0 0.235" mass="4" material="body"/>
      <geom type="box" size="0.50 0.012 0.27" pos="-0.1 0.20 0.56" mass="4" material="solar"/>
      <geom type="box" size="0.50 0.012 0.27" pos="-0.1 -0.20 0.56" mass="4" material="solar"/>
      <geom type="box" size="0.50 0.20 0.012" pos="-0.1 0 0.84" mass="4" material="solar"/>
      <geom type="cylinder" size="0.03 0.32" pos="0.68 0 0.55" mass="1.5" material="frame"/>
      <geom type="cylinder" size="0.07 0.05" pos="0.75 0 0.92" mass="1.5" material="dark"/>
      <geom type="box" size="0.02 0.14 0.035" pos="0.79 0 0.10" mass="0.5" material="lamp"/>
      <geom type="capsule" size="0.01" fromto="-0.7 0.3 0.24 -0.7 0.3 1.3" mass="0.3" material="dark"/>
      <site name="{name}_sensor" pos="{s.sensor[0]} {s.sensor[1]} {s.sensor[2]}"/>{out}{bays}</body>'''


@dataclass
class Scene:
    model: mujoco.MjModel
    names: list
    specs: list
    qpos_adr: np.ndarray
    qvel_adr: np.ndarray
    body: np.ndarray
    wheels: list = field(default_factory=list)  # per robot: wheel body ids, left wheels first
    wheel_act: list = field(default_factory=list)
    steer_act: list = field(default_factory=list)
    wheel_dof: list = field(default_factory=list)
    bay_act: np.ndarray | None = None
    welds: np.ndarray | None = None


def build_scene(rover=False, n_roverlings=1, timestep=0.004, scout=ROVERLING, gravity=1.62) -> Scene:
    if rover and n_roverlings > len(BAY):
        raise ValueError(f"the rover has {len(BAY)} roverling bays, got {n_roverlings} roverlings")
    if not rover and n_roverlings < 1:
        raise ValueError("a scene needs at least one robot")
    names, specs, bodies, act, eq = [], [], "", "", ""
    if rover:
        names.append("rover")
        specs.append(ROVER)
        bodies += rover_xml("rover", n_roverlings)
    for i in range(n_roverlings):
        names.append(f"roverling{i}")
        specs.append(scout)
        p = bay_pos(i) + [0, 0, ROVER.ride_height] if rover else np.array([2.0 * i, 0, ROVERLING.ride_height])
        bodies += roverling_xml(f"roverling{i}", p, scout)
        eq += roverling_joint_eq(f"roverling{i}")
    wheel_names = []
    for nm, s in zip(names, specs):
        order = ["lf", "lm", "lr", "rf", "rm", "rr"] if s.n_wheels == 6 else ["lf", "lr", "rf", "rr"]
        wheel_names.append([f"{nm}_w{o}" for o in order])
        # Stable only while kv * timestep is below the wheel's inertia, including the geared motor's.
        kv = 90.0 if s.n_wheels == 6 else 1.5
        for w in wheel_names[-1]:
            act += f'<velocity name="{w}" joint="{w}" kv="{kv:.3f}" forcerange="{-s.max_torque} {s.max_torque}"/>'
        if s.n_steer:
            for o in ("lf", "lr", "rf", "rr"):
                act += f'<position name="{nm}_s{o}" joint="{nm}_s{o}" kp="250" kv="30" forcerange="-80 80"/>'
    if rover:
        eq += '<joint joint1="rover_rkl" joint2="rover_rkr" polycoef="0 -1 0 0 0" solref="0.02 1"/>'
        for i in range(n_roverlings):
            act += f'<position name="bay{i}" joint="rover_bay{i}" kp="2500" kv="400" forcerange="-400 400"/>'
            eq += f'<weld name="weld{i}" body1="rover_bay{i}" body2="roverling{i}" solref="0.02 1"/>'
    xml = f'''<mujoco model="roverluna"><compiler angle="degree"/>
    <option gravity="0 0 -{float(gravity):.6g}" timestep="{timestep}" integrator="implicitfast" iterations="8" ls_iterations="12"><flag contact="disable"/></option>
    <visual><global offwidth="1280" offheight="720"/><map znear="0.005" zfar="20"/><headlight ambient="0.05 0.05 0.05" diffuse="0 0 0" specular="0 0 0"/></visual>
    <default><geom contype="0" conaffinity="0"/></default>
    <asset><material name="wheel" rgba=".35 .35 .37 1"/><material name="tread" rgba=".55 .55 .58 1"/><material name="frame" rgba=".62 .62 .66 1"/>
    <material name="roverlingbody" rgba=".86 .5 .12 1"/><material name="solar" rgba=".05 .08 .28 1"/><material name="dark" rgba=".08 .08 .09 1"/>
    <material name="lamp" rgba="1 .97 .85 1" emission="1"/><material name="foil" rgba=".83 .62 .2 1"/><material name="body" rgba=".88 .88 .9 1"/></asset>
    <worldbody>{bodies}</worldbody><equality>{eq}</equality><actuator>{act}</actuator></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    J = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    A = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    sc = Scene(m, names, specs, np.array([m.jnt_qposadr[J(n)] for n in names]), np.array([m.jnt_dofadr[J(n)] for n in names]),
               np.array([B(n) for n in names]))
    for nm, s, ws in zip(names, specs, wheel_names):
        sc.wheels.append(np.array([B(w) for w in ws]))
        sc.wheel_act.append(np.array([A(w) for w in ws]))
        sc.wheel_dof.append(np.array([m.jnt_dofadr[J(w)] for w in ws]))
        sc.steer_act.append(np.array([A(f"{nm}_s{o}") for o in ("lf", "lr", "rf", "rr")]) if s.n_steer else np.zeros(0, int))
    if rover:
        sc.bay_act = np.array([A(f"bay{i}") for i in range(n_roverlings)])
        sc.welds = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"weld{i}") for i in range(n_roverlings)])
    return sc
