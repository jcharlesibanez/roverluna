"""The terminal interface: generate a world, create rovers, watch them survey it, and run every other command."""

from __future__ import annotations

import threading
import time

import numpy as np
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, Vertical
from textual.message import Message
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Footer, OptionList, Static
from textual.widgets.option_list import Option

from .bodies import BODIES, CelestialBody, available_body_names, custom_bodies_dir, resolve_body, save_body
from .fleet import MAX_ROVERLINGS, MAX_ROVERS, SIZES, SUN_AZIMUTH, SUN_ELEVATION, Rover, Site, add_rover, next_color
from .forms import TITLES, CommandScreen
from .thermal import equilibrium_temp
from .widgets import FAINT, INK, NIGHT, RED, SOFT, Choice, Column, MapView, Raster, Slider, TextLine, bar, hexed, logo

SPEEDS = [1, 2, 4, 8]
FRAME = 0.15  # s between pictures of a running survey


# --------------------------------------------------------------------------- home


class Menu(OptionList):
    BINDINGS = [Binding("enter", "select", "Select")]


class Home(Screen):
    BINDINGS = [Binding("q", "app.quit", "Quit")]

    def compose(self) -> ComposeResult:
        with Vertical(id="home"):
            yield Center(Static(logo(), id="logo"))
            yield Center(Static("r o v e r l u n a", id="title"))
            yield Center(Menu(
                Option("Generate a world", id="world"),
                Option("Design a celestial body", id="designer"),
                *(Option(text, id=name) for name, text in TITLES.items()),
                id="menu",
            ))
        yield Footer(show_command_palette=False)

    def on_option_list_option_selected(self, event):
        name = event.option.id
        if name == "world":
            self.app.push_screen(WorldScreen())
        elif name == "designer":
            self.app.push_screen(BodyScreen())
        else:
            self.app.push_screen(CommandScreen(name))


# --------------------------------------------------------------------------- celestial body designer


BODY_PALETTES = {
    "moon": ("Lunar Grey", (1.02, 0.99, 0.94), (1.28, 1.24, 1.18), (0.0, 0.0, 0.0), 0.0, True),
    "mars": ("Martian Ochre", (1.32, 0.78, 0.52), (0.82, 0.62, 0.50), (0.72, 0.46, 0.30), 0.0022, True),
    "mercury": ("Mercury Dark", (0.88, 0.85, 0.80), (1.08, 1.05, 1.00), (0.0, 0.0, 0.0), 0.0, True),
    "europa": ("Europa Ice", (0.92, 0.96, 1.05), (1.05, 0.78, 0.65), (0.0, 0.0, 0.0), 0.0, False),
    "titan": ("Titan Amber", (1.18, 0.82, 0.42), (0.92, 0.74, 0.54), (0.62, 0.36, 0.14), 0.007, False),
    "earth": ("Earth Blue", (0.92, 0.84, 0.72), (0.72, 0.72, 0.74), (0.38, 0.60, 0.95), 0.0008, False),
    "obsidian": ("Volcanic Basalt", (0.58, 0.54, 0.56), (0.85, 0.62, 0.55), (0.20, 0.08, 0.06), 0.001, True),
}

GRAVITY_STEPS = [0.1, 0.2, 0.28, 0.5, 0.8, 1.0, 1.32, 1.35, 1.62, 2.0, 2.5, 3.0, 3.7, 3.72, 4.5, 6.0, 8.0, 9.81, 12.0, 15.0, 20.0]
FLUX_STEPS = [0, 15, 50, 100, 178, 300, 450, 590, 800, 1000, 1361, 2000, 3500, 6000, 9083, 14000]
PRESSURE_KPA_STEPS = [0.0, 0.6, 1.0, 5.0, 20.0, 50.0, 101.3, 146.7, 300.0, 500.0]
CONVECTION_STEPS = [0.0, 0.5, 0.85, 2.0, 5.0, 10.0, 16.0, 25.0, 40.0]
TAU_STEPS = [0.0, 0.1, 0.22, 0.4, 0.8, 1.2, 1.8, 2.4, 3.5, 5.0]
CAVE_TEMP_STEPS = [60, 80, 94, 105, 120, 140, 165, 190, 215, 230, 250, 270, 285, 310, 340, 380, 420]
ALBEDO_PCT_STEPS = [5, 9, 12, 16, 20, 22, 25, 30, 40, 50, 67, 80, 90]
FRICTION_STEPS = list(range(12, 55, 2))
RF_PEN_STEPS = [0.5, 1.0, 1.2, 1.5, 2.0, 2.5, 4.0, 6.0, 10.0, 20.0]
CRATER_PCT_STEPS = list(range(0, 201, 10))
CAVE_WIDTH_PCT_STEPS = list(range(60, 151, 5))


def _nearest(values, target):
    return min(values, key=lambda v: (abs(v - target), v))


def _palette_for(body: CelestialBody) -> str:
    if body.id in BODY_PALETTES:
        return body.id
    rgb = np.array(body.appearance.surface_rgb, float)
    sky = np.array(body.appearance.sky_rgb, float)
    return min(
        BODY_PALETTES,
        key=lambda k: float(np.linalg.norm(rgb - np.array(BODY_PALETTES[k][1])) + np.linalg.norm(sky - np.array(BODY_PALETTES[k][3]))),
    )


def _body_globe(body: CelestialBody, width: int, height: int) -> np.ndarray:
    """Render a shaded procedural planet globe with terminator, surface palette, and atmospheric limb glow."""
    h = max(height // 2 * 2, 16)
    w = max(width, 16)
    y = np.linspace(-1.0, 1.0, h)[:, None]
    x = np.linspace(-w / h, w / h, w)[None, :]
    r2 = x * x + y * y
    rad = 0.78
    inside = r2 <= rad * rad
    nx = np.where(inside, x / rad, 0.0)
    ny = np.where(inside, -y / rad, 0.0)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))

    # Sunlit hemisphere with gentle limb darkening + subtle procedural terrain bands/craters.
    sx, sy, sz = 0.62, 0.28, 0.73
    ndotl = np.clip(nx * sx + ny * sy + nz * sz, 0.0, 1.0)
    lon = np.arctan2(nx, nz)
    lat = np.arcsin(np.clip(ny, -1.0, 1.0))
    grain = (
        0.5
        + 0.22 * np.sin(5.0 * lon + 3.0 * lat) * np.cos(4.0 * lat - 2.0 * lon)
        + 0.14 * np.sin(11.0 * lon - 7.0 * lat)
        + 0.08 * np.cos(17.0 * lat + 9.0 * lon)
    )
    crater_amp = 0.08 + 0.14 * min(body.terrain.crater_density_scale, 2.0)
    surf_rgb = np.array(body.appearance.surface_rgb, float)
    surf_rgb = surf_rgb / max(surf_rgb.max(), 1e-3)
    albedo_lift = 0.45 + 0.55 * min(body.thermal.albedo / 0.35, 1.0)
    shade = (0.04 + 0.96 * (ndotl ** 0.82)) * albedo_lift * (1.0 + crater_amp * (grain - 0.5))
    globe = np.clip(shade[..., None] * surf_rgb[None, None, :] * 235.0, 0.0, 255.0)

    # Atmospheric limb scattering & sky backdrop when the body has an atmosphere.
    sky_rgb = np.array(body.appearance.sky_rgb, float)
    has_atm = (body.atmosphere.pressure_pa > 0.0) or (sky_rgb.sum() > 0.01)
    bg = np.full((h, w, 3), np.array([12.0, 12.0, 16.0]))
    if has_atm:
        glow_col = sky_rgb / max(sky_rgb.max(), 1e-3) if sky_rgb.sum() > 0.01 else np.array([0.45, 0.65, 0.95])
        dist = np.sqrt(np.maximum(r2, 1e-6))
        halo = np.exp(-np.clip((dist - rad) / 0.10, 0.0, 8.0)) * (dist >= rad * 0.96) * (0.25 + 0.75 * np.clip((x * sx - y * sy) / rad + 0.4, 0.0, 1.0))
        atm_strength = min(0.35 + 0.25 * body.atmosphere.optical_depth + (0.35 if body.atmosphere.pressure_pa > 1000 else 0.0), 0.95)
        bg = np.clip(bg + halo[..., None] * glow_col[None, None, :] * 195.0 * atm_strength, 0.0, 255.0)
        rim = np.power(1.0 - nz, 2.5) * (0.15 + 0.85 * ndotl) * atm_strength * 0.55
        globe = np.clip(globe * (1.0 - rim[..., None]) + glow_col[None, None, :] * 230.0 * rim[..., None], 0.0, 255.0)

    img = np.where(inside[..., None], globe, bg)
    return np.clip(img, 0, 255).astype(np.uint8)


class BodyScreen(Screen):
    """Interactive celestial body designer: start from any preset, tune physics/atmosphere/visuals, save or explore."""

    BINDINGS = [
        Binding("up", "app.focus_previous", "Move", key_display="↑↓"),
        Binding("down", "app.focus_next", show=False),
        Binding("s", "save", "Save JSON"),
        Binding("enter", "use", "Use & generate world", priority=True),
        Binding("r", "reset_preset", "Reset preset"),
        Binding("escape", "app.pop_screen", "Back"),
    ]

    def __init__(self, initial_body: CelestialBody | str | None = None, on_apply=None):
        super().__init__()
        self.base_body = resolve_body(initial_body)
        self.on_apply = on_apply
        self._syncing = False

    def _preset_options(self) -> dict[str, str]:
        opts = {}
        for k in available_body_names():
            try:
                opts[k] = resolve_body(k).name
            except Exception:
                continue
        if self.base_body.id not in opts:
            opts[self.base_body.id] = self.base_body.name
        return opts

    def compose(self) -> ComposeResult:
        b = self.base_body
        preset_opts = self._preset_options()
        pal_opts = {k: v[0] for k, v in BODY_PALETTES.items()}
        with Horizontal():
            with Column(classes="side", id="body-controls"):
                yield Static("Celestial body", classes="heading")
                yield Choice("Preset", preset_opts, b.id, compact=True, id="preset")
                yield TextLine("Body ID", b.id, "custom-world", id="body-id")
                yield TextLine("Name", b.name, "Custom World", id="body-name")
                yield Slider("Gravity", "m/s²", GRAVITY_STEPS, _nearest(GRAVITY_STEPS, b.gravity_m_s2),
                             lambda v: "Micro/low-g" if v < 0.8 else "Lunar-class" if v < 2.2 else "Mars/Mercury-class" if v < 5.5 else "High gravity", id="gravity")
                yield Slider("Solar flux", "W/m²", FLUX_STEPS, _nearest(FLUX_STEPS, b.solar_flux_w_m2),
                             lambda v: "Outer system / dark" if v < 100 else "Mars-like" if v < 900 else "Earth/Moon" if v < 2500 else "Inner system scorching", id="flux")
                yield Slider("Atmosphere", "kPa", PRESSURE_KPA_STEPS, _nearest(PRESSURE_KPA_STEPS, b.atmosphere.pressure_pa / 1000.0),
                             lambda v: "Vacuum" if v == 0 else "Thin CO2" if v < 5 else "Dense air / haze", id="pressure")
                yield Slider("Convection", "W/m²K", CONVECTION_STEPS, _nearest(CONVECTION_STEPS, b.atmosphere.convection_w_m2_k),
                             lambda v: "Radiative only" if v == 0 else "Mild gas cooling" if v < 3 else "Strong convective cooling", id="convection")
                yield Slider("Optical depth", "τ", TAU_STEPS, _nearest(TAU_STEPS, b.atmosphere.optical_depth),
                             lambda v: "Clear vacuum" if v == 0 else "Light dust/air" if v < 1.0 else "Dust storm / thick haze", id="tau")
                yield Slider("Cave temp", "K", CAVE_TEMP_STEPS, _nearest(CAVE_TEMP_STEPS, b.thermal.cave_temp_k),
                             lambda v: f"{v - 273:+.0f} °C deep underground", id="cave-temp")
                yield Slider("Albedo", "%", ALBEDO_PCT_STEPS, _nearest(ALBEDO_PCT_STEPS, round(100 * b.thermal.albedo)),
                             lambda v: "Dark basalt" if v < 15 else "Regolith / dust" if v < 40 else "Bright ice", id="albedo")
                yield Slider("Soil friction", "°", FRICTION_STEPS, _nearest(FRICTION_STEPS, round(b.soil.friction_deg)),
                             lambda v: "Slippery ice/frost" if v < 24 else "Loose regolith" if v < 34 else "High traction", id="friction")
                yield Slider("RF rock pen.", "m", RF_PEN_STEPS, _nearest(RF_PEN_STEPS, b.terrain.rf_rock_penetration_m),
                             lambda v: "Dense iron basalt" if v < 1.4 else "Standard rock" if v < 3.0 else "RF-clear ice/crust", id="rf-rock")
                yield Slider("Crater density", "%", CRATER_PCT_STEPS, _nearest(CRATER_PCT_STEPS, round(100 * b.terrain.crater_density_scale)),
                             lambda v: "Eroded / smooth" if v < 40 else "Moderate craters" if v < 110 else "Heavily cratered", id="craters")
                yield Slider("Cave width", "%", CAVE_WIDTH_PCT_STEPS, _nearest(CAVE_WIDTH_PCT_STEPS, round(100 * b.terrain.cave_width_scale)),
                             lambda v: "Tight passages" if v < 85 else "Standard lava tube" if v <= 105 else "Wide low-g cavern", id="cave-width")
                yield Choice("Appearance", pal_opts, _palette_for(b), compact=True, id="palette")
                yield Static(id="error")
            with Vertical(id="body-preview"):
                yield Static("Environment preview", classes="heading")
                yield Raster(id="globe")
                yield Static(id="body-facts")
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query_one("#preset").focus()
        self._refresh_preview()

    def on_resize(self):
        self._refresh_preview()

    def _load_into_controls(self, b: CelestialBody):
        self._syncing = True
        try:
            self.base_body = b
            self.query_one("#body-id", TextLine).value = b.id
            self.query_one("#body-name", TextLine).value = b.name
            self.query_one("#gravity", Slider).value = _nearest(GRAVITY_STEPS, b.gravity_m_s2)
            self.query_one("#flux", Slider).value = _nearest(FLUX_STEPS, b.solar_flux_w_m2)
            self.query_one("#pressure", Slider).value = _nearest(PRESSURE_KPA_STEPS, b.atmosphere.pressure_pa / 1000.0)
            self.query_one("#convection", Slider).value = _nearest(CONVECTION_STEPS, b.atmosphere.convection_w_m2_k)
            self.query_one("#tau", Slider).value = _nearest(TAU_STEPS, b.atmosphere.optical_depth)
            self.query_one("#cave-temp", Slider).value = _nearest(CAVE_TEMP_STEPS, b.thermal.cave_temp_k)
            self.query_one("#albedo", Slider).value = _nearest(ALBEDO_PCT_STEPS, round(100 * b.thermal.albedo))
            self.query_one("#friction", Slider).value = _nearest(FRICTION_STEPS, round(b.soil.friction_deg))
            self.query_one("#rf-rock", Slider).value = _nearest(RF_PEN_STEPS, b.terrain.rf_rock_penetration_m)
            self.query_one("#craters", Slider).value = _nearest(CRATER_PCT_STEPS, round(100 * b.terrain.crater_density_scale))
            self.query_one("#cave-width", Slider).value = _nearest(CAVE_WIDTH_PCT_STEPS, round(100 * b.terrain.cave_width_scale))
            self.query_one("#palette", Choice).value = _palette_for(b)
        finally:
            self._syncing = False
        self._refresh_preview()

    def current_body(self) -> CelestialBody:
        """Assemble and validate a CelestialBody from the current TUI controls."""
        for s in self.query(Slider):
            s.commit()
        raw_id = self.query_one("#body-id", TextLine).value.strip().lower().replace(" ", "-")
        body_id = raw_id or "custom-body"
        name = self.query_one("#body-name", TextLine).value.strip() or body_id.replace("-", " ").title()
        g = float(self.query_one("#gravity", Slider).value)
        flux = float(self.query_one("#flux", Slider).value)
        pressure_pa = float(self.query_one("#pressure", Slider).value) * 1000.0
        conv = float(self.query_one("#convection", Slider).value)
        tau = float(self.query_one("#tau", Slider).value)
        cave_temp = float(self.query_one("#cave-temp", Slider).value)
        albedo = float(self.query_one("#albedo", Slider).value) / 100.0
        friction = float(self.query_one("#friction", Slider).value)
        rf_pen = float(self.query_one("#rf-rock", Slider).value)
        craters = float(self.query_one("#craters", Slider).value) / 100.0
        cave_w = float(self.query_one("#cave-width", Slider).value) / 100.0
        pal_key = self.query_one("#palette", Choice).value
        _, surf_rgb, rock_rgb, sky_rgb, haze, brdf = BODY_PALETTES[pal_key]
        # Scale diffuse skylight & haze naturally when optical depth increases on custom atmospheric worlds.
        sky_diff = min(0.85, 0.25 * tau) if tau > 0.0 else 0.0
        if tau > 0.0 and self.base_body.atmosphere.optical_depth > 0.0 and abs(tau - self.base_body.atmosphere.optical_depth) < 0.05:
            sky_diff = self.base_body.atmosphere.sky_diffuse_fraction
        haze_eff = haze if tau <= 0.4 else max(haze, min(0.025, 0.004 * tau))
        sky_temp = self.base_body.atmosphere.sky_temp_k if (pressure_pa > 0.0 and self.base_body.atmosphere.pressure_pa > 0.0) else (max(50.0, cave_temp - 20.0) if pressure_pa > 0.0 else 3.0)
        amb_temp = cave_temp if pressure_pa > 0.0 else 0.0
        return self.base_body.with_overrides(
            id=body_id,
            name=name,
            gravity_m_s2=g,
            solar_flux_w_m2=flux,
            soil={"friction_deg": friction},
            atmosphere={
                "pressure_pa": pressure_pa,
                "ambient_temp_k": amb_temp,
                "convection_w_m2_k": conv,
                "optical_depth": tau,
                "sky_diffuse_fraction": sky_diff,
                "sky_temp_k": sky_temp,
            },
            thermal={"albedo": albedo, "cave_temp_k": cave_temp},
            terrain={"crater_density_scale": craters, "cave_width_scale": cave_w, "rf_rock_penetration_m": rf_pen},
            appearance={"surface_rgb": surf_rgb, "rock_rgb": rock_rgb, "sky_rgb": sky_rgb, "haze_density": haze_eff, "regolith_brdf": brdf},
        )

    def _refresh_preview(self):
        err = self.query_one("#error", Static)
        try:
            b = self.current_body()
            err.update("")
        except ValueError as exc:
            err.update(str(exc))
            return
        globe = self.query_one("#globe", Raster)
        w, h = max(globe.size.width, 32), max(2 * globe.size.height, 24)
        globe.put(_body_globe(b, min(w, 64), min(h, 40)))
        weight_n = 8.33 * b.gravity_m_s2
        eff_flux = b.solar_flux_w_m2 * float(np.exp(-b.atmosphere.optical_depth))
        t_sun = float(equilibrium_temp(eff_flux, body=b))
        max_solar_w = eff_flux * 0.12 * 0.29 * 0.92
        atm_txt = "Vacuum" if b.atmosphere.pressure_pa == 0 else f"{b.atmosphere.pressure_pa / 1000.0:.2f} kPa (h={b.atmosphere.convection_w_m2_k:.2g})"
        rows = [
            ("Body", f"{b.name} ({b.id})"),
            ("Gravity", f"{b.gravity_m_s2:.2f} m/s²  (scout {weight_n:.1f} N / 100 N max thrust)"),
            ("Sunlit flux", f"{b.solar_flux_w_m2:.0f} W/m²  (ground {eff_flux:.0f} W/m², ~{max_solar_w:.1f} W panel)"),
            ("Atmosphere", f"{atm_txt}  τ={b.atmosphere.optical_depth:.2f}"),
            ("Temperatures", f"Sunlit {t_sun:.0f} K  ·  Cave {b.thermal.cave_temp_k:.0f} K  ·  Sky {b.atmosphere.sky_temp_k:.0f} K"),
            ("Subsurface", f"RF pen {b.terrain.rf_rock_penetration_m:.1f} m  ·  Soil φ={b.soil.friction_deg:.0f}°  ·  Tube {100*b.terrain.cave_width_scale:.0f}%"),
            ("Save path", str(custom_bodies_dir() / f"{b.id}.json")),
        ]
        self.query_one("#body-facts", Static).update(
            Text("\n").join(Text.assemble((f"{k:<15}", SOFT), (v, INK)) for k, v in rows)
        )

    def on_choice_changed(self, event):
        if self._syncing:
            return
        if event.control.id == "preset":
            self._load_into_controls(resolve_body(event.control.value))
        else:
            self._refresh_preview()

    def on_slider_changed(self, _event):
        if not self._syncing:
            self._refresh_preview()

    def on_text_line_changed(self, _event):
        if not self._syncing:
            self._refresh_preview()

    def action_reset_preset(self):
        preset = self.query_one("#preset", Choice).value
        self._load_into_controls(resolve_body(preset))

    def action_save(self):
        try:
            b = self.current_body()
            if b.id in BODIES:
                b = b.with_overrides(id=f"custom-{b.id}")
                self.query_one("#body-id", TextLine).value = b.id
            path = save_body(b, custom_bodies_dir() / f"{b.id}.json")
        except (ValueError, OSError) as exc:
            self.query_one("#error", Static).update(str(exc))
            return
        self.notify(f"Saved {b.name} to {path}")
        self._refresh_preview()

    def action_use(self):
        try:
            b = self.current_body()
        except ValueError as exc:
            self.query_one("#error", Static).update(str(exc))
            return
        if self.on_apply is not None:
            self.on_apply(b)
            self.app.pop_screen()
        else:
            self.app.push_screen(WorldScreen(initial_body=b))


# --------------------------------------------------------------------------- world


def size_hint(m):
    return "Small, quick to explore" if m < 64 else "Medium" if m < 96 else "Large, takes longer to explore"


def noise_hint(v):
    names = ["Flat and nearly empty", "Gentle, a few craters", "Rolling, cratered", "Rugged, craters and rocks", "Broken ground, full of craters and rocks"]
    return names[min(v // 20, 4)]


class WorldScreen(Screen):
    """Starts with all that the generator can do: the largest map, with a lava tube under it."""

    BINDINGS = [Binding("up", "app.focus_previous", "Move", key_display="↑↓"), Binding("down", "app.focus_next", show=False),
                Binding("enter", "accept", "Place rovers", priority=True), Binding("b", "design_body", "Body designer"),
                Binding("r", "reroll", "Different world"), Binding("v", "look", "See it in 3D"),
                Binding("u", "under", "Hide cave"), Binding("w", "command('watch')", "Watch"), Binding("d", "command('drive')", "Drive"),
                Binding("f", "command('mission')", "Film"), Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, initial_body: CelestialBody | str | None = None):
        super().__init__()
        self.body = resolve_body(initial_body)
        self._custom_bodies: dict[str, CelestialBody] = {}
        if self.body.id not in BODIES:
            self._custom_bodies[self.body.id] = self.body
        self.seed, self.site = int(np.random.default_rng().integers(1_000_000)), None
        self.busy = False

    def _body_options(self) -> dict[str, str]:
        opts = {}
        for k in available_body_names():
            try:
                opts[k] = resolve_body(k).name
            except Exception:
                continue
        for k, b in self._custom_bodies.items():
            opts[k] = b.name
        return opts

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Column(classes="side"):
                yield Static("New world", classes="heading")
                yield Slider("Size", "m", SIZES, SIZES[-1], size_hint, id="size")
                yield Slider("Noise", "%", range(0, 101, 5), 50, noise_hint, id="noise")
                yield Choice("Ground", {"surface": "Generated", "lola": "NASA south pole"}, "surface", id="ground")
                yield Choice("Lava tube", {True: "Yes", False: "No"}, True, id="cave")
                yield Choice("Body", self._body_options(), self.body.id, compact=True, id="body")
                yield Static(id="facts")
                yield Static(id="error")
            yield MapView()
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query_one("#size").focus()
        self.build()

    def on_slider_changed(self, _event):
        self.build()

    def on_choice_changed(self, event):
        if event.control.id == "body":
            key = event.control.value
            self.body = self._custom_bodies[key] if key in self._custom_bodies else resolve_body(key)
        self.build()

    def action_reroll(self):
        self.seed = int(np.random.default_rng().integers(1_000_000))
        self.build()

    def action_design_body(self):
        def apply_custom(b: CelestialBody):
            self.body = b
            self._custom_bodies[b.id] = b
            picker = self.query_one("#body", Choice)
            picker.set_options(self._body_options(), b.id)
            self.build()

        self.app.push_screen(BodyScreen(initial_body=self.body, on_apply=apply_custom))

    def _wanted(self):
        """What Site needs to make the world that is set."""
        ground, cave = self.query_one("#ground", Choice).value, self.query_one("#cave", Choice).value
        kind = {("surface", True): "cave", ("lola", True): "lola-cave"}.get((ground, cave), ground)
        return self.query_one("#size", Slider).value, self.query_one("#noise", Slider).value / 100, self.seed, kind

    def _full_wanted(self):
        return (*self._wanted(), self.body)

    def build(self):
        """Make the world in the background. A large one takes seconds, so only the latest request is worth making."""
        if self.site and (self._made(self.site) != self._wanted() or self.site.body != self.body):
            self.site = None
        if self.busy:
            return
        self.busy = True
        self.query_one("#error", Static).update(Text("Generating...", style=SOFT))
        self._build(self._full_wanted())

    @staticmethod
    def _made(site):
        return site.size, site.noise, site.seed, site.kind

    @work(thread=True)
    def _build(self, want):
        try:
            site, error = Site(*want), ""
        except (ValueError, OSError) as e:  # OSError: the NASA map could not be downloaded
            site, error = None, str(e)
        try:
            self.app.call_from_thread(self._built, want, site, error)
        except RuntimeError:
            pass  # The interface has closed.

    def _built(self, want, site, error):
        self.busy = False
        if not self.is_attached:
            return
        if want != self._full_wanted():
            self.build()  # The sliders have moved on.
            return
        self.site = site
        self.query_one("#error", Static).update(error)
        if site is None:
            self.query_one("#facts", Static).update("")
            self.query_one(MapView).say("No world")
            return
        self.query_one(MapView).show(site)
        b = site.body
        rows = [
            ("Body", f"{b.name} ({b.gravity_m_s2:.2f} m/s²)"),
            ("Height range", f"{site.relief:.1f} m"),
            ("Drivable", f"{100 * site.drivable:.0f}%"),
        ]
        if site.tube_area:
            rows.append(("Lava tube", f"{site.tube_area:,.0f} m²"))
        if "lola" in site.kind:
            rows.append(("Latitude", f"{site.world.lat:.2f}°"))
        rows.append(("World number", f"{site.seed}"))
        self.query_one("#facts", Static).update(Text("\n").join(Text.assemble((f"{a:<15}", SOFT), (b, INK)) for a, b in rows))

    def _ready(self):
        for s in self.query(Slider):
            s.commit()
        if self.site is None or self._made(self.site) != self._wanted() or self.site.body != self.body:
            if not self.query_one("#error", Static).content or self.busy:
                self.notify("The world is still being made.")
            return False
        return True

    def action_accept(self):
        if self._ready():
            self.app.push_screen(FleetScreen(self.site))

    def action_look(self):
        if self._ready():
            self.app.push_screen(LookScreen(self.site))

    def action_under(self):
        self.query_one(MapView).toggle_cave()

    def action_command(self, name):
        """Open the form of another command, filled in with this world."""
        if self._ready():
            s = self.site
            body_arg = s.body.id
            if s.body.id not in BODIES and not (custom_bodies_dir() / f"{s.body.id}.json").exists():
                body_arg = str(save_body(s.body, custom_bodies_dir() / f"{s.body.id}.json"))
            self.app.push_screen(CommandScreen(name, dict(body=body_arg, terrain=s.kind, seed=s.world_seed, difficulty=s.noise, size=s.size)))


# --------------------------------------------------------------------------- look


class LookScreen(Screen):
    """The bare world in 3D: from above, at the way into the cave, inside the tube, and on the ground."""

    BINDINGS = [Binding("tab,v", "place(1)", "Next place", key_display="tab", priority=True), Binding("left", "turn(-1)", "Turn", key_display="←→"), Binding("right", "turn(1)", show=False),
                Binding("up", "go(1)", "Tilt, or walk in the tube", key_display="↑↓"), Binding("down", "go(-1)", show=False),
                Binding("plus,equals_sign", "zoom(0.8)", "Zoom", key_display="+-"), Binding("minus", "zoom(1.25)", show=False), Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, site):
        super().__init__()
        self.site = site
        w = site.world
        c = w.centerline
        self.places = ["From above", "The way in", "In the tube", "On the ground"] if c is not None else ["From above", "On the ground"]
        self.place = 0
        self._stand()
        self.stop, self.dirty = threading.Event(), threading.Event()

    def _stand(self):
        self.name_ = self.places[self.place]
        self.turn, self.tilt, self.far = 0.0, {"From above": 0.75, "The way in": 0.35}.get(self.name_, 0.0), 1.0
        c = self.site.world.centerline
        self.at = 0 if c is None else self._mouth(c) + 6

    def _mouth(self, c):
        """Where along the main tube the roof begins."""
        i = (c[:, :2] / self.site.world.res).astype(int)
        return int(np.argmax(self.site.tube[i[:, 1], i[:, 0]]))

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="caption")
            yield Raster()
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query_one(Raster).say("Starting the renderer. The first time can take a minute.")
        self._caption()
        self.dirty.set()
        self.draw()

    def on_unmount(self):
        self.stop.set()
        self.dirty.set()

    def on_resize(self):
        self.dirty.set()

    def _caption(self):
        self.query_one("#caption", Static).update(Text.assemble((self.name_, f"bold {INK}"), (f"   {self.place + 1} of {len(self.places)}", SOFT)))

    def camera(self):
        """(eye, target, strength of a lamp at the camera)"""
        w = self.site.world
        ground = lambda x, y: float(w.ground[tuple(np.clip((np.array([y, x]) / w.res).astype(int), 0, len(w.S) - 1))])
        ahead = lambda a, t: np.array([np.cos(a) * np.cos(t), np.sin(a) * np.cos(t), np.sin(t)])
        if self.name_ == "From above":
            mid = np.array([w.size / 2, w.size / 2, 0.0])
            return mid - ahead(np.pi / 2 + self.turn, -max(self.tilt, 0.15)) * 1.05 * w.size * self.far, mid, 0.0
        if self.name_ == "On the ground":
            x, y = self.site.spot([])
            eye = np.array([x, y, ground(x, y) + 1.5 * self.far])
            return eye, eye + ahead(self.turn, self.tilt - 0.08), 0.0
        c = w.centerline
        if self.name_ == "The way in":
            k = self._mouth(c)
            mid = np.array([*c[k // 2, :2], c[k // 2, 2] + 1.0])
            a = np.arctan2(*(c[4, :2] - c[0, :2])[::-1]) + self.turn
            eye = mid - ahead(a, -max(self.tilt, 0.1)) * 22 * self.far
            eye[2] = max(eye[2], ground(*eye[:2]) + 1.0)
            return eye, mid, 0.0
        k = int(np.clip(self.at, 0, len(c) - 5))
        d = c[k + 4] - c[k]
        eye = np.array([*c[k, :2], ground(*c[k, :2])])
        if self.site.world.hole[tuple((c[k, 1::-1] / w.res).astype(int))] < 0.5:
            eye[2] = w.F[tuple((c[k, 1::-1] / w.res).astype(int))]
        eye[2] += 1.1
        return eye, eye + ahead(np.arctan2(d[1], d[0]) + self.turn, 0.0), 1500.0

    @work(thread=True)
    def draw(self):
        """Make a new picture whenever the camera has moved."""
        try:
            from .render import Renderer
            from .sun import direction

            with self.app.gpu:
                renderer = Renderer([], self.site.world, body=getattr(self.site, "body", None))
            while not self.stop.is_set():
                self.dirty.wait()
                self.dirty.clear()
                size = self.query_one(Raster).size
                if self.stop.is_set() or size.width < 4 or size.height < 4:
                    continue
                eye, target, lamp = self.camera()
                fov = {"From above": 55.0, "In the tube": 85.0}.get(self.name_, 65.0)
                with self.app.gpu:
                    img = renderer([], eye, target, direction(SUN_AZIMUTH, SUN_ELEVATION), None, (size.width, 2 * size.height), fov, 8, torch=lamp)
                if not self.stop.is_set():
                    self.app.call_from_thread(self._show, img)
        except Exception as e:  # Show it here, since the terminal is not free to print on.
            if not self.stop.is_set():
                self.app.call_from_thread(self.query_one(Raster).say, f"{type(e).__name__}: {e}")

    def _show(self, img):
        if self.is_attached:
            self.query_one(Raster).put(img)

    def action_place(self, step):
        self.place = (self.place + step) % len(self.places)
        self._stand()
        self._caption()
        self.dirty.set()

    def action_turn(self, step):
        self.turn -= 0.2 * step
        self.dirty.set()

    def action_go(self, step):
        if self.name_ == "In the tube":
            self.at = int(np.clip(self.at + 3 * step, 0, len(self.site.world.centerline) - 5))
        else:
            self.tilt = float(np.clip(self.tilt + 0.1 * step, -1.0, 1.5))
        self.dirty.set()

    def action_zoom(self, by):
        self.far = float(np.clip(self.far * by, 0.2, 2.0))
        self.dirty.set()


# --------------------------------------------------------------------------- fleet


class RoverList(Widget, can_focus=True):
    """One row for each rover: its color and how many roverlings it carries."""

    DEFAULT_CSS = "RoverList { height: auto; }"
    ROW = 3
    # These belong here and not on the screen, or the scrolling panel around the list would take the arrow keys.
    BINDINGS = [Binding("up", "screen.select(-1)", "Choose", key_display="↑↓"), Binding("down", "screen.select(1)", show=False),
                Binding("left", "screen.count(-1)", "Roverlings", key_display="←→"), Binding("right", "screen.count(1)", show=False)]

    class Picked(Message):
        def __init__(self, row):
            super().__init__()
            self.row = row

    def __init__(self):
        super().__init__()
        self.rovers, self.selected = [], 0

    def show(self, rovers, selected):
        self.rovers, self.selected = rovers, selected
        self.refresh(layout=True)

    def render(self):
        lines = []
        for i, r in enumerate(self.rovers):
            on, color = i == self.selected, hexed(r.color)
            head = Text.assemble(("▌ " if on else "  ", RED), (f" {i + 1} ", f"bold #101014 on {color}"), (f"  {r.color} rover", f"bold {INK}" if on else SOFT))
            dots = Text.assemble("       ", ("‹ " if on and r.roverlings > 1 else "  ", SOFT), ("● " * r.roverlings, color), ("○ " * (MAX_ROVERLINGS - r.roverlings), FAINT),
                                 ("› " if on and r.roverlings < MAX_ROVERLINGS else "  ", SOFT), (f"{r.roverlings} roverling{'s' * (r.roverlings > 1)}", INK if on else SOFT))
            lines += [head, dots, Text("")]
        return Text("\n").join(lines) if lines else Text("No rovers yet.\nPress A to create one.", style=SOFT)

    def on_click(self, event: events.Click):
        if event.y // self.ROW < len(self.rovers):
            self.post_message(self.Picked(event.y // self.ROW))


class FleetScreen(Screen):
    BINDINGS = [
        Binding("a", "add", "Add rover"), Binding("enter", "launch", "Launch"), Binding("c", "color", "Color"),
        Binding("d,delete", "remove", "Remove", key_display="d"), Binding("shift+up", "move(0,1)", "Move", key_display="shift+arrows"), Binding("shift+down", "move(0,-1)", show=False),
        Binding("shift+left", "move(-1,0)", show=False), Binding("shift+right", "move(1,0)", show=False),
        Binding("v", "look", "3D"), Binding("escape", "app.pop_screen", "Back"),
    ]

    def __init__(self, site):
        super().__init__()
        self.site, self.rovers, self.selected = site, [], 0

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Column(classes="side"):
                yield Static("Rovers", classes="heading")
                yield RoverList()
                yield Static(id="fleet-hint")
            yield MapView()
        yield Footer(show_command_palette=False)

    def on_mount(self):
        add_rover(self.site, self.rovers)
        self.query_one(RoverList).focus()
        self.update()

    def update(self):
        self.selected = min(max(self.selected, 0), max(len(self.rovers) - 1, 0))
        self.query_one(RoverList).show(self.rovers, self.selected)
        side = self.query_one(".side", Column)
        side.call_after_refresh(side.scroll_to, y=max(RoverList.ROW * (self.selected + 2) + 1 - side.size.height, 0), animate=False)
        self.query_one(MapView).show(self.site, self.rovers, self.selected)
        self.query_one("#fleet-hint", Static).update("Click the map to move the chosen rover." if self.rovers else "")

    @property
    def current(self) -> Rover | None:
        return self.rovers[self.selected] if self.rovers else None

    def action_add(self):
        if add_rover(self.site, self.rovers) is None:
            self.notify(f"A fleet has at most {MAX_ROVERS} rovers." if len(self.rovers) >= MAX_ROVERS else "No room for another rover on this world.", severity="warning")
            return
        self.selected = len(self.rovers) - 1
        self.update()

    def action_remove(self):
        if self.rovers:
            self.rovers.pop(self.selected)
            self.update()

    def action_select(self, step):
        if self.rovers:
            self.selected = (self.selected + step) % len(self.rovers)
            self.update()

    def action_count(self, step):
        if self.current:
            self.current.roverlings = min(max(self.current.roverlings + step, 1), MAX_ROVERLINGS)
            self.update()

    def action_color(self):
        if self.current:
            self.current.color = next_color(self.current, self.rovers)
            self.update()

    def action_look(self):
        self.app.push_screen(LookScreen(self.site))

    def _place(self, spot):
        if spot:
            self.current.x, self.current.y = spot
            self.update()

    def action_move(self, dx, dy):
        if self.current:
            self._place(self.site.toward(self.current, dx, dy, [r for r in self.rovers if r is not self.current]))

    def on_map_view_picked(self, event):
        if self.current:
            self._place(self.site.nearest(event.x, event.y, [r for r in self.rovers if r is not self.current]))

    def on_rover_list_picked(self, event):
        self.selected = event.row
        self.update()

    def action_launch(self):
        if not self.rovers:
            self.notify("Create a rover first: press A.", severity="warning")
            return
        self.app.push_screen(SurveyScreen(self.site, [Rover(r.x, r.y, r.color, r.roverlings) for r in self.rovers]))


# --------------------------------------------------------------------------- survey


class SurveyScreen(Screen):
    """The simulation at work: the map or a 3D view, and how every robot is doing."""

    BINDINGS = [Binding("space", "pause", "Pause"), Binding("left,minus", "speed(-1)", "Slower", key_display="←"),
                Binding("right,plus,equals_sign", "speed(1)", "Faster", key_display="→"), Binding("v", "view", "3D or map"),
                Binding("tab,n", "robot(1)", "Next robot", key_display="tab", priority=True), Binding("u", "under", "Hide cave"),
                Binding("a", "turn(0.25,0)", "Turn", key_display="wasd"), Binding("d", "turn(-0.25,0)", show=False), Binding("w", "turn(0,0.12)", show=False),
                Binding("s", "turn(0,-0.12)", show=False), Binding("z", "zoom(0.8)", "Zoom", key_display="zx"), Binding("x", "zoom(1.25)", show=False),
                Binding("escape", "leave", "Back"),
                Binding("up", "scroll(-3)", show=False), Binding("down", "scroll(3)", show=False)]

    def __init__(self, site, rovers):
        super().__init__()
        self.site, self.rovers = site, rovers
        self.speed, self.paused, self.leaving = 4, False, False
        self.now, self.rate, self.failed = None, 0.0, None
        self.stop, self.moved = threading.Event(), False
        self.solid, self.who = False, 1  # whether to show 3D, and which robot, counting through all the teams
        self.angle, self.tilt, self.dist = 0.5, 0.35, 1.0

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Column(classes="side"):
                yield Static(id="summary")
                yield Static(id="teams")
            yield MapView()
            yield Raster(id="solid")
        yield Footer(show_command_palette=False)

    def on_mount(self):
        self.query_one(MapView).show(self.site, self.rovers)
        self.update()
        self.simulate()

    def on_unmount(self):
        self.stop.set()

    @work(thread=True)
    def simulate(self):
        """Run the fleet until the screen closes, sending a picture to the interface now and then."""
        try:
            from .fleet import Fleet
            from .observations import Journal

            policy = self.app.simulator()
            with self.app.gpu:
                fleet = Fleet(self.site, self.rovers, policy)
            journal = Journal(self.site.world.name)
            begin = last = time.perf_counter()  # begin: when the clock would have read zero at this speed
            speed, shown, rate_t = self.speed, 0.0, 0.0
            while not self.stop.is_set():
                t = time.perf_counter()
                if self.paused or (self.now and self.now["done"]):
                    begin, last, rate_t = t - fleet.time / speed, t, fleet.time
                    if self.solid and self.moved:
                        self._film(fleet)
                    self.stop.wait(0.05)
                    continue
                if speed != self.speed:
                    speed, begin = self.speed, t - fleet.time / self.speed
                ahead = fleet.time / speed - (t - begin)
                if ahead > 0.02:
                    self.stop.wait(min(ahead, 0.05))
                elif ahead < -0.5:
                    begin = t - fleet.time / speed  # The computer cannot keep up, so do not try to catch up later.
                    fleet.step()
                else:
                    fleet.step()
                t = time.perf_counter()
                journal.update(fleet.missions)
                if t - shown > FRAME:
                    if t - last > 1.0:
                        self.rate, last, rate_t = (fleet.time - rate_t) / (t - last), t, fleet.time
                    shown = t
                    self._send(dict(fleet.snapshot(), journal=str(journal.path), log_error=journal.error))
                    if self.solid:
                        self._film(fleet)
        except Exception as e:  # Show it here, since the terminal is not free to print on.
            self.failed = f"{type(e).__name__}: {e}"
            self._send(None)

    def _film(self, fleet):
        """Send a 3D picture of the chosen robot."""
        self.moved = False
        size = self.query_one("#solid", Raster).size
        if size.width < 4 or size.height < 4:
            return
        img = fleet.picture(*self.robot, (size.width, 2 * size.height), self.angle, self.tilt, self.dist)
        if not self.stop.is_set():
            self.app.call_from_thread(self._show, img)

    def _show(self, img):
        if self.is_attached:
            self.query_one("#solid", Raster).put(img)

    @property
    def robot(self):
        """The followed robot, as its team and its place in the team. 0 is the rover."""
        k = self.who
        for i, r in enumerate(self.rovers):
            if k <= r.roverlings:
                return i, k
            k -= r.roverlings + 1

    def _send(self, now):
        if not self.stop.is_set():
            self.app.call_from_thread(self._receive, now)

    def _receive(self, now):
        if not self.is_attached:
            return
        self.now = now or self.now
        if now:
            self.query_one(MapView).show(self.site, self.rovers, live=now)
        self.update()

    def _headline(self):
        if self.failed:
            return "The simulation stopped", RED
        if self.leaving:
            return "Escape again to end", RED
        if self.now is None:
            return "Starting the simulator", SOFT
        if self.now["done"]:
            return "Survey finished", INK
        if self.paused:
            return "Paused", INK
        return ("Surveying" if any(t["out"] for t in self.now["teams"]) else "Unloading roverlings"), INK

    def update(self):
        w = max(self.query_one("#summary").size.width or 32, 20)
        words, color = self._headline()
        now = self.now
        t = int(now["t"]) if now else 0
        clock = f"{t // 60}:{t % 60:02d}"
        top = Text.assemble((words, f"bold {color}"), " " * max(w - len(words) - len(clock), 1), (clock, SOFT))
        share = now["explored"] if now else 0.0
        lines = [top, Text(""), Text.assemble((f"{100 * share:.0f}%", f"bold {INK}"), (" explored", SOFT)), bar(share, w, RED)]
        if now and now["cave"] is not None:
            lines.append(Text.assemble((f"{100 * now['cave']:.0f}%", INK), (" of the lava tube", SOFT)))
        if self.failed:
            lines.append(Text(self.failed, style=SOFT))
        elif now is None:
            lines.append(Text("The first start can take a minute.", style=SOFT))
        else:
            slow = self.rate and self.rate < 0.85 * self.speed and not self.paused and not now["done"]
            lines.append(Text(f"{self.speed}x speed" + (f", running at {self.rate:.1f}x" if slow else ""), style=SOFT))
        self.query_one("#summary", Static).update(Text("\n").join(lines))
        out = []
        for i, r in enumerate(self.rovers):
            c, team = hexed(r.color), now["teams"][i] if now else None
            area = f"{team['area']:,.0f} m²" if team else ""
            chosen = self.robot if self.solid else None
            head = Text.assemble((f" {i + 1} ", f"bold #101014 on {c}"), (f" {r.color} rover", f"bold {INK}" + " reverse" * (chosen == (i, 0))))
            out.append(head.append(" " * max(w - head.cell_len - len(area), 1)).append(area, SOFT))
            for s in range(r.roverlings):
                status = team["status"][s + 1] if team else "On the rover"
                charge = team["charge"][s + 1] if team else 1.0
                bad = status in ("Tipped over", "Out of power")
                leader = team and team.get("leaders") and team["leaders"][s] == s + 1
                line = Text.assemble((" ★ " if leader else " ● ", c), (f"{status:<{max(w - 14, 8)}}", (RED if bad else SOFT) + " reverse" * (chosen == (i, s + 1))))
                out.append(line.append_text(bar(charge, 6, RED if charge < 0.2 else c)).append(f"{100 * charge:4.0f}%", SOFT))
            out.append(Text(""))
        if now:
            count = sum(team["recorded"] for team in now["teams"])
            openings = sum(t.get("open_frontiers", 0) for t in now["teams"])
            out.append(Text.assemble((f"{openings} openings", "#5af5ff"), ("  Blocked", "#ff4b4b"), ("  ◆ Rally", "#ffd564")))
            out.append(Text(f"{count} observations", style=f"bold {INK}"))
            if now["log_error"]:
                out.append(Text("Could not save log · " + now["log_error"], style=RED))
            elif count:
                latest = [(note, i) for i, team in enumerate(now["teams"]) for note in team["latest"]]
                for note, i in sorted(latest, key=lambda item: -item[0]["time_s"])[:3]:
                    stamp = int(note["time_s"])
                    out.append(Text.assemble((f"{stamp // 60}:{stamp % 60:02d} ", SOFT),
                                             (f"{i+1}.{note['scout']} ", hexed(self.rovers[i].color)), (note["label"], INK)))
                out.append(Text(now["journal"], style=SOFT))
        self.query_one("#teams", Static).update(Text("\n").join(out))

    def action_pause(self):
        if self.leaving:
            self.leaving = self.paused = False
        else:
            self.paused = not self.paused
        self.update()

    def action_speed(self, step):
        self.speed = SPEEDS[min(max(SPEEDS.index(self.speed) + step, 0), len(SPEEDS) - 1)]
        self.update()

    def action_view(self):
        """Change between the map and a 3D view that follows one robot."""
        self.solid = self.moved = not self.solid
        self.query_one(MapView).display, self.query_one("#solid").display = not self.solid, self.solid
        if self.solid and self.query_one("#solid", Raster).pixels is None:
            self.query_one("#solid", Raster).say("Starting the 3D view")
        self.update()

    def action_robot(self, step):
        self.who = (self.who + step) % sum(r.roverlings + 1 for r in self.rovers)
        self.moved = True
        if not self.solid:
            self.action_view()
        self.update()

    def action_turn(self, angle, tilt):
        self.angle, self.tilt, self.moved = self.angle + angle, min(max(self.tilt + tilt, -0.1), 1.5), True

    def action_zoom(self, by):
        self.dist, self.moved = min(max(self.dist * by, 0.35), 8.0), True

    def action_under(self):
        self.query_one(MapView).toggle_cave()

    def action_scroll(self, rows):
        self.query_one(".side").scroll_relative(y=rows, animate=False)

    def action_leave(self):
        """Ask once before throwing away a survey that is under way."""
        if self.leaving or self.failed or self.now is None or self.now["done"]:
            self.stop.set()
            self.app.pop_screen()
            return
        self.leaving = self.paused = True
        self.update()


# --------------------------------------------------------------------------- app


class RoverLuna(App):
    TITLE = "roverluna"
    ENABLE_COMMAND_PALETTE = False
    CSS = f"""
    Screen {{ background: {NIGHT}; color: {INK}; }}
    #home {{ align: center middle; }}
    #home > Center {{ height: auto; margin-bottom: 1; }}
    #logo {{ width: 18; height: 9; }}
    #title {{ width: auto; color: {INK}; text-style: bold; }}
    #menu {{ width: 40; height: auto; max-height: 100%; border: none; background: transparent; padding: 0; }}
    #menu > .option-list--option {{ padding: 0 2; }}
    #menu > .option-list--option-highlighted {{ background: {RED}; color: #ffffff; text-style: bold; }}
    .side {{ width: 38; padding: 1 2; scrollbar-size-vertical: 1; }}
    .heading {{ text-style: bold; color: {INK}; margin-bottom: 1; }}
    MapView {{ margin: 1 2 1 0; }}
    Choice {{ margin-bottom: 1; }}
    TextLine {{ margin-bottom: 1; }}
    #body-preview {{ padding: 1 2; width: 1fr; }}
    #globe {{ height: 1fr; min-height: 12; }}
    #body-facts {{ height: auto; margin-top: 1; }}
    #solid {{ display: none; margin: 1 2 1 0; }}
    #caption {{ padding: 0 2; height: 1; }}
    #form {{ padding: 1 3; }}
    #form > VerticalScroll {{ height: auto; max-height: 1fr; scrollbar-size-vertical: 1; }}
    #about {{ color: {SOFT}; margin-bottom: 1; }}
    #help {{ color: {SOFT}; margin-top: 1; height: 2; }}
    #output {{ background: {NIGHT}; height: 1fr; scrollbar-size-vertical: 1; }}
    #state {{ margin-top: 1; }}
    #error {{ color: {RED}; margin-top: 1; }}
    #fleet-hint {{ color: {SOFT}; }}
    #teams {{ margin-top: 1; }}
    Footer {{ background: #15151b; }}
    FooterKey {{ background: #15151b; color: {SOFT}; }}
    FooterKey .footer-key--key {{ background: #15151b; color: {INK}; }}
    """

    def __init__(self, policy_path):
        super().__init__()
        self.policy_path, self.policy = policy_path, None
        self.loading = threading.Lock()
        self.gpu = threading.Lock()  # one thread at a time starts up or draws

    def on_mount(self):
        self.push_screen(Home())
        self.warm_up()

    @work(thread=True)
    def warm_up(self):
        """Load the simulator while the user is choosing, so that launching is quick."""
        try:
            self.simulator()
        except Exception:
            pass  # It is reported when a survey starts and tries again.

    def simulator(self):
        """The driving policy, loaded once."""
        with self.loading:
            if self.policy is None:
                import warp as wp

                wp.config.quiet = True
                from . import mission  # noqa: F401
                from .ppo import load

                if not self.policy_path.exists():
                    raise FileNotFoundError(f"no policy at {self.policy_path}. Train one with: roverluna train")
                self.policy = load(self.policy_path, "cuda:0" if wp.is_cuda_available() else "cpu")
            return self.policy


def run(policy_path):
    RoverLuna(policy_path).run()
