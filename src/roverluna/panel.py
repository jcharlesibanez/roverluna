"""The side panel shared by films and the live view: map, share explored, and each robot's battery."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mapping import RES
from .terrain import World

COLORS = [(245, 158, 66), (86, 180, 233), (120, 200, 120), (230, 120, 180)]
WHITE, SOFT, DIM = (240, 240, 240), (190, 190, 198), (60, 62, 70)
PHASES = ["Driving out", "Lowering roverlings", "Releasing roverlings", "Exploring"]
WIDTH, HEIGHT = 400, 720  # at scale 1
TROUBLE = ("Tipped over", "Out of power", "Disabled")
EDGE, TABOO, RALLY = (90, 245, 255), (255, 75, 75), (255, 213, 100)
ROWS_Y, ROW_H = 506, 41


def names(K):
    return ["Rover"] + [f"Roverling {s + 1}" for s in range(K)]


def headline(row):
    """One line about how the mission as a whole is going."""
    crew = row["status"][1:]
    if all(s in TROUBLE for s in crew):
        return "All roverlings are out of action"
    if row["phase"] == 3 and all(s in TROUBLE + ("Finished",) for s in crew):
        return "Exploration finished"
    if "Returning" in crew and all(s in TROUBLE + ("Returning", "Finished") for s in crew):
        return "Returning to the rover"
    return PHASES[row["phase"]]


class Panel:
    def __init__(self, world: World, K, scale=1.0, window=None, body=None):
        """window is an optional (x, y, span) in metres to zoom the map to."""
        from .bodies import resolve_body

        self.K, self.scale, self.world = K, scale, world
        self.body = resolve_body(body if body is not None else getattr(world, "body_id", "moon"))
        self.x0, self.y0, self.span = window or (0.0, 0.0, world.size)
        p = lambda s: max(int(round(s * scale)), 1)
        self.p, self.w, self.h = p, p(WIDTH), p(HEIGHT)
        self.fonts = {s: ImageFont.load_default(p(s)) for s in (13, 15, 20, 38)}
        self.side = p(WIDTH - 24)
        g = np.gradient(world.ground, world.res)
        shade = np.clip(0.42 - 0.5 * g[1] - 0.3 * g[0], 0.05, 1) * 90 + 20
        c = np.clip(((np.arange(self.side) + 0.5) / self.side * self.span), 0, world.size - 1e-3)
        self.ix, self.iy = self.x0 + c, (self.y0 + c)[::-1]
        px = lambda v, r, n: np.minimum((v / r).astype(int), n - 1)
        n = world.S.shape[0]
        ground = shade[np.ix_(px(self.iy, world.res, n), px(self.ix, world.res, n))]
        tint = np.array(self.body.appearance.surface_rgb, float)
        tint = tint / max(tint.mean(), 1e-3)
        self.ground = np.clip(ground[..., None] * tint[None, None, :], 0, 255)

    def row_at(self, y):
        """Which robot's row is at height y (panel pixels), or None."""
        r = int((y / self.scale - ROWS_Y + 4) // ROW_H)
        return r if 0 <= r <= self.K else None

    def draw(self, row, seen, trails, selected=None):
        """row: Mission.snapshot(), seen: Mission.seen_by(), trails: (time, 1 + K, 2 or more) past positions."""
        p, K = self.p, self.K
        m, n = self.ground.copy(), seen.shape[0]
        cell = lambda v: np.minimum((v / RES).astype(int), n - 1)
        layer = seen[np.ix_(cell(self.iy), cell(self.ix))]
        who = layer & 63
        for s in range(K):
            m[who == s + 1] = 0.6 * m[who == s + 1] + 0.4 * np.array(COLORS[s])
        m[layer & 64 != 0] = EDGE
        m[layer & 128 != 0] = TABOO
        tile = Image.fromarray(m.astype(np.uint8))
        d = ImageDraw.Draw(tile)
        at = lambda q: ((q[0] - self.x0) / self.span * self.side, self.side - (q[1] - self.y0) / self.span * self.side)
        pos, live = row["pos"], row["phase"] == 3
        if live:
            for s in range(1, K + 1):
                line = [at(q) for q in trails[:, s]]
                if len(line) > 1:
                    d.line(line, fill=COLORS[s - 1], width=p(2))
            for a in range(K + 1):
                for b in range(a + 1, K + 1):
                    if row["links"][a, b]:
                        d.line([at(pos[a]), at(pos[b])], fill=(200, 200, 210), width=1)
        for point in row.get("rallies", ()):
            (x, y), r = at(point), p(6)
            d.polygon([(x-r, y), (x, y-r), (x+r, y), (x, y+r)], fill=RALLY, outline=(30, 22, 8))
        x, y = at(pos[0])
        d.rectangle([x - p(7), y - p(7), x + p(7), y + p(7)], fill=(235, 235, 240), outline=(0, 0, 0))
        for s in range(1, K + 1) if live else ():
            (x, y), r = at(pos[s]), p(8)
            d.ellipse([x - r, y - r, x + r, y + r], fill=COLORS[s - 1], outline=(255, 255, 255), width=p(2) if selected == s else 1)
            d.text((x, y), str(s), font=self.fonts[13], fill=(0, 0, 0), anchor="mm")
        if live:
            self._bubbles(d, [at(q) for q in pos], row.get("observations", ()))

        img = Image.new("RGB", (self.w, self.h), (14, 15, 18))
        img.paste(tile, (p(12), p(12)))
        d = ImageDraw.Draw(img)
        L, R = p(14), p(WIDTH - 14)
        text = lambda x, y, s, size, fill=WHITE, anchor="la": d.text((x, p(y)), s, font=self.fonts[size], fill=fill, anchor=anchor)
        text(L, 398, headline(row), 20)
        text(R, 398, f"{int(row['t'] // 60)}:{int(row['t'] % 60):02d}", 20, SOFT, "ra")
        every, out, cave = row["explored"]
        text(L, 422, f"{100 * every:.0f}%", 38)
        text(p(110), 430, "explored", 15, SOFT)
        text(R, 430, f"{row['area']:,.0f} sq m mapped", 15, SOFT, "ra")
        self._bar(d, p(110), p(453), R, p(8), every, (120, 200, 255))
        if cave == cave:
            text(L, 474, f"Surface {100 * out:.0f}%", 15, SOFT)
            text(p(110), 474, f"Cave {100 * cave:.0f}%", 15, SOFT)
        if "open_frontiers" in row:
            text(R, 474, f"{row['open_frontiers']} openings", 15, EDGE, "ra")
        leaders = row.get("leaders", ())
        for s, name in enumerate(names(K)):
            y, soc = ROWS_Y + s * ROW_H, float(row["soc"][s])
            c = (235, 235, 240) if s == 0 else COLORS[s - 1]
            if s == selected:
                d.rectangle([p(6), p(y - 4), p(WIDTH - 6), p(y + ROW_H - 6)], fill=(38, 41, 50))
            status = row["status"][s]
            text(L, y, name, 15, c)
            if s and len(leaders) >= s and leaders[s-1] == s:
                # Draw a star explicitly because Pillow's default font lacks ★.
                a = np.arange(10) * np.pi / 5 - np.pi / 2
                r = np.tile([p(8), p(3)], 5)
                d.polygon(list(zip(p(110) + r * np.cos(a), p(y+8) + r * np.sin(a))), fill=RALLY)
                text(p(123), y, "Leader", 13, RALLY)
            text(R, y, status, 15, (255, 110, 90) if status in TROUBLE else SOFT, "ra")
            self._bar(d, L, p(y + 21), p(214), p(9), soc, (235, 80, 70) if soc < 0.2 else c)
            text(p(222), y + 17, f"{100 * soc:.0f}%", 15)
            text(R, y + 18, f"solar {row['solar'][s]:.0f} W", 13, SOFT, "ra")
        return img

    def _bubbles(self, draw, positions, observations):
        p, font = self.p, self.fonts[15]
        occupied = [(x-p(9), y-p(9), x+p(9), y+p(9)) for x, y in positions]
        for note in observations:
            scout, label = note["scout"], note["label"]
            x, y = positions[scout]
            if not (0 <= x < self.side and 0 <= y < self.side):
                continue
            color = COLORS[scout-1]
            width = draw.textlength(label, font=font) + p(18)
            left = max(0, min(self.side - width, x - width / 2))
            right = left + width
            for sign in (-1, 1):
                cy = y + sign * p(32)
                top, bottom = cy - p(13), cy + p(13)
                if top < 0 or bottom >= self.side:
                    continue
                if any(left < r and right > l and top < b and bottom > t for l, t, r, b in occupied):
                    continue
                occupied.append((left, top, right, bottom))
                draw.rounded_rectangle(occupied[-1], radius=p(7), fill=color)
                tip = max(left+p(10), min(right-p(10), x))
                base = cy - sign*p(12)
                draw.polygon([(tip-p(6), base), (tip+p(6), base), (x, y+sign*p(10))], fill=color)
                draw.text(((left+right)/2, cy), label, fill=(14, 15, 18), font=font, anchor="mm")
                break

    @staticmethod
    def _bar(d, x0, y0, x1, h, v, color):
        d.rectangle([x0, y0, x1, y0 + h], fill=DIM)
        d.rectangle([x0, y0, x0 + int((x1 - x0) * min(max(v, 0), 1)), y0 + h], fill=color)
