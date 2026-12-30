"""Generate publication-ready elevated 3/4 isometric/axonometric track diagrams for UAV (БпЛА) and UGV (НРК).

Reads obstacle geometry directly from ``world.xml`` and ``rover_world.xml``,
projects every 3D primitive using an exact right-handed orthographic 3D camera
positioned to the side, slightly behind, and above the corridor so the entire
track is clearly visible left-to-right, exports vector SVGs, and rasterizes
600 DPI PNGs with embedded ``pHYs`` metadata using headless Chrome.
"""

from __future__ import annotations

import math
import struct
import subprocess
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / "tmp"
OUT_DIR = ROOT / "docs"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

# Physical journal size: 140 mm x 76.2 mm at 600 DPI -> 3306 x 1800 px.
# Typography is sized generously so every label remains crisp and readable even
# when inserted compactly at 85-110 mm width in a journal layout.
SVG_W = 1102
SVG_H = 600
SCALE_FACTOR = 3
TARGET_DPI = 600


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def pts_str(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


class OrthoCamera:
    """Exact right-handed orthographic 3D camera (elevated side-angled isometric view).

    Camera sits in the (-X, -Y, +Z) octant looking along L toward (+X, +Y, -Z):
      az_deg: azimuth angle from -Y toward -X
      el_deg: elevation angle above the XY ground plane
    Visible box faces are strictly (-X, -Y, +Z).
    """

    def __init__(self, az_deg: float, el_deg: float, scale: float, ox: float, oy: float) -> None:
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        cx = -math.sin(az) * math.cos(el)
        cy = -math.cos(az) * math.cos(el)
        cz = math.sin(el)
        self.L = (-cx, -cy, -cz)
        rx, ry = self.L[1], -self.L[0]
        rlen = math.hypot(rx, ry)
        self.R = (rx / rlen, ry / rlen, 0.0)
        self.U = (
            self.R[1] * self.L[2] - self.R[2] * self.L[1],
            self.R[2] * self.L[0] - self.R[0] * self.L[2],
            self.R[0] * self.L[1] - self.R[1] * self.L[0],
        )
        self.scale = scale
        self.ox = ox
        self.oy = oy

    def p(self, x: float, y: float, z: float = 0.0) -> tuple[float, float]:
        u = x * self.R[0] + y * self.R[1] + z * self.R[2]
        v = x * self.U[0] + y * self.U[1] + z * self.U[2]
        return (self.ox + u * self.scale, self.oy - v * self.scale)

    def depth(self, x: float, y: float, z: float = 0.0) -> float:
        return x * self.L[0] + y * self.L[1] + z * self.L[2]

    def x_screen_angle_deg(self) -> float:
        p0 = self.p(0.0, 0.0, 0.0)
        p1 = self.p(10.0, 0.0, 0.0)
        return math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))


def parse_world_obstacles(xml_path: Path) -> dict:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    wb = root.find("worldbody")

    cylinders = []
    beams = []
    overpass_top = None
    overpass_sups = []
    boxes = []
    gates = []
    arms = []

    for geom in wb.findall("geom"):
        name = geom.attrib.get("name", "")
        gtype = geom.attrib.get("type", "")
        if gtype == "cylinder" and name.startswith("p"):
            pos = [float(v) for v in geom.attrib["pos"].split()]
            size = [float(v) for v in geom.attrib["size"].split()]
            cylinders.append((pos[0], pos[1], size[0], 2.0 * size[1]))
        elif gtype == "capsule" and name.startswith("beam"):
            pos = [float(v) for v in geom.attrib["pos"].split()]
            size = [float(v) for v in geom.attrib["size"].split()]
            beams.append((pos[0], pos[2], size[0]))
        elif name == "overpass_top":
            pos = [float(v) for v in geom.attrib["pos"].split()]
            size = [float(v) for v in geom.attrib["size"].split()]
            overpass_top = (pos[0], pos[1], pos[2], size[0], size[1], size[2])
        elif name.startswith("overpass_sup"):
            pos = [float(v) for v in geom.attrib["pos"].split()]
            size = [float(v) for v in geom.attrib["size"].split()]
            overpass_sups.append((pos[0], pos[1], pos[2], size[0], size[1], size[2]))

    for body in wb.findall("body"):
        bname = body.attrib.get("name", "")
        pos = [float(v) for v in body.attrib.get("pos", "0 0 0").split()]
        if bname.startswith("box_"):
            g = body.find("geom")
            size = [float(v) for v in g.attrib["size"].split()]
            boxes.append((pos[0], pos[1], pos[2], size[0], size[1], size[2]))
        elif bname in ("gateL", "gateR"):
            g = body.find("geom")
            size = [float(v) for v in g.attrib["size"].split()]
            gates.append((bname, pos[0], pos[1], pos[2], size[0], size[1], size[2]))
        elif bname.startswith("arm"):
            g = body.find("geom")
            size = [float(v) for v in g.attrib["size"].split()]
            # In run.py drive_course(), body quat applies Rx(90) on top of geom euler="90 0 0",
            # orienting the capsule vertically along Z from ground up to pos[2] + size[1].
            arms.append((pos[0], pos[1], size[0], pos[2] + size[1]))

    return {
        "cylinders": cylinders,
        "beams": beams,
        "overpass_top": overpass_top,
        "overpass_sups": overpass_sups,
        "boxes": boxes,
        "gates": gates,
        "arms": arms,
    }


def draw_box(
    cam: OrthoCamera,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    fill_top: str,
    fill_nx: str,
    fill_ny: str,
    stroke: str = "#334155",
    stroke_w: float = 0.95,
    opacity: float = 1.0,
    extra_faces: str = "",
) -> str:
    """Draw an axis-aligned 3D box showing its 3 camera-facing faces (+Z, -X, -Y)."""
    top = [cam.p(x0, y0, z1), cam.p(x1, y0, z1), cam.p(x1, y1, z1), cam.p(x0, y1, z1)]
    fnx = [cam.p(x0, y0, z0), cam.p(x0, y1, z0), cam.p(x0, y1, z1), cam.p(x0, y0, z1)]
    fny = [cam.p(x0, y0, z0), cam.p(x1, y0, z0), cam.p(x1, y0, z1), cam.p(x0, y0, z1)]

    op = f' opacity="{opacity:.2f}"' if opacity < 0.999 else ""
    parts = [f"<g{op}>"]
    parts.append(
        f'<polygon points="{pts_str(fnx)}" fill="{fill_nx}" stroke="{stroke}" '
        f'stroke-width="{stroke_w:.2f}" stroke-linejoin="round"/>'
    )
    parts.append(
        f'<polygon points="{pts_str(fny)}" fill="{fill_ny}" stroke="{stroke}" '
        f'stroke-width="{stroke_w:.2f}" stroke-linejoin="round"/>'
    )
    parts.append(
        f'<polygon points="{pts_str(top)}" fill="{fill_top}" stroke="{stroke}" '
        f'stroke-width="{stroke_w:.2f}" stroke-linejoin="round"/>'
    )
    if extra_faces:
        parts.append(extra_faces)
    parts.append("</g>")
    return "\n".join(parts)


def draw_vertical_cylinder(
    cam: OrthoCamera,
    cx: float,
    cy: float,
    r: float,
    h: float,
    grad_id: str = "pillarGrad",
    top_fill: str = "#E2E8F0",
    stroke: str = "#1E293B",
    stroke_w: float = 0.95,
) -> str:
    """Draw a smooth shaded vertical cylinder with ground shadow."""
    n = 28
    top_pts = []
    bot_pts = []
    sh_pts = []
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        dx = r * math.cos(ang)
        dy = r * math.sin(ang)
        top_pts.append(cam.p(cx + dx, cy + dy, h))
        bot_pts.append(cam.p(cx + dx, cy + dy, 0.0))
        sh_pts.append(cam.p(cx + dx * 1.15 + 0.42, cy + dy * 1.15 + 0.30, 0.0))

    min_i = min(range(n), key=lambda i: bot_pts[i][0])
    max_i = max(range(n), key=lambda i: bot_pts[i][0])

    def arc(i0: int, i1: int, step: int) -> list[int]:
        out = [i0]
        cur = i0
        while cur != i1:
            cur = (cur + step) % n
            out.append(cur)
        return out

    a1 = arc(min_i, max_i, 1)
    a2 = arc(min_i, max_i, -1)
    front_bot = (
        a1 if sum(bot_pts[i][1] for i in a1) / len(a1) > sum(bot_pts[i][1] for i in a2) / len(a2) else a2
    )
    body_poly = [bot_pts[i] for i in front_bot] + [top_pts[i] for i in reversed(front_bot)]

    return "\n".join(
        [
            f'<polygon points="{pts_str(sh_pts)}" fill="#0F172A" opacity="0.12"/>',
            f'<polygon points="{pts_str(body_poly)}" fill="url(#{grad_id})" stroke="{stroke}" stroke-width="{stroke_w:.2f}" stroke-linejoin="round"/>',
            f'<polygon points="{pts_str(top_pts)}" fill="{top_fill}" stroke="{stroke}" stroke-width="{stroke_w:.2f}" stroke-linejoin="round"/>',
        ]
    )


def draw_vertical_capsule(
    cam: OrthoCamera,
    cx: float,
    cy: float,
    r: float,
    h_cyl: float,
    grad_id: str = "amberColGrad",
    stroke: str = "#78350F",
    stroke_w: float = 1.0,
) -> str:
    """Draw a smooth vertical amber-orange rounded-top capsule pillar (arm0/arm1)."""
    n = 28
    bot_pts = []
    top_pts = []
    sh_pts = []
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        dx = r * math.cos(ang)
        dy = r * math.sin(ang)
        bot_pts.append(cam.p(cx + dx, cy + dy, 0.0))
        top_pts.append(cam.p(cx + dx, cy + dy, h_cyl))
        sh_pts.append(cam.p(cx + dx * 1.2 + 0.36, cy + dy * 1.2 + 0.26, 0.0))

    min_i = min(range(n), key=lambda i: bot_pts[i][0])
    max_i = max(range(n), key=lambda i: bot_pts[i][0])

    def arc(i0: int, i1: int, step: int) -> list[int]:
        out = [i0]
        cur = i0
        while cur != i1:
            cur = (cur + step) % n
            out.append(cur)
        return out

    a1 = arc(min_i, max_i, 1)
    a2 = arc(min_i, max_i, -1)
    front_bot = (
        a1 if sum(bot_pts[i][1] for i in a1) / len(a1) > sum(bot_pts[i][1] for i in a2) / len(a2) else a2
    )

    # Smooth hemispherical dome cap outline on top of the vertical capsule
    c_top = cam.p(cx, cy, h_cyl)
    rx_scr = 0.5 * abs(top_pts[max_i][0] - top_pts[min_i][0])
    dome_pts = []
    m = 16
    for j in range(m + 1):
        # Go from max_i (right) over top to min_i (left)
        ang = math.pi * j / m
        px = c_top[0] + rx_scr * math.cos(ang)
        py = c_top[1] - rx_scr * math.sin(ang)
        dome_pts.append((px, py))

    # Full rounded-top silhouette polygon: lower front arc (left->right) + dome arc (right->left)
    sil_poly = [bot_pts[i] for i in front_bot] + dome_pts

    # Subtle bright specular highlight band on top dome
    hl_x = c_top[0] - rx_scr * 0.28
    hl_y = c_top[1] - rx_scr * 0.32
    return "\n".join(
        [
            f'<polygon points="{pts_str(sh_pts)}" fill="#78350F" opacity="0.16"/>',
            f'<polygon points="{pts_str(sil_poly)}" fill="url(#{grad_id})" stroke="{stroke}" stroke-width="{stroke_w:.2f}" stroke-linejoin="round"/>',
            f'<ellipse cx="{hl_x:.2f}" cy="{hl_y:.2f}" rx="{rx_scr * 0.28:.2f}" ry="{rx_scr * 0.42:.2f}" fill="#FEF9C3" opacity="0.55"/>',
        ]
    )


def draw_horizontal_beam(
    cam: OrthoCamera,
    x: float,
    y0: float,
    y1: float,
    z: float,
    r: float,
) -> str:
    """Draw a horizontal cylindrical beam along Y at (x, z) with smooth shading & ground shadow."""
    sh = [
        cam.p(x - r * 0.85 + 0.38, y0, 0.0),
        cam.p(x + r * 0.85 + 0.38, y0, 0.0),
        cam.p(x + r * 0.85 + 0.38, y1, 0.0),
        cam.p(x - r * 0.85 + 0.38, y1, 0.0),
    ]

    n = 30
    c0 = []
    c1 = []
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        dx = r * math.cos(ang)
        dz = r * math.sin(ang)
        c0.append(cam.p(x + dx, y0, z + dz))
        c1.append(cam.p(x + dx, y1, z + dz))

    ax_u = cam.p(x, y1, z)[0] - cam.p(x, y0, z)[0]
    ax_v = cam.p(x, y1, z)[1] - cam.p(x, y0, z)[1]
    alen = math.hypot(ax_u, ax_v)
    nu, nv = -ax_v / alen, ax_u / alen

    i_lo = min(range(n), key=lambda i: c0[i][0] * nu + c0[i][1] * nv)
    i_hi = max(range(n), key=lambda i: c0[i][0] * nu + c0[i][1] * nv)

    def arc(i0: int, i1: int, step: int) -> list[int]:
        res = [i0]
        cur = i0
        while cur != i1:
            cur = (cur + step) % n
            res.append(cur)
        return res

    a1 = arc(i_lo, i_hi, 1)
    a2 = arc(i_lo, i_hi, -1)
    s1 = sum(-math.cos(2 * math.pi * i / n) + math.sin(2 * math.pi * i / n) for i in a1) / len(a1)
    s2 = sum(-math.cos(2 * math.pi * i / n) + math.sin(2 * math.pi * i / n) for i in a2) / len(a2)
    vis = a1 if s1 > s2 else a2

    parts = [f'<polygon points="{pts_str(sh)}" fill="#78350F" opacity="0.15"/>']

    for j in range(len(vis) - 1):
        ia, ib = vis[j], vis[j + 1]
        aa = 2.0 * math.pi * ia / n
        ab = 2.0 * math.pi * ib / n
        nx = math.cos(aa) + math.cos(ab)
        nz = math.sin(aa) + math.sin(ab)
        nlen = math.hypot(nx, nz) or 1.0
        nx /= nlen
        nz /= nlen
        lit = max(0.0, min(1.0, 0.48 + 0.36 * nz - 0.24 * nx))
        if lit < 0.55:
            t = lit / 0.55
            rr = int(180 + (245 - 180) * t)
            gg = int(83 + (158 - 83) * t)
            bb = int(9 + (11 - 9) * t)
        else:
            t = (lit - 0.55) / 0.45
            rr = int(245 + (254 - 245) * t)
            gg = int(158 + (235 - 158) * t)
            bb = int(11 + (150 - 11) * t)
        col = f"#{rr:02x}{gg:02x}{bb:02x}"
        quad = [c0[ia], c0[ib], c1[ib], c1[ia]]
        parts.append(f'<polygon points="{pts_str(quad)}" fill="{col}" stroke="{col}" stroke-width="0.35"/>')

    parts.append(
        f'<line x1="{c0[i_lo][0]:.2f}" y1="{c0[i_lo][1]:.2f}" x2="{c1[i_lo][0]:.2f}" y2="{c1[i_lo][1]:.2f}" '
        f'stroke="#78350F" stroke-width="1.15"/>'
    )
    parts.append(
        f'<line x1="{c0[i_hi][0]:.2f}" y1="{c0[i_hi][1]:.2f}" x2="{c1[i_hi][0]:.2f}" y2="{c1[i_hi][1]:.2f}" '
        f'stroke="#78350F" stroke-width="1.15"/>'
    )
    parts.append(
        f'<polygon points="{pts_str(c0)}" fill="#D97706" stroke="#78350F" stroke-width="1.15" stroke-linejoin="round"/>'
    )
    pc = cam.p(x, y0, z)
    parts.append(f'<circle cx="{pc[0]:.2f}" cy="{pc[1]:.2f}" r="1.6" fill="#FEF3C7" opacity="0.85"/>')
    return "\n".join(parts)


def draw_cardboard_box(
    cam: OrthoCamera,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    hz: float,
) -> str:
    """Draw a 1x1x1 m yieldable crate/cardboard cube with diagonal brace details."""
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = 0.0, 2.0 * hz

    p_nx_a = cam.p(x0, y0 + 0.08, z0 + 0.08)
    p_nx_b = cam.p(x0, y1 - 0.08, z1 - 0.08)
    p_ny_a = cam.p(x0 + 0.08, y0, z0 + 0.08)
    p_ny_b = cam.p(x1 - 0.08, y0, z1 - 0.08)
    tm1 = cam.p(cx, y0, z1)
    tm2 = cam.p(cx, y1, z1)

    extra = "\n".join(
        [
            f'<line x1="{p_nx_a[0]:.2f}" y1="{p_nx_a[1]:.2f}" x2="{p_nx_b[0]:.2f}" y2="{p_nx_b[1]:.2f}" stroke="#784718" stroke-width="0.75" opacity="0.78"/>',
            f'<line x1="{p_ny_a[0]:.2f}" y1="{p_ny_a[1]:.2f}" x2="{p_ny_b[0]:.2f}" y2="{p_ny_b[1]:.2f}" stroke="#5C340E" stroke-width="0.75" opacity="0.78"/>',
            f'<line x1="{tm1[0]:.2f}" y1="{tm1[1]:.2f}" x2="{tm2[0]:.2f}" y2="{tm2[1]:.2f}" stroke="#8C5A24" stroke-width="0.65" opacity="0.65"/>',
        ]
    )
    return draw_box(
        cam,
        x0,
        x1,
        y0,
        y1,
        z0,
        z1,
        fill_top="#EAC086",
        fill_nx="#D0954E",
        fill_ny="#A96E2C",
        stroke="#5C340E",
        stroke_w=0.80,
        extra_faces=extra,
    )


def draw_target_rover(cam: OrthoCamera, x: float, y: float, icon_scale: float = 2.05) -> str:
    """Draw the red leading target box with its tall vertical mast."""
    hx = 0.35 * icon_scale
    hy = 0.25 * icon_scale
    hz = 0.20 * icon_scale
    mhx = 0.075 * icon_scale
    mhy = 0.075 * icon_scale
    mz0 = 2.0 * hz
    mz1 = mz0 + 0.58 * icon_scale

    sh = [
        cam.p(x - hx * 1.1 + 0.2, y - hy * 1.1 + 0.2, 0.0),
        cam.p(x + hx * 1.2 + 0.2, y - hy * 1.1 + 0.2, 0.0),
        cam.p(x + hx * 1.2 + 0.2, y + hy * 1.2 + 0.2, 0.0),
        cam.p(x - hx * 1.1 + 0.2, y + hy * 1.2 + 0.2, 0.0),
    ]
    return "\n".join(
        [
            f'<polygon points="{pts_str(sh)}" fill="#7F1D1D" opacity="0.18"/>',
            draw_box(
                cam,
                x - hx,
                x + hx,
                y - hy,
                y + hy,
                0.02,
                mz0,
                fill_top="#F87171",
                fill_nx="#EF4444",
                fill_ny="#B91C1C",
                stroke="#7F1D1D",
                stroke_w=1.0,
            ),
            draw_box(
                cam,
                x - mhx,
                x + mhx,
                y - mhy,
                y + mhy,
                mz0,
                mz1,
                fill_top="#FCA5A5",
                fill_nx="#EF4444",
                fill_ny="#B91C1C",
                stroke="#7F1D1D",
                stroke_w=0.85,
            ),
        ]
    )


def draw_uav_drone(cam: OrthoCamera, x: float, y: float, z: float, icon_scale: float = 2.45) -> str:
    """Draw Skydio X2 quadcopter with 4 translucent rotors, altitude stem, and ground shadow."""
    arm = 0.42 * icon_scale
    rr = 0.26 * icon_scale

    pg = cam.p(x, y, 0.0)
    pc = cam.p(x, y, z)
    sh = [
        cam.p(x + arm * 0.9 * math.cos(2 * math.pi * k / 20), y + arm * 0.9 * math.sin(2 * math.pi * k / 20), 0.0)
        for k in range(20)
    ]

    parts = [
        f'<polygon points="{pts_str(sh)}" fill="#0F172A" opacity="0.16"/>',
        f'<line x1="{pg[0]:.2f}" y1="{pg[1]:.2f}" x2="{pc[0]:.2f}" y2="{pc[1]:.2f}" '
        f'stroke="#1D4ED8" stroke-width="1.5" stroke-dasharray="3.5,2.5"/>',
        f'<circle cx="{pg[0]:.2f}" cy="{pg[1]:.2f}" r="2.6" fill="#1D4ED8"/>',
    ]

    p0 = cam.p(x - arm * 0.72, y - arm * 0.72, z)
    p1 = cam.p(x + arm * 0.72, y + arm * 0.72, z)
    p2 = cam.p(x - arm * 0.72, y + arm * 0.72, z)
    p3 = cam.p(x + arm * 0.72, y - arm * 0.72, z)
    parts.append(
        f'<line x1="{p0[0]:.2f}" y1="{p0[1]:.2f}" x2="{p1[0]:.2f}" y2="{p1[1]:.2f}" stroke="#0F172A" stroke-width="2.7" stroke-linecap="round"/>'
    )
    parts.append(
        f'<line x1="{p2[0]:.2f}" y1="{p2[1]:.2f}" x2="{p3[0]:.2f}" y2="{p3[1]:.2f}" stroke="#0F172A" stroke-width="2.7" stroke-linecap="round"/>'
    )

    parts.append(
        draw_box(
            cam,
            x - 0.24 * icon_scale,
            x + 0.26 * icon_scale,
            y - 0.13 * icon_scale,
            y + 0.13 * icon_scale,
            z - 0.08 * icon_scale,
            z + 0.10 * icon_scale,
            fill_top="#3B82F6",
            fill_nx="#2563EB",
            fill_ny="#1E3A8A",
            stroke="#0F172A",
            stroke_w=1.0,
        )
    )

    rotors = [
        (x + arm * 0.72, y + arm * 0.72),
        (x - arm * 0.72, y + arm * 0.72),
        (x + arm * 0.72, y - arm * 0.72),
        (x - arm * 0.72, y - arm * 0.72),
    ]
    rotors.sort(key=lambda rp: cam.depth(rp[0], rp[1], z), reverse=True)
    for rx, ry in rotors:
        disc = [
            cam.p(rx + rr * math.cos(2 * math.pi * k / 18), ry + rr * math.sin(2 * math.pi * k / 18), z + 0.08 * icon_scale)
            for k in range(18)
        ]
        rc = cam.p(rx, ry, z + 0.08 * icon_scale)
        parts.append(
            f'<polygon points="{pts_str(disc)}" fill="#DBEAFE" fill-opacity="0.78" stroke="#1E3A8A" stroke-width="1.05"/>'
        )
        parts.append(f'<circle cx="{rc[0]:.2f}" cy="{rc[1]:.2f}" r="1.6" fill="#0F172A"/>')
    return "\n".join(parts)


def draw_ugv_rover(cam: OrthoCamera, x: float, y: float, icon_scale: float = 2.35) -> str:
    """Draw the 4-wheel differential-drive UGV platform."""
    s = icon_scale
    sh = [
        cam.p(x - 0.42 * s + 0.2, y - 0.36 * s + 0.2, 0.0),
        cam.p(x + 0.48 * s + 0.2, y - 0.36 * s + 0.2, 0.0),
        cam.p(x + 0.48 * s + 0.2, y + 0.38 * s + 0.2, 0.0),
        cam.p(x - 0.42 * s + 0.2, y + 0.38 * s + 0.2, 0.0),
    ]
    parts = [f'<polygon points="{pts_str(sh)}" fill="#0F172A" opacity="0.18"/>']

    for wx in (x + 0.24 * s, x - 0.24 * s):
        parts.append(
            draw_box(
                cam,
                wx - 0.12 * s,
                wx + 0.12 * s,
                y + 0.18 * s,
                y + 0.30 * s,
                0.0,
                0.24 * s,
                fill_top="#334155",
                fill_nx="#1E293B",
                fill_ny="#0F172A",
                stroke="#020617",
                stroke_w=0.8,
            )
        )
    parts.append(
        draw_box(
            cam,
            x - 0.36 * s,
            x + 0.38 * s,
            y - 0.20 * s,
            y + 0.20 * s,
            0.09 * s,
            0.22 * s,
            fill_top="#60A5FA",
            fill_nx="#2563EB",
            fill_ny="#1D4ED8",
            stroke="#1E3A8A",
            stroke_w=1.0,
        )
    )
    parts.append(
        draw_box(
            cam,
            x - 0.20 * s,
            x + 0.14 * s,
            y - 0.13 * s,
            y + 0.13 * s,
            0.22 * s,
            0.34 * s,
            fill_top="#475569",
            fill_nx="#334155",
            fill_ny="#1E293B",
            stroke="#0F172A",
            stroke_w=0.9,
        )
    )
    for wx in (x + 0.24 * s, x - 0.24 * s):
        parts.append(
            draw_box(
                cam,
                wx - 0.12 * s,
                wx + 0.12 * s,
                y - 0.30 * s,
                y - 0.18 * s,
                0.0,
                0.24 * s,
                fill_top="#334155",
                fill_nx="#1E293B",
                fill_ny="#0F172A",
                stroke="#020617",
                stroke_w=0.8,
            )
        )
    return "\n".join(parts)


def draw_floor_slab(
    cam: OrthoCamera,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    zone_bands: list[tuple[float, float, str]] | None = None,
    slab_h: float = 0.65,
) -> str:
    """Draw elevated isometric ground slab with subtle zone bands and 5 m metric grid."""
    sh = [
        cam.p(x_min + 0.6, y_min - 0.4, -slab_h - 0.15),
        cam.p(x_max + 0.6, y_min - 0.4, -slab_h - 0.15),
        cam.p(x_max + 0.6, y_max - 0.4, -slab_h - 0.15),
        cam.p(x_min + 0.6, y_max - 0.4, -slab_h - 0.15),
    ]
    parts = [f'<polygon points="{pts_str(sh)}" fill="#0F172A" opacity="0.06"/>']

    parts.append(
        draw_box(
            cam,
            x_min,
            x_max,
            y_min,
            y_max,
            -slab_h,
            0.0,
            fill_top="#F8FAFC",
            fill_nx="#CBD5E1",
            fill_ny="#E2E8F0",
            stroke="#64748B",
            stroke_w=1.1,
        )
    )

    if zone_bands:
        for za, zb, zcol in zone_bands:
            band = [cam.p(za, y_min, 0.0), cam.p(zb, y_min, 0.0), cam.p(zb, y_max, 0.0), cam.p(za, y_max, 0.0)]
            parts.append(f'<polygon points="{pts_str(band)}" fill="{zcol}" opacity="0.16"/>')

    gx = math.ceil(x_min / 5.0) * 5.0
    while gx <= x_max:
        p0 = cam.p(gx, y_min, 0.0)
        p1 = cam.p(gx, y_max, 0.0)
        is_major = int(round(gx)) % 10 == 0
        col = "#CBD5E1" if is_major else "#E5EBF2"
        sw = 0.95 if is_major else 0.6
        parts.append(
            f'<line x1="{p0[0]:.2f}" y1="{p0[1]:.2f}" x2="{p1[0]:.2f}" y2="{p1[1]:.2f}" stroke="{col}" stroke-width="{sw}"/>'
        )
        gx += 5.0

    gy = math.ceil(y_min / 2.5) * 2.5
    while gy <= y_max:
        p0 = cam.p(x_min, gy, 0.0)
        p1 = cam.p(x_max, gy, 0.0)
        is_center = abs(gy) < 1e-6
        col = "#94A3B8" if is_center else "#E5EBF2"
        sw = 1.0 if is_center else 0.6
        dash = ' stroke-dasharray="5,3.5"' if is_center else ""
        parts.append(
            f'<line x1="{p0[0]:.2f}" y1="{p0[1]:.2f}" x2="{p1[0]:.2f}" y2="{p1[1]:.2f}" stroke="{col}" stroke-width="{sw}"{dash}/>'
        )
        gy += 2.5

    border = [cam.p(x_min, y_min, 0.0), cam.p(x_max, y_min, 0.0), cam.p(x_max, y_max, 0.0), cam.p(x_min, y_max, 0.0)]
    parts.append(f'<polygon points="{pts_str(border)}" fill="none" stroke="#64748B" stroke-width="1.1"/>')
    return "\n".join(parts)


def draw_x_ruler(
    cam: OrthoCamera,
    x_ticks: list[int],
    y_edge: float,
    x_end: float,
    title_x: float,
    lang: str = "uk",
) -> str:
    """Draw metric X-axis ruler running cleanly along the front (-Y) edge."""
    parts = []
    y_line = y_edge - 1.55
    ps = cam.p(0.0, y_line, 0.0)
    pe = cam.p(x_end, y_line, 0.0)
    parts.append(
        f'<line x1="{ps[0]:.2f}" y1="{ps[1]:.2f}" x2="{pe[0]:.2f}" y2="{pe[1]:.2f}" '
        f'stroke="#1E293B" stroke-width="1.6" marker-end="url(#arrowDark)"/>'
    )
    for xt in x_ticks:
        t0 = cam.p(xt, y_edge - 0.20, 0.0)
        t1 = cam.p(xt, y_line - 0.80, 0.0)
        tl = cam.p(xt, y_line - 2.75, 0.0)
        parts.append(
            f'<line x1="{t0[0]:.2f}" y1="{t0[1]:.2f}" x2="{t1[0]:.2f}" y2="{t1[1]:.2f}" stroke="#334155" stroke-width="1.35"/>'
        )
        parts.append(
            f'<text x="{tl[0]:.2f}" y="{tl[1] + 6:.2f}" text-anchor="middle" '
            f'font-size="18.5" font-weight="700" fill="#0F172A">{xt}</text>'
        )
    ang = cam.x_screen_angle_deg()
    lp = cam.p(title_x, y_line - 6.35, 0.0)
    axis_title = "Longitudinal coordinate X, m" if lang == "en" else "Поздовжня координата X, м"
    parts.append(
        f'<text x="{lp[0]:.2f}" y="{lp[1]:.2f}" text-anchor="middle" '
        f'transform="rotate({ang:.2f} {lp[0]:.2f} {lp[1]:.2f})" '
        f'font-size="19.5" font-weight="700" fill="#0F172A">{esc(axis_title)}</text>'
    )
    return "\n".join(parts)


def draw_axis_triad(cam: OrthoCamera, cx: float, cy: float, length: float = 38.0) -> str:
    """Draw a compact 3D XYZ triad matching exact orthographic camera axes."""
    axes = [
        ("X", cam.R[0], -cam.U[0], (12, 7)),
        ("Y", cam.R[1], -cam.U[1], (-17, -5)),
        ("Z", cam.R[2], -cam.U[2], (-5, -10)),
    ]
    parts = ['<g id="triad">']
    for name, dx, dy, (ox, oy) in axes:
        ex = cx + dx * length
        ey = cy + dy * length
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
            f'stroke="#0F172A" stroke-width="2.1" marker-end="url(#arrowDark)"/>'
        )
        parts.append(
            f'<text x="{ex + ox:.1f}" y="{ey + oy:.1f}" font-size="18.0" font-weight="700" font-style="italic" fill="#0F172A">{name}</text>'
        )
    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.7" fill="#0F172A"/>')
    parts.append("</g>")
    return "\n".join(parts)


def draw_callout(
    tx: float,
    ty: float,
    anchor_pt: tuple[float, float],
    title: str,
    subtitle: str = "",
    align: str = "middle",
    accent: str = "#334155",
    above: bool = True,
) -> str:
    """Draw a clean, bold publication callout label with haloed leader line and anchor dot."""
    parts = []
    if align == "middle":
        lx = tx
        ly = (ty + 27.0) if (above and subtitle) else ((ty + 8.0) if above else (ty - 20.0))
    elif align == "start":
        lx = tx - 6.0
        ly = ty + (6.0 if subtitle else -4.0)
    else:
        lx = tx + 6.0
        ly = ty + (6.0 if subtitle else -4.0)

    d = f"M {anchor_pt[0]:.1f},{anchor_pt[1]:.1f} L {lx:.1f},{ly:.1f}"
    parts.append(
        f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="4.4" stroke-linecap="round"/>'
    )
    parts.append(
        f'<path d="{d}" fill="none" stroke="{accent}" stroke-width="1.65" stroke-linecap="round"/>'
    )
    parts.append(
        f'<circle cx="{anchor_pt[0]:.1f}" cy="{anchor_pt[1]:.1f}" r="3.6" fill="{accent}" stroke="#FFFFFF" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{align}" class="lbl-title" fill="#0F172A">{esc(title)}</text>'
    )
    if subtitle:
        parts.append(
            f'<text x="{tx:.1f}" y="{ty + 21.5:.1f}" text-anchor="{align}" class="lbl-sub" fill="#1E293B">{esc(subtitle)}</text>'
        )
    return "\n".join(parts)


def draw_horizontal_legend(y: float, items: list[tuple[str, str]], font_px: float = 16.5) -> str:
    """Draw a crisp single-row legend centered at the bottom of the figure."""
    char_w = font_px * 0.505
    item_widths = [30 + len(lbl) * char_w for _, lbl in items]
    gap = 16.0
    total_w = sum(item_widths) + gap * (len(items) - 1) + 28.0
    x0 = (SVG_W - total_w) * 0.5
    box_h = 36.0

    parts = [
        f'<rect x="{x0:.1f}" y="{y:.1f}" width="{total_w:.1f}" height="{box_h:.1f}" rx="6" '
        f'fill="#FFFFFF" fill-opacity="0.98" stroke="#94A3B8" stroke-width="1.25"/>'
    ]
    cx = x0 + 14.0
    cy = y + box_h * 0.5
    for (kind, label), iw in zip(items, item_widths):
        if kind == "pillar":
            parts.append(f'<rect x="{cx:.1f}" y="{cy - 7:.1f}" width="20" height="14" rx="2" fill="url(#pillarGrad)" stroke="#1E293B" stroke-width="1.05"/>')
        elif kind == "beam":
            parts.append(f'<rect x="{cx:.1f}" y="{cy - 5.5:.1f}" width="20" height="11" rx="5.5" fill="#F59E0B" stroke="#78350F" stroke-width="1.05"/>')
        elif kind == "overpass":
            parts.append(f'<rect x="{cx:.1f}" y="{cy - 7:.1f}" width="20" height="14" rx="1.5" fill="#CBD5E1" fill-opacity="0.78" stroke="#1E293B" stroke-width="1.15" stroke-dasharray="3.5,1.8"/>')
        elif kind == "box":
            parts.append(f'<rect x="{cx:.1f}" y="{cy - 7:.1f}" width="20" height="14" rx="1" fill="#D49B54" stroke="#5C340E" stroke-width="1.1"/>')
            parts.append(f'<line x1="{cx + 2:.1f}" y1="{cy + 5:.1f}" x2="{cx + 18:.1f}" y2="{cy - 5:.1f}" stroke="#5C340E" stroke-width="1.0"/>')
        elif kind == "gate":
            parts.append(f'<rect x="{cx:.1f}" y="{cy - 7:.1f}" width="20" height="14" rx="1.5" fill="#38BDF8" stroke="#0C4A6E" stroke-width="1.05"/>')
        elif kind == "target":
            parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + 20:.1f}" y2="{cy:.1f}" stroke="#DC2626" stroke-width="2.5" stroke-dasharray="4.5,2.5"/>')
            parts.append(f'<rect x="{cx + 6.5:.1f}" y="{cy - 5:.1f}" width="7" height="10" fill="#EF4444" stroke="#7F1D1D" stroke-width="0.9"/>')
        elif kind == "agent":
            parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + 20:.1f}" y2="{cy:.1f}" stroke="#1D4ED8" stroke-width="2.6" stroke-dasharray="5,2.5"/>')
            parts.append(f'<circle cx="{cx + 10:.1f}" cy="{cy:.1f}" r="4.0" fill="#2563EB" stroke="#0F172A" stroke-width="1.0"/>')
        parts.append(
            f'<text x="{cx + 26:.1f}" y="{cy + 5.8:.1f}" font-size="{font_px:.1f}" font-weight="600" fill="#0F172A">{esc(label)}</text>'
        )
        cx += iw + gap
    return "\n".join(parts)


def svg_header(title: str) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_W}" height="{SVG_H}" viewBox="0 0 {SVG_W} {SVG_H}">
  <title>{esc(title)}</title>
  <defs>
    <linearGradient id="pillarGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#DCE4EE"/>
      <stop offset="32%" stop-color="#B8C4D4"/>
      <stop offset="72%" stop-color="#7D8FA4"/>
      <stop offset="100%" stop-color="#58697E"/>
    </linearGradient>
    <linearGradient id="amberColGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#FEF08A"/>
      <stop offset="30%" stop-color="#FBBF24"/>
      <stop offset="72%" stop-color="#D97706"/>
      <stop offset="100%" stop-color="#9A3412"/>
    </linearGradient>
    <marker id="arrowDark" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0F172A"/>
    </marker>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#1D4ED8"/>
    </marker>
    <marker id="arrowRed" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#DC2626"/>
    </marker>
    <marker id="arrowCyan" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0369A1"/>
    </marker>
  </defs>
  <style>
    text {{ font-family: "Segoe UI", "Arial", "Liberation Sans", sans-serif; }}
    .lbl-title {{ font-size: 20.0px; font-weight: 700; paint-order: stroke; stroke: #FFFFFF; stroke-width: 4.6px; stroke-linejoin: round; }}
    .lbl-sub {{ font-size: 17.2px; font-weight: 500; paint-order: stroke; stroke: #FFFFFF; stroke-width: 4.2px; stroke-linejoin: round; }}
    .inline-tag {{ font-size: 16.0px; font-weight: 700; paint-order: stroke; stroke: #FFFFFF; stroke-width: 4.2px; stroke-linejoin: round; }}
    .badge-txt {{ font-size: 22.0px; font-weight: 700; fill: #0F172A; }}
    .badge-sub {{ font-size: 15.8px; font-weight: 500; fill: #334155; }}
  </style>
  <rect width="{SVG_W}" height="{SVG_H}" fill="#FFFFFF"/>
'''


def build_uav_svg(lang: str = "uk") -> str:
    txt = {
        "uk": {
            "svg_title": "Ізометрична схема випробувальної траси БпЛА",
            "z_climb": "z = 3,0 м",
            "badge_title": "Траса БпЛА (Skydio X2)",
            "badge_sub": "Коридор y ∈ [−7; 7] м · арена 180 × 180 м",
            "uav": ("БпЛА", "z = 1,6 м"),
            "target": ("Ведуча ціль", "v = 1,15 м/с"),
            "z1": ("Зона 1: Слалом", "3 колони (h = 5 м)"),
            "z2": ("Зона 2: Балка", "x = 19 м, z = 1,6 м"),
            "arms": ("Осьові колони", "x = 26, 31 м"),
            "z4": ("Зона 4: Ворота", "x = 38 м, прохід 3,2 м"),
            "z5_beam": ("Зона 5: Балка 2", "x = 44 м, z = 1,6 м"),
            "z5_cluster": ("Кластер колон", "5 колон (50–58 м)"),
            "legend": [
                ("pillar", "Колони"),
                ("beam", "Балки"),
                ("gate", "Рухомі ворота"),
                ("target", "Ведуча ціль і y(t)"),
                ("agent", "Обліт зверху (3,0 м)"),
            ],
        },
        "en": {
            "svg_title": "Isometric diagram of the UAV test track",
            "z_climb": "z = 3.0 m",
            "badge_title": "UAV Track (Skydio X2)",
            "badge_sub": "Corridor y ∈ [−7, 7] m · arena 180 × 180 m",
            "uav": ("UAV", "z = 1.6 m"),
            "target": ("Leading target", "v = 1.15 m/s"),
            "z1": ("Zone 1: Slalom", "3 pillars (h = 5 m)"),
            "z2": ("Zone 2: Beam", "x = 19 m, z = 1.6 m"),
            "arms": ("Center pillars", "x = 26, 31 m"),
            "z4": ("Zone 4: Gate", "x = 38 m, gap 3.2 m"),
            "z5_beam": ("Zone 5: Beam 2", "x = 44 m, z = 1.6 m"),
            "z5_cluster": ("Pillar cluster", "5 pillars (50–58 m)"),
            "legend": [
                ("pillar", "Pillars"),
                ("beam", "Beams"),
                ("gate", "Sliding gate"),
                ("target", "Target & y(t)"),
                ("agent", "Climb-over (3.0 m)"),
            ],
        },
    }[lang]

    obs = parse_world_obstacles(ROOT / "world.xml")

    x_min, x_max = -2.5, 62.5
    y_min, y_max = -7.0, 7.0

    # Side-angled elevated 3/4 isometric camera: az=24 deg behind-right, el=30 deg above
    cam = OrthoCamera(az_deg=24.0, el_deg=30.0, scale=14.9, ox=126.0, oy=390.0)

    parts = [svg_header(txt["svg_title"])]

    # 1. Floor plate with subtle zone bands & 5 m metric grid
    zone_bands = [
        (6.0, 14.0, "#94A3B8"),   # Zone 1
        (17.5, 20.5, "#F59E0B"),  # Zone 2
        (24.8, 32.2, "#F59E0B"),  # Central vertical columns (arm0, arm1)
        (36.8, 39.2, "#38BDF8"),  # Zone 4
        (43.0, 59.5, "#94A3B8"),  # Zone 5
    ]
    parts.append(draw_floor_slab(cam, x_min, x_max, y_min, y_max, zone_bands=zone_bands))

    # 2. Target sinusoidal path on ground
    t_pts = []
    for i in range(130):
        xv = 6.0 + (61.5 - 6.0) * i / 129.0
        t = (xv - 6.0) / 1.15
        yv = 2.0 * math.sin(0.26 * t)
        t_pts.append(cam.p(xv, yv, 0.08))
    parts.append(
        f'<polyline points="{pts_str(t_pts)}" fill="none" stroke="#DC2626" '
        f'stroke-width="2.4" stroke-dasharray="6,3.8" opacity="0.92" marker-end="url(#arrowRed)"/>'
    )

    # 3. Depth-ordered 3D zones (BACK-TO-FRONT: largest depth +X/+Y first -> smallest -X/-Y last)
    # 3a. Zone 5: Dense cluster of 5 pillars (x = 50..58)
    z5_cyls = [c for c in obs["cylinders"] if c[0] >= 48.0]
    z5_cyls.sort(key=lambda c: cam.depth(c[0], c[1], 0.0), reverse=True)
    for cx, cy, r, h in z5_cyls:
        parts.append(draw_vertical_cylinder(cam, cx, cy, r, h))

    # 3b. Zone 5: Second low horizontal beam (x = 44, z = 1.60, r = 0.50)
    parts.append(draw_horizontal_beam(cam, 44.0, y_min, y_max, 1.60, 0.50))

    # Climb-over arc over beam 2
    arc2 = [
        cam.p(40.5 + 7.2 * (i / 29.0), 0.0, 1.60 + 1.60 * (math.sin(math.pi * i / 29.0) ** 1.35))
        for i in range(30)
    ]
    parts.append(f'<polyline points="{pts_str(arc2)}" fill="none" stroke="#FFFFFF" stroke-width="5.2" stroke-linecap="round"/>')
    parts.append(
        f'<polyline points="{pts_str(arc2)}" fill="none" stroke="#1D4ED8" stroke-width="2.7" '
        f'stroke-dasharray="5.5,3" stroke-linecap="round" marker-end="url(#arrowBlue)"/>'
    )

    # 3c. Zone 4: Sliding gate shutters (x = 38.0, gap y in [-1.6, +1.6], h = 9.0)
    parts.append(
        draw_box(
            cam,
            37.75,
            38.25,
            1.6,
            y_max,
            0.0,
            9.0,
            fill_top="#BAE6FD",
            fill_nx="#38BDF8",
            fill_ny="#0284C7",
            stroke="#0C4A6E",
            stroke_w=1.1,
            opacity=0.88,
        )
    )
    parts.append(
        draw_box(
            cam,
            37.75,
            38.25,
            y_min,
            -1.6,
            0.0,
            9.0,
            fill_top="#BAE6FD",
            fill_nx="#38BDF8",
            fill_ny="#0284C7",
            stroke="#0C4A6E",
            stroke_w=1.1,
            opacity=0.86,
        )
    )
    # Oscillation arrow drawn cleanly ON TOP of the gate gap so both arrowheads stay 100% crisp
    ga1 = cam.p(37.6, 2.2, 5.5)
    ga2 = cam.p(37.6, -2.2, 5.5)
    parts.append(f'<line x1="{ga1[0]:.1f}" y1="{ga1[1]:.1f}" x2="{ga2[0]:.1f}" y2="{ga2[1]:.1f}" stroke="#FFFFFF" stroke-width="4.8"/>')
    parts.append(
        f'<line x1="{ga1[0]:.1f}" y1="{ga1[1]:.1f}" x2="{ga2[0]:.1f}" y2="{ga2[1]:.1f}" '
        f'stroke="#0369A1" stroke-width="2.2" marker-start="url(#arrowCyan)" marker-end="url(#arrowCyan)"/>'
    )

    # 3c-2. Two central vertical amber capsule columns after beam 1 (arm0 at x=26, arm1 at x=31)
    uav_arms = sorted(obs["arms"], key=lambda a: cam.depth(a[0], a[1], 0.0), reverse=True)
    for ax, ay, ar, ah in uav_arms:
        parts.append(draw_vertical_capsule(cam, ax, ay, ar, ah))

    # 3d. Zone 2: First low horizontal beam (x = 19, z = 1.60, r = 0.50)
    parts.append(draw_horizontal_beam(cam, 19.0, y_min, y_max, 1.60, 0.50))

    # Climb-over arc over beam 1 (z = 1.6 -> 3.0 m)
    arc1 = [
        cam.p(14.8 + 8.6 * (i / 35.0), 0.0, 1.60 + 1.60 * (math.sin(math.pi * i / 35.0) ** 1.35))
        for i in range(36)
    ]
    parts.append(f'<polyline points="{pts_str(arc1)}" fill="none" stroke="#FFFFFF" stroke-width="5.2" stroke-linecap="round"/>')
    parts.append(
        f'<polyline points="{pts_str(arc1)}" fill="none" stroke="#1D4ED8" stroke-width="2.7" '
        f'stroke-dasharray="5.5,3" stroke-linecap="round" marker-end="url(#arrowBlue)"/>'
    )
    # Crisp inline altitude tag clearly separated above the first climb arc
    p_arc_lbl = cam.p(21.2, -0.6, 3.65)
    parts.append(
        f'<text x="{p_arc_lbl[0] + 10:.1f}" y="{p_arc_lbl[1] - 4:.1f}" text-anchor="middle" '
        f'class="inline-tag" fill="#1D4ED8">{esc(txt["z_climb"])}</text>'
    )

    # 3e. Zone 1: Narrow slalom (3 pillars at x = 7, 10, 13)
    z1_cyls = [c for c in obs["cylinders"] if c[0] < 16.0]
    z1_cyls.sort(key=lambda c: cam.depth(c[0], c[1], 0.0), reverse=True)
    for cx, cy, r, h in z1_cyls:
        parts.append(draw_vertical_cylinder(cam, cx, cy, r, h))

    # 3f. Target at (6, 0) and UAV at Start (0, 0, 1.6)
    parts.append(draw_target_rover(cam, 6.0, 0.0, icon_scale=2.1))
    parts.append(draw_uav_drone(cam, 0.0, 0.0, 1.6, icon_scale=2.45))

    # 4. Metric X-axis ruler along front (-Y) edge
    parts.append(draw_x_ruler(cam, [0, 10, 20, 30, 40, 50, 60], y_min, 63.0, title_x=44.5, lang=lang))

    # 5. Clean compact badge (top-left)
    parts.append(
        "<g>"
        f'<text x="20" y="34" class="badge-txt">{esc(txt["badge_title"])}</text>'
        f'<text x="20" y="55" class="badge-sub">{esc(txt["badge_sub"])}</text>'
        "</g>"
    )

    # 6. Bold Zone Callouts — every anchor dot verified directly on real geometry!
    parts.append(
        draw_callout(
            78,
            234,
            cam.p(0.0, 0.0, 1.9),
            txt["uav"][0],
            txt["uav"][1],
            align="middle",
            accent="#1D4ED8",
            above=True,
        )
    )
    parts.append(
        draw_callout(
            236,
            522,
            cam.p(6.0, 0.0, 0.25),
            txt["target"][0],
            txt["target"][1],
            align="middle",
            accent="#DC2626",
            above=False,
        )
    )

    # Zone 1: Slalom — anchored squarely onto real pillar top (13.0, 1.8, 5.0)
    parts.append(
        draw_callout(
            232,
            138,
            cam.p(13.0, 1.8, 5.0),
            txt["z1"][0],
            txt["z1"][1],
            align="middle",
            accent="#475569",
            above=True,
        )
    )

    # Zone 2: Low beam 1 — anchored directly onto upper amber beam at (19.0, 4.7, 2.1)
    parts.append(
        draw_callout(
            396,
            82,
            cam.p(19.0, 4.7, 2.1),
            txt["z2"][0],
            txt["z2"][1],
            align="middle",
            accent="#B45309",
            above=True,
        )
    )

    # Central columns after beam 1 (arm0 at x=26, arm1 at x=31) — dual-prong leader to both tops
    arm_p0 = cam.p(26.0, 0.0, 4.52)
    arm_p1 = cam.p(31.0, 0.0, 4.52)
    arm_tx, arm_ty = 508.0, 146.0
    arm_ly = arm_ty + 27.0
    for ap in (arm_p0, arm_p1):
        d = f"M {ap[0]:.1f},{ap[1]:.1f} L {arm_tx:.1f},{arm_ly:.1f}"
        parts.append(f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="4.4" stroke-linecap="round"/>')
        parts.append(f'<path d="{d}" fill="none" stroke="#B45309" stroke-width="1.65" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{ap[0]:.1f}" cy="{ap[1]:.1f}" r="3.5" fill="#B45309" stroke="#FFFFFF" stroke-width="1.25"/>')
    parts.append(f'<text x="{arm_tx:.1f}" y="{arm_ty:.1f}" text-anchor="middle" class="lbl-title" fill="#0F172A">{esc(txt["arms"][0])}</text>')
    parts.append(f'<text x="{arm_tx:.1f}" y="{arm_ty + 21.5:.1f}" text-anchor="middle" class="lbl-sub" fill="#1E293B">{esc(txt["arms"][1])}</text>')

    # Zone 4: Sliding gate — anchored onto real gate top (38.0, 2.5, 9.0)
    parts.append(
        draw_callout(
            638,
            34,
            cam.p(38.0, 2.5, 9.0),
            txt["z4"][0],
            txt["z4"][1],
            align="middle",
            accent="#0369A1",
            above=True,
        )
    )

    # Zone 5: Second beam — anchored directly onto beam 2 at (44.0, 4.0, 2.1)
    parts.append(
        draw_callout(
            816,
            42,
            cam.p(44.0, 4.0, 2.1),
            txt["z5_beam"][0],
            txt["z5_beam"][1],
            align="middle",
            accent="#B45309",
            above=True,
        )
    )

    # Zone 5: Dense cluster — anchored cleanly onto real pillar top (58.0, 2.0, 5.0)
    parts.append(
        draw_callout(
            986,
            82,
            cam.p(58.0, 2.0, 5.0),
            txt["z5_cluster"][0],
            txt["z5_cluster"][1],
            align="middle",
            accent="#475569",
            above=True,
        )
    )

    # 7. Compact bottom legend bar + XYZ triad
    parts.append(draw_horizontal_legend(552.0, txt["legend"], font_px=16.8))
    parts.append(draw_axis_triad(cam, 58.0, 514.0, length=38.0))

    parts.append("</svg>")
    return "\n".join(parts)


def build_ugv_svg(lang: str = "uk") -> str:
    txt = {
        "uk": {
            "svg_title": "Ізометрична схема випробувальної траси НРК",
            "badge_title": "Траса НРК (4-колісна платформа)",
            "badge_sub": "Коридор y ∈ [−9; 9] м · арена 180 × 180 м",
            "ugv": ("НРК", "h = 0,35 м"),
            "target": ("Ведуча ціль", "v = 0,85 м/с"),
            "z1": ("Зона 1: Слалом", "4 ряди, 7–20,5 м (44 кол.)"),
            "z2": ("Зона 2: Естакада", "x = 28,5 м, просвіт 1,25 м"),
            "z3": ("Зона 3: Піддатливі куби", "x = 28 м, 1×1×1 м, m = 1 г (таран)"),
            "z4": ("Зона 4: Ворота", "x = 38 м, прохід 3,2 м"),
            "z5": ("Зона 5: Кластер", "48,5–65 м (45 колон)"),
            "legend": [
                ("pillar", "Колони"),
                ("overpass", "Естакада"),
                ("box", "Піддатливі куби"),
                ("gate", "Ворота"),
                ("target", "Ціль y(t)"),
                ("agent", "Проїзд / таран"),
            ],
        },
        "en": {
            "svg_title": "Isometric diagram of the GRS test track",
            "badge_title": "GRS Track (4-wheel platform)",
            "badge_sub": "Corridor y ∈ [−9, 9] m · arena 180 × 180 m",
            "ugv": ("GRS", "h = 0.35 m"),
            "target": ("Leading target", "v = 0.85 m/s"),
            "z1": ("Zone 1: Slalom", "4 rows, 7–20.5 m (44 pil.)"),
            "z2": ("Zone 2: Overpass", "x = 28.5 m, clearance 1.25 m"),
            "z3": ("Zone 3: Compliant cubes", "x = 28 m, 1×1×1 m, m = 1 g (ram)"),
            "z4": ("Zone 4: Gate", "x = 38 m, gap 3.2 m"),
            "z5": ("Zone 5: Cluster", "48.5–65 m (45 pillars)"),
            "legend": [
                ("pillar", "Pillars"),
                ("overpass", "Overpass"),
                ("box", "Compliant cubes"),
                ("gate", "Gate"),
                ("target", "Target y(t)"),
                ("agent", "Pass / ram"),
            ],
        },
    }[lang]

    obs = parse_world_obstacles(ROOT / "rover_world.xml")

    x_min, x_max = -2.5, 67.5
    y_min, y_max = -9.0, 9.0

    cam = OrthoCamera(az_deg=24.0, el_deg=30.0, scale=13.5, ox=124.0, oy=392.0)

    parts = [svg_header(txt["svg_title"])]

    # 1. Floor plate with subtle zone highlight bands & 5 m grid
    zone_bands = [
        (6.0, 21.5, "#94A3B8"),   # Zone 1
        (25.5, 31.5, "#D97706"),  # Zones 2 + 3
        (36.8, 39.2, "#38BDF8"),  # Zone 4
        (48.0, 66.0, "#94A3B8"),  # Zone 5
    ]
    parts.append(draw_floor_slab(cam, x_min, x_max, y_min, y_max, zone_bands=zone_bands))

    # 2. Target sinusoidal path on ground
    t_pts = []
    for i in range(140):
        xv = 6.0 + (66.5 - 6.0) * i / 139.0
        t = (xv - 6.0) / 0.85
        yv = 2.0 * math.sin(0.26 * t)
        t_pts.append(cam.p(xv, yv, 0.08))
    parts.append(
        f'<polyline points="{pts_str(t_pts)}" fill="none" stroke="#DC2626" '
        f'stroke-width="2.4" stroke-dasharray="6,3.8" opacity="0.92" marker-end="url(#arrowRed)"/>'
    )

    # 3. Depth-ordered 3D zones (BACK-TO-FRONT)
    # 3a. Zone 5: Dense irregular cluster of pillars (x = 48.5..65.0)
    z5_cyls = [c for c in obs["cylinders"] if c[0] >= 46.0 and (y_min + 0.5) <= c[1] <= (y_max - 0.5)]
    z5_cyls.sort(key=lambda c: cam.depth(c[0], c[1], 0.0), reverse=True)
    for cx, cy, r, h in z5_cyls:
        parts.append(draw_vertical_cylinder(cam, cx, cy, r, h))

    # 3b. Zone 4: Sliding gate shutters (x = 38.0, gap y in [-1.6, +1.6], h = 9.0)
    parts.append(
        draw_box(
            cam,
            37.75,
            38.25,
            1.6,
            y_max,
            0.0,
            9.0,
            fill_top="#BAE6FD",
            fill_nx="#38BDF8",
            fill_ny="#0284C7",
            stroke="#0C4A6E",
            stroke_w=1.1,
            opacity=0.88,
        )
    )
    parts.append(
        draw_box(
            cam,
            37.75,
            38.25,
            y_min,
            -1.6,
            0.0,
            9.0,
            fill_top="#BAE6FD",
            fill_nx="#38BDF8",
            fill_ny="#0284C7",
            stroke="#0C4A6E",
            stroke_w=1.1,
            opacity=0.86,
        )
    )
    ga1 = cam.p(37.6, 2.2, 5.5)
    ga2 = cam.p(37.6, -2.2, 5.5)
    parts.append(f'<line x1="{ga1[0]:.1f}" y1="{ga1[1]:.1f}" x2="{ga2[0]:.1f}" y2="{ga2[1]:.1f}" stroke="#FFFFFF" stroke-width="4.8"/>')
    parts.append(
        f'<line x1="{ga1[0]:.1f}" y1="{ga1[1]:.1f}" x2="{ga2[0]:.1f}" y2="{ga2[1]:.1f}" '
        f'stroke="#0369A1" stroke-width="2.2" marker-start="url(#arrowCyan)" marker-end="url(#arrowCyan)"/>'
    )

    # 3c. Zone 2 (Overpass) & Zone 3 (Cardboard wall at x = 28.0 directly beneath!)
    under_items = []
    for px, py, pz, sx, sy, sz in obs["overpass_sups"]:
        if (y_min - 0.4) <= py <= (y_max + 0.4):
            under_items.append(("pier", py, (px, py, pz, sx, sy, sz)))
    for bx, by, bz, sx, sy, sz in obs["boxes"]:
        if (y_min + 0.5) <= by <= (y_max - 0.5):
            if abs(abs(by) - 5.0) < 0.7:
                continue
            under_items.append(("box", by, (bx, by, bz, sx, sy, sz)))
    under_items.sort(key=lambda it: it[1], reverse=True)

    for kind, _y, data in under_items:
        if kind == "pier":
            px, py, pz, sx, sy, sz = data
            parts.append(
                draw_box(
                    cam,
                    px - sx,
                    px + sx,
                    py - sy,
                    py + sy,
                    0.0,
                    1.25,
                    fill_top="#94A3B8",
                    fill_nx="#64748B",
                    fill_ny="#475569",
                    stroke="#1E293B",
                    stroke_w=0.95,
                )
            )
        else:
            bx, by, bz, sx, sy, sz = data
            parts.append(draw_cardboard_box(cam, bx, by, sx, sy, sz))

    # Breakthrough blue arrow passing directly under overpass & through the cardboard wall
    ba0 = cam.p(22.5, 0.0, 0.48)
    ba1 = cam.p(33.5, 0.0, 0.48)
    parts.append(f'<line x1="{ba0[0]:.1f}" y1="{ba0[1]:.1f}" x2="{ba1[0]:.1f}" y2="{ba1[1]:.1f}" stroke="#FFFFFF" stroke-width="5.2"/>')
    parts.append(
        f'<line x1="{ba0[0]:.1f}" y1="{ba0[1]:.1f}" x2="{ba1[0]:.1f}" y2="{ba1[1]:.1f}" '
        f'stroke="#1D4ED8" stroke-width="2.7" stroke-dasharray="5.5,2.8" marker-end="url(#arrowBlue)"/>'
    )

    # Semi-transparent architectural overpass top deck (z = 1.25..1.75) so cardboard boxes remain 100% clear
    deck_ribs = []
    for yr in (-7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5):
        r0 = cam.p(25.5, yr, 1.75)
        r1 = cam.p(31.5, yr, 1.75)
        deck_ribs.append(
            f'<line x1="{r0[0]:.1f}" y1="{r0[1]:.1f}" x2="{r1[0]:.1f}" y2="{r1[1]:.1f}" '
            f'stroke="#64748B" stroke-width="0.7" stroke-dasharray="3,2.5" opacity="0.70"/>'
        )
    parts.append(
        draw_box(
            cam,
            25.5,
            31.5,
            y_min,
            y_max,
            1.25,
            1.75,
            fill_top="#E2E8F0",
            fill_nx="#94A3B8",
            fill_ny="#64748B",
            stroke="#1E293B",
            stroke_w=1.2,
            opacity=0.58,
            extra_faces="\n".join(deck_ribs),
        )
    )
    ov_top = [
        cam.p(25.5, y_min, 1.75),
        cam.p(31.5, y_min, 1.75),
        cam.p(31.5, y_max, 1.75),
        cam.p(25.5, y_max, 1.75),
    ]
    parts.append(
        f'<polygon points="{pts_str(ov_top)}" fill="none" stroke="#1E293B" stroke-width="1.3" stroke-dasharray="5.5,2.8"/>'
    )

    # 3d. Zone 1: Extended 4-row wide slalom (x = 7.0, 11.5, 16.0, 20.5)
    z1_cyls = [c for c in obs["cylinders"] if c[0] < 24.0 and (y_min + 0.4) <= c[1] <= (y_max - 0.4)]
    z1_cyls.sort(key=lambda c: cam.depth(c[0], c[1], 0.0), reverse=True)
    for cx, cy, r, h in z1_cyls:
        parts.append(draw_vertical_cylinder(cam, cx, cy, r, h))

    # 3e. Target at (6, 0) and UGV at Start (0, 0)
    parts.append(draw_target_rover(cam, 6.0, 0.0, icon_scale=2.05))
    parts.append(draw_ugv_rover(cam, 0.0, 0.0, icon_scale=2.35))

    # 4. Metric X-axis ruler — axis title placed cleanly at x = 47 m (completely clear of Zone 3 callout!)
    parts.append(draw_x_ruler(cam, [0, 10, 20, 30, 40, 50, 60], y_min, 67.5, title_x=47.5, lang=lang))

    # 5. Clean compact badge (top-left)
    parts.append(
        "<g>"
        f'<text x="20" y="34" class="badge-txt">{esc(txt["badge_title"])}</text>'
        f'<text x="20" y="55" class="badge-sub">{esc(txt["badge_sub"])}</text>'
        "</g>"
    )

    # 6. Bold Zone Callouts — every anchor verified on real drawn geometry!
    parts.append(
        draw_callout(
            70,
            246,
            cam.p(0.0, 0.0, 0.55),
            txt["ugv"][0],
            txt["ugv"][1],
            align="middle",
            accent="#1D4ED8",
            above=True,
        )
    )
    parts.append(
        draw_callout(
            218,
            516,
            cam.p(6.0, 0.0, 0.25),
            txt["target"][0],
            txt["target"][1],
            align="middle",
            accent="#DC2626",
            above=False,
        )
    )

    # Zone 1: 4-row slalom — anchored squarely onto real pillar top (16.0, 5.0, 5.0)
    parts.append(
        draw_callout(
            222,
            116,
            cam.p(16.0, 5.0, 5.0),
            txt["z1"][0],
            txt["z1"][1],
            align="middle",
            accent="#475569",
            above=True,
        )
    )

    # Zone 2: Overpass — anchored onto crisp front-top deck edge (25.5, 6.2, 1.75)
    parts.append(
        draw_callout(
            428,
            82,
            cam.p(25.5, 6.2, 1.75),
            txt["z2"][0],
            txt["z2"][1],
            align="middle",
            accent="#334155",
            above=True,
        )
    )

    # Zone 3: Yieldable cardboard cubes — positioned in clean lower gap between ticks 20 and 30!
    parts.append(
        draw_callout(
            462,
            514,
            cam.p(28.0, -3.3, 0.45),
            txt["z3"][0],
            txt["z3"][1],
            align="middle",
            accent="#9E692B",
            above=False,
        )
    )

    # Zone 4: Sliding gate — anchored onto real gate top (38.0, 3.0, 9.0)
    parts.append(
        draw_callout(
            658,
            34,
            cam.p(38.0, 3.0, 9.0),
            txt["z4"][0],
            txt["z4"][1],
            align="middle",
            accent="#0369A1",
            above=True,
        )
    )

    # Zone 5: Dense cluster — anchored squarely onto real drawn pillar top (62.4, 8.3, 5.0)!
    assert any(abs(c[0] - 62.4) < 0.05 and abs(c[1] - 8.3) < 0.05 for c in z5_cyls)
    parts.append(
        draw_callout(
            936,
            40,
            cam.p(62.4, 8.3, 5.0),
            txt["z5"][0],
            txt["z5"][1],
            align="middle",
            accent="#475569",
            above=True,
        )
    )

    # 7. Compact bottom legend bar + XYZ triad
    parts.append(draw_horizontal_legend(552.0, txt["legend"], font_px=16.4))
    parts.append(draw_axis_triad(cam, 58.0, 514.0, length=38.0))

    parts.append("</svg>")
    return "\n".join(parts)


def find_browser() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError("Chrome or Edge executable not found for headless SVG rasterization.")


def inject_png_dpi(png_path: Path, dpi: int) -> None:
    """Write or replace the PNG pHYs chunk with exact pixels-per-meter for ``dpi``."""
    ppm = int(round(dpi / 0.0254))
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature"

    phys_payload = struct.pack(">IIB", ppm, ppm, 1)
    phys_crc = zlib.crc32(b"pHYs" + phys_payload) & 0xFFFFFFFF
    phys_chunk = struct.pack(">I", len(phys_payload)) + b"pHYs" + phys_payload + struct.pack(">I", phys_crc)

    out = bytearray(data[:8])
    pos = 8
    inserted = False
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        chunk = data[pos:chunk_end]
        pos = chunk_end

        if ctype == b"pHYs":
            continue
        out.extend(chunk)
        if ctype == b"IHDR" and not inserted:
            out.extend(phys_chunk)
            inserted = True

    png_path.write_bytes(bytes(out))


def read_png_info(png_path: Path) -> dict:
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    info = {}
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", payload[:10])
            info.update({"width": w, "height": h, "bit_depth": bd, "color_type": ct})
        elif ctype == b"pHYs":
            xppm, yppm, unit = struct.unpack(">IIB", payload)
            if unit == 1:
                info["dpi_x"] = round(xppm * 0.0254, 1)
                info["dpi_y"] = round(yppm * 0.0254, 1)
                info["print_mm"] = (round(w / info["dpi_x"] * 25.4, 1), round(h / info["dpi_y"] * 25.4, 1))
    return info


def render_svg_to_png(svg_content: str, out_svg: Path, out_png: Path) -> dict:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out_svg.write_text(svg_content, encoding="utf-8")

    html_path = TMP_DIR / f"{out_png.stem}.html"
    html_content = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;background:#ffffff;overflow:hidden;}"
        "svg{display:block;}</style></head><body>"
        f"{svg_content}</body></html>"
    )
    html_path.write_text(html_content, encoding="utf-8")

    browser = find_browser()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--screenshot={out_png.resolve()}",
        f"--window-size={SVG_W},{SVG_H}",
        f"--force-device-scale-factor={SCALE_FACTOR}",
        "--hide-scrollbars",
        "--virtual-time-budget=2000",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Browser render failed ({res.returncode}): {res.stderr}")

    inject_png_dpi(out_png, TARGET_DPI)
    return read_png_info(out_png)


def main() -> None:
    for lang, suffix in (("uk", ""), ("en", "_en")):
        uav_info = render_svg_to_png(
            build_uav_svg(lang=lang),
            OUT_DIR / f"track_uav_isometric{suffix}.svg",
            OUT_DIR / f"track_uav_isometric{suffix}.png",
        )
        ugv_info = render_svg_to_png(
            build_ugv_svg(lang=lang),
            OUT_DIR / f"track_ugv_isometric{suffix}.svg",
            OUT_DIR / f"track_ugv_isometric{suffix}.png",
        )
        print(f"UAV ({lang}):", uav_info)
        print(f"UGV ({lang}):", ugv_info)


if __name__ == "__main__":
    main()
