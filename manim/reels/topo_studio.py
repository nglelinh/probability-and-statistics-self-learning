"""Luminous 3D-neon visual effects library for Topology reels (inspired by @themathsframe).

Features:
- Deep space background (#050508) with subtle starfield
- Gradient serif typography (Noto Serif) with soft glow
- Translucent dark-teal projection frame with color-coded neon borders
- True 3D->2D depth-sorted glowing tube (over/under occlusion + neon bloom)
- Synchronized bottom parametric waveforms with shaded zero-axis fills & live tracer dots
"""
import math
import numpy as np
from manim import *

config.pixel_width = 1080
config.pixel_height = 1920
config.frame_width = 9
config.frame_height = 16
config.background_color = "#050508"

SERIF = "Noto Serif"
SANS = "DejaVu Sans"

CYAN = "#38d9f5"
TEAL = "#2dd4bf"
LAVENDER = "#a78bfa"
PINK = "#f472b6"
GOLD = "#fcd34d"
CORAL = "#fb7185"
MINT = "#86efac"
SKY = "#7dd3fc"
BG_DARK = "#050508"
STAGE_FILL = "#071f24"
GRID_COL = "#13434a"


def make_starfield(n=85, seed=2026):
    rng = np.random.default_rng(seed)
    g = VGroup()
    for _ in range(n):
        x = rng.uniform(-4.35, 4.35)
        y = rng.uniform(-7.6, 7.6)
        r = rng.uniform(0.010, 0.026)
        op = rng.uniform(0.15, 0.55)
        g.add(Dot([x, y, 0], radius=r, color=WHITE).set_opacity(op))
    return g


def gradient_serif(text, size=54, colors=(CYAN, LAVENDER, PINK), y=5.65, w=8.1, glow=True):
    """Gradient serif title with optional soft bloom behind it."""
    t = Text(text, font=SERIF, font_size=size)
    if t.width > w:
        t.scale_to_fit_width(w)
    t.set_color_by_gradient(*colors).move_to([0, y, 0])
    if not glow:
        return t
    halo = t.copy().set_stroke(colors[0], width=6, opacity=0.18).set_fill(opacity=0.0)
    return VGroup(halo, t)


def view_caption(text, color=TEAL, size=31, y=4.15, w=8.0):
    t = Text(text, font=SERIF, font_size=size, color=color)
    if t.width > w:
        t.scale_to_fit_width(w)
    return t.move_to([0, y, 0])


def make_projection_stage(size=4.9, center_y=0.35, grid_n=6, active_edges=("top", "left")):
    """Dark-teal translucent grid square with color-coded glowing neon edges."""
    half = size / 2.0
    bg = Square(side_length=size, fill_color=STAGE_FILL, fill_opacity=0.92, stroke_width=0).move_to([0, center_y, 0])
    grid = VGroup()
    for i in range(1, grid_n):
        off = -half + i * (size / grid_n)
        grid.add(Line([off, center_y - half, 0], [off, center_y + half, 0], color=GRID_COL, stroke_width=1.2))
        grid.add(Line([-half, center_y + off, 0], [half, center_y + off, 0], color=GRID_COL, stroke_width=1.2))

    tl = np.array([-half, center_y + half, 0])
    tr = np.array([half, center_y + half, 0])
    bl = np.array([-half, center_y - half, 0])
    br = np.array([half, center_y - half, 0])

    e_top = Line(tl, tr, color=GOLD, stroke_width=3.2)
    e_bot = Line(bl, br, color=TEAL, stroke_width=3.2)
    e_left = Line(bl, tl, color=CORAL, stroke_width=3.2)
    e_right = Line(br, tr, color=TEAL, stroke_width=3.2)

    # Subtle glowing white highlight bars on active projection edges (like @themathsframe!)
    hi = VGroup()
    if "top" in active_edges:
        hi.add(Line(tl + RIGHT * 0.45, tr + LEFT * 0.45, color=WHITE, stroke_width=5.5, stroke_opacity=0.65))
    if "left" in active_edges:
        hi.add(Line(bl + UP * 0.45, tl + DOWN * 0.45, color=WHITE, stroke_width=5.5, stroke_opacity=0.65))
    if "bottom" in active_edges:
        hi.add(Line(bl + RIGHT * 0.45, br + LEFT * 0.45, color=WHITE, stroke_width=5.5, stroke_opacity=0.65))
    if "right" in active_edges:
        hi.add(Line(br + UP * 0.45, tr + DOWN * 0.45, color=WHITE, stroke_width=5.5, stroke_opacity=0.65))

    return VGroup(bg, grid, e_top, e_bot, e_left, e_right, hi)


def rot_matrix(elev, azim):
    """3D rotation matrix: azim around Z, then elev tilt around X."""
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]])
    return rx @ rz


def depth_sorted_glow_tube(pts_3d, R, center_y=0.35, scale=0.62, closed=True,
                           core_color="#f1f5f9", glow_color=CYAN, core_w=13.0):
    """Project 3D curve with true depth-sorted segments so over-strands cleanly occlude under-strands!"""
    rot = pts_3d @ R.T  # (N, 3): x, y on screen, z is depth (larger z = closer to viewer)
    n = len(rot)
    n_seg = n if closed else n - 1
    segs = []
    for i in range(n_seg):
        j = (i + 1) % n
        p0 = np.array([rot[i, 0] * scale, center_y + rot[i, 1] * scale, 0.0])
        p1 = np.array([rot[j, 0] * scale, center_y + rot[j, 1] * scale, 0.0])
        z_mid = 0.5 * (rot[i, 2] + rot[j, 2])
        segs.append((z_mid, p0, p1))
    segs.sort(key=lambda s: s[0])

    # Layer 1: wide soft outer glow (drawn once behind everything)
    g = VGroup()
    # Build depth-sorted overlapping tube strokes: dark occlusion edge + bright core!
    # Adding tiny overlap avoids cracks between consecutive segments.
    for z_mid, p0, p1 in segs:
        d = p1 - p0
        norm = np.linalg.norm(d)
        if norm < 1e-5:
            continue
        ext = d / norm * 0.018
        a, b = p0 - ext, p1 + ext
        # Outer bloom
        g.add(Line(a, b, color=glow_color, stroke_width=core_w + 14, stroke_opacity=0.09))
        # Dark rim for clean over/under crossing gap!
        g.add(Line(a, b, color="#061215", stroke_width=core_w + 5.0, stroke_opacity=1.0))
        # Shaded core (slightly brighter when closer in z!)
        bright = max(0.70, min(1.0, 0.85 + 0.08 * z_mid))
        g.add(Line(a, b, color=core_color, stroke_width=core_w, stroke_opacity=bright))
        # Specular highlight strip down the center
        g.add(Line(a, b, color=WHITE, stroke_width=core_w * 0.35, stroke_opacity=0.65))
    return g


def make_waveform_trio(funcs, formulas, colors, t_end=2 * math.pi, phase=1.0, y_base=-4.65):
    """3 compact synchronized parametric waveforms with shaded zero-axis fills and live glowing dots."""
    g = VGroup()
    xs_pos = [-2.68, 0.0, 2.68]
    w_box = 2.28
    h_amp = 0.42
    n_pts = 90
    ts = np.linspace(0.0, t_end, n_pts)
    cur_idx = max(1, min(n_pts - 1, int(round(phase * (n_pts - 1)))))

    for fn, form, col, cx in zip(funcs, formulas, colors, xs_pos):
        vals = np.array([fn(t) for t in ts])
        vmax = max(1e-6, float(np.max(np.abs(vals))))
        vals_n = vals / vmax * h_amp

        # Formula label above wave
        lbl = Text(form, font=SERIF, font_size=21, color=col)
        if lbl.width > w_box + 0.22:
            lbl.scale_to_fit_width(w_box + 0.22)
        lbl.move_to([cx, y_base + 0.72, 0])
        g.add(lbl)

        # Subtle zero line
        x0, x1 = cx - w_box / 2.0, cx + w_box / 2.0
        g.add(Line([x0, y_base, 0], [x1, y_base, 0], color=WHITE, stroke_width=1.0, stroke_opacity=0.20))

        # Curve points up to cur_idx
        sub_ts = np.linspace(x0, x1, n_pts)[:cur_idx + 1]
        sub_ys = y_base + vals_n[:cur_idx + 1]
        pts = [np.array([px, py, 0.0]) for px, py in zip(sub_ts, sub_ys)]

        # Shaded fill to zero line
        poly_pts = [np.array([sub_ts[0], y_base, 0.0])] + pts + [np.array([sub_ts[-1], y_base, 0.0])]
        g.add(Polygon(*poly_pts, fill_color=WHITE, fill_opacity=0.14, stroke_width=0))

        # Bright white wave curve
        wave = VMobject(color=WHITE, stroke_width=3.2).set_points_smoothly(pts)
        g.add(wave)

        # Live glowing tracer dot at tip
        tip = pts[-1]
        g.add(Dot(tip, radius=0.10, color=col).set_opacity(0.35))
        g.add(Dot(tip, radius=0.055, color=WHITE))

    return g
