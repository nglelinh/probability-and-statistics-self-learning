"""Reel 01-02: Liên tục vs Liên tục đều vs Lipschitz."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Verify: for f(x)=x^2, eps=0.6 at x0, delta = sqrt(x0^2 + eps) - x0 shrinks as x0 grows
eps_val = 0.6
d_at_1 = math.sqrt(1.0**2 + eps_val) - 1.0
d_at_3 = math.sqrt(3.0**2 + eps_val) - 3.0
assert d_at_3 < d_at_1 / 2.0

class ContinuityLipschitz(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=102))

        badge = view_caption("CHƯƠNG 1 · NỀN TẢNG GIẢI TÍCH", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Liên tục, Liên tục đều\n& Lipschitz", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Vì sao f(x) = x² KHÔNG liên tục đều?", color=CORAL, size=27, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.8)

        stage = make_projection_stage(size=5.4, center_y=0.1, grid_n=6, active_edges=("bottom", "left"))
        # x in [0, 3.6], y in [0, 13.5]
        x0_s, x1_s = -2.4, 2.4
        y0_s, y1_s = -2.3, 2.5

        def pt(x, y):
            px = x0_s + (x / 3.6) * (x1_s - x0_s)
            py = y0_s + (y / 13.5) * (y1_s - y0_s)
            return np.array([px, py, 0.0])

        xs = np.linspace(0.0, 3.55, 80)
        curve_pts = [pt(x, x * x) for x in xs]
        parabola = VGroup(
            VMobject(color=CORAL, stroke_width=8, stroke_opacity=0.22).set_points_smoothly(curve_pts),
            VMobject(color=CORAL, stroke_width=4).set_points_smoothly(curve_pts),
        )
        lbl_f = Text("f(x) = x²  (ε = 0.6 cố định)", font=SANS, font_size=24, color=CORAL).move_to([-0.3, 2.15, 0])

        x_trk = ValueTracker(0.6)

        def get_eps_delta():
            xc = x_trk.get_value()
            yc = xc * xc
            # delta so that |(xc+d)^2 - xc^2| <= eps
            d = math.sqrt(xc * xc + eps_val) - xc
            g = VGroup()
            # horizontal eps band
            y_lo = max(0.0, yc - eps_val)
            y_hi = min(13.5, yc + eps_val)
            p_bl = pt(0.0, y_lo)
            p_tr = pt(3.6, y_hi)
            band_y = Rectangle(
                width=p_tr[0] - p_bl[0], height=max(0.04, p_tr[1] - p_bl[1]),
                fill_color=GOLD, fill_opacity=0.16, stroke_color=GOLD, stroke_width=1.5
            ).move_to([(p_bl[0] + p_tr[0]) / 2, (p_bl[1] + p_tr[1]) / 2, 0])
            # vertical delta band
            p_xl = pt(max(0.0, xc - d), 0.0)
            p_xr = pt(min(3.6, xc + d), 13.5)
            band_x = Rectangle(
                width=max(0.04, p_xr[0] - p_xl[0]), height=p_xr[1] - p_xl[1],
                fill_color=CYAN, fill_opacity=0.22, stroke_color=CYAN, stroke_width=1.8
            ).move_to([(p_xl[0] + p_xr[0]) / 2, (p_xl[1] + p_xr[1]) / 2, 0])
            dot = Dot(pt(xc, yc), radius=0.09, color=WHITE)
            halo = Dot(pt(xc, yc), radius=0.17, color=CORAL).set_opacity(0.35)
            g.add(band_y, band_x, halo, dot)
            return g

        def get_info():
            xc = x_trk.get_value()
            d = math.sqrt(xc * xc + eps_val) - xc
            t = Text(f"x₀ = {xc:.2f}  →  δ tối đa = {d:.3f}  (bị ép nhỏ dần!)", font=SANS, font_size=26, color=CYAN)
            if t.width > 7.9:
                t.scale_to_fit_width(7.9)
            return t.move_to([0, -3.45, 0])

        bands = always_redraw(get_eps_delta)
        info = always_redraw(get_info)

        self.play(FadeIn(stage), Create(parabola), FadeIn(lbl_f), run_time=0.9)
        self.add(bands, info)
        self.play(x_trk.animate.set_value(3.35), run_time=7.0, rate_func=linear)
        self.wait(0.8)

        # Part 2: Contrast with Lipschitz f(x) = sin(x) (L = 1, delta = eps everywhere!)
        self.play(FadeOut(parabola), FadeOut(lbl_f), FadeOut(bands), FadeOut(info), FadeOut(sub), run_time=0.5)
        sub2 = view_caption("Ngược lại: f(x) = sin(x) là Lipschitz (L = 1)", color=MINT, size=27, y=3.95)
        self.play(FadeIn(sub2), run_time=0.5)

        def pt2(x, y):
            px = x0_s + (x / 6.28) * (x1_s - x0_s)
            py = 0.1 + y * 1.55
            return np.array([px, py, 0.0])

        xs2 = np.linspace(0.0, 6.28, 100)
        sin_pts = [pt2(x, math.sin(x)) for x in xs2]
        sin_curve = VGroup(
            VMobject(color=MINT, stroke_width=8, stroke_opacity=0.22).set_points_smoothly(sin_pts),
            VMobject(color=MINT, stroke_width=4).set_points_smoothly(sin_pts),
        )
        x2_trk = ValueTracker(0.7)
        eps2 = 0.45

        def get_lip():
            xc = x2_trk.get_value()
            yc = math.sin(xc)
            d = eps2  # constant delta works everywhere!
            p_bl = pt2(0.0, yc - eps2)
            p_tr = pt2(6.28, yc + eps2)
            by = Rectangle(width=p_tr[0]-p_bl[0], height=p_tr[1]-p_bl[1],
                           fill_color=GOLD, fill_opacity=0.14, stroke_color=GOLD, stroke_width=1.5).move_to([(p_bl[0]+p_tr[0])/2, (p_bl[1]+p_tr[1])/2, 0])
            p_xl = pt2(max(0.0, xc - d), -1.45)
            p_xr = pt2(min(6.28, xc + d), 1.45)
            bx = Rectangle(width=p_xr[0]-p_xl[0], height=p_xr[1]-p_xl[1],
                           fill_color=MINT, fill_opacity=0.20, stroke_color=MINT, stroke_width=1.8).move_to([(p_xl[0]+p_xr[0])/2, (p_xl[1]+p_xr[1])/2, 0])
            return VGroup(by, bx, Dot(pt2(xc, yc), radius=0.09, color=WHITE))

        def get_info2():
            xc = x2_trk.get_value()
            t = Text(f"x₀ = {xc:.2f}  →  δ = ε = 0.45 KHÔNG ĐỔI mọi nơi!", font=SANS, font_size=26, color=MINT)
            if t.width > 7.9:
                t.scale_to_fit_width(7.9)
            return t.move_to([0, -3.45, 0])

        lip_vis = always_redraw(get_lip)
        info2 = always_redraw(get_info2)
        self.play(Create(sin_curve), run_time=0.8)
        self.add(lip_vis, info2)
        self.play(x2_trk.animate.set_value(5.6), run_time=6.5, rate_func=linear)

        # Closing hierarchy box
        box = RoundedRectangle(width=7.9, height=1.75, corner_radius=0.25, color=LAVENDER, fill_color="#0e1222", fill_opacity=0.95, stroke_width=2.5).move_to([0, -5.1, 0])
        form = Text("Lipschitz  ⊂  Liên tục đều  ⊂  Liên tục\n|f(x) − f(y)| ≤ L·|x − y|  (độ dốc bị chặn)", font=SANS, font_size=24, color=WHITE, line_spacing=1.25)
        if form.width > 7.3:
            form.scale_to_fit_width(7.3)
        form.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(form), run_time=0.8)
        self.wait(2.5)
