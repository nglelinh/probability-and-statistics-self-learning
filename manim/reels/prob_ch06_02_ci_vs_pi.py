"""Reel 06-02: Khoảng tin cậy (CI) vs Khoảng dự báo (PI) trong Hồi quy."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Synthetic linear regression y = 1.0 + 0.8 x + eps, sigma=0.65, n=20
rng = np.random.default_rng(602)
X = np.linspace(-2.2, 2.2, 20)
Y = 0.8 * X + rng.normal(0, 0.55, size=20)
sxx = float(np.sum((X - np.mean(X))**2))
sigma = 0.55
t_crit = 2.101
def hw_ci(x): return t_crit * sigma * math.sqrt(1.0/20.0 + (x**2)/sxx)
def hw_pi(x): return t_crit * sigma * math.sqrt(1.0 + 1.0/20.0 + (x**2)/sxx)
assert hw_pi(0.0) > 3.0 * hw_ci(0.0)

class RegressionCIvsPI(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=602))
        badge = view_caption("CHƯƠNG 6 · SUY DIỄN MÔ HÌNH TUYẾN TÍNH", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Khoảng Tin Cậy (CI)\nvs Khoảng Dự Báo (PI)", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Vì sao dự đoán 1 điểm mới luôn rộng hơn đường trung bình?", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.4, center_y=0.25, grid_n=6, active_edges=("bottom", "left"))
        def pt(x, y): return np.array([x * 0.95, 0.25 + y * 0.68, 0.0])

        gx = np.linspace(-2.3, 2.3, 70)
        line_pts = [pt(x, 0.8 * x) for x in gx]
        reg_line = VMobject(color=WHITE, stroke_width=3.2).set_points_smoothly(line_pts)
        dots = VGroup(*[Dot(pt(x, y), radius=0.065, color=GOLD) for x, y in zip(X, Y)])

        ci_poly = Polygon(*([pt(x, 0.8*x + hw_ci(x)) for x in gx] + [pt(x, 0.8*x - hw_ci(x)) for x in reversed(gx)]),
                          fill_color=CYAN, fill_opacity=0.35, stroke_color=CYAN, stroke_width=1.8)
        pi_poly = Polygon(*([pt(x, 0.8*x + hw_pi(x)) for x in gx] + [pt(x, 0.8*x - hw_pi(x)) for x in reversed(gx)]),
                          fill_color=PINK, fill_opacity=0.16, stroke_color=PINK, stroke_width=1.8)

        self.play(FadeIn(stage), FadeIn(dots), Create(reg_line), run_time=0.9)
        self.play(FadeIn(ci_poly), run_time=0.9)
        self.play(FadeIn(pi_poly), run_time=0.9)

        x_trk = ValueTracker(-2.0)
        def get_slice():
            xc = x_trk.get_value()
            yc = 0.8 * xc
            hci, hpi = hw_ci(xc), hw_pi(xc)
            g = VGroup()
            g.add(Line(pt(xc, yc - hpi), pt(xc, yc + hpi), color=PINK, stroke_width=5.0))
            g.add(Line(pt(xc, yc - hci), pt(xc, yc + hci), color=CYAN, stroke_width=7.5))
            g.add(Dot(pt(xc, yc), radius=0.08, color=WHITE))
            t = Text(f"Tại x = {xc:+.1f}  |  Bán kính CI = ±{hci:.2f}  vs  PI = ±{hpi:.2f}", font=SANS, font_size=24, color=GOLD)
            if t.width > 7.9: t.scale_to_fit_width(7.9)
            t.move_to([0, -3.35, 0])
            g.add(t)
            return g

        sl = always_redraw(get_slice)
        self.add(sl)
        self.play(x_trk.animate.set_value(2.0), run_time=5.8, rate_func=linear)

        box = RoundedRectangle(width=7.9, height=1.65, corner_radius=0.22, color=PINK, fill_color="#220d18", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.15, 0])
        foot = Text("SE(CI) = s·√(1/n + (x−x̄)²/Sₓₓ)   (co về 0 khi n → ∞)\nSE(PI) = s·√(1 + 1/n + ...)   (luôn còn nhiễu không khử được +1!)", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
