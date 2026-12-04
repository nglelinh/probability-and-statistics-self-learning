"""Reel 07-05: Hàm Sigmoid σ(z) nén mọi điểm số về xác suất (0, 1)."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

def sig(z): return 1.0 / (1.0 + math.exp(-z))
assert abs(sig(0.0) - 0.5) < 1e-9

class LogisticSigmoidOdds(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=705))
        badge = view_caption("CHƯƠNG 7 · HỒI QUY LOGISTIC", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Hàm Sigmoid σ(z)\n& Tỷ Lệ Cược (Odds)", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Biến điểm số tuyến tính z ∈ (−∞, +∞) thành xác suất ∈ (0, 1)", color=TEAL, size=23, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("bottom", "left"))
        def pt(z, p):
            return np.array([(z / 5.0) * 2.35, -1.85 + p * 4.4, 0.0])

        l05 = DashedLine(pt(-5, 0.5), pt(5, 0.5), color=GOLD, stroke_width=1.8, stroke_opacity=0.65)
        zs = np.linspace(-5.0, 5.0, 100)
        curve = VGroup(
            VMobject(color=CYAN, stroke_width=8, stroke_opacity=0.22).set_points_smoothly([pt(z, sig(z)) for z in zs]),
            VMobject(color=CYAN, stroke_width=4).set_points_smoothly([pt(z, sig(z)) for z in zs]),
        )
        # Show bad linear line leaking out of [0,1]
        bad_lin = DashedLine(pt(-4.0, -0.15), pt(4.0, 1.15), color=CORAL, stroke_width=2.2, stroke_opacity=0.6)
        self.play(FadeIn(stage), Create(l05), Create(bad_lin), Create(curve), run_time=1.1)

        z_trk = ValueTracker(-3.5)
        def get_bead():
            zv = z_trk.get_value()
            pv = sig(zv)
            odds = pv / max(1e-6, 1.0 - pv)
            pos = pt(zv, pv)
            g = VGroup()
            g.add(Dot(pos, radius=0.16, color=PINK).set_opacity(0.35))
            g.add(Dot(pos, radius=0.085, color=WHITE))
            t1 = Text(f"z = {zv:+.2f}   →   p = σ(z) = {pv:.3f}", font=SANS, font_size=26, color=CYAN).move_to([0, -3.25, 0])
            t2 = Text(f"Odds = p / (1 − p) = eᶻ = {odds:.2f}×", font=SANS, font_size=25, color=GOLD).move_to([0, -3.95, 0])
            g.add(t1, t2)
            return g

        bead = always_redraw(get_bead)
        self.add(bead)
        self.play(z_trk.animate.set_value(3.5), run_time=6.8, rate_func=linear)

        box = RoundedRectangle(width=7.9, height=1.55, corner_radius=0.22, color=LAVENDER, fill_color="#111026", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.5, 0])
        foot = Text("log(p / (1 − p)) = β₀ + β₁x   (tuyến tính theo Log-Odds!)\nTăng x thêm 1 đơn vị ⇒ nhân Odds lên e^β₁ lần.", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
