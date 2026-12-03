"""Reel 01-04: Học có giám sát — Underfitting, Overfitting & Bias-Variance."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

rng = np.random.default_rng(7)
X_DATA = np.linspace(0.05, 0.95, 11)
Y_TRUE_FN = lambda x: np.sin(2.0 * np.pi * x) * 0.75
Y_DATA = Y_TRUE_FN(X_DATA) + rng.normal(0, 0.18, size=len(X_DATA))

# Precompute polynomial fits for degrees 1, 3, 9
X_GRID = np.linspace(0.0, 1.0, 120)
COEFFS = {d: np.polyfit(X_DATA, Y_DATA, d) for d in [1, 3, 9]}
assert len(COEFFS) == 3

class SupervisedBiasVariance(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=104))

        badge = view_caption("CHƯƠNG 1 · HỌC CÓ GIÁM SÁT", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Đánh Đổi Độ Chệch\n& Phương Sai", size=50, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Khi bậc đa thức tăng từ 1 → 3 → 9", color=TEAL, size=27, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.7)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("bottom", "left"))
        x0, x1 = -2.4, 2.4
        cy = 0.35

        def to_s(x, y):
            px = x0 + x * (x1 - x0)
            py = cy + np.clip(y, -1.35, 1.35) * 1.65
            return np.array([px, py, 0.0])

        true_pts = [to_s(x, Y_TRUE_FN(x)) for x in X_GRID]
        true_curve = DashedVMobject(VMobject(color=MINT, stroke_width=2.5, stroke_opacity=0.65).set_points_smoothly(true_pts), num_dashes=26)
        dots = VGroup(*[Dot(to_s(x, y), radius=0.075, color=GOLD) for x, y in zip(X_DATA, Y_DATA)])

        self.play(FadeIn(stage), Create(true_curve), FadeIn(dots), run_time=1.0)

        # Morph through degree 1 -> 3 -> 9
        def make_poly_curve(deg, col):
            ys = np.polyval(COEFFS[deg], X_GRID)
            pts = [to_s(x, y) for x, y in zip(X_GRID, ys)]
            return VGroup(
                VMobject(color=col, stroke_width=8, stroke_opacity=0.22).set_points_smoothly(pts),
                VMobject(color=col, stroke_width=4).set_points_smoothly(pts),
            )

        c1 = make_poly_curve(1, CORAL)
        c3 = make_poly_curve(3, CYAN)
        c9 = make_poly_curve(9, PINK)

        lbl1 = view_caption("Bậc d = 1: Underfitting (Độ chệch cao)", color=CORAL, size=27, y=-3.1)
        lbl3 = view_caption("Bậc d = 3: Cân bằng tối ưu (Sweet spot)", color=CYAN, size=27, y=-3.1)
        lbl9 = view_caption("Bậc d = 9: Overfitting (Phương sai bùng nổ!)", color=PINK, size=27, y=-3.1)

        # Live U-shaped MSE curve below
        u_x0, u_x1 = -3.3, 3.3
        u_y0 = -5.55
        ds = np.linspace(1.0, 9.0, 80)
        bias2 = 0.85 * np.exp(-0.55 * (ds - 1.0))
        var_c = 0.025 * np.exp(0.45 * (ds - 1.0))
        mse_c = bias2 + var_c + 0.12

        def u_pt(d, v):
            px = u_x0 + ((d - 1.0) / 8.0) * (u_x1 - u_x0)
            py = u_y0 + min(v, 1.35) * 1.15
            return np.array([px, py, 0.0])

        u_mse = VMobject(color=GOLD, stroke_width=3.5).set_points_smoothly([u_pt(d, v) for d, v in zip(ds, mse_c)])
        u_lbl = Text("Tổng sai số MSE = Bias² + Var + σ²", font=SANS, font_size=22, color=GOLD).move_to([0, -6.1, 0])
        u_dot = Dot(u_pt(1.0, mse_c[0]), radius=0.10, color=WHITE)

        self.play(Create(c1), FadeIn(lbl1), Create(u_mse), FadeIn(u_lbl), FadeIn(u_dot), run_time=1.3)
        self.wait(2.2)

        idx3 = int(round((3.0 - 1.0) / 8.0 * 79))
        self.play(
            ReplacementTransform(c1, c3),
            ReplacementTransform(lbl1, lbl3),
            u_dot.animate.move_to(u_pt(3.0, mse_c[idx3])),
            run_time=2.2
        )
        self.wait(2.5)

        idx9 = 79
        self.play(
            ReplacementTransform(c3, c9),
            ReplacementTransform(lbl3, lbl9),
            u_dot.animate.move_to(u_pt(9.0, mse_c[idx9])),
            run_time=2.2
        )
        self.wait(2.2)

        # Back to sweet spot with highlight
        c3_final = make_poly_curve(3, MINT)
        lbl_final = view_caption("Mục tiêu: Giảm MSE ngoài mẫu, không phải học vẹt!", color=MINT, size=26, y=-3.1)
        self.play(
            ReplacementTransform(c9, c3_final),
            ReplacementTransform(lbl9, lbl_final),
            u_dot.animate.move_to(u_pt(3.0, mse_c[idx3])),
            run_time=1.8
        )
        self.wait(2.5)
