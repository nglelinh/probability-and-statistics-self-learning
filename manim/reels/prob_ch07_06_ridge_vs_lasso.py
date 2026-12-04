"""Reel 07-06: Hình học Điều chuẩn — Vòng tròn Ridge (L2) vs Hình thoi Lasso (L1)."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

class RidgeL2vsLassoL1(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=706))
        badge = view_caption("CHƯƠNG 7 · ĐIỀU CHUẨN RIDGE & LASSO", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Hình Học Ridge (L2)\nvs Lasso (L1 Thưa)", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Tại sao hình thoi L1 ép hệ số về ĐÚNG 0, còn L2 thì không?", color=TEAL, size=23, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        # Left panel: Ridge L2 circle; Right panel: Lasso L1 diamond
        c_l = np.array([-2.05, 0.35, 0.0])
        c_r = np.array([2.05, 0.35, 0.0])
        R = 1.05

        def make_axes(c):
            return VGroup(
                Line(c + LEFT*1.65, c + RIGHT*1.65, color=TEAL, stroke_width=1.6),
                Line(c + DOWN*1.65, c + UP*1.65, color=TEAL, stroke_width=1.6),
            )

        ax_l, ax_r = make_axes(c_l), make_axes(c_r)
        circle = Circle(radius=R, color=CYAN, fill_color=CYAN, fill_opacity=0.20, stroke_width=3.0).move_to(c_l)
        diamond = Polygon(c_r + UP*R, c_r + RIGHT*R, c_r + DOWN*R, c_r + LEFT*R,
                          color=PINK, fill_color=PINK, fill_opacity=0.22, stroke_width=3.0)
        lbl_l = Text("Ridge (L2)", font=SANS, font_size=24, color=CYAN).move_to(c_l + UP*2.05)
        lbl_r = Text("Lasso (L1)", font=SANS, font_size=24, color=PINK).move_to(c_r + UP*2.05)

        # OLS center offset to (0.65, 1.65) relative to each center
        ols_off = np.array([0.55, 1.55, 0.0])
        ols_l = Dot(c_l + ols_off, radius=0.07, color=GOLD)
        ols_r = Dot(c_r + ols_off, radius=0.07, color=GOLD)

        self.play(FadeIn(ax_l), FadeIn(ax_r), Create(circle), Create(diamond), FadeIn(lbl_l), FadeIn(lbl_r), FadeIn(ols_l), FadeIn(ols_r), run_time=1.1)

        # Expanding tilted RSS ellipses around OLS center until they touch the boundary!
        r_trk = ValueTracker(0.15)
        def get_ellipses():
            rad = r_trk.get_value()
            g = VGroup()
            for ctr in (c_l, c_r):
                el = Ellipse(width=rad * 1.9, height=rad * 1.05, color=GOLD, stroke_width=2.5).rotate(-0.45).move_to(ctr + ols_off)
                g.add(el)
            return g

        ells = always_redraw(get_ellipses)
        self.add(ells)
        self.play(r_trk.animate.set_value(0.95), run_time=4.5, rate_func=smooth)

        # Highlight contact points
        p_ridge = c_l + np.array([0.42, 0.96, 0.0])  # β1 ≠ 0, β2 ≠ 0
        p_lasso = c_r + np.array([0.0, R, 0.0])      # exact corner: β1 = 0!
        d_l = VGroup(Dot(p_ridge, radius=0.14, color=CYAN).set_opacity(0.4), Dot(p_ridge, radius=0.08, color=WHITE))
        d_r = VGroup(Dot(p_lasso, radius=0.16, color=MINT).set_opacity(0.45), Dot(p_lasso, radius=0.09, color=WHITE))
        t_l = Text("β₁ ≠ 0, β₂ ≠ 0\n(Co nhỏ đều)", font=SANS, font_size=21, color=CYAN, line_spacing=1.2).move_to([c_l[0], -2.35, 0])
        t_r = Text("Chạm đỉnh nhọn!\nβ₁ = 0 (Chọn biến!)", font=SANS, font_size=21, color=MINT, line_spacing=1.2).move_to([c_r[0], -2.35, 0])
        self.play(FadeIn(d_l), FadeIn(d_r), FadeIn(t_l), FadeIn(t_r), run_time=0.9)

        box = RoundedRectangle(width=7.9, height=1.65, corner_radius=0.22, color=GOLD, fill_color="#1a1407", fill_opacity=0.95, stroke_width=2.2).move_to([0, -4.65, 0])
        foot = Text("Ridge (λ‖β‖₂²): chữa đa cộng tuyến, giữ toàn bộ biến.\nLasso (λ‖β‖₁): tự động loại biến thừa về đúng 0!", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
