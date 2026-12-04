"""Reel 07-08: CUPED giảm phương sai (1 − ρ²) giúp chạy A/B test nhanh gấp nhiều lần."""
import math
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

assert abs((1.0 - 0.8**2) - 0.36) < 1e-6

class CUPEDVarianceReduction(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=708))
        badge = view_caption("CHƯƠNG 7 · GLM & NHÂN QUẢ HIỆN ĐẠI", color=GOLD, size=24, y=6.65)
        title = gradient_serif("CUPED: Tăng Tốc A/B Test\nNhờ Giảm Phương Sai", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Dùng dữ liệu trước thí nghiệm X có tương quan ρ với Y", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        rho_trk = ValueTracker(0.0)
        def get_vis():
            rho = rho_trk.get_value()
            rem = 1.0 - rho * rho
            speedup = 1.0 / rem
            g = VGroup()

            # Curve 1 - rho^2 on top
            x0, x1 = -3.2, 3.2
            y0, y1 = 0.05, 2.75
            def cpt(r, v):
                return np.array([x0 + (r / 0.90) * (x1 - x0), y0 + v * (y1 - y0), 0.0])
            g.add(Line([x0, y0, 0], [x1, y0, 0], color=TEAL, stroke_width=2.0))
            g.add(Line([x0, y0, 0], [x0, y1, 0], color=TEAL, stroke_width=2.0))
            rs = [k * 0.02 for k in range(int(round(rho / 0.02)) + 1)]
            if len(rs) >= 2:
                pts = [cpt(r, 1.0 - r * r) for r in rs]
                g.add(VMobject(color=MINT, stroke_width=4.5).set_points_smoothly(pts))
                g.add(Dot(pts[-1], radius=0.095, color=WHITE))
            g.add(Text(f"Tương quan ρ = {rho:.2f}", font=SANS, font_size=24, color=CYAN).move_to([0, -0.55, 0]))

            # Animated duration bar (28 days -> fewer days)
            days = 28.0 * rem
            td = Text(f"Thời gian chạy A/B test: {days:.1f} ngày  (nhanh gấp {speedup:.1f}×!)", font=SANS, font_size=25, color=GOLD)
            if td.width > 7.8: td.scale_to_fit_width(7.8)
            g.add(td.move_to([0, -1.65, 0]))
            bg = RoundedRectangle(width=6.8, height=0.58, corner_radius=0.14, color=TEAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.8).move_to([0, -2.45, 0])
            w = max(0.35, rem * 6.6)
            bar = RoundedRectangle(width=w, height=0.40, corner_radius=0.10, fill_color=MINT if rem < 0.5 else CORAL, fill_opacity=0.92, stroke_width=0).move_to(bg.get_center()).align_to(bg, LEFT).shift(RIGHT * 0.1)
            g.add(bg, bar)
            return g

        vis = always_redraw(get_vis)
        self.add(vis)
        self.play(rho_trk.animate.set_value(0.85), run_time=6.8, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.75, corner_radius=0.22, color=MINT, fill_color="#09211b", fill_opacity=0.95, stroke_width=2.2).move_to([0, -4.65, 0])
        foot = Text("Y_CUPED = Y − θ·(X − X̄)   ⇒   Var giảm còn (1 − ρ²)·Var(Y)\nVới ρ = 0.85: giảm 72% phương sai, chạy 8 ngày thay vì 28 ngày!", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
