"""Reel 07-01: Hồi quy tuyến tính đơn — Tối thiểu hóa tổng diện tích hình vuông phần dư."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# 4 data points centered at (0, 0)
XS = np.array([-1.5, -0.5, 0.5, 1.5])
YS = np.array([-1.2, -0.1, 0.7, 1.4])
YS = YS - np.mean(YS)
B_OPT = float(np.sum(XS * YS) / np.sum(XS * XS))
SSE_OPT = float(np.sum((YS - B_OPT * XS)**2))
assert 0.8 < B_OPT < 0.95 and SSE_OPT < 0.15

class OLSMinimizingSquares(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=701))
        badge = view_caption("CHƯƠNG 7 · HỒI QUY TUYẾN TÍNH ĐƠN", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Bình Phương Tối Thiểu\n(Ordinary Least Squares)", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Xoay độ dốc β₁ để tổng diện tích các ô vuông nhỏ nhất!", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("bottom", "left"))
        sc = 1.15
        cy = 0.35
        def pt(x, y): return np.array([x * sc, cy + y * sc, 0.0])

        dots = VGroup(*[Dot(pt(x, y), radius=0.09, color=GOLD) for x, y in zip(XS, YS)])
        self.play(FadeIn(stage), FadeIn(dots), run_time=0.8)

        b_trk = ValueTracker(-0.25)
        def get_ols():
            b = b_trk.get_value()
            sse = float(np.sum((YS - b * XS)**2))
            is_opt = abs(b - B_OPT) < 0.04
            col = MINT if is_opt else CORAL
            g = VGroup()
            # Squares of residuals
            for x, y in zip(XS, YS):
                yh = b * x
                e = y - yh
                side = abs(e) * sc
                if side > 0.02:
                    p_d = pt(x, y)
                    p_l = pt(x, yh)
                    mid_y = 0.5 * (p_d[1] + p_l[1])
                    sq = Square(side_length=side, color=col, fill_color=col, fill_opacity=0.25, stroke_width=1.8)
                    sq.move_to([p_d[0] + (side / 2.0 if e >= 0 else -side / 2.0), mid_y, 0])
                    g.add(sq)
                    g.add(Line(p_d, p_l, color=col, stroke_width=3.0))
            # Regression line
            g.add(Line(pt(-2.1, -2.1 * b), pt(2.1, 2.1 * b), color=CYAN if not is_opt else MINT, stroke_width=4.0))
            txt = Text(f"Độ dốc β₁ = {b:+.2f}   |   Tổng bình phương SSE = {sse:.2f}", font=SANS, font_size=25, color=col)
            if txt.width > 7.9: txt.scale_to_fit_width(7.9)
            txt.move_to([0, -3.35, 0])
            g.add(txt)
            return g

        ols = always_redraw(get_ols)
        self.add(ols)
        self.play(b_trk.animate.set_value(1.65), run_time=3.5, rate_func=smooth)
        self.play(b_trk.animate.set_value(B_OPT), run_time=3.0, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.55, corner_radius=0.22, color=MINT, fill_color="#09211b", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.15, 0])
        foot = Text("Nghiệm tối ưu:  β̂₁ = Cov(X, Y) / Var(X) = r · (s_y / s_x)\nĐi qua trọng tâm (x̄, ȳ) và tối thiểu hóa tổng diện tích sai số!", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
