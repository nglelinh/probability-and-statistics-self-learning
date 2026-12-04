"""Reel 08-01: Logic ANOVA — So sánh trung bình bằng tỉ số phương sai F."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

def gauss(x, mu, s=0.65):
    return math.exp(-0.5 * ((x - mu) / s)**2)

class ANOVABetweenWithin(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=801))
        badge = view_caption("CHƯƠNG 8 · PHÂN TÍCH PHƯƠNG SAI (ANOVA)", color=GOLD, size=24, y=6.65)
        title = gradient_serif("ANOVA: Tách Phương Sai\nGiữa Nhóm & Trong Nhóm", size=44, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Khi 3 nhóm tách xa nhau: MS_Between tăng vọt, F bùng nổ!", color=TEAL, size=23, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        xs = np.linspace(-4.0, 4.0, 120)
        base_y = -0.75
        axis = Line([-3.7, base_y, 0], [3.7, base_y, 0], color=TEAL, stroke_width=2.2)
        self.play(Create(axis), run_time=0.6)

        sep_trk = ValueTracker(0.15)
        def get_groups():
            d = sep_trk.get_value()
            mus = [-d, 0.0, d]
            cols = [CYAN, GOLD, PINK]
            # Simulated F = (n * sum(mu^2) / (k-1)) / sigma^2, n=10, k=3, sigma=0.65
            ms_between = 10.0 * (2.0 * d * d) / 2.0
            ms_within = 0.65 ** 2
            f_stat = ms_between / ms_within

            g = VGroup()
            for mu, col in zip(mus, cols):
                pts = [np.array([x * 0.9, base_y + gauss(x, mu) * 2.55, 0.0]) for x in xs]
                poly = [np.array([xs[0]*0.9, base_y, 0.0])] + pts + [np.array([xs[-1]*0.9, base_y, 0.0])]
                g.add(Polygon(*poly, fill_color=col, fill_opacity=0.22, stroke_width=0))
                g.add(VMobject(color=col, stroke_width=3.5).set_points_smoothly(pts))

            col_f = MINT if f_stat > 3.35 else GOLD
            t1 = Text(f"MS_Between = {ms_between:.2f}   |   MS_Within = {ms_within:.2f} (cố định)", font=SANS, font_size=23, color=WHITE).move_to([0, -1.95, 0])
            t2 = Text(f"F = MS_Between / MS_Within = {f_stat:.1f}  ({'Bác bỏ H₀!' if f_stat > 3.35 else 'Chưa khác biệt'})", font=SANS, font_size=25, color=col_f)
            if t2.width > 7.9: t2.scale_to_fit_width(7.9)
            t2.move_to([0, -2.7, 0])
            g.add(t1, t2)
            return g

        vis = always_redraw(get_groups)
        self.add(vis)
        self.play(sep_trk.animate.set_value(1.85), run_time=6.8, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.65, corner_radius=0.22, color=CYAN, fill_color="#0a1922", fill_opacity=0.95, stroke_width=2.2).move_to([0, -4.85, 0])
        foot = Text("SS_Total = SS_Between + SS_Within\nF lớn nghĩa là khác biệt giữa các nhóm vượt xa nhiễu nội bộ!", font=SANS, font_size=22, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
