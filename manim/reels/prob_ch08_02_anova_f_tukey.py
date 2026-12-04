"""Reel 08-02: Phân phối F một phía & Hậu kiểm Tukey HSD tìm cặp khác biệt."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# F(df1=2, df2=12) pdf proportional to (1 + 2x/12)^(-7)
def f_pdf(x):
    return (1.0 + x / 6.0) ** (-7.0)
F_CRIT = 3.89  # F_{0.05}(2, 12)

class ANOVAFDistTukey(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=802))
        badge = view_caption("CHƯƠNG 8 · ANOVA MỘT YẾU TỐ", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Kiểm Định F &\nHậu Kiểm Tukey HSD", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("F chỉ báo 'có ít nhất 1 cặp khác' — Tukey tìm ĐÚNG cặp nào!", color=TEAL, size=23, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        # Top: F-distribution curve (x in [0, 9])
        x0, x1 = -3.4, 3.4
        base_y = 0.25
        def pt(x, y): return np.array([x0 + (x / 9.0) * (x1 - x0), base_y + y * 2.45, 0.0])

        xs = np.linspace(0.0, 9.0, 100)
        f_curve = VMobject(color=CYAN, stroke_width=3.8).set_points_smoothly([pt(x, f_pdf(x)) for x in xs])
        tail_x = xs[xs >= F_CRIT]
        tail_poly = Polygon(*([pt(F_CRIT, 0)] + [pt(x, f_pdf(x)) for x in tail_x] + [pt(9.0, 0)]),
                            fill_color=CORAL, fill_opacity=0.40, stroke_width=0)
        crit_l = DashedLine(pt(F_CRIT, 0), pt(F_CRIT, 0.85), color=CORAL, stroke_width=2.2)
        crit_t = Text("F_crit = 3.89 (α=0.05)", font=SANS, font_size=19, color=CORAL).move_to([pt(F_CRIT, 0)[0] + 1.15, base_y + 2.15, 0])
        axis = Line([x0, base_y, 0], [x1, base_y, 0], color=TEAL, stroke_width=2.0)

        self.play(Create(axis), Create(f_curve), FadeIn(tail_poly), Create(crit_l), FadeIn(crit_t), run_time=1.0)

        f_trk = ValueTracker(1.2)
        def get_fdot():
            fv = f_trk.get_value()
            col = CORAL if fv > F_CRIT else GOLD
            pos = pt(fv, f_pdf(fv))
            g = VGroup(
                Line(pt(fv, 0), pos, color=col, stroke_width=3.5),
                Dot(pos, radius=0.09, color=WHITE),
                Text(f"F_obs = {fv:.2f}  ({'Bác bỏ H₀!' if fv > F_CRIT else 'Chấp nhận H₀'})", font=SANS, font_size=24, color=col).move_to([0, -0.55, 0])
            )
            return g

        fdot = always_redraw(get_fdot)
        self.add(fdot)
        self.play(f_trk.animate.set_value(6.85), run_time=4.2, rate_func=smooth)

        # Bottom: Tukey HSD pairwise CI bars
        tuk_h = view_caption("Hậu kiểm Tukey HSD (95% CI cho hiệu 2 trung bình):", color=GOLD, size=23, y=-1.55)
        zero_l = DashedLine([-0.6, -2.05, 0], [-0.6, -4.55, 0], color=WHITE, stroke_width=2.0)
        z_lbl = Text("0", font=SANS, font_size=18, color=WHITE).move_to([-0.6, -4.8, 0])
        pairs = [
            ("B − A", -1.5, 0.4, TEAL, "Chứa 0 → Không khác"),
            ("C − B", 0.3, 2.2, MINT, "Không chứa 0 → Khác!"),
            ("C − A", 1.1, 3.0, PINK, "Không chứa 0 → Khác!"),
        ]
        p_g = VGroup()
        for idx, (nm, lo, hi, col, note) in enumerate(pairs):
            y = -2.45 - idx * 0.85
            p_lo = -0.6 + lo * 0.72
            p_hi = -0.6 + hi * 0.72
            p_g.add(
                Text(nm, font=SANS, font_size=21, color=col).move_to([-3.25, y, 0]),
                Line([p_lo, y, 0], [p_hi, y, 0], color=col, stroke_width=5.0),
                Dot([0.5*(p_lo+p_hi), y, 0], radius=0.08, color=WHITE),
                Text(note, font=SANS, font_size=19, color=col).move_to([2.35, y, 0]),
            )
        self.play(FadeIn(tuk_h), Create(zero_l), FadeIn(z_lbl), run_time=0.6)
        self.play(FadeIn(p_g, shift=RIGHT * 0.2), run_time=1.2)
        self.wait(2.5)
