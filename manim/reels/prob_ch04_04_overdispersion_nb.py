"""Reel 04-04: Quá phân tán (Overdispersion) — Vì sao Poisson đánh giá thấp ngày 0 đơn."""
import math
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Mean mu = 4.0. Poisson: Var = 4, P(X=0) = e^-4 = 1.83%
# NegBin(r=1, p=1/5): Mean = r(1-p)/p = 4, Var = r(1-p)/p^2 = 20, P(X=0) = p^r = 20.0%
# NegBin(r=0.5, p=1/9): Mean = 4, Var = 36, P(X=0) = (1/9)^0.5 = 33.3%!
MU = 4.0
KS = list(range(10))
P_POIS = [math.exp(-MU) * (MU**k) / math.factorial(k) for k in KS]
def nb_pmf(r, k):
    p = r / (r + MU)
    return math.gamma(k + r) / (math.gamma(r) * math.factorial(k)) * (p**r) * ((1.0 - p)**k)

assert abs(P_POIS[0] - 0.018316) < 1e-4
assert abs(nb_pmf(0.5, 0) - 1.0/3.0) < 1e-4

class PoissonVsNegBin(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=404))
        badge = view_caption("CHƯƠNG 4 · MÔ HÌNH ĐẾM HIỆN ĐẠI", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Poisson vs Negative Binomial\nRủi Ro Ngày 0 Đơn", size=44, colors=(CORAL, GOLD, CYAN), y=5.35)
        sub = view_caption("Cùng trung bình μ = 4 đơn/ngày, nhưng phương sai khác xa!", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        base_y = -2.05
        scale_h = 13.5
        xs = [-3.15 + k * 0.70 for k in KS]
        axis = Line([-3.65, base_y, 0], [3.65, base_y, 0], color=TEAL, stroke_width=2.2)
        klbls = VGroup(*[Text(str(k), font=SANS, font_size=19, color=TEAL).move_to([xs[k], base_y - 0.32, 0]) for k in KS])
        # Static Poisson outline bars
        pois_bars = VGroup()
        for k in KS:
            h = max(0.04, P_POIS[k] * scale_h)
            r = RoundedRectangle(width=0.52, height=h, corner_radius=0.05, color=CYAN, fill_color=CYAN, fill_opacity=0.22, stroke_width=1.8)
            r.move_to([xs[k], base_y + h / 2.0, 0])
            pois_bars.add(r)
        leg = Text("▮ Xanh mờ: Poisson (Var=4)   |   ▮ Hồng: NegBin (Var > 4)", font=SANS, font_size=20, color=WHITE).move_to([0, 2.85, 0])
        if leg.width > 7.8: leg.scale_to_fit_width(7.8)
        self.play(Create(axis), FadeIn(klbls), FadeIn(pois_bars), FadeIn(leg), run_time=0.9)

        # Sweep inverse dispersion alpha = 1/r from 0.02 (near Poisson) to 2.0 (r=0.5, Var=36)
        a_trk = ValueTracker(0.02)
        def get_nb():
            alpha = a_trk.get_value()
            r_param = 1.0 / alpha
            var_nb = MU + alpha * MU * MU
            p0 = nb_pmf(r_param, 0) * 100.0
            g = VGroup()
            for k in KS:
                pv = nb_pmf(r_param, k)
                h = max(0.04, pv * scale_h)
                col = CORAL if k == 0 else PINK
                rect = RoundedRectangle(width=0.34, height=h, corner_radius=0.05, color=col, fill_color=col, fill_opacity=0.85, stroke_width=1.5)
                rect.move_to([xs[k], base_y + h / 2.0, 0])
                g.add(rect)
            t1 = Text(f"Var(NB) = {var_nb:.1f}  (gấp {var_nb/MU:.1f}× Poisson!)", font=SANS, font_size=25, color=GOLD).move_to([0, -3.25, 0])
            t2 = Text(f"P(0 đơn): Poisson 1.8%   vs   NegBin {p0:.1f}%!", font=SANS, font_size=26, color=CORAL).move_to([0, -3.95, 0])
            g.add(t1, t2)
            return g

        nb_vis = always_redraw(get_nb)
        self.add(nb_vis)
        self.play(a_trk.animate.set_value(2.0), run_time=7.0, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.55, corner_radius=0.22, color=CORAL, fill_color="#220d14", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.55, 0])
        foot = Text("Dữ liệu thực thường có Var > Mean (quá phân tán).\nDùng Poisson sẽ đánh giá thấp rủi ro cực đoan tới 18 lần!", font=SANS, font_size=22, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
