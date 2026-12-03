"""Reel 04-03: Xấp xỉ Nhị thức Binomial(n, λ/n) hội tụ về Poisson(λ = 4)."""
import math
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

LAM = 4.0
KS = list(range(12))
POIS = [math.exp(-LAM) * (LAM ** k) / math.factorial(k) for k in KS]
def binom_pmf(n, k):
    if k > n: return 0.0
    p = LAM / n
    return math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))

assert abs(binom_pmf(100, 4) - POIS[4]) < 0.005

class BinomialToPoisson(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=403))
        badge = view_caption("CHƯƠNG 4 · CÁC PHÂN PHỐI XÁC SUẤT", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Nhị Thức → Poisson\nKhi n → ∞, np = λ", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Giữ cố định λ = n·p = 4  |  Tăng n từ 5 → 100", color=TEAL, size=25, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        base_y = -2.25
        scale_h = 19.5
        xs = [-3.3 + k * 0.60 for k in KS]
        axis = Line([-3.7, base_y, 0], [3.7, base_y, 0], color=TEAL, stroke_width=2.2)
        k_lbls = VGroup(*[Text(str(k), font=SANS, font_size=18, color=TEAL).move_to([xs[k], base_y - 0.32, 0]) for k in KS])
        # Target Poisson glowing dots
        pois_dots = VGroup(*[
            VGroup(
                Dot([xs[k], base_y + POIS[k] * scale_h, 0], radius=0.12, color=PINK).set_opacity(0.35),
                Dot([xs[k], base_y + POIS[k] * scale_h, 0], radius=0.065, color=PINK),
            ) for k in KS
        ])
        leg = Text("● Chấm hồng: Poisson(λ=4)   |   ▮ Cột xanh: Binomial(n, 4/n)", font=SANS, font_size=20, color=WHITE).move_to([0, 2.95, 0])
        if leg.width > 7.8: leg.scale_to_fit_width(7.8)
        self.play(Create(axis), FadeIn(k_lbls), FadeIn(pois_dots), FadeIn(leg), run_time=0.9)

        n_trk = ValueTracker(5.0)
        def get_bars():
            nv = int(round(n_trk.get_value()))
            p = LAM / nv
            g = VGroup()
            max_err = 0.0
            for k in KS:
                pv = binom_pmf(nv, k)
                max_err = max(max_err, abs(pv - POIS[k]))
                h = max(0.03, pv * scale_h)
                r = RoundedRectangle(width=0.40, height=h, corner_radius=0.05, color=CYAN, fill_color=CYAN, fill_opacity=0.72, stroke_width=1.4)
                r.move_to([xs[k], base_y + h / 2.0, 0])
                g.add(r)
            info = Text(f"n = {nv:3d},  p = {p:.3f}  |  Sai số tối đa = {max_err:.4f}", font=SANS, font_size=24, color=GOLD)
            if info.width > 7.9: info.scale_to_fit_width(7.9)
            info.move_to([0, -3.55, 0])
            g.add(info)
            return g

        bars = always_redraw(get_bars)
        self.add(bars)
        self.play(n_trk.animate.set_value(100.0), run_time=7.0, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.55, corner_radius=0.22, color=MINT, fill_color="#09211b", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.25, 0])
        foot = Text("Khi n lớn, p nhỏ (sự kiện hiếm): Binomial(n, p) ≈ Poisson(np)\nP(X = k) = e⁻λ · λᵏ / k!", font=SANS, font_size=22, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
