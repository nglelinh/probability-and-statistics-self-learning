"""Reel 04-01: Vì sao mật độ f(x) có thể > 1 & Tích phân thành CDF F(x)."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

SIGMA = 0.25
def pdf(x): return math.exp(-0.5 * (x / SIGMA)**2) / (SIGMA * math.sqrt(2 * math.pi))
def cdf(x): return 0.5 * (1.0 + math.erf(x / (SIGMA * math.sqrt(2.0))))
assert pdf(0.0) > 1.59 and abs(cdf(0.0) - 0.5) < 1e-6

class PDFandCDFDensity(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=401))
        badge = view_caption("CHƯƠNG 4 · BIẾN NGẪU NHIÊN", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Mật Độ PDF (f > 1!)\n& Hàm Tích Lũy CDF", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("N(0, σ = 0.25): Đỉnh f(0) = 1.60 > 1 nhưng tổng diện tích = 1", color=TEAL, size=23, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        x0, x1 = -3.4, 3.4
        xs = np.linspace(-1.0, 1.0, 100)

        # Top panel: PDF (y in [0, 1.75])
        pdf_y0, pdf_h = 0.35, 2.75
        def p_pt(x, y):
            return np.array([x0 + ((x + 1.0) / 2.0) * (x1 - x0), pdf_y0 + (y / 1.75) * pdf_h, 0.0])

        # Bottom panel: CDF (y in [0, 1.0])
        cdf_y0, cdf_h = -4.25, 2.55
        def c_pt(x, y):
            return np.array([x0 + ((x + 1.0) / 2.0) * (x1 - x0), cdf_y0 + y * cdf_h, 0.0])

        pdf_axis = Line([x0, pdf_y0, 0], [x1, pdf_y0, 0], color=TEAL, stroke_width=2.0)
        line_1 = DashedLine(p_pt(-1.0, 1.0), p_pt(1.0, 1.0), color=GOLD, stroke_width=1.8, stroke_opacity=0.7)
        l1_txt = Text("f = 1.0", font=SANS, font_size=18, color=GOLD).move_to([3.75, p_pt(1.0, 1.0)[1], 0])
        pdf_curve = VMobject(color=CYAN, stroke_width=4.0).set_points_smoothly([p_pt(x, pdf(x)) for x in xs])

        cdf_axis = Line([x0, cdf_y0, 0], [x1, cdf_y0, 0], color=TEAL, stroke_width=2.0)
        cdf_top = DashedLine(c_pt(-1.0, 1.0), c_pt(1.0, 1.0), color=MINT, stroke_width=1.6, stroke_opacity=0.6)
        cdf_lbl = Text("CDF: F(x) = P(X ≤ x) ∈ [0, 1]", font=SANS, font_size=21, color=MINT).move_to([0, cdf_y0 + cdf_h + 0.35, 0])

        self.play(Create(pdf_axis), Create(line_1), FadeIn(l1_txt), Create(pdf_curve), Create(cdf_axis), Create(cdf_top), FadeIn(cdf_lbl), run_time=1.0)

        x_trk = ValueTracker(-0.95)
        def get_sync():
            xc = x_trk.get_value()
            sub_x = xs[xs <= xc]
            if len(sub_x) < 2:
                sub_x = np.array([-1.0, xc])
            g = VGroup()
            # Shaded area under PDF
            poly = [p_pt(-1.0, 0.0)] + [p_pt(v, pdf(v)) for v in sub_x] + [p_pt(xc, 0.0)]
            g.add(Polygon(*poly, fill_color=CYAN, fill_opacity=0.28, stroke_width=0))
            g.add(Line(p_pt(xc, 0.0), p_pt(xc, pdf(xc)), color=PINK, stroke_width=2.5))
            g.add(Dot(p_pt(xc, pdf(xc)), radius=0.08, color=WHITE))
            # Growing CDF curve
            cpts = [c_pt(v, cdf(v)) for v in sub_x]
            g.add(VMobject(color=MINT, stroke_width=4.0).set_points_smoothly(cpts))
            g.add(Dot(cpts[-1], radius=0.09, color=WHITE))
            # Readout
            t = Text(f"x = {xc:+.2f}  |  f(x) = {pdf(xc):.2f}  |  F(x) = {cdf(xc):.3f}", font=SANS, font_size=25, color=GOLD)
            if t.width > 7.9: t.scale_to_fit_width(7.9)
            t.move_to([0, -5.35, 0])
            g.add(t)
            return g

        sync = always_redraw(get_sync)
        self.add(sync)
        self.play(x_trk.animate.set_value(0.95), run_time=8.5, rate_func=linear)
        foot = view_caption("f(x) là MẬT ĐỘ (có thể > 1); diện tích ∫f(x)dx = 1!", color=MINT, size=24, y=-6.15)
        self.play(FadeIn(foot), run_time=0.6)
        self.wait(2.4)
