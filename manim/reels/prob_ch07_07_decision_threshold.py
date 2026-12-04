"""Reel 07-07: Dịch ngưỡng quyết định p = 0.5 → 0.2 và đánh đổi Precision–Recall."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

rng = np.random.default_rng(707)
NEG_X = rng.normal(-1.1, 0.75, 16)
NEG_Y = rng.uniform(-1.7, 1.7, 16)
POS_X = rng.normal(1.0, 0.85, 16)
POS_Y = rng.uniform(-1.7, 1.7, 16)
# Model logit z = 1.6 * x -> threshold p means x_thr = ln(p/(1-p)) / 1.6
def x_thr(p): return math.log(p / (1.0 - p)) / 1.6

class LogisticThresholdShift(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=707))
        badge = view_caption("CHƯƠNG 7 · PHÂN LOẠI TUYẾN TÍNH", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Dịch Ngưỡng Quyết Định\nPrecision vs Recall", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Hạ ngưỡng từ p = 0.50 xuống 0.20 (sàng lọc bệnh / gian lận)", color=TEAL, size=23, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("bottom", "left"))
        def pt(x, y): return np.array([np.clip(x, -2.5, 2.5) * 0.92, 0.35 + y * 1.1, 0.0])

        neg_dots = VGroup(*[Dot(pt(x, y), radius=0.08, color=CYAN) for x, y in zip(NEG_X, NEG_Y)])
        pos_dots = VGroup(*[Dot(pt(x, y), radius=0.085, color=PINK) for x, y in zip(POS_X, POS_Y)])
        self.play(FadeIn(stage), FadeIn(neg_dots), FadeIn(pos_dots), run_time=0.9)

        p_trk = ValueTracker(0.50)
        def get_bound():
            pv = p_trk.get_value()
            xt = x_thr(pv)
            sx = pt(xt, 0)[0]
            tp = int(np.sum(POS_X >= xt))
            fp = int(np.sum(NEG_X >= xt))
            fn = int(np.sum(POS_X < xt))
            prec = tp / max(1, tp + fp) * 100.0
            rec = tp / max(1, tp + fn) * 100.0

            g = VGroup()
            # Shaded positive prediction zone
            rx = 2.7
            if rx > sx:
                rect = Rectangle(width=rx - sx, height=5.3, fill_color=PINK, fill_opacity=0.14, stroke_width=0).move_to([0.5*(sx + rx), 0.35, 0])
                g.add(rect)
            g.add(Line([sx, -2.35, 0], [sx, 3.05, 0], color=GOLD, stroke_width=4.0))
            t1 = Text(f"Ngưỡng p = {pv:.2f}  (logit = {math.log(pv/(1-pv)):+.2f})", font=SANS, font_size=25, color=GOLD).move_to([0, -3.2, 0])
            t2 = Text(f"Recall (Bắt đúng) = {rec:.0f}%   |   Precision = {prec:.0f}%", font=SANS, font_size=24, color=MINT).move_to([0, -3.9, 0])
            g.add(t1, t2)
            return g

        bd = always_redraw(get_bound)
        self.add(bd)
        self.wait(1.0)
        self.play(p_trk.animate.set_value(0.20), run_time=5.5, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.55, corner_radius=0.22, color=PINK, fill_color="#220d18", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.45, 0])
        foot = Text("Ngưỡng 0.5 không phải chân lý! Hạ ngưỡng xuống 0.2 giúp\nbắt sót ít ca dương tính hơn (Recall ↑) đổi lấy thêm báo động giả.", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
