"""Reel 01-06: 5-Fold Cross-Validation & Quy luật 36.8% Out-of-Bag của Bootstrap."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Verified math: (1 - 1/n)^n -> 1/e = 0.367879
assert abs((1.0 - 1.0/1000.0)**1000 - math.exp(-1)) < 1e-3

class KFoldBootstrap(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=106))

        badge = view_caption("CHƯƠNG 1 · RESAMPLING & ĐÁNH GIÁ", color=GOLD, size=24, y=6.65)
        title = gradient_serif("K-Fold CV &\nQuy Luật 36.8% Bootstrap", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Mọi điểm dữ liệu đều được kiểm định đúng 1 lần", color=TEAL, size=26, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.7)

        # Part 1: Animated 5-Fold grid
        scores = [0.89, 0.92, 0.87, 0.91, 0.90]
        rows = VGroup()
        fold_w, fold_h = 1.04, 0.54
        for k in range(5):
            y = 2.65 - k * 0.82
            row = VGroup()
            lbl = Text(f"Fold {k+1}", font=SANS, font_size=21, color=GOLD).move_to([-3.50, y, 0])
            row.add(lbl)
            for j in range(5):
                x = -2.15 + j * 1.14
                is_val = (j == k)
                box = RoundedRectangle(
                    width=fold_w, height=fold_h, corner_radius=0.10,
                    color=PINK if is_val else TEAL,
                    fill_color="#3a1228" if is_val else "#08242b",
                    fill_opacity=0.95, stroke_width=2.2 if is_val else 1.4
                ).move_to([x, y, 0])
                t = Text("VAL" if is_val else "Train", font=SANS, font_size=18, color=PINK if is_val else CYAN).move_to(box.get_center())
                row.add(box, t)
            sc = Text(f"{scores[k]:.2f}", font=SANS, font_size=21, color=MINT).move_to([3.65, y, 0])
            row.add(sc)
            rows.add(row)

        for row in rows:
            self.play(FadeIn(row, shift=RIGHT * 0.2), run_time=0.75)
        mean_sc = sum(scores) / len(scores)
        cv_txt = view_caption(f"CV Score = trung bình 5 fold = {mean_sc:.3f}", color=MINT, size=27, y=-1.35)
        self.play(FadeIn(cv_txt, shift=UP * 0.15), run_time=0.6)
        self.wait(1.0)

        # Part 2: Live Bootstrap OOB curve (1 - 1/n)^n -> 36.8%
        sub2 = view_caption("Bootstrap: Tỉ lệ mẫu bị bỏ sót (Out-of-Bag)", color=GOLD, size=26, y=-2.35)
        self.play(FadeIn(sub2), run_time=0.5)

        x0, x1 = -3.3, 3.3
        y0, y1 = -5.45, -2.95

        def bpt(n, p):
            px = x0 + ((n - 2.0) / 48.0) * (x1 - x0)
            py = y0 + ((p - 0.20) / 0.35) * (y1 - y0)
            return np.array([px, py, 0.0])

        asym = DashedLine(bpt(2, 1/math.e), bpt(50, 1/math.e), color=PINK, stroke_width=2.0)
        asym_lbl = Text("1/e ≈ 36.8%", font=SANS, font_size=21, color=PINK).move_to([2.65, bpt(50, 1/math.e)[1] + 0.3, 0])
        self.play(Create(asym), FadeIn(asym_lbl), run_time=0.6)

        n_trk = ValueTracker(2.0)
        def get_oob():
            nm = int(round(n_trk.get_value()))
            pts = [bpt(k, (1.0 - 1.0/k)**k) for k in range(2, max(3, nm) + 1)]
            g = VGroup()
            g.add(VMobject(color=CYAN, stroke_width=4).set_points_smoothly(pts))
            p_now = (1.0 - 1.0/nm)**nm * 100.0
            g.add(Dot(pts[-1], radius=0.085, color=WHITE))
            t = Text(f"n = {nm:2d}  →  (1 − 1/n)ⁿ = {p_now:.1f}% OOB", font=SANS, font_size=25, color=CYAN).move_to([0, -6.15, 0])
            g.add(t)
            return g

        oob_vis = always_redraw(get_oob)
        self.add(oob_vis)
        self.play(n_trk.animate.set_value(50.0), run_time=6.0, rate_func=linear)
        self.wait(2.5)
