"""Reel 03-01: Xác suất tần suất hội tụ về 0.5 & Thảm họa thiên kiến 1936."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

rng = np.random.default_rng(301)
N_FLIPS = 400
flips = rng.integers(0, 2, size=N_FLIPS)
freqs = np.cumsum(flips) / np.arange(1, N_FLIPS + 1)
assert 0.43 < freqs[-1] < 0.57

class ProbabilityLLNBias(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=301))
        badge = view_caption("CHƯƠNG 3 · XÁC SUẤT CƠ BẢN", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Hội Tụ Tần Suất &\nBẫy Chọn Mẫu 1936", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Tung đồng xu công bằng 400 lần: tần suất k/n → 0.5", color=TEAL, size=25, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.2, center_y=0.65, grid_n=6, active_edges=("bottom", "left"))
        x0, x1 = -2.3, 2.3
        y0, y1 = -1.65, 2.95
        def pt(n, p):
            return np.array([x0 + (n / N_FLIPS) * (x1 - x0), y0 + p * (y1 - y0), 0.0])

        line5 = DashedLine(pt(0, 0.5), pt(N_FLIPS, 0.5), color=GOLD, stroke_width=2.0)
        l5 = Text("0.5", font=SANS, font_size=20, color=GOLD).move_to([2.85, pt(0, 0.5)[1], 0])
        self.play(FadeIn(stage), Create(line5), FadeIn(l5), run_time=0.7)

        n_trk = ValueTracker(5.0)
        def get_freq():
            k = int(round(n_trk.get_value()))
            step = max(1, k // 120)
            idxs = list(range(1, k + 1, step))
            if idxs[-1] != k: idxs.append(k)
            pts = [pt(i, freqs[i - 1]) for i in idxs]
            g = VGroup()
            g.add(VMobject(color=CYAN, stroke_width=3.5).set_points_as_corners(pts))
            g.add(Dot(pts[-1], radius=0.085, color=WHITE))
            t = Text(f"n = {k:3d} lần  →  Tần suất Ngửa = {freqs[k-1]:.3f}", font=SANS, font_size=25, color=CYAN).move_to([0, -2.55, 0])
            g.add(t)
            return g

        f_vis = always_redraw(get_freq)
        self.add(f_vis)
        self.play(n_trk.animate.set_value(N_FLIPS), run_time=5.5, rate_func=linear)
        self.wait(0.6)

        # Part 2: 1936 Literary Digest Sampling Bias card
        card = RoundedRectangle(width=7.9, height=2.95, corner_radius=0.26, color=CORAL, fill_color="#220d14", fill_opacity=0.94, stroke_width=2.5).move_to([0, -4.75, 0])
        h = Text("CẠM BẪY 1936: 2.4 TRIỆU PHIẾU VẪN ĐOÁN SAI!", font=SANS, font_size=23, color=CORAL).move_to([0, -3.72, 0])
        if h.width > 7.3: h.scale_to_fit_width(7.3)
        b = Text(
            "Literary Digest khảo sát danh bạ điện thoại & xe hơi:\n"
            "• Dự đoán: Landon 57% thắng   |   Thực tế: Roosevelt 61%!\n"
            "Mẫu lớn KHÔNG cứu được thiên kiến chọn mẫu (Sampling Bias).",
            font=SANS, font_size=21, color=WHITE, line_spacing=1.3
        ).move_to([0, -4.95, 0])
        if b.width > 7.3: b.scale_to_fit_width(7.3)
        self.play(FadeIn(card, shift=UP * 0.2), FadeIn(h), FadeIn(b), run_time=1.0)
        self.wait(2.8)
