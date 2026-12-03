"""Reel 01-08: Conformal Prediction — Khoảng dự đoán có bảo chứng phân phối-tự-do."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Exact 9 calibration residuals sorted
RESIDUALS = [0.4, 1.7, 0.2, 1.1, 2.3, 0.8, 1.5, 0.6, 1.9]
SORTED_R = sorted(RESIDUALS)
# For n=9, alpha=0.2 -> k = ceil((9+1)*(1-0.2)) = ceil(8.0) = 8 -> 8th smallest = 1.9
k_idx = math.ceil((len(SORTED_R) + 1) * (1.0 - 0.2))
Q_HAT = SORTED_R[k_idx - 1]
assert k_idx == 8 and abs(Q_HAT - 1.9) < 1e-9

class ConformalPrediction(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=108))

        badge = view_caption("CHƯƠNG 1 · ỨNG DỤNG HIỆN ĐẠI", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Conformal Prediction\nBảo Chứng Độ Phủ 80%", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Không cần giả định phân phối chuẩn!", color=MINT, size=27, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.8)

        # Step 1: Animate sorting 9 calibration residuals
        step1 = view_caption("Bước 1: Sắp xếp 9 sai số hiệu chuẩn |yᵢ − ŷᵢ|", color=GOLD, size=25, y=2.85)
        self.play(FadeIn(step1), run_time=0.5)

        bars = VGroup()
        xs = np.linspace(-3.2, 3.2, 9)
        base_y = 0.05
        for i, r in enumerate(RESIDUALS):
            h = r * 0.92
            rect = RoundedRectangle(width=0.52, height=h, corner_radius=0.08, color=CYAN, fill_color=CYAN, fill_opacity=0.75, stroke_width=1.5)
            rect.move_to([xs[i], base_y + h / 2.0, 0])
            lbl = Text(f"{r:.1f}", font=SANS, font_size=18, color=WHITE).next_to(rect, UP, buff=0.08)
            bars.add(VGroup(rect, lbl))

        self.play(FadeIn(bars, shift=UP * 0.2), run_time=0.9)
        self.wait(0.8)

        # Animate bars moving to sorted positions
        order = np.argsort(RESIDUALS)
        anims = []
        for rank, orig_idx in enumerate(order):
            target_x = xs[rank]
            anims.append(bars[orig_idx].animate.shift(RIGHT * (target_x - xs[orig_idx])))
        self.play(*anims, run_time=1.8, rate_func=smooth)
        self.wait(0.5)

        # Highlight 8th bar (q_hat = 1.9)
        idx_q = int(order[k_idx - 1])
        q_bar = bars[idx_q]
        q_lbl = view_caption(f"Phân vị bậc k = ⌈(9+1)·0.8⌉ = 8  →  q̂ = {Q_HAT:.1f}", color=PINK, size=25, y=-0.65)
        self.play(q_bar[0].animate.set_color(PINK).set_fill(PINK, opacity=0.95), FadeIn(q_lbl), run_time=0.9)
        self.wait(1.0)

        # Step 2: Wrap glowing conformal prediction band [y_hat - q_hat, y_hat + q_hat]
        stage = make_projection_stage(size=4.6, center_y=-3.55, grid_n=6, active_edges=("bottom", "left"))
        gx = np.linspace(0.0, 1.0, 60)
        cy = -3.55

        def spt(x, y):
            px = -2.0 + x * 4.0
            py = cy + y * 0.48
            return np.array([px, py, 0.0])

        y_hat = lambda x: 0.6 * np.sin(2.5 * np.pi * x)
        band_trk = ValueTracker(0.05)

        def get_band():
            q = band_trk.get_value()
            up_pts = [spt(x, y_hat(x) + q) for x in gx]
            lo_pts = [spt(x, y_hat(x) - q) for x in reversed(gx)]
            poly = Polygon(*(up_pts + lo_pts), fill_color=PINK, fill_opacity=0.22, stroke_width=0)
            mid = VMobject(color=CYAN, stroke_width=3.5).set_points_smoothly([spt(x, y_hat(x)) for x in gx])
            u_line = VMobject(color=PINK, stroke_width=2.2).set_points_smoothly(up_pts)
            l_line = VMobject(color=PINK, stroke_width=2.2).set_points_smoothly(list(reversed(lo_pts)))
            return VGroup(poly, mid, u_line, l_line)

        band_vis = always_redraw(get_band)
        self.play(FadeIn(stage), run_time=0.6)
        self.add(band_vis)
        self.play(band_trk.animate.set_value(Q_HAT), run_time=2.8, rate_func=smooth)

        foot = view_caption("P(Y_new ∈ [ŷ − q̂, ŷ + q̂]) ≥ 1 − α = 80%  (hữu hạn mẫu!)", color=MINT, size=24, y=-6.25)
        self.play(FadeIn(foot), run_time=0.7)
        self.wait(2.5)
