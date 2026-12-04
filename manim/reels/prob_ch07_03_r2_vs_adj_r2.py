"""Reel 07-03: Biến rác đánh lừa R² nhưng bị Adjusted R² vạch mặt."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Real simulation: n=25, true y = 2*x1 - 1.5*x2 + eps, add 10 pure noise features
rng = np.random.default_rng(15)
N = 25
X_all = rng.normal(0, 1, size=(N, 12))
y = 2.0 * X_all[:, 0] - 1.5 * X_all[:, 1] + rng.normal(0, 1.4, size=N)
sst = float(np.sum((y - np.mean(y))**2))
R2S, ADJ_R2S = [], []
for p in range(1, 13):
    Xp = np.column_stack([np.ones(N), X_all[:, :p]])
    beta = np.linalg.lstsq(Xp, y, rcond=None)[0]
    sse = float(np.sum((y - Xp @ beta)**2))
    r2 = 1.0 - sse / sst
    adj = 1.0 - (1.0 - r2) * (N - 1) / (N - p - 1)
    R2S.append(r2)
    ADJ_R2S.append(adj)
assert R2S[-1] > R2S[1] and ADJ_R2S[1] > ADJ_R2S[-1]

class R2vsAdjustedR2(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=703))
        badge = view_caption("CHƯƠNG 7 · ĐÁNH GIÁ MÔ HÌNH OLS", color=GOLD, size=24, y=6.65)
        title = gradient_serif("R² vs Adjusted R²:\nVạch Mặt Biến Rác", size=48, colors=(CORAL, GOLD, MINT), y=5.35)
        sub = view_caption("Chỉ 2 biến thật — thêm dần 10 biến nhiễu ngẫu nhiên", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("bottom", "left"))
        def pt(p, val):
            px = -2.3 + ((p - 1) / 11.0) * 4.6
            py = -2.05 + (max(0.25, min(0.95, val)) - 0.25) / 0.70 * 4.6
            return np.array([px, py, 0.0])

        lbl_x = Text("Số biến p (1 → 12; từ p = 3 trở đi là biến RÁC!)", font=SANS, font_size=20, color=TEAL).move_to([0, -2.65, 0])
        v2 = DashedLine(pt(2, 0.25), pt(2, 0.95), color=GOLD, stroke_width=2.0)
        v2_l = Text("p=2 thật", font=SANS, font_size=18, color=GOLD).move_to([pt(2, 0.95)[0] + 0.55, 2.45, 0])
        self.play(FadeIn(stage), FadeIn(lbl_x), Create(v2), FadeIn(v2_l), run_time=0.8)

        p_trk = ValueTracker(1.0)
        def get_curves():
            pm = int(round(p_trk.get_value()))
            g = VGroup()
            pts_r = [pt(k, R2S[k - 1]) for k in range(1, pm + 1)]
            pts_a = [pt(k, ADJ_R2S[k - 1]) for k in range(1, pm + 1)]
            if len(pts_r) >= 2:
                g.add(VMobject(color=CORAL, stroke_width=4.0).set_points_as_corners(pts_r))
                g.add(VMobject(color=MINT, stroke_width=4.0).set_points_as_corners(pts_a))
            g.add(Dot(pts_r[-1], radius=0.09, color=CORAL))
            g.add(Dot(pts_a[-1], radius=0.09, color=MINT))
            t1 = Text(f"p = {pm:2d} biến  |  R² = {R2S[pm-1]:.3f} (tăng ảo!)", font=SANS, font_size=24, color=CORAL).move_to([0, -3.55, 0])
            t2 = Text(f"Adjusted R² = {ADJ_R2S[pm-1]:.3f}  ({'Đạt đỉnh!' if pm == 2 else ('Đang tụt!' if pm > 2 else '')})", font=SANS, font_size=25, color=MINT).move_to([0, -4.2, 0])
            g.add(t1, t2)
            return g

        vis = always_redraw(get_curves)
        self.add(vis)
        self.play(p_trk.animate.set_value(12.0), run_time=7.0, rate_func=linear)

        box = RoundedRectangle(width=7.9, height=1.45, corner_radius=0.22, color=MINT, fill_color="#09211b", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.65, 0])
        foot = Text("R²_adj = 1 − (1 − R²)·(n − 1)/(n − p − 1)\nPhạt bậc tự do khi thêm biến không thực sự giảm sai số!", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
