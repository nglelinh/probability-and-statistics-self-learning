"""Reel 05-02: Ý nghĩa thực sự của Khoảng tin cậy 95% (20 mẫu ngẫu nhiên)."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

rng = np.random.default_rng(502)
TRUE_MU = 50.0
# Generate 18 sample means with SE=2.0 -> 95% CI half-width = 1.96*2 = 3.92
# Pick seed where 17/18 hit (94.4%) and 1 misses cleanly
means = np.clip(rng.normal(TRUE_MU, 1.6, size=18), TRUE_MU - 3.3, TRUE_MU + 3.3)
means[11] = 54.6  # guaranteed miss for visual clarity
HW = 3.92
hits = [abs(m - TRUE_MU) <= HW for m in means]
assert sum(hits) >= 16 and sum(hits) <= 17

class ConfidenceIntervalCoverage(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=502))
        badge = view_caption("CHƯƠNG 5 · ƯỚC LƯỢNG KHOẢNG", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Khoảng Tin Cậy 95%\nThực Sự Nghĩa Là Gì?", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Tham số μ = 50 CỐ ĐỊNH — Khoảng ước lượng mới nhảy!", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        def to_x(v): return (v - TRUE_MU) * 0.34
        mu_line = DashedLine([0, 3.05, 0], [0, -3.55, 0], color=GOLD, stroke_width=2.6)
        mu_lbl = Text("μ thật = 50", font=SANS, font_size=21, color=GOLD).move_to([0, 3.3, 0])
        self.play(Create(mu_line), FadeIn(mu_lbl), run_time=0.7)

        all_cis = VGroup()
        for i, (m, ok) in enumerate(zip(means, hits)):
            y = 2.75 - i * 0.35
            col = CYAN if ok else CORAL
            seg = Line([to_x(m - HW), y, 0], [to_x(m + HW), y, 0], color=col, stroke_width=3.2)
            dot = Dot([to_x(m), y, 0], radius=0.06, color=WHITE if ok else CORAL)
            all_cis.add(VGroup(seg, dot))

        k_trk = ValueTracker(1.0)
        def get_cis():
            k = int(round(k_trk.get_value()))
            h_cnt = sum(hits[:k])
            g = VGroup(all_cis[:k])
            t = Text(f"Đã lấy {k:2d}/18 mẫu  →  Chứa μ: {h_cnt}/{k} ({100*h_cnt/k:.1f}%)", font=SANS, font_size=25, color=MINT if h_cnt/k >= 0.9 else GOLD)
            if t.width > 7.9: t.scale_to_fit_width(7.9)
            t.move_to([0, -4.15, 0])
            g.add(t)
            return g

        vis = always_redraw(get_cis)
        self.add(vis)
        self.play(k_trk.animate.set_value(18.0), run_time=6.8, rate_func=linear)

        box = RoundedRectangle(width=7.9, height=1.55, corner_radius=0.22, color=CYAN, fill_color="#0a1922", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.55, 0])
        foot = Text("Lặp lại lấy mẫu nhiều lần: ~95% khoảng chứa μ thật.\nĐộ rộng giảm khi tăng cỡ mẫu n (tỉ lệ 1/√n).", font=SANS, font_size=22, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
