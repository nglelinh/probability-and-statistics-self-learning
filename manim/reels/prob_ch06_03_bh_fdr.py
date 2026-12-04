"""Reel 06-03: Đa kiểm định — Benjamini-Hochberg (FDR) vs Bonferroni."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# 5 sorted p-values, q = 0.05
PS = [0.004, 0.015, 0.028, 0.090, 0.420]
M = 5
Q = 0.05
BONF = Q / M  # 0.01
BH_THRS = [(i + 1) / M * Q for i in range(M)]  # 0.01, 0.02, 0.03, 0.04, 0.05
assert sum(p <= BONF for p in PS) == 1
assert sum(p <= t for p, t in zip(PS, BH_THRS)) == 3

class BenjaminiHochbergFDR(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=603))
        badge = view_caption("CHƯƠNG 6 · ĐA KIỂM ĐỊNH QUY MÔ LỚN", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Benjamini–Hochberg (FDR)\nvs Bonferroni", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("5 thí nghiệm A/B với α = 0.05: giữ sức mạnh kiểm định!", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=5, active_edges=("bottom", "left"))
        # x: rank i = 1..5, y: p in [0, 0.12] (cap 0.42 at top for visibility)
        def pt(i, p):
            px = -2.2 + ((i - 1) / 4.0) * 4.4
            py = -2.05 + (min(p, 0.11) / 0.11) * 4.6
            return np.array([px, py, 0.0])

        bonf_line = DashedLine(pt(1, BONF), pt(5, BONF), color=CORAL, stroke_width=2.5)
        bonf_lbl = Text("Bonferroni: α/5 = 0.01", font=SANS, font_size=19, color=CORAL).move_to([1.1, pt(5, BONF)[1] - 0.30, 0])

        bh_line = Line(pt(1, BH_THRS[0]), pt(5, BH_THRS[-1]), color=MINT, stroke_width=3.5)
        bh_lbl = Text("Đường BH: (i/5)·0.05", font=SANS, font_size=19, color=MINT).move_to([1.05, pt(5, BH_THRS[-1])[1] + 0.32, 0])

        self.play(FadeIn(stage), Create(bonf_line), FadeIn(bonf_lbl), Create(bh_line), FadeIn(bh_lbl), run_time=1.1)

        dots_g = VGroup()
        for i, p in enumerate(PS, 1):
            col = MINT if i <= 3 else GREY_B
            pos = pt(i, p)
            d = VGroup(
                Dot(pos, radius=0.14, color=col).set_opacity(0.35),
                Dot(pos, radius=0.08, color=col),
                Text(f"p₍{i}₎={p:.3f}", font=SANS, font_size=18, color=WHITE).next_to(Dot(pos), UP if i != 3 else DOWN, buff=0.14)
            )
            dots_g.add(d)

        for d in dots_g:
            self.play(FadeIn(d, scale=0.8), run_time=0.75)

        c1 = RoundedRectangle(width=3.7, height=1.65, corner_radius=0.2, color=CORAL, fill_color="#220d14", fill_opacity=0.92, stroke_width=2.0).move_to([-1.95, -3.75, 0])
        t1 = Text("Bonferroni\nBác bỏ: 1/5\nQuá khắt khe!", font=SANS, font_size=22, color=CORAL, line_spacing=1.25).move_to(c1.get_center())
        c2 = RoundedRectangle(width=3.7, height=1.65, corner_radius=0.2, color=MINT, fill_color="#09211b", fill_opacity=0.92, stroke_width=2.0).move_to([1.95, -3.75, 0])
        t2 = Text("Benjamini–Hochberg\nBác bỏ: 3/5\nKiểm soát FDR ≤ 5%", font=SANS, font_size=22, color=MINT, line_spacing=1.25).move_to(c2.get_center())
        self.play(FadeIn(c1), FadeIn(t1), FadeIn(c2), FadeIn(t2), run_time=0.9)

        foot = view_caption("A/B quy mô lớn: dùng BH (FDR) thay vì Bonferroni!", color=GOLD, size=24, y=-5.45)
        self.play(FadeIn(foot), run_time=0.6)
        self.wait(2.5)
