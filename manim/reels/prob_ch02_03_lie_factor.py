"""Reel 02-03: Biểu đồ cắt trục tung & Hệ số nói dối (Lie Factor)."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Real change: 95 -> 100 (+5.26%). Truncated y_min=90: visual heights 5 vs 10 (+100%). Lie Factor = 19.0!
real_pct = (100.0 - 95.0) / 95.0
vis_pct_90 = (10.0 - 5.0) / 5.0
lf_90 = vis_pct_90 / real_pct
assert abs(lf_90 - 19.0) < 1e-6

class LieFactorChart(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=203))
        badge = view_caption("CHƯƠNG 2 · TRỰC QUAN HÓA DỮ LIỆU", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Cạm Bẫy Cắt Trục Tung\n& Hệ Số Nói Dối", size=48, colors=(CORAL, GOLD, CYAN), y=5.35)
        sub = view_caption("Cùng 2 con số 95 và 100 (chênh thực chỉ +5.3%)", color=TEAL, size=25, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.7)

        ymin_trk = ValueTracker(0.0)
        base_y = -2.15
        max_h = 4.6

        def get_chart():
            ym = ymin_trk.get_value()
            span = max(10.0, 100.0 - ym)
            h_a = max(0.2, ((95.0 - ym) / span) * max_h)
            h_b = max(0.2, ((100.0 - ym) / span) * max_h)
            vis_pct = (h_b - h_a) / h_a
            lf = vis_pct / real_pct
            col_b = MINT if lf < 1.5 else (GOLD if lf < 5.0 else CORAL)

            g = VGroup()
            # Axes
            g.add(Line([-2.8, base_y, 0], [2.8, base_y, 0], color=TEAL, stroke_width=2.5))
            g.add(Line([-2.8, base_y, 0], [-2.8, base_y + max_h + 0.25, 0], color=TEAL, stroke_width=2.5))
            g.add(Text(f"y_min = {ym:.0f}", font=SANS, font_size=21, color=col_b).move_to([-2.95, base_y - 0.38, 0]))
            g.add(Text("100", font=SANS, font_size=20, color=TEAL).move_to([-3.25, base_y + max_h, 0]))

            # Bars
            ba = RoundedRectangle(width=1.45, height=h_a, corner_radius=0.10, color=CYAN, fill_color=CYAN, fill_opacity=0.82, stroke_width=2.0).move_to([-1.1, base_y + h_a / 2.0, 0])
            bb = RoundedRectangle(width=1.45, height=h_b, corner_radius=0.10, color=col_b, fill_color=col_b, fill_opacity=0.88, stroke_width=2.0).move_to([1.1, base_y + h_b / 2.0, 0])
            la = Text("A: 95", font=SANS, font_size=22, color=WHITE).next_to(ba, UP, buff=0.12)
            lb = Text("B: 100", font=SANS, font_size=22, color=WHITE).next_to(bb, UP, buff=0.12)

            # Readout
            r1 = Text(f"Chênh thị giác: +{vis_pct*100:.1f}%   (thực tế: +5.3%)", font=SANS, font_size=25, color=WHITE).move_to([0, -3.55, 0])
            r2 = Text(f"Lie Factor = {lf:.1f}×", font=SANS, font_size=34, color=col_b).move_to([0, -4.35, 0])
            g.add(ba, bb, la, lb, r1, r2)
            return g

        chart = always_redraw(get_chart)
        self.add(chart)
        self.wait(1.3)
        self.play(ymin_trk.animate.set_value(90.0), run_time=6.5, rate_func=smooth)
        self.wait(1.2)

        box = RoundedRectangle(width=7.9, height=1.45, corner_radius=0.22, color=GOLD, fill_color="#1a1407", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.75, 0])
        foot = Text("Edward Tufte: Biểu đồ cột PHẢI bắt đầu từ 0!\nLie Factor chuẩn nên nằm trong [0.95, 1.05]", font=SANS, font_size=22, color=WHITE, line_spacing=1.25)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
