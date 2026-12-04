"""Reel 05-03: Empirical Bayes cứu hệ thống xếp hạng khỏi bẫy 1/1 = 100%."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Prior Beta(8, 2) -> mean 80%. Item A: 1/1 -> raw 100%, EB = (1+8)/(1+10) = 81.8%
# Item B: 45/50 -> raw 90%, EB = (45+8)/(50+10) = 88.3% -> B wins!
raw_a, raw_b = 1.0, 0.90
eb_a, eb_b = 9.0 / 11.0, 53.0 / 60.0
assert raw_a > raw_b and eb_b > eb_a

class EmpiricalBayesRanking(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=503))
        badge = view_caption("CHƯƠNG 5 · ƯỚC LƯỢNG TRONG ML HIỆN ĐẠI", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Empirical Bayes:\nThoát Bẫy '1/1 = 100%'", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Shop A: 1/1 sao (100%)   vs   Shop B: 45/50 sao (90%)", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.7)

        t_trk = ValueTracker(0.0)
        def get_bars():
            t = t_trk.get_value()  # 0 = MLE raw, 1 = Empirical Bayes Beta(8, 2)
            pa = (1.0 - t) * raw_a + t * eb_a
            pb = (1.0 - t) * raw_b + t * eb_b
            prior_n = 10.0 * t

            g = VGroup()
            mode = "Xếp hạng thô (MLE)" if t < 0.25 else ("Đang co về tiên nghiệm Beta(8, 2)..." if t < 0.85 else "Empirical Bayes (Hậu nghiệm)")
            g.add(Text(mode, font=SANS, font_size=26, color=GOLD).move_to([0, 2.75, 0]))

            w_max = 6.2
            # Shop A
            la = Text(f"Shop A (1/1 đánh giá):  {pa*100:.1f}%", font=SANS, font_size=24, color=CORAL if pb > pa else GOLD).move_to([0, 1.55, 0])
            bga = RoundedRectangle(width=w_max, height=0.62, corner_radius=0.14, color=CORAL, fill_color="#220d14", fill_opacity=0.9, stroke_width=1.8).move_to([0, 0.80, 0])
            ba = RoundedRectangle(width=max(0.2, pa * (w_max - 0.16)), height=0.44, corner_radius=0.10, fill_color=CORAL, fill_opacity=0.9, stroke_width=0).move_to(bga.get_center()).align_to(bga, LEFT).shift(RIGHT * 0.08)

            # Shop B
            lb = Text(f"Shop B (45/50 đánh giá):  {pb*100:.1f}%", font=SANS, font_size=24, color=MINT if pb > pa else CYAN).move_to([0, -0.55, 0])
            bgb = RoundedRectangle(width=w_max, height=0.62, corner_radius=0.14, color=MINT, fill_color="#09211b", fill_opacity=0.9, stroke_width=1.8).move_to([0, -1.30, 0])
            bb = RoundedRectangle(width=max(0.2, pb * (w_max - 0.16)), height=0.44, corner_radius=0.10, fill_color=MINT, fill_opacity=0.9, stroke_width=0).move_to(bgb.get_center()).align_to(bgb, LEFT).shift(RIGHT * 0.08)

            # Prior line at 80%
            px = bga.get_left()[0] + 0.08 + 0.80 * (w_max - 0.16)
            pline = DashedLine([px, 1.95, 0], [px, -1.85, 0], color=LAVENDER, stroke_width=2.2)
            plbl = Text("Prior = 80%", font=SANS, font_size=19, color=LAVENDER).move_to([px, -2.15, 0])

            winner = "Top 1: Shop A (dễ lừa!)" if pa > pb else "Top 1: Shop B (đáng tin cậy!)"
            w_col = CORAL if pa > pb else MINT
            wt = Text(winner, font=SANS, font_size=29, color=w_col).move_to([0, -3.35, 0])
            g.add(la, bga, ba, lb, bgb, bb, pline, plbl, wt)
            return g

        vis = always_redraw(get_bars)
        self.add(vis)
        self.wait(1.2)
        self.play(t_trk.animate.set_value(1.0), run_time=5.5, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.55, corner_radius=0.22, color=CYAN, fill_color="#0a1922", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.25, 0])
        foot = Text("p̂_EB = (k + α₀) / (n + α₀ + β₀)\nÍt dữ liệu → co mạnh về trung bình chung; nhiều dữ liệu → tin dữ liệu!", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
