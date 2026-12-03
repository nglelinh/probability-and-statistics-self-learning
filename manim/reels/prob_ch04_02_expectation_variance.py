"""Reel 04-02: Kỳ vọng là điểm tựa trọng tâm, Phương sai là độ tỏa."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# 4 equal weights at {-d, -d/2, +d/2, +d} -> E[X]=0 always, Var(X) = 0.625 * d^2
assert abs(0.25 * (2 * 2.0**2 + 2 * 1.0**2) - 2.5) < 1e-6

class ExpectationVarianceFulcrum(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=402))
        badge = view_caption("CHƯƠNG 4 · KỲ VỌNG & PHƯƠNG SAI", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Kỳ Vọng (Điểm Tựa)\n& Phương Sai (Độ Tỏa)", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Cùng E[X] = 0 nhưng rủi ro Var(X) tăng theo bình phương khoảng cách", color=TEAL, size=23, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        beam_y = 0.85
        beam = Line([-3.6, beam_y, 0], [3.6, beam_y, 0], color=WHITE, stroke_width=5.0)
        fulcrum = Polygon([0, beam_y - 0.05, 0], [-0.45, beam_y - 0.85, 0], [0.45, beam_y - 0.85, 0], color=GOLD, fill_color=GOLD, fill_opacity=0.85)
        flbl = Text("E[X] = 0 (Trọng tâm)", font=SANS, font_size=22, color=GOLD).move_to([0, beam_y - 1.25, 0])
        self.play(Create(beam), FadeIn(fulcrum), FadeIn(flbl), run_time=0.9)

        d_trk = ValueTracker(0.6)
        def get_masses():
            d = d_trk.get_value()
            var_val = 0.625 * d * d
            sd_val = var_val ** 0.5
            g = VGroup()
            positions = [-d, -0.5 * d, 0.5 * d, d]
            for p in positions:
                px = p * 1.05
                box = RoundedRectangle(width=0.48, height=0.68, corner_radius=0.08, color=CYAN, fill_color=CYAN, fill_opacity=0.85, stroke_width=1.8).move_to([px, beam_y + 0.38, 0])
                g.add(box)
            # Span bracket
            span_l = Line([-d * 1.05, beam_y + 1.05, 0], [d * 1.05, beam_y + 1.05, 0], color=PINK, stroke_width=3.0)
            g.add(span_l)
            # Live variance bar
            txt = Text(f"Khoảng cách d = {d:.2f}  →  Var(X) = {var_val:.2f}  |  SD = {sd_val:.2f}", font=SANS, font_size=25, color=PINK)
            if txt.width > 7.9: txt.scale_to_fit_width(7.9)
            txt.move_to([0, -1.85, 0])
            bg = RoundedRectangle(width=6.8, height=0.46, corner_radius=0.14, color=TEAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.6).move_to([0, -2.65, 0])
            w = max(0.2, min(1.0, var_val / 6.5) * 6.6)
            bar = RoundedRectangle(width=w, height=0.30, corner_radius=0.10, fill_color=PINK, fill_opacity=0.92, stroke_width=0).move_to(bg.get_center()).align_to(bg, LEFT).shift(RIGHT * 0.1)
            g.add(txt, bg, bar)
            return g

        masses = always_redraw(get_masses)
        self.add(masses)
        self.play(d_trk.animate.set_value(3.1), run_time=6.5, rate_func=smooth)
        self.wait(0.6)

        box = RoundedRectangle(width=7.9, height=1.85, corner_radius=0.24, color=CYAN, fill_color="#0a1922", fill_opacity=0.95, stroke_width=2.4).move_to([0, -4.75, 0])
        form = Text("E[aX + b] = a·E[X] + b\nVar(aX + b) = a²·Var(X)   (dịch chuyển b không đổi độ tỏa!)", font=SANS, font_size=22, color=WHITE, line_spacing=1.3)
        if form.width > 7.3: form.scale_to_fit_width(7.3)
        form.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(form), run_time=0.8)
        self.wait(2.5)
