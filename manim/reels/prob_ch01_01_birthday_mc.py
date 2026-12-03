"""Reel 01-01: Bài toán Sinh nhật & Ước lượng pi bằng Monte Carlo."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Verified math
def p_match(n):
    p_no = 1.0
    for k in range(n):
        p_no *= (365 - k) / 365.0
    return 1.0 - p_no

assert abs(p_match(23) - 0.507297) < 1e-4
assert abs(p_match(50) - 0.970374) < 1e-4

class BirthdayMonteCarlo(Scene):
    def construct(self):
        stars = make_starfield(80, seed=101)
        self.add(stars)

        # Opening header
        badge = view_caption("CHƯƠNG 1 · THỐNG KÊ TÍNH TOÁN", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Nghịch lý Sinh nhật\n& Monte Carlo", size=50, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Khi mô phỏng đánh bại trực giác", color=TEAL, size=28, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.8)

        # Part 1: Birthday curve sweeping n = 1..60
        stage = make_projection_stage(size=5.4, center_y=0.05, grid_n=6, active_edges=("bottom", "left"))
        x0, x1 = -2.4, 2.4
        y0, y1 = -2.35, 2.45

        def to_pt(n, p):
            px = x0 + (n / 60.0) * (x1 - x0)
            py = y0 + p * (y1 - y0)
            return np.array([px, py, 0.0])

        lbl_x = Text("Số người n (0 → 60)", font=SANS, font_size=22, color=TEAL).move_to([0, -2.95, 0])
        lbl_y = Text("P(trùng)", font=SANS, font_size=22, color=GOLD).move_to([-1.65, 2.95, 0])
        line_50 = DashedLine(to_pt(0, 0.5), to_pt(60, 0.5), color=GOLD, stroke_width=2.0, stroke_opacity=0.65)
        lbl_50 = Text("50%", font=SANS, font_size=20, color=GOLD).move_to([2.95, to_pt(0, 0.5)[1], 0])

        n_trk = ValueTracker(2.0)

        def get_curve():
            n_max = int(round(n_trk.get_value()))
            pts = [to_pt(k, p_match(k)) for k in range(1, max(2, n_max) + 1)]
            g = VGroup()
            g.add(VMobject(color=CYAN, stroke_width=8, stroke_opacity=0.22).set_points_smoothly(pts))
            g.add(VMobject(color=CYAN, stroke_width=4).set_points_smoothly(pts))
            tip = pts[-1]
            p_now = p_match(n_max)
            col = PINK if p_now >= 0.5 else GOLD
            g.add(Dot(tip, radius=0.14, color=col).set_opacity(0.35))
            g.add(Dot(tip, radius=0.075, color=WHITE))
            return g

        def get_readout():
            n_now = int(round(n_trk.get_value()))
            p_now = p_match(n_now) * 100.0
            col = PINK if p_now >= 50.0 else CYAN
            t = Text(f"n = {n_now:2d} người  →  P(trùng) = {p_now:5.1f}%", font=SANS, font_size=30, color=col)
            if t.width > 7.8:
                t.scale_to_fit_width(7.8)
            return t.move_to([0, -4.15, 0])

        curve = always_redraw(get_curve)
        readout = always_redraw(get_readout)
        note1 = view_caption("Chỉ 23 người đã vượt mốc 50.7%!", color=MINT, size=27, y=-5.15)

        self.play(FadeIn(stage), FadeIn(lbl_x), FadeIn(lbl_y), Create(line_50), FadeIn(lbl_50), run_time=0.8)
        self.add(curve, readout)
        self.play(n_trk.animate.set_value(23.0), run_time=4.2, rate_func=linear)
        self.play(FadeIn(note1, shift=UP * 0.15), run_time=0.5)
        self.wait(1.0)
        self.play(n_trk.animate.set_value(55.0), run_time=3.5, rate_func=linear)
        self.wait(0.8)

        # Transition to Part 2: Monte Carlo pi estimation
        self.play(*[FadeOut(m) for m in [stage, lbl_x, lbl_y, line_50, lbl_50, curve, readout, note1, sub]], run_time=0.6)

        sub2 = view_caption("Mô phỏng Monte Carlo ước lượng π", color=GOLD, size=28, y=3.95)
        sq = Square(side_length=4.6, color=TEAL, fill_color="#071f24", fill_opacity=0.92, stroke_width=3.0).move_to([0, 0.35, 0])
        bl = sq.get_corner(DL)
        arc = Arc(radius=4.6, start_angle=0, angle=PI / 2, arc_center=bl, color=CYAN, stroke_width=4.0)

        self.play(FadeIn(sub2), FadeIn(sq), Create(arc), run_time=0.8)

        rng = np.random.default_rng(2026)
        N_TOT = 220
        xs = rng.uniform(0, 1, N_TOT)
        ys = rng.uniform(0, 1, N_TOT)
        inside = (xs * xs + ys * ys) <= 1.0
        dots_all = VGroup()
        for x, y, ins in zip(xs, ys, inside):
            pos = bl + RIGHT * (x * 4.6) + UP * (y * 4.6)
            dots_all.add(Dot(pos, radius=0.048, color=CYAN if ins else CORAL).set_opacity(0.85))

        k_trk = ValueTracker(1.0)
        def get_dots():
            k = int(round(k_trk.get_value()))
            return dots_all[:k]

        def get_pi_txt():
            k = max(1, int(round(k_trk.get_value())))
            cnt = int(np.sum(inside[:k]))
            est = 4.0 * cnt / k
            t = Text(f"N = {k:3d} điểm  →  π̂ = 4·({cnt}/{k}) = {est:.3f}", font=SANS, font_size=28, color=GOLD)
            if t.width > 7.9:
                t.scale_to_fit_width(7.9)
            return t.move_to([0, -3.1, 0])

        live_dots = always_redraw(get_dots)
        pi_txt = always_redraw(get_pi_txt)
        self.add(live_dots, pi_txt)
        self.play(k_trk.animate.set_value(N_TOT), run_time=7.5, rate_func=linear)

        # Closing formula card
        box = RoundedRectangle(width=7.8, height=1.75, corner_radius=0.25, color=CYAN, fill_color="#0a1922", fill_opacity=0.95, stroke_width=2.5).move_to([0, -5.05, 0])
        form = Text("Luật Số Lớn:  X̄ₙ → E[X]  khi n → ∞\nMô phỏng biến bài toán khó thành đếm trực quan", font=SANS, font_size=24, color=WHITE, line_spacing=1.25)
        if form.width > 7.2:
            form.scale_to_fit_width(7.2)
        form.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(form), run_time=0.8)
        self.wait(2.5)
