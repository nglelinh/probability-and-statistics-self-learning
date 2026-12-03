"""Reel 01-03: Đường mức, Gradient và Hạ độ dốc (Gradient Descent)."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# f(x, y) = x^2 + 3 y^2, grad = (2x, 6y), eta = 0.22
def f_val(x, y): return x*x + 3.0*y*y
def grad(x, y): return (2.0*x, 6.0*y)

traj = [(2.4, 1.35)]
eta = 0.22
for _ in range(12):
    x, y = traj[-1]
    gx, gy = grad(x, y)
    traj.append((x - eta * gx, y - eta * gy))
assert f_val(*traj[-1]) < 0.05

class GradientHessianGD(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=103))

        badge = view_caption("CHƯƠNG 1 · GIẢI TÍCH ĐA BIẾN", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Gradient & Hạ Độ Dốc\ntrên Đường Mức", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("f(x, y) = x² + 3y²  ·  ∇f vuông góc đường mức", color=TEAL, size=26, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.7)

        stage = make_projection_stage(size=5.4, center_y=0.25, grid_n=6, active_edges=("top", "right"))
        scale = 0.92
        cy = 0.25

        def to_s(x, y):
            return np.array([x * scale, cy + y * scale, 0.0])

        # Draw elliptical level curves f(x, y) = c
        contours = VGroup()
        for c, op in [(0.4, 0.55), (1.2, 0.48), (2.5, 0.42), (4.5, 0.36), (7.5, 0.30), (11.5, 0.24)]:
            a = math.sqrt(c)
            b = math.sqrt(c / 3.0)
            ts = np.linspace(0, 2 * math.pi, 80)
            pts = [to_s(a * math.cos(t), b * math.sin(t)) for t in ts]
            contours.add(VMobject(color=TEAL, stroke_width=2.0, stroke_opacity=op).set_points_smoothly(pts))

        min_dot = Dot(to_s(0, 0), radius=0.08, color=MINT)
        min_lbl = Text("min (0,0)", font=SANS, font_size=18, color=MINT).next_to(min_dot, DOWN, buff=0.12)

        self.play(FadeIn(stage), Create(contours), FadeIn(min_dot), FadeIn(min_lbl), run_time=1.2)

        step_trk = ValueTracker(0.0)

        def interp_pos(s):
            idx = min(len(traj) - 2, int(math.floor(s)))
            frac = s - idx
            x0, y0 = traj[idx]
            x1, y1 = traj[idx + 1]
            return x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)

        def get_gd():
            s = step_trk.get_value()
            xc, yc = interp_pos(s)
            g = VGroup()
            # path so far
            k_full = int(math.floor(s))
            path_pts = [to_s(*traj[i]) for i in range(k_full + 1)] + [to_s(xc, yc)]
            if len(path_pts) >= 2:
                g.add(VMobject(color=GOLD, stroke_width=3.5).set_points_as_corners(path_pts))
            # negative gradient arrow (-grad normalized for visibility)
            gx, gy = grad(xc, yc)
            gn = math.hypot(gx, gy)
            if gn > 0.15:
                ux, uy = -gx / gn, -gy / gn
                arr_len = min(1.05, 0.22 * gn)
                p0 = to_s(xc, yc)
                p1 = p0 + np.array([ux * arr_len, uy * arr_len, 0.0])
                g.add(Arrow(p0, p1, buff=0, color=PINK, stroke_width=4.5, max_tip_length_to_length_ratio=0.35))
            p_cur = to_s(xc, yc)
            g.add(Dot(p_cur, radius=0.16, color=CYAN).set_opacity(0.35))
            g.add(Dot(p_cur, radius=0.085, color=WHITE))
            return g

        def get_loss_bar():
            s = step_trk.get_value()
            xc, yc = interp_pos(s)
            fv = f_val(xc, yc)
            k = int(round(s))
            txt = Text(f"Bước k = {k:2d}  |  (x, y) = ({xc:.2f}, {yc:.2f})  |  f = {fv:.2f}", font=SANS, font_size=24, color=GOLD)
            if txt.width > 7.9:
                txt.scale_to_fit_width(7.9)
            txt.move_to([0, -3.15, 0])
            # Progress bar of loss
            bg = RoundedRectangle(width=6.6, height=0.36, corner_radius=0.12, color=TEAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.5).move_to([0, -3.85, 0])
            ratio = max(0.02, min(1.0, fv / f_val(*traj[0])))
            bar = RoundedRectangle(width=max(0.15, 6.4 * ratio), height=0.22, corner_radius=0.08, fill_color=PINK, fill_opacity=0.9, stroke_width=0)
            bar.move_to(bg.get_center()).align_to(bg, LEFT).shift(RIGHT * 0.1)
            return VGroup(txt, bg, bar)

        gd_vis = always_redraw(get_gd)
        loss_vis = always_redraw(get_loss_bar)
        self.add(gd_vis, loss_vis)
        self.play(step_trk.animate.set_value(len(traj) - 1.0), run_time=9.5, rate_func=linear)
        self.wait(0.8)

        # Closing formula card
        box = RoundedRectangle(width=7.9, height=1.85, corner_radius=0.25, color=CYAN, fill_color="#0a1922", fill_opacity=0.95, stroke_width=2.5).move_to([0, -5.35, 0])
        form = Text("xₖ₊₁ = xₖ − η·∇f(xₖ)   |   H = diag(2, 6) ≻ 0\nHướng −∇f giảm nhanh nhất; Hessian lồi đảm bảo hội tụ", font=SANS, font_size=23, color=WHITE, line_spacing=1.25)
        if form.width > 7.3:
            form.scale_to_fit_width(7.3)
        form.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(form), run_time=0.8)
        self.wait(2.5)
