"""Reel 07-02: Ý nghĩa hình học của OLS — Phép chiếu trực giao xuống Col(X)."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

class OLSOrthogonalProjection(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=702))
        badge = view_caption("CHƯƠNG 7 · HÌNH HỌC MA TRẬN OLS", color=GOLD, size=24, y=6.65)
        title = gradient_serif("OLS Là Phép Chiếu\nTrực Giao Xuống Col(X)", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Tìm ŷ = Xβ̂ gần y nhất ⇔ phần dư e ⊥ Col(X)", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        # Draw tilted subspace plane Col(X)
        plane = Polygon([-3.5, -1.35, 0], [1.9, -2.15, 0], [3.6, -0.35, 0], [-1.8, 0.45, 0],
                        color=TEAL, fill_color="#071f24", fill_opacity=0.88, stroke_width=2.2)
        pl_lbl = Text("Không gian cột Col(X)", font=SANS, font_size=22, color=TEAL).move_to([1.65, -1.65, 0])
        origin = np.array([-1.6, -0.95, 0.0])
        y_tip = np.array([0.85, 2.35, 0.0])
        yhat_opt = np.array([0.85, -0.95, 0.0])  # orthogonal projection on horizontal line in plane

        vec_y = Arrow(origin, y_tip, buff=0, color=GOLD, stroke_width=5.0)
        lbl_y = Text("y (dữ liệu thật)", font=SANS, font_size=23, color=GOLD).next_to(y_tip, UP, buff=0.12)

        self.play(FadeIn(plane), FadeIn(pl_lbl), GrowArrow(vec_y), FadeIn(lbl_y), run_time=1.1)

        # Animate candidate Xβ sliding along Col(X) until |y - Xβ| is minimized (perpendicular!)
        x_trk = ValueTracker(-0.55)
        def get_proj():
            cx = x_trk.get_value()
            cand = np.array([cx, -0.95, 0.0])
            dist = float(np.linalg.norm(y_tip - cand))
            is_perp = abs(cx - 0.85) < 0.05
            col = MINT if is_perp else CORAL
            g = VGroup()
            g.add(Arrow(origin, cand, buff=0, color=CYAN, stroke_width=4.5))
            g.add(Arrow(cand, y_tip, buff=0, color=col, stroke_width=4.0))
            if is_perp:
                sq = Square(side_length=0.32, color=MINT, stroke_width=2.5).move_to(cand + np.array([-0.16, 0.16, 0]))
                g.add(sq)
            lbl_c = Text("ŷ = Xβ̂" if is_perp else "Xβ", font=SANS, font_size=22, color=CYAN).next_to(cand, DOWN, buff=0.18)
            lbl_e = Text("e ⊥ Col(X)!" if is_perp else f"‖e‖ = {dist:.2f}", font=SANS, font_size=22, color=col).next_to(0.5*(cand+y_tip), RIGHT, buff=0.18)
            g.add(lbl_c, lbl_e)
            return g

        proj = always_redraw(get_proj)
        self.add(proj)
        self.play(x_trk.animate.set_value(2.15), run_time=3.2, rate_func=smooth)
        self.play(x_trk.animate.set_value(0.85), run_time=2.8, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.85, corner_radius=0.24, color=CYAN, fill_color="#0a1922", fill_opacity=0.95, stroke_width=2.4).move_to([0, -4.55, 0])
        form = Text("Xᵀ(y − Xβ̂) = 0   ⇒   β̂ = (XᵀX)⁻¹Xᵀy\nĐịnh lý Pythagore:  ‖y‖² = ‖ŷ‖² + ‖e‖²  (trực giao hoàn hảo!)", font=SANS, font_size=21, color=WHITE, line_spacing=1.3)
        if form.width > 7.3: form.scale_to_fit_width(7.3)
        form.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(form), run_time=0.8)
        self.wait(2.5)
