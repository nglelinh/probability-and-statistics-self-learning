"""Reel 01-07: Lựa chọn mô hình — AIC vs BIC khi cỡ mẫu n tăng."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Verified crossover: ln(n) > 2 when n >= 8 (e^2 = 7.389)
assert math.log(8) > 2.0 and math.log(7) < 2.0

class ModelSelectionAICBIC(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=107))

        badge = view_caption("CHƯƠNG 1 · LỰA CHỌN MÔ HÌNH", color=GOLD, size=24, y=6.65)
        title = gradient_serif("AIC vs BIC:\nPhạt Độ Phức Tạp", size=50, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Tại sao BIC chọn mô hình gọn hơn khi n lớn?", color=TEAL, size=26, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.8)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("bottom", "left"))
        x0, x1 = -2.4, 2.4
        y0, y1 = -2.05, 2.75

        def to_pt(n, pen):
            # log scale on x: n in [3, 500], pen in [0, 7.0]
            lx = (math.log(n) - math.log(3.0)) / (math.log(500.0) - math.log(3.0))
            px = x0 + lx * (x1 - x0)
            py = y0 + (pen / 7.0) * (y1 - y0)
            return np.array([px, py, 0.0])

        lbl_x = Text("Cỡ mẫu n (3 → 500, thang log)", font=SANS, font_size=21, color=TEAL).move_to([0, -2.65, 0])
        lbl_aic = Text("AIC phạt = 2 / tham số", font=SANS, font_size=21, color=CYAN).move_to([1.15, to_pt(500, 2.0)[1] - 0.32, 0])
        lbl_bic = Text("BIC phạt = ln(n)", font=SANS, font_size=21, color=PINK).move_to([1.15, to_pt(300, math.log(300))[1] + 0.32, 0])

        self.play(FadeIn(stage), FadeIn(lbl_x), run_time=0.8)

        n_trk = ValueTracker(3.0)

        def get_curves():
            nm = n_trk.get_value()
            ns = np.geomspace(3.0, max(3.1, nm), 60)
            pts_a = [to_pt(v, 2.0) for v in ns]
            pts_b = [to_pt(v, math.log(v)) for v in ns]
            g = VGroup()
            g.add(VMobject(color=CYAN, stroke_width=4).set_points_smoothly(pts_a))
            g.add(VMobject(color=PINK, stroke_width=8, stroke_opacity=0.20).set_points_smoothly(pts_b))
            g.add(VMobject(color=PINK, stroke_width=4).set_points_smoothly(pts_b))
            g.add(Dot(pts_a[-1], radius=0.08, color=CYAN))
            g.add(Dot(pts_b[-1], radius=0.09, color=WHITE))
            return g

        def get_status():
            nm = int(round(n_trk.get_value()))
            ln_n = math.log(max(3, nm))
            # Example: Model B adds 2 params and improves -2 log L by 9.0
            # dAIC = -9 + 2*2 = -5 (prefers B); dBIC = -9 + 2*ln(n)
            d_aic = -9.0 + 4.0
            d_bic = -9.0 + 2.0 * ln_n
            pick_b = "Chọn B (phức tạp)" if d_bic < 0 else "Chọn A (đơn giản!)"
            col_b = CYAN if d_bic < 0 else GOLD
            t1 = Text(f"n = {nm:3d}  |  Phạt AIC = 2.00   vs   BIC = ln(n) = {ln_n:.2f}", font=SANS, font_size=24, color=WHITE)
            if t1.width > 7.9: t1.scale_to_fit_width(7.9)
            t1.move_to([0, -3.55, 0])
            t2 = Text(f"ΔAIC = {d_aic:+.1f} → Chọn B   |   ΔBIC = {d_bic:+.1f} → {pick_b}", font=SANS, font_size=24, color=col_b)
            if t2.width > 7.9: t2.scale_to_fit_width(7.9)
            t2.move_to([0, -4.2, 0])
            return VGroup(t1, t2)

        curves = always_redraw(get_curves)
        status = always_redraw(get_status)
        self.add(curves, status)
        self.play(FadeIn(lbl_aic), FadeIn(lbl_bic), run_time=0.5)
        self.play(n_trk.animate.set_value(500.0), run_time=8.0, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.65, corner_radius=0.25, color=GOLD, fill_color="#1b1608", fill_opacity=0.95, stroke_width=2.5).move_to([0, -5.6, 0])
        form = Text("AIC = −2·ln(L̂) + 2k  (tối ưu dự báo)\nBIC = −2·ln(L̂) + k·ln(n)  (nhất quán chọn đúng bậc)", font=SANS, font_size=23, color=WHITE, line_spacing=1.25)
        if form.width > 7.3: form.scale_to_fit_width(7.3)
        form.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(form), run_time=0.8)
        self.wait(2.5)
