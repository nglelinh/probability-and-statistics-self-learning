"""Reel 03-02: Hiệu chỉnh xác suất (ECE) & Phân biệt P(Y|X) vs P(Y|do(X))."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# 4 confidence bins: predicted vs actual accuracy before & after calibration
confs = np.array([0.2, 0.5, 0.75, 0.92])
acc_raw = np.array([0.32, 0.44, 0.58, 0.68])
acc_cal = np.array([0.21, 0.49, 0.74, 0.90])
ece_raw = float(np.mean(np.abs(confs - acc_raw)))
ece_cal = float(np.mean(np.abs(confs - acc_cal)))
assert ece_raw > 0.14 and ece_cal < 0.02

class CalibrationECECausal(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=302))
        badge = view_caption("CHƯƠNG 3 · XÁC SUẤT TRONG AI HIỆN ĐẠI", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Hiệu Chỉnh Xác Suất (ECE)\n& Nhân Quả do(X)", size=46, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Khi mô hình nói '90% chắc chắn', có đúng 90% không?", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.0, center_y=0.65, grid_n=5, active_edges=("bottom", "left"))
        x0, x1 = -2.2, 2.2
        y0, y1 = -1.55, 2.85
        def pt(p, a):
            return np.array([x0 + p * (x1 - x0), y0 + a * (y1 - y0), 0.0])

        diag = DashedLine(pt(0, 0), pt(1, 1), color=MINT, stroke_width=2.2)
        dlbl = Text("Hiệu chỉnh hoàn hảo (y = x)", font=SANS, font_size=18, color=MINT).move_to([0.3, 2.55, 0])
        self.play(FadeIn(stage), Create(diag), FadeIn(dlbl), run_time=0.8)

        t_trk = ValueTracker(0.0)
        def get_rel():
            t = t_trk.get_value()
            cur_acc = (1.0 - t) * acc_raw + t * acc_cal
            ece = float(np.mean(np.abs(confs - cur_acc)))
            col = CORAL if ece > 0.08 else (GOLD if ece > 0.04 else MINT)
            pts = [pt(c, a) for c, a in zip(confs, cur_acc)]
            g = VGroup()
            # Gap lines to diagonal
            for c, a in zip(confs, cur_acc):
                g.add(Line(pt(c, c), pt(c, a), color=PINK, stroke_width=3.0, stroke_opacity=0.65))
            g.add(VMobject(color=col, stroke_width=4.0).set_points_as_corners(pts))
            for p in pts:
                g.add(Dot(p, radius=0.09, color=WHITE))
            lbl = Text(f"Sai số hiệu chỉnh ECE = {ece:.3f}  ({'Tự tin thái quá!' if ece > 0.08 else 'Đã hiệu chỉnh tốt!'})", font=SANS, font_size=24, color=col)
            if lbl.width > 7.9: lbl.scale_to_fit_width(7.9)
            lbl.move_to([0, -2.55, 0])
            g.add(lbl)
            return g

        rel = always_redraw(get_rel)
        self.add(rel)
        self.wait(1.0)
        self.play(t_trk.animate.set_value(1.0), run_time=5.0, rate_func=smooth)
        self.wait(0.8)

        # Causal distinction box
        box = RoundedRectangle(width=7.9, height=2.55, corner_radius=0.25, color=LAVENDER, fill_color="#111026", fill_opacity=0.95, stroke_width=2.4).move_to([0, -4.65, 0])
        txt = Text(
            "QUAN SÁT vs CAN THIỆP NHÂN QUẢ\n"
            "• P(Mưa | Mang ô) cao → chỉ là tương quan!\n"
            "• P(Mưa | do(Mang ô)) không đổi → can thiệp thực.\n"
            "Đừng nhầm tương quan điều kiện với nguyên nhân!",
            font=SANS, font_size=21, color=WHITE, line_spacing=1.32
        )
        if txt.width > 7.3: txt.scale_to_fit_width(7.3)
        txt.move_to(box.get_center())
        self.play(FadeIn(box, shift=UP * 0.15), FadeIn(txt), run_time=0.9)
        self.wait(2.8)
