"""Reel 02-02: Trung bình bị ngoại lai kéo lê, Trung vị đứng vững."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

base_pts = [8.0, 10.0, 11.0, 12.0]
assert abs(np.mean(base_pts + [14.0]) - 11.0) < 1e-6
assert abs(np.mean(base_pts + [99.0]) - 28.0) < 1e-6
assert abs(np.median(base_pts + [99.0]) - 11.0) < 1e-6

class MeanMedianOutlier(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=202))
        badge = view_caption("CHƯƠNG 2 · ĐẶC TRƯNG SỐ", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Trung Bình vs Trung Vị\nTrước Ngoại Lai", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Kéo 1 điểm dữ liệu từ 14 → 99 trên trục số", color=TEAL, size=26, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.7)

        x0, x1 = -3.6, 3.6
        axis_y = 0.65
        def to_x(v):
            return x0 + (v / 100.0) * (x1 - x0)

        axis = Line([x0, axis_y, 0], [x1, axis_y, 0], color=TEAL, stroke_width=3.0)
        ticks = VGroup()
        for val in [0, 20, 40, 60, 80, 100]:
            tx = to_x(val)
            ticks.add(Line([tx, axis_y - 0.14, 0], [tx, axis_y + 0.14, 0], color=TEAL, stroke_width=2.0))
            ticks.add(Text(str(val), font=SANS, font_size=19, color=TEAL).move_to([tx, axis_y - 0.42, 0]))

        fixed_dots = VGroup(*[Dot([to_x(v), axis_y, 0], radius=0.11, color=CYAN) for v in base_pts])
        self.play(Create(axis), FadeIn(ticks), FadeIn(fixed_dots), run_time=0.9)

        out_trk = ValueTracker(14.0)

        def get_live():
            xv = out_trk.get_value()
            arr = np.array(base_pts + [xv])
            mu = float(np.mean(arr))
            med = float(np.median(arr))
            sd = float(np.std(arr, ddof=1))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            g = VGroup()
            # Outlier dot
            ox = to_x(xv)
            g.add(Dot([ox, axis_y, 0], radius=0.20, color=PINK).set_opacity(0.35))
            g.add(Dot([ox, axis_y, 0], radius=0.12, color=PINK))
            g.add(Text(f"x₅ = {xv:.0f}", font=SANS, font_size=21, color=PINK).move_to([min(3.15, ox), axis_y + 0.48, 0]))
            # Mean arrow (above)
            mx = to_x(mu)
            g.add(Arrow([mx, axis_y + 1.55, 0], [mx, axis_y + 0.18, 0], buff=0, color=CORAL, stroke_width=4.5, max_tip_length_to_length_ratio=0.3))
            g.add(Text(f"Mean = {mu:.1f}", font=SANS, font_size=22, color=CORAL).move_to([mx, axis_y + 1.85, 0]))
            # Median arrow (below)
            mdx = to_x(med)
            g.add(Arrow([mdx, axis_y - 1.55, 0], [mdx, axis_y - 0.18, 0], buff=0, color=MINT, stroke_width=4.5, max_tip_length_to_length_ratio=0.3))
            g.add(Text(f"Median = {med:.1f}", font=SANS, font_size=22, color=MINT).move_to([mdx + 0.35, axis_y - 1.85, 0]))
            # Live cards below
            c1 = RoundedRectangle(width=3.65, height=1.85, corner_radius=0.22, color=CORAL, fill_color="#220d14", fill_opacity=0.92, stroke_width=2.2).move_to([-1.95, -3.15, 0])
            t1 = Text(f"NHẠY NGOẠI LAI\nMean = {mu:.1f}\nSD = {sd:.1f}", font=SANS, font_size=23, color=CORAL, line_spacing=1.25).move_to(c1.get_center())
            c2 = RoundedRectangle(width=3.65, height=1.85, corner_radius=0.22, color=MINT, fill_color="#09211b", fill_opacity=0.92, stroke_width=2.2).move_to([1.95, -3.15, 0])
            t2 = Text(f"VỮNG (ROBUST)\nMedian = {med:.1f}\nIQR = {iqr:.1f}", font=SANS, font_size=23, color=MINT, line_spacing=1.25).move_to(c2.get_center())
            g.add(c1, t1, c2, t2)
            return g

        live = always_redraw(get_live)
        self.add(live)
        self.wait(1.0)
        self.play(out_trk.animate.set_value(99.0), run_time=7.0, rate_func=smooth)

        foot = view_caption("Dữ liệu lệch / có ngoại lai → dùng Median & IQR!", color=GOLD, size=26, y=-5.25)
        self.play(FadeIn(foot, shift=UP * 0.15), run_time=0.7)
        self.wait(2.5)
