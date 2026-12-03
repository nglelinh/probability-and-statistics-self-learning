"""Reel 02-04: Hiệu ứng che khuất — MAD bắt ngoại lai mà Z-score bỏ sót."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

base = [10.0, 11.0, 10.5, 11.5, 10.2, 10.8]
arr = np.array(base + [100.0])
z_classical = (100.0 - np.mean(arr)) / np.std(arr, ddof=1)
med = np.median(arr)
mad = np.median(np.abs(arr - med))
z_mad = 0.6745 * (100.0 - med) / mad
assert z_classical < 2.5 and z_mad > 100.0

class MADvsZScore(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=204))
        badge = view_caption("CHƯƠNG 2 · THỐNG KÊ MÔ TẢ HIỆN ĐẠI", color=GOLD, size=24, y=6.65)
        title = gradient_serif("MAD vs Z-Score:\nBắt Ngoại Lai Bị Che", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Mẫu: [10, 10.2, 10.5, 10.8, 11, 11.5, 100]", color=TEAL, size=25, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.7)

        # Animate outlier sliding from 12 -> 100 and watch Z-score saturate at ~2.27 while MAD explodes!
        x_trk = ValueTracker(12.0)

        def get_bars():
            xv = x_trk.get_value()
            a = np.array(base + [xv])
            zc = abs(xv - np.mean(a)) / np.std(a, ddof=1)
            md = np.median(a)
            madv = np.median(np.abs(a - md))
            zm = 0.6745 * abs(xv - md) / madv

            g = VGroup()
            lbl_x = Text(f"Điểm nghi ngờ x₇ = {xv:.1f}", font=SANS, font_size=28, color=PINK).move_to([0, 2.75, 0])
            g.add(lbl_x)

            # Threshold line at 3.0 (mapped to 0..10 visual scale)
            x_left = -3.4
            w_max = 6.8
            thr_x = x_left + (3.0 / 12.0) * w_max
            thr_line = DashedLine([thr_x, 1.85, 0], [thr_x, -2.55, 0], color=GOLD, stroke_width=2.2)
            thr_lbl = Text("Ngưỡng phát hiện = 3.0", font=SANS, font_size=20, color=GOLD).move_to([thr_x + 1.25, 2.05, 0])
            g.add(thr_line, thr_lbl)

            # Bar 1: Classical Z-score
            t1 = Text(f"Z-score cổ điển: {zc:.2f}  ({'BỎ SÓT!' if zc < 3 else 'Phát hiện'})", font=SANS, font_size=24, color=CORAL).move_to([0, 1.15, 0])
            bg1 = RoundedRectangle(width=w_max, height=0.58, corner_radius=0.14, color=CORAL, fill_color="#220d14", fill_opacity=0.9, stroke_width=1.6).move_to([0, 0.45, 0])
            w1 = max(0.2, min(1.0, zc / 12.0) * (w_max - 0.16))
            b1 = RoundedRectangle(width=w1, height=0.40, corner_radius=0.10, fill_color=CORAL, fill_opacity=0.92, stroke_width=0).move_to(bg1.get_center()).align_to(bg1, LEFT).shift(RIGHT * 0.08)

            # Bar 2: Robust MAD Z-score
            t2 = Text(f"Modified Z (MAD): {zm:.1f}  ({'BẮT GỌN!' if zm >= 3 else 'Bình thường'})", font=SANS, font_size=24, color=MINT).move_to([0, -0.85, 0])
            bg2 = RoundedRectangle(width=w_max, height=0.58, corner_radius=0.14, color=MINT, fill_color="#09211b", fill_opacity=0.9, stroke_width=1.6).move_to([0, -1.55, 0])
            w2 = max(0.2, min(1.0, zm / 12.0) * (w_max - 0.16))
            b2 = RoundedRectangle(width=w2, height=0.40, corner_radius=0.10, fill_color=MINT, fill_opacity=0.92, stroke_width=0).move_to(bg2.get_center()).align_to(bg2, LEFT).shift(RIGHT * 0.08)

            g.add(t1, bg1, b1, t2, bg2, b2)
            return g

        vis = always_redraw(get_bars)
        self.add(vis)
        self.wait(0.8)
        self.play(x_trk.animate.set_value(100.0), run_time=6.8, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.75, corner_radius=0.24, color=CYAN, fill_color="#0a1922", fill_opacity=0.95, stroke_width=2.4).move_to([0, -4.45, 0])
        form = Text("Z-score bị chính ngoại lai làm phình SD → kẹt ở 2.27!\nMAD = median(|xᵢ − median|) chịu được tới 50% lỗi nhãn", font=SANS, font_size=22, color=WHITE, line_spacing=1.28)
        if form.width > 7.3: form.scale_to_fit_width(7.3)
        form.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(form), run_time=0.8)
        self.wait(2.5)
