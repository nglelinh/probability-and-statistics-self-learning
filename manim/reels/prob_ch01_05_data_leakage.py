"""Reel 01-05: Quy trình ML & Bẫy Rò rỉ Dữ liệu (Data Leakage)."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

# Concrete numbers from lesson: Train=[10, 20, 30], Test=[100]
train_vals = np.array([10.0, 20.0, 30.0])
all_vals = np.array([10.0, 20.0, 30.0, 100.0])
mu_clean, sd_clean = float(np.mean(train_vals)), float(np.std(train_vals))
mu_leak, sd_leak = float(np.mean(all_vals)), float(np.std(all_vals))
z_test_clean = (100.0 - mu_clean) / sd_clean
z_test_leak = (100.0 - mu_leak) / sd_leak
assert abs(mu_clean - 20.0) < 1e-6 and abs(mu_leak - 40.0) < 1e-6
assert z_test_clean > 9.0 and z_test_leak < 2.0

class MLWorkflowLeakage(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=105))

        badge = view_caption("CHƯƠNG 1 · QUY TRÌNH MACHINE LEARNING", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Bẫy Rò Rỉ Dữ Liệu\n(Data Leakage)", size=50, colors=(CORAL, GOLD, CYAN), y=5.35)
        sub = view_caption("Chuẩn hóa trước hay sau khi chia Train / Test?", color=TEAL, size=26, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.8)

        # Data bar: 3 Train + 1 outlier Test
        vals_txt = view_caption("Dữ liệu: Train = [10, 20, 30]  |  Test = [100]", color=WHITE, size=25, y=2.95)
        self.play(FadeIn(vals_txt), run_time=0.6)

        # Card 1 (WRONG - Leakage)
        c_bad = RoundedRectangle(width=7.8, height=3.45, corner_radius=0.28, color=CORAL, fill_color="#220d14", fill_opacity=0.92, stroke_width=2.8).move_to([0, 0.7, 0])
        bad_h = Text("✕  SAI: Fit StandardScaler trên TOÀN BỘ dữ liệu", font=SANS, font_size=24, color=CORAL).move_to([0, 1.95, 0])
        if bad_h.width > 7.2: bad_h.scale_to_fit_width(7.2)
        bad_b = Text(
            f"μ_all = {mu_leak:.1f}   |   σ_all = {sd_leak:.1f}\n"
            f"Test (100) → z = (100 − 40) / 35.4 = +{z_test_leak:.2f}\n"
            "Ngoại lệ 100 bị 'ngụy trang' như điểm bình thường!",
            font=SANS, font_size=23, color=WHITE, line_spacing=1.3
        ).move_to([0, 0.4, 0])
        if bad_b.width > 7.2: bad_b.scale_to_fit_width(7.2)

        self.play(FadeIn(c_bad, scale=0.96), FadeIn(bad_h), run_time=0.8)
        self.play(FadeIn(bad_b, shift=UP * 0.15), run_time=0.9)
        self.wait(2.2)

        # Card 2 (RIGHT - Clean Pipeline)
        c_ok = RoundedRectangle(width=7.8, height=3.45, corner_radius=0.28, color=MINT, fill_color="#09211b", fill_opacity=0.92, stroke_width=2.8).move_to([0, -3.15, 0])
        ok_h = Text("✓  ĐÚNG: Chia trước → Fit CHỈ trên Train", font=SANS, font_size=24, color=MINT).move_to([0, -1.9, 0])
        if ok_h.width > 7.2: ok_h.scale_to_fit_width(7.2)
        ok_b = Text(
            f"μ_train = {mu_clean:.1f}   |   σ_train = {sd_clean:.2f}\n"
            f"Test (100) → z = (100 − 20) / 8.16 = +{z_test_clean:.2f}\n"
            "Phát hiện ngay Test là điểm ngoại lệ cực đoan!",
            font=SANS, font_size=23, color=WHITE, line_spacing=1.3
        ).move_to([0, -3.45, 0])
        if ok_b.width > 7.2: ok_b.scale_to_fit_width(7.2)

        self.play(FadeIn(c_ok, scale=0.96), FadeIn(ok_h), run_time=0.8)
        self.play(FadeIn(ok_b, shift=UP * 0.15), run_time=0.9)
        self.wait(2.2)

        # Live comparison bar animating the z-score gap
        bar_lbl = view_caption("Độ lệch z của điểm Test = 100:", color=GOLD, size=25, y=-5.45)
        b_bg = RoundedRectangle(width=7.4, height=0.42, corner_radius=0.14, color=TEAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.5).move_to([0, -6.05, 0])
        z_trk = ValueTracker(z_test_leak)

        def get_z_bar():
            zv = z_trk.get_value()
            w = max(0.3, (zv / 10.5) * 7.2)
            col = CORAL if zv < 4.0 else MINT
            r = RoundedRectangle(width=w, height=0.28, corner_radius=0.10, fill_color=col, fill_opacity=0.92, stroke_width=0)
            r.move_to(b_bg.get_center()).align_to(b_bg, LEFT).shift(RIGHT * 0.1)
            t = Text(f"z = +{zv:.2f}", font=SANS, font_size=22, color=WHITE).next_to(r, RIGHT, buff=0.15)
            if t.get_right()[0] > 3.6:
                t.move_to(r.get_center())
            return VGroup(r, t)

        z_bar = always_redraw(get_z_bar)
        self.play(FadeIn(bar_lbl), FadeIn(b_bg), run_time=0.6)
        self.add(z_bar)
        self.play(z_trk.animate.set_value(z_test_clean), run_time=3.5, rate_func=smooth)
        self.wait(2.5)
