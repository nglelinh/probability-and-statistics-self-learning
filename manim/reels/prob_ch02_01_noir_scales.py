"""Reel 02-01: Thang đo NOIR & Vì sao 40°C không nóng gấp đôi 20°C."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

k20, k40 = 20.0 + 273.15, 40.0 + 273.15
ratio_k = k40 / k20
assert abs(ratio_k - 1.0682) < 1e-3

class NOIRTemperatureTrap(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=201))
        badge = view_caption("CHƯƠNG 2 · THỐNG KÊ MÔ TẢ", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Thang Đo NOIR &\nBẫy 40°C vs 20°C", size=48, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("40°C có thực sự 'nóng gấp đôi' 20°C?", color=CORAL, size=27, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.7)

        # 4-tier NOIR ladder
        tiers = [
            ("1. Nominal (Định danh)", "Nhãn: Đỏ, Xanh  ·  Chỉ đếm (=, ≠)", TEAL),
            ("2. Ordinal (Thứ bậc)", "Xếp hạng: A > B > C  ·  Có thứ tự", CYAN),
            ("3. Interval (Khoảng)", "°C, °F  ·  Số 0 quy ước → KHÔNG chia tỉ lệ!", GOLD),
            ("4. Ratio (Tỷ lệ)", "Kelvin, chiều cao  ·  Số 0 tuyệt đối → Chia được!", MINT),
        ]
        cards = VGroup()
        for i, (h, d, col) in enumerate(tiers):
            y = 2.65 - i * 1.18
            box = RoundedRectangle(width=7.8, height=0.98, corner_radius=0.18, color=col, fill_color="#0a161d", fill_opacity=0.92, stroke_width=2.0).move_to([0, y, 0])
            t1 = Text(h, font=SANS, font_size=23, color=col).move_to([0, y + 0.21, 0])
            t2 = Text(d, font=SANS, font_size=19, color=WHITE).move_to([0, y - 0.21, 0])
            if t2.width > 7.3: t2.scale_to_fit_width(7.3)
            cards.add(VGroup(box, t1, t2))

        for c in cards:
            self.play(FadeIn(c, shift=RIGHT * 0.25), run_time=0.65)
        self.wait(0.8)

        # Live Celsius -> Kelvin morph bars
        shift_trk = ValueTracker(0.0)
        def get_bars():
            s = shift_trk.get_value()  # 0 -> 273.15
            v1 = 20.0 + s
            v2 = 40.0 + s
            max_v = 330.0 if s > 5 else 45.0
            w1 = max(0.3, (v1 / max_v) * 5.8)
            w2 = max(0.3, (v2 / max_v) * 5.8)
            unit = "°C" if s < 1.0 else "K"
            bg1 = RoundedRectangle(width=6.0, height=0.48, corner_radius=0.12, color=TEAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.4).move_to([0, -2.55, 0])
            b1 = RoundedRectangle(width=w1, height=0.34, corner_radius=0.09, fill_color=CYAN, fill_opacity=0.9, stroke_width=0).move_to(bg1.get_center()).align_to(bg1, LEFT).shift(RIGHT * 0.08)
            l1 = Text(f"{v1:.1f} {unit}", font=SANS, font_size=21, color=WHITE).move_to([0, -2.55, 0])

            bg2 = RoundedRectangle(width=6.0, height=0.48, corner_radius=0.12, color=CORAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.4).move_to([0, -3.35, 0])
            b2 = RoundedRectangle(width=w2, height=0.34, corner_radius=0.09, fill_color=CORAL, fill_opacity=0.9, stroke_width=0).move_to(bg2.get_center()).align_to(bg2, LEFT).shift(RIGHT * 0.08)
            l2 = Text(f"{v2:.1f} {unit}", font=SANS, font_size=21, color=WHITE).move_to([0, -3.35, 0])

            rat = v2 / v1
            col_r = CORAL if s < 1.0 else MINT
            rt = Text(f"Tỉ lệ thực:  {v2:.1f} / {v1:.1f}  =  {rat:.3f}×", font=SANS, font_size=28, color=col_r).move_to([0, -4.45, 0])
            return VGroup(bg1, b1, l1, bg2, b2, l2, rt)

        bars = always_redraw(get_bars)
        self.add(bars)
        self.wait(1.2)
        self.play(shift_trk.animate.set_value(273.15), run_time=4.5, rate_func=smooth)

        foot = view_caption("40°C = 313.15 K chỉ nóng hơn 20°C đúng 6.8%!", color=MINT, size=26, y=-5.65)
        self.play(FadeIn(foot, shift=UP * 0.15), run_time=0.7)
        self.wait(2.5)
