"""Reel 08-03: ANOVA 2 chiều & Hiệu ứng tương tác trong thí nghiệm giai thừa 2x2."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

class FactorialInteraction2x2(Scene):
    def construct(self):
        self.add(make_starfield(80, seed=803))
        badge = view_caption("CHƯƠNG 8 · THÍ NGHIỆM GIAI THỪA HIỆN ĐẠI", color=GOLD, size=24, y=6.65)
        title = gradient_serif("Hiệu Ứng Tương Tác\nTrong Bảng Giai Thừa 2×2", size=44, colors=(CYAN, LAVENDER, PINK), y=5.35)
        sub = view_caption("Song song = Cộng tính   |   Cắt nhau = Có tương tác!", color=TEAL, size=24, y=3.95)
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.wait(0.6)

        stage = make_projection_stage(size=5.2, center_y=0.35, grid_n=4, active_edges=("bottom", "left"))
        x_a0, x_a1 = -1.55, 1.55
        def py(v): return -1.85 + (v / 20.0) * 4.4

        lx0 = Text("Yếu tố A = Cũ", font=SANS, font_size=21, color=TEAL).move_to([x_a0, -2.65, 0])
        lx1 = Text("Yếu tố A = Mới", font=SANS, font_size=21, color=TEAL).move_to([x_a1, -2.65, 0])
        self.play(FadeIn(stage), FadeIn(lx0), FadeIn(lx1), run_time=0.8)

        # Morph from parallel (B=0: 6->10, B=1: 10->14) to strong crossover interaction (B=0: 6->16, B=1: 15->8)
        t_trk = ValueTracker(0.0)
        def get_lines():
            t = t_trk.get_value()
            b0_0, b0_1 = 6.0, 10.0 + 6.0 * t
            b1_0, b1_1 = 10.0 + 5.0 * t, 14.0 - 6.0 * t
            inter = abs((b1_1 - b1_0) - (b0_1 - b0_0))
            col_st = MINT if inter < 1.0 else (GOLD if inter < 6.0 else CORAL)

            p00, p01 = np.array([x_a0, py(b0_0), 0]), np.array([x_a1, py(b0_1), 0])
            p10, p11 = np.array([x_a0, py(b1_0), 0]), np.array([x_a1, py(b1_1), 0])

            g = VGroup(
                Line(p00, p01, color=CYAN, stroke_width=5.0),
                Dot(p00, radius=0.10, color=CYAN), Dot(p01, radius=0.10, color=CYAN),
                Text("B = Cũ", font=SANS, font_size=20, color=CYAN).next_to(p01, RIGHT, buff=0.14),
                Line(p10, p11, color=PINK, stroke_width=5.0),
                Dot(p10, radius=0.10, color=PINK), Dot(p11, radius=0.10, color=PINK),
                Text("B = Mới", font=SANS, font_size=20, color=PINK).next_to(p11, RIGHT, buff=0.14),
                Text(f"Độ lệch tương tác = {inter:.1f}%  ({'Song song (không tương tác)' if inter < 1.0 else 'CÓ TƯƠNG TÁC MẠNH!'})", font=SANS, font_size=22, color=col_st).scale_to_fit_width(7.8).move_to([0, -3.55, 0])
            )
            return g

        vis = always_redraw(get_lines)
        self.add(vis)
        self.wait(1.2)
        self.play(t_trk.animate.set_value(1.0), run_time=5.5, rate_func=smooth)

        box = RoundedRectangle(width=7.9, height=1.75, corner_radius=0.22, color=CORAL, fill_color="#220d14", fill_opacity=0.95, stroke_width=2.2).move_to([0, -5.25, 0])
        foot = Text("Thử riêng lẻ từng yếu tố sẽ bỏ lỡ hiệu ứng tương tác A×B!\nThiết kế giai thừa 2×2 phát hiện ngay tổ hợp tối ưu (A mới + B cũ).", font=SANS, font_size=21, color=WHITE, line_spacing=1.28)
        if foot.width > 7.3: foot.scale_to_fit_width(7.3)
        foot.move_to(box.get_center())
        self.play(FadeIn(box), FadeIn(foot), run_time=0.8)
        self.wait(2.5)
