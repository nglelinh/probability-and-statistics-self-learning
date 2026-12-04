"""Reel 01-02 (>= 3 phút): Liên tục, Liên tục đều và Lipschitz."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

eps_val = 0.6
d_at_1 = math.sqrt(1.0**2 + eps_val) - 1.0
d_at_3 = math.sqrt(3.0**2 + eps_val) - 3.0
assert d_at_3 < d_at_1 / 2.0

class ContinuityLipschitz(Scene):
    def construct(self):
        stars = make_starfield(85, seed=102)
        self.add(stars)
        badge = view_caption("CHƯƠNG 1 · BÀI 02 · NỀN TẢNG GIẢI TÍCH", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Liên Tục, Liên Tục Đều\n& Điều Kiện Lipschitz", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Why does this matter in Statistics & Optimization? (~28s)
        act_banner(self, 1, "Ba Bậc Độ Mượt Của Hàm Số", "Tại sao hàm liên tục thôi chưa đủ cho thuật toán tối ưu?", color=GOLD, hold=5.0)
        step_cards(self, "Hệ thống phân cấp độ mượt", [
            ("Liên tục tại từng điểm", "Với mỗi x₀ và ε > 0, tồn tại δ phụ thuộc CẢ ε lẫn x₀.\nĐồ thị không bị đứt nét, nhưng độ dốc có thể tăng vô hạn!", CORAL),
            ("Liên tục đều (Uniform)", "Một δ DUY NHẤT phụ thuộc chỉ vào ε, dùng chung cho mọi x!\nKiểm soát sai số đồng đều trên toàn miền xác định.", GOLD),
            ("Liên tục Lipschitz", "|f(x) − f(y)| ≤ L·|x − y|: độ dốc bị chặn bởi hằng số L.\nNền tảng hội tụ của Gradient Descent và học sâu!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=6.2)
        clear_except(self, keep)

        # ACT 2: Live demo f(x) = x^2 failing Uniform Continuity (~46s)
        act_banner(self, 2, "Phản Ví Dụ Kinh Điển: f(x) = x²", "Giữ cố định ε = 0.6 và trượt x₀ ra xa gốc tọa độ", color=CORAL, hold=4.5)

        stage = make_projection_stage(size=5.4, center_y=0.25, grid_n=6, active_edges=("bottom", "left"))
        x0_s, x1_s, y0_s, y1_s = -2.4, 2.4, -2.15, 2.65
        def pt(x, y):
            return np.array([x0_s + (x / 3.6) * (x1_s - x0_s), y0_s + (y / 13.5) * (y1_s - y0_s), 0.0])

        xs = np.linspace(0.0, 3.55, 80)
        parabola = VGroup(
            VMobject(color=CORAL, stroke_width=8, stroke_opacity=0.22).set_points_smoothly([pt(x, x*x) for x in xs]),
            VMobject(color=CORAL, stroke_width=4).set_points_smoothly([pt(x, x*x) for x in xs]),
        )
        lbl_f = Text("f(x) = x²  (dải ngang ε = 0.6 cố định)", font=SANS, font_size=23, color=CORAL).move_to([0, 3.35, 0])
        x_trk = ValueTracker(0.5)

        def get_eps_delta():
            xc = x_trk.get_value()
            yc = xc * xc
            d = math.sqrt(xc * xc + eps_val) - xc
            p_bl, p_tr = pt(0.0, max(0.0, yc - eps_val)), pt(3.6, min(13.5, yc + eps_val))
            by = Rectangle(width=p_tr[0]-p_bl[0], height=max(0.04, p_tr[1]-p_bl[1]),
                           fill_color=GOLD, fill_opacity=0.16, stroke_color=GOLD, stroke_width=1.5).move_to([(p_bl[0]+p_tr[0])/2, (p_bl[1]+p_tr[1])/2, 0])
            p_xl, p_xr = pt(max(0.0, xc - d), 0.0), pt(min(3.6, xc + d), 13.5)
            bx = Rectangle(width=max(0.04, p_xr[0]-p_xl[0]), height=p_xr[1]-p_xl[1],
                           fill_color=CYAN, fill_opacity=0.24, stroke_color=CYAN, stroke_width=1.8).move_to([(p_xl[0]+p_xr[0])/2, (p_xl[1]+p_xr[1])/2, 0])
            return VGroup(by, bx, Dot(pt(xc, yc), radius=0.17, color=CORAL).set_opacity(0.35), Dot(pt(xc, yc), radius=0.085, color=WHITE))

        def get_info():
            xc = x_trk.get_value()
            d = math.sqrt(xc * xc + eps_val) - xc
            t1 = Text(f"x₀ = {xc:.2f}  |  Độ dốc f'(x₀) = {2*xc:.2f}", font=SANS, font_size=24, color=GOLD).move_to([0, -3.25, 0])
            t2 = Text(f"δ tối đa cho phép = {d:.3f}  (bị ép nhỏ dần → 0!)", font=SANS, font_size=25, color=CYAN)
            if t2.width > 7.9: t2.scale_to_fit_width(7.9)
            t2.move_to([0, -3.95, 0])
            return VGroup(t1, t2)

        bands = always_redraw(get_eps_delta)
        info = always_redraw(get_info)
        self.play(FadeIn(stage), Create(parabola), FadeIn(lbl_f), run_time=1.0)
        self.add(bands, info)
        self.wait(3.0)
        self.play(x_trk.animate.set_value(1.5), run_time=5.5, rate_func=linear)
        self.wait(4.5)
        self.play(x_trk.animate.set_value(2.5), run_time=5.5, rate_func=linear)
        self.wait(4.5)
        self.play(x_trk.animate.set_value(3.4), run_time=5.5, rate_func=linear)
        m_fail = view_caption("Không có δ > 0 nào dùng chung được cho mọi x ∈ ℝ!", color=CORAL, size=25, y=-4.95)
        self.play(FadeIn(m_fail), run_time=0.6)
        self.wait(5.5)
        clear_except(self, keep)

        # ACT 3: Worked Numerical Proof (~36s)
        act_banner(self, 3, "Chứng Minh Bằng Con Số Cụ Thể", "Chọn cặp điểm xₙ = n và yₙ = n + 1/n", color=LAVENDER, hold=4.5)
        step_cards(self, "Tự tay kiểm chứng f(x) = x² không liên tục đều", [
            ("Bước 1 · Chọn khoảng cách cực nhỏ", "Xét xₙ = n và yₙ = n + 1/n.\nKhoảng cách |xₙ − yₙ| = 1/n → 0 khi n tăng lớn!", CYAN),
            ("Bước 2 · Tính độ lệch đầu ra", "|f(yₙ) − f(xₙ)| = (n + 1/n)² − n² = 2 + 1/n² > 2.\nLuôn lớn hơn 2 dù xₙ và yₙ sát nhau tùy ý!", CORAL),
            ("Bước 3 · Kết luận chặt chẽ", "Với ε = 1, mọi δ > 0 đều thất bại khi n > 1/δ.\nSuy ra f(x) = x² liên tục nhưng KHÔNG liên tục đều trên ℝ!", GOLD),
        ], y_start=2.1, dy=2.25, step_hold=8.0)
        clear_except(self, keep)

        # ACT 4: Contrast with Lipschitz f(x) = sin(x) (~42s)
        act_banner(self, 4, "Đối Lập: f(x) = sin(x) Là Lipschitz", "Độ dốc |f'(x)| = |cos(x)| ≤ 1 nên L = 1 và δ = ε mọi nơi!", color=MINT, hold=4.5)

        stage2 = make_projection_stage(size=5.4, center_y=0.25, grid_n=6, active_edges=("bottom", "left"))
        def pt2(x, y):
            return np.array([x0_s + (x / 6.28) * (x1_s - x0_s), 0.25 + y * 1.55, 0.0])
        xs2 = np.linspace(0.0, 6.28, 100)
        sin_c = VGroup(
            VMobject(color=MINT, stroke_width=8, stroke_opacity=0.22).set_points_smoothly([pt2(x, math.sin(x)) for x in xs2]),
            VMobject(color=MINT, stroke_width=4).set_points_smoothly([pt2(x, math.sin(x)) for x in xs2]),
        )
        x2_trk = ValueTracker(0.7)
        eps2 = 0.45
        def get_lip():
            xc = x2_trk.get_value()
            yc = math.sin(xc)
            p_bl, p_tr = pt2(0.0, yc - eps2), pt2(6.28, yc + eps2)
            by = Rectangle(width=p_tr[0]-p_bl[0], height=p_tr[1]-p_bl[1],
                           fill_color=GOLD, fill_opacity=0.14, stroke_color=GOLD, stroke_width=1.5).move_to([(p_bl[0]+p_tr[0])/2, (p_bl[1]+p_tr[1])/2, 0])
            p_xl, p_xr = pt2(max(0.0, xc - eps2), -1.45), pt2(min(6.28, xc + eps2), 1.45)
            bx = Rectangle(width=p_xr[0]-p_xl[0], height=p_xr[1]-p_xl[1],
                           fill_color=MINT, fill_opacity=0.22, stroke_color=MINT, stroke_width=1.8).move_to([(p_xl[0]+p_xr[0])/2, (p_xl[1]+p_xr[1])/2, 0])
            return VGroup(by, bx, Dot(pt2(xc, yc), radius=0.09, color=WHITE))

        def get_info2():
            xc = x2_trk.get_value()
            t = Text(f"x₀ = {xc:.2f}  |  |cos(x₀)| = {abs(math.cos(xc)):.2f} ≤ 1  ⇒  δ = 0.45 KHÔNG ĐỔI!", font=SANS, font_size=23, color=MINT)
            if t.width > 7.9: t.scale_to_fit_width(7.9)
            return t.move_to([0, -3.45, 0])

        lip_v = always_redraw(get_lip)
        info2 = always_redraw(get_info2)
        self.play(FadeIn(stage2), Create(sin_c), run_time=1.0)
        self.add(lip_v, info2)
        self.play(x2_trk.animate.set_value(3.14), run_time=6.0, rate_func=linear)
        self.wait(4.5)
        self.play(x2_trk.animate.set_value(5.6), run_time=6.0, rate_func=linear)
        self.wait(5.0)
        clear_except(self, keep)

        # ACT 5: Synthesis (~28s)
        act_banner(self, 5, "Quan Hệ Bao Hàm & Ứng Dụng ML", "Lipschitz ⊂ Liên tục đều ⊂ Liên tục", color=CYAN, hold=4.0)
        step_cards(self, "Ghi Nhớ Nhanh Cho Tối Ưu Hóa", [
            ("Định lý Heine–Cantor", "Mọi hàm liên tục trên đoạn đóng bị chặn [a, b] đều liên tục đều!\nVấn đề chỉ xảy ra trên miền không bị chặn (như ℝ) hoặc hở.", CYAN),
            ("L-Smoothness trong Gradient Descent", "Khi ∇f là L-Lipschitz, chọn bước học η ≤ 1/L\nđảm bảo hàm mất mát giảm đơn điệu qua từng vòng lặp!", MINT),
        ], y_start=1.4, dy=2.55, step_hold=8.0)
        self.wait(3.0)
