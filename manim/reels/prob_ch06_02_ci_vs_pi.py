"""Reel 06-02 (>= 3 phút): Suy diễn mô hình tuyến tính — CI vs PI, kiểm định t và F."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

rng = np.random.default_rng(602)
X = np.linspace(-2.2, 2.2, 20)
Y = 0.8 * X + rng.normal(0, 0.55, size=20)
sxx = float(np.sum((X - np.mean(X))**2))
sigma, t_crit = 0.55, 2.101
def hw_ci(x): return t_crit * sigma * math.sqrt(1.0/20.0 + (x**2)/sxx)
def hw_pi(x): return t_crit * sigma * math.sqrt(1.0 + 1.0/20.0 + (x**2)/sxx)
assert hw_pi(0.0) > 3.0 * hw_ci(0.0)

class RegressionCIvsPI(Scene):
    def construct(self):
        stars = make_starfield(85, seed=602)
        self.add(stars)
        badge = view_caption("CHƯƠNG 6 · BÀI 02 · SUY DIỄN MÔ HÌNH TUYẾN TÍNH", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Khoảng Tin Cậy (CI)\nvs Khoảng Dự Báo (PI)", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Bốn Mảnh Ghép Của Bảng Hồi Quy", "Đọc bảng summary() của statsmodels không chỉ là nhìn R²!", color=GOLD, hold=5.0)
        step_cards(self, "Bốn câu hỏi suy diễn trên mô hình tuyến tính", [
            ("1. Kiểm định t từng hệ số (H₀: βⱼ = 0)", "t = β̂ⱼ / SE(β̂ⱼ). Biến xⱼ có thực sự đóng góp khi giữ cố định các biến khác?", CYAN),
            ("2. Kiểm định F tổng thể (Overall F-test)", "H₀: β₁ = β₂ = ··· = βₚ = 0. Kiểm tra xem CẢ mô hình có hơn đoán trung bình?", GOLD),
            ("3. Khoảng tin cậy (CI) vs Khoảng dự báo (PI)", "CI ước lượng đường TRUNG BÌNH E[Y | x].\nPI dự báo MỘT điểm mới Y_new — luôn rộng hơn CI rất nhiều!", PINK),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 2, "So Sánh Trực Tiếp Dải CI & Dải PI", "Quét x từ −2 đến +2: hai dải hẹp nhất tại x̄ và loe rộng ở 2 đầu!", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.4, center_y=0.45, grid_n=6, active_edges=("bottom", "left"))
        def pt(x, y): return np.array([x * 0.95, 0.45 + y * 0.68, 0.0])
        gx = np.linspace(-2.3, 2.3, 70)
        reg_line = VMobject(color=WHITE, stroke_width=3.2).set_points_smoothly([pt(x, 0.8*x) for x in gx])
        dots = VGroup(*[Dot(pt(x, y), radius=0.065, color=GOLD) for x, y in zip(X, Y)])
        ci_poly = Polygon(*([pt(x, 0.8*x + hw_ci(x)) for x in gx] + [pt(x, 0.8*x - hw_ci(x)) for x in reversed(gx)]),
                          fill_color=CYAN, fill_opacity=0.35, stroke_color=CYAN, stroke_width=1.8)
        pi_poly = Polygon(*([pt(x, 0.8*x + hw_pi(x)) for x in gx] + [pt(x, 0.8*x - hw_pi(x)) for x in reversed(gx)]),
                          fill_color=PINK, fill_opacity=0.16, stroke_color=PINK, stroke_width=1.8)
        self.play(FadeIn(stage), FadeIn(dots), Create(reg_line), FadeIn(ci_poly), FadeIn(pi_poly), run_time=1.3)

        x_trk = ValueTracker(-2.0)
        def get_slice():
            xc = x_trk.get_value()
            yc = 0.8 * xc
            hci, hpi = hw_ci(xc), hw_pi(xc)
            t = Text(f"Tại x = {xc:+.1f}  |  Bán kính CI = ±{hci:.2f}   vs   PI = ±{hpi:.2f}", font=SANS, font_size=24, color=GOLD)
            if t.width > 7.9: t.scale_to_fit_width(7.9)
            t.move_to([0, -3.25, 0])
            return VGroup(
                Line(pt(xc, yc - hpi), pt(xc, yc + hpi), color=PINK, stroke_width=5.0),
                Line(pt(xc, yc - hci), pt(xc, yc + hci), color=CYAN, stroke_width=7.5),
                Dot(pt(xc, yc), radius=0.085, color=WHITE),
                t
            )

        sl = always_redraw(get_slice)
        self.add(sl)
        self.play(x_trk.animate.set_value(0.0), run_time=5.5, rate_func=linear)
        m1 = view_caption("Tại trung tâm x = x̄ = 0: cả 2 dải hẹp nhất nhưng PI vẫn rộng gấp 4.5× CI!", color=PINK, size=23, y=-4.35)
        self.play(FadeIn(m1), run_time=0.6)
        self.wait(4.5)
        self.play(FadeOut(m1), run_time=0.4)
        self.play(x_trk.animate.set_value(2.0), run_time=5.5, rate_func=linear)
        m2 = view_caption("Càng ngoại suy xa x̄, (x − x̄)² phình to → sai số tăng vọt!", color=CORAL, size=24, y=-4.35)
        self.play(FadeIn(m2), run_time=0.6)
        self.wait(6.0)
        clear_except(self, keep)

        act_banner(self, 3, "Giải Mã Công Thức SE(CI) vs SE(PI)", "Chỉ khác nhau đúng con số '+ 1' dưới dấu căn!", color=LAVENDER, hold=4.5)
        step_cards(self, "Tính tay tại x = x̄ (n = 20, s = 0.55, t = 2.101)", [
            ("Khoảng tin cậy cho trung bình (CI)", "SE(CI) = s · √(1/n) = 0.55 × √0.05 = 0.123.\nBán kính 95% CI = 2.101 × 0.123 = ±0.26.", CYAN),
            ("Khoảng dự báo cho điểm mới (PI)", "SE(PI) = s · √(1 + 1/n) = 0.55 × √1.05 = 0.564.\nBán kính 95% PI = 2.101 × 0.564 = ±1.18 (rộng gấp 4.5 lần!).", PINK),
            ("Điều gì xảy ra khi n → ∞?", "CI co về 0 (ta biết chính xác đường trung bình!).\nNhưng PI KHÔNG BAO GIỜ co dưới ±1.96·σ vì nhiễu riêng lẻ ε_new!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "4 Cạm Bẫy Suy Diễn Hồi Quy Hay Gặp", "Tránh kết luận sai khi đọc bảng hồi quy thực tế", color=PINK, hold=4.5)
        step_cards(self, "Bốn lưu ý sống còn cho nhà phân tích", [
            ("1. Đa cộng tuyến (Multicollinearity)", "Kiểm định F rất có ý nghĩa (p < 0.001) nhưng từng kiểm định t đều > 0.05!\nNguyên nhân: các biến x tương quan mạnh làm SE(β̂) phình to.", CORAL),
            ("2. Ngoại suy ngoài vùng dữ liệu (Extrapolation)", "Đường thẳng có thể chỉ đúng trong vùng đã đo — ngoại suy xa x̄ rất nguy hiểm!", GOLD),
            ("3. Phương sai sai số thay đổi (Heteroscedasticity)", "Nếu phần dư loe rộng theo x → SE cổ điển bị sai! Dùng HC3 Robust SE.", CYAN),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Chọn đúng khoảng cho từng bài toán kinh doanh", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Ngân hàng muốn báo khoảng giá bán dự kiến cho MỘT căn nhà cụ thể 80 m².\nPhải dùng Khoảng tin cậy (CI) hay Khoảng dự báo (PI)?", GOLD),
            ("Đáp án chuẩn xác", "PHẢI dùng KHOẢNG DỰ BÁO (PI)! Vì đây là 1 căn nhà đơn lẻ cụ thể\n(chứa nhiễu riêng ε), không phải giá trung bình của toàn bộ các căn 80 m²!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
