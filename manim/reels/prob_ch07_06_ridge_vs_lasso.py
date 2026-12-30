"""Reel 07-06 (>= 3 phút): Điều chuẩn Ridge (L2), Lasso (L1) & Elastic Net."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

class RidgeL2vsLassoL1(Scene):
    def construct(self):
        stars = make_starfield(85, seed=706)
        self.add(stars)
        badge = view_caption("CHƯƠNG 7 · BÀI 06 · ĐIỀU CHUẨN RIDGE & LASSO", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Hình Học Ridge (L2)\nvs Lasso (L1 Thưa)", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Khi OLS Nổ Tung Vì Đa Cộng Tuyến", "Khi 2 biến x₁ ≈ x₂, hệ số β̂₁ = +1000 và β̂₂ = −999 triệt tiêu nhau!", color=CORAL, hold=5.0)
        step_cards(self, "Ba vũ khí điều chuẩn hiện đại", [
            ("1. Ridge Regression (Phạt L2: λ·∑βⱼ²)", "Nghiệm đóng: β̂_Ridge = (XᵀX + λI)⁻¹Xᵀy.\nCộng λ vào đường chéo giúp ma trận LUÔN khả nghịch & ổn định!", CYAN),
            ("2. Lasso Regression (Phạt L1: λ·∑|βⱼ|)", "Tự động ép các hệ số kém quan trọng về ĐÚNG 0 → chọn lọc biến!\nTạo ra mô hình thưa (Sparse), dễ diễn giải.", PINK),
            ("3. Elastic Net (Kết hợp L1 + L2)", "λ₁‖β‖₁ + λ₂‖β‖₂²: vừa chọn biến như Lasso, vừa giữ nhóm biến\ntương quan mạnh cùng nhau như Ridge!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 2, "Bí Mật Hình Học: Vòng Tròn vs Hình Thoi", "Tại sao hình thoi L1 ép β₁ = 0 còn vòng tròn L2 thì không?", color=CYAN, hold=4.5)
        c_l, c_r, R = np.array([-2.05, 0.55, 0.0]), np.array([2.05, 0.55, 0.0]), 1.05
        def make_axes(c):
            return VGroup(Line(c+LEFT*1.65, c+RIGHT*1.65, color=TEAL, stroke_width=1.6), Line(c+DOWN*1.65, c+UP*1.65, color=TEAL, stroke_width=1.6))

        ax_l, ax_r = make_axes(c_l), make_axes(c_r)
        circle = Circle(radius=R, color=CYAN, fill_color=CYAN, fill_opacity=0.20, stroke_width=3.0).move_to(c_l)
        diamond = Polygon(c_r+UP*R, c_r+RIGHT*R, c_r+DOWN*R, c_r+LEFT*R, color=PINK, fill_color=PINK, fill_opacity=0.22, stroke_width=3.0)
        lbl_l = Text("Ridge (L2: β₁²+β₂² ≤ t)", font=SANS, font_size=21, color=CYAN).move_to(c_l + UP*2.15)
        lbl_r = Text("Lasso (L1: |β₁|+|β₂| ≤ t)", font=SANS, font_size=21, color=PINK).move_to(c_r + UP*2.15)
        ols_off = np.array([0.55, 1.55, 0.0])
        self.play(FadeIn(ax_l), FadeIn(ax_r), Create(circle), Create(diamond), FadeIn(lbl_l), FadeIn(lbl_r),
                  FadeIn(Dot(c_l+ols_off, radius=0.075, color=GOLD)), FadeIn(Dot(c_r+ols_off, radius=0.075, color=GOLD)), run_time=1.3)

        r_trk = ValueTracker(0.15)
        def get_ells():
            rad = r_trk.get_value()
            return VGroup(*[Ellipse(width=rad*1.9, height=rad*1.05, color=GOLD, stroke_width=2.6).rotate(-0.45).move_to(ctr+ols_off) for ctr in (c_l, c_r)])
        ells = always_redraw(get_ells)
        self.add(ells)
        self.wait(2.5)
        self.play(r_trk.animate.set_value(0.95), run_time=6.5, rate_func=smooth)

        p_ridge = c_l + np.array([0.42, 0.96, 0.0])
        p_lasso = c_r + np.array([0.0, R, 0.0])
        self.play(
            FadeIn(VGroup(Dot(p_ridge, radius=0.14, color=CYAN).set_opacity(0.4), Dot(p_ridge, radius=0.08, color=WHITE))),
            FadeIn(VGroup(Dot(p_lasso, radius=0.16, color=MINT).set_opacity(0.45), Dot(p_lasso, radius=0.09, color=WHITE))),
            FadeIn(Text("Tiếp xúc biên cong:\nβ₁ ≠ 0, β₂ ≠ 0 (co nhỏ)", font=SANS, font_size=21, color=CYAN, line_spacing=1.25).move_to([c_l[0], -2.25, 0])),
            FadeIn(Text("Chạm đúng đỉnh nhọn!\nβ₁ = 0 (loại biến!)", font=SANS, font_size=21, color=MINT, line_spacing=1.25).move_to([c_r[0], -2.25, 0])),
            run_time=1.1
        )
        m_g = view_caption("Các góc nhọn nằm ĐÚNG trên trục tọa độ tạo nên tính thưa của Lasso!", color=GOLD, size=24, y=-3.85)
        self.play(FadeIn(m_g), run_time=0.7)
        self.wait(8.0)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Chữa Ma Trận Suy Biến Bằng Ridge", "XᵀX = [[1, 1], [1, 1]] có det = 0 → OLS vô phương cứu chữa!", color=LAVENDER, hold=4.5)
        step_cards(self, "Cộng λI (λ = 1) vào đường chéo chính", [
            ("Bước 1 · Ma trận OLS bị suy biến", "XᵀX = [[1, 1], [1, 1]] ⇒ det(XᵀX) = 1 − 1 = 0!\nKhông tồn tại nghịch đảo (XᵀX)⁻¹ → OLS sụp đổ hoàn toàn.", CORAL),
            ("Bước 2 · Thêm phạt Ridge λ = 1", "XᵀX + 1·I = [[2, 1], [1, 2]] ⇒ det = 4 − 1 = 3 > 0 (khả nghịch!).\nTrị riêng nhảy từ {0, 2} lên {1, 3} — số điều kiện giảm từ ∞ xuống 3!", CYAN),
            ("Bước 3 · Giải nghiệm ổn định", "Với Xᵀy = [3, 3]ᵀ:  β̂_Ridge = [[2,1],[1,2]]⁻¹[3,3]ᵀ = [1, 1]ᵀ!\nHai biến tương quan hoàn hảo chia đều trọng số một cách mượt mà.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Bốn Quy Tắc Thực Chiến Khi Dùng Ridge/Lasso", "Quên bước 1 là công sức điều chuẩn đổ sông đổ biển!", color=PINK, hold=4.5)
        step_cards(self, "Checklist triển khai chuẩn xác", [
            ("1. BẮT BUỘC chuẩn hóa đặc trưng trước!", "Nếu x₁ tính bằng mét và x₂ tính bằng milimet, phạt λ‖β‖ sẽ bất công!\nPhải chạy StandardScaler bên trong Pipeline trước Ridge/Lasso.", CORAL),
            ("2. KHÔNG phạt hệ số chặn β₀", "Hệ số chặn chỉ dịch chuyển trung bình ȳ — luôn giữ nguyên không phạt!", GOLD),
            ("3. Chọn λ tối ưu bằng K-Fold Cross-Validation", "Dùng RidgeCV / LassoCV quét λ trên thang log (10⁻⁴ → 10⁺²) để tìm đáy MSE!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Phân biệt Ridge, Lasso và Elastic Net", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Bạn có 200 biến đầu vào, trong đó nhiều nhóm biến tương quan rất mạnh với nhau,\nvà bạn vẫn muốn loại bỏ các biến nhiễu thừa. Nên dùng phương pháp nào?", GOLD),
            ("Đáp án chuẩn xác", "Dùng ELASTIC NET! Lasso đơn thuần sẽ chỉ chọn ngẫu nhiên 1 biến trong nhóm tương quan\nvà xóa hết các biến còn lại; Elastic Net vừa chọn lọc thưa vừa giữ ổn định cả nhóm!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=11.0)
        self.wait(5.0)
