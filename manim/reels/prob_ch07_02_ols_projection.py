"""Reel 07-02 (>= 3 phút): Hồi quy đa biến — Phép chiếu trực giao OLS & Định lý Gauss-Markov."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

class OLSOrthogonalProjection(Scene):
    def construct(self):
        stars = make_starfield(85, seed=702)
        self.add(stars)
        badge = view_caption("CHƯƠNG 7 · BÀI 02 · HÌNH HỌC MA TRẬN OLS", color=GOLD, size=22, y=6.75)
        title = gradient_serif("OLS Là Phép Chiếu\nTrực Giao Xuống Col(X)", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Ba Góc Nhìn Thống Nhất Về OLS", "Đại số tuyến tính biến bài toán tối ưu p chiều thành 1 dòng hình học!", color=GOLD, hold=5.0)
        step_cards(self, "Từ phương trình y = Xβ + ε đến không gian cột", [
            ("1. Góc nhìn Giải tích (Đạo hàm = 0)", "Tối thiểu hóa L(β) = ‖y − Xβ‖₂² ⇒ đặt ∇L = −2Xᵀ(y − Xβ) = 0.\nThu ngay Phương trình chuẩn: (XᵀX)β̂ = Xᵀy!", CYAN),
            ("2. Góc nhìn Hình học (Phép chiếu)", "Mọi dự đoán Xβ đều nằm trong không gian cột Col(X).\nĐiểm gần y nhất trong Col(X) chính là hình chiếu vuông góc ŷ = Hy!", GOLD),
            ("3. Góc nhìn Thống kê (Gauss–Markov)", "Dưới giả định sai số trung bình 0 và đồng phương sai,\nOLS là ước lượng tuyến tính không chệch CÓ PHƯƠNG SAI NHỎ NHẤT (BLUE)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 2, "Mô Phỏng Phép Chiếu Trực Giao ŷ = Xβ̂", "Trượt vector Xβ trên mặt phẳng Col(X): khi nào độ dài ‖e‖ nhỏ nhất?", color=CYAN, hold=4.5)
        plane = Polygon([-3.5, -1.15, 0], [1.9, -1.95, 0], [3.6, -0.15, 0], [-1.8, 0.65, 0],
                        color=TEAL, fill_color="#071f24", fill_opacity=0.88, stroke_width=2.2)
        pl_lbl = Text("Không gian cột Col(X)", font=SANS, font_size=22, color=TEAL).move_to([1.65, -1.45, 0])
        origin = np.array([-1.6, -0.75, 0.0])
        y_tip = np.array([0.85, 2.55, 0.0])
        vec_y = Arrow(origin, y_tip, buff=0, color=GOLD, stroke_width=5.0)
        lbl_y = Text("y (dữ liệu thật)", font=SANS, font_size=23, color=GOLD).next_to(y_tip, UP, buff=0.12)
        self.play(FadeIn(plane), FadeIn(pl_lbl), GrowArrow(vec_y), FadeIn(lbl_y), run_time=1.2)

        x_trk = ValueTracker(-0.55)
        def get_proj():
            cx = x_trk.get_value()
            cand = np.array([cx, -0.75, 0.0])
            dist = float(np.linalg.norm(y_tip - cand))
            is_perp = abs(cx - 0.85) < 0.05
            col = MINT if is_perp else CORAL
            g = VGroup(
                Arrow(origin, cand, buff=0, color=CYAN, stroke_width=4.5),
                Arrow(cand, y_tip, buff=0, color=col, stroke_width=4.0),
                Text("ŷ = Xβ̂" if is_perp else "Xβ", font=SANS, font_size=22, color=CYAN).next_to(cand, DOWN, buff=0.18),
                Text("e ⊥ Col(X)!" if is_perp else f"‖e‖ = {dist:.2f}", font=SANS, font_size=22, color=col).next_to(0.5*(cand+y_tip), RIGHT, buff=0.18),
            )
            if is_perp:
                g.add(Square(side_length=0.32, color=MINT, stroke_width=2.5).move_to(cand + np.array([-0.16, 0.16, 0])))
            return g

        proj = always_redraw(get_proj)
        self.add(proj)
        self.wait(3.0)
        self.play(x_trk.animate.set_value(2.15), run_time=5.5, rate_func=linear)
        self.wait(4.0)
        self.play(x_trk.animate.set_value(0.85), run_time=5.5, rate_func=smooth)
        m_ok = view_caption("Chỉ khi e vuông góc Col(X) (Xᵀe = 0) thì ‖e‖ mới đạt cực tiểu!", color=MINT, size=24, y=-3.35)
        pyth = view_caption("Định lý Pythagore: ‖y‖² = ‖ŷ‖² + ‖e‖²  ⇒  SST = SSR + SSE!", color=GOLD, size=24, y=-4.25)
        self.play(FadeIn(m_ok), FadeIn(pyth), run_time=0.9)
        self.wait(7.5)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Giải Phương Trình Chuẩn 3×2", "Kiểm chứng trực giao Xᵀe = 0 bằng số cụ thể!", color=LAVENDER, hold=4.5)
        step_cards(self, "Cho X = [[1, 0], [1, 1], [1, 2]] và y = [1, 2, 2]ᵀ", [
            ("Bước 1 · Tính XᵀX và Xᵀy", "XᵀX = [[3, 3], [3, 5]]   (det = 15 − 9 = 6 ≠ 0 → khả nghịch!).\nXᵀy = [5, 6]ᵀ.", CYAN),
            ("Bước 2 · Giải β̂ = (XᵀX)⁻¹Xᵀy", "(XᵀX)⁻¹ = (1/6)·[[5, −3], [−3, 3]].\nβ̂ = (1/6)·[7, 3]ᵀ = [1.167, 0.500]ᵀ  ⇒  ŷ = [1.167, 1.667, 2.167]ᵀ.", GOLD),
            ("Bước 3 · Kiểm chứng trực giao Xᵀe = 0!", "Phần dư e = y − ŷ = [−0.167, +0.333, −0.167]ᵀ.\nTổng ∑eᵢ = 0 VÀ ∑xᵢeᵢ = 0 + 0.333 − 0.333 = 0 (vuông góc tuyệt đối!).", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Ma Trận Mũ H & Định Lý Gauss–Markov", "Hiểu cấu trúc đại số để biết khi nào OLS sụp đổ", color=PINK, hold=4.5)
        step_cards(self, "Ba tính chất vàng của ma trận chiếu H = X(XᵀX)⁻¹Xᵀ", [
            ("1. Đối xứng & Lũy đẳng (Hᵀ = H, H² = H)", "Chiếu một vector đã nằm trong Col(X) một lần nữa thì vẫn giữ nguyên nó!\nTổng đường chéo tr(H) = p + 1 = số tham số tự do của mô hình.", CYAN),
            ("2. Định lý Gauss–Markov (BLUE)", "OLS có phương sai nhỏ nhất trong mọi ước lượng TUYẾN TÍNH KHÔNG CHỆCH.\nChú ý: KHÔNG cần giả định sai số phân phối chuẩn để đạt BLUE!", GOLD),
            ("3. Khi nào (XᵀX)⁻¹ sụp đổ?", "Khi 2 cột x phụ thuộc tuyến tính (đa cộng tuyến hoàn hảo) hoặc p > n!\nKhi đó cần dùng QR/SVD hoặc thêm điều chuẩn Ridge (XᵀX + λI)⁻¹!", CORAL),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Thử thách tính trực giao của OLS", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Vì sao trong mọi mô hình OLS có chứa hệ số chặn β₀ (cột toàn số 1 trong X),\ntổng tất cả các phần dư ∑ eᵢ LUÔN BẰNG ĐÚNG 0?", GOLD),
            ("Đáp án chuẩn xác", "Vì Xᵀe = 0 đòi hỏi vector e phải vuông góc với MỌI cột của X!\nTích vô hướng giữa cột toàn số 1 và vector e chính là 1ᵀe = ∑ eᵢ = 0!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
