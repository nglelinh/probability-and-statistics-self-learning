"""Reel 07-01 (>= 3 phút): Tương quan, Tương quan giả & Bình phương tối thiểu (OLS)."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

XS = np.array([-1.5, -0.5, 0.5, 1.5])
YS = np.array([-1.2, -0.1, 0.7, 1.4])
YS = YS - np.mean(YS)
B_OPT = float(np.sum(XS * YS) / np.sum(XS * XS))
SSE_OPT = float(np.sum((YS - B_OPT * XS)**2))
assert 0.8 < B_OPT < 0.95 and SSE_OPT < 0.15

class OLSMinimizingSquares(Scene):
    def construct(self):
        stars = make_starfield(85, seed=701)
        self.add(stars)
        badge = view_caption("CHƯƠNG 7 · BÀI 01 · TƯƠNG QUAN & HỒI QUY ĐƠN", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Bình Phương Tối Thiểu\n& Hệ Số Tương Quan r", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Tương Quan Pearson r & Cạm Bẫy", "r ∈ [−1, 1] đo độ mạnh tuyến tính — KHÔNG đo nhân quả hay phi tuyến!", color=GOLD, hold=5.0)
        step_cards(self, "Ba điều bắt buộc biết về tương quan", [
            ("1. Hệ số Pearson r", "r = Cov(X, Y) / (sₓ·s_y). Nếu r = 0 chỉ nói không có quan hệ TUYẾN TÍNH\n(hình parabol y = x² có r = 0 dù liên hệ chặt 100%!).", CYAN),
            ("2. Tương quan giả (Spurious Correlation)", "Doanh số kem và số ca đuối nước có r = +0.92!\nKem không gây đuối nước — biến gây nhiễu là NHIỆT ĐỘ MÙA HÈ!", CORAL),
            ("3. Hệ số Spearman ρ (Xếp hạng)", "Thay giá trị bằng thứ hạng (rank) trước khi tính Pearson →\nbắt được quan hệ đơn điệu phi tuyến và chống ngoại lai cực tốt!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 2, "Trực Quan Hóa Bình Phương Tối Thiểu (OLS)", "Xoay độ dốc β₁ qua trọng tâm (x̄, ȳ) để tổng diện tích ô vuông SSE nhỏ nhất!", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.4, center_y=0.45, grid_n=6, active_edges=("bottom", "left"))
        sc, cy = 1.15, 0.45
        def pt(x, y): return np.array([x * sc, cy + y * sc, 0.0])
        dots = VGroup(*[Dot(pt(x, y), radius=0.095, color=GOLD) for x, y in zip(XS, YS)])
        self.play(FadeIn(stage), FadeIn(dots), run_time=0.9)

        b_trk = ValueTracker(-0.25)
        def get_ols():
            b = b_trk.get_value()
            sse = float(np.sum((YS - b * XS)**2))
            is_opt = abs(b - B_OPT) < 0.04
            col = MINT if is_opt else CORAL
            g = VGroup()
            for x, y in zip(XS, YS):
                yh = b * x
                e = y - yh
                side = abs(e) * sc
                if side > 0.02:
                    p_d, p_l = pt(x, y), pt(x, yh)
                    sq = Square(side_length=side, color=col, fill_color=col, fill_opacity=0.26, stroke_width=1.8)
                    sq.move_to([p_d[0] + (side/2.0 if e >= 0 else -side/2.0), 0.5*(p_d[1]+p_l[1]), 0])
                    g.add(sq, Line(p_d, p_l, color=col, stroke_width=3.0))
            g.add(Line(pt(-2.1, -2.1*b), pt(2.1, 2.1*b), color=MINT if is_opt else CYAN, stroke_width=4.0))
            txt = Text(f"Độ dốc β₁ = {b:+.2f}   |   Tổng diện tích SSE = {sse:.2f}", font=SANS, font_size=25, color=col)
            if txt.width > 7.9: txt.scale_to_fit_width(7.9)
            txt.move_to([0, -3.25, 0])
            g.add(txt)
            return g

        ols = always_redraw(get_ols)
        self.add(ols)
        self.wait(3.0)
        self.play(b_trk.animate.set_value(1.65), run_time=5.5, rate_func=linear)
        self.wait(4.0)
        self.play(b_trk.animate.set_value(B_OPT), run_time=5.5, rate_func=smooth)
        m_ok = view_caption(f"Đạt cực tiểu toàn cục tại β̂₁ = {B_OPT:.2f} (SSE = {SSE_OPT:.2f})!", color=MINT, size=25, y=-4.35)
        self.play(FadeIn(m_ok), run_time=0.6)
        self.wait(7.0)
        clear_except(self, keep)

        act_banner(self, 3, "Ví Dụ Tính Tay Trên 4 Điểm Dữ Liệu", "Tính β̂₁, β̂₀ và hệ số xác định R² từ đầu đến cuối", color=LAVENDER, hold=4.5)
        step_cards(self, "Dữ liệu: (1, 2), (2, 3), (3, 5), (4, 6)", [
            ("Bước 1 · Trung bình & Tổng bình phương", "x̄ = 2.5,  ȳ = 4.0.\nSₓₓ = ∑(x − 2.5)² = 5.0  |  Sₓᵧ = ∑(x − 2.5)(y − 4) = 7.0  |  Sᵧᵧ = 10.0.", CYAN),
            ("Bước 2 · Hệ số hồi quy OLS", "β̂₁ = Sₓᵧ / Sₓₓ = 7.0 / 5.0 = 1.40.\nβ̂₀ = ȳ − β̂₁x̄ = 4.0 − 1.4(2.5) = 0.50  ⇒  ŷ = 0.5 + 1.4x!", GOLD),
            ("Bước 3 · Tương quan r và R²", "r = Sₓᵧ / √(Sₓₓ·Sᵧᵧ) = 7 / √50 = 0.990.\nR² = r² = 0.980 → đường thẳng giải thích 98% biến thiên của y!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "4 Giả Định LINE Của Hồi Quy Tuyến Tính", "Kiểm tra đồ thị phần dư để đảm bảo kết quả suy diễn hợp lệ", color=PINK, hold=4.5)
        step_cards(self, "Quy tắc ghi nhớ L – I – N – E", [
            ("L — Linearity & I — Independence", "Quan hệ trung bình tuyến tính theo x; các sai số εᵢ độc lập nhau\n(không tự tương quan theo thời gian).", CYAN),
            ("N — Normality & E — Equal Variance", "Sai số εᵢ ~ N(0, σ²) có phương sai KHÔNG ĐỔI theo x (Homoscedasticity).\nĐồ thị phần dư lý tưởng phải giống đám mây ngẫu nhiên không hình thù!", GOLD),
            ("Bẫy điểm đòn bẩy (High Leverage Point)", "1 điểm nằm rất xa x̄ có thể xoay hẳn đường hồi quy theo nó!\nLuôn kiểm tra Cook's Distance trước khi tin hệ số β̂₁.", CORAL),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Liên hệ giữa R² và r trong hồi quy đơn", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Trong hồi quy tuyến tính đơn, nếu hệ số tương quan r = −0.80,\nthì hệ số xác định R² bằng bao nhiêu và đường hồi quy dốc lên hay dốc xuống?", GOLD),
            ("Đáp án chuẩn xác", "R² = (−0.80)² = 0.64 (giải thích 64% biến thiên của Y)!\nVì r < 0 nên độ dốc β̂₁ = r·(s_y/s_x) < 0 → đường hồi quy dốc XUỐNG!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
