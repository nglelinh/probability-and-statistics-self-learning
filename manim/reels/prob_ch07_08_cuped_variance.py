"""Reel 07-08 (>= 3 phút): GLM, CUPED giảm phương sai (1 − ρ²) & Double ML."""
import math
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

assert abs((1.0 - 0.8**2) - 0.36) < 1e-6

class CUPEDVarianceReduction(Scene):
    def construct(self):
        stars = make_starfield(85, seed=708)
        self.add(stars)
        badge = view_caption("CHƯƠNG 7 · BÀI 08 · GLM & HỒI QUY NHÂN QUẢ", color=GOLD, size=22, y=6.75)
        title = gradient_serif("CUPED & Causal ML:\nTăng Tốc A/B Test", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Từ Đường Thẳng OLS Tới Thế Giới Thực", "Khi dữ liệu là số đếm, lặp lại theo người dùng hoặc chạy A/B test đắt đỏ!", color=GOLD, hold=5.0)
        step_cards(self, "Ba bước tiến hóa của hồi quy hiện đại", [
            ("1. Mô hình tuyến tính tổng quát (GLM)", "Kết hợp hàm liên kết g(E[Y]) = Xβ với họ phân phối mũ:\nLogit (nhị phân), Log (Poisson/NegBin đếm), Gamma (chi tiêu dương).", CYAN),
            ("2. Mô hình hỗn hợp (Mixed-Effects Models)", "Khi mỗi người dùng có nhiều bản ghi (dữ liệu lặp lại/phân cấp):\nthêm Random Intercept uᵢ để không giả vờ các quan sát là độc lập!", GOLD),
            ("3. CUPED (Microsoft, 2013)", "Dùng dữ liệu TRƯỚC thí nghiệm X (hành vi quá khứ) để khử nhiễu nền\ncủa người dùng — rút ngắn thời gian chạy A/B test tới 3–4 lần!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 2, "Mô Phỏng CUPED Khi Tương Quan ρ Tăng", "Quan sát phương sai còn lại (1 − ρ²) và thời gian chạy A/B co ngắn!", color=CYAN, hold=4.5)
        rho_trk = ValueTracker(0.0)
        def get_vis():
            rho = rho_trk.get_value()
            rem = 1.0 - rho * rho
            speedup = 1.0 / rem
            g = VGroup()
            x0, x1, y0, y1 = -3.2, 3.2, 0.25, 2.95
            def cpt(r, v): return np.array([x0 + (r / 0.90)*(x1 - x0), y0 + v*(y1 - y0), 0.0])
            g.add(Line([x0, y0, 0], [x1, y0, 0], color=TEAL, stroke_width=2.0), Line([x0, y0, 0], [x0, y1, 0], color=TEAL, stroke_width=2.0))
            rs = [k * 0.02 for k in range(int(round(rho / 0.02)) + 1)]
            if len(rs) >= 2:
                pts = [cpt(r, 1.0 - r*r) for r in rs]
                g.add(VMobject(color=MINT, stroke_width=4.5).set_points_smoothly(pts), Dot(pts[-1], radius=0.095, color=WHITE))
            g.add(Text(f"Tương quan trước–trong thí nghiệm: ρ = {rho:.2f}", font=SANS, font_size=24, color=CYAN).move_to([0, -0.45, 0]))
            days = 28.0 * rem
            td = Text(f"Thời gian A/B: {days:.1f} ngày  (nhanh gấp {speedup:.1f}×!)", font=SANS, font_size=25, color=GOLD)
            if td.width > 7.8: td.scale_to_fit_width(7.8)
            g.add(td.move_to([0, -1.55, 0]))
            bg = RoundedRectangle(width=6.8, height=0.60, corner_radius=0.14, color=TEAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.8).move_to([0, -2.40, 0])
            w = max(0.35, rem * 6.6)
            bar = RoundedRectangle(width=w, height=0.42, corner_radius=0.10, fill_color=MINT if rem < 0.5 else CORAL, fill_opacity=0.92, stroke_width=0).move_to(bg.get_center()).align_to(bg, LEFT).shift(RIGHT * 0.1)
            g.add(bg, bar)
            return g

        vis = always_redraw(get_vis)
        self.add(vis)
        self.wait(3.5)
        self.play(rho_trk.animate.set_value(0.50), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(rho_trk.animate.set_value(0.85), run_time=6.0, rate_func=smooth)
        m_ok = view_caption("Với ρ = 0.85: giảm 72% phương sai — chạy 7.8 ngày thay vì 28 ngày!", color=MINT, size=24, y=-3.85)
        self.play(FadeIn(m_ok), run_time=0.7)
        self.wait(7.0)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Tính Độ Giảm Phương Sai CUPED", "Công thức: Y_CUPED = Y − θ·(X − X̄)  với  θ* = Cov(Y, X) / Var(X)", color=LAVENDER, hold=4.5)
        step_cards(self, "Kiểm chứng nhanh bằng số với ρ = 0.80", [
            ("Bước 1 · Tính không chệch của ước lượng", "Vì thí nghiệm chia ngẫu nhiên (A/B), E[X_A] = E[X_B] = X̄.\nDo đó E[Y_CUPED,A − Y_CUPED,B] = E[Y_A − Y_B] — KHÔNG HỀ CHỆCH!", CYAN),
            ("Bước 2 · Phương sai giảm đúng (1 − ρ²)", "Với ρ = 0.80:  1 − 0.80² = 1 − 0.64 = 0.36 (giảm tới 64% phương sai!).", GOLD),
            ("Bước 3 · Tiết kiệm thời gian chạy thử nghiệm", "Để giữ cùng độ mạnh kiểm định (Power 80%), cỡ mẫu cần thiết giảm còn 36%:\nThử nghiệm 30 ngày nay chỉ cần chạy 10.8 ngày (tiết kiệm gần 3 tuần)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Double Machine Learning (DML) Cho Dữ Liệu Quan Sát", "Khi KHÔNG thể chạy A/B test, làm sao loại bỏ biến nhiễu phi tuyến?", color=PINK, hold=4.5)
        step_cards(self, "Tư tưởng Frisch–Waugh–Lovell + Học máy hiện đại", [
            ("Bước 1 · Dự đoán kết quả Y từ biến nhiễu W", "Dùng XGBoost/RF (cross-fitting) để lấy phần dư Ỹ = Y − Ê[Y | W].", CYAN),
            ("Bước 2 · Dự đoán can thiệp T từ biến nhiễu W", "Lấy phần dư T̃ = T − Ê[T | W] (phần biến thiên độc lập với nhiễu W).", GOLD),
            ("Bước 3 · Hồi quy Ỹ theo T̃ để thu hiệu ứng nhân quả θ", "Hai bước trực giao hóa triệt tiêu thiên kiến regularization của ML →\ncho khoảng tin cậy hợp lệ cho tác động nhân quả thật!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Quy tắc vàng chống rò rỉ trong CUPED", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Trong CUPED, có được lấy biến X đo TRONG thời gian chạy thí nghiệm A/B\n(có thể bị ảnh hưởng bởi tính năng mới) làm biến hiệu chỉnh không?", GOLD),
            ("Đáp án chuẩn xác", "TUYỆT ĐỐI KHÔNG! Nếu X bị ảnh hưởng bởi tính năng mới thì E[X_A] ≠ E[X_B],\nsẽ làm méo lệch (chệch) hiệu ứng A/B! X BẮT BUỘC phải đo TRƯỚC thí nghiệm!", CORAL),
        ], y_start=1.4, dy=2.65, step_hold=11.0)
        self.wait(5.0)
