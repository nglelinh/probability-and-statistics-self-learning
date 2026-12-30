"""Reel 01-07 (>= 3 phút): Lựa chọn mô hình — AIC vs BIC khi cỡ mẫu n tăng."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

assert math.log(8) > 2.0 and math.log(7) < 2.0

class ModelSelectionAICBIC(Scene):
    def construct(self):
        stars = make_starfield(85, seed=107)
        self.add(stars)
        badge = view_caption("CHƯƠNG 1 · BÀI 07 · LỰA CHỌN MÔ HÌNH", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Tiêu Chí AIC vs BIC:\nPhạt Độ Phức Tạp", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Occam's Razor in Statistics (~34s)
        act_banner(self, 1, "Dao Cạo Occam Trong Thống Kê", "Thêm tham số luôn làm tăng log-likelihood — làm sao dừng đúng lúc?", color=GOLD, hold=5.0)
        step_cards(self, "Công thức chung: Độ không khớp + Mức phạt", [
            ("Độ khớp dữ liệu: −2·ln(L̂)", "Giá trị càng NHỎ chứng tỏ mô hình khớp dữ liệu càng tốt.\nNhưng nếu chỉ tối thiểu hóa phần này → chắc chắn Overfitting!", CORAL),
            ("AIC (Akaike Information Criterion)", "AIC = −2·ln(L̂) + 2k.\nMỗi tham số thêm vào bị phạt cố định đúng 2 đơn vị (mọi n).", CYAN),
            ("BIC (Bayesian Information Criterion)", "BIC = −2·ln(L̂) + k·ln(n).\nMức phạt tăng theo ln(n) → càng nhiều dữ liệu, phạt càng nặng!", PINK),
        ], y_start=2.1, dy=2.25, step_hold=7.5)
        clear_except(self, keep)

        # ACT 2: Live Sweep n = 3..500 comparing AIC vs BIC (~48s)
        act_banner(self, 2, "Cuộc Đua Mức Phạt Khi n Tăng", "So sánh trực tiếp phạt = 2 (AIC) và phạt = ln(n) (BIC)", color=CYAN, hold=4.5)

        stage = make_projection_stage(size=5.4, center_y=0.45, grid_n=6, active_edges=("bottom", "left"))
        x0, x1, y0, y1 = -2.4, 2.4, -1.95, 2.85
        def to_pt(n, pen):
            lx = (math.log(n) - math.log(3.0)) / (math.log(500.0) - math.log(3.0))
            return np.array([x0 + lx * (x1 - x0), y0 + (pen / 7.0) * (y1 - y0), 0.0])

        lbl_x = Text("Cỡ mẫu n (3 → 500, thang log)", font=SANS, font_size=21, color=TEAL).move_to([0, -2.55, 0])
        lbl_aic = Text("AIC phạt = 2", font=SANS, font_size=21, color=CYAN).move_to([1.35, to_pt(500, 2.0)[1] - 0.34, 0])
        lbl_bic = Text("BIC phạt = ln(n)", font=SANS, font_size=21, color=PINK).move_to([1.15, to_pt(300, math.log(300))[1] + 0.34, 0])
        self.play(FadeIn(stage), FadeIn(lbl_x), FadeIn(lbl_aic), FadeIn(lbl_bic), run_time=1.0)

        n_trk = ValueTracker(3.0)
        def get_curves():
            nm = n_trk.get_value()
            ns = np.geomspace(3.0, max(3.1, nm), 60)
            pts_a = [to_pt(v, 2.0) for v in ns]
            pts_b = [to_pt(v, math.log(v)) for v in ns]
            return VGroup(
                VMobject(color=CYAN, stroke_width=4).set_points_smoothly(pts_a),
                VMobject(color=PINK, stroke_width=8, stroke_opacity=0.20).set_points_smoothly(pts_b),
                VMobject(color=PINK, stroke_width=4).set_points_smoothly(pts_b),
                Dot(pts_a[-1], radius=0.08, color=CYAN),
                Dot(pts_b[-1], radius=0.09, color=WHITE),
            )

        def get_status():
            nm = int(round(n_trk.get_value()))
            ln_n = math.log(max(3, nm))
            d_aic = -9.0 + 4.0
            d_bic = -9.0 + 2.0 * ln_n
            pick_b = "Chọn B (phức tạp)" if d_bic < 0 else "Chọn A (đơn giản!)"
            col_b = CYAN if d_bic < 0 else GOLD
            t1 = Text(f"n = {nm:3d}  |  Phạt AIC = 2.00   vs   BIC = ln(n) = {ln_n:.2f}", font=SANS, font_size=24, color=WHITE)
            if t1.width > 7.9: t1.scale_to_fit_width(7.9)
            t1.move_to([0, -3.5, 0])
            t2 = Text(f"ΔAIC = {d_aic:+.1f} → Chọn B   |   ΔBIC = {d_bic:+.1f} → {pick_b}", font=SANS, font_size=24, color=col_b)
            if t2.width > 7.9: t2.scale_to_fit_width(7.9)
            t2.move_to([0, -4.2, 0])
            return VGroup(t1, t2)

        curves = always_redraw(get_curves)
        status = always_redraw(get_status)
        self.add(curves, status)

        # Milestone 1: crossover n = 8 (ln 8 = 2.08 > 2)
        self.play(n_trk.animate.set_value(8.0), run_time=3.5, rate_func=linear)
        m1 = view_caption("Từ n ≥ 8: ln(n) > 2 ⇒ BIC bắt đầu phạt nặng hơn AIC!", color=GOLD, size=24, y=-5.15)
        self.play(FadeIn(m1), run_time=0.5)
        self.wait(4.5)

        # Milestone 2: n = 90 (dBIC flips sign!)
        self.play(FadeOut(m1), run_time=0.4)
        self.play(n_trk.animate.set_value(100.0), run_time=5.5, rate_func=linear)
        m2 = view_caption("Tại n = 100 (ln n = 4.61): BIC đảo chiều chọn mô hình gọn A!", color=PINK, size=24, y=-5.15)
        self.play(FadeIn(m2), run_time=0.5)
        self.wait(5.0)

        self.play(n_trk.animate.set_value(500.0), run_time=4.5, rate_func=linear)
        self.wait(5.0)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation (~38s)
        act_banner(self, 3, "Tự Tay Tính AIC & BIC Khi n = 100", "So sánh Mô hình A (k = 3) vs Mô hình B (k = 5, giảm −2·ln L thêm 9.0)", color=LAVENDER, hold=4.5)
        step_cards(self, "Tính từng con số cụ thể", [
            ("Mô hình A (k = 3, −2·ln L = 200.0)", "AIC(A) = 200 + 2(3) = 206.0\nBIC(A) = 200 + 3·ln(100) = 200 + 13.82 = 213.82.", CYAN),
            ("Mô hình B (k = 5, −2·ln L = 191.0)", "AIC(B) = 191 + 2(5) = 201.0  (nhỏ hơn A 5.0 → AIC chọn B!)\nBIC(B) = 191 + 5·ln(100) = 191 + 23.03 = 214.03 (> A → BIC chọn A!).", PINK),
            ("Vì sao hai tiêu chí bất đồng?", "AIC tối ưu sai số DỰ BÁO (tương đương LOOCV tiệm cận).\nBIC nhất quán tìm ĐÚNG mô hình thật (bác bỏ biến yếu khi n lớn)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 4: Companion Criteria (Adjusted R^2 & Mallows' Cp) (~34s)
        act_banner(self, 4, "Các Tiêu Chí Cùng Họ", "Liên hệ giữa AIC, Mallows' Cp và Adjusted R²", color=MINT, hold=4.5)
        step_cards(self, "Bản đồ chọn tiêu chí nhanh", [
            ("Mallows' Cₚ = SSEₚ/σ̂² − n + 2p", "Với hồi quy tuyến tính sai số chuẩn, Cₚ tương đương hệt AIC!\nMô hình tốt có Cₚ ≈ p (không chệch, không dư biến).", CYAN),
            ("Adjusted R²", "Phạt bậc tự do (n − p − 1) nên KHÔNG tăng ảo khi thêm biến rác.\nPhạt nhẹ hơn cả AIC và BIC.", GOLD),
            ("Khi nào dùng gì?", "Mục tiêu DỰ BÁO: ưu tiên AIC hoặc K-Fold CV.\nMục tiêu DIỄN GIẢI / tìm đúng nhân tố thật: ưu tiên BIC!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=7.5)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~30s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Kiểm tra nhanh AIC vs BIC", color=GOLD, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Có thể so sánh AIC của 2 mô hình được huấn luyện\ntrên HAI tập dữ liệu khác nhau (ví dụ bỏ khác số dòng thiếu) không?", GOLD),
            ("Đáp án chuẩn xác", "TUYỆT ĐỐI KHÔNG! Log-likelihood phụ thuộc trực tiếp vào cỡ mẫu n\nvà chính bộ dữ liệu đó — chỉ so sánh AIC/BIC trên CÙNG 1 tập dữ liệu!", CORAL),
        ], y_start=1.4, dy=2.65, step_hold=9.0)
        self.wait(4.0)
