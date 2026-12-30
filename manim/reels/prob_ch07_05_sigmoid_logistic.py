"""Reel 07-05 (>= 3 phút): Hồi quy Logistic — Hàm Sigmoid, Odds Ratio & MLE."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

def sig(z): return 1.0 / (1.0 + math.exp(-z))
assert abs(sig(0.0) - 0.5) < 1e-9

class LogisticSigmoidOdds(Scene):
    def construct(self):
        stars = make_starfield(85, seed=705)
        self.add(stars)
        badge = view_caption("CHƯƠNG 7 · BÀI 05 · HỒI QUY LOGISTIC", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Hàm Sigmoid σ(z)\n& Tỷ Lệ Cược (Odds)", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Vì Sao Không Dùng OLS Cho Phân Loại?", "Đầu ra y ∈ {0, 1} nhưng đường thẳng β₀ + β₁x chạy tuột từ −∞ đến +∞!", color=CORAL, hold=5.0)
        step_cards(self, "Ba lý do cần Hồi quy Logistic", [
            ("1. Tràn biên xác suất", "Hồi quy tuyến tính có thể dự báo xác suất = −0.3 hoặc = 1.45 — vô nghĩa!\nHàm Sigmoid σ(z) = 1 / (1 + e⁻ᶻ) nén mượt mọi z ∈ ℝ vào đúng (0, 1).", CORAL),
            ("2. Ý nghĩa tuyến tính trên Log-Odds (Logit)", "ln(p / (1 − p)) = β₀ + β₁x.\nTăng x thêm 1 đơn vị ⇒ nhân tỷ lệ cược Odds lên đúng e^(β₁) lần!", CYAN),
            ("3. Học bằng MLE (Binary Cross-Entropy)", "Không dùng MSE (không lồi với Sigmoid!).\nLog-loss L = −∑ [y·ln(p) + (1−y)·ln(1−p)] là hàm LỒI chặt — 1 cực tiểu duy nhất!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 2, "Quan Sát Đường Cong Sigmoid σ(z)", "Trượt điểm z từ −4 đến +4: xem xác suất p và Odds = eᶻ biến thiên!", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.4, center_y=0.45, grid_n=6, active_edges=("bottom", "left"))
        def pt(z, p): return np.array([(z / 5.0) * 2.35, -1.75 + p * 4.4, 0.0])

        l05 = DashedLine(pt(-5, 0.5), pt(5, 0.5), color=GOLD, stroke_width=1.8, stroke_opacity=0.65)
        zs = np.linspace(-5.0, 5.0, 100)
        curve = VGroup(
            VMobject(color=CYAN, stroke_width=8, stroke_opacity=0.22).set_points_smoothly([pt(z, sig(z)) for z in zs]),
            VMobject(color=CYAN, stroke_width=4).set_points_smoothly([pt(z, sig(z)) for z in zs]),
        )
        bad_lin = DashedLine(pt(-4.0, -0.15), pt(4.0, 1.15), color=CORAL, stroke_width=2.2, stroke_opacity=0.6)
        self.play(FadeIn(stage), Create(l05), Create(bad_lin), Create(curve), run_time=1.2)

        z_trk = ValueTracker(-3.8)
        def get_bead():
            zv = z_trk.get_value()
            pv = sig(zv)
            odds = pv / max(1e-6, 1.0 - pv)
            pos = pt(zv, pv)
            return VGroup(
                Dot(pos, radius=0.16, color=PINK).set_opacity(0.35),
                Dot(pos, radius=0.085, color=WHITE),
                Text(f"z = {zv:+.2f}   →   p = σ(z) = {pv:.3f}", font=SANS, font_size=26, color=CYAN).move_to([0, -3.15, 0]),
                Text(f"Odds = p / (1 − p) = eᶻ = {odds:.2f}×", font=SANS, font_size=25, color=GOLD).move_to([0, -3.85, 0]),
            )

        bead = always_redraw(get_bead)
        self.add(bead)
        self.play(z_trk.animate.set_value(0.0), run_time=5.5, rate_func=linear)
        m1 = view_caption("Tại z = 0: p = 0.500 và Odds = 1.00× (ranh giới 50/50)!", color=GOLD, size=24, y=-4.85)
        self.play(FadeIn(m1), run_time=0.6)
        self.wait(4.5)
        self.play(FadeOut(m1), run_time=0.4)
        self.play(z_trk.animate.set_value(3.8), run_time=5.5, rate_func=linear)
        m2 = view_caption("Đạo hàm siêu đẹp: σ'(z) = σ(z)·(1 − σ(z)) → Gradient rất gọn!", color=MINT, size=24, y=-4.85)
        self.play(FadeIn(m2), run_time=0.6)
        self.wait(6.0)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Tính Odds Ratio & 1 Bước Gradient", "Mô hình z = −1.0 + 0.7·x (x = số giờ học), quan sát (x = 2, y = 1)", color=LAVENDER, hold=4.5)
        step_cards(self, "Ba phép tính cốt lõi của Hồi quy Logistic", [
            ("Bước 1 · Tính xác suất dự báo tại x = 2", "z = −1.0 + 0.7(2) = +0.40.\np̂ = 1 / (1 + e⁻⁰·⁴) = 1 / 1.670 = 0.599 (59.9% đậu!).", CYAN),
            ("Bước 2 · Diễn giải Odds Ratio = e^(0.7)", "e^(0.7) ≈ 2.01: học thêm 1 giờ làm TỶ LỆ CƯỢC đậu (p/(1−p))\ntăng gấp ĐÔI (2.01×) — chú ý: gấp đôi Odds, không phải gấp đôi p!", GOLD),
            ("Bước 3 · Gradient của Log-Loss cực kỳ thanh lịch", "∂L/∂β₁ = (p̂ − y)·x = (0.599 − 1.0) × 2 = −0.802.\nVới η = 0.1: β₁_mới = 0.7 − 0.1(−0.802) = 0.780!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Đánh Giá Phân Loại: Precision, Recall & ROC-AUC", "Accuracy 99% vẫn có thể là mô hình vô dụng khi dữ liệu mất cân bằng!", color=PINK, hold=4.5)
        step_cards(self, "Chọn đúng thước đo đánh giá phân loại", [
            ("Precision & Recall (F1-Score)", "Precision = TP/(TP+FP) (báo đúng bao nhiêu %?).\nRecall = TP/(TP+FN) (bắt được bao nhiêu % ca thật?).", CYAN),
            ("Đường cong ROC & Diện tích AUC", "AUC ∈ [0.5, 1.0]: xác suất mô hình chấm điểm 1 ca dương ngẫu nhiên\nCAO HƠN 1 ca âm ngẫu nhiên — không phụ thuộc ngưỡng cắt!", GOLD),
            ("Phân loại đa lớp (Softmax Regression)", "Tổng quát Sigmoid cho K lớp: P(y = k | x) = e^(zₖ) / ∑ e^(zⱼ).", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Kiểm chứng lại Odds vs Xác suất", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Nếu một sự kiện có xác suất p = 0.75 (75%),\nthì Odds = p / (1 − p) và Log-Odds = ln(Odds) bằng bao nhiêu?", GOLD),
            ("Đáp án chuẩn xác", "Odds = 0.75 / 0.25 = 3.0 (tỉ lệ 3 thắng : 1 thua)!\nLog-Odds = ln(3) ≈ +1.099 (dương vì p > 0.5).", MINT),
        ], y_start=1.4, dy=2.65, step_hold=11.0)
        self.wait(5.0)
