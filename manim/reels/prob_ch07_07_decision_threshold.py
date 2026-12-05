"""Reel 07-07 (>= 3 phút): Đường ranh giới quyết định & Dịch ngưỡng p = 0.5 → 0.2."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

rng = np.random.default_rng(707)
NEG_X = rng.normal(-1.1, 0.75, 16)
NEG_Y = rng.uniform(-1.7, 1.7, 16)
POS_X = rng.normal(1.0, 0.85, 16)
POS_Y = rng.uniform(-1.7, 1.7, 16)
def x_thr(p): return math.log(p / (1.0 - p)) / 1.6

class LogisticThresholdShift(Scene):
    def construct(self):
        stars = make_starfield(85, seed=707)
        self.add(stars)
        badge = view_caption("CHƯƠNG 7 · BÀI 07 · PHÂN LOẠI TUYẾN TÍNH", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Ranh Giới Quyết Định &\nDịch Ngưỡng p = 0.5 → 0.2", size=45, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Tách Bạch 'Dự Báo Xác Suất' & 'Ra Quyết Định'", "Mô hình Logistic chỉ xuất ra xác suất p̂ — CHÍNH BẠN mới là người chọn ngưỡng!", color=GOLD, hold=5.0)
        step_cards(self, "Hình học của ranh giới tuyến tính", [
            ("Ranh giới tại ngưỡng p = 0.50", "σ(wᵀx + b) = 0.5  ⇔  wᵀx + b = ln(0.5/0.5) = 0.\nĐó là một SIÊU PHẲNG vuông góc với vector trọng số w!", CYAN),
            ("Dịch ngưỡng sang p = τ bất kỳ", "σ(wᵀx + b) = τ  ⇔  wᵀx + b = ln(τ / (1 − τ)).\nĐường ranh giới dịch SONG SONG mà KHÔNG cần huấn luyện lại mô hình!", GOLD),
            ("Vì sao ngưỡng 0.5 thường SAI trong thực tế?", "Khi chi phí BỎ SÓT (False Negative: ung thư, gian lận) đắt gấp 10×\nchi phí BÁO ĐỘNG GIẢ (False Positive) → phải hạ ngưỡng τ xuống thấp!", PINK),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 2, "Mô Phỏng Dịch Ngưỡng Từ p = 0.50 → 0.20", "Quan sát đường vàng trượt sang trái: Recall tăng vọt, Precision giảm nhẹ!", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.4, center_y=0.45, grid_n=6, active_edges=("bottom", "left"))
        def pt(x, y): return np.array([np.clip(x, -2.5, 2.5) * 0.92, 0.45 + y * 1.1, 0.0])

        neg_dots = VGroup(*[Dot(pt(x, y), radius=0.08, color=CYAN) for x, y in zip(NEG_X, NEG_Y)])
        pos_dots = VGroup(*[Dot(pt(x, y), radius=0.088, color=PINK) for x, y in zip(POS_X, POS_Y)])
        leg = Text("● Xanh: Âm tính (y=0)   |   ● Hồng: Dương tính (y=1)", font=SANS, font_size=20, color=WHITE).move_to([0, 3.45, 0])
        self.play(FadeIn(stage), FadeIn(neg_dots), FadeIn(pos_dots), FadeIn(leg), run_time=1.0)

        p_trk = ValueTracker(0.50)
        def get_bound():
            pv = p_trk.get_value()
            xt = x_thr(pv)
            sx = pt(xt, 0)[0]
            tp = int(np.sum(POS_X >= xt))
            fp = int(np.sum(NEG_X >= xt))
            fn = int(np.sum(POS_X < xt))
            prec = tp / max(1, tp + fp) * 100.0
            rec = tp / max(1, tp + fn) * 100.0
            g = VGroup()
            if 2.7 > sx:
                g.add(Rectangle(width=2.7 - sx, height=5.3, fill_color=PINK, fill_opacity=0.14, stroke_width=0).move_to([0.5*(sx+2.7), 0.45, 0]))
            g.add(
                Line([sx, -2.25, 0], [sx, 3.15, 0], color=GOLD, stroke_width=4.0),
                Text(f"Ngưỡng p = {pv:.2f}  (logit = {math.log(pv/(1-pv)):+.2f})", font=SANS, font_size=25, color=GOLD).move_to([0, -3.15, 0]),
                Text(f"Recall (Bắt đúng) = {rec:.0f}%   |   Precision = {prec:.0f}%", font=SANS, font_size=24, color=MINT).move_to([0, -3.85, 0]),
            )
            return g

        bd = always_redraw(get_bound)
        self.add(bd)
        self.wait(4.5)
        self.play(p_trk.animate.set_value(0.35), run_time=4.5, rate_func=linear)
        self.wait(3.5)
        self.play(p_trk.animate.set_value(0.20), run_time=5.5, rate_func=smooth)
        m_ok = view_caption("Hạ ngưỡng xuống 0.20 giúp bắt trọn gần như 100% ca dương tính!", color=MINT, size=24, y=-4.85)
        self.play(FadeIn(m_ok), run_time=0.6)
        self.wait(6.5)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Tính Đường Ranh Giới Mới", "Mô hình z = −2.0 + 1.0·x₁ + 1.0·x₂: dịch từ p = 0.50 sang p = 0.20", color=LAVENDER, hold=4.5)
        step_cards(self, "Phương trình ranh giới dịch song song", [
            ("Tại ngưỡng mặc định p = 0.50", "ln(0.5 / 0.5) = 0  ⇒  −2 + x₁ + x₂ = 0  ⇔  x₁ + x₂ = 2.00.", CYAN),
            ("Tại ngưỡng sàng lọc p = 0.20", "ln(0.2 / 0.8) = ln(0.25) = −1.386!\n−2 + x₁ + x₂ = −1.386  ⇔  x₁ + x₂ = 0.614 (dịch lui mạnh!).", PINK),
            ("Ý nghĩa kinh tế (Ngưỡng tối ưu Bayes)", "Nếu chi phí bỏ sót C_FN = 400$ và chi phí kiểm tra nhầm C_FP = 100$:\nNgưỡng tối ưu τ* = C_FP / (C_FP + C_FN) = 100 / 500 = 0.20!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Khi Dữ Liệu Không Tách Tuyến Tính Được", "Giới hạn của siêu phẳng & cách mở rộng mượt mà", color=PINK, hold=4.5)
        step_cards(self, "Ba cách nâng cấp phân loại tuyến tính", [
            ("1. Tạo đặc trưng đa thức (x₁², x₁x₂, x₂²)", "Vẫn là Logistic tuyến tính theo tham số β, nhưng vẽ được ranh giới\nhình tròn, elip, parabol trong không gian gốc!", CYAN),
            ("2. Kiểm tra hiệu chỉnh xác suất (Calibration)", "Công thức ngưỡng tối ưu τ* = C_FP/(C_FP + C_FN) CHỈ ĐÚNG\nkhi p̂ đã được hiệu chỉnh thành xác suất thực!", GOLD),
            ("3. Dùng Precision–Recall Curve cho lớp hiếm", "Khi lớp dương < 5%, đường cong PR-AUC phản ánh trung thực hơn ROC-AUC!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Tính nhanh ngưỡng tối ưu theo chi phí", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Trong lọc email rác (Spam), chặn nhầm 1 email quan trọng của sếp (FP)\nđắt gấp 9 lần để lọt 1 email spam (FN). Ngưỡng quyết định tối ưu τ* là bao nhiêu?", GOLD),
            ("Đáp án chuẩn xác", "τ* = C_FP / (C_FP + C_FN) = 9 / (9 + 1) = 0.90 (90%)!\nPhải cực kỳ chắc chắn (p̂ ≥ 90%) mới dám đẩy email vào thư mục Spam!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=11.0)
        self.wait(5.0)
