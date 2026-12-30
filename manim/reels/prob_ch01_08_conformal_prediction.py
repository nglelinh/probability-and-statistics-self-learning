"""Reel 01-08 (>= 3 phút): Conformal Prediction — Bảo chứng độ phủ hữu hạn mẫu."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

RESIDUALS = [0.4, 1.7, 0.2, 1.1, 2.3, 0.8, 1.5, 0.6, 1.9]
SORTED_R = sorted(RESIDUALS)
k_idx = math.ceil((len(SORTED_R) + 1) * (1.0 - 0.2))
Q_HAT = SORTED_R[k_idx - 1]
assert k_idx == 8 and abs(Q_HAT - 1.9) < 1e-9

class ConformalPrediction(Scene):
    def construct(self):
        stars = make_starfield(85, seed=108)
        self.add(stars)
        badge = view_caption("CHƯƠNG 1 · BÀI 11 · THỐNG KÊ TÍNH TOÁN HIỆN ĐẠI", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Conformal Prediction\nBảo Chứng Độ Phủ 80%", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Why Conformal Prediction is a breakthrough (~34s)
        act_banner(self, 1, "Bài Toán Khoảng Dự Đoán Cho AI Hộp Đen", "Mạng nơ-ron, XGBoost, LLM — làm sao biết dự đoán chắc chắn tới đâu?", color=GOLD, hold=5.0)
        step_cards(self, "Ba siêu năng lực của Conformal Prediction", [
            ("1. Không cần giả định phân phối chuẩn", "Dữ liệu lệch, nhiều đỉnh, nhiễu lạ đều chạy được!\nChỉ cần giả định rất nhẹ: tính hoán đổi (Exchangeability).", CYAN),
            ("2. Bọc ngoài MỌI mô hình bất kỳ", "Dùng được cho Hồi quy tuyến tính, Random Forest, Neural Net...\nKhông cần sửa kiến trúc hay huấn luyện lại mô hình!", GOLD),
            ("3. Bảo chứng toán học hữu hạn mẫu", "P(Y_new ∈ C(X_new)) ≥ 1 − α đúng với MỌI cỡ mẫu n,\nkhông cần chờ tiệm cận n → ∞!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=7.5)
        clear_except(self, keep)

        # ACT 2: Live Sorting of 9 Calibration Residuals (~46s)
        act_banner(self, 2, "Quy Trình Split Conformal (n = 9, α = 0.2)", "Sắp xếp 9 sai số hiệu chuẩn rᵢ = |yᵢ − ŷᵢ| để tìm ngưỡng q̂", color=CYAN, hold=4.5)

        step1 = view_caption("Bước 1: Tính 9 điểm không phù hợp rᵢ = |yᵢ − ŷᵢ| trên tập Calibration", color=GOLD, size=23, y=3.35)
        self.play(FadeIn(step1), run_time=0.7)

        bars = VGroup()
        xs = np.linspace(-3.2, 3.2, 9)
        base_y = -0.35
        for i, r in enumerate(RESIDUALS):
            h = r * 1.15
            rect = RoundedRectangle(width=0.52, height=h, corner_radius=0.08, color=CYAN, fill_color=CYAN, fill_opacity=0.78, stroke_width=1.6)
            rect.move_to([xs[i], base_y + h / 2.0, 0])
            lbl = Text(f"{r:.1f}", font=SANS, font_size=19, color=WHITE).next_to(rect, UP, buff=0.10)
            bars.add(VGroup(rect, lbl))

        self.play(FadeIn(bars, shift=UP * 0.25), run_time=1.2)
        self.wait(5.0)

        step2 = view_caption("Bước 2: Sắp xếp tăng dần r₍₁₎ ≤ r₍₂₎ ≤ ··· ≤ r₍₉₎", color=TEAL, size=24, y=-1.35)
        self.play(FadeIn(step2), run_time=0.6)
        order = np.argsort(RESIDUALS)
        self.play(*[bars[orig_idx].animate.shift(RIGHT * (xs[rank] - xs[orig_idx])) for rank, orig_idx in enumerate(order)], run_time=2.5, rate_func=smooth)
        self.wait(5.0)

        # Highlight 8th smallest (q_hat = 1.9)
        idx_q = int(order[k_idx - 1])
        q_lbl = view_caption("Bước 3: Chọn bậc k = ⌈(n + 1)(1 − α)⌉ = ⌈10 × 0.8⌉ = 8  ⇒  q̂ = 1.9!", color=PINK, size=24, y=-2.35)
        self.play(bars[idx_q][0].animate.set_color(PINK).set_fill(PINK, opacity=0.95), FadeIn(q_lbl), run_time=1.0)
        self.wait(6.5)

        why_box = RoundedRectangle(width=7.9, height=1.85, corner_radius=0.22, color=LAVENDER, fill_color="#111026", fill_opacity=0.95, stroke_width=2.2).move_to([0, -4.45, 0])
        why_t = Text("Vì sao công thức có (n + 1) thay vì n?\nĐể tính luôn điểm kiểm tra mới (tổng n + 1 điểm hoán đổi được)!\nXác suất sai số mới r_new ≤ r₍₈₎ luôn ≥ 8 / 10 = 80%!", font=SANS, font_size=21, color=WHITE, line_spacing=1.3)
        if why_t.width > 7.3: why_t.scale_to_fit_width(7.3)
        why_t.move_to(why_box.get_center())
        self.play(FadeIn(why_box), FadeIn(why_t), run_time=0.9)
        self.wait(8.5)
        clear_except(self, keep)

        # ACT 3: Live Glowing Prediction Band [y_hat - q_hat, y_hat + q_hat] (~42s)
        act_banner(self, 3, "Dựng Dải Dự Đoán Trên Tập Kiểm Tra", "Bọc dải [ŷ(x) − 1.9, ŷ(x) + 1.9] quanh đường dự đoán của mô hình", color=PINK, hold=4.5)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("bottom", "left"))
        gx = np.linspace(0.0, 1.0, 60)
        cy = 0.35
        def spt(x, y): return np.array([-2.35 + x * 4.7, cy + y * 0.62, 0.0])
        y_hat = lambda x: 0.8 * np.sin(2.5 * np.pi * x)
        band_trk = ValueTracker(0.05)

        def get_band():
            q = band_trk.get_value()
            up_pts = [spt(x, y_hat(x) + q) for x in gx]
            lo_pts = [spt(x, y_hat(x) - q) for x in reversed(gx)]
            g = VGroup(
                Polygon(*(up_pts + lo_pts), fill_color=PINK, fill_opacity=0.22, stroke_width=0),
                VMobject(color=CYAN, stroke_width=3.8).set_points_smoothly([spt(x, y_hat(x)) for x in gx]),
                VMobject(color=PINK, stroke_width=2.4).set_points_smoothly(up_pts),
                VMobject(color=PINK, stroke_width=2.4).set_points_smoothly(list(reversed(lo_pts))),
                Text(f"Bán kính khoảng dự đoán q = ±{q:.2f}", font=SANS, font_size=26, color=GOLD).move_to([0, -3.15, 0])
            )
            return g

        band_v = always_redraw(get_band)
        self.play(FadeIn(stage), run_time=0.8)
        self.add(band_v)
        self.play(band_trk.animate.set_value(Q_HAT), run_time=6.0, rate_func=smooth)
        self.wait(4.5)

        # Drop 10 test dots (9 inside, 1 outside -> 90% >= 80%)
        rng = np.random.default_rng(108)
        tx = np.linspace(0.08, 0.92, 10)
        errs = [0.6, -1.1, 0.4, 1.5, -0.8, 2.25, -1.4, 0.9, -0.5, 1.2]
        tdots = VGroup(*[
            Dot(spt(x, y_hat(x) + e), radius=0.095, color=MINT if abs(e) <= Q_HAT else CORAL)
            for x, e in zip(tx, errs)
        ])
        t_lbl = view_caption("9/10 điểm mới nằm gọn trong dải hồng (độ phủ 90% ≥ 80%)!", color=MINT, size=24, y=-4.15)
        self.play(FadeIn(tdots, scale=0.8), FadeIn(t_lbl), run_time=1.2)
        self.wait(7.5)
        clear_except(self, keep)

        # ACT 4: Modern Extensions (LLM Evaluation & Distribution Shift) (~36s)
        act_banner(self, 4, "Cạm Bẫy & Mở Rộng Hiện Đại", "Khi nào Conformal Prediction mất bảo chứng?", color=LAVENDER, hold=4.5)
        step_cards(self, "Lưu ý quan trọng khi áp dụng thực tế", [
            ("1. Trượt phân phối (Distribution Shift)", "Nếu dữ liệu tương lai khác hẳn tập Calibration (ví dụ khủng hoảng),\ntính hoán đổi bị phá vỡ → cần Weighted / Adaptive Conformal!", CORAL),
            ("2. Conformal trong đánh giá LLM", "Thay vì tin 1 câu trả lời duy nhất, xuất ra tập ứng viên nhỏ nhất\nsao cho xác suất chứa đáp án đúng ≥ 1 − α!", CYAN),
            ("3. Mô hình càng tốt → khoảng càng HẸP", "Bảo chứng độ phủ luôn giữ nguyên ≥ 80%, nhưng mô hình dự đoán\ncàng chính xác thì q̂ càng nhỏ và khoảng càng hữu ích!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=7.8)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~30s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Kiểm chứng công thức phân vị Conformal", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Nếu tập hiệu chuẩn có n = 19 điểm và ta muốn độ phủ 90% (α = 0.1),\nta cần lấy sai số lớn thứ mấy sau khi sắp xếp tăng dần?", GOLD),
            ("Đáp án chuẩn xác", "k = ⌈(19 + 1) × (1 − 0.1)⌉ = ⌈20 × 0.9⌉ = 18!\nTức là lấy sai số r₍₁₈₎ (lớn thứ nhì trong 19 điểm hiệu chuẩn).", MINT),
        ], y_start=1.4, dy=2.65, step_hold=9.0)
        self.wait(4.0)
