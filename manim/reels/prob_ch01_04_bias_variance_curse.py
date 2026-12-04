"""Reel 01-04 (>= 3 phút): Học có giám sát, Đánh đổi Bias-Variance & Lời nguyền số chiều."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

rng = np.random.default_rng(7)
X_DATA = np.linspace(0.05, 0.95, 11)
Y_TRUE_FN = lambda x: np.sin(2.0 * np.pi * x) * 0.75
Y_DATA = Y_TRUE_FN(X_DATA) + rng.normal(0, 0.18, size=len(X_DATA))
X_GRID = np.linspace(0.0, 1.0, 120)
COEFFS = {d: np.polyfit(X_DATA, Y_DATA, d) for d in [1, 3, 9]}
assert len(COEFFS) == 3

class SupervisedBiasVariance(Scene):
    def construct(self):
        stars = make_starfield(85, seed=104)
        self.add(stars)
        badge = view_caption("CHƯƠNG 1 · BÀI 04 · HỌC CÓ GIÁM SÁT", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Đánh Đổi Bias–Variance\n& Lời Nguyền Số Chiều", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: What is Supervised Learning? (~26s)
        act_banner(self, 1, "Bài Toán Học Có Giám Sát", "Tìm hàm f̂(x) xấp xỉ quy luật thật f(x) từ dữ liệu có nhiễu y = f(x) + ε", color=GOLD, hold=5.0)
        step_cards(self, "Ba nguồn sai số không thể tránh khỏi", [
            ("1. Độ chệch (Bias²)", "Mô hình quá đơn giản (đường thẳng cho dữ liệu cong)\n→ bỏ lỡ quy luật thật (Underfitting).", CORAL),
            ("2. Phương sai (Variance)", "Mô hình quá linh hoạt → học thuộc cả nhiễu ngẫu nhiên ε\n→ thay mẫu mới là dự đoán nhảy loạn (Overfitting).", PINK),
            ("3. Nhiễu bất khả khử (σ²)", "Giới hạn tự nhiên của dữ liệu — không mô hình nào phá vỡ được!", GOLD),
        ], y_start=2.1, dy=2.25, step_hold=6.0)
        clear_except(self, keep)

        # ACT 2: Live Polynomial Degree Morph d = 1 -> 3 -> 9 (~48s)
        act_banner(self, 2, "Trực Quan Hóa Đa Thức Bậc 1 → 3 → 9", "Quan sát đường khớp biến đổi đồng bộ với đường cong chữ U MSE", color=CYAN, hold=4.5)

        stage = make_projection_stage(size=5.4, center_y=0.55, grid_n=6, active_edges=("bottom", "left"))
        x0, x1, cy = -2.4, 2.4, 0.55
        def to_s(x, y): return np.array([x0 + x*(x1-x0), cy + np.clip(y, -1.35, 1.35)*1.65, 0.0])

        true_c = DashedVMobject(VMobject(color=MINT, stroke_width=2.5, stroke_opacity=0.7).set_points_smoothly([to_s(x, Y_TRUE_FN(x)) for x in X_GRID]), num_dashes=26)
        dots = VGroup(*[Dot(to_s(x, y), radius=0.075, color=GOLD) for x, y in zip(X_DATA, Y_DATA)])

        def make_poly(deg, col):
            ys = np.polyval(COEFFS[deg], X_GRID)
            pts = [to_s(x, y) for x, y in zip(X_GRID, ys)]
            return VGroup(
                VMobject(color=col, stroke_width=8, stroke_opacity=0.22).set_points_smoothly(pts),
                VMobject(color=col, stroke_width=4).set_points_smoothly(pts),
            )

        # U-curve MSE below
        u_x0, u_x1, u_y0 = -3.3, 3.3, -5.55
        ds = np.linspace(1.0, 9.0, 80)
        bias2 = 0.85 * np.exp(-0.55 * (ds - 1.0))
        var_c = 0.025 * np.exp(0.45 * (ds - 1.0))
        mse_c = bias2 + var_c + 0.12
        def u_pt(d, v): return np.array([u_x0 + ((d-1.0)/8.0)*(u_x1-u_x0), u_y0 + min(v, 1.35)*1.15, 0.0])

        u_mse = VMobject(color=GOLD, stroke_width=3.5).set_points_smoothly([u_pt(d, v) for d, v in zip(ds, mse_c)])
        u_bias = DashedVMobject(VMobject(color=CORAL, stroke_width=2.0, stroke_opacity=0.7).set_points_smoothly([u_pt(d, v) for d, v in zip(ds, bias2)]), num_dashes=18)
        u_var = DashedVMobject(VMobject(color=PINK, stroke_width=2.0, stroke_opacity=0.7).set_points_smoothly([u_pt(d, v) for d, v in zip(ds, var_c)]), num_dashes=18)
        u_lbl = Text("Tổng MSE (vàng) = Bias² (đỏ) + Var (hồng) + σ²", font=SANS, font_size=21, color=GOLD).move_to([0, -6.1, 0])

        self.play(FadeIn(stage), Create(true_c), FadeIn(dots), Create(u_mse), Create(u_bias), Create(u_var), FadeIn(u_lbl), run_time=1.3)

        c1, c3, c9 = make_poly(1, CORAL), make_poly(3, CYAN), make_poly(9, PINK)
        lbl1 = view_caption("Bậc d = 1: Underfitting (Độ chệch cao, sai cả Train lẫn Test)", color=CORAL, size=24, y=-2.85)
        lbl3 = view_caption("Bậc d = 3: Sweet Spot — cân bằng tối ưu ngoài mẫu!", color=CYAN, size=25, y=-2.85)
        lbl9 = view_caption("Bậc d = 9: Overfitting (Train ≈ 0 nhưng Test bùng nổ!)", color=PINK, size=24, y=-2.85)
        u_dot = Dot(u_pt(1.0, mse_c[0]), radius=0.11, color=WHITE)

        self.play(Create(c1), FadeIn(lbl1), FadeIn(u_dot), run_time=1.4)
        self.wait(7.5)

        idx3 = int(round((3.0 - 1.0) / 8.0 * 79))
        self.play(ReplacementTransform(c1, c3), ReplacementTransform(lbl1, lbl3), u_dot.animate.move_to(u_pt(3.0, mse_c[idx3])), run_time=2.5)
        self.wait(8.0)

        self.play(ReplacementTransform(c3, c9), ReplacementTransform(lbl3, lbl9), u_dot.animate.move_to(u_pt(9.0, mse_c[79])), run_time=2.5)
        self.wait(8.5)
        clear_except(self, keep)

        # ACT 3: Worked Numerical Verification of MSE = Bias^2 + Var (~36s)
        act_banner(self, 3, "Kiểm Chứng Phân Rã MSE Bằng Số", "Giá trị thật f(x₀) = 10; 2 mô hình dự đoán trên 3 tập huấn luyện", color=LAVENDER, hold=4.5)
        step_cards(self, "So sánh Mô hình A (cứng) vs Mô hình B (linh hoạt)", [
            ("Mô hình A: dự đoán [7, 8, 9]", "Trung bình = 8 ⇒ Bias = −2 (Bias² = 4.00).\nPhương sai Var = 0.67  ⇒  Tổng MSE = 4.67.", CORAL),
            ("Mô hình B: dự đoán [6, 10, 14]", "Trung bình = 10 ⇒ Bias = 0 (không chệch!).\nNhưng Var = 10.67  ⇒  Tổng MSE = 10.67 (tệ gấp đôi A!).", PINK),
            ("Bài học quan trọng", "Đôi khi chấp nhận MỘT CHÚT độ chệch (Ridge/Lasso)\ngiúp giảm mạnh phương sai và hạ tổng MSE xuống thấp nhất!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.0)
        clear_except(self, keep)

        # ACT 4: Curse of Dimensionality Live Volume Collapse (~42s)
        act_banner(self, 4, "Lời Nguyền Số Chiều (Curse of Dimensionality)", "Khi tăng số chiều d: cần bao nhiêu điểm để phủ đều không gian?", color=PINK, hold=4.5)

        d_trk = ValueTracker(1.0)
        def get_curse():
            dv = int(round(d_trk.get_value()))
            # Fraction of hypercube inside inner core [0.1, 0.9]^d = 0.8^d
            core = (0.8 ** dv) * 100.0
            shell = 100.0 - core
            pts_needed = 10 ** min(dv, 9)
            g = VGroup()
            t1 = Text(f"Số chiều d = {dv:2d}   |   Lưới 10 điểm/trục cần: 10^{dv} điểm!", font=SANS, font_size=25, color=GOLD)
            if t1.width > 7.9: t1.scale_to_fit_width(7.9)
            t1.move_to([0, 2.35, 0])
            # Core vs Shell bar
            t2 = Text(f"Thể tích phần LÕI [0.1, 0.9]^d: {core:5.1f}%  |  VỎ BIÊN: {shell:5.1f}%", font=SANS, font_size=23, color=CYAN)
            if t2.width > 7.9: t2.scale_to_fit_width(7.9)
            t2.move_to([0, 0.85, 0])
            bg = RoundedRectangle(width=7.0, height=0.72, corner_radius=0.16, color=PINK, fill_color="#351023", fill_opacity=0.92, stroke_width=2.0).move_to([0, -0.15, 0])
            w_core = max(0.08, (core / 100.0) * 6.84)
            bar = RoundedRectangle(width=w_core, height=0.52, corner_radius=0.12, fill_color=CYAN, fill_opacity=0.92, stroke_width=0).move_to(bg.get_center()).align_to(bg, LEFT).shift(RIGHT * 0.08)
            note = Text("Trong không gian nhiều chiều, hầu như MỌI điểm đều nằm sát biên\nvà cách xa nhau như nhau → KNN và lưới đều sụp đổ!", font=SANS, font_size=22, color=WHITE, line_spacing=1.3)
            if note.width > 7.6: note.scale_to_fit_width(7.6)
            note.move_to([0, -2.15, 0])
            g.add(t1, t2, bg, bar, note)
            return g

        curse = always_redraw(get_curse)
        self.add(curse)
        self.play(d_trk.animate.set_value(20.0), run_time=10.5, rate_func=linear)
        self.wait(6.0)
        clear_except(self, keep)

        # ACT 5: Synthesis (~26s)
        act_banner(self, 5, "Tổng Kết Học Có Giám Sát", "MSE = Bias² + Var + σ² · Đừng tối ưu mù quáng sai số huấn luyện", color=MINT, hold=4.0)
        step_cards(self, "Chiến lược chống Overfitting thực chiến", [
            ("1. Chọn độ phức tạp bằng tập Validation / CV", "Luôn đánh giá trên dữ liệu mô hình CHƯA từng thấy!", CYAN),
            ("2. Giảm chiều & Điều chuẩn (Regularization)", "Dùng PCA, Ridge/Lasso để thuần hóa không gian nhiều chiều!", GOLD),
        ], y_start=1.4, dy=2.55, step_hold=7.5)
        self.wait(3.0)
