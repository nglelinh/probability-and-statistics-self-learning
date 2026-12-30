"""Reel 07-03 (>= 3 phút): Đánh giá mô hình OLS — Biến rác đánh lừa R² vs Adjusted R²."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

rng = np.random.default_rng(15)
N = 25
X_all = rng.normal(0, 1, size=(N, 12))
y = 2.0 * X_all[:, 0] - 1.5 * X_all[:, 1] + rng.normal(0, 1.4, size=N)
sst = float(np.sum((y - np.mean(y))**2))
R2S, ADJ_R2S = [], []
for p in range(1, 13):
    Xp = np.column_stack([np.ones(N), X_all[:, :p]])
    beta = np.linalg.lstsq(Xp, y, rcond=None)[0]
    r2 = 1.0 - float(np.sum((y - Xp @ beta)**2)) / sst
    adj = 1.0 - (1.0 - r2) * (N - 1) / (N - p - 1)
    R2S.append(r2); ADJ_R2S.append(adj)
assert R2S[-1] > R2S[1] and ADJ_R2S[1] > ADJ_R2S[-1]

class R2vsAdjustedR2(Scene):
    def construct(self):
        stars = make_starfield(85, seed=703)
        self.add(stars)
        badge = view_caption("CHƯƠNG 7 · BÀI 03 · ĐÁNH GIÁ MÔ HÌNH OLS", color=GOLD, size=22, y=6.75)
        title = gradient_serif("R² vs Adjusted R²:\nVạch Mặt Biến Rác", size=48, colors=(CORAL, GOLD, MINT), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Bẫy Tăng Ảo Của Hệ Số R²", "Thêm một cột số ngẫu nhiên vô nghĩa vào mô hình — R² có giảm không?", color=CORAL, hold=5.0)
        step_cards(self, "Ba thước đo chất lượng hồi quy đa biến", [
            ("1. Hệ số xác định R² = 1 − SSE / SST", "Về mặt toán học, thêm bất kỳ biến nào cũng KHÔNG BAO GIỜ làm tăng SSE!\nDo đó R² LUÔN TĂNG (kể cả khi thêm biến nhiễu rác 100%)!", CORAL),
            ("2. R² Hiệu chỉnh (Adjusted R²)", "R²_adj = 1 − [SSE/(n − p − 1)] / [SST/(n − 1)].\nPhạt bậc tự do (n − p − 1): chỉ tăng nếu biến mới giảm SSE đủ nhiều!", MINT),
            ("3. Sai số chuẩn phần dư (RSE)", "RSE = √(SSE / (n − p − 1)): đo sai số dự báo trung bình theo ĐÚNG đơn vị y!", CYAN),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 2, "Thí Nghiệm Thêm Dần 10 Biến Nhiễu", "Dữ liệu thật chỉ phụ thuộc 2 biến (x₁, x₂) — thêm p = 3 → 12 toàn biến rác!", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.4, center_y=0.45, grid_n=6, active_edges=("bottom", "left"))
        def pt(p, val):
            return np.array([-2.3 + ((p - 1) / 11.0) * 4.6, -1.95 + (max(0.25, min(0.95, val)) - 0.25) / 0.70 * 4.6, 0.0])

        lbl_x = Text("Số biến p (1 → 12; từ p = 3 trở đi là biến RÁC!)", font=SANS, font_size=20, color=TEAL).move_to([0, -2.55, 0])
        v2 = DashedLine(pt(2, 0.25), pt(2, 0.95), color=GOLD, stroke_width=2.0)
        v2_l = Text("p=2 thật", font=SANS, font_size=18, color=GOLD).move_to([pt(2, 0.95)[0] + 0.55, 2.55, 0])
        self.play(FadeIn(stage), FadeIn(lbl_x), Create(v2), FadeIn(v2_l), run_time=1.0)

        p_trk = ValueTracker(1.0)
        def get_curves():
            pm = int(round(p_trk.get_value()))
            g = VGroup()
            pts_r = [pt(k, R2S[k - 1]) for k in range(1, pm + 1)]
            pts_a = [pt(k, ADJ_R2S[k - 1]) for k in range(1, pm + 1)]
            if len(pts_r) >= 2:
                g.add(VMobject(color=CORAL, stroke_width=4.0).set_points_as_corners(pts_r))
                g.add(VMobject(color=MINT, stroke_width=4.0).set_points_as_corners(pts_a))
            g.add(Dot(pts_r[-1], radius=0.09, color=CORAL), Dot(pts_a[-1], radius=0.09, color=MINT))
            t1 = Text(f"p = {pm:2d} biến  |  R² = {R2S[pm-1]:.3f} (tăng ảo!)", font=SANS, font_size=24, color=CORAL).move_to([0, -3.45, 0])
            t2 = Text(f"Adjusted R² = {ADJ_R2S[pm-1]:.3f}  ({'Đạt đỉnh!' if pm == 2 else ('Đang tụt!' if pm > 2 else '')})", font=SANS, font_size=25, color=MINT).move_to([0, -4.15, 0])
            g.add(t1, t2)
            return g

        vis = always_redraw(get_curves)
        self.add(vis)
        self.play(p_trk.animate.set_value(2.0), run_time=3.0, rate_func=linear)
        self.wait(4.0)
        self.play(p_trk.animate.set_value(7.0), run_time=5.5, rate_func=linear)
        self.wait(4.0)
        self.play(p_trk.animate.set_value(12.0), run_time=5.5, rate_func=linear)
        m_end = view_caption("R² leo từ 0.682 → 0.752, còn Adjusted R² tụt thẳng từ 0.653 → 0.503!", color=GOLD, size=23, y=-5.15)
        self.play(FadeIn(m_end), run_time=0.7)
        self.wait(6.5)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Tính R² & Adjusted R² Khi Thêm Biến Rác", "Mẫu n = 25: so sánh mô hình p = 2 với mô hình p = 12", color=LAVENDER, hold=4.5)
        step_cards(self, "Phép tính vạch trần biến rác", [
            ("Mô hình gọn (p = 2 biến thật)", "R² = 0.682.\nR²_adj = 1 − (1 − 0.682) × (24 / 22) = 1 − 0.347 = 0.653!", MINT),
            ("Mô hình cồng kềnh (p = 12, thêm 10 biến rác)", "R² nhích lên 0.752 (có vẻ tốt hơn!).\nNhưng hệ số phạt (n−1)/(n−p−1) = 24 / 12 = 2.00 (gấp đôi!).", CORAL),
            ("Kết quả Adjusted R² tụt mạnh", "R²_adj = 1 − (1 − 0.752) × 2.00 = 1 − 0.496 = 0.504!\nAdjusted R² lật tẩy ngay 10 biến nhiễu không đáng giữ lại!", GOLD),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Bốn Nguyên Tắc Vàng Đánh Giá Hồi Quy Đa Biến", "Đừng bao giờ chọn mô hình chỉ bằng một con số R²!", color=PINK, hold=4.5)
        step_cards(self, "Checklist đánh giá chuẩn chuyên gia", [
            ("1. Luôn nhìn đồng thời R²_adj, RSE và CV RMSE", "R²_adj và AIC/BIC phạt độ phức tạp trong mẫu; K-Fold CV kiểm tra ngoài mẫu!", CYAN),
            ("2. R² cao chưa chắc mô hình đúng", "Dữ liệu cong phi tuyến hoặc có 1 điểm ngoại lai xa vẫn cho R² = 0.90!\nLuôn vẽ biểu đồ phần dư (Residuals vs Fitted)!", GOLD),
            ("3. Adjusted R² có thể nhận giá trị ÂM!", "Khi mô hình quá tệ hoặc quá nhiều biến rác (p gần n), R²_adj < 0!", CORAL),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Thử thách trường hợp cực đoan p = n − 1", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Nếu bạn có n = 10 điểm dữ liệu và đưa vào p = 9 biến ngẫu nhiên độc lập\n(cùng hệ số chặn), R² bằng bao nhiêu và mô hình có dự báo tốt không?", GOLD),
            ("Đáp án chuẩn xác", "R² = 1.000 (khớp hoàn hảo 100% tập Train vì 10 phương trình 10 ẩn)!\nNhưng Adjusted R² không xác định (chia cho 0) và dự báo ngoài mẫu THẢM HẠI!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=11.0)
        self.wait(5.0)
