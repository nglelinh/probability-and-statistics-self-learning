"""Reel 02-02 (>= 3 phút): Đặc trưng số — Mean vs Median, SD vs IQR & ddof=1."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

base_pts = [8.0, 10.0, 11.0, 12.0]
assert abs(np.mean(base_pts + [14.0]) - 11.0) < 1e-6
assert abs(np.mean(base_pts + [99.0]) - 28.0) < 1e-6

class MeanMedianOutlier(Scene):
    def construct(self):
        stars = make_starfield(85, seed=202)
        self.add(stars)
        badge = view_caption("CHƯƠNG 2 · BÀI 02 · CÁC ĐẶC TRƯNG SỐ", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Mean vs Median, SD vs IQR\n& Ý Nghĩa Của ddof = 1", size=45, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Two Dimensions of Descriptive Statistics (~36s)
        act_banner(self, 1, "Hai Chiều Kích Của Một Tập Dữ Liệu", "Biết 'trung tâm' thôi chưa đủ — phải đo cả 'độ phân tán'!", color=GOLD, hold=5.0)
        step_cards(self, "Hai cặp thước đo song hành", [
            ("Cặp cổ điển: Mean & SD", "Sử dụng toàn bộ giá trị dữ liệu; tối ưu khi phân phối đối xứng,\nhình chuông (Gaussian) và không có ngoại lai.", CYAN),
            ("Cặp vững (Robust): Median & IQR", "Median = phân vị 50%; IQR = Q₃ − Q₁ (50% dữ liệu ở giữa).\nMiễn nhiễm với các giá trị cực đoan bất thường!", MINT),
            ("Điểm sụp đổ (Breakdown Point)", "Mean sụp đổ chỉ với 1 điểm hỏng (0% chống chịu)!\nMedian chịu được tới 50% dữ liệu bị hỏng mà vẫn giữ tâm!", CORAL),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 2: Live Outlier Pull Animation (~46s)
        act_banner(self, 2, "Thí Nghiệm Kéo 1 Điểm Ngoại Lai", "Mẫu [8, 10, 11, 12, x₅]: kéo x₅ từ 14 lên 99 trên trục số", color=PINK, hold=4.5)

        x0, x1, axis_y = -3.6, 3.6, 1.05
        def to_x(v): return x0 + (v / 100.0) * (x1 - x0)
        axis = Line([x0, axis_y, 0], [x1, axis_y, 0], color=TEAL, stroke_width=3.0)
        ticks = VGroup()
        for val in [0, 20, 40, 60, 80, 100]:
            tx = to_x(val)
            ticks.add(Line([tx, axis_y - 0.14, 0], [tx, axis_y + 0.14, 0], color=TEAL, stroke_width=2.0))
            ticks.add(Text(str(val), font=SANS, font_size=19, color=TEAL).move_to([tx, axis_y - 0.42, 0]))
        fixed_dots = VGroup(*[Dot([to_x(v), axis_y, 0], radius=0.11, color=CYAN) for v in base_pts])
        self.play(Create(axis), FadeIn(ticks), FadeIn(fixed_dots), run_time=1.0)

        out_trk = ValueTracker(14.0)
        def get_live():
            xv = out_trk.get_value()
            arr = np.array(base_pts + [xv])
            mu, med = float(np.mean(arr)), float(np.median(arr))
            sd = float(np.std(arr, ddof=1))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            ox, mx, mdx = to_x(xv), to_x(mu), to_x(med)
            g = VGroup(
                Dot([ox, axis_y, 0], radius=0.20, color=PINK).set_opacity(0.35),
                Dot([ox, axis_y, 0], radius=0.12, color=PINK),
                Text(f"x₅ = {xv:.0f}", font=SANS, font_size=21, color=PINK).move_to([min(3.15, ox), axis_y + 0.48, 0]),
                Arrow([mx, axis_y + 1.55, 0], [mx, axis_y + 0.18, 0], buff=0, color=CORAL, stroke_width=4.5, max_tip_length_to_length_ratio=0.3),
                Text(f"Mean = {mu:.1f}", font=SANS, font_size=22, color=CORAL).move_to([mx, axis_y + 1.85, 0]),
                Arrow([mdx, axis_y - 1.55, 0], [mdx, axis_y - 0.18, 0], buff=0, color=MINT, stroke_width=4.5, max_tip_length_to_length_ratio=0.3),
                Text(f"Median = {med:.1f}", font=SANS, font_size=22, color=MINT).move_to([mdx + 0.35, axis_y - 1.85, 0]),
            )
            c1 = RoundedRectangle(width=3.65, height=2.05, corner_radius=0.22, color=CORAL, fill_color="#220d14", fill_opacity=0.92, stroke_width=2.2).move_to([-1.95, -2.85, 0])
            t1 = Text(f"NHẠY NGOẠI LAI\nMean = {mu:.1f}\nSD = {sd:.1f}", font=SANS, font_size=23, color=CORAL, line_spacing=1.3).move_to(c1.get_center())
            c2 = RoundedRectangle(width=3.65, height=2.05, corner_radius=0.22, color=MINT, fill_color="#09211b", fill_opacity=0.92, stroke_width=2.2).move_to([1.95, -2.85, 0])
            t2 = Text(f"VỮNG (ROBUST)\nMedian = {med:.1f}\nIQR = {iqr:.1f}", font=SANS, font_size=23, color=MINT, line_spacing=1.3).move_to(c2.get_center())
            g.add(c1, t1, c2, t2)
            return g

        live = always_redraw(get_live)
        self.add(live)
        self.wait(4.0)
        self.play(out_trk.animate.set_value(45.0), run_time=5.5, rate_func=linear)
        self.wait(4.5)
        self.play(out_trk.animate.set_value(99.0), run_time=6.0, rate_func=linear)
        m_end = view_caption("Chỉ 1 điểm đổi từ 14 → 99: SD tăng gấp 18 lần, còn IQR = 2.0 bất biến!", color=GOLD, size=24, y=-4.65)
        self.play(FadeIn(m_end), run_time=0.7)
        self.wait(7.5)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation (~38s)
        act_banner(self, 3, "Tự Tay Tính Trước & Sau Ngoại Lai", "Kiểm chứng độ chênh giữa Mean/SD và Median/IQR", color=LAVENDER, hold=4.5)
        step_cards(self, "So sánh số liệu [8, 10, 11, 12, 14] vs [8, 10, 11, 12, 99]", [
            ("Trước khi có ngoại lai (x₅ = 14)", "Mean = 55/5 = 11.0  |  Median = 11.0  (đối xứng hoàn hảo!)\nSD (ddof=1) = 2.24  |  IQR = Q₃ − Q₁ = 12 − 10 = 2.0.", CYAN),
            ("Sau khi có ngoại lai (x₅ = 99)", "Mean = 140/5 = 28.0  (lớn hơn 4/5 số điểm trong mẫu!)\nSD vọt lên 39.7  |  Median vẫn = 11.0, IQR vẫn = 2.0!", CORAL),
            ("Quy tắc báo cáo khoa học", "Với dữ liệu lương, giá nhà, thời gian tải trang (lệch phải):\nluôn báo cáo Median (IQR) hoặc P50 / P95 / P99!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 4: Why ddof=1 (Bessel's Correction) in NumPy (~38s)
        act_banner(self, 4, "Bẫy NumPy: Quên Đặt ddof = 1", "Vì sao phương sai mẫu chia cho (n − 1) thay vì n?", color=CYAN, hold=5.0)
        step_cards(self, "Hiệu chỉnh Bessel: s² = ∑(xᵢ − x̄)² / (n − 1)", [
            ("Vấn đề khi dùng x̄ thay cho μ thật", "Trung bình mẫu x̄ luôn nằm gần các điểm mẫu hơn trung bình tổng thể μ!\nDo đó ∑(xᵢ − x̄)² luôn NHỎ HƠN ∑(xᵢ − μ)².", CORAL),
            ("Chia cho n → ước lượng chệch thấp", "Mặc định np.std(x) dùng ddof=0 (chia n) → đánh giá thấp phương sai thật!\nMất 1 bậc tự do vì ràng buộc ∑(xᵢ − x̄) = 0.", GOLD),
            ("Cách viết đúng trong Python", "• NumPy: np.std(x, ddof=1) và np.var(x, ddof=1)\n• Pandas: df['col'].std() đã mặc định ddof=1 sẵn!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~32s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Chẩn đoán hình dáng phân phối từ Mean & Median", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Một báo cáo thu nhập ghi: Mean = 28 triệu/tháng, Median = 12 triệu/tháng.\nPhân phối thu nhập này bị lệch về phía nào?", GOLD),
            ("Đáp án chuẩn xác", "LỆCH PHẢI (Right-skewed) mạnh!\nMột nhóm nhỏ người có thu nhập rất cao kéo Mean lên cao gấp đôi Median.", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
