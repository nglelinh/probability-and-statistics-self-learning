"""Reel 02-04 (>= 3 phút): Thống kê mô tả hiện đại — MAD bắt ngoại lai mà Z-score bỏ sót."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

base = [10.0, 11.0, 10.5, 11.5, 10.2, 10.8]
arr = np.array(base + [100.0])
z_classical = (100.0 - np.mean(arr)) / np.std(arr, ddof=1)
med = np.median(arr)
mad = np.median(np.abs(arr - med))
z_mad = 0.6745 * (100.0 - med) / mad
assert z_classical < 2.5 and z_mad > 100.0

class MADvsZScore(Scene):
    def construct(self):
        stars = make_starfield(85, seed=204)
        self.add(stars)
        badge = view_caption("CHƯƠNG 2 · BÀI 04 · THỐNG KÊ MÔ TẢ HIỆN ĐẠI", color=GOLD, size=22, y=6.75)
        title = gradient_serif("MAD vs Z-Score:\nPhá Hiệu Ứng Che Khuất", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Masking Effect in Big Data & Dirty Labels (~36s)
        act_banner(self, 1, "Hiệu Ứng Che Khuất (Masking Effect)", "Vì sao ngoại lai càng lớn, Z-score cổ điển càng dễ... BỎ SÓT nó?", color=GOLD, hold=5.0)
        step_cards(self, "Nghịch lý của Z-score cổ điển", [
            ("Công thức Z-score cổ điển", "zᵢ = (xᵢ − x̄) / s.\nQuy tắc phổ biến: đánh dấu ngoại lai nếu |zᵢ| > 3.0.", CYAN),
            ("Điểm chết: chính ngoại lai làm phình mẫu số s!", "Với mẫu nhỏ hoặc vừa, 1 điểm cực đoan kéo x̄ về phía nó VÀ làm s\nbùng nổ — tự hạ thấp chính điểm Z của nó xuống dưới ngưỡng 3!", CORAL),
            ("Giải pháp hiện đại: Modified Z-score dùng MAD", "Thay x̄ bằng Median, thay s bằng 1.4826 × MAD.\nĐiểm ngoại lai không thể làm phình mẫu số!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 2: Live Sweep x7 = 12 -> 100 Watching Z-score Saturate vs MAD Explode (~48s)
        act_banner(self, 2, "Thí Nghiệm Trực Tiếp Trên 7 Quan Sát", "Mẫu [10, 10.2, 10.5, 10.8, 11, 11.5, x₇]: đẩy x₇ từ 12 lên 100!", color=PINK, hold=4.5)

        x_trk = ValueTracker(12.0)
        def get_bars():
            xv = x_trk.get_value()
            a = np.array(base + [xv])
            zc = abs(xv - np.mean(a)) / np.std(a, ddof=1)
            md = np.median(a)
            madv = np.median(np.abs(a - md))
            zm = 0.6745 * abs(xv - md) / madv

            g = VGroup(Text(f"Điểm nghi ngờ x₇ = {xv:.1f}", font=SANS, font_size=28, color=PINK).move_to([0, 2.95, 0]))
            x_left, w_max = -3.4, 6.8
            thr_x = x_left + (3.0 / 12.0) * w_max
            g.add(
                DashedLine([thr_x, 2.05, 0], [thr_x, -2.35, 0], color=GOLD, stroke_width=2.2),
                Text("Ngưỡng = 3.0", font=SANS, font_size=20, color=GOLD).move_to([thr_x + 1.0, 2.25, 0]),
            )
            t1 = Text(f"Z-score cổ điển: {zc:.2f}  ({'BỎ SÓT!' if zc < 3 else 'Phát hiện'})", font=SANS, font_size=24, color=CORAL).move_to([0, 1.35, 0])
            bg1 = RoundedRectangle(width=w_max, height=0.60, corner_radius=0.14, color=CORAL, fill_color="#220d14", fill_opacity=0.9, stroke_width=1.8).move_to([0, 0.60, 0])
            w1 = max(0.2, min(1.0, zc / 12.0) * (w_max - 0.16))
            b1 = RoundedRectangle(width=w1, height=0.42, corner_radius=0.10, fill_color=CORAL, fill_opacity=0.92, stroke_width=0).move_to(bg1.get_center()).align_to(bg1, LEFT).shift(RIGHT * 0.08)

            t2 = Text(f"Modified Z (MAD): {zm:.1f}  ({'BẮT GỌN!' if zm >= 3 else 'Bình thường'})", font=SANS, font_size=24, color=MINT).move_to([0, -0.75, 0])
            bg2 = RoundedRectangle(width=w_max, height=0.60, corner_radius=0.14, color=MINT, fill_color="#09211b", fill_opacity=0.9, stroke_width=1.8).move_to([0, -1.50, 0])
            w2 = max(0.2, min(1.0, zm / 12.0) * (w_max - 0.16))
            b2 = RoundedRectangle(width=w2, height=0.42, corner_radius=0.10, fill_color=MINT, fill_opacity=0.92, stroke_width=0).move_to(bg2.get_center()).align_to(bg2, LEFT).shift(RIGHT * 0.08)

            g.add(t1, bg1, b1, t2, bg2, b2)
            return g

        vis = always_redraw(get_bars)
        self.add(vis)
        self.wait(3.5)
        self.play(x_trk.animate.set_value(25.0), run_time=5.0, rate_func=linear)
        self.wait(4.5)
        self.play(x_trk.animate.set_value(100.0), run_time=6.5, rate_func=linear)
        cap_m = view_caption("Bất đẳng thức toán học: với n = 7, |Z| KHÔNG BAO GIỜ vượt quá (n−1)/√n = 2.27!", color=CORAL, size=23, y=-3.45)
        self.play(FadeIn(cap_m), run_time=0.8)
        self.wait(8.0)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation of MAD & Modified Z (~38s)
        act_banner(self, 3, "Tự Tay Tính MAD Cho Mẫu 7 Điểm", "Mẫu: [10, 10.2, 10.5, 10.8, 11, 11.5, 100]", color=LAVENDER, hold=5.0)
        step_cards(self, "Ba bước tính Modified Z-score bằng tay", [
            ("Bước 1 · Tìm trung vị (Median)", "Sắp xếp tăng dần → phần tử chính giữa (thứ 4): Median = 10.8.", CYAN),
            ("Bước 2 · Tính độ lệch tuyệt đối |xᵢ − 10.8|", "[0.8, 0.6, 0.3, 0.0, 0.2, 0.7, 89.2]\nSắp xếp lại: [0.0, 0.2, 0.3, 0.6, 0.7, 0.8, 89.2]  ⇒  MAD = 0.6!", GOLD),
            ("Bước 3 · Tính Modified Z-score cho điểm 100", "M = 0.6745 × (100 − 10.8) / 0.6 = 100.3 (vượt xa ngưỡng 3.5!)\nHệ số 0.6745 = Φ⁻¹(0.75) chuẩn hóa MAD khớp SD khi dữ liệu chuẩn.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 4: Modern Applications (Data Profiling, Embeddings & Label Errors) (~36s)
        act_banner(self, 4, "Thống Kê Mô Tả Ở Quy Mô AI Hiện Đại", "Không chỉ lọc số — mà còn làm sạch tập dữ liệu triệu mẫu!", color=CYAN, hold=4.5)
        step_cards(self, "Ứng dụng thực chiến trong hệ thống ML", [
            ("1. Kiểm toán chất lượng nhãn (Confident Learning)", "Các bộ dữ liệu lớn như ImageNet cũng có 3–6% nhãn sai.\nDùng thống kê vững giúp phát hiện nhãn lỗi trước khi huấn luyện!", CYAN),
            ("2. Cẩn trọng với biểu đồ giảm chiều (t-SNE / UMAP)", "Khoảng cách giữa các cụm trên t-SNE/UMAP KHÔNG phản ánh\nkhoảng cách thực trong không gian gốc — đừng suy diễn quá đà!", CORAL),
            ("3. Theo dõi dịch chuyển dữ liệu (Data Drift)", "Giám sát Median, P95, P99 và MAD theo ngày giúp phát hiện\nsớm cảm biến hỏng hoặc hành vi người dùng thay đổi đột ngột!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~32s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Khi nào MAD gặp hạn chế?", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Nếu trên 50% giá trị trong cột dữ liệu bị trùng nhau (ví dụ: 60% giá trị bằng 0),\nchuyện gì xảy ra khi tính MAD = median(|xᵢ − median|)?", GOLD),
            ("Đáp án chuẩn xác", "MAD sẽ bằng ĐÚNG 0 (gây chia cho 0 trong Modified Z-score)!\nKhi đó cần dùng Mean Absolute Deviation (MeanAD) hoặc phân vị P95/P99!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
