"""Reel 03-01 (>= 3 phút): Xác suất cơ bản, Hội tụ tần suất & Thảm họa chọn mẫu 1936."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

rng = np.random.default_rng(301)
N_FLIPS = 400
flips = rng.integers(0, 2, size=N_FLIPS)
freqs = np.cumsum(flips) / np.arange(1, N_FLIPS + 1)
assert 0.43 < freqs[-1] < 0.57

class ProbabilityLLNBias(Scene):
    def construct(self):
        stars = make_starfield(85, seed=301)
        self.add(stars)
        badge = view_caption("CHƯƠNG 3 · BÀI 01 · XÁC SUẤT CƠ BẢN", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Hội Tụ Tần Suất &\nBẫy Chọn Mẫu 1936", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Ba Góc Nhìn Về Xác Suất", "Từ đếm đồng khả năng đến tiên đề chặt chẽ của Kolmogorov", color=GOLD, hold=5.0)
        step_cards(self, "Ba định nghĩa cốt lõi cần nắm vững", [
            ("1. Xác suất cổ điển (Laplace)", "P(A) = |A| / |Ω| khi mọi kết cục đều đồng khả năng.\nNhược điểm: bó tay với đồng xu méo hay không gian vô hạn!", CYAN),
            ("2. Xác suất tần suất (Frequentist)", "P(A) = lim (k / n) khi lặp lại phép thử độc lập n → ∞.\nNền tảng của mô phỏng và thống kê thực nghiệm.", GOLD),
            ("3. Tiên đề Kolmogorov (1933)", "P(A) ≥ 0  ·  P(Ω) = 1  ·  P(A ∪ B) = P(A) + P(B) nếu A ∩ B = ∅.\nTừ 3 tiên đề nhỏ này suy ra toàn bộ lý thuyết xác suất hiện đại!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 2, "Quan Sát Tần Suất Hội Tụ Về 0.5", "Tung đồng xu công bằng 400 lần liên tiếp và vẽ tỉ lệ Ngửa k/n", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.4, center_y=0.45, grid_n=6, active_edges=("bottom", "left"))
        x0, x1, y0, y1 = -2.4, 2.4, -1.95, 2.85
        def pt(n, p):
            return np.array([x0 + (n / N_FLIPS) * (x1 - x0), y0 + p * (y1 - y0), 0.0])

        line5 = DashedLine(pt(0, 0.5), pt(N_FLIPS, 0.5), color=GOLD, stroke_width=2.2)
        l5 = Text("0.5", font=SANS, font_size=21, color=GOLD).move_to([2.95, pt(0, 0.5)[1], 0])
        lbl_x = Text("Số lần tung n (1 → 400)", font=SANS, font_size=21, color=TEAL).move_to([0, -2.55, 0])
        self.play(FadeIn(stage), Create(line5), FadeIn(l5), FadeIn(lbl_x), run_time=1.0)

        n_trk = ValueTracker(5.0)
        def get_freq():
            k = int(round(n_trk.get_value()))
            step = max(1, k // 120)
            idxs = list(range(1, k + 1, step))
            if idxs[-1] != k: idxs.append(k)
            pts = [pt(i, freqs[i - 1]) for i in idxs]
            t = Text(f"n = {k:3d} lần  →  Tần suất Ngửa = {freqs[k-1]:.3f}", font=SANS, font_size=26, color=CYAN).move_to([0, -3.55, 0])
            return VGroup(VMobject(color=CYAN, stroke_width=3.8).set_points_as_corners(pts), Dot(pts[-1], radius=0.09, color=WHITE), t)

        f_vis = always_redraw(get_freq)
        self.add(f_vis)
        self.play(n_trk.animate.set_value(40), run_time=4.5, rate_func=linear)
        m1 = view_caption("Khi n nhỏ (n = 40): tần suất dao động rất mạnh!", color=CORAL, size=24, y=-4.55)
        self.play(FadeIn(m1), run_time=0.5)
        self.wait(4.5)
        self.play(FadeOut(m1), run_time=0.4)
        self.play(n_trk.animate.set_value(200), run_time=5.5, rate_func=linear)
        self.wait(4.0)
        self.play(n_trk.animate.set_value(N_FLIPS), run_time=5.5, rate_func=linear)
        m2 = view_caption("Khi n = 400: biên độ dao động co sát quanh 0.50!", color=MINT, size=25, y=-4.55)
        self.play(FadeIn(m2), run_time=0.6)
        self.wait(6.0)
        clear_except(self, keep)

        act_banner(self, 3, "Thảm Họa Chọn Mẫu 1936", "Tại sao khảo sát 2.4 TRIỆU người lại thua khảo sát 50,000 người?", color=CORAL, hold=5.0)
        step_cards(self, "Bầu cử Tổng thống Mỹ 1936: Landon vs Roosevelt", [
            ("Tạp chí Literary Digest (n = 2,400,000 phiếu)", "Lấy địa chỉ từ danh bạ điện thoại & đăng ký xe hơi năm 1936!\nDự đoán: Landon thắng 57% — thực tế Roosevelt thắng áp đảo 61%!", CORAL),
            ("Nguyên nhân chết người: Sampling Bias", "Thời Đại Khủng Hoảng, người có điện thoại và ô tô thuộc tầng lớp giàu\n(ủng hộ Landon) → mẫu khổng lồ nhưng KHÔNG đại diện tổng thể!", GOLD),
            ("George Gallup (chỉ n = 50,000 phiếu ngẫu nhiên)", "Chọn mẫu đại diện chuẩn xác → dự đoán đúng Roosevelt thắng!\nBài học: Chất lượng chọn mẫu quan trọng hơn kích thước mẫu!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Quy Tắc Cộng, Nhân & Xác Suất Có Điều Kiện", "Đừng nhầm biến cố xung khắc với biến cố độc lập!", color=LAVENDER, hold=4.5)
        step_cards(self, "Ba công thức nền tảng phải phân biệt rõ", [
            ("Quy tắc cộng tổng quát", "P(A ∪ B) = P(A) + P(B) − P(A ∩ B).\nNếu quên trừ P(A ∩ B) → đếm trùng phần giao!", CYAN),
            ("Xác suất có điều kiện & Quy tắc nhân", "P(A | B) = P(A ∩ B) / P(B)   ⇒   P(A ∩ B) = P(A | B)·P(B).\nChỉ được nhân P(A)·P(B) khi A và B ĐỘC LẬP!", GOLD),
            ("Cạm bẫy kinh điển: Xung khắc ≠ Độc lập", "Nếu A và B xung khắc (P(A ∩ B) = 0, P(A), P(B) > 0):\nBiết B xảy ra thì A CHẮC CHẮN không xảy ra → phụ thuộc tuyệt đối!", CORAL),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Phá bỏ ngộ nhận Con Bạc (Gambler's Fallacy)", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Tung đồng xu công bằng 5 lần liên tiếp đều ra Ngửa.\nXác suất lần tung thứ 6 ra Sấp có lớn hơn 50% không?", GOLD),
            ("Đáp án chuẩn xác", "KHÔNG! Vẫn đúng bằng 50% vì đồng xu không có trí nhớ (các lần tung độc lập).\nLuật Số Lớn làm loãng lệch cũ khi n tăng, chứ không 'bù trừ' ở lần kế tiếp!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
