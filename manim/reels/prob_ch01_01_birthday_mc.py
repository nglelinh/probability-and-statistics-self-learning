"""Reel 01-01 (>= 3 phút): Bài toán Sinh nhật, Monte Carlo pi & Luật Số Lớn."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

def p_match(n):
    p_no = 1.0
    for k in range(n):
        p_no *= (365 - k) / 365.0
    return 1.0 - p_no

assert abs(p_match(23) - 0.507297) < 1e-4
assert abs(p_match(50) - 0.970374) < 1e-4

class BirthdayMonteCarlo(Scene):
    def construct(self):
        stars = make_starfield(85, seed=101)
        self.add(stars)

        # Persistent top header
        badge = view_caption("CHƯƠNG 1 · BÀI 01 · THỐNG KÊ TÍNH TOÁN", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Nghịch Lý Sinh Nhật\n& Mô Phỏng Monte Carlo", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Opening Hook & Intuition (~28s)
        act_banner(self, 1, "Câu Hỏi Gây Sốc", "Cần bao nhiêu người trong phòng để xác suất\ncó ít nhất 2 người trùng sinh nhật vượt 50%?", color=GOLD, hold=5.5)

        hook_cards = step_cards(self, "Trực giác hay đoán nhầm thế nào?", [
            ("Trực giác tuyến tính (SAI)", "Một năm có 365 ngày → nhiều người đoán cần ~183 người!\nLý do sai: ta chỉ nghĩ đến cặp so với CHÍNH MÌNH.", CORAL),
            ("Bản chất tổ hợp (ĐÚNG)", "Với n người, số cặp bất kỳ là C(n, 2) = n(n − 1) / 2.\nChỉ 23 người đã tạo ra 23 × 22 / 2 = 253 cặp so sánh!", CYAN),
            ("Ý nghĩa Thống kê Tính toán", "Khi công thức tổ hợp phức tạp hoặc trực giác dễ sai,\nmô phỏng hàng nghìn lần trên máy tính kiểm chứng ngay lập tức.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=6.2)
        clear_except(self, keep)

        # ACT 2: Live Birthday Curve n = 1..60 (~45s)
        act_banner(self, 2, "Đường Cong Xác Suất Trùng", "Quan sát P(trùng) tăng bùng nổ theo số cặp C(n, 2)", color=CYAN, hold=4.5)

        sub1 = view_caption("P(trùng) = 1 − (365/365)·(364/365)···((365−n+1)/365)", color=TEAL, size=22, y=3.95)
        stage = make_projection_stage(size=5.4, center_y=0.25, grid_n=6, active_edges=("bottom", "left"))
        x0, x1, y0, y1 = -2.4, 2.4, -2.15, 2.65
        def to_pt(n, p):
            return np.array([x0 + (n / 60.0) * (x1 - x0), y0 + p * (y1 - y0), 0.0])

        lbl_x = Text("Số người n (0 → 60)", font=SANS, font_size=22, color=TEAL).move_to([0, -2.85, 0])
        lbl_y = Text("P(trùng)", font=SANS, font_size=21, color=GOLD).move_to([-1.65, 3.15, 0])
        line_50 = DashedLine(to_pt(0, 0.5), to_pt(60, 0.5), color=GOLD, stroke_width=2.0, stroke_opacity=0.7)
        lbl_50 = Text("50%", font=SANS, font_size=20, color=GOLD).move_to([2.95, to_pt(0, 0.5)[1], 0])

        n_trk = ValueTracker(2.0)
        def get_curve():
            n_max = int(round(n_trk.get_value()))
            pts = [to_pt(k, p_match(k)) for k in range(1, max(2, n_max) + 1)]
            g = VGroup(
                VMobject(color=CYAN, stroke_width=8, stroke_opacity=0.22).set_points_smoothly(pts),
                VMobject(color=CYAN, stroke_width=4).set_points_smoothly(pts),
            )
            p_now = p_match(n_max)
            col = PINK if p_now >= 0.5 else GOLD
            g.add(Dot(pts[-1], radius=0.14, color=col).set_opacity(0.35), Dot(pts[-1], radius=0.075, color=WHITE))
            return g

        def get_readout():
            n_now = int(round(n_trk.get_value()))
            pairs = n_now * (n_now - 1) // 2
            p_now = p_match(n_now) * 100.0
            col = PINK if p_now >= 50.0 else CYAN
            t1 = Text(f"n = {n_now:2d} người  ({pairs:4d} cặp)  →  P(trùng) = {p_now:5.1f}%", font=SANS, font_size=26, color=col)
            if t1.width > 7.9: t1.scale_to_fit_width(7.9)
            return t1.move_to([0, -3.95, 0])

        curve = always_redraw(get_curve)
        readout = always_redraw(get_readout)
        self.play(FadeIn(sub1), FadeIn(stage), FadeIn(lbl_x), FadeIn(lbl_y), Create(line_50), FadeIn(lbl_50), run_time=1.0)
        self.add(curve, readout)

        # Milestone 1: n = 10 (11.7%)
        self.play(n_trk.animate.set_value(10.0), run_time=4.0, rate_func=linear)
        m1 = view_caption("n = 10 (45 cặp): xác suất mới chỉ 11.7%", color=GOLD, size=24, y=-4.95)
        self.play(FadeIn(m1), run_time=0.5)
        self.wait(4.0)

        # Milestone 2: n = 23 (50.7%)
        self.play(FadeOut(m1), run_time=0.4)
        self.play(n_trk.animate.set_value(23.0), run_time=5.5, rate_func=linear)
        m2 = view_caption("Mốc kỳ diệu n = 23 (253 cặp): vượt 50.7%!", color=PINK, size=26, y=-4.95)
        self.play(FadeIn(m2, shift=UP * 0.15), run_time=0.6)
        self.wait(5.5)

        # Milestone 3: n = 50 (97.0%)
        self.play(FadeOut(m2), run_time=0.4)
        self.play(n_trk.animate.set_value(50.0), run_time=5.5, rate_func=linear)
        m3 = view_caption("n = 50 (1,225 cặp): gần như chắc chắn 97.0%!", color=MINT, size=26, y=-4.95)
        self.play(FadeIn(m3, shift=UP * 0.15), run_time=0.6)
        self.wait(5.0)
        self.play(n_trk.animate.set_value(60.0), run_time=2.5, rate_func=linear)
        self.wait(3.0)
        clear_except(self, keep)

        # ACT 3: Worked Numerical Example (Hand verification of n=3 and n=23) (~36s)
        act_banner(self, 3, "Tự Tay Kiểm Chứng", "Tính bằng biến cố bù: P(trùng) = 1 − P(không ai trùng)", color=LAVENDER, hold=4.5)
        step_cards(self, "Tính từng bước với biến cố bù", [
            ("Bước 1 · Người thứ 1 & 2", "Người 1 chọn bất kỳ: 365/365 = 1.\nNgười 2 tránh ngày đó: 364/365 = 0.9973.", CYAN),
            ("Bước 2 · Người thứ 3", "Tránh cả 2 ngày trước: 363/365.\nP(khác hết, n=3) = 1 × 0.9973 × 0.9945 = 0.9918.", TEAL),
            ("Bước 3 · Xấp xỉ mũ tại n = 23", "1 − k/365 ≈ e^(−k/365)  ⇒  P(khác) ≈ e^(−253/365)\n= e^(−0.693) ≈ 0.500  ⇒  P(trùng) ≈ 50.7%!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.0)
        clear_except(self, keep)

        # ACT 4: Live Monte Carlo pi Simulation (~48s)
        act_banner(self, 4, "Mô Phỏng Monte Carlo Ước Lượng π", "Thả ngẫu nhiên điểm vào hình vuông đơn vị [0, 1]²", color=MINT, hold=4.5)

        sub2 = view_caption("Tỉ lệ diện tích: (¼ hình tròn) / (hình vuông) = π / 4", color=GOLD, size=24, y=3.95)
        sq = Square(side_length=4.6, color=TEAL, fill_color="#071f24", fill_opacity=0.92, stroke_width=3.0).move_to([0, 0.55, 0])
        bl = sq.get_corner(DL)
        arc = Arc(radius=4.6, start_angle=0, angle=PI / 2, arc_center=bl, color=CYAN, stroke_width=4.0)
        self.play(FadeIn(sub2), FadeIn(sq), Create(arc), run_time=1.0)

        rng = np.random.default_rng(2026)
        N_TOT = 320
        xs, ys = rng.uniform(0, 1, N_TOT), rng.uniform(0, 1, N_TOT)
        inside = (xs * xs + ys * ys) <= 1.0
        dots_all = VGroup(*[
            Dot(bl + RIGHT * (x * 4.6) + UP * (y * 4.6), radius=0.044, color=CYAN if ins else CORAL).set_opacity(0.85)
            for x, y, ins in zip(xs, ys, inside)
        ])

        k_trk = ValueTracker(5.0)
        def get_dots():
            return dots_all[:int(round(k_trk.get_value()))]

        def get_pi_read():
            k = max(1, int(round(k_trk.get_value())))
            cnt = int(np.sum(inside[:k]))
            est = 4.0 * cnt / k
            err = abs(est - math.pi)
            t1 = Text(f"N = {k:3d} điểm  |  Trong cung = {cnt:3d}  →  π̂ = {est:.4f}", font=SANS, font_size=26, color=GOLD)
            if t1.width > 7.9: t1.scale_to_fit_width(7.9)
            t1.move_to([0, -2.55, 0])
            t2 = Text(f"Sai số |π̂ − π| = {err:.4f}   (tỉ lệ giảm theo 1/√N)", font=SANS, font_size=23, color=MINT if err < 0.1 else CORAL)
            if t2.width > 7.9: t2.scale_to_fit_width(7.9)
            t2.move_to([0, -3.25, 0])
            return VGroup(t1, t2)

        live_dots = always_redraw(get_dots)
        pi_read = always_redraw(get_pi_read)
        self.add(live_dots, pi_read)

        self.play(k_trk.animate.set_value(40), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(k_trk.animate.set_value(160), run_time=6.5, rate_func=linear)
        self.wait(4.0)
        self.play(k_trk.animate.set_value(N_TOT), run_time=7.0, rate_func=linear)
        self.wait(5.0)
        clear_except(self, keep)

        # ACT 5: Synthesis & Modern Takeaway (~30s)
        act_banner(self, 5, "Tổng Kết & Ứng Dụng", "Luật Số Lớn là trái tim của Thống kê Tính toán", color=PINK, hold=4.0)
        step_cards(self, "3 Bài Học Cốt Lõi Cần Ghi Nhớ", [
            ("1. Luật Số Lớn (LLN)", "X̄ₙ = (1/n)·∑ Xᵢ → E[X] khi n → ∞.\nĐộ chính xác tăng theo √n (muốn giảm sai số 10× cần 100× mẫu).", CYAN),
            ("2. Khi nào dùng Monte Carlo?", "Tích phân nhiều chiều, định giá quyền chọn tài chính,\nmô phỏng rủi ro chuỗi cung ứng và suy diễn Bayes (MCMC).", GOLD),
            ("3. Luôn kiểm chứng chéo", "Dùng mô phỏng để kiểm tra công thức giải tích —\nvà dùng lý thuyết để hiểu tốc độ hội tụ của mô phỏng!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=6.8)
        self.wait(3.0)
