"""Reel 04-02 (>= 3 phút): Kỳ vọng (điểm tựa), Phương sai (độ tỏa) & Cạm bẫy trung bình."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

assert abs(0.25 * (2 * 2.0**2 + 2 * 1.0**2) - 2.5) < 1e-6

class ExpectationVarianceFulcrum(Scene):
    def construct(self):
        stars = make_starfield(85, seed=402)
        self.add(stars)
        badge = view_caption("CHƯƠNG 4 · BÀI 01B · KỲ VỌNG & PHƯƠNG SAI", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Kỳ Vọng (Điểm Tựa)\n& Phương Sai (Độ Tỏa)", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Kỳ Vọng Là Trọng Tâm Của Phân Phối", "E[X] = ∑ x·p(x) — nhưng cẩn thận với 'Cạm bẫy trung bình'!", color=GOLD, hold=5.0)
        step_cards(self, "Hiểu đúng bản chất Kỳ vọng & Phương sai", [
            ("Kỳ vọng E[X] = điểm cân bằng đòn bẩy", "Nếu đặt khối lượng p(x) tại vị trí x trên thanh ngang,\nE[X] là điểm tựa duy nhất giữ thanh thăng bằng hoàn hảo!", CYAN),
            ("Cạm bẫy trung bình (The Average Trap)", "Đứng 1 chân trong nước đá (0°C), 1 chân trong nước sôi (100°C):\ntrung bình là 50°C ấm áp — nhưng thực tế cả 2 chân đều hỏng!", CORAL),
            ("Phương sai Var(X) = E[(X − μ)²]", "Đo mức độ phân tán quanh trọng tâm (mô-men quán tính!).\nĐộ lệch chuẩn σ = √Var(X) đưa về cùng đơn vị với X.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 2, "Cùng E[X] = 0 Nhưng Rủi Ro Khác Xa!", "Tỏa đều 4 khối lượng ra 2 bên: trọng tâm đứng yên nhưng Var(X) bùng nổ!", color=CYAN, hold=4.5)
        beam_y = 1.05
        beam = Line([-3.6, beam_y, 0], [3.6, beam_y, 0], color=WHITE, stroke_width=5.0)
        fulcrum = Polygon([0, beam_y - 0.05, 0], [-0.45, beam_y - 0.85, 0], [0.45, beam_y - 0.85, 0], color=GOLD, fill_color=GOLD, fill_opacity=0.88)
        flbl = Text("E[X] = 0 (Trọng tâm bất biến)", font=SANS, font_size=22, color=GOLD).move_to([0, beam_y - 1.25, 0])
        self.play(Create(beam), FadeIn(fulcrum), FadeIn(flbl), run_time=1.0)

        d_trk = ValueTracker(0.55)
        def get_masses():
            d = d_trk.get_value()
            var_val = 0.625 * d * d
            sd_val = var_val ** 0.5
            g = VGroup()
            for p in [-d, -0.5 * d, 0.5 * d, d]:
                g.add(RoundedRectangle(width=0.48, height=0.68, corner_radius=0.08, color=CYAN, fill_color=CYAN, fill_opacity=0.86, stroke_width=1.8).move_to([p * 1.05, beam_y + 0.38, 0]))
            g.add(Line([-d * 1.05, beam_y + 1.05, 0], [d * 1.05, beam_y + 1.05, 0], color=PINK, stroke_width=3.2))
            txt = Text(f"Biên độ d = {d:.2f}  →  Var(X) = {var_val:.2f}  |  SD = {sd_val:.2f}", font=SANS, font_size=25, color=PINK)
            if txt.width > 7.9: txt.scale_to_fit_width(7.9)
            txt.move_to([0, -1.65, 0])
            bg = RoundedRectangle(width=6.8, height=0.50, corner_radius=0.14, color=TEAL, fill_color="#071f24", fill_opacity=0.92, stroke_width=1.6).move_to([0, -2.50, 0])
            w = max(0.2, min(1.0, var_val / 6.5) * 6.6)
            bar = RoundedRectangle(width=w, height=0.34, corner_radius=0.10, fill_color=PINK, fill_opacity=0.92, stroke_width=0).move_to(bg.get_center()).align_to(bg, LEFT).shift(RIGHT * 0.1)
            g.add(txt, bg, bar)
            return g

        masses = always_redraw(get_masses)
        self.add(masses)
        self.wait(3.5)
        self.play(d_trk.animate.set_value(1.5), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(d_trk.animate.set_value(3.1), run_time=6.5, rate_func=smooth)
        m_end = view_caption("Tăng khoảng cách gấp 2 lần ⇒ Phương sai tăng gấp 4 LẦN (theo bình phương)!", color=GOLD, size=24, y=-3.85)
        self.play(FadeIn(m_end), run_time=0.7)
        self.wait(7.0)
        clear_except(self, keep)

        act_banner(self, 3, "Công Thức Tính Nhanh & LOTUS", "Tính Var(X) = E[X²] − (E[X])² cho xúc xắc cân đối", color=LAVENDER, hold=4.5)
        step_cards(self, "Tự tay tính E[X] và Var(X) của xúc xắc 6 mặt", [
            ("Bước 1 · Kỳ vọng E[X]", "E[X] = (1 + 2 + 3 + 4 + 5 + 6) / 6 = 3.5.\nChú ý: E[X] = 3.5 thậm chí KHÔNG nằm trên mặt xúc xắc nào!", CYAN),
            ("Bước 2 · Kỳ vọng bình phương E[X²] (LOTUS)", "E[X²] = (1² + 2² + 3² + 4² + 5² + 6²) / 6 = 91 / 6 ≈ 15.17.\nCảnh giác: E[X²] = 15.17 ≠ (E[X])² = 12.25!", GOLD),
            ("Bước 3 · Phương sai & Độ lệch chuẩn", "Var(X) = E[X²] − (E[X])² = 15.17 − 12.25 = 2.92.\nĐộ lệch chuẩn σ = √2.92 ≈ 1.71.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Tính Tuyến Tính Kỳ Diệu & Quy Tắc Phương Sai", "Điểm khác biệt sống còn giữa E[X + Y] và Var(X + Y)", color=PINK, hold=4.5)
        step_cards(self, "Ba quy tắc vàng cho tổng biến ngẫu nhiên", [
            ("1. Tuyến tính của Kỳ vọng (LUÔN ĐÚNG!)", "E[aX + bY + c] = a·E[X] + b·E[Y] + c.\nĐúng ngay cả khi X và Y PHỤ THUỘC nhau chặt chẽ!", MINT),
            ("2. Biến đổi tuyến tính Phương sai", "Var(aX + b) = a²·Var(X).\nCộng hằng số b chỉ dịch chuyển đồ thị, KHÔNG làm thay đổi độ tỏa!", CYAN),
            ("3. Phương sai của tổng (Cần hiệp phương sai!)", "Var(X + Y) = Var(X) + Var(Y) + 2·Cov(X, Y).\nChỉ cộng thẳng Var(X) + Var(Y) khi X, Y không tương quan (Cov = 0)!", CORAL),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Thử thách phép biến đổi aX + b", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Điểm thi X có E[X] = 6.0 và Var(X) = 1.5.\nGiảng viên thưởng thêm +1 điểm rồi nhân đôi: Y = 2(X + 1). Tính E[Y] và Var(Y)?", GOLD),
            ("Đáp án chuẩn xác", "• E[Y] = 2·(6.0 + 1) = 14.0.\n• Var(Y) = 2²·Var(X) = 4 × 1.5 = 6.0 (cộng +1 không đổi phương sai!).", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
