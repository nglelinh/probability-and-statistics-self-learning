"""Reel 08-01 (>= 3 phút): Giới thiệu ANOVA — Logic tách phương sai Giữa nhóm & Trong nhóm."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

def gauss(x, mu, s=0.65): return math.exp(-0.5 * ((x - mu) / s)**2)

class ANOVABetweenWithin(Scene):
    def construct(self):
        stars = make_starfield(85, seed=801)
        self.add(stars)
        badge = view_caption("CHƯƠNG 8 · BÀI 01 · GIỚI THIỆU VỀ ANOVA", color=GOLD, size=23, y=6.75)
        title = gradient_serif("ANOVA: Tách Phương Sai\nGiữa Nhóm & Trong Nhóm", size=44, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Vì Sao Không Chạy Nhiều Kiểm Định t-Test?", "So sánh 5 nhóm cần C(5, 2) = 10 cặp t-test → lạm phát lỗi Loại I!", color=CORAL, hold=5.0)
        step_cards(self, "Nghịch lý tên gọi: 'Phân tích Phương sai' để so Trung bình!", [
            ("1. Nguy cơ của nhiều t-test rời rạc", "Chạy 10 phép t-test ở α = 0.05 làm xác suất báo động giả tổng thể\ntăng từ 5% lên tới 1 − (0.95)¹⁰ = 40.1%!", CORAL),
            ("2. Ý tưởng thiên tài của Ronald Fisher (ANOVA)", "Đo 2 nguồn biến thiên: dao động GIỮA các trung bình nhóm (Tín hiệu)\nvà dao động TRONG nội bộ từng nhóm (Nhiễu nền)!", CYAN),
            ("3. Tỉ số F = Tín hiệu / Nhiễu", "F = MS_Between / MS_Within.\nNếu các nhóm thực sự khác nhau, Tín hiệu vượt xa Nhiễu → F ≫ 1!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 2, "Trực Quan Hóa Tín Hiệu vs Nhiễu", "Tách dần 3 đường cong nhóm ra xa nhau trong khi độ rộng mỗi nhóm giữ nguyên!", color=CYAN, hold=4.5)
        xs = np.linspace(-4.0, 4.0, 120)
        base_y = -0.55
        axis = Line([-3.7, base_y, 0], [3.7, base_y, 0], color=TEAL, stroke_width=2.2)
        self.play(Create(axis), run_time=0.8)

        sep_trk = ValueTracker(0.15)
        def get_groups():
            d = sep_trk.get_value()
            mus = [-d, 0.0, d]
            cols = [CYAN, GOLD, PINK]
            ms_between = 10.0 * (2.0 * d * d) / 2.0
            ms_within = 0.65 ** 2
            f_stat = ms_between / ms_within
            g = VGroup()
            for mu, col in zip(mus, cols):
                pts = [np.array([x*0.9, base_y + gauss(x, mu)*2.55, 0.0]) for x in xs]
                poly = [np.array([xs[0]*0.9, base_y, 0.0])] + pts + [np.array([xs[-1]*0.9, base_y, 0.0])]
                g.add(Polygon(*poly, fill_color=col, fill_opacity=0.22, stroke_width=0), VMobject(color=col, stroke_width=3.5).set_points_smoothly(pts))
            col_f = MINT if f_stat > 3.35 else GOLD
            t1 = Text(f"MS_Between = {ms_between:.2f}   |   MS_Within = {ms_within:.2f} (cố định)", font=SANS, font_size=23, color=WHITE).move_to([0, -1.75, 0])
            t2 = Text(f"F = {f_stat:.1f}  ({'Bác bỏ H₀: có nhóm khác biệt!' if f_stat > 3.35 else 'Chưa đủ bằng chứng bác bỏ H₀'})", font=SANS, font_size=24, color=col_f)
            if t2.width > 7.9: t2.scale_to_fit_width(7.9)
            t2.move_to([0, -2.55, 0])
            g.add(t1, t2)
            return g

        vis = always_redraw(get_groups)
        self.add(vis)
        self.wait(3.5)
        self.play(sep_trk.animate.set_value(0.65), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(sep_trk.animate.set_value(1.85), run_time=6.5, rate_func=smooth)
        m_ok = view_caption("Khi các nhóm tách rõ: MS_Between áp đảo MS_Within → bác bỏ H₀!", color=MINT, size=24, y=-3.85)
        self.play(FadeIn(m_ok), run_time=0.7)
        self.wait(7.0)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Kiểm Chứng Đẳng Thức Phân Rã SS", "SS_Total = SS_Between + SS_Within trên 3 nhóm nhỏ (mỗi nhóm 2 số)", color=LAVENDER, hold=4.5)
        step_cards(self, "Nhóm A: [1, 3] (x̄=2) | B: [4, 6] (x̄=5) | C: [7, 9] (x̄=8) → x̄_chung = 5", [
            ("1. SS_Between (Giữa các nhóm)", "∑ nⱼ(x̄ⱼ − x̄)² = 2(2−5)² + 2(5−5)² + 2(8−5)² = 18 + 0 + 18 = 36.0.", CYAN),
            ("2. SS_Within (Trong nội bộ từng nhóm)", "∑∑ (xᵢⱼ − x̄ⱼ)² = [(1−2)²+(3−2)²] + [(4−5)²+(6−5)²] + [(7−8)²+(9−8)²] = 6.0.", GOLD),
            ("3. SS_Total = SS_Between + SS_Within", "∑(x − 5)² = 16 + 4 + 1 + 1 + 4 + 16 = 42.0  =  36.0 + 6.0 (khớp tuyệt đối!).\nTỉ số F = (36/2) / (6/3) = 18 / 2 = 9.0!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "3 Giả Định Cốt Lõi Của ANOVA", "Kiểm tra trước khi tin p-value từ bảng ANOVA", color=PINK, hold=4.5)
        step_cards(self, "Ba điều kiện và phương án dự phòng", [
            ("1. Độc lập (Independence)", "Các quan sát giữa các nhóm và trong từng nhóm độc lập nhau (quan trọng nhất!).", CYAN),
            ("2. Phân phối chuẩn trong từng nhóm (Normality)", "Nếu lệch mạnh với mẫu nhỏ → chuyển sang kiểm định phi tham số Kruskal–Wallis!", GOLD),
            ("3. Đồng phương sai (Homogeneity of Variance)", "Kiểm tra bằng Levene's Test. Nếu phương sai khác nhau → dùng Welch's ANOVA!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Hiểu đúng bản chất của thống kê F", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Nếu giả thuyết H₀ đúng (μ₁ = μ₂ = ··· = μₖ), giá trị kỳ vọng của thống kê\nF = MS_Between / MS_Within xấp xỉ bằng bao nhiêu?", GOLD),
            ("Đáp án chuẩn xác", "Xấp xỉ bằng 1! Vì khi H₀ đúng, cả MS_Between lẫn MS_Within đều là hai ước lượng\nđộc lập của cùng một phương sai nhiễu σ², nên tỉ số của chúng dao động quanh 1!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=11.0)
        self.wait(5.0)
