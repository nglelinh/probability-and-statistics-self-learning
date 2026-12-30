"""Reel 08-02 (>= 3 phút): ANOVA một yếu tố — Bảng ANOVA, Phân phối F & Hậu kiểm Tukey HSD."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

def f_pdf(x): return (1.0 + x / 6.0) ** (-7.0)
F_CRIT = 3.89

class ANOVAFDistTukey(Scene):
    def construct(self):
        stars = make_starfield(85, seed=802)
        self.add(stars)
        badge = view_caption("CHƯƠNG 8 · BÀI 02 · ANOVA MỘT YẾU TỐ", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Bảng ANOVA, Kiểm Định F\n& Hậu Kiểm Tukey HSD", size=45, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Quy Trình 2 Bước Của ANOVA Một Yếu Tố", "Bước 1: Kiểm định tổng thể (F-test) · Bước 2: Hậu kiểm (Post-hoc)!", color=GOLD, hold=5.0)
        step_cards(self, "Vì sao p-value của ANOVA chỉ mới là nửa câu chuyện?", [
            ("Giả thuyết của ANOVA một yếu tố", "H₀: μ₁ = μ₂ = ··· = μₖ.\nH₁: Có ÍT NHẤT MỘT cặp trung bình nhóm khác nhau!", CYAN),
            ("Hạn chế của F-test (Omnibus Test)", "Khi F > F_crit (p < 0.05), ANOVA chỉ báo 'có sự khác biệt đâu đó' —\nKHÔNG cho biết cụ thể A khác B, B khác C, hay C khác A!", CORAL),
            ("Hậu kiểm Tukey HSD (Honestly Significant Difference)", "So sánh ĐỒNG THỜI mọi cặp nhóm bằng phân phối Studentized Range q,\ngiữ chặt sai lầm Loại I toàn cục ≤ 5%!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 2, "Phân Phối F Một Phía & Biểu Đồ Tukey HSD", "Quan sát F_obs vượt ngưỡng F_crit = 3.89, rồi dùng Tukey chỉ mặt cặp khác biệt!", color=CYAN, hold=4.5)
        x0, x1, base_y = -3.4, 3.4, 0.45
        def pt(x, y): return np.array([x0 + (x / 9.0)*(x1 - x0), base_y + y * 2.45, 0.0])
        xs = np.linspace(0.0, 9.0, 100)
        f_curve = VMobject(color=CYAN, stroke_width=3.8).set_points_smoothly([pt(x, f_pdf(x)) for x in xs])
        tail_x = xs[xs >= F_CRIT]
        tail_poly = Polygon(*([pt(F_CRIT, 0)] + [pt(x, f_pdf(x)) for x in tail_x] + [pt(9.0, 0)]), fill_color=CORAL, fill_opacity=0.40, stroke_width=0)
        crit_l = DashedLine(pt(F_CRIT, 0), pt(F_CRIT, 0.85), color=CORAL, stroke_width=2.2)
        crit_t = Text("F_crit = 3.89 (α=0.05)", font=SANS, font_size=19, color=CORAL).move_to([pt(F_CRIT, 0)[0] + 1.15, base_y + 2.15, 0])
        axis = Line([x0, base_y, 0], [x1, base_y, 0], color=TEAL, stroke_width=2.0)
        self.play(Create(axis), Create(f_curve), FadeIn(tail_poly), Create(crit_l), FadeIn(crit_t), run_time=1.1)

        f_trk = ValueTracker(1.2)
        def get_fdot():
            fv = f_trk.get_value()
            col = CORAL if fv > F_CRIT else GOLD
            pos = pt(fv, f_pdf(fv))
            return VGroup(
                Line(pt(fv, 0), pos, color=col, stroke_width=3.5),
                Dot(pos, radius=0.09, color=WHITE),
                Text(f"F_obs = {fv:.2f}  ({'Bác bỏ H₀!' if fv > F_CRIT else 'Chấp nhận H₀'})", font=SANS, font_size=24, color=col).move_to([0, -0.35, 0])
            )
        fdot = always_redraw(get_fdot)
        self.add(fdot)
        self.wait(2.5)
        self.play(f_trk.animate.set_value(6.85), run_time=5.5, rate_func=smooth)
        self.wait(3.0)

        tuk_h = view_caption("Hậu kiểm Tukey HSD (95% CI cho hiệu 2 trung bình):", color=GOLD, size=23, y=-1.35)
        zero_l = DashedLine([-0.6, -1.85, 0], [-0.6, -4.35, 0], color=WHITE, stroke_width=2.0)
        z_lbl = Text("0", font=SANS, font_size=18, color=WHITE).move_to([-0.6, -4.6, 0])
        self.play(FadeIn(tuk_h), Create(zero_l), FadeIn(z_lbl), run_time=0.7)
        pairs = [
            ("B − A", -1.5, 0.4, TEAL, "Chứa 0 → Không khác"),
            ("C − B", 0.3, 2.2, MINT, "Không chứa 0 → Khác!"),
            ("C − A", 1.1, 3.0, PINK, "Không chứa 0 → Khác!"),
        ]
        for idx, (nm, lo, hi, col, note) in enumerate(pairs):
            y = -2.25 - idx * 0.85
            p_lo, p_hi = -0.6 + lo * 0.72, -0.6 + hi * 0.72
            row = VGroup(
                Text(nm, font=SANS, font_size=21, color=col).move_to([-3.25, y, 0]),
                Line([p_lo, y, 0], [p_hi, y, 0], color=col, stroke_width=5.0),
                Dot([0.5*(p_lo+p_hi), y, 0], radius=0.08, color=WHITE),
                Text(note, font=SANS, font_size=19, color=col).move_to([2.35, y, 0]),
            )
            self.play(FadeIn(row, shift=RIGHT * 0.2), run_time=0.9)
            self.wait(2.5)
        self.wait(4.5)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Lập Bảng ANOVA & Tính Tukey HSD", "k = 3 nhóm, mỗi nhóm n = 5 (N = 15): x̄_A = 10, x̄_B = 11, x̄_C = 14", color=LAVENDER, hold=4.5)
        step_cards(self, "Từ SS → MS → F → Ngưỡng HSD", [
            ("Bước 1 · Bậc tự do (df) & Mean Square", "df_Between = k − 1 = 2   |   df_Within = N − k = 12.\nVới SS_B = 43.3, SS_W = 38.0  ⇒  MS_B = 21.65,  MS_W = 3.17.", CYAN),
            ("Bước 2 · Thống kê F và quyết định", "F = 21.65 / 3.17 = 6.83 > F_crit(2, 12) = 3.89  ⇒  Bác bỏ H₀!", GOLD),
            ("Bước 3 · Ngưỡng Tukey HSD (q₀.₀₅(3, 12) = 3.77)", "HSD = q · √(MS_W / n) = 3.77 × √(3.17 / 5) = 3.00!\n|C − A| = 4.0 > 3.0 (Khác!) · |C − B| = 3.0 (Sát biên) · |B − A| = 1.0 (Không!).", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Độ Lớn Hiệu Ứng (Effect Size η²) & Lưu Ý", "p < 0.05 chỉ nói 'khác 0', KHÔNG nói khác biệt có đủ lớn về mặt thực tế!", color=PINK, hold=4.5)
        step_cards(self, "Ba điều cần nhớ sau khi chạy ANOVA", [
            ("1. Eta-squared: η² = SS_Between / SS_Total", "Tỉ lệ phương sai được giải thích bởi biến nhóm (tương tự R² trong hồi quy!).\nQuy ước: 0.01 (nhỏ) · 0.06 (vừa) · ≥ 0.14 (lớn).", CYAN),
            ("2. Chỉ chạy Tukey HSD KHI F-test có ý nghĩa", "Chạy hậu kiểm khi F chưa bác bỏ H₀ sẽ dễ săn nhầm nhiễu ngẫu nhiên!", GOLD),
            ("3. Khi các nhóm không đồng phương sai", "Thay Tukey HSD bằng Games–Howell post-hoc (kết hợp cùng Welch's ANOVA)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Kiểm tra nhanh bậc tự do bảng ANOVA", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Một thí nghiệm ANOVA một yếu tố so sánh k = 4 phương pháp giảng dạy\ntrên tổng cộng N = 40 sinh viên. Bậc tự do (df_Between, df_Within) là bao nhiêu?", GOLD),
            ("Đáp án chuẩn xác", "df_Between = k − 1 = 4 − 1 = 3!\ndf_Within = N − k = 40 − 4 = 36! (Tổng df_Total = 3 + 36 = 39 = N − 1).", MINT),
        ], y_start=1.4, dy=2.65, step_hold=11.0)
        self.wait(5.0)
