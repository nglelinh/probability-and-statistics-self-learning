"""Reel 04-01 (>= 3 phút): Biến ngẫu nhiên — Vì sao PDF f(x) có thể > 1 & Tích phân thành CDF."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

SIGMA = 0.25
def pdf(x): return math.exp(-0.5 * (x / SIGMA)**2) / (SIGMA * math.sqrt(2 * math.pi))
def cdf(x): return 0.5 * (1.0 + math.erf(x / (SIGMA * math.sqrt(2.0))))
assert pdf(0.0) > 1.59 and abs(cdf(0.0) - 0.5) < 1e-6

class PDFandCDFDensity(Scene):
    def construct(self):
        stars = make_starfield(85, seed=401)
        self.add(stars)
        badge = view_caption("CHƯƠNG 4 · BÀI 01 · BIẾN NGẪU NHIÊN", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Mật Độ PDF (f > 1!)\n& Hàm Tích Lũy CDF", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Ba Hàm Đặc Trưng Của Biến Ngẫu Nhiên", "Rời rạc dùng PMF · Liên tục dùng PDF · Mọi biến đều có CDF!", color=GOLD, hold=5.0)
        step_cards(self, "Phân biệt rõ ba khái niệm nền tảng", [
            ("1. PMF — p(x) = P(X = x) (Rời rạc)", "Cho trực tiếp xác suất tại từng điểm rời rạc.\nLuôn thỏa 0 ≤ p(x) ≤ 1 và tổng ∑ p(x) = 1.", CYAN),
            ("2. PDF — f(x) (Liên tục)", "KHÔNG phải xác suất! Tại 1 điểm đơn lẻ P(X = x) = 0.\nf(x) là MẬT ĐỘ nên có thể > 1, miễn là diện tích ∫ f(x)dx = 1!", PINK),
            ("3. CDF — F(x) = P(X ≤ x) (Tổng quát)", "Luôn không giảm từ 0 → 1. Tính xác suất đoạn cực nhanh:\nP(a < X ≤ b) = F(b) − F(a)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 2, "Mật Độ f(0) = 1.60 > 1 Nhưng Diện Tích = 1", "Quét x từ −1 đến +1 trên N(0, σ = 0.25) và xem F(x) tích lũy!", color=CYAN, hold=4.5)
        x0, x1 = -3.4, 3.4
        xs = np.linspace(-1.0, 1.0, 100)
        pdf_y0, pdf_h = 0.65, 2.75
        def p_pt(x, y): return np.array([x0 + ((x+1.0)/2.0)*(x1-x0), pdf_y0 + (y/1.75)*pdf_h, 0.0])
        cdf_y0, cdf_h = -3.85, 2.45
        def c_pt(x, y): return np.array([x0 + ((x+1.0)/2.0)*(x1-x0), cdf_y0 + y*cdf_h, 0.0])

        pdf_axis = Line([x0, pdf_y0, 0], [x1, pdf_y0, 0], color=TEAL, stroke_width=2.0)
        line_1 = DashedLine(p_pt(-1.0, 1.0), p_pt(1.0, 1.0), color=GOLD, stroke_width=1.8, stroke_opacity=0.75)
        l1_t = Text("f = 1.0", font=SANS, font_size=19, color=GOLD).move_to([3.78, p_pt(1.0, 1.0)[1], 0])
        pdf_c = VMobject(color=CYAN, stroke_width=4.0).set_points_smoothly([p_pt(x, pdf(x)) for x in xs])

        cdf_axis = Line([x0, cdf_y0, 0], [x1, cdf_y0, 0], color=TEAL, stroke_width=2.0)
        cdf_top = DashedLine(c_pt(-1.0, 1.0), c_pt(1.0, 1.0), color=MINT, stroke_width=1.6, stroke_opacity=0.65)
        cdf_lbl = Text("CDF: F(x) = ∫₋∞ˣ f(t)dt ∈ [0, 1]", font=SANS, font_size=21, color=MINT).move_to([0, cdf_y0 + cdf_h + 0.35, 0])
        self.play(Create(pdf_axis), Create(line_1), FadeIn(l1_t), Create(pdf_c), Create(cdf_axis), Create(cdf_top), FadeIn(cdf_lbl), run_time=1.1)

        x_trk = ValueTracker(-0.95)
        def get_sync():
            xc = x_trk.get_value()
            sub_x = xs[xs <= xc]
            if len(sub_x) < 2: sub_x = np.array([-1.0, xc])
            poly = [p_pt(-1.0, 0.0)] + [p_pt(v, pdf(v)) for v in sub_x] + [p_pt(xc, 0.0)]
            cpts = [c_pt(v, cdf(v)) for v in sub_x]
            t = Text(f"x = {xc:+.2f}  |  Mật độ f(x) = {pdf(xc):.2f}  |  F(x) = {cdf(xc):.3f}", font=SANS, font_size=25, color=GOLD)
            if t.width > 7.9: t.scale_to_fit_width(7.9)
            t.move_to([0, -4.95, 0])
            return VGroup(
                Polygon(*poly, fill_color=CYAN, fill_opacity=0.28, stroke_width=0),
                Line(p_pt(xc, 0.0), p_pt(xc, pdf(xc)), color=PINK, stroke_width=2.6),
                Dot(p_pt(xc, pdf(xc)), radius=0.085, color=WHITE),
                VMobject(color=MINT, stroke_width=4.0).set_points_smoothly(cpts),
                Dot(cpts[-1], radius=0.09, color=WHITE),
                t
            )

        sync = always_redraw(get_sync)
        self.add(sync)
        self.play(x_trk.animate.set_value(0.0), run_time=6.0, rate_func=linear)
        m1 = view_caption("Tại x = 0: f(0) = 1.60 > 1, nhưng diện tích mới đúng 0.500!", color=PINK, size=24, y=-5.85)
        self.play(FadeIn(m1), run_time=0.6)
        self.wait(5.0)
        self.play(FadeOut(m1), run_time=0.4)
        self.play(x_trk.animate.set_value(0.95), run_time=6.0, rate_func=linear)
        m2 = view_caption("Tại x → +∞: tổng diện tích F(x) khóa chặt ở 1.000!", color=MINT, size=24, y=-5.85)
        self.play(FadeIn(m2), run_time=0.6)
        self.wait(6.0)
        clear_except(self, keep)

        act_banner(self, 3, "Ví Dụ Tính Tay Siêu Dễ Hiểu", "X ~ Uniform(0, 0.5): mật độ f(x) = 2 trên toàn đoạn [0, 0.5]!", color=LAVENDER, hold=4.5)
        step_cards(self, "Kiểm chứng diện tích và hàm CDF bằng tay", [
            ("Bước 1 · Kiểm tra tổng diện tích = 1", "Đáy = 0.5, chiều cao f(x) = 2  ⇒  Diện tích = 0.5 × 2 = 1.0!\nMật độ f(x) = 2 > 1 hoàn toàn hợp lệ (giống khối lượng riêng)!", CYAN),
            ("Bước 2 · Dựng hàm tích lũy CDF F(x)", "Với x ∈ [0, 0.5]:  F(x) = ∫₀ˣ 2 dt = 2x.\nVới x < 0: F(x) = 0  |  Với x > 0.5: F(x) = 1.", GOLD),
            ("Bước 3 · Tính xác suất đoạn [0.1, 0.35]", "P(0.1 ≤ X ≤ 0.35) = F(0.35) − F(0.1) = 0.70 − 0.20 = 0.50.\nVà đạo hàm ngược lại: F'(x) = 2 = f(x)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "3 Tính Chất Vàng Của CDF", "Nắm chắc để tránh sai lầm khi tính xác suất liên tục", color=PINK, hold=4.5)
        step_cards(self, "Bốn đặc trưng nhận dạng một CDF hợp lệ", [
            ("1. Không giảm & liên tục phải", "Nếu x₁ < x₂ thì F(x₁) ≤ F(x₂); lim(−∞) = 0 và lim(+∞) = 1.", CYAN),
            ("2. P(X = c) = 0 với biến liên tục", "Do đó P(a < X < b) = P(a ≤ X ≤ b) = F(b) − F(a).\nDấu '=' chỉ quan trọng với biến RỜI RẠC (nhảy bậc trên CDF)!", GOLD),
            ("3. Biến đổi ngược (Inverse CDF Sampling)", "Lấy U ~ Uniform(0, 1) rồi tính X = F⁻¹(U) → sinh được MỌI phân phối!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=7.8)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Kiểm tra hiểu biết về PDF & CDF", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Cho biến ngẫu nhiên liên tục X có f(2) = 1.5.\nXác suất P(X = 2) bằng bao nhiêu?", GOLD),
            ("Đáp án chuẩn xác", "P(X = 2) = 0! Vì 1 điểm có độ rộng dx = 0 nên diện tích = 0.\nChỉ trên khoảng nhỏ [2, 2 + dx] ta mới có P ≈ f(2)·dx = 1.5·dx!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
