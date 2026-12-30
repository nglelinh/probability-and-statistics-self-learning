"""Reel 04-03 (>= 3 phút): Gia phả phân phối — Nhị thức → Poisson & Tính không nhớ."""
import math
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

LAM = 4.0
KS = list(range(12))
POIS = [math.exp(-LAM) * (LAM ** k) / math.factorial(k) for k in KS]
def binom_pmf(n, k):
    if k > n: return 0.0
    p = LAM / n
    return math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))
assert abs(binom_pmf(100, 4) - POIS[4]) < 0.005

class BinomialToPoisson(Scene):
    def construct(self):
        stars = make_starfield(85, seed=403)
        self.add(stars)
        badge = view_caption("CHƯƠNG 4 · BÀI 02 · CÁC PHÂN PHỐI QUAN TRỌNG", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Nhị Thức → Poisson &\nGia Phả Phân Phối", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Family Tree of Key Distributions (~36s)
        act_banner(self, 1, "Bản Đồ Gia Phả Các Phân Phối", "Mỗi phân phối trả lời một câu hỏi tự nhiên về thế giới thực!", color=GOLD, hold=5.0)
        step_cards(self, "Bốn họ phân phối gặp nhiều nhất trong khoa học dữ liệu", [
            ("Bernoulli(p) → Binomial(n, p)", "Đếm số lần thành công trong n phép thử độc lập (VD: tỉ lệ click CTR).\nE[X] = np   |   Var(X) = np(1 − p).", CYAN),
            ("Poisson(λ) — Luật sự kiện hiếm", "Đếm số sự kiện trong 1 khoảng thời gian/không gian (lỗi server, cuộc gọi).\nĐặc trưng nhận dạng: E[X] = Var(X) = λ!", PINK),
            ("Exponential(λ) & Normal(μ, σ²)", "Exponential: thời gian chờ giữa 2 sự kiện Poisson (tính không nhớ!).\nNormal: giới hạn của tổng nhiều tác động độc lập (CLT)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 2: Live Binomial(n, 4/n) -> Poisson(4) Convergence (~48s)
        act_banner(self, 2, "Xấp Xỉ Nhị Thức → Poisson (λ = 4)", "Giữ nguyên trung bình np = 4, tăng n từ 5 → 100 và giảm p = 4/n!", color=CYAN, hold=4.5)

        base_y, scale_h = -1.95, 19.5
        xs = [-3.3 + k * 0.60 for k in KS]
        axis = Line([-3.7, base_y, 0], [3.7, base_y, 0], color=TEAL, stroke_width=2.2)
        k_lbls = VGroup(*[Text(str(k), font=SANS, font_size=18, color=TEAL).move_to([xs[k], base_y - 0.32, 0]) for k in KS])
        pois_dots = VGroup(*[
            VGroup(
                Dot([xs[k], base_y + POIS[k] * scale_h, 0], radius=0.13, color=PINK).set_opacity(0.35),
                Dot([xs[k], base_y + POIS[k] * scale_h, 0], radius=0.068, color=PINK),
            ) for k in KS
        ])
        leg = Text("● Chấm hồng: Poisson(λ=4)   |   ▮ Cột xanh: Binomial(n, 4/n)", font=SANS, font_size=20, color=WHITE).move_to([0, 3.25, 0])
        if leg.width > 7.8: leg.scale_to_fit_width(7.8)
        self.play(Create(axis), FadeIn(k_lbls), FadeIn(pois_dots), FadeIn(leg), run_time=1.0)

        n_trk = ValueTracker(5.0)
        def get_bars():
            nv = int(round(n_trk.get_value()))
            p = LAM / nv
            g = VGroup()
            max_err = 0.0
            for k in KS:
                pv = binom_pmf(nv, k)
                max_err = max(max_err, abs(pv - POIS[k]))
                h = max(0.03, pv * scale_h)
                r = RoundedRectangle(width=0.40, height=h, corner_radius=0.05, color=CYAN, fill_color=CYAN, fill_opacity=0.72, stroke_width=1.4)
                r.move_to([xs[k], base_y + h / 2.0, 0])
                g.add(r)
            info = Text(f"n = {nv:3d},  p = {p:.3f}  |  Sai số tối đa = {max_err:.4f}", font=SANS, font_size=24, color=GOLD)
            if info.width > 7.9: info.scale_to_fit_width(7.9)
            info.move_to([0, -3.25, 0])
            g.add(info)
            return g

        bars = always_redraw(get_bars)
        self.add(bars)
        self.wait(3.5)
        self.play(n_trk.animate.set_value(15.0), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(n_trk.animate.set_value(100.0), run_time=6.5, rate_func=smooth)
        m_ok = view_caption("Khi n ≥ 20 và p ≤ 0.05: các cột Nhị thức khớp khít Poisson(λ)!", color=MINT, size=24, y=-4.35)
        self.play(FadeIn(m_ok), run_time=0.7)
        self.wait(7.0)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation (Poisson Rare Events) (~38s)
        act_banner(self, 3, "Tự Tay Kiểm Chứng Xấp Xỉ Poisson", "Nhà máy có n = 1,000 chip, tỉ lệ lỗi p = 0.004 (λ = np = 4)", color=LAVENDER, hold=4.5)
        step_cards(self, "Tính xác suất có đúng k = 0 và k = 2 chip lỗi", [
            ("Bước 1 · Thay vào công thức Poisson(λ = 4)", "P(X = k) = e⁻⁴ · 4ᵏ / k!   (với e⁻⁴ ≈ 0.01832).", CYAN),
            ("Bước 2 · So sánh k = 0 (không chip nào lỗi)", "Binomial chính xác: (0.996)¹⁰⁰⁰ = 0.01817.\nPoisson xấp xỉ: e⁻⁴ = 0.01832  (lệch chỉ 0.00015!).", GOLD),
            ("Bước 3 · So sánh k = 2 (đúng 2 chip lỗi)", "Poisson: e⁻⁴ · 4² / 2! = 0.01832 × 8 = 0.1465 (14.65%).\nKhông cần tính giai thừa C(1000, 2) cồng kềnh!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 4: Memoryless Property of Exponential Distribution (~38s)
        act_banner(self, 4, "Tính Chất 'Không Nhớ' Của Phân Phối Mũ", "Đã chờ xe buýt 10 phút rồi — xác suất phải chờ thêm 5 phút có giảm không?", color=PINK, hold=5.0)
        step_cards(self, "P(T > s + t | T > s) = P(T > t)", [
            ("Định nghĩa hàm sống sót S(t) = P(T > t)", "Với T ~ Exponential(λ):  P(T > t) = e^(−λt).\nNếu trung bình 10 phút có 1 xe (λ = 0.1) → P(chờ > 5p) = e⁻⁰·⁵ = 60.7%.", CYAN),
            ("Chứng minh 'không nhớ' trong 1 dòng", "P(T > 15 | T > 10) = e^(−15λ) / e^(−10λ) = e^(−5λ) = P(T > 5)!\n10 phút đã chờ hoàn toàn bị 'xóa trí nhớ'!", CORAL),
            ("Khi nào dùng Exponential vs Weibull?", "Linh kiện hỏng ngẫu nhiên (không hao mòn) → Exponential.\nLinh kiện già đi theo tuổi (pin, vòng bi) → phải dùng Weibull!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~32s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Nhận dạng nhanh phân phối của bài toán thực tế", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Tổng đài nhận trung bình 6 cuộc gọi/phút theo quá trình Poisson.\nThời gian chờ giữa 2 cuộc gọi liên tiếp tuân theo phân phối nào, kỳ vọng bao nhiêu?", GOLD),
            ("Đáp án chuẩn xác", "Tuân theo phân phối Mũ Exponential(λ = 6/phút)!\nThời gian chờ trung bình E[T] = 1/λ = 1/6 phút = 10 giây!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
