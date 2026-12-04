"""Reel 04-04 (>= 3 phút): Quá phân tán (Overdispersion) — Poisson vs Negative Binomial."""
import math
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

MU = 4.0
KS = list(range(10))
P_POIS = [math.exp(-MU) * (MU**k) / math.factorial(k) for k in KS]
def nb_pmf(r, k):
    p = r / (r + MU)
    return math.gamma(k + r) / (math.gamma(r) * math.factorial(k)) * (p**r) * ((1.0 - p)**k)
assert abs(P_POIS[0] - 0.018316) < 1e-4 and abs(nb_pmf(0.5, 0) - 1.0/3.0) < 1e-4

class PoissonVsNegBin(Scene):
    def construct(self):
        stars = make_starfield(85, seed=404)
        self.add(stars)
        badge = view_caption("CHƯƠNG 4 · BÀI 05 · MÔ HÌNH ĐẾM HIỆN ĐẠI", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Poisson vs Negative Binomial\nRủi Ro Ngày 0 Đơn", size=44, colors=(CORAL, GOLD, CYAN), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Why Mean Alone Is Never Enough for Count Data (~36s)
        act_banner(self, 1, "Bẫy 'Trung Bình = Phương Sai' Của Poisson", "Dữ liệu đếm thực tế (đơn hàng, lượt click, lỗi) hiếm khi tuân theo Poisson!", color=GOLD, hold=5.0)
        step_cards(self, "Hiện tượng Quá phân tán (Overdispersion)", [
            ("Ràng buộc cứng của Poisson(λ)", "Poisson ép chặt Var(X) = Mean(X) = λ.\nMọi ngày phải có tốc độ đến λ hoàn toàn giống hệt nhau!", CYAN),
            ("Thực tế kinh doanh: ngày vắng, ngày nổ đơn!", "Nhu cầu thay đổi theo thời tiết, khuyến mãi, thuật toán đề xuất...\nKhiến phương sai thực tế Var(X) ≫ Mean(X) (gấp 5–20 lần!).", CORAL),
            ("Hậu quả chết người nếu cố dùng Poisson", "Poisson đánh giá QUÁ THẤP xác suất 2 đuôi: vừa khinh thường rủi ro\nngày 0 đơn (ế ẩm), vừa đánh giá thấp ngày quá tải server!", PINK),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 2: Live Overdispersion Sweep alpha = 0.02 -> 2.0 (~48s)
        act_banner(self, 2, "Cùng μ = 4 Nhưng Phương Sai Phình To!", "Quan sát cột k = 0 vọt từ 1.8% lên 33.3% khi độ quá phân tán α tăng!", color=CORAL, hold=4.5)

        base_y, scale_h = -1.75, 13.5
        xs = [-3.15 + k * 0.70 for k in KS]
        axis = Line([-3.65, base_y, 0], [3.65, base_y, 0], color=TEAL, stroke_width=2.2)
        klbls = VGroup(*[Text(str(k), font=SANS, font_size=19, color=TEAL).move_to([xs[k], base_y - 0.32, 0]) for k in KS])
        pois_bars = VGroup(*[
            RoundedRectangle(width=0.52, height=max(0.04, P_POIS[k]*scale_h), corner_radius=0.05,
                             color=CYAN, fill_color=CYAN, fill_opacity=0.22, stroke_width=1.8).move_to([xs[k], base_y + max(0.04, P_POIS[k]*scale_h)/2.0, 0])
            for k in KS
        ])
        leg = Text("▮ Xanh mờ: Poisson (Var=4)   |   ▮ Hồng: NegBin (Var > 4)", font=SANS, font_size=20, color=WHITE).move_to([0, 3.15, 0])
        if leg.width > 7.8: leg.scale_to_fit_width(7.8)
        self.play(Create(axis), FadeIn(klbls), FadeIn(pois_bars), FadeIn(leg), run_time=1.0)

        a_trk = ValueTracker(0.02)
        def get_nb():
            alpha = a_trk.get_value()
            r_p = 1.0 / alpha
            var_nb = MU + alpha * MU * MU
            p0 = nb_pmf(r_p, 0) * 100.0
            g = VGroup()
            for k in KS:
                h = max(0.04, nb_pmf(r_p, k) * scale_h)
                col = CORAL if k == 0 else PINK
                g.add(RoundedRectangle(width=0.34, height=h, corner_radius=0.05, color=col, fill_color=col, fill_opacity=0.86, stroke_width=1.5).move_to([xs[k], base_y + h/2.0, 0]))
            g.add(
                Text(f"Var(NB) = {var_nb:.1f}  (gấp {var_nb/MU:.1f}× Poisson!)", font=SANS, font_size=25, color=GOLD).move_to([0, -2.95, 0]),
                Text(f"P(0 đơn): Poisson 1.8%   vs   NegBin {p0:.1f}%!", font=SANS, font_size=26, color=CORAL).move_to([0, -3.70, 0]),
            )
            return g

        nb_v = always_redraw(get_nb)
        self.add(nb_v)
        self.wait(3.5)
        self.play(a_trk.animate.set_value(0.5), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(a_trk.animate.set_value(2.0), run_time=6.5, rate_func=smooth)
        m_end = view_caption("Rủi ro ngày 0 đơn cao gấp 18 LẦN dự báo của Poisson!", color=CORAL, size=25, y=-4.75)
        self.play(FadeIn(m_end), run_time=0.7)
        self.wait(7.0)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation (Gamma-Poisson Mixture) (~38s)
        act_banner(self, 3, "Bản Chất Negative Binomial Là Gì?", "Chính là Poisson có tốc độ λ ngẫu nhiên tuân theo phân phối Gamma!", color=LAVENDER, hold=5.0)
        step_cards(self, "Tính tay P(X = 0) với μ = 4 và r = 0.5 (Var = 36)", [
            ("Bước 1 · Tham số thành công p = r / (r + μ)", "Với r = 0.5 và μ = 4:  p = 0.5 / (0.5 + 4) = 0.5 / 4.5 = 1/9.", CYAN),
            ("Bước 2 · Phương sai Negative Binomial", "Var(X) = μ + μ² / r = 4 + 16 / 0.5 = 4 + 32 = 36 (gấp 9× Mean!).", GOLD),
            ("Bước 3 · Xác suất ngày 0 đơn: P(X = 0) = pʳ", "P(X = 0) = (1/9)^0.5 = 1/3 = 33.3%!\nTrong khi Poisson(4) chỉ cho e⁻⁴ = 1.83% — sai lệch tới 18 lần!", CORAL),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 4: Modern ML Systems Using Count Distributions (~36s)
        act_banner(self, 4, "Ứng Dụng Trong Hệ Thống Sản Xuất & AI", "Từ dự báo tồn kho đến mô hình ngôn ngữ lớn (LLM)", color=MINT, hold=4.5)
        step_cards(self, "Ba bài toán thực tế áp dụng ngay", [
            ("1. Dự báo nhu cầu & tồn kho (DeepAR / NB Loss)", "Amazon & hệ thống bán lẻ huấn luyện mạng nơ-ron xuất (μ, α) của\nNegative Binomial thay vì MSE để ước lượng chính xác mức tồn kho an toàn!", CYAN),
            ("2. Zero-Inflated Models (ZIP / ZINB)", "Khi số lượng số 0 còn nhiều hơn cả Negative Binomial (VD: người dùng\nkhông bao giờ mua hàng), tách riêng 2 cơ chế: xác suất 'ngủ đông' + đếm!", GOLD),
            ("3. Mô hình sinh rời rạc (LLM Softmax = Categorical PMF)", "Mỗi token LLM sinh ra chính là 1 phép lấy mẫu từ phân phối rời rạc\ntrên 100,000 từ vựng (tổng xác suất = 1)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~32s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Chẩn đoán nhanh dữ liệu đếm trước khi chọn mô hình", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Số lượt mua hàng mỗi ngày của một cửa hàng có Mean = 10 và Variance = 85.\nBạn nên chọn mô hình hồi quy Poisson hay Negative Binomial?", GOLD),
            ("Đáp án chuẩn xác", "Chọn NEGATIVE BINOMIAL! Vì tỉ số Var/Mean = 8.5 ≫ 1 (quá phân tán rất mạnh).\nNếu dùng Poisson, khoảng tin cậy sẽ quá hẹp và báo động sai p-value!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
