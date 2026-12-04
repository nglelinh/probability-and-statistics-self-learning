"""Reel 05-02 (>= 3 phút): Ước lượng khoảng — Ý nghĩa thực sự của Khoảng tin cậy 95%."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

rng = np.random.default_rng(502)
TRUE_MU = 50.0
means = np.clip(rng.normal(TRUE_MU, 1.6, size=18), TRUE_MU - 3.3, TRUE_MU + 3.3)
means[11] = 54.6
HW = 3.92
hits = [abs(m - TRUE_MU) <= HW for m in means]
assert sum(hits) == 17

class ConfidenceIntervalCoverage(Scene):
    def construct(self):
        stars = make_starfield(85, seed=502)
        self.add(stars)
        badge = view_caption("CHƯƠNG 5 · BÀI 02 · ƯỚC LƯỢNG KHOẢNG", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Khoảng Tin Cậy 95%\nThực Sự Nghĩa Là Gì?", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Common Misconception vs True Meaning (~36s)
        act_banner(self, 1, "Hiểu Nhầm Kinh Điển Về 95% CI", "Rất nhiều báo cáo đọc sai hoàn toàn ý nghĩa của khoảng tin cậy!", color=CORAL, hold=5.0)
        step_cards(self, "Cách đọc SAI vs Cách đọc ĐÚNG", [
            ("✕  Cách hiểu SAI (rất phổ biến!)", "'Có 95% xác suất trung bình tổng thể μ nằm trong [46.1, 53.9].'\nSai vì theo trường phái tần suất, μ là HẰNG SỐ — không nhảy lung tung!", CORAL),
            ("✓  Cách hiểu ĐÚNG (Frequentist)", "μ cố định; KHOẢNG ƯỚC LƯỢNG [L, U] mới là biến ngẫu nhiên!\nNếu lặp lại thí nghiệm 100 lần, khoảng ~95 khoảng sẽ 'bắt dính' μ thật.", MINT),
            ("Công thức tổng quát: Ước lượng ± Sai số biên", "x̄ ± (Hệ số tới hạn z hoặc t) × (s / √n).\nMuốn thu hẹp khoảng tin cậy đi MỘT NỬA → phải tăng cỡ mẫu gấp 4 LẦN!", CYAN),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 2: Live 18 Random Samples Dropping 95% CIs Around Fixed mu=50 (~48s)
        act_banner(self, 2, "Mô Phỏng 18 Lần Lấy Mẫu Ngẫu Nhiên", "Đường vàng μ = 50 đứng im — xem 18 khoảng tin cậy 95% rơi quanh nó!", color=CYAN, hold=4.5)

        def to_x(v): return (v - TRUE_MU) * 0.34
        mu_line = DashedLine([0, 3.15, 0], [0, -3.45, 0], color=GOLD, stroke_width=2.6)
        mu_lbl = Text("μ thật = 50 (Cố định)", font=SANS, font_size=21, color=GOLD).move_to([0, 3.45, 0])
        self.play(Create(mu_line), FadeIn(mu_lbl), run_time=0.9)

        all_cis = VGroup()
        for i, (m, ok) in enumerate(zip(means, hits)):
            y = 2.85 - i * 0.35
            col = CYAN if ok else CORAL
            all_cis.add(VGroup(
                Line([to_x(m - HW), y, 0], [to_x(m + HW), y, 0], color=col, stroke_width=3.2),
                Dot([to_x(m), y, 0], radius=0.06, color=WHITE if ok else CORAL)
            ))

        k_trk = ValueTracker(1.0)
        def get_cis():
            k = int(round(k_trk.get_value()))
            h_cnt = sum(hits[:k])
            t = Text(f"Mẫu thứ {k:2d}/18  →  Bắt dính μ: {h_cnt}/{k} ({100*h_cnt/k:.1f}%)", font=SANS, font_size=25, color=MINT if h_cnt/k >= 0.9 else GOLD)
            if t.width > 7.9: t.scale_to_fit_width(7.9)
            t.move_to([0, -4.05, 0])
            return VGroup(all_cis[:k], t)

        vis = always_redraw(get_cis)
        self.add(vis)
        self.play(k_trk.animate.set_value(11.0), run_time=6.5, rate_func=linear)
        self.wait(3.5)
        self.play(k_trk.animate.set_value(12.0), run_time=1.2, rate_func=linear)
        miss_n = view_caption("Mẫu #12 (đỏ): rơi trượt khỏi μ = 50 — hoàn toàn bình thường ở mức 5%!", color=CORAL, size=23, y=-4.95)
        self.play(FadeIn(miss_n), run_time=0.6)
        self.wait(4.5)
        self.play(FadeOut(miss_n), run_time=0.4)
        self.play(k_trk.animate.set_value(18.0), run_time=4.5, rate_func=linear)
        end_n = view_caption("Tổng kết: 17/18 khoảng (94.4% ≈ 95%) chứa đúng μ = 50!", color=MINT, size=25, y=-4.95)
        self.play(FadeIn(end_n), run_time=0.6)
        self.wait(6.5)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation (Website Load Time 95% CI) (~38s)
        act_banner(self, 3, "Ví Dụ Tính Tay: Thời Gian Tải Trang Web", "Đo n = 25 lượt tải: x̄ = 2.40s, độ lệch chuẩn mẫu s = 0.50s", color=LAVENDER, hold=4.5)
        step_cards(self, "Dựng khoảng tin cậy 95% bằng phân phối Student's t", [
            ("Bước 1 · Sai số chuẩn (Standard Error)", "SE = s / √n = 0.50 / √25 = 0.50 / 5 = 0.10 giây.", CYAN),
            ("Bước 2 · Tra hệ số tới hạn t (chưa biết σ thật!)", "Bậc tự do df = n − 1 = 24  ⇒  t_(0.025, 24) = 2.064\n(rộng hơn z = 1.96 vì ta phải ước lượng thêm σ bằng s!).", GOLD),
            ("Bước 3 · Khoảng tin cậy 95%", "2.40 ± 2.064 × 0.10 = 2.40 ± 0.21  ⇒  [2.19s, 2.61s].\nTa tin cậy 95% quy trình này bao phủ thời gian tải trung bình thật!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 4: When to Use z, t, Wilson, or Bootstrap CI (~36s)
        act_banner(self, 4, "Chọn Công Thức Khoảng Tin Cậy Nào?", "Bốn tình huống phổ biến nhất trong thực hành thống kê", color=PINK, hold=4.5)
        step_cards(self, "Cẩm nang chọn nhanh 4 loại CI", [
            ("1. Trung bình chưa biết σ → Phân phối t", "Luôn ưu tiên t-interval thay vì z-interval! Khi n lớn (n > 100),\nt tự động tiệm cận 1.96 nên không bao giờ sai.", CYAN),
            ("2. Tỉ lệ p (CTR, tỷ lệ chuyển đổi) → Khoảng Wilson", "Tránh khoảng Wald p̂ ± 1.96√(p̂(1−p̂)/n) khi p̂ gần 0 hoặc 1\n(vì có thể ra xác suất âm!). Khoảng Wilson luôn nằm trong [0, 1].", GOLD),
            ("3. Thống kê phức tạp (Median, AUC, F1) → Bootstrap CI", "Lấy mẫu lặp B = 10,000 lần rồi lấy phân vị [2.5%, 97.5%]!\nKhông cần công thức sai số chuẩn giải tích.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~32s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Độ tin cậy vs Độ rộng khoảng tin cậy", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Giữ nguyên dữ liệu mẫu, nếu tăng độ tin cậy từ 95% lên 99%,\nkhoảng tin cậy sẽ RỘNG HƠN hay HẸP HƠN?", GOLD),
            ("Đáp án chuẩn xác", "RỘNG HƠN! Muốn chắc chắn bắt trúng μ cao hơn (99% thay vì 95%),\nta phải quăng 'tấm lưới' rộng hơn (z tăng từ 1.96 lên 2.576)!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
