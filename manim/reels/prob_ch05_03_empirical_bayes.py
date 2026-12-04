"""Reel 05-03 (>= 3 phút): Ước lượng trong ML hiện đại — Empirical Bayes & MLE."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

raw_a, raw_b = 1.0, 0.90
eb_a, eb_b = 9.0 / 11.0, 53.0 / 60.0
assert raw_a > raw_b and eb_b > eb_a

class EmpiricalBayesRanking(Scene):
    def construct(self):
        stars = make_starfield(85, seed=503)
        self.add(stars)
        badge = view_caption("CHƯƠNG 5 · BÀI 03 · ƯỚC LƯỢNG TRONG ML HIỆN ĐẠI", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Empirical Bayes:\nThoát Bẫy '1/1 = 100%'", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: The Ranking Trap on Real Platforms (~36s)
        act_banner(self, 1, "Bẫy Xếp Hạng Trên Sàn Thương Mại Điện Tử", "Nếu sắp xếp theo tỉ lệ đánh giá 5 sao thô (MLE), ai sẽ lên Top 1?", color=CORAL, hold=5.0)
        step_cards(self, "Vì sao MLE thô thất bại khi cỡ mẫu nhỏ?", [
            ("Shop A mới mở: 1/1 đánh giá 5 sao", "Ước lượng MLE: p̂ = 1/1 = 100%!\nĐộ bất định khổng lồ vì mới có đúng 1 khách mua.", CORAL),
            ("Shop B uy tín: 45/50 đánh giá 5 sao", "Ước lượng MLE: p̂ = 45/50 = 90.0%.\nTin cậy hơn rất nhiều nhưng lại bị đẩy xuống dưới Shop A!", GOLD),
            ("Ý tưởng Empirical Bayes (Shrinkage)", "Học phân phối tiên nghiệm Beta(α₀, β₀) từ TOÀN BỘ hàng nghìn shop\ntrên sàn, rồi kéo nhẹ từng shop về mức trung bình chung!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 2: Live Empirical Bayes Shrinkage Animation (~46s)
        act_banner(self, 2, "Quan Sát Hiệu Ứng Co (Shrinkage)", "Áp dụng tiên nghiệm toàn sàn Beta(8, 2) (trung bình 80%) vào 2 shop!", color=CYAN, hold=4.5)

        t_trk = ValueTracker(0.0)
        def get_bars():
            t = t_trk.get_value()
            pa = (1.0 - t) * raw_a + t * eb_a
            pb = (1.0 - t) * raw_b + t * eb_b
            mode = "Xếp hạng thô (MLE)" if t < 0.2 else ("Đang co về tiên nghiệm Beta(8, 2)..." if t < 0.85 else "Empirical Bayes (Hậu nghiệm)")
            w_max = 6.2
            la = Text(f"Shop A (1/1 đánh giá):  {pa*100:.1f}%", font=SANS, font_size=24, color=CORAL if pb > pa else GOLD).move_to([0, 1.75, 0])
            bga = RoundedRectangle(width=w_max, height=0.64, corner_radius=0.14, color=CORAL, fill_color="#220d14", fill_opacity=0.9, stroke_width=1.8).move_to([0, 0.98, 0])
            ba = RoundedRectangle(width=max(0.2, pa*(w_max-0.16)), height=0.46, corner_radius=0.10, fill_color=CORAL, fill_opacity=0.92, stroke_width=0).move_to(bga.get_center()).align_to(bga, LEFT).shift(RIGHT * 0.08)

            lb = Text(f"Shop B (45/50 đánh giá):  {pb*100:.1f}%", font=SANS, font_size=24, color=MINT if pb > pa else CYAN).move_to([0, -0.35, 0])
            bgb = RoundedRectangle(width=w_max, height=0.64, corner_radius=0.14, color=MINT, fill_color="#09211b", fill_opacity=0.9, stroke_width=1.8).move_to([0, -1.12, 0])
            bb = RoundedRectangle(width=max(0.2, pb*(w_max-0.16)), height=0.46, corner_radius=0.10, fill_color=MINT, fill_opacity=0.92, stroke_width=0).move_to(bgb.get_center()).align_to(bgb, LEFT).shift(RIGHT * 0.08)

            px = bga.get_left()[0] + 0.08 + 0.80 * (w_max - 0.16)
            pline = DashedLine([px, 2.15, 0], [px, -1.75, 0], color=LAVENDER, stroke_width=2.2)
            plbl = Text("Prior = 80%", font=SANS, font_size=20, color=LAVENDER).move_to([px, -2.10, 0])

            winner = "Top 1: Shop A (100% ảo!)" if pa > pb else "Top 1: Shop B (88.3% — thắng thuyết phục!)"
            wt = Text(winner, font=SANS, font_size=27, color=CORAL if pa > pb else MINT)
            if wt.width > 7.9: wt.scale_to_fit_width(7.9)
            wt.move_to([0, -3.35, 0])
            return VGroup(Text(mode, font=SANS, font_size=26, color=GOLD).move_to([0, 2.95, 0]), la, bga, ba, lb, bgb, bb, pline, plbl, wt)

        vis = always_redraw(get_bars)
        self.add(vis)
        self.wait(4.5)
        self.play(t_trk.animate.set_value(0.5), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(t_trk.animate.set_value(1.0), run_time=5.5, rate_func=smooth)
        m_ok = view_caption("Shop ít dữ liệu bị kéo mạnh về 80%; Shop nhiều dữ liệu giữ vững 88.3%!", color=MINT, size=23, y=-4.55)
        self.play(FadeIn(m_ok), run_time=0.7)
        self.wait(7.0)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation of Beta-Binomial Empirical Bayes (~38s)
        act_banner(self, 3, "Tự Tay Tính Điểm Hậu Nghiệm", "Tiên nghiệm toàn sàn Beta(α₀ = 8, β₀ = 2) — tương đương 10 phiếu ảo", color=LAVENDER, hold=4.5)
        step_cards(self, "Công thức p̂_EB = (k + α₀) / (n + α₀ + β₀)", [
            ("Shop A (k = 1, n = 1)", "p̂_EB(A) = (1 + 8) / (1 + 8 + 2) = 9 / 11 = 81.8%!\n10 phiếu ảo áp đảo 1 phiếu thật → co mạnh về mức trung bình 80%.", CORAL),
            ("Shop B (k = 45, n = 50)", "p̂_EB(B) = (45 + 8) / (50 + 8 + 2) = 53 / 60 = 88.3%!\n50 phiếu thật áp đảo 10 phiếu ảo → chỉ dịch nhẹ từ 90% về 88.3%.", MINT),
            ("Kết quả xếp hạng mới", "Shop B (88.3%) > Shop A (81.8%)!\nCùng nguyên lý được dùng bởi IMDb, Amazon, và hệ thống quảng cáo CTR!", GOLD),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 4: Bridge to Deep Learning — MLE IS Cross-Entropy & MSE! (~38s)
        act_banner(self, 4, "Cầu Nối Tới Deep Learning Hiện Đại", "Các hàm mất mát nổi tiếng của AI thực chất đều là MLE!", color=PINK, hold=4.5)
        step_cards(self, "Ba cây cầu thống kê trong mạng nơ-ron sâu", [
            ("1. Cross-Entropy Loss = Tối đa hóa MLE Bernoulli/Categorical", "Tối thiểu hóa −∑ yᵢ·log(p̂ᵢ) chính là cực đại hóa log-likelihood!\nMọi LLM (GPT, Gemini) đều đang giải bài toán MLE trên từng token!", CYAN),
            ("2. MSE Loss = MLE với nhiễu chuẩn Gaussian", "Giả định y = f(x) + ε với ε ~ N(0, σ²) → −log L tỉ lệ đúng với ∑(y − ŷ)²!", GOLD),
            ("3. Weight Decay (L2) = Ước lượng MAP với Prior Gaussian", "Thêm λ‖w‖₂² chính là đặt tiên nghiệm w ~ N(0, τ²) lên trọng số mạng!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~32s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Khi n → ∞, Empirical Bayes tiến về đâu?", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Nếu Shop B có tới 10,000 đánh giá (9,000 sao 5), giá trị p̂_EB\nvới tiên nghiệm Beta(8, 2) sẽ gần bằng bao nhiêu?", GOLD),
            ("Đáp án chuẩn xác", "(9000 + 8) / (10000 + 10) = 89.99% ≈ 90.0% (khớp hệt MLE)!\nKhi dữ liệu dồi dào, dữ liệu tự lên tiếng và ảnh hưởng của tiên nghiệm biến mất!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
