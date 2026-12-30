"""Reel 06-03 (>= 3 phút): Kiểm định ở quy mô lớn — Peeking, Bonferroni & Benjamini-Hochberg FDR."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

PS = [0.004, 0.015, 0.028, 0.090, 0.420]
M, Q = 5, 0.05
BONF = Q / M
BH_THRS = [(i + 1) / M * Q for i in range(M)]
assert sum(p <= BONF for p in PS) == 1 and sum(p <= t for p, t in zip(PS, BH_THRS)) == 3

class BenjaminiHochbergFDR(Scene):
    def construct(self):
        stars = make_starfield(85, seed=603)
        self.add(stars)
        badge = view_caption("CHƯƠNG 6 · BÀI 03 · KIỂM ĐỊNH QUY MÔ LỚN", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Đa Kiểm Định (FDR)\n& Bẫy Nhìn Trộm A/B", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Bẫy Đa Kiểm Định Khi Chạy Hàng Loạt A/B", "Nếu chạy 20 thí nghiệm vô tác dụng ở α = 5%, xác suất có ≥ 1 dương giả là bao nhiêu?", color=CORAL, hold=5.0)
        step_cards(self, "Toán học đằng sau lạm phát Dương tính giả", [
            ("1. Công thức FWER (Family-Wise Error Rate)", "P(ít nhất 1 báo động giả) = 1 − (1 − 0.05)²⁰ = 64.2%!\nChạy 100 thí nghiệm → gần như CHẮC CHẮN (99.4%) có kết quả 'ảo'!", CORAL),
            ("2. Bẫy Nhìn Trộm (Peeking / Optional Stopping)", "Mở dashboard kiểm tra p-value mỗi ngày rồi dừng ngay khi thấy p < 0.05:\ntỉ lệ dương giả thực tế phình từ 5% lên tới 25%–30%!", GOLD),
            ("3. Hai chiến lược kiểm soát chuẩn", "Bonferroni: chặn tuyệt đối FWER ≤ α (nhưng bỏ sót rất nhiều hiệu ứng thật).\nBenjamini–Hochberg (FDR): giữ tỉ lệ dương giả TRONG số phát hiện ≤ q!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 2, "So Sánh Trực Quan: BH (FDR) vs Bonferroni", "5 thí nghiệm A/B đã sắp xếp p-value tăng dần với ngưỡng 0.05", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.4, center_y=0.45, grid_n=5, active_edges=("bottom", "left"))
        def pt(i, p):
            return np.array([-2.2 + ((i - 1) / 4.0) * 4.4, -1.95 + (min(p, 0.11) / 0.11) * 4.6, 0.0])

        bonf_line = DashedLine(pt(1, BONF), pt(5, BONF), color=CORAL, stroke_width=2.6)
        bonf_lbl = Text("Bonferroni: α/5 = 0.01", font=SANS, font_size=19, color=CORAL).move_to([1.1, pt(5, BONF)[1] - 0.30, 0])
        bh_line = Line(pt(1, BH_THRS[0]), pt(5, BH_THRS[-1]), color=MINT, stroke_width=3.6)
        bh_lbl = Text("Đường BH: (i/5)·0.05", font=SANS, font_size=19, color=MINT).move_to([1.05, pt(5, BH_THRS[-1])[1] + 0.32, 0])
        self.play(FadeIn(stage), Create(bonf_line), FadeIn(bonf_lbl), Create(bh_line), FadeIn(bh_lbl), run_time=1.2)

        for i, p in enumerate(PS, 1):
            col = MINT if i <= 3 else GREY_B
            pos = pt(i, p)
            d = VGroup(
                Dot(pos, radius=0.14, color=col).set_opacity(0.35),
                Dot(pos, radius=0.085, color=col),
                Text(f"p₍{i}₎={p:.3f}", font=SANS, font_size=18, color=WHITE).next_to(Dot(pos), UP if i != 3 else DOWN, buff=0.14)
            )
            self.play(FadeIn(d, scale=0.8), run_time=1.0)
            self.wait(1.8)

        c1 = RoundedRectangle(width=3.7, height=1.75, corner_radius=0.2, color=CORAL, fill_color="#220d14", fill_opacity=0.92, stroke_width=2.0).move_to([-1.95, -3.55, 0])
        t1 = Text("Bonferroni\nBác bỏ: 1/5\nQuá khắt khe!", font=SANS, font_size=22, color=CORAL, line_spacing=1.28).move_to(c1.get_center())
        c2 = RoundedRectangle(width=3.7, height=1.75, corner_radius=0.2, color=MINT, fill_color="#09211b", fill_opacity=0.92, stroke_width=2.0).move_to([1.95, -3.55, 0])
        t2 = Text("Benjamini–Hochberg\nBác bỏ: 3/5\nKiểm soát FDR ≤ 5%", font=SANS, font_size=22, color=MINT, line_spacing=1.28).move_to(c2.get_center())
        self.play(FadeIn(c1), FadeIn(t1), FadeIn(c2), FadeIn(t2), run_time=1.0)
        self.wait(8.5)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Chạy Thủ Tục Benjamini–Hochberg", "Duyệt ngược từ p lớn nhất để tìm chỉ số k* lớn nhất thỏa p₍ᵢ₎ ≤ (i/m)q", color=LAVENDER, hold=4.5)
        step_cards(self, "Bảng kiểm từng thí nghiệm (m = 5, q = 0.05)", [
            ("Thí nghiệm 1 & 2", "i=1: p=0.004 ≤ 0.010 (ĐẠT cả Bonferroni & BH)\ni=2: p=0.015 ≤ 0.020 (Bonferroni trượt, BH ĐẠT!).", CYAN),
            ("Thí nghiệm 3 (k* = 3!)", "i=3: p=0.028 ≤ 0.030 (BH ĐẠT! Đây là chỉ số lớn nhất thỏa điều kiện).\nDo đó bác bỏ TOÀN BỘ i = 1, 2, 3!", MINT),
            ("Thí nghiệm 4 & 5", "i=4: p=0.090 > 0.040 (không đạt)  |  i=5: p=0.420 > 0.050 (không đạt).\nKết quả: phát hiện 3 tính năng hiệu quả thay vì chỉ 1!", GOLD),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Bốn Kỷ Luật Vàng Khi Chạy A/B Quy Mô Lớn", "Cách các hãng công nghệ bảo vệ độ tin cậy của nền tảng thí nghiệm", color=PINK, hold=4.5)
        step_cards(self, "Thực hành chuẩn công nghiệp (Industry Standard)", [
            ("1. Chốt trước cỡ mẫu & chỉ số chính (OEC)", "Tính Power Analysis trước khi bật thí nghiệm; không chọn chỉ số sau khi xem số!", CYAN),
            ("2. Muốn xem kết quả mỗi ngày → Dùng Kiểm định Tuần tự", "Always-Valid p-values / Sequential Testing cho phép dừng sớm an toàn mà không tăng α!", GOLD),
            ("3. Khi nào chọn Bonferroni vs BH (FDR)?", "Thử nghiệm thuốc / an toàn bay (1 sai lầm = thảm họa) → Bonferroni (FWER).\nKhám phá gene / hàng trăm A/B sản phẩm → Benjamini–Hochberg (FDR)!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Chẩn đoán lỗi sai trong thủ tục BH", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Nếu i=1 có p=0.012 (> 0.010), nhưng i=2 có p=0.018 (≤ 0.020),\nthủ tục Benjamini–Hochberg bác bỏ bao nhiêu giả thuyết?", GOLD),
            ("Đáp án chuẩn xác", "Bác bỏ CẢ 2 (i=1 và i=2)! Quy tắc BH là tìm chỉ số LỚN NHẤT k*\nthỏa p₍ₖ*₎ ≤ (k*/m)q rồi bác bỏ toàn bộ từ 1 đến k*!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
