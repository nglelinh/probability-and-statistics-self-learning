"""Reel 08-03 (>= 3 phút): ANOVA hiện đại — Thí nghiệm giai thừa 2×2 & Hiệu ứng tương tác."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

class FactorialInteraction2x2(Scene):
    def construct(self):
        stars = make_starfield(85, seed=803)
        self.add(stars)
        badge = view_caption("CHƯƠNG 8 · BÀI 03 · THÍ NGHIỆM GIAI THỪA HIỆN ĐẠI", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Hiệu Ứng Tương Tác\nTrong Bảng Giai Thừa 2×2", size=44, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Vì Sao Thử Từng Yếu Tố Một (OFAT) Thất Bại?", "Trong sản phẩm số, tác động của nút bấm A thường PHỤ THUỘC vào bố cục B!", color=CORAL, hold=5.0)
        step_cards(self, "Thiết kế Giai thừa 2×2 = ANOVA Hai Chiều", [
            ("1. Hiệu ứng chính (Main Effect A & B)", "Tác động trung bình của riêng yếu tố A (hoặc B) khi gộp qua các mức còn lại.", CYAN),
            ("2. Hiệu ứng tương tác (Interaction A × B)", "Khi tác động của A ĐỔI HƯỚNG hoặc ĐỔI ĐỘ LỚN tùy vào trạng thái của B!\nVí dụ: Nút xanh thắng trên nền sáng, nhưng thua thảm trên nền tối!", PINK),
            ("3. Quyền năng của bảng giai thừa 2×2", "Cùng 1 lượng traffic, kiểm đồng thời được cả A, B và tương tác A × B —\nkhông cần chạy 2 thí nghiệm nối tiếp tốn gấp đôi thời gian!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 2, "Biểu Đồ Tương Tác: Song Song vs Cắt Nhau", "Quan sát hai đường biến đổi từ Cộng tính (song song) sang Tương tác mạnh!", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.2, center_y=0.45, grid_n=4, active_edges=("bottom", "left"))
        x_a0, x_a1 = -1.55, 1.55
        def py(v): return -1.75 + (v / 20.0) * 4.4
        lx0 = Text("Yếu tố A = Cũ", font=SANS, font_size=21, color=TEAL).move_to([x_a0, -2.55, 0])
        lx1 = Text("Yếu tố A = Mới", font=SANS, font_size=21, color=TEAL).move_to([x_a1, -2.55, 0])
        self.play(FadeIn(stage), FadeIn(lx0), FadeIn(lx1), run_time=0.9)

        t_trk = ValueTracker(0.0)
        def get_lines():
            t = t_trk.get_value()
            b0_0, b0_1 = 6.0, 10.0 + 6.0 * t
            b1_0, b1_1 = 10.0 + 5.0 * t, 14.0 - 6.0 * t
            inter = abs((b1_1 - b1_0) - (b0_1 - b0_0))
            col_st = MINT if inter < 1.0 else (GOLD if inter < 6.0 else CORAL)
            p00, p01 = np.array([x_a0, py(b0_0), 0]), np.array([x_a1, py(b0_1), 0])
            p10, p11 = np.array([x_a0, py(b1_0), 0]), np.array([x_a1, py(b1_1), 0])
            lbl_s = Text(f"Độ lệch tương tác = {inter:.1f}%  ({'Song song (không tương tác)' if inter < 1.0 else 'CÓ TƯƠNG TÁC MẠNH!'})", font=SANS, font_size=22, color=col_st)
            if lbl_s.width > 7.8: lbl_s.scale_to_fit_width(7.8)
            lbl_s.move_to([0, -3.55, 0])
            return VGroup(
                Line(p00, p01, color=CYAN, stroke_width=5.0),
                Dot(p00, radius=0.10, color=CYAN), Dot(p01, radius=0.10, color=CYAN),
                Text(f"B=Cũ ({b0_1:.0f}%)", font=SANS, font_size=19, color=CYAN).next_to(p01, RIGHT, buff=0.10),
                Line(p10, p11, color=PINK, stroke_width=5.0),
                Dot(p10, radius=0.10, color=PINK), Dot(p11, radius=0.10, color=PINK),
                Text(f"B=Mới ({b1_1:.0f}%)", font=SANS, font_size=19, color=PINK).next_to(p11, RIGHT, buff=0.10),
                lbl_s
            )

        vis = always_redraw(get_lines)
        self.add(vis)
        self.wait(4.5)
        self.play(t_trk.animate.set_value(0.5), run_time=5.0, rate_func=linear)
        self.wait(3.5)
        self.play(t_trk.animate.set_value(1.0), run_time=5.5, rate_func=smooth)
        m_ok = view_caption("Khi hai đường CẮT NHAU: hiệu ứng chính dễ đánh lừa — phải xét từng ô tổ hợp!", color=CORAL, size=23, y=-4.55)
        self.play(FadeIn(m_ok), run_time=0.7)
        self.wait(6.5)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Bóc Tách Bảng Giai Thừa 2×2", "Tỉ lệ chuyển đổi (%): (A0,B0)=6%, (A1,B0)=16%, (A0,B1)=15%, (A1,B1)=8%", color=LAVENDER, hold=4.5)
        step_cards(self, "Tính Hiệu ứng chính vs Hiệu ứng tương tác", [
            ("Bước 1 · Hiệu ứng chính của A (trung bình)", "Khi B = Cũ: A mới tăng +10% (6 → 16%).\nKhi B = Mới: A mới GIẢM −7% (15 → 8%)!  ⇒  Trung bình chỉ +1.5% (rất nhỏ!).", GOLD),
            ("Bước 2 · Hiệu ứng tương tác A × B", "Chênh lệch giữa hai độ dốc: (−7%) − (+10%) = −17% (tương tác đảo chiều cực mạnh!).", CORAL),
            ("Bước 3 · Quyết định sản phẩm tối ưu", "Nếu chỉ nhìn hiệu ứng chính, ta tưởng A mới 'hơi tốt' và bật cả A mới + B mới (8% — tệ!).\nNhờ bảng 2×2, ta chọn đúng tổ hợp vô địch: (A mới + B cũ) đạt 16%!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Chọn Hậu Kiểm Theo Mục Tiêu Sản Phẩm", "Dunnett vs Tukey vs Holm–Bonferroni trong thí nghiệm A/B/n", color=PINK, hold=4.5)
        step_cards(self, "Ba công cụ hậu kiểm hiện đại", [
            ("1. So nhiều biến thể với 1 nhóm đối chứng (Control)", "Dùng kiểm định DUNNETT! Mạnh hơn Tukey vì chỉ so (k − 1) cặp\nvới nhóm gốc thay vì toàn bộ k(k − 1)/2 cặp!", CYAN),
            ("2. So sánh mọi cặp biến thể với nhau", "Dùng Tukey HSD (nếu cỡ mẫu đều & đồng phương sai) hoặc Holm–Bonferroni.", GOLD),
            ("3. Khi dữ liệu phân tầng / lặp lại theo user", "Chuyển từ bảng ANOVA cổ điển sang Linear Mixed Model (LMM) để chuẩn SE!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Đọc nhanh biểu đồ tương tác 2×2", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Trên biểu đồ tương tác 2×2, hai đường (B = Cũ và B = Mới) hoàn toàn SONG SONG\nvà đều dốc lên +5% khi đổi từ A cũ sang A mới. Kết luận gì về tương tác A × B?", GOLD),
            ("Đáp án chuẩn xác", "KHÔNG có tương tác (A × B = 0)! Hai yếu tố tác động cộng tính độc lập:\ntác động của A luôn là +5% bất kể B ở trạng thái nào!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=11.0)
        self.wait(5.0)
