"""Reel 02-03 (>= 3 phút): Trực quan hóa dữ liệu & Hệ số nói dối (Lie Factor)."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

real_pct = (100.0 - 95.0) / 95.0
vis_pct_90 = (10.0 - 5.0) / 5.0
assert abs(vis_pct_90 / real_pct - 19.0) < 1e-6

class LieFactorChart(Scene):
    def construct(self):
        stars = make_starfield(85, seed=203)
        self.add(stars)
        badge = view_caption("CHƯƠNG 2 · BÀI 03 · TRỰC QUAN HÓA DỮ LIỆU", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Nghệ Thuật Biểu Đồ &\nHệ Số Nói Dối 19×", size=48, colors=(CORAL, GOLD, CYAN), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Choosing the Right Chart (~36s)
        act_banner(self, 1, "Chọn Đúng Biểu Đồ Cho Từng Câu Hỏi", "Cùng một bảng dữ liệu, chọn sai biểu đồ sẽ che mất quy luật thật", color=GOLD, hold=5.0)
        step_cards(self, "Ba nhóm biểu đồ thống kê cốt lõi", [
            ("1. Xem hình dáng phân phối (1 biến)", "Histogram, KDE, Boxplot, Violin plot.\nPhát hiện ngay phân phối lệch, nhiều đỉnh hay điểm ngoại lai!", CYAN),
            ("2. So sánh giữa các nhóm", "Bar chart (bắt buộc trục tung từ 0) & Grouped Boxplot.\nNhìn thấy ngay cả trung vị lẫn độ chồng lấn giữa các nhóm.", GOLD),
            ("3. Khám phá mối quan hệ (2+ biến)", "Scatter plot (tuyến tính / phi tuyến), Heatmap ma trận tương quan.\nNhớ bộ tứ Anscombe: cùng r = 0.816 nhưng 4 hình dáng khác hẳn!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 2: Live Y-Axis Truncation & Lie Factor 1x -> 19x (~48s)
        act_banner(self, 2, "Cạm Bẫy Cắt Trục Tung (Truncated Axis)", "Cùng 2 con số 95 và 100 — kéo gốc trục y từ 0 lên 90!", color=CORAL, hold=4.5)

        ymin_trk = ValueTracker(0.0)
        base_y, max_h = -1.75, 4.5
        def get_chart():
            ym = ymin_trk.get_value()
            span = max(10.0, 100.0 - ym)
            h_a = max(0.2, ((95.0 - ym) / span) * max_h)
            h_b = max(0.2, ((100.0 - ym) / span) * max_h)
            vis_pct = (h_b - h_a) / h_a
            lf = vis_pct / real_pct
            col_b = MINT if lf < 1.5 else (GOLD if lf < 5.0 else CORAL)
            g = VGroup(
                Line([-2.8, base_y, 0], [2.8, base_y, 0], color=TEAL, stroke_width=2.5),
                Line([-2.8, base_y, 0], [-2.8, base_y + max_h + 0.25, 0], color=TEAL, stroke_width=2.5),
                Text(f"y_min = {ym:.0f}", font=SANS, font_size=21, color=col_b).move_to([-2.95, base_y - 0.38, 0]),
                Text("100", font=SANS, font_size=20, color=TEAL).move_to([-3.25, base_y + max_h, 0]),
            )
            ba = RoundedRectangle(width=1.45, height=h_a, corner_radius=0.10, color=CYAN, fill_color=CYAN, fill_opacity=0.82, stroke_width=2.0).move_to([-1.1, base_y + h_a / 2.0, 0])
            bb = RoundedRectangle(width=1.45, height=h_b, corner_radius=0.10, color=col_b, fill_color=col_b, fill_opacity=0.88, stroke_width=2.0).move_to([1.1, base_y + h_b / 2.0, 0])
            g.add(ba, bb,
                  Text("A: 95", font=SANS, font_size=22, color=WHITE).next_to(ba, UP, buff=0.12),
                  Text("B: 100", font=SANS, font_size=22, color=WHITE).next_to(bb, UP, buff=0.12),
                  Text(f"Chênh thị giác: +{vis_pct*100:.1f}%   (thực tế: +5.3%)", font=SANS, font_size=25, color=WHITE).move_to([0, -3.15, 0]),
                  Text(f"Lie Factor = {lf:.1f}×", font=SANS, font_size=34, color=col_b).move_to([0, -3.95, 0]))
            return g

        chart = always_redraw(get_chart)
        self.add(chart)
        self.wait(4.5)
        self.play(ymin_trk.animate.set_value(50.0), run_time=5.0, rate_func=linear)
        self.wait(4.5)
        self.play(ymin_trk.animate.set_value(90.0), run_time=5.5, rate_func=linear)
        warn = view_caption("Cột B nhìn cao GẤP ĐÔI cột A dù thực tế chỉ hơn 5.3%!", color=CORAL, size=25, y=-4.95)
        self.play(FadeIn(warn), run_time=0.7)
        self.wait(7.5)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation of Edward Tufte's Lie Factor (~38s)
        act_banner(self, 3, "Tự Tay Tính Hệ Số Nói Dối (Tufte)", "Lie Factor = (% thay đổi trên hình) / (% thay đổi trong dữ liệu)", color=LAVENDER, hold=5.0)
        step_cards(self, "Kiểm chứng từng bước khi cắt trục tại y_min = 90", [
            ("Bước 1 · Thay đổi thực trong dữ liệu", "Từ 95 lên 100:  Δ_data = (100 − 95) / 95 = +5.26%.", CYAN),
            ("Bước 2 · Thay đổi thị giác trên biểu đồ", "Chiều cao cột A = 95 − 90 = 5 đơn vị; cột B = 100 − 90 = 10 đơn vị.\nΔ_graphic = (10 − 5) / 5 = +100.0% (cao gấp đôi!).", CORAL),
            ("Bước 3 · Chia tỉ số ra Lie Factor", "Lie Factor = 100.0% / 5.26% = 19.0×!\nChuẩn trung thực của Tufte đòi hỏi Lie Factor ∈ [0.95, 1.05]!", GOLD),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 4: 3 Other Misleading Graph Tricks (~36s)
        act_banner(self, 4, "3 Chiêu Thao Túng Biểu Đồ Khác", "Biết để không bị đánh lừa khi đọc báo cáo và truyền thông", color=PINK, hold=4.5)
        step_cards(self, "Cảnh giác với 3 lỗi thiết kế phổ biến", [
            ("1. Biểu đồ 3D nghiêng (3D Pie / Bar)", "Góc nhìn phối cảnh làm miếng phía trước to hơn miếng phía sau\ndù tỉ lệ phần trăm bằng nhau!", CORAL),
            ("2. Phóng to theo diện tích thay vì chiều cao", "Tăng gấp đôi cả chiều rộng lẫn chiều cao của biểu tượng\nlàm diện tích tăng GẤP 4 LẦN (Lie Factor = 2×–3×)!", GOLD),
            ("3. Hai trục tung (Dual Y-Axis) tùy ý", "Co giãn hai trục khác thang có thể làm 2 chuỗi hoàn toàn độc lập\ntrông như khớp nhau hoặc cắt nhau đúng điểm mong muốn!", CYAN),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~32s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Khi nào ĐƯỢC phép không bắt đầu trục tung từ 0?", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Biểu đồ đường (Line chart) theo dõi thân nhiệt bệnh nhân 36.5°C → 39.2°C\ncó bắt buộc phải vẽ trục tung từ 0°C không?", GOLD),
            ("Đáp án chuẩn xác", "KHÔNG bắt buộc với Line chart (vì ta đọc vị trí & xu hướng, không so chiều dài cột)!\nNhưng với Bar chart (so độ dài cột), trục tung LUÔN PHẢI bắt đầu từ 0!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
