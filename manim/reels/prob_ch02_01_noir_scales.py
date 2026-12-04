"""Reel 02-01 (>= 3 phút): Thang đo NOIR & Vì sao 40°C không nóng gấp đôi 20°C."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

k20, k40 = 20.0 + 273.15, 40.0 + 273.15
assert abs((k40 / k20) - 1.0682) < 1e-3

class NOIRTemperatureTrap(Scene):
    def construct(self):
        stars = make_starfield(85, seed=201)
        self.add(stars)
        badge = view_caption("CHƯƠNG 2 · BÀI 01 · PHÂN LOẠI & THANG ĐO DỮ LIỆU", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Thang Đo NOIR &\nBẫy 40°C vs 20°C", size=48, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: 4-tier NOIR Ladder (~38s)
        act_banner(self, 1, "Bốn Bậc Thang Đo Dữ Liệu (NOIR)", "Mỗi bậc mở khóa thêm phép toán thống kê hợp lệ — dùng sai sẽ ra kết quả vô nghĩa!", color=GOLD, hold=5.5)
        tiers = [
            ("1. Nominal (Định danh)", "Nhãn phân loại: nhóm máu, màu sắc, mã vùng.\nPhép toán hợp lệ: =, ≠, đếm tần suất, Mode.", TEAL),
            ("2. Ordinal (Thứ bậc)", "Thang Likert 1–5 sao, xếp loại A > B > C.\nPhép toán: so sánh thứ tự, Median, phân vị (KHÔNG lấy Mean!).", CYAN),
            ("3. Interval (Khoảng)", "Nhiệt độ °C, °F, năm dương lịch.\nHiệu số có nghĩa, nhưng số 0 chỉ là quy ước → KHÔNG chia tỉ lệ!", GOLD),
            ("4. Ratio (Tỷ lệ)", "Kelvin (K), thu nhập, chiều cao, thời gian tải trang.\nCó số 0 tuyệt đối → cộng, trừ, nhân, chia tỉ lệ đều hợp lệ!", MINT),
        ]
        hdr = view_caption("Từ yếu nhất (Nominal) đến mạnh nhất (Ratio)", color=GOLD, size=25, y=3.65)
        self.play(FadeIn(hdr), run_time=0.6)
        for i, (h, d, col) in enumerate(tiers):
            y = 2.45 - i * 1.95
            box = RoundedRectangle(width=7.9, height=1.72, corner_radius=0.20, color=col, fill_color="#0a161d", fill_opacity=0.94, stroke_width=2.2).move_to([0, y, 0])
            t1 = Text(h, font=SANS, font_size=23, color=col).move_to([0, y + 0.44, 0])
            t2 = Text(d, font=SANS, font_size=20, color=WHITE, line_spacing=1.24)
            if t2.width > 7.3: t2.scale_to_fit_width(7.3)
            t2.move_to([0, y - 0.22, 0])
            self.play(FadeIn(VGroup(box, t1, t2), shift=RIGHT * 0.2), run_time=0.9)
            self.wait(6.8)
        clear_except(self, keep)

        # ACT 2: Live Celsius -> Kelvin Morph (~42s)
        act_banner(self, 2, "Kiểm Chứng Bẫy 40°C vs 20°C", "Quan sát tỉ lệ thay đổi khi chuyển từ thang Khoảng (°C) sang thang Tỷ lệ (K)", color=CORAL, hold=5.0)

        sub2 = view_caption("T(Kelvin) = T(°C) + 273.15   (0 K = độ không tuyệt đối)", color=TEAL, size=24, y=3.45)
        self.play(FadeIn(sub2), run_time=0.7)

        shift_trk = ValueTracker(0.0)
        def get_bars():
            s = shift_trk.get_value()
            v1, v2 = 20.0 + s, 40.0 + s
            max_v = 330.0 if s > 5 else 45.0
            w1, w2 = max(0.3, (v1 / max_v) * 6.4), max(0.3, (v2 / max_v) * 6.4)
            unit = "°C" if s < 1.0 else "K"
            bg1 = RoundedRectangle(width=6.6, height=0.68, corner_radius=0.14, color=CYAN, fill_color="#071f24", fill_opacity=0.92, stroke_width=1.8).move_to([0, 1.55, 0])
            b1 = RoundedRectangle(width=w1, height=0.48, corner_radius=0.10, fill_color=CYAN, fill_opacity=0.92, stroke_width=0).move_to(bg1.get_center()).align_to(bg1, LEFT).shift(RIGHT * 0.1)
            l1 = Text(f"Ngày mát: {v1:.1f} {unit}", font=SANS, font_size=23, color=WHITE).move_to([0, 2.25, 0])

            bg2 = RoundedRectangle(width=6.6, height=0.68, corner_radius=0.14, color=CORAL, fill_color="#220d14", fill_opacity=0.92, stroke_width=1.8).move_to([0, -0.35, 0])
            b2 = RoundedRectangle(width=w2, height=0.48, corner_radius=0.10, fill_color=CORAL, fill_opacity=0.92, stroke_width=0).move_to(bg2.get_center()).align_to(bg2, LEFT).shift(RIGHT * 0.1)
            l2 = Text(f"Ngày nóng: {v2:.1f} {unit}", font=SANS, font_size=23, color=WHITE).move_to([0, 0.35, 0])

            rat = v2 / v1
            col_r = CORAL if s < 1.0 else MINT
            rt = Text(f"Tỉ lệ:  {v2:.1f} / {v1:.1f}  =  {rat:.3f}×", font=SANS, font_size=32, color=col_r).move_to([0, -2.05, 0])
            return VGroup(l1, bg1, b1, l2, bg2, b2, rt)

        bars = always_redraw(get_bars)
        self.add(bars)
        self.wait(4.5)
        self.play(shift_trk.animate.set_value(273.15), run_time=7.5, rate_func=smooth)
        note = view_caption("40°C = 313.15 K chỉ có động năng nhiệt lớn hơn 20°C đúng 6.8%!", color=MINT, size=25, y=-3.45)
        self.play(FadeIn(note, shift=UP * 0.15), run_time=0.8)
        self.wait(8.0)
        clear_except(self, keep)

        # ACT 3: Worked Numerical Comparison (°C vs °F vs K) (~38s)
        act_banner(self, 3, "Tự Tay Kiểm Chứng Trên Cả 3 Thang", "Một phát biểu vật lý đúng KHÔNG được đổi kết quả khi đổi đơn vị!", color=LAVENDER, hold=5.0)
        step_cards(self, "So sánh cùng 2 mốc nhiệt độ trên °C, °F và K", [
            ("Trên thang Celsius (°C)", "20°C và 40°C → tỉ số 40 / 20 = 2.00× (ảo giác 'gấp đôi'!).", CORAL),
            ("Đổi sang Fahrenheit (°F)", "20°C = 68°F và 40°C = 104°F → tỉ số 104 / 68 = 1.53×!\nCùng một hiện tượng mà tỉ số lại khác hẳn → phép chia vô nghĩa!", GOLD),
            ("Đổi sang Kelvin (thang Ratio)", "293.15 K và 313.15 K → tỉ số 313.15 / 293.15 = 1.068×.\nChỉ thang có 0 tuyệt đối mới bảo toàn tỉ lệ vật lý!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 4: Common Data Science Mistakes with NOIR (~38s)
        act_banner(self, 4, "3 Lỗi Sai Kinh Điển Trong Khoa Học Dữ Liệu", "Mã hóa sai thang đo phá hỏng ngay mô hình học máy", color=PINK, hold=5.0)
        step_cards(self, "Tránh bẫy khi tiền xử lý bảng dữ liệu", [
            ("Lỗi 1 · Mã hóa nhãn Định danh bằng số 1, 2, 3", "Gán Hà Nội=1, Đà Nẵng=2, TP.HCM=3 rồi đưa thẳng vào hồi quy\n→ mô hình tưởng TP.HCM = 3 × Hà Nội! Phải dùng One-Hot Encoding.", CORAL),
            ("Lỗi 2 · Tính trung bình điểm hài lòng 1–5 sao mù quáng", "Khoảng cách giữa 1→2 sao chưa chắc bằng 4→5 sao.\nNên báo cáo kèm Median và biểu đồ phân phối tỉ lệ từng mức!", GOLD),
            ("Lỗi 3 · Chọn sai biểu đồ cho kiểu dữ liệu", "Biến rời rạc/định danh → Bar chart (có khe hở).\nBiến liên tục → Histogram / KDE / Boxplot (không khe hở)!", CYAN),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~34s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Xác định đúng thang đo trước khi phân tích", color=MINT, hold=4.5)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Cột 'Mã bưu điện' (700000, 100000) và cột 'Thời gian phản hồi API (ms)'\nlần lượt thuộc thang đo nào trong 4 bậc NOIR?", GOLD),
            ("Đáp án chuẩn xác", "• Mã bưu điện: NOMINAL (chỉ là nhãn định danh dù viết bằng chữ số!).\n• Thời gian phản hồi (ms): RATIO (0 ms là không trễ; 200 ms lâu gấp đôi 100 ms!).", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
