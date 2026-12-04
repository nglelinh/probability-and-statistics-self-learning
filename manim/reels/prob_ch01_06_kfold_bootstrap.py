"""Reel 01-06 (>= 3 phút): K-Fold Cross-Validation & Quy luật 36.8% Bootstrap."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

assert abs((1.0 - 1.0/1000.0)**1000 - math.exp(-1)) < 1e-3

class KFoldBootstrap(Scene):
    def construct(self):
        stars = make_starfield(85, seed=106)
        self.add(stars)
        badge = view_caption("CHƯƠNG 1 · BÀI 06 · RESAMPLING & ĐÁNH GIÁ", color=GOLD, size=23, y=6.75)
        title = gradient_serif("K-Fold Cross-Validation\n& Quy Luật 36.8% Bootstrap", size=45, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Why single train/val split isn't enough (~34s)
        act_banner(self, 1, "Vấn Đề Của Một Lần Chia Ngẫu Nhiên", "Đổi random_state là điểm số nhảy lung tung — làm sao tin được?", color=GOLD, hold=5.0)
        step_cards(self, "Giải pháp Resampling (Tái lấy mẫu)", [
            ("Hạn chế của 1 lần chia 80/20", "Với dữ liệu vừa và nhỏ, kết quả phụ thuộc may rủi vào việc\nnhững điểm khó rơi vào Train hay Validation!", CORAL),
            ("Ý tưởng K-Fold Cross-Validation", "Chia dữ liệu thành K phần bằng nhau; xoay vòng mỗi phần làm\ntập Validation đúng 1 lần → mọi điểm đều được kiểm định!", CYAN),
            ("Ý tưởng Bootstrap", "Lấy mẫu CÓ HOÀN LẠI n lần từ tập n điểm để ước lượng\nđộ bất định (sai số chuẩn, khoảng tin cậy) của mọi thống kê!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=7.5)
        clear_except(self, keep)

        # ACT 2: Animated 5-Fold CV Grid (~44s)
        act_banner(self, 2, "Cơ Chế 5-Fold Cross-Validation", "Mỗi vòng dùng 80% Train, 20% VAL — lấy trung bình 5 vòng", color=CYAN, hold=4.5)

        scores = [0.89, 0.92, 0.87, 0.91, 0.90]
        rows = VGroup()
        fold_w, fold_h = 1.04, 0.56
        for k in range(5):
            y = 2.65 - k * 0.92
            row = VGroup(Text(f"Fold {k+1}", font=SANS, font_size=21, color=GOLD).move_to([-3.50, y, 0]))
            for j in range(5):
                x = -2.15 + j * 1.14
                is_val = (j == k)
                box = RoundedRectangle(
                    width=fold_w, height=fold_h, corner_radius=0.10,
                    color=PINK if is_val else TEAL,
                    fill_color="#3a1228" if is_val else "#08242b",
                    fill_opacity=0.95, stroke_width=2.2 if is_val else 1.4
                ).move_to([x, y, 0])
                t = Text("VAL" if is_val else "Train", font=SANS, font_size=18, color=PINK if is_val else CYAN).move_to(box.get_center())
                row.add(box, t)
            row.add(Text(f"{scores[k]:.2f}", font=SANS, font_size=21, color=MINT).move_to([3.65, y, 0]))
            rows.add(row)

        for row in rows:
            self.play(FadeIn(row, shift=RIGHT * 0.25), run_time=1.0)
            self.wait(2.2)

        mean_sc = sum(scores) / len(scores)
        std_sc = float(np.std(scores, ddof=1))
        res_box = RoundedRectangle(width=7.8, height=2.1, corner_radius=0.22, color=MINT, fill_color="#09211b", fill_opacity=0.95, stroke_width=2.2).move_to([0, -3.35, 0])
        res_txt = Text(
            f"CV Mean = ({' + '.join(f'{s:.2f}' for s in scores)}) / 5 = {mean_sc:.3f}\n"
            f"Độ lệch chuẩn giữa các fold: ±{std_sc:.3f}\n"
            "Báo cáo CẢ trung bình lẫn độ lệch chuẩn để thấy độ ổn định!",
            font=SANS, font_size=21, color=WHITE, line_spacing=1.32
        )
        if res_txt.width > 7.3: res_txt.scale_to_fit_width(7.3)
        res_txt.move_to(res_box.get_center())
        self.play(FadeIn(res_box), FadeIn(res_txt), run_time=1.0)
        self.wait(8.5)
        clear_except(self, keep)

        # ACT 3: Live Bootstrap Out-of-Bag Curve (1 - 1/n)^n -> 36.8% (~46s)
        act_banner(self, 3, "Quy Luật 36.8% Của Bootstrap", "Lấy mẫu có hoàn lại n lần: bao nhiêu % điểm KHÔNG bao giờ được chọn?", color=PINK, hold=5.0)

        sub2 = view_caption("P(1 điểm không được chọn trong n lượt) = (1 − 1/n)ⁿ", color=GOLD, size=24, y=3.65)
        x0, x1, y0, y1 = -3.3, 3.3, -2.55, 2.35
        def bpt(n, p):
            return np.array([x0 + ((n - 2.0) / 48.0) * (x1 - x0), y0 + ((p - 0.20) / 0.35) * (y1 - y0), 0.0])

        axis = VGroup(Line([x0, y0, 0], [x1, y0, 0], color=TEAL, stroke_width=2.2), Line([x0, y0, 0], [x0, y1, 0], color=TEAL, stroke_width=2.2))
        asym = DashedLine(bpt(2, 1/math.e), bpt(50, 1/math.e), color=PINK, stroke_width=2.2)
        asym_lbl = Text("Giới hạn 1/e ≈ 36.8%", font=SANS, font_size=22, color=PINK).move_to([2.15, bpt(50, 1/math.e)[1] + 0.35, 0])
        self.play(FadeIn(sub2), Create(axis), Create(asym), FadeIn(asym_lbl), run_time=1.0)

        n_trk = ValueTracker(2.0)
        def get_oob():
            nm = int(round(n_trk.get_value()))
            pts = [bpt(k, (1.0 - 1.0/k)**k) for k in range(2, max(3, nm) + 1)]
            p_now = (1.0 - 1.0/nm)**nm * 100.0
            t1 = Text(f"n = {nm:2d}  →  Tỉ lệ Out-of-Bag = {p_now:.1f}%  |  Trong túi = {100-p_now:.1f}%", font=SANS, font_size=24, color=CYAN)
            if t1.width > 7.9: t1.scale_to_fit_width(7.9)
            t1.move_to([0, -3.55, 0])
            return VGroup(VMobject(color=CYAN, stroke_width=4).set_points_smoothly(pts), Dot(pts[-1], radius=0.09, color=WHITE), t1)

        oob_v = always_redraw(get_oob)
        self.add(oob_v)
        self.play(n_trk.animate.set_value(10.0), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(n_trk.animate.set_value(50.0), run_time=7.5, rate_func=linear)

        oob_note = view_caption("36.8% mẫu OOB là tập kiểm định 'miễn phí' của Random Forest!", color=MINT, size=24, y=-4.65)
        self.play(FadeIn(oob_note), run_time=0.7)
        self.wait(7.5)
        clear_except(self, keep)

        # ACT 4: Choosing Between K-Fold, Stratified K-Fold & LOOCV (~36s)
        act_banner(self, 4, "Chọn Phương Pháp Resampling Nào?", "Không phải bài toán nào cũng dùng K-Fold thường!", color=LAVENDER, hold=4.5)
        step_cards(self, "Bản đồ chọn nhanh trong thực tế", [
            ("5-Fold hoặc 10-Fold CV", "Lựa chọn mặc định cân bằng tốt nhất giữa độ chệch, phương sai\nvà chi phí tính toán cho hầu hết bài toán hồi quy.", CYAN),
            ("Stratified K-Fold (Phân loại mất cân bằng)", "Giữ nguyên tỉ lệ lớp (ví dụ 2% gian lận) trong MỌI fold\nđể tránh tình trạng một fold không có nổi mẫu dương tính nào!", GOLD),
            ("LOOCV (K = n)", "Độ chệch cực thấp nhưng đắt đỏ (huấn luyện n lần) và phương sai\ncao vì các tập huấn luyện trùng nhau tới (n − 2)/(n − 1)!", PINK),
        ], y_start=2.1, dy=2.25, step_hold=7.8)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~30s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Kiểm chứng trực giác Bootstrap & CV", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Trong bài toán phân loại bệnh hiếm (chỉ 1% ca dương tính),\nvì sao K-Fold ngẫu nhiên thường có thể gây lỗi khi tính AUC?", GOLD),
            ("Đáp án chuẩn xác", "Một số fold có thể không chứa ca dương tính nào (0% dương tính)!\nDùng StratifiedKFold đảm bảo mọi fold đều giữ đúng tỉ lệ 1%!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=9.0)
        self.wait(4.0)
