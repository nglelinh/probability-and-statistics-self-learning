"""Reel 03-02 (>= 3 phút): Hiệu chỉnh xác suất (ECE) & Nhân quả P(Y|do(X))."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

confs = np.array([0.20, 0.50, 0.75, 0.92])
acc_raw = np.array([0.32, 0.44, 0.58, 0.68])
acc_cal = np.array([0.21, 0.49, 0.74, 0.90])
assert float(np.mean(np.abs(confs - acc_raw))) > 0.14

class CalibrationECECausal(Scene):
    def construct(self):
        stars = make_starfield(85, seed=302)
        self.add(stars)
        badge = view_caption("CHƯƠNG 3 · BÀI 02 · XÁC SUẤT TRONG AI HIỆN ĐẠI", color=GOLD, size=22, y=6.75)
        title = gradient_serif("Hiệu Chỉnh Xác Suất (ECE)\n& Nhân Quả do(X)", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        act_banner(self, 1, "Khi AI Nói '92% Chắc Chắn'...", "Điểm Softmax của mạng nơ-ron sâu KHÔNG tự động là xác suất thật!", color=GOLD, hold=5.0)
        step_cards(self, "Hiệu chỉnh xác suất (Calibration) là gì?", [
            ("Định nghĩa trực quan", "Trong 100 ca mô hình dự báo 80% mắc bệnh,\nphải có xấp xỉ 80 ca thực sự mắc bệnh → mô hình được hiệu chỉnh tốt!", CYAN),
            ("Bệnh chung của mạng nơ-ron hiện đại", "Các mạng lớn (ResNet, LLM) thường TỰ TIN THÁI QUÁ (Overconfident):\ndự báo 92% nhưng thực tế chỉ đúng 68% → rủi ro cao trong y tế & tài chính!", CORAL),
            ("Thước đo ECE (Expected Calibration Error)", "Chia dự báo thành M nhóm (bins), tính trung bình có trọng số\nđộ lệch |độ tin cậy dự báo − độ chính xác thực tế|!", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        act_banner(self, 2, "Biểu Đồ Tin Cậy (Reliability Diagram)", "Hiệu chỉnh bằng Temperature Scaling kéo đường cong về y = x!", color=CYAN, hold=4.5)
        stage = make_projection_stage(size=5.2, center_y=0.45, grid_n=5, active_edges=("bottom", "left"))
        x0, x1, y0, y1 = -2.3, 2.3, -1.85, 2.75
        def pt(p, a): return np.array([x0 + p*(x1-x0), y0 + a*(y1-y0), 0.0])

        diag = DashedLine(pt(0, 0), pt(1, 1), color=MINT, stroke_width=2.4)
        dlbl = Text("Hiệu chỉnh hoàn hảo (y = x)", font=SANS, font_size=19, color=MINT).move_to([0.25, 2.55, 0])
        lx = Text("Độ tin cậy mô hình dự báo", font=SANS, font_size=20, color=TEAL).move_to([0, -2.55, 0])
        self.play(FadeIn(stage), Create(diag), FadeIn(dlbl), FadeIn(lx), run_time=1.0)

        t_trk = ValueTracker(0.0)
        def get_rel():
            t = t_trk.get_value()
            cur = (1.0 - t) * acc_raw + t * acc_cal
            ece = float(np.mean(np.abs(confs - cur)))
            col = CORAL if ece > 0.08 else (GOLD if ece > 0.04 else MINT)
            pts = [pt(c, a) for c, a in zip(confs, cur)]
            g = VGroup()
            for c, a in zip(confs, cur):
                g.add(Line(pt(c, c), pt(c, a), color=PINK, stroke_width=3.2, stroke_opacity=0.7))
            g.add(VMobject(color=col, stroke_width=4.2).set_points_as_corners(pts))
            for p in pts: g.add(Dot(p, radius=0.095, color=WHITE))
            lbl = Text(f"ECE = {ece:.3f}  ({'Tự tin thái quá!' if ece > 0.08 else ('Đang hiệu chỉnh...' if ece > 0.04 else 'Hiệu chỉnh chuẩn!')})", font=SANS, font_size=25, color=col)
            if lbl.width > 7.9: lbl.scale_to_fit_width(7.9)
            lbl.move_to([0, -3.55, 0])
            g.add(lbl)
            return g

        rel = always_redraw(get_rel)
        self.add(rel)
        self.wait(4.5)
        self.play(t_trk.animate.set_value(0.5), run_time=5.0, rate_func=linear)
        self.wait(4.0)
        self.play(t_trk.animate.set_value(1.0), run_time=5.5, rate_func=smooth)
        m_ok = view_caption("Temperature Scaling (chia logit cho T > 1) giữ nguyên Accuracy nhưng giảm ECE 10×!", color=MINT, size=23, y=-4.55)
        self.play(FadeIn(m_ok), run_time=0.7)
        self.wait(6.5)
        clear_except(self, keep)

        act_banner(self, 3, "Tự Tay Tính ECE Trên 4 Nhóm (Bins)", "Mỗi nhóm có 25% số mẫu (w = 0.25)", color=LAVENDER, hold=4.5)
        step_cards(self, "Tính sai số hiệu chỉnh trước khi chỉnh nhiệt độ", [
            ("4 nhóm dự báo vs độ chính xác thực", "Bin 1: |0.20 − 0.32| = 0.12   |   Bin 2: |0.50 − 0.44| = 0.06\nBin 3: |0.75 − 0.58| = 0.17   |   Bin 4: |0.92 − 0.68| = 0.24.", CYAN),
            ("Cộng trung bình có trọng số", "ECE = 0.25 × (0.12 + 0.06 + 0.17 + 0.24)\n= 0.25 × 0.59 = 0.148 (lệch trung bình gần 15%!).", CORAL),
            ("Sau khi hiệu chỉnh (Temperature Scaling)", "ECE giảm mạnh từ 0.148 xuống chỉ còn 0.015 (lệch 1.5%)!\nGiờ có thể dùng trực tiếp p̂ để ra quyết định rủi ro / chi phí.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 4, "Nhân Quả: P(Y | X) Khác P(Y | do(X))", "Học máy cổ điển chỉ học tương quan — ra quyết định cần nhân quả!", color=PINK, hold=5.0)
        step_cards(self, "Phân biệt Quan sát vs Can thiệp (Judea Pearl)", [
            ("Xác suất điều kiện P(Mưa | Thấy mang ô)", "Rất cao (~85%)! Vì trời mây đen (biến nhiễu chung Z)\nvừa làm trời mưa vừa khiến mọi người mang ô.", GOLD),
            ("Xác suất can thiệp P(Mưa | do(Mang ô))", "Ép tất cả mọi người ra đường mang ô → trời có mưa hơn không?\nKHÔNG! P(Mưa | do(Mang ô)) = P(Mưa) không đổi chút nào!", MINT),
            ("Ứng dụng trong kinh doanh & sản phẩm", "P(Mua hàng | Thấy quảng cáo) cao có thể chỉ do khách vốn đã định mua.\nMuốn đo hiệu quả thật P(Mua | do(Quảng cáo)) → phải chạy A/B test!", CYAN),
        ], y_start=2.1, dy=2.25, step_hold=8.5)
        clear_except(self, keep)

        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Kiểm tra tư duy Calibration & Causal", color=MINT, hold=4.0)
        step_cards(self, "Tự kiểm sau bài học", [
            ("Câu hỏi", "Bệnh nhân uống thuốc đắt tiền có tỉ lệ tử vong CAO HƠN nhóm không uống.\nCó thể kết luận thuốc gây hại dựa trên P(Tử vong | Uống thuốc) không?", GOLD),
            ("Đáp án chuẩn xác", "KHÔNG! Có biến gây nhiễu (mức độ nặng của bệnh): bác sĩ chỉ kê thuốc đắt\ncho ca rất nặng! Phải so sánh P(Tử vong | do(Uống thuốc)) qua thử nghiệm ngẫu nhiên!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=10.5)
        self.wait(4.5)
