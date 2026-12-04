"""Reel 01-05 (>= 3 phút): Quy trình ML chuẩn & Bẫy Rò rỉ Dữ liệu (Data Leakage)."""
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

train_vals = np.array([10.0, 20.0, 30.0])
all_vals = np.array([10.0, 20.0, 30.0, 100.0])
mu_clean, sd_clean = float(np.mean(train_vals)), float(np.std(train_vals))
mu_leak, sd_leak = float(np.mean(all_vals)), float(np.std(all_vals))
z_test_clean = (100.0 - mu_clean) / sd_clean
z_test_leak = (100.0 - mu_leak) / sd_leak
assert abs(mu_clean - 20.0) < 1e-6 and abs(mu_leak - 40.0) < 1e-6

class MLWorkflowLeakage(Scene):
    def construct(self):
        stars = make_starfield(85, seed=105)
        self.add(stars)
        badge = view_caption("CHƯƠNG 1 · BÀI 05 · QUY TRÌNH MACHINE LEARNING", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Quy Trình ML Chuẩn\n& Bẫy Data Leakage", size=48, colors=(CORAL, GOLD, CYAN), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: 8-Step End-to-End ML Workflow (~36s)
        act_banner(self, 1, "Bức Tranh Toàn Cảnh Quy Trình ML", "Vì sao chia tập Train / Val / Test phải đứng TRƯỚC tiền xử lý?", color=GOLD, hold=5.5)
        step_cards(self, "Ba vai trò tuyệt đối không được trộn lẫn", [
            ("1. Tập Huấn Luyện (Train — 60–70%)", "Dùng để học tham số mô hình VÀ học mọi tham số tiền xử lý\n(trung bình μ, độ lệch chuẩn σ, từ điển mã hóa, PCA...).", CYAN),
            ("2. Tập Kiểm Định (Validation — 15–20%)", "Dùng để so sánh mô hình, chọn siêu tham số (λ, độ sâu cây).\nTUYỆT ĐỐI không fit scaler trên tập này!", GOLD),
            ("3. Tập Kiểm Tra (Test — 15–20%)", "Khóa két sắt cho tới bước cuối cùng! Đánh giá đúng 1 lần\nđể phản ánh trung thực hiệu năng ngoài thực tế.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=7.8)
        clear_except(self, keep)

        # ACT 2: Side-by-Side Leakage vs Clean Pipeline + Animated z-bar (~46s)
        act_banner(self, 2, "Thí Nghiệm Rò Rỉ Dữ Liệu", "Dữ liệu: Train = [10, 20, 30]  |  Điểm ngoại lệ Test = [100]", color=CORAL, hold=5.0)

        c_bad = RoundedRectangle(width=7.8, height=3.1, corner_radius=0.25, color=CORAL, fill_color="#220d14", fill_opacity=0.92, stroke_width=2.5).move_to([0, 1.35, 0])
        bad_h = Text("✕  SAI: Fit StandardScaler trên TOÀN BỘ dữ liệu", font=SANS, font_size=23, color=CORAL).move_to([0, 2.45, 0])
        if bad_h.width > 7.3: bad_h.scale_to_fit_width(7.3)
        bad_b = Text(
            f"μ_all = {mu_leak:.1f}   |   σ_all = {sd_leak:.1f}\n"
            f"Test (100) → z = (100 − 40) / 35.4 = +{z_test_leak:.2f}\n"
            "Ngoại lệ 100 bị 'ngụy trang' như điểm bình thường!",
            font=SANS, font_size=22, color=WHITE, line_spacing=1.3
        ).move_to([0, 0.95, 0])
        if bad_b.width > 7.3: bad_b.scale_to_fit_width(7.3)
        self.play(FadeIn(c_bad), FadeIn(bad_h), FadeIn(bad_b), run_time=1.2)
        self.wait(7.0)

        c_ok = RoundedRectangle(width=7.8, height=3.1, corner_radius=0.25, color=MINT, fill_color="#09211b", fill_opacity=0.92, stroke_width=2.5).move_to([0, -2.15, 0])
        ok_h = Text("✓  ĐÚNG: Chia trước → Fit CHỈ trên Train", font=SANS, font_size=23, color=MINT).move_to([0, -1.05, 0])
        if ok_h.width > 7.3: ok_h.scale_to_fit_width(7.3)
        ok_b = Text(
            f"μ_train = {mu_clean:.1f}   |   σ_train = {sd_clean:.2f}\n"
            f"Test (100) → z = (100 − 20) / 8.16 = +{z_test_clean:.2f}\n"
            "Phát hiện ngay Test là điểm ngoại lệ cực đoan!",
            font=SANS, font_size=22, color=WHITE, line_spacing=1.3
        ).move_to([0, -2.55, 0])
        if ok_b.width > 7.3: ok_b.scale_to_fit_width(7.3)
        self.play(FadeIn(c_ok), FadeIn(ok_h), FadeIn(ok_b), run_time=1.2)
        self.wait(7.0)

        bar_lbl = view_caption("Độ lệch z của điểm Test = 100 khi bỏ rò rỉ:", color=GOLD, size=24, y=-4.55)
        b_bg = RoundedRectangle(width=7.4, height=0.46, corner_radius=0.14, color=TEAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.6).move_to([0, -5.25, 0])
        z_trk = ValueTracker(z_test_leak)
        def get_z_bar():
            zv = z_trk.get_value()
            w = max(0.3, (zv / 10.5) * 7.2)
            col = CORAL if zv < 4.0 else MINT
            r = RoundedRectangle(width=w, height=0.30, corner_radius=0.10, fill_color=col, fill_opacity=0.92, stroke_width=0)
            r.move_to(b_bg.get_center()).align_to(b_bg, LEFT).shift(RIGHT * 0.1)
            t = Text(f"z = +{zv:.2f}", font=SANS, font_size=22, color=WHITE).next_to(r, RIGHT, buff=0.15)
            if t.get_right()[0] > 3.6: t.move_to(r.get_center())
            return VGroup(r, t)
        z_bar = always_redraw(get_z_bar)
        self.play(FadeIn(bar_lbl), FadeIn(b_bg), run_time=0.6)
        self.add(z_bar)
        self.play(z_trk.animate.set_value(z_test_clean), run_time=5.5, rate_func=smooth)
        self.wait(6.0)
        clear_except(self, keep)

        # ACT 3: 3 Common Real-World Leakage Traps (~38s)
        act_banner(self, 3, "3 Dạng Data Leakage Hay Gặp Nhất", "Rất nhiều dự án đạt 99% offline nhưng sụp đổ khi deploy!", color=PINK, hold=5.0)
        step_cards(self, "Nhận diện nhanh rò rỉ dữ liệu thực chiến", [
            ("1. Rò rỉ tiền xử lý (Preprocessing Leakage)", "Điền khuyết (Imputer), chuẩn hóa (Scaler), chọn đặc trưng\ntrước khi chia Train/Val → thông tin tương lai lọt vào Train.", CORAL),
            ("2. Rò rỉ thời gian (Temporal Leakage)", "Dữ liệu chuỗi thời gian / giao dịch mà chia ngẫu nhiên!\nPhải chia theo mốc thời gian: quá khứ → Train, tương lai → Test.", GOLD),
            ("3. Rò rỉ mục tiêu (Target Leakage)", "Đưa biến chỉ xuất hiện SAU kết quả (ví dụ: ngày hủy đơn)\nvào làm đặc trưng dự đoán ngay lúc đặt đơn!", PINK),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 4: Clean Scikit-Learn Pipeline Architecture (~38s)
        act_banner(self, 4, "Giải Pháp Chống Rò Rỉ Tuyệt Đối", "Gói toàn bộ bước xử lý vào một đối tượng Pipeline duy nhất", color=MINT, hold=5.0)
        step_cards(self, "Quy tắc sắt với Pipeline trong thực hành", [
            ("Bước 1 · Chia dữ liệu trước tiên", "train_test_split(X, y) hoặc TimeSeriesSplit trước mọi phép tính.\nKhông bao giờ nhìn vào phân phối của X_test!", CYAN),
            ("Bước 2 · Bọc trong Pipeline", "pipe = Pipeline([('imp', SimpleImputer()), ('sc', StandardScaler()),\n('clf', LogisticRegression())]) → pipe.fit(X_train, y_train).", MINT),
            ("Bước 3 · Đánh giá bằng Cross-Validation", "Khi chạy cross_val_score(pipe, X_train, y_train),\nPipeline tự động fit lại Scaler riêng trên từng fold huấn luyện!", GOLD),
        ], y_start=2.1, dy=2.25, step_hold=8.2)
        clear_except(self, keep)

        # ACT 5: Quick Self-Check Quiz (~32s)
        act_banner(self, 5, "Câu Hỏi Tự Kiểm Nhanh", "Kiểm tra phản xạ chống Data Leakage của bạn", color=CYAN, hold=4.0)
        step_cards(self, "Tình huống thực tế", [
            ("Câu hỏi", "Bạn cần cân bằng lớp bằng SMOTE (tạo mẫu giả cho lớp thiểu số).\nNên chạy SMOTE TRƯỚC hay SAU khi chia K-Fold Cross-Validation?", GOLD),
            ("Đáp án chuẩn xác", "PHẢI chạy SMOTE BÊN TRONG từng fold huấn luyện (SAU khi chia)!\nNếu SMOTE trước, bản sao của mẫu Test sẽ lọt vào Train → ảo giác 99%!", MINT),
        ], y_start=1.4, dy=2.65, step_hold=9.5)
        self.wait(4.0)
