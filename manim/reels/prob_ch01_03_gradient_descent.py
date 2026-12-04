"""Reel 01-03 (>= 3 phút): Đường mức, Gradient, Hessian và Hạ độ dốc."""
import math
import numpy as np
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)
from long_reel_kit import act_banner, step_cards, clear_except

def f_val(x, y): return x*x + 3.0*y*y
def grad(x, y): return (2.0*x, 6.0*y)

def make_traj(eta, steps=12):
    tr = [(2.4, 1.35)]
    for _ in range(steps):
        x, y = tr[-1]
        gx, gy = grad(x, y)
        tr.append((x - eta * gx, y - eta * gy))
    return tr

TRAJ_OK = make_traj(0.22, 12)
TRAJ_BIG = make_traj(0.32, 8)   # zig-zag oscillation!
assert f_val(*TRAJ_OK[-1]) < 0.05

class GradientHessianGD(Scene):
    def construct(self):
        stars = make_starfield(85, seed=103)
        self.add(stars)
        badge = view_caption("CHƯƠNG 1 · BÀI 03 · GIẢI TÍCH ĐA BIẾN", color=GOLD, size=23, y=6.75)
        title = gradient_serif("Gradient, Hessian\n& Thuật Toán Hạ Độ Dốc", size=46, colors=(CYAN, LAVENDER, PINK), y=5.45)
        keep = [stars, badge, title]
        self.play(FadeIn(badge), FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.wait(3.5)

        # ACT 1: Intuition of Level Curves & Gradient (~28s)
        act_banner(self, 1, "Bản Đồ Địa Hình Hàm 2 Biến", "Đọc thung lũng f(x, y) = x² + 3y² qua các đường đồng mức", color=GOLD, hold=5.0)
        step_cards(self, "Ba công cụ cốt lõi của Giải tích đa biến", [
            ("1. Vector Gradient ∇f = (∂f/∂x, ∂f/∂y)", "Luôn VUÔNG GÓC với đường mức và chỉ hướng TĂNG nhanh nhất.\nDo đó đi theo −∇f là hướng xuống dốc nhanh nhất!", CYAN),
            ("2. Ma trận Hessian H (đạo hàm bậc 2)", "Đo độ cong theo mọi hướng. Với f(x,y) = x² + 3y²:\nH = diag(2, 6) xác định dương → thung lũng lồi duy nhất!", GOLD),
            ("3. Tỉ số điều kiện κ = λ_max / λ_min = 3", "Đường mức hình elip dẹt (hướng y dốc gấp 3 lần hướng x)\n→ quyết định tốc độ hội tụ của bước học η!", PINK),
        ], y_start=2.1, dy=2.25, step_hold=6.2)
        clear_except(self, keep)

        # ACT 2: Live Gradient Descent Convergence (eta = 0.22) (~46s)
        act_banner(self, 2, "Hạ Độ Dốc Mượt Mà (η = 0.22)", "Theo dõi từng bước xₖ₊₁ = xₖ − η·∇f(xₖ) về đáy (0, 0)", color=CYAN, hold=4.5)

        stage = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("top", "right"))
        sc, cy = 0.92, 0.35
        def to_s(x, y): return np.array([x * sc, cy + y * sc, 0.0])

        contours = VGroup()
        for c, op in [(0.4, 0.55), (1.2, 0.48), (2.5, 0.42), (4.5, 0.36), (7.5, 0.30), (11.5, 0.24)]:
            a, b = math.sqrt(c), math.sqrt(c / 3.0)
            ts = np.linspace(0, 2 * math.pi, 80)
            contours.add(VMobject(color=TEAL, stroke_width=2.0, stroke_opacity=op).set_points_smoothly([to_s(a*math.cos(t), b*math.sin(t)) for t in ts]))
        min_dot = Dot(to_s(0, 0), radius=0.08, color=MINT)
        self.play(FadeIn(stage), Create(contours), FadeIn(min_dot), run_time=1.1)

        step_trk = ValueTracker(0.0)
        def interp(tr, s):
            idx = min(len(tr) - 2, int(math.floor(s)))
            fr = s - idx
            return tr[idx][0] + fr*(tr[idx+1][0]-tr[idx][0]), tr[idx][1] + fr*(tr[idx+1][1]-tr[idx][1])

        def get_gd():
            s = step_trk.get_value()
            xc, yc = interp(TRAJ_OK, s)
            k_full = int(math.floor(s))
            g = VGroup()
            p_pts = [to_s(*TRAJ_OK[i]) for i in range(k_full + 1)] + [to_s(xc, yc)]
            if len(p_pts) >= 2:
                g.add(VMobject(color=GOLD, stroke_width=3.5).set_points_as_corners(p_pts))
            gx, gy = grad(xc, yc)
            gn = math.hypot(gx, gy)
            if gn > 0.12:
                p0 = to_s(xc, yc)
                p1 = p0 + np.array([-gx/gn, -gy/gn, 0]) * min(1.05, 0.22 * gn)
                g.add(Arrow(p0, p1, buff=0, color=PINK, stroke_width=4.5, max_tip_length_to_length_ratio=0.35))
            g.add(Dot(to_s(xc, yc), radius=0.16, color=CYAN).set_opacity(0.35), Dot(to_s(xc, yc), radius=0.085, color=WHITE))
            return g

        def get_loss():
            s = step_trk.get_value()
            xc, yc = interp(TRAJ_OK, s)
            fv = f_val(xc, yc)
            t = Text(f"Bước k = {int(round(s)):2d}  |  (x, y) = ({xc:.2f}, {yc:.2f})  |  f = {fv:.2f}", font=SANS, font_size=24, color=GOLD)
            if t.width > 7.9: t.scale_to_fit_width(7.9)
            t.move_to([0, -3.1, 0])
            bg = RoundedRectangle(width=6.6, height=0.38, corner_radius=0.12, color=TEAL, fill_color="#071f24", fill_opacity=0.9, stroke_width=1.5).move_to([0, -3.85, 0])
            ratio = max(0.02, min(1.0, fv / f_val(*TRAJ_OK[0])))
            bar = RoundedRectangle(width=max(0.16, 6.4*ratio), height=0.24, corner_radius=0.08, fill_color=MINT if fv < 0.5 else PINK, fill_opacity=0.92, stroke_width=0)
            bar.move_to(bg.get_center()).align_to(bg, LEFT).shift(RIGHT * 0.1)
            return VGroup(t, bg, bar)

        gd_v = always_redraw(get_gd)
        loss_v = always_redraw(get_loss)
        self.add(gd_v, loss_v)
        self.play(step_trk.animate.set_value(3.0), run_time=5.5, rate_func=linear)
        self.wait(4.0)
        self.play(step_trk.animate.set_value(8.0), run_time=6.5, rate_func=linear)
        self.wait(4.0)
        self.play(step_trk.animate.set_value(12.0), run_time=5.0, rate_func=linear)
        self.wait(4.5)
        clear_except(self, keep)

        # ACT 3: Worked Hand Calculation of Step 1 (~36s)
        act_banner(self, 3, "Tự Tay Tính Bước Đầu Tiên", "Kiểm chứng từng con số tại x₀ = (2.40, 1.35) với η = 0.22", color=LAVENDER, hold=4.5)
        step_cards(self, "Tính tay 1 bước Hạ độ dốc", [
            ("Bước 1 · Tính Gradient tại (2.40, 1.35)", "∂f/∂x = 2x = 4.80   |   ∂f/∂y = 6y = 8.10\n∇f(x₀) = (4.80, 8.10)  ·  f(x₀) = 2.4² + 3(1.35)² = 11.23", CYAN),
            ("Bước 2 · Cập nhật tọa độ với η = 0.22", "x₁ = 2.40 − 0.22(4.80) = 1.34\ny₁ = 1.35 − 0.22(8.10) = −0.43  (vượt qua trục x!)", GOLD),
            ("Bước 3 · Kiểm tra hàm mất mát giảm mạnh", "f(x₁) = 1.34² + 3(−0.43)² = 2.35  (giảm tới 79% chỉ sau 1 bước!)\nNhờ H = diag(2, 6) ≻ 0 và η < 2/λ_max = 1/3.", MINT),
        ], y_start=2.1, dy=2.25, step_hold=8.0)
        clear_except(self, keep)

        # ACT 4: Pitfall — Learning Rate Too Large (Zig-zag Oscillation!) (~42s)
        act_banner(self, 4, "Cạm Bẫy: Bước Học Quá Lớn (η = 0.32)", "Gần ngưỡng mất ổn định 2/λ_max = 0.333 → dao động zig-zag dữ dội!", color=CORAL, hold=4.5)

        stage2 = make_projection_stage(size=5.4, center_y=0.35, grid_n=6, active_edges=("top", "right"))
        self.play(FadeIn(stage2), Create(contours.copy()), FadeIn(Dot(to_s(0, 0), radius=0.08, color=MINT)), run_time=0.9)

        s2_trk = ValueTracker(0.0)
        def get_zz():
            s = s2_trk.get_value()
            xc, yc = interp(TRAJ_BIG, s)
            kf = int(math.floor(s))
            pts = [to_s(*TRAJ_BIG[i]) for i in range(kf + 1)] + [to_s(xc, yc)]
            g = VGroup()
            if len(pts) >= 2:
                g.add(VMobject(color=CORAL, stroke_width=3.8).set_points_as_corners(pts))
            g.add(Dot(to_s(xc, yc), radius=0.10, color=WHITE))
            t = Text(f"η = 0.32  |  Bước k = {int(round(s))}  |  y dao động: {yc:+.2f}!", font=SANS, font_size=24, color=CORAL).move_to([0, -3.25, 0])
            g.add(t)
            return g

        zz = always_redraw(get_zz)
        self.add(zz)
        self.play(s2_trk.animate.set_value(8.0), run_time=9.5, rate_func=linear)
        warn = view_caption("Nếu η > 2/λ_max = 0.333: thuật toán PHÂN KỲ nổ tung!", color=CORAL, size=24, y=-4.35)
        self.play(FadeIn(warn), run_time=0.6)
        self.wait(5.5)
        clear_except(self, keep)

        # ACT 5: Closing Synthesis (~26s)
        act_banner(self, 5, "Tổng Kết Giải Tích Đa Biến", "Gradient chỉ hướng · Hessian cho biết độ cong & giới hạn bước học", color=MINT, hold=4.0)
        step_cards(self, "Quy tắc vàng trong Tối ưu & ML", [
            ("Gradient ∇f = 0 là điểm dừng", "Muốn biết là cực tiểu, cực đại hay yên ngựa → xét dấu trị riêng Hessian!", CYAN),
            ("Phương pháp Newton x − H⁻¹∇f", "Dùng nghịch đảo Hessian để sửa elip dẹt thành hình tròn → hội tụ bậc 2!", GOLD),
        ], y_start=1.4, dy=2.55, step_hold=7.5)
        self.wait(3.0)
