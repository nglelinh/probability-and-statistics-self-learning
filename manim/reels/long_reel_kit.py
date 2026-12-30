"""Helpers for rich 5-Act >=3-minute Manim reels (1080x1920, deep space neon)."""
from manim import *
from topo_studio import (
    make_starfield, gradient_serif, view_caption, make_projection_stage,
    CYAN, TEAL, LAVENDER, PINK, GOLD, CORAL, MINT, SKY, SERIF, SANS
)

def act_banner(scene, act_num, act_title, subtitle, color=GOLD, hold=4.5):
    """Clean Act transition card (~6.5s) giving viewers a clear chapter breath."""
    card = RoundedRectangle(
        width=7.8, height=4.4, corner_radius=0.30,
        color=color, fill_color="#0a131c", fill_opacity=0.95, stroke_width=2.8
    ).move_to([0, 0.2, 0])
    eyebrow = Text(f"PHẦN {act_num}", font=SANS, font_size=26, color=color).move_to([0, 1.55, 0])
    div = Line([-2.2, 1.05, 0], [2.2, 1.05, 0], color=color, stroke_width=2.0, stroke_opacity=0.6)
    main_t = Text(act_title, font=SERIF, font_size=38, color=WHITE, line_spacing=1.2)
    if main_t.width > 7.0:
        main_t.scale_to_fit_width(7.0)
    main_t.move_to([0, 0.05, 0])
    sub_t = Text(subtitle, font=SANS, font_size=23, color=TEAL, line_spacing=1.25)
    if sub_t.width > 7.0:
        sub_t.scale_to_fit_width(7.0)
    sub_t.move_to([0, -1.25, 0])
    grp = VGroup(card, eyebrow, div, main_t, sub_t)
    scene.play(FadeIn(card, scale=0.95), FadeIn(eyebrow), Create(div), run_time=0.8)
    scene.play(FadeIn(main_t, shift=UP * 0.15), FadeIn(sub_t), run_time=0.8)
    scene.wait(hold)
    scene.play(FadeOut(grp), run_time=0.6)

def step_cards(scene, title_text, steps, y_start=2.35, dy=1.65, step_hold=5.5, color=CYAN):
    """Reveal a vertical stack of worked-example step cards unhurriedly."""
    hdr = view_caption(title_text, color=GOLD, size=27, y=3.65)
    scene.play(FadeIn(hdr), run_time=0.7)
    all_mobs = VGroup(hdr)
    for idx, (head, body, col) in enumerate(steps):
        y = y_start - idx * dy
        box = RoundedRectangle(
            width=7.9, height=dy - 0.25, corner_radius=0.22,
            color=col, fill_color="#0a161f", fill_opacity=0.94, stroke_width=2.2
        ).move_to([0, y, 0])
        th = Text(head, font=SANS, font_size=23, color=col)
        if th.width > 7.3:
            th.scale_to_fit_width(7.3)
        th.move_to([0, y + (dy - 0.25) * 0.24, 0])
        tb = Text(body, font=SANS, font_size=21, color=WHITE, line_spacing=1.25)
        if tb.width > 7.3:
            tb.scale_to_fit_width(7.3)
        tb.move_to([0, y - (dy - 0.25) * 0.17, 0])
        card = VGroup(box, th, tb)
        scene.play(FadeIn(card, shift=UP * 0.18), run_time=0.9)
        scene.wait(step_hold)
        all_mobs.add(card)
    return all_mobs

def clear_except(scene, keep, rt=0.6):
    mobs = [m for m in scene.mobjects if m not in keep]
    if mobs:
        scene.play(*[FadeOut(m) for m in mobs], run_time=rt)
