from manim import *
import numpy as np
import os
if os.environ.get("PREVIEW"):
    config.pixel_width = 600
    config.pixel_height = 200
    config.frame_rate = 15
else:
    config.pixel_width = 2400
    config.pixel_height = 800
# --- Formato panorámico 3:1 ---
config.frame_height = 8
config.frame_width = 24
tex_template = TexTemplate()
tex_template.add_to_preamble(r"\usepackage{xcolor}")
config.tex_template = tex_template

R200 = 2.2
S = 1.1  # escala del cúmulo en pantalla (menor = R200 más pequeño)
TARGET = "#EA580C"

def make_cluster(seed=8):

    boundary = DashedVMobject(
        Circle(radius=R200), num_dashes=64, dashed_ratio=0.5
    ).set_stroke("#64748B", width=2, opacity=0.8)

    core_halo = Dot(ORIGIN, radius=0.33, color="#B45309").set_opacity(0.18)
    core = Dot(ORIGIN, radius=0.12, color="#B45309")

    rng = np.random.default_rng(seed)
    background = VGroup()
    for _ in range(90):
        r = R200 * np.sqrt(rng.random())
        a = TAU * rng.random()
        dot = Dot(
            r * np.array([np.cos(a), np.sin(a), 0]),
            radius=0.025,
            color="#2563EB",
        )
        dot.set_opacity(rng.uniform(0.35, 0.75))
        background.add(dot)

    r200_label = Text("R200", font_size=20, color="#334155")
    r200_label.move_to(np.array([1.85, 2.05, 0]))
    return VGroup(boundary, background, core_halo, core, r200_label)


def make_satellite(s):
    s = max(s, 0.04)
    halo = Dot(radius=0.38, color="#2563EB").set_opacity(0.16)
    core = Dot(radius=0.13, color="#1E3A8A")

    arm_1 = VMobject(color="#2563EB", stroke_width=2.5)
    arm_1.set_points_smoothly([np.array([0.10, 0.02, 0]),
                               np.array([0.28, 0.16, 0]),
                               np.array([0.40, 0.02, 0])])
    arm_2 = VMobject(color="#2563EB", stroke_width=2.5)
    arm_2.set_points_smoothly([np.array([-0.10, -0.02, 0]),
                               np.array([-0.28, -0.16, 0]),
                               np.array([-0.40, -0.02, 0])])
    return VGroup(halo, arm_1, arm_2, core).scale(s)


def make_orbit(r_a, r_b, ang0, sweep, ease=1.0, wiggle=0.04):
    def orbit(u):
        q = u ** ease
        r = r_a + (r_b - r_a) * q
        ang = ang0 + sweep * u + wiggle * np.sin(TAU * 1.2 * u)
        return r * np.array([np.cos(ang), np.sin(ang), 0])
    return orbit


class Triptych(Scene):
    def construct(self):
        # Fondo
        self.camera.background_color = "#FFFFFF"

        # Título general
        global_title = Text(
            "Three stages in satellite evolution",
            font_size=36,
            weight=BOLD,
            color="#172033",
        ).move_to([0, 3.7, 0])
            
        self.add(global_title)
        trackers = [ValueTracker(0) for _ in range(3)]
        panel_w = config.frame_width / 3
        centers = [-panel_w, 0, panel_w]
        y0 = -0.2

        orbits = [
            make_orbit(4.05, R200, PI + 0.18, 0.10, wiggle=0.0),  # 1: curva suave
            make_orbit(R200, 1.0, PI + 0.28, 1.3),                # 2
            make_orbit(R200 / 2, 0.30, PI + 0.9, 1.7, ease=1.2),  # 3
        ]

        mass_fns = [
            lambda x: 100.0,
            lambda x: 100.0 - 25.0 * x,
            lambda x: 75.0 * (1 - x ** 3),
        ]

        titles = [
            r"\textbf{1 $|$ Infall}",
            r"\textbf{2 $|$ Mass loss ($t_{75\%}$)}\\ \small \textcolor[HTML]{EA580C}{\textbf{(Our target)}}",
            r"\textbf{3 $|$ Destroyed}",
        ]

        def to_screen(i, p):
            return np.array([centers[i], y0, 0]) + S * p
        headers = []
        live = []   # elementos animados de cada panel
        for i in range(3):
            # Antes del bucle

            self.add(global_title)
            cx = centers[i]
            u = trackers[i]
            orbit = orbits[i]
            m_fn = mass_fns[i]

            is_target = (i == 1)
            frame = Rectangle(
                width=panel_w - 0.2,
                height=config.frame_height - 1.0,
                stroke_color=TARGET if is_target else "#94A3B8",
                stroke_width=5 if is_target else 1.5,
                fill_color=TARGET,
                fill_opacity=0.06 if is_target else 0,
            ).move_to([cx, -0.4, 0])

            header = Tex(titles[i], font_size=32, color="#172033").move_to([cx, 2.62, 0])

            headers.append(header)
            cluster = make_cluster().scale(S).move_to([cx, y0, 0])

            path = always_redraw(lambda orbit=orbit, i=i, u=u: ParametricFunction(
                lambda t: to_screen(i, orbit(t)),
                t_range=[0, max(u.get_value(), 1e-3)],
                color="#2563EB", stroke_width=2, stroke_opacity=0.7))

            def sat_updater(orbit=orbit, i=i, m_fn=m_fn, u=u):
                uu = u.get_value()
                sat = make_satellite(m_fn(uu) / 100.0).scale(S)
                sat.move_to(to_screen(i, orbit(uu)))
                if i == 2:
                    sat.set_opacity(max(0.0, 1 - uu ** 3))
                return sat
            satellite = always_redraw(sat_updater)

            stripped = VGroup()
            if i > 0:
                rng = np.random.default_rng(100 + i)
                for k in range(16):
                    uk = 0.06 + 0.88 * k / 16
                    off = rng.normal(0, 0.12, 2)
                    p = orbit(uk) + np.array([off[0], off[1], 0])
                    d = Dot(radius=0.03, color="#1D4ED8")
                    d.move_to(to_screen(i, p))
                    d.add_updater(
                        lambda m, uk=uk, u=u: m.set_opacity(
                            0.7 * np.clip((u.get_value() - uk) * 6, 0, 1)))
                    stripped.add(d)

            mass_label = always_redraw(lambda m_fn=m_fn, cx=cx, u=u: Tex(
            rf"$M_{{\rm sat}} = {m_fn(u.get_value()):.0f}\%$",
            font_size=50, color="#1D4ED8").move_to([cx, -3.4, 0]))

            self.add(frame, header, cluster, path, stripped,
                     satellite, mass_label)
            
        def title_arrow(h_left, h_right):
            return Arrow(
                h_left.get_right() + RIGHT * 0.3,
                h_right.get_left() + LEFT * 0.3,
                buff=0, color="#64748B", stroke_width=4,
                max_tip_length_to_length_ratio=0.15,
            )
        question = Tex(
            r"\textbf{Can we predict the time}\\ \textbf{to lose 25\% of its mass?}",
            font_size=33, color=TARGET,
        )
        question.align_to([centers[1] + 3.7, 0, 0], RIGHT)   # borde derecho del texto, dentro del marco
        question.align_to([0, -2.9, 0], DOWN)                # borde inferior, sobre la etiqueta de masa
        arrow_12 = title_arrow(headers[0], headers[1])
        arrow_23 = title_arrow(headers[1], headers[2])
        # --- Secuencia: 1 -> 2 -> 3 ---
        self.wait(0.5)
        self.play(trackers[0].animate.set_value(1), run_time=4, rate_func=linear)

        self.play(GrowArrow(arrow_12), run_time=0.6)
        self.play(trackers[1].animate.set_value(1), run_time=4, rate_func=linear)
        self.play(FadeIn(question, shift=LEFT * 0.2), run_time=0.8)
        self.wait(0.5)

        self.play(GrowArrow(arrow_23), run_time=0.6)
        self.play(trackers[2].animate.set_value(1), run_time=4, rate_func=linear)

        end = to_screen(2, orbits[2](1.0))
        d = 0.22
        cross = VGroup(
            Line(end + np.array([-d, -d, 0]), end + np.array([d, d, 0])),
            Line(end + np.array([-d, d, 0]), end + np.array([d, -d, 0])),
        ).set_color(RED).set_stroke(width=5)
        lbl = Text("destroyed", font_size=28, color=RED).next_to(cross, DOWN, buff=0.25)
        self.play(Create(cross), FadeIn(lbl), run_time=0.8)
        self.wait(2)


