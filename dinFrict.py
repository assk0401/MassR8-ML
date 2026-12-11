from manim import *
import numpy as np


class DynamicalFriction(Scene):
    def construct(self):
        self.camera.background_color = WHITE

        # ---------------- Paleta para fondo blanco ----------------
        C_TEXT   = "#1a1a1a"   # título
        C_SUB    = "#555555"   # textos secundarios y R200
        C_HALO   = "#f2b632"   # halo del núcleo del cúmulo
        C_CORE   = "#c25e00"   # núcleo del cúmulo
        C_PART   = "#5c8fc7"   # partículas del cúmulo
        C_ORBIT  = "#7aa6d6"   # trayectoria de referencia
        C_SAT    = "#1565c0"   # satélite (azul intenso)
        C_SAT_CORE = "#0d2f6b" # núcleo del satélite
        C_WAKE   = "#c62828"   # estela de densidad

        # Cúmulo: límite y centro
        r200 = 3.25
        boundary = DashedVMobject(
            Circle(radius=r200),
            num_dashes=64,
            dashed_ratio=0.5,
        ).set_stroke(C_SUB, width=2.5, opacity=0.9)

        core_halo = Dot(ORIGIN, radius=0.33, color=C_HALO).set_opacity(0.35)
        core = Dot(ORIGIN, radius=0.12, color=C_CORE)

        # Partículas ligeras del cúmulo, distribuidas dentro de R200
        np.random.seed(8)
        background = VGroup()
        for _ in range(90):
            radius = r200 * np.sqrt(np.random.random())
            angle = TAU * np.random.random()
            point = radius * np.array([np.cos(angle), np.sin(angle), 0])
            dot = Dot(point, radius=0.03, color=C_PART)
            dot.set_opacity(np.random.uniform(0.35, 0.8))
            background.add(dot)

        # Órbita esquemática: el radio disminuye con el tiempo.
        # u va de 0 a 1 durante la animación.
        def orbit_point(u):
            r_start = 4.05
            r_min = 0.6
            u_entry = 0.18  # momento aproximado en que cruza R200

            if u < u_entry:
                q = u / u_entry
                radius = r_start + (r200 - r_start) * q
            else:
                s = (u - u_entry) / (1 - u_entry)
                k = 13.0
                log_progress = np.log1p(k * s) / np.log1p(k)
                radius = r200 - (r200 - r_min) * log_progress

            angle = (
                PI
                + TAU * 1.45 * u
                + 0.16 * np.sin(TAU * 2.3 * u)
                + 0.07 * np.sin(TAU * 4.1 * u)
            )

            return radius * np.array([np.cos(angle), np.sin(angle), 0])

        progress = ValueTracker(0)

        # Trayectoria orbital de referencia
        orbit_path = ParametricFunction(
            lambda u: orbit_point(u),
            t_range=[0, 1],
            color=C_ORBIT,
            stroke_width=2.5,
            stroke_opacity=0.7,
        )

        # Galaxia satélite: halo, núcleo y brazos esquemáticos
        satellite_halo = Dot(radius=0.38, color=C_SAT).set_opacity(0.2)
        satellite_core = Dot(radius=0.13, color=C_SAT_CORE)

        arm_1 = VMobject(color=C_SAT, stroke_width=3)
        arm_1.set_points_smoothly([
            np.array([0.10, 0.02, 0]),
            np.array([0.28, 0.16, 0]),
            np.array([0.40, 0.02, 0]),
        ])

        arm_2 = VMobject(color=C_SAT, stroke_width=3)
        arm_2.set_points_smoothly([
            np.array([-0.10, -0.02, 0]),
            np.array([-0.28, -0.16, 0]),
            np.array([-0.40, -0.02, 0]),
        ])

        satellite = VGroup(satellite_halo, arm_1, arm_2, satellite_core)
        satellite.add_updater(
            lambda mob: mob.move_to(orbit_point(progress.get_value()))
        )

        # Puntos rojos: estela de densidad detrás del satélite
        wake_dots = VGroup()
        wake_lags = np.linspace(0.025, 0.24, 24)

        for lag in wake_lags:
            dot = Dot(radius=0.05, color=C_WAKE)

            def update_wake(mob, lag=lag):
                u = progress.get_value()
                past_u = max(0, u - lag)
                mob.move_to(orbit_point(past_u))
                opacity = min(0.85, max(0, (u - lag) * 5))
                mob.set_opacity(opacity)

            dot.add_updater(update_wake)
            wake_dots.add(dot)

        title = Text("Dynamical friction", font_size=34, color=C_TEXT)
        title.to_corner(UL, buff=0.4)



        r200_label = Text("R200", font_size=20, color=C_SUB)
        r200_label.move_to(np.array([2.35, 2.55, 0]))

        satellite_label = Text("Satellite galaxy", font_size=20, color=C_SAT)
        satellite_label.to_edge(DOWN).shift(LEFT * 2.5)

        wake_label = Text("Density wake slows the velocity", font_size=20, color=C_WAKE)
        wake_label.to_edge(DOWN).shift(RIGHT * 2.5)

        explanation = Text(
            "The wake pulls against the satellite's motion",
            font_size=21,
            color=C_SUB,
        ).next_to(title, DOWN, buff=0.18, aligned_edge=LEFT)

        self.add(
            title,
            explanation,
            boundary,
            background,
            orbit_path,
            core_halo,
            core,
            r200_label,
            wake_dots,
            satellite,
            satellite_label,
            wake_label,
        )

        self.play(
            progress.animate.set_value(1),
            run_time=12,
            rate_func=linear,
        )
        self.wait(2)