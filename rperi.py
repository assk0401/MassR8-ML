from manim import *
import numpy as np


class PericenterComparison(Scene):
    def construct(self):
        np.random.seed(12)
        self.camera.background_color = WHITE

        # ---------------- Paleta para fondo blanco ----------------
        C_TEXT   = "#1a1a1a"   # título y textos
        C_R200   = "#555555"   # límite R200
        C_STAR   = "#d98e04"   # galaxias del cúmulo (ámbar oscuro)
        C_HALO   = "#f2b632"
        C_CORE   = "#c25e00"   # centro del cúmulo
        C_LOW    = "#1565c0"   # órbita low rperi (azul intenso)
        C_HIGH   = "#d84315"   # órbita high rperi (naranja-rojo intenso)

        center = ORIGIN
        r200 = 2.5

        # Límite R200
        boundary = DashedVMobject(
            Circle(radius=r200).move_to(center),
            num_dashes=48,
            dashed_ratio=0.5,
        ).set_stroke(color=C_R200, width=2.5, opacity=0.9)

        # Puntos aleatorios dentro del cúmulo
        cluster_points = VGroup()
        for _ in range(70):
            radius = r200 * np.sqrt(np.random.random())
            angle = TAU * np.random.random()
            position = center + radius * np.array(
                [np.cos(angle), np.sin(angle), 0]
            )

            dot = Dot(position, radius=0.04, color=C_STAR)
            halo = Dot(position, radius=0.085, color=C_HALO)
            halo.set_opacity(0.25)
            cluster_points.add(halo, dot)

        # Centro del cúmulo
        core_halo = Dot(center, radius=0.28, color=C_HALO).set_opacity(0.35)
        core = Dot(center, radius=0.11, color=C_CORE)

        # ---------------- Órbitas (potencial suavizado) ----------------
        GM = 0.15
        SOFT = 0.25
        V0 = 1.2

        def integrate_orbit(b, x0=-6.0, x_end=5.8, dt=0.01, max_steps=5000):
            pos = np.array([x0, b], dtype=float)
            vel = np.array([V0, 0.0])
            pts = [np.array([pos[0], pos[1], 0.0])]
            for _ in range(max_steps):
                r2 = pos @ pos + SOFT**2
                acc = -GM * pos / r2**1.5
                vel = vel + acc * dt
                pos = pos + vel * dt
                pts.append(np.array([pos[0], pos[1], 0.0]))
                if pos[0] >= x_end:
                    break
            return np.array(pts)

        low_pts = integrate_orbit(b=0.6)
        high_pts = integrate_orbit(b=-1.6)

        def path_from(points, color):
            path = VMobject()
            path.set_points_smoothly(points[::5])
            return path.set_stroke(color, width=4.5)

        low_orbit = path_from(low_pts, C_LOW)
        high_orbit = path_from(high_pts, C_HIGH)

        def add_direction_arrow(points, color, frac=0.62):
            i = int(frac * (len(points) - 1))
            return Arrow(
                points[i],
                points[i + 6],
                buff=0,
                color=color,
                stroke_width=3,
                max_tip_length_to_length_ratio=0.5,
            )

        low_arrow = add_direction_arrow(low_pts, C_LOW)
        high_arrow = add_direction_arrow(high_pts, C_HIGH)

        # ---------------- Textos ----------------
        title = Text(
            "Low and high pericenter passages",
            font_size=32,
            color=C_TEXT,
        ).to_edge(UP)

        r200_label = Text("R200", font_size=24, color=C_R200)
        r200_label.move_to(center + np.array([2.1, 2.1, 0]))

        low_label = Text("Low rperi", font_size=22, color=C_LOW)
        low_label.move_to(np.array([-4.8, 1.2, 0]))

        high_label = Text("High rperi", font_size=22, color=C_HIGH)
        high_label.move_to(np.array([-4.8, -2.2, 0]))

        self.add(
            title,
            boundary,
            cluster_points,
            core_halo,
            core,
            low_orbit,
            high_orbit,
            low_arrow,
            high_arrow,
            r200_label,
            low_label,
            high_label,
        )