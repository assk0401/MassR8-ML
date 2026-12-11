from manim import *
import numpy as np


class SimulationData(Scene):
    def construct(self):
        self.camera.background_color = "#FFFFFF"

        title = Text(
            "The data: Evolution of 44 DM clusters",
            font_size=40,
            color="#172033",
        ).to_edge(UP, buff=0.25)

        subtitle = Text(
            "Each have from 10 to 100 infalling satellites",
            font_size=18,
            color="#526074",
        ).next_to(title, DOWN, buff=0.10)

        self.add(title, subtitle)

        rng = np.random.default_rng(44)

        # Zona amplia debajo del título y el subtítulo
        x_min, x_max = -6.5, 6.5
        y_min, y_max = -3.4, 2.25
        min_separation = 0.78

        # Generar 44 centros con posiciones aleatorias y evitar amontonamientos fuertes
        centers = []
        attempts = 0

        while len(centers) < 44 and attempts < 20000:
            attempts += 1
            candidate = np.array([
                rng.uniform(x_min, x_max),
                rng.uniform(y_min, y_max),
                0,
            ])

            if all(np.linalg.norm(candidate[:2] - c[:2]) >= min_separation
                   for c in centers):
                centers.append(candidate)

        # Si no cupieran todos con la separación elegida, permitir ubicaciones más próximas
        while len(centers) < 44:
            centers.append(np.array([
                rng.uniform(x_min, x_max),
                rng.uniform(y_min, y_max),
                0,
            ]))

        cluster_centers = VGroup()
        orbiting_satellites = []

        palette = [
            "#2563EB",  # azul
            "#0F766E",  # teal
            "#7C3AED",  # púrpura
            "#B45309",  # ámbar oscuro
            "#15803D",  # verde
        ]


        for center in centers:
            color = rng.choice(palette)
            satellite_count = int(rng.integers(10, 101))
            cluster_size = rng.uniform(0.16, 0.32)

            # Centro brillante del cúmulo
            core = VGroup(
                Dot(center, radius=cluster_size * 1.7, color=color).set_opacity(0.12),
                Dot(center, radius=cluster_size, color=color).set_opacity(0.28),
                Dot(center, radius=cluster_size * 0.38, color="#172033"),
            )

            cluster_centers.add(core)

            # Satélites distribuidos en órbitas circulares de distintos radios
            satellites = VGroup()
            for _ in range(satellite_count):
                angle = rng.uniform(0, TAU)
                orbit_radius = rng.uniform(0.16, 0.48)

                pos = center + np.array([
                    orbit_radius * np.cos(angle),
                    orbit_radius * np.sin(angle),
                    0,
                ])

                dot_radius = rng.uniform(0.010, 0.022)
                satellites.add(
                    Dot(pos, radius=dot_radius, color=color).set_opacity(
                        rng.uniform(0.45, 0.9)
                    )
                )

            orbiting_satellites.append((satellites, center))

        self.add(cluster_centers, *[group for group, _ in orbiting_satellites])

        # Todos los grupos de satélites orbitan sus propios centros.
        # Los sentidos y velocidades varían para dar un movimiento menos uniforme.
        orbit_animations = []
        for satellites, center in orbiting_satellites:
            direction = rng.choice([-1, 1])
            turns = rng.uniform(0.45, 1.0)
            orbit_animations.append(
                Rotate(
                    satellites,
                    angle=direction * TAU * turns,
                    about_point=center,
                    rate_func=linear,
                )
            )

        self.play(*orbit_animations, run_time=12)
        self.wait(1)
