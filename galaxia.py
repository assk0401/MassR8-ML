from manim import *
import numpy as np


class GalaxyCluster(Scene):
    def make_galaxy(self, center, scale=1.0, color=BLUE_A, seed=0):
        """Spiral galaxy used for the infalling satellite."""
        points = VGroup()

        for arm in range(3):
            angle0 = TAU * arm / 3
            for r in np.linspace(0.05, 0.50, 28):
                angle = angle0 + 5.0 * r
                pos = center + scale * np.array([
                    r * np.cos(angle),
                    0.58 * r * np.sin(angle),
                    0,
                ])
                points.add(
                    Dot(pos, radius=0.014 * scale, color=color)
                )

        glow = VGroup(
            Dot(center, radius=0.13 * scale, color=color).set_opacity(0.08),
            Dot(center, radius=0.085 * scale, color=color).set_opacity(0.16),
            Dot(center, radius=0.045 * scale, color=WHITE).set_opacity(0.85),
        )

        return VGroup(points, glow)


    def construct(self):
        self.camera.background_color = "#050713"

        title = Text(
            "A Satellite Galaxy Falling into a Galaxy Cluster",
            font_size=27,
            color=WHITE,
        ).to_edge(UP)
        self.add(title)

                # Small, static glowing points representing cluster galaxies
        rng = np.random.default_rng(12)
        cluster_galaxies = VGroup()

        for _ in range(18):
            angle = rng.uniform(0, TAU)
            radius = rng.uniform(0.8, 3.15)
            pos = np.array([
                radius * np.cos(angle),
                0.62 * radius * np.sin(angle),
                0,
            ])

            color = rng.choice([BLUE_B, PURPLE_B, TEAL_B, GOLD_B])
            size = rng.uniform(0.025, 0.045)

            glow_point = VGroup(
                Dot(pos, radius=size * 3.2, color=color).set_opacity(0.08),
                Dot(pos, radius=size * 2.0, color=color).set_opacity(0.18),
                Dot(pos, radius=size, color=color).set_opacity(0.9),
            )
            cluster_galaxies.add(glow_point)


        # Región R200, indicada con una circunferencia punteada
        r200_radius = 2.35
        r200 = DashedVMobject(
            Circle(radius=r200_radius, color=WHITE, stroke_width=2),
            num_dashes=64,
        ).set_opacity(0.72)

        r200_label = MathTex("R_{200}", color=WHITE, font_size=30)
        r200_label.next_to(r200, RIGHT, buff=0.08).shift(UP * 0.15)

        # Centro luminoso del cúmulo
        cluster_core = VGroup(
            Circle(
                radius=0.44,
                color=YELLOW,
                fill_color=YELLOW,
                fill_opacity=0.10,
                stroke_opacity=0.35,
            ),
            Dot(ORIGIN, radius=0.13, color=YELLOW).set_opacity(0.12),
            Dot(ORIGIN, radius=0.075, color=YELLOW).set_opacity(0.28),
            Dot(ORIGIN, radius=0.035, color=WHITE),
        )

        self.add(cluster_galaxies, r200, r200_label, cluster_core)

                # Trayectoria: comienza lejos, se acerca durante una vuelta,
        # se aleja un poco y vuelve a caer hacia el centro.
        theta_start = 0.0
        theta_end = 4.3 * PI

        # (ángulo, radio). La vuelta cercana termina en 2*pi;
        # después hay una breve salida y una segunda caída.
        radial_keys = [
            (0.0,       5.0),
            (2.0 * PI,  0.95),
            (2.7 * PI,  1.55),
            (4.3 * PI,  0.34),
        ]

        def smoothstep(u):
            return u * u * (3 - 2 * u)

        def radius_at(theta):
            for i in range(len(radial_keys) - 1):
                a0, r0 = radial_keys[i]
                a1, r1 = radial_keys[i + 1]

                if theta <= a1:
                    u = np.clip((theta - a0) / (a1 - a0), 0, 1)
                    u = smoothstep(u)
                    return r0 + (r1 - r0) * u

            return radial_keys[-1][1]

        def orbit_point(theta):
            radius = radius_at(theta)
            return np.array([
                radius * np.cos(theta),
                0.72 * radius * np.sin(theta),
                0,
            ])

        # Crear la trayectoria con muchos puntos para que se vea suave
        theta_values = np.linspace(theta_start, theta_end, 600)
        orbit_points = [orbit_point(t) for t in theta_values]

        # Detectar el primer cruce hacia dentro de R200
        r200_radius = 2.35
        crossing_index = next(
            i for i in range(1, len(theta_values))
            if radius_at(theta_values[i - 1]) > r200_radius
            and radius_at(theta_values[i]) <= r200_radius
        )

        path_before = VMobject().set_points_as_corners(
            orbit_points[:crossing_index + 1]
        )
        path_after = VMobject().set_points_as_corners(
            orbit_points[crossing_index:]
        )


        # Galaxia satélite y su etiqueta
        satellite = self.make_galaxy(
            orbit_point(theta_start),
            scale=1.0,
            color=BLUE_A,
            seed=100,
        )
        satellite_label = Text(
            "Infalling satellite",
            font_size=18,
            color=BLUE_A,
        ).next_to(satellite, UP, buff=0.12)

        self.add(satellite, satellite_label)

                # Timeline from 0 to 8 Gyr
        timeline = Line(
            LEFT * 4.5 + DOWN * 3.25,
            RIGHT * 4.5 + DOWN * 3.25,
            color=GRAY_B,
            stroke_width=3,
        )
        timeline_label = Text("Time", font_size=18, color=WHITE)
        timeline_label.next_to(timeline, UP, buff=0.12)

        tick_labels = VGroup()
        for value, proportion in [(0, 0), (2, 0.25), (4, 0.5),
                                  (6, 0.75), (8, 1)]:
            point = timeline.point_from_proportion(proportion)
            tick = Line(
                point + DOWN * 0.08,
                point + UP * 0.08,
                color=GRAY_B,
                stroke_width=2,
            )
            label = Text(str(value), font_size=14, color=GRAY_A)
            label.next_to(tick, DOWN, buff=0.05)
            tick_labels.add(tick, label)

        gyr_label = Text("Gyr", font_size=14, color=GRAY_A)
        gyr_label.next_to(timeline, RIGHT, buff=0.12)

        time_dot = Dot(timeline.get_start(), radius=0.07, color=YELLOW)
        self.add(timeline, timeline_label, tick_labels, gyr_label, time_dot)


        # La galaxia rota mientras avanza. La primera animación termina al cruzar R200.
        # El punto de tiempo avanza de 0 a aproximadamente 2.5 Gyr.
        self.play(
            MoveAlongPath(satellite, path_before, rate_func=linear),
            FadeOut(satellite_label),
            time_dot.animate.move_to(timeline.point_from_proportion(0.5)),
            run_time=5,
        )


        # Pausa de 1 Gyr justo después del cruce de R200
                # Visual tidal stripping as the satellite crosses R200
        star_points = satellite[0]
        satellite_center = satellite.get_center()
        rng_stripping = np.random.default_rng(21)

        stripping_animations = []
        for star in star_points:
            offset = star.get_center() - satellite_center
            distance = np.linalg.norm(offset[:2])

            if distance > 1e-6:
                direction = offset / distance
            else:
                direction = np.array([1.0, 0.0, 0.0])

            # Añade una pequeña dispersión para que las estrellas no formen
            # un patrón perfectamente radial.
            jitter = np.array([
                rng_stripping.uniform(-0.35, 0.35),
                rng_stripping.uniform(-0.35, 0.35),
                0,
            ])
            displacement = 0.55 * direction + jitter

            stripping_animations.append(
                star.animate
                .shift(displacement)
                .set_opacity(0.12)
            )

        self.play(
            LaggedStart(*stripping_animations, lag_ratio=0.015),
            run_time=2,
        )

        # Continúa hacia el centro; el marcador completa la línea temporal hasta 5 Gyr
        self.play(
            MoveAlongPath(satellite, path_after, rate_func=linear),
            time_dot.animate.move_to(timeline.get_end()),
            run_time=5,
        )


        self.wait(1)
