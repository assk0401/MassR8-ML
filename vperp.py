from manim import *
import numpy as np


class PericenterComparison(Scene):
    def construct(self):
        np.random.seed(12)
        self.camera.background_color = WHITE

        # ---------------- Paleta para fondo blanco ----------------
        C_TEXT   = "#1a1a1a"
        C_R200   = "#555555"
        C_STAR   = "#d98e04"
        C_HALO   = "#f2b632"
        C_CORE   = "#c25e00"
        C_LOW    = "#1565c0"   # v_perp baja
        C_HIGH   = "#d84315"   # v_perp alta
        C_START  = "#333333"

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
            halo = Dot(position, radius=0.085, color=C_HALO).set_opacity(0.25)
            cluster_points.add(halo, dot)

        core_halo = Dot(center, radius=0.28, color=C_HALO).set_opacity(0.35)
        core = Dot(center, radius=0.11, color=C_CORE)

        # ---------------- Física: misma posición y v radial, distinta v_perp ----------------
        GM = 0.25         # intensidad de la atracción
        SOFT = 0.25       # suavizado del potencial
        V_R = 1.0         # velocidad radial inicial (igual para ambas)
        V_T_LOW = 0.08    # velocidad perpendicular baja
        V_T_HIGH = 0.35   # velocidad perpendicular alta

        start = np.array([-5.5, 1.6])
        e_r = -start / np.linalg.norm(start)        # hacia el centro
        e_t = np.array([-e_r[1], e_r[0]])           # perpendicular

        def integrate_orbit(v_t, dt=0.01, max_steps=6000):
            pos = start.copy()
            vel = V_R * e_r + v_t * e_t
            pts = [np.array([pos[0], pos[1], 0.0])]
            for _ in range(max_steps):
                r2 = pos @ pos + SOFT**2
                vel = vel + (-GM * pos / r2**1.5) * dt
                pos = pos + vel * dt
                pts.append(np.array([pos[0], pos[1], 0.0]))
                if pos[0] >= 5.8 or abs(pos[1]) > 3.4:
                    break
            return np.array(pts)

        low_pts = integrate_orbit(V_T_LOW)
        high_pts = integrate_orbit(V_T_HIGH)

        def path_from(points, color):
            path = VMobject()
            path.set_points_smoothly(points[::5])
            return path.set_stroke(color, width=4.5)

        low_orbit = path_from(low_pts, C_LOW)
        high_orbit = path_from(high_pts, C_HIGH)

        def direction_arrow(points, color, frac=0.3):
            i = int(frac * (len(points) - 1))
            return Arrow(points[i], points[i + 25], buff=0, color=color,
                         stroke_width=3, max_tip_length_to_length_ratio=0.5)

        low_arrow = direction_arrow(low_pts, C_LOW)
        high_arrow = direction_arrow(high_pts, C_HIGH)

        # Pericentro real de cada órbita (punto + línea al centro)
        def pericenter_marker(points, color):
            i = np.argmin(np.linalg.norm(points[:, :2], axis=1))
            p = points[i]
            line = DashedLine(center, p, color=color, stroke_width=2.5,
                              dash_length=0.08)
            dot = Dot(p, radius=0.07, color=color)
            return VGroup(line, dot)

        low_peri = pericenter_marker(low_pts, C_LOW)
        high_peri = pericenter_marker(high_pts, C_HIGH)

        # ---------------- Punto de partida y componentes perpendiculares ----------------
        VSCALE = 3.4   # factor visual para las flechas de v_perp
        start3 = np.array([start[0], start[1], 0.0])
        t3 = np.array([e_t[0], e_t[1], 0.0])

        start_dot = Dot(start3, radius=0.08, color=C_START)

        vperp_high = Arrow(start3, start3 + t3 * V_T_HIGH * VSCALE, buff=0,
                           color=C_HIGH, stroke_width=4,
                           max_tip_length_to_length_ratio=0.3,
                           max_stroke_width_to_length_ratio=20)
        vperp_low = Arrow(start3, start3 + t3 * V_T_LOW * VSCALE, buff=0,
                          color=C_LOW, stroke_width=4,
                          max_tip_length_to_length_ratio=0.5,
                          max_stroke_width_to_length_ratio=20)

        vperp_high_label = Tex(r"High $v_\mathrm{perp}$", font_size=28, color=C_HIGH)
        vperp_high_label.next_to(vperp_high.get_end(), LEFT, buff=0.12)
        vperp_low_label = Tex(r"Low $v_\mathrm{perp}$", font_size=28, color=C_LOW)

        vperp_low_label.next_to(vperp_low.get_end(), LEFT, buff=0.12)

        same_start = Tex(r"same start,\\same radial velocity", font_size=24, color=C_START)
        same_start.move_to(np.array([-5.6, 0.7, 0]))

        # ---------------- Textos ----------------
        title = Text(
            "Effect of perpendicular velocity on pericenter distance",
            font_size=30,
            color=C_TEXT,
        ).to_edge(UP)

        r200_label = Tex(r"$R_{200}$", font_size=32, color=C_R200)
        r200_label.move_to(np.array([0.0, -2.85, 0]))

        low_end_label = Tex(r"small $r_\mathrm{peri}$", font_size=30, color=C_LOW)
        low_end_label.next_to(low_pts[-1], DOWN, buff=0.15)

        high_end_label = Tex(r"large $r_\mathrm{peri}$", font_size=30, color=C_HIGH)
        high_end_label.next_to(high_pts[-1], UP, buff=0.15)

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
            low_peri,
            high_peri,
            vperp_high,
            vperp_low,
            start_dot,
            vperp_high_label,
            vperp_low_label,
            same_start,
            r200_label,
            low_end_label,
            high_end_label,
        )