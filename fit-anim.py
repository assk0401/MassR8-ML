"""
Animación manim: barrido con una ventana de percentiles de ancho W sobre VAR.
Solo se destacan los puntos dentro de la ventana (de los valores más bajos de VAR
a los más altos) y el ajuste lineal se recalcula en cada posición.

Exporta los datos desde tu notebook:
    cols = ['rperi', '25%massLost', 'vperpinf']
    df_sat[cols].to_csv('df_sat_fit.csv', index=False)

Render:
    manim -pqh fit_sweep_anim.py FitSweep
"""
import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation
from manim import *

# ── configuración ────────────────────────────────────────────────────────────
CSV = "df_sat_fit.csv"
XVAR, YVAR = "rperi", "25%massLost"
VAR = "vperpinf"
VAR_LABEL = "v⊥ at infall"
W = 0.125            # ancho de la ventana en percentiles (0.05 = 5 %)
SWEEP_TIME = 14     # segundos que dura el barrido
# Nota: con W=0.05 hay ~75 puntos por ventana (ajuste ruidoso); prueba 0.10-0.20 si quieres
# una pendiente más estable.


def fit_stats(x, y):
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan, np.nan, np.nan, np.nan
    m, b = np.polyfit(x, y, 1)
    res = y - (m * x + b)
    return m, b, np.mean(np.abs(res)), 1.4826 * median_abs_deviation(res, scale=1)


class FitSweep(Scene):
    def construct(self):
        df = pd.read_csv(CSV).dropna(subset=[XVAR, YVAR, VAR]).reset_index(drop=True)
        x_all, y_all, v_all = (df[c].to_numpy(float) for c in (XVAR, YVAR, VAR))
        N = len(df)
        order = np.argsort(v_all)            # índices ordenados por VAR
        v_sorted = v_all[order]
        win = max(3, int(round(W * N)))

        def window(s):
            lo = int(round(s * N))
            lo = min(lo, N - win)
            return order[lo:lo + win], v_sorted[lo], v_sorted[lo + win - 1]

        m0, b0, mae0, nmad0 = fit_stats(x_all, y_all)

        # ── ejes ──
        x_max = float(np.ceil(x_all.max() * 10) / 10)
        y_max = float(np.ceil(y_all.max()))
        axes = Axes(
            x_range=[0, x_max, 0.5], y_range=[0, y_max, 1],
            x_length=8.5, y_length=4, tips=False,
            axis_config={"font_size": 20},
        ).shift(LEFT * 1.3 + UP * 0.1)
        xl = Text("Pericenter distance", font_size=22).next_to(axes, DOWN, buff=0.2)
        yl = Text("Time to lose 25% of infall mass [Gyr]", font_size=20).rotate(PI / 2)
        yl.next_to(axes, LEFT, buff=0.25)
        title = Text(f"Sliding window of {int(W*100)}% in quantiles of {VAR_LABEL}",
                     font_size=28).to_edge(UP)
        self.play(Create(axes), FadeIn(xl), FadeIn(yl), FadeIn(title))

        # ── todos los puntos, tenues (fondo) ──
        ghost = VGroup(*[
            Dot(axes.c2p(x, y), radius=0.025, color=GREY_B, fill_opacity=0.15)
            for x, y in zip(x_all, y_all)
        ])
        self.play(FadeIn(ghost, run_time=2))

        # ── ajuste global de referencia ──
        xs = np.array([0, x_all.max()])
        ref = DashedLine(axes.c2p(xs[0], m0 * xs[0] + b0), axes.c2p(xs[1], m0 * xs[1] + b0),
                         color=WHITE, stroke_width=3, stroke_opacity=0.6)
        ref_lbl = Text(f"global fit (MAE = {mae0:.3f})", font_size=18, color=WHITE
                       ).next_to(axes, UP, buff=0.05).align_to(axes, RIGHT)
        self.play(Create(ref), FadeIn(ref_lbl))

        # ── slider de cuantiles ──
        nl = NumberLine(x_range=[0, 1, 0.25], length=8.5, include_numbers=True,
                        font_size=18, decimal_number_config={"num_decimal_places": 2})
        nl.move_to([axes.get_center()[0], -3.15, 0])
        nl_lbl = Text(f"quantile of {VAR_LABEL}", font_size=18).next_to(nl, DOWN, buff=0.45)
        self.play(Create(nl), FadeIn(nl_lbl))

        s = ValueTracker(0.0)
        smax = 1 - win / N

        # ventana en el slider
        def make_box():
            sv = s.get_value()
            p0, p1 = nl.n2p(sv), nl.n2p(sv + win / N)
            r = Rectangle(width=abs(p1[0] - p0[0]), height=0.28, color=YELLOW,
                          fill_color=YELLOW, fill_opacity=0.5, stroke_width=1)
            r.move_to((p0 + p1) / 2)
            return r
        box = always_redraw(make_box)

        # puntos de la ventana
        def make_pts():
            idx, _, _ = window(s.get_value())
            return VGroup(*[Dot(axes.c2p(x_all[i], y_all[i]), radius=0.045,
                                color=YELLOW, fill_opacity=0.95) for i in idx])
        pts = always_redraw(make_pts)

        # ajuste local
        def make_line():
            idx, _, _ = window(s.get_value())
            m, b, _, _ = fit_stats(x_all[idx], y_all[idx])
            if np.isnan(m):
                return VGroup()
            xs = np.array([0, x_all.max()])
            return Line(axes.c2p(xs[0], m * xs[0] + b), axes.c2p(xs[1], m * xs[1] + b),
                        color=RED, stroke_width=5)
        line = always_redraw(make_line)

        # info
        def make_info():
            idx, lo, hi = window(s.get_value())
            m, b, mae, nmad = fit_stats(x_all[idx], y_all[idx])
            rows = [f"{VAR_LABEL} in [{lo:.3g}, {hi:.3g}]",
                    f"n = {len(idx)}",
                    f"MAE = {mae:.3f}",
                    f"NMAD = {nmad:.3f}",
                    f"slope = {m:.3f}",
                    f"y = {m:.3f}x + {b:.3f}"]
            g = VGroup(*[Text(t, font_size=20, color=RED if i == 5 else WHITE)
                         for i, t in enumerate(rows)]).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            g.to_corner(UR).shift(DOWN * 0.9)
            return g
        info = always_redraw(make_info)

        self.add(box, pts, line, info)
        self.play(s.animate.set_value(smax), run_time=SWEEP_TIME, rate_func=linear)
        self.wait(2)