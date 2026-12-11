from manim import *
import numpy as np
import pandas as pd
import matplotlib.cm as cm

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
import pandas as pd
from astropy.io import fits
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import gaussian_kde, bootstrap, pearsonr, spearmanr, kendalltau
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestRegressor
import scienceplots
from scipy.stats import pearsonr, spearmanr, kendalltau
import subprocess
import os
plt.style.use(['science', 'no-latex'])  # 'no-latex' evita que scienceplots reactive LaTeX


# ── cargar datos ──────────────────────────────────────────────────────────────
with fits.open('datos/output_file.fits') as hdul:
    print(hdul.info())
    data = hdul[1].data
    dic = {col.name: data[col.name] for col in hdul[1].columns} 

    # si se guardó en el header como JSON:
    # txt = hdul[0].header['MYDICT']
    # dic = json.loads(txt)
print(data.columns)

print(dic.keys())

for key, arr in dic.items():
    if arr.dtype.byteorder == '>':
        dic[key] = arr.byteswap().view(arr.dtype.newbyteorder())
df = pd.DataFrame(dic)
#--------------------------------------------------------------------------------

#----------------------------------DATA FILTERS----------------------------------

df = df.drop('fdminf_D_snaptkinf', axis=1)# drop meaningless columns
#df = df.drop('snap_1', axis=1)
df = df.drop('tlookback_snap', axis=1)
df= df[df['snaptkinfsnap'] >= 0]
df = df.reset_index(drop=True)

feats=['halfsnap','snaptkpeaksnap','snaptkinfsnap','pkmsnap','inftkpeaksnap','snaptkperisnap','peritkpeaksnap','snapperi','snap_1']
t_cols = [col for col in df.columns if col in feats]
df[t_cols] = df[t_cols]*0.1 # Pasar todos los snap a Gyr
df['snapinf'] = df['snapinf']*0.1 # Pasar snapinf a Gyr

# ── halfsnap: satelites que pasan fdminf < 0.5 ────────────────────────────────
predictions = {
    '50%mass': 0.5,
    '25%mass': 0.25,
    '75%mass': 0.75
}

# columnas a guardar por prediccion: (nombre_col, columna_tiempo)
time_cols = [
    ('',     'snaptkinfsnap'),   # original
    ('peri', 'snaptkperisnap'),  # nueva
]

for nombre, val in predictions.items():
    for suffix, time_col in time_cols:
        col_name = f'{nombre}{suffix}' if suffix else nombre

        def get_best_idx(x, v=val):
            crossed = x[x['fdminf'] <= v]
            if crossed.empty:
                return None
            first_crossed_idx = crossed.index.min()
            first_crossed_val = x.loc[first_crossed_idx, 'fdminf']
            closest_idx = (x['fdminf'] - v).abs().idxmin()
            closest_val = x.loc[closest_idx, 'fdminf']
            dist_crossed = abs(first_crossed_val - v)
            dist_closest = abs(closest_val - v)
            if dist_closest < dist_crossed:
                return min(first_crossed_idx, closest_idx)
            else:
                return first_crossed_idx

        idx_final = df.groupby('treeidsat').apply(get_best_idx).dropna().astype(int)

        series = df.loc[idx_final.values].set_index(
            df.loc[idx_final.values, 'treeidsat']
        )[time_col].copy()

        all_sats = df['treeidsat'].unique()
        missing  = set(all_sats) - set(idx_final.index)
        for s in missing:
            series[s] = None

        df[col_name] = series.reindex(df['treeidsat']).values
        print(f"{col_name} ({time_col}) no-nulos: {df[col_name].notna().sum()}")



df['mratInf1'] = df['massinf'] / df['mclinf'] #Division de logaritmos
nsats = df.groupby('treeidhost')['treeidsat'].nunique().reset_index(name='nsats')
df = df.merge(nsats, on='treeidhost', how='left')
df['peakmmean']= np.log10(df['peakmmean']) # Apply log to masses
df['massinf']= np.log10(df['massinf'])
df['passed_above_1'] = df.groupby('treeidsat')['fdminf'].transform(lambda x: (x > 1).any())
df['mclinf']= np.log10(df['mclinf'])
df['mratInf1'] =np.log10(df['mratInf1'])
df['snapinf'] = (df['snapinf']-np.max(df['snapinf']))*-1
df.rename(columns={'snap_1': 'infsnapU'}, inplace=True) #Renombrar snap_1 para que no me reten

class EvolutionLinesReveal(Scene):
    def construct(self):
        self.camera.background_color = WHITE

        x_min = df['snaptkinfsnap'].min()
        x_max = df['snaptkinfsnap'].max()
        y_min, y_max = 0, 2.5
        x_step = 2
        W, H = 10, 5.5

        axes = Axes(
            x_range=[0, x_max, x_step],
            y_range=[y_min, y_max, 0.25],
            x_length=W,
            y_length=H,
            axis_config={'color': BLACK},
            x_axis_config={
                'numbers_to_include': [0,4,8,12],
                'font_size': 20,
                'decimal_number_config': {'num_decimal_places': 1}
            },
            y_axis_config={
                'numbers_to_include': [0,0.25,0.5,0.75,1,1.5,2,2.5],
                'font_size': 20,
            },
            tips=False,
        ).to_edge(DOWN, buff=0.8)



        # asegurar que los numeros tambien sean negros
        axes.x_axis.numbers.set_color(BLACK)
        axes.y_axis.numbers.set_color(BLACK)

        x_label = axes.get_x_axis_label(
            Text('Time since infall', font_size=24, color=BLACK), edge=DOWN, direction=DOWN
        )
        y_label = axes.get_y_axis_label(
            Text('% of mass since infall', font_size=24, color=BLACK).rotate(90 * DEGREES),
            edge=LEFT, direction=LEFT
        )

        self.add(axes, x_label, y_label)
        sat_ids = df['treeidsat'].unique()
        colors_rgba = cm.viridis(np.linspace(0, 1, len(sat_ids)))
        colors_hex = [rgb_to_color(c[:3]) for c in colors_rgba]

        all_lines = []
        for sat_id, color in zip(sat_ids, colors_hex):
            sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
            if len(sat) < 2 or sat['fdminf'].max() > 2.5:
                continue
            pts = [axes.c2p(x, y) for x, y in zip(sat['snaptkinfsnap'], sat['fdminf'])]
            line = VMobject(stroke_color=color, stroke_width=1.2, stroke_opacity=0.5)
            line.set_points_as_corners(pts)
            all_lines.append(line)

        n_total = len(all_lines)

        # ── FASE 1: mostrar solo 1 linea por 15 segundos ────────────────────────
        first_line = all_lines[0]
        first_line_highlight = first_line.copy().set_stroke(width=3, opacity=1.0)

        counter_text = Text('n = 1', font_size=24, color=BLACK).to_corner(UR, buff=0.4)

        self.play(Create(first_line_highlight), run_time=2)
        self.add(counter_text)
        self.wait(3)

        self.remove(first_line_highlight)
        self.add(first_line)

        intro_text = Text('We can see how much mass each satellite loses through time',
                            font_size=22, color=BLACK).move_to(
                            axes.c2p((x_min + x_max) / 2, 1.4))

        self.play(Write(intro_text), run_time=1.5)
        self.wait(3)
        self.play(FadeOut(intro_text), run_time=1)

        # ── FASE 1.5: mostrar n=2 líneas ─────────────────────────────────────────
        second_line = all_lines[1]
        second_counter = Text('n = 2', font_size=24, color=BLACK).to_corner(UR, buff=0.4)

        self.play(
            Create(second_line),
            Transform(counter_text, second_counter),
            run_time=1.5
        )

        # ── linea vertical en x=10, ahora despues de mostrar n=2 ─────────────────
        vline_x10 = axes.c2p(5, y_min)
        vline_x10_end = axes.c2p(5, 1.5)
        red_vline = Line(vline_x10, vline_x10_end, color=RED, stroke_width=3)

        duration_text = Text('Some satellites last longer than others!',
                             font_size=22, color=RED).next_to(
                             axes.c2p(5, 1.5), UP, buff=0.15)

        self.play(Create(red_vline), run_time=1)
        self.play(Write(duration_text), run_time=1)
        self.wait(3)
        self.play(FadeOut(red_vline), FadeOut(duration_text), run_time=1)

        # ── FASE 2: aparecen progresivamente más lineas ────────────────────────
        milestones = [100, 500, n_total]

        current_group = VGroup(first_line, second_line)
        shown_indices = {0, 1}  # <-- ahora empieza con 2 lineas ya mostradas

        for m_idx, milestone in enumerate(milestones):
            remaining_idx = [i for i in range(n_total) if i not in shown_indices]
            n_to_add = max(0, min(milestone, n_total) - len(shown_indices))
            new_idx = remaining_idx[:n_to_add]

            new_lines = VGroup(*[all_lines[i] for i in new_idx])

            new_counter = Text(f'n = {len(shown_indices) + len(new_idx)}',
                               font_size=24, color=BLACK).to_corner(UR, buff=0.4)

            self.play(
                LaggedStart(*[Create(l) for l in new_lines], lag_ratio=0.01),
                Transform(counter_text, new_counter),
                run_time=4
            )

            shown_indices.update(new_idx)
            self.wait(1)

            if m_idx == 0:  # justo despues de n=100

                hline_y1 = axes.c2p(x_min, 1)
                hline_y1_end = axes.c2p(x_max, 1)
                red_hline = Line(hline_y1, hline_y1_end, color=RED, stroke_width=3)

                arrow_up = Arrow(
                    start=axes.c2p((x_min + x_max) / 2, 1.1),
                    end=axes.c2p((x_min + x_max) / 2, 1.4),
                    color=RED, buff=0, stroke_width=4
                )
                gain_text = Text('Satellites also gain mass after infall!',
                                 font_size=22, color=RED).next_to(arrow_up, UP, buff=0.15)

                self.play(Create(red_hline), run_time=1)
                self.play(GrowArrow(arrow_up), Write(gain_text), run_time=1.5)
                self.wait(6)
                self.play(FadeOut(red_hline), FadeOut(arrow_up), FadeOut(gain_text), run_time=1)

        self.wait(3)