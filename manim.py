from manim import *
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from astropy.io import fits
# ── cargar datos ──────────────────────────────────────────────────────────────
#-----------------------------------------------------------------------------#
#                                                                             |
#                              DATA LOAD                                      |
#                                                                             |
#-----------------------------------------------------------------------------#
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
    '25%mass' : 0.25,
    '75%mass' : 0.75
}

for nombre, val in predictions.items():

    def get_best_idx(x, v=val):
        # Candidatos que cruzaron el umbral
        crossed = x[x['fdminf'] <= v]

        if crossed.empty:
            return None  # nunca cruzó el umbral → None estricto

        # Primer punto que cruzó
        first_crossed_idx = crossed.index.min()
        first_crossed_val = x.loc[first_crossed_idx, 'fdminf']

        # Punto globalmente más cercano al umbral
        closest_idx = (x['fdminf'] - v).abs().idxmin()
        closest_val = x.loc[closest_idx, 'fdminf']

        # Comparar distancias
        dist_crossed = abs(first_crossed_val - v)
        dist_closest = abs(closest_val - v)

        if dist_closest < dist_crossed:
            # El más cercano gana, pero tomar el primero en el tiempo
            return min(first_crossed_idx, closest_idx)
        else:
            return first_crossed_idx

    idx_final = df.groupby('treeidsat').apply(get_best_idx).dropna().astype(int)

    series = df.loc[idx_final.values].set_index(
        df.loc[idx_final.values, 'treeidsat']
    )['snaptkinfsnap'].copy()

    # satélites que no cumplen ningún criterio → None
    all_sats = df['treeidsat'].unique()
    missing = set(all_sats) - set(idx_final.index)
    for s in missing:
        series[s] = None

    df[nombre] = series.reindex(df['treeidsat']).values
    print(f"{nombre} no-nulos: {df[nombre].notna().sum()}")

for nombre, val, snap_col in [
    ('dist_q25',  0.25, 'q25snap'),
    ('dist_half', 0.5,  'halfsnap'),
    ('dist_q75',  0.75, 'q75snap'),
]:
    idx_min = df.groupby('treeidsat').apply(
        lambda x, v=val: x[x['fdminf'] <= v].index.min()
    ).dropna().astype(int)

    dist_series = abs(df.loc[idx_min.values, 'fdminf'].values - val)
    dist_series = pd.Series(
        dist_series,
        index=df.loc[idx_min.values, 'treeidsat']
    )
    df[nombre] = dist_series.reindex(df['treeidsat']).values
    print(f"{nombre} — media: {df[nombre].mean():.4f}")

df['mratInf1'] = df['massinf'] / df['mclinf'] #Division de logaritmos
df['passed_above_1'] = df.groupby('treeidsat')['fdminf'].transform(lambda x: (x > 1).any())
df['vradinf']=np.sqrt(df['vtotinf']**2 - df['vperpinf']**2)
nsats = df.groupby('treeidhost')['treeidsat'].nunique().reset_index(name='nsats')
df = df.merge(nsats, on='treeidhost', how='left')
df['peakmmean']= np.log10(df['peakmmean']) # Apply log to masses
df['massinf']= np.log10(df['massinf'])
df['mclinf']= np.log10(df['mclinf'])
df['mratInf1'] =np.log10(df['mratInf1'])
df.rename(columns={'snap_1': 'infsnapU'}, inplace=True) #Renombrar snap_1 para que no me reten
df_sat = df.drop_duplicates(subset='treeidsat') #TODOS LOS SNAP ESTAN EN Gyr y tambien saque los satelites que no tienen 0.5 en fdminf

discri   = 'mclinf'
quantile_values = np.arange(0.05, 0.50, 0.02)  # menos frames = más rápido

def compute_median_line(df, mask, x_col='snaptkinfsnap', y_col='fdminf', n_bins=20):
    group_df = df[mask]
    if len(group_df) < 10:
        return [], []
    bins = np.linspace(group_df[x_col].min(), group_df[x_col].max(), n_bins)
    bin_centers, medians = [], []
    for j in range(len(bins) - 1):
        b_mask = (group_df[x_col] >= bins[j]) & (group_df[x_col] < bins[j+1])
        subset = group_df.loc[b_mask, y_col]
        if len(subset) > 3:
            bin_centers.append((bins[j] + bins[j+1]) / 2)
            medians.append(subset.median())
    return bin_centers, medians

def to_manim_coords(x_vals, y_vals, x_range, y_range, width=10, height=6):
    """Convierte coordenadas de datos a coordenadas de Manim"""
    x_min, x_max = x_range
    y_min, y_max = y_range
    mx = [(x - x_min) / (x_max - x_min) * width - width/2 for x in x_vals]
    my = [(y - y_min) / (y_max - y_min) * height - height/2 for y in y_vals]
    return mx, my

class EvolutionaryAnimation(Scene):
    def construct(self):

        # ── rangos globales ───────────────────────────────────────────────────
        x_min = df['snaptkinfsnap'].min()
        x_max = df['snaptkinfsnap'].max()
        y_min = 0
        y_max = 1.1
        W, H  = 10, 5.5

        x_range = (x_min, x_max)
        y_range = (y_min, y_max)

        # ── ejes ─────────────────────────────────────────────────────────────
        axes = Axes(
            x_range=[x_min, x_max, (x_max - x_min) / 5],
            y_range=[y_min, y_max, 0.25],
            x_length=W,
            y_length=H,
            axis_config={'color': WHITE},
            tips=False,
        ).to_edge(DOWN, buff=0.8)

        x_label = axes.get_x_axis_label(
            Text('Time since infall (Gyr)', font_size=20), edge=DOWN, direction=DOWN
        )
        y_label = axes.get_y_axis_label(
            Text('fdminf', font_size=20), edge=LEFT, direction=LEFT
        )
        self.add(axes, x_label, y_label)

        # ── linea fdminf = 0.5 ────────────────────────────────────────────────
        hline = axes.get_horizontal_line(axes.c2p(x_max, 0.5),
                                         color=WHITE, stroke_width=1)
        self.add(hline)
#    ── barra de progresion ───────────────────────────────────────────────
        bar_bg = Rectangle(width=6, height=0.2, fill_color=GRAY,
                           fill_opacity=0.4, stroke_width=0).to_edge(DOWN, buff=0.2)
        bar_fill = Rectangle(width=0.01, height=0.2, fill_color=YELLOW,
                             fill_opacity=0.9, stroke_width=0)
        bar_fill.align_to(bar_bg, LEFT)
        bar_fill.align_to(bar_bg, DOWN)

        bar_label = Text('Q progression', font_size=16, color=YELLOW)\
                    .next_to(bar_bg, LEFT, buff=0.2)

        self.add(bar_bg, bar_fill, bar_label)

        # ── texto flotante explicativo ────────────────────────────────────────
        explanation = VGroup(
            Text('🔴 High:', font_size=18, color=RED),
            Text(f'satellites with low {discri}', font_size=16, color=RED),
            Text('take longer to lose mass', font_size=16, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)\
         .to_corner(UR, buff=0.4)

        explanation_box = SurroundingRectangle(
            explanation, color=RED, fill_color=BLACK,
            fill_opacity=0.6, buff=0.15, corner_radius=0.1
        )
        self.add(explanation_box, explanation)
        # ── fondo: todas las lineas en gris ──────────────────────────────────
        bg_lines = VGroup()
        for sat_id in df['treeidsat'].unique():
            sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
            if sat.empty or sat['fdminf'].max() > 1:
                continue
            pts = [axes.c2p(x, y)
                   for x, y in zip(sat['snaptkinfsnap'], sat['fdminf'])]
            if len(pts) < 2:
                continue
            line = VMobject(stroke_color=GRAY, stroke_width=0.5, stroke_opacity=0.15)
            line.set_points_as_corners(pts)
            bg_lines.add(line)
        self.add(bg_lines)

        # ── outliers: satelites que pasan fdminf > 1 ─────────────────────────
        outlier_dots = VGroup()
        for sat_id in df['treeidsat'].unique():
            sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
            if sat.empty:
                continue
            if sat['fdminf'].max() > 1:
                # punto en el momento donde alcanza el maximo
                idx_max = sat['fdminf'].idxmax()
                x_out   = sat.loc[idx_max, 'snaptkinfsnap']
                y_out   = sat.loc[idx_max, 'fdminf']

                # solo si está dentro del rango del plot
                if x_min <= x_out <= x_max and y_min <= y_out <= y_max:
                    dot = Dot(
                        axes.c2p(x_out, y_out),
                        radius=0.06,
                        color=YELLOW,
                        fill_opacity=0.8
                    )
                    dot.set_stroke(color=WHITE, width=1)
                    outlier_dots.add(dot)

        # contador de outliers
        n_outliers = len(outlier_dots)
        outlier_label = Text(
            f'⚠ {n_outliers} satellites with fdminf > 1',
            font_size=16, color=YELLOW
        ).to_corner(DL, buff=0.4)

        self.add(outlier_dots, outlier_label)
        self.play(
            FadeIn(outlier_dots, scale=1.5),
            Write(outlier_label),
            run_time=1
        )
        # ── titulo ────────────────────────────────────────────────────────────
        title = Text(f'{discri.upper()} — Q05 vs Q95', font_size=28).to_edge(UP)
        self.add(title)

        # ── primer frame ─────────────────────────────────────────────────────
        qlow  = quantile_values[0]
        qhigh = 1 - qlow
        q_low_val  = np.quantile(df[discri].dropna(), qlow)
        q_high_val = np.quantile(df[discri].dropna(), qhigh)
        maskLow  = df[discri] <  q_low_val
        maskHigh = df[discri] >= q_high_val

        xL, yL = compute_median_line(df, maskLow)
        xH, yH = compute_median_line(df, maskHigh)

        med_low  = VMobject(stroke_color=BLUE,  stroke_width=4)
        med_high = VMobject(stroke_color=RED,   stroke_width=4)

        if xL:
            med_low.set_points_as_corners([axes.c2p(x, y) for x, y in zip(xL, yL)])
        if xH:
            med_high.set_points_as_corners([axes.c2p(x, y) for x, y in zip(xH, yH)])

        self.play(Create(med_low), Create(med_high), run_time=1)

        # ── animacion frame a frame ───────────────────────────────────────────
        # ── historial de lineas (trail) ───────────────────────────────────────
        trail_low  = VGroup()
        trail_high = VGroup()
        max_trail  = 5  # cuantos frames anteriores mostrar

        self.add(trail_low, trail_high)

        for i, qlow in enumerate(quantile_values[1:]):
            qhigh = 1 - qlow
            q_low_val  = np.quantile(df[discri].dropna(), qlow)
            q_high_val = np.quantile(df[discri].dropna(), qhigh)
            maskLow  = df[discri] <  q_low_val
            maskHigh = df[discri] >= q_high_val

            xL, yL = compute_median_line(df, maskLow)
            xH, yH = compute_median_line(df, maskHigh)

            new_low  = VMobject(stroke_color=BLUE, stroke_width=4)
            new_high = VMobject(stroke_color=RED,  stroke_width=4)

            if xL:
                new_low.set_points_as_corners([axes.c2p(x, y) for x, y in zip(xL, yL)])
            if xH:
                new_high.set_points_as_corners([axes.c2p(x, y) for x, y in zip(xH, yH)])

            # ── agregar copia al trail con opacidad baja ──────────────────────
            ghost_low  = med_low.copy().set_stroke(color=BLUE, opacity=0.35, width=2)
            ghost_high = med_high.copy().set_stroke(color=RED,  opacity=0.35, width=2)
            trail_low.add(ghost_low)
            trail_high.add(ghost_high)

            # eliminar fantasmas viejos si hay mas de max_trail
            if len(trail_low) > max_trail:
                trail_low.remove(trail_low[0])
                trail_high.remove(trail_high[0])

            # actualizar opacidad gradual — los más viejos más transparentes
            for j, (gl, gh) in enumerate(zip(trail_low, trail_high)):
                alpha = 0.05 + 0.10 * (j / max_trail)
                gl.set_stroke(opacity=alpha)
                gh.set_stroke(opacity=alpha)

            # actualizar barra de progresion
            progress = (i + 1) / len(quantile_values[1:])
            new_bar = Rectangle(
                width=6 * progress, height=0.2,
                fill_color=YELLOW, fill_opacity=0.9, stroke_width=0
            )
            new_bar.align_to(bar_bg, LEFT).align_to(bar_bg, DOWN)

            bar_pct = Text(f'{int(qlow*100)}% / {int(qhigh*100)}%',
                           font_size=14, color=YELLOW)\
                      .next_to(bar_bg, RIGHT, buff=0.15)

            self.play(
                Transform(med_low,  new_low),
                Transform(med_high, new_high),
                Transform(bar_fill, new_bar),
                run_time=0.3,
                rate_func=linear
            )
            title.become(
                Text(f'{discri.upper()} — Q{int(qlow*100)} vs Q{int(qhigh*100)}',
                     font_size=28).to_edge(UP)
            )

        self.wait(2)