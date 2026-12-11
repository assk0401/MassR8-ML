from manim import *
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib.pyplot as plt

with fits.open('datos/output_file.fits') as hdul:
    data = hdul[1].data
    dic = {col.name: data[col.name] for col in hdul[1].columns} 

for key, arr in dic.items():
    if arr.dtype.byteorder == '>':
        dic[key] = arr.byteswap().view(arr.dtype.newbyteorder())
df = pd.DataFrame(dic)
#--------------------------------------------------------------------------------

#----------------------------------DATA FILTERS----------------------------------

df = df.drop('fdminf_D_snaptkinf', axis=1)# drop meaningless columns
#df = df.drop('snap_1', axis=1)

df = df.drop('tlookback_snap', axis=1)
df = df.drop('inftkpeaksnap', axis=1)

df = df.reset_index(drop=True)

feats=['halfsnap','snaptkpeaksnap','snaptkinfsnap','pkmsnap','inftkpeaksnap','snaptkperisnap','peritkpeaksnap','snapperi','snap_1','snapinf']
t_cols = [col for col in df.columns if col in feats]
df[t_cols] = df[t_cols]*0.1 # Pasar todos los snap a Gyr
df['massinf']= np.log10(df['massinf'])
df['mclinf']= np.log10(df['mclinf'])
df['mratInf1'] = df['massinf'] / df['mclinf'] #Division de logaritmos
df['mratInf1'] =np.log10(df['mratInf1'])
#df['snapinf'] = (df['snapinf']-np.max(df['snapinf']))*-1
df['peakmmean']= np.log10(df['peakmmean']) # Apply log to masses
#df['snapperi'] = np.max(df['snapperi']) - df['snapperi'] # Dar vuelta snapperi, antes estaba mientras más grande mas temprano en el universo.

idx_peak = df.groupby('treeidsat')['fdminf'].idxmax()

# peakmmean_series = (df.loc[idx_peak, 'fdminf'] * df.loc[idx_peak, 'massinf']).set_axis(
#     df.loc[idx_peak, 'treeidsat']
# )
#df['peakmmean'] = peakmmean_series.reindex(df['treeidsat']).values


peaksnap_series = df.loc[idx_peak, 'snaptkinfsnap'].set_axis(
    df.loc[idx_peak, 'treeidsat']
)
df['peaksnap'] = peaksnap_series.reindex(df['treeidsat']).values

# ── masa final (ultimo fdminf de cada satelite) ────────────────────────────────
# idx_final = df.groupby('treeidsat')['snaptkinfsnap'].idxmax()

# finalmass_series = (df.loc[idx_final, 'fdminf'] * df.loc[idx_final, 'massinf']).set_axis(
#     df.loc[idx_final, 'treeidsat']
# )
# df['finalmass'] = finalmass_series.reindex(df['treeidsat']).values
# df['finalmass'] = np.log10(df['finalmass'])
# # Obtener los valores de snaptkinfsnap para cada grupo (máximo por grupo)
# finalsnap_series = df.loc[idx_final, 'snaptkinfsnap'].set_axis(
#     df.loc[idx_final, 'treeidsat']
# )
# df['finalsnap'] = finalsnap_series.reindex(df['treeidsat']).values

# ── masa perdida antes del infall (solo si peaksnap es negativo) ───────────────
mask_before_infall = (df['peaksnap'] < 0)
df['masslostinf'] = np.where(
    mask_before_infall,
    df['peakmmean'] - df['massinf'],
    None
)

# ── masa perdida antes del infall, en porcentaje ────────────────────────────────
df['masslostP'] = np.where(
    mask_before_infall,
    (df['peakmmean'] - df['massinf']) / df['peakmmean']*100,
    None
)


dfFULL=df
df= df[df['snaptkinfsnap'] >= 0]

# ── halfsnap: satelites que pasan fdminf < 0.5 ────────────────────────────────
predictions = {
    '50%massLost': 0.5,
    '25%massLost': 0.75,
    '75%massLost': 0.25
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
        dfFULL[col_name] = series.reindex(dfFULL['treeidsat']).values
        #print(f"{col_name} ({time_col}) no-nulos: {df[col_name].notna().sum()}")

df['btoc'] = df['btoa'] / df['ctoa']
nsats = df.groupby('treeidhost')['treeidsat'].nunique().reset_index(name='nsats')
df = df.merge(nsats, on='treeidhost', how='left')
df['snaptkperisnap'] = -1*df['snaptkperisnap'] # Así esta variable queda como más grande demora mas en llegar a peri

df['passed_above_1'] = df.groupby('treeidsat')['fdminf'].transform(lambda x: (x > 2).any())

df.rename(columns={'snap_1': 'infsnapU'}, inplace=True) #Renombrar snap_1 para que no me reten

df_sat = df.drop_duplicates(subset='treeidsat') #TODOS LOS SNAP ESTAN EN Gyr y tambien saque los satelites que no tienen 0.5 en fdminf
maskperiHigh = df['rperi'] > np.quantile(df['rperi'], 0.9)
maskperiLow  = df['rperi'] < np.quantile(df['rperi'], 0.1)

df_periLow  = df[maskperiLow].reset_index(drop=True)
df_periHigh = df[maskperiHigh].reset_index(drop=True)
satelitesLow = df_periLow['treeidsat'].unique()
satelitesHigh = df_periHigh['treeidsat'].unique()
STEEL_BLUE = ManimColor("#67a9cf")


class PrimeraSeccion(Scene):
    def construct(self):

        self.camera.background_color = WHITE

        # Elige una sola línea evolutiva: el primer satélite de peri bajo
        sat_id = satelitesLow[0]

        sat = (
            df[df["treeidsat"] == sat_id]
            .sort_values("snaptkinfsnap")
            .dropna(subset=["snaptkinfsnap", "fdminf"])
        )
        sat.to_csv("satellite.csv", index=False)
        x = sat["snaptkinfsnap"].to_numpy(dtype=float)
        y = sat["fdminf"].to_numpy(dtype=float)
        target_x = sat['25%massLost']
        # Ejes: incluye el punto inicial solicitado (0, 1)
        x_min, x_max = 0, 8
        y_min, y_max = 0, 1.25

        # Separación entre las marcas de los ejes
        x_step = 1
        y_step = 0.25

        axes = Axes(
            x_range=[x_min, x_max, x_step],
            y_range=[y_min, y_max, y_step],
            x_length=10,
            y_length=5,
            axis_config={
                "color": BLACK,
                "stroke_width": 2,
                "include_ticks": True,
                "font_size": 18,
            },
            y_axis_config={
                "include_numbers": False,
            },
        )


        x_tick = float(sat["25%massLost"].iloc[0])
        tick_height = 0.2
        tick_point = axes.c2p(x_tick, 0)
        x_values = sat["snaptkinfsnap"].to_numpy()
        y_values = sat["fdminf"].to_numpy()


        x_tick_mark = Line(
            tick_point,
            tick_point + UP * tick_height,
            color=BLACK,
            stroke_width=4,
        )

        x_tick_label = MathTex(r"t_{\mathrm{75\%}}", font_size=51, color=BLACK)
        x_tick_label.next_to(tick_point, DOWN, buff=0.12)
        

        x_label = Text("Time since infall [Gyr]", color=BLACK, font_size=32,font="Helvetica")
        y_label = Text("% of mass since infall", color=BLACK, font_size=32,font="Helvetica")

        x_label.next_to(axes.x_axis, DOWN, buff=0.35)
        x_label.shift(LEFT * 0.6)

        y_label.next_to(axes.y_axis, UP, buff=0.4)
        y_label.shift(RIGHT * 0.8 + DOWN * 0.2)

        

        y_numbers = VGroup()

        for value, text in [(0.75, "0.75"), (1.0, "1.0")]:
            label = Text(text, font_size=28, color=BLACK)
            label.next_to(axes.c2p(0, value), LEFT, buff=0.15)
            y_numbers.add(label)

        y_numbers.shift(LEFT * 0.3)  # desplaza solo las etiquetas
        


        # Curva usando los datos del satélite
        graph = axes.plot_line_graph(
            x_values=x_values,
            y_values=y_values,
            add_vertex_dots=False,
            line_color=STEEL_BLUE,
            stroke_width=16,
        )

        # Marcadores solicitados
        start_marker = Dot(
            axes.c2p(0, 1),
            radius=0.31,
            color=STEEL_BLUE,
        )

        end_marker = Cross(
            Dot(axes.c2p(x[-1], y[-1]), radius=0.31),
            stroke_color=STEEL_BLUE,
            stroke_width=10,
        )

        start_label = Text("Infall", color=BLACK, font_size=29)
        start_label.next_to(start_marker, RIGHT, buff=0.15)
        start_label.shift(UP * 0.6 + RIGHT * 0.2)

        end_label = Text("Satellite destroyed", color=BLACK, font_size=29)
        end_label.next_to(end_marker, RIGHT, buff=0.15)
        end_label.shift(RIGHT * 0.3)

        target_x = sat["25%massLost"].iloc[0]

        # Índice de la fila cuyo tiempo está más cerca de target_x
        idx = (sat["snaptkinfsnap"] - target_x).abs().idxmin()
        target_y = sat.loc[idx, "fdminf"]

        # Posición del punto en los ejes
        target_point = axes.c2p(target_x, target_y)

        # Marcador triangular
        target_marker = Triangle(
            color=ManimColor("#ef8a62"),
            stroke_width=6,radius=0.35,
        ).set_fill(ManimColor("#ef8a62"), opacity=1)

        target_marker.move_to(target_point)

        target_label = Text("Our target", color=ManimColor("#ef8a62"), font_size=29)
        target_label.next_to(target_marker, RIGHT, buff=0.15)
        #target_label.shift(LEFT * 0.35)

        brace = BraceBetweenPoints(
            axes.c2p(0, -0.01),
            axes.c2p(target_x, -0.01),
            direction=DOWN,
            color=RED,
        )


        guide_line = DashedLine(
            axes.c2p(target_x, 0),
            axes.c2p(target_x, 0.75),
            color=BLACK,
            stroke_width=2,
            dash_length=0.08,
        )

        segments = sorted(
            guide_line.submobjects,
            key=lambda segment: segment.get_center()[1],
            reverse=True,
        )


        brace_label = MathTex(
            r"t_{\mathrm{75\%}}",
            color=ManimColor("#ef8a62"),
            font_size=102,
        )
        brace_label.next_to(brace, DOWN, buff=0.08)


        self.play(Create(axes))
        self.add(y_numbers)
        self.wait(1)
        self.play(Write(x_label))
        self.wait(0.5)
        self.play(Write(y_label))
        self.wait(1)
        self.play(FadeIn(start_marker), FadeIn(start_label))
        self.wait(0.5)
        self.play(Create(graph), run_time=3)
        self.play(Create(end_marker), FadeIn(end_label))
        self.wait(2)
        self.play(FadeIn(target_marker), FadeIn(target_label))
        self.wait(1)
        self.play(LaggedStart(
            *[Create(segment) for segment in segments],
            lag_ratio=0.08))
        self.play(GrowFromCenter(brace), FadeIn(brace_label))
        self.wait(1)
        self.wait(8)

        
