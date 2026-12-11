#!/usr/bin/env python
# coding: utf-8

# # Paquetes

# In[38]:


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from astropy.io import fits
from sklearn.model_selection import GroupKFold 
from sklearn.metrics import mean_absolute_error, r2_score
#import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit 
import plotly.graph_objs as go
import numpy as np
import math
from tqdm import tqdm
from scipy.stats import gaussian_kde


# # Data Load

# In[39]:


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

for nombre, val in predictions.items():  # <-- .items() para iterar dict
    print(nombre, val)

    idx_min = df.groupby('treeidsat').apply(
        lambda x, v=val: x[x['fdminf'] <= v].index.min()  # v=val evita closure bug
    ).dropna().astype(int)

    mask_half = idx_min.index

    series = df.loc[idx_min.values].set_index(
        df.loc[idx_min.values, 'treeidsat']
    )['snaptkinfsnap'].copy()

    # satelites que nunca pasan el umbral → None
    all_sats = df['treeidsat'].unique()
    missing  = set(all_sats) - set(mask_half)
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


# In[40]:


# correcto: el satelite HA PASADO 0.5 si su fdminf minimo es menor a 0.5
mask_passed = df.groupby('treeidsat')['fdminf'].min() < 0.75
q75pass=mask_passed.sum()
print(f"Satelites que pasaron 0.75: {mask_passed.sum()} / {len(mask_passed)}, es decir {mask_passed.sum()/len(mask_passed):f}%")
mask_passed = df.groupby('treeidsat')['fdminf'].min() < 0.5
q50pass=mask_passed.sum()
print(f"Satelites que pasaron 0.5: {mask_passed.sum()} / {len(mask_passed)}, es decir {mask_passed.sum()/len(mask_passed):1f}%")
mask_passed = df.groupby('treeidsat')['fdminf'].min() < 0.25
print(f"Satelites que pasaron 0.25: {mask_passed.sum()} / {len(mask_passed)}, es decir {mask_passed.sum()/len(mask_passed):1f}%")


# # EDA

# In[41]:


n, bins, patches = plt.hist(df_sat['50%mass'], bins=10)
plt.xticks(bins)
plt.xlabel('Halfsnap (Gyr)')
plt.ylabel('Frequency')
plt.savefig('tex/halfsnap_hist.pdf')
plt.show(),plt.close()

n, bins, patches = plt.hist(df_sat['rperi'], bins=10)
plt.xticks(bins)
plt.xlabel('rperi')
plt.ylabel('Frequency')
plt.show(),plt.close()

n, bins, patches = plt.hist(df_sat['25%mass'], bins=10)
plt.xticks(bins)
plt.xlabel('Q25snap (Gyr)')
plt.ylabel('Frequency')
plt.show(),plt.close()
n, bins, patches = plt.hist(df_sat['75%mass'], bins=10)
plt.xticks(bins)
plt.xlabel('Q75snap (Gyr)')
plt.ylabel('Frequency')
plt.savefig('tex/q75_hist.pdf')
plt.show(),plt.close()


# ## Exploracion clusters

# In[42]:


df_host = df.groupby('treeidhost').first().reset_index()

vars_to_plot = ['conc', 'btoa', 'SpinBullock', 'mclinf', 'scaleoflastMM']  # cambia a gusto

ncols = 3
nrows = math.ceil(len(vars_to_plot) / ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 5))
axes = axes.flatten()

for ax, var in zip(axes, vars_to_plot):
    sns.scatterplot(data=df_host, x='nsats', y=var, ax=ax, alpha=0.7, edgecolor='k')
    ax.set_xlabel('nsats', fontsize=12)
    ax.set_ylabel(var, fontsize=12)
    ax.set_title(f'nsats vs {var}', fontsize=12)

for j in range(len(vars_to_plot), len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
plt.show()


# ## Lineas de evolucion

# In[43]:


maskperiHigh = df['rperi'] > np.quantile(df['rperi'], 0.9)
maskperiLow  = df['rperi'] < np.quantile(df['rperi'], 0.1)

df_periLow  = df[maskperiLow].reset_index(drop=True)
df_periHigh = df[maskperiHigh].reset_index(drop=True)
satelitesLow = df_periLow['treeidsat'].unique()
satelitesHigh = df_periHigh['treeidsat'].unique()

# ── lista de satelites a mostrar ──────────────────────────────────────────────
sat_ids = [
    satelitesLow[0],
    satelitesLow[1],
    satelitesLow[2],
    satelitesHigh[0],
    satelitesHigh[1],
    satelitesHigh[2]
]
fig, ax = plt.subplots(figsize=(10, 5))

# linestyles inspirados en el grafico adjunto
styles = [
    {'color': 'steelblue',   'linestyle': '-',              'linewidth': 2},
    {'color': 'dodgerblue',  'linestyle': '--',             'linewidth': 1.5},
    {'color': 'royalblue',   'linestyle': '-.',             'linewidth': 1.5},
    {'color': 'tomato',      'linestyle': '-',              'linewidth': 2},
    {'color': 'firebrick',   'linestyle': '--',             'linewidth': 1.5},
    {'color': 'salmon',      'linestyle': (0, (5, 2, 1, 2)),'linewidth': 1.5},
]
labels = ['Low peri 1', 'Low peri 2', 'Low peri 3',
          'High peri 1', 'High peri 2', 'High peri 3']

# (dx, dy) respecto al punto de snapperi — ajusta a mano
arrow_offsets = [
    ( 0.3,  0.01),  # Low peri 1
    (-.8, -0.05),  # Low peri 2
    (-1,  0),  # Low peri 3
    ( 0.3,  0.15),  # High peri 1
    ( 0.3, 0),  # High peri 2
    (-0.5, -0.15),  # High peri 3
]
mask= df['fdminf'] <= 0.5
for sat_id, style, label, offset in zip(sat_ids, styles, labels, arrow_offsets):
    sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')

    snapperiREAL = sat['snapperi'].iloc[0] - sat['snapinf'].iloc[0]
    rperi_val    = sat['rperi'].iloc[0]
    halfsnap_val = sat['50%mass'].iloc[0]
    q25snap_val = sat['25%mass'].iloc[0]
    q75snap_val = sat['75%mass'].iloc[0]

    ax.plot(sat['snaptkinfsnap'], sat['fdminf'], label=label, **style)
    fdminf_at_half = sat.iloc[(sat['snaptkinfsnap'] - halfsnap_val).abs().argsort()[:1]]['fdminf'].values[0]
    ax.scatter(halfsnap_val, fdminf_at_half, color=style['color'], s=120, zorder=4, marker='x', linewidths=2)

    fdminf_at_peri = sat.iloc[
        (sat['snaptkinfsnap'] - snapperiREAL).abs().argsort()[:1]
    ]['fdminf'].values[0]

    ax.scatter(snapperiREAL, fdminf_at_peri, color=style['color'], s=120, zorder=4, marker='|', linewidths=2)
    # punto final solo si cumple la mask
    #last_point = sat.iloc[-1]
    #if mask.loc[last_point.name]:
    #    ax.scatter(last_point['snaptkinfsnap'], last_point['fdminf'],
    #               color=style['color'], s=100, zorder=5,
     #              marker='o', edgecolor='black', linewidths=1)
# encontrar fdminf más cercano al tiempo q25snap_val
    fdminf_at_q25 = sat.iloc[(sat['snaptkinfsnap'] - q25snap_val).abs().argsort()[:1]]['fdminf'].values[0]
    ax.scatter(q25snap_val, fdminf_at_q25, color=style['color'], s=120, zorder=4, marker='o', linewidths=2)
    fdminf_at_q75 = sat.iloc[(sat['snaptkinfsnap'] - q75snap_val).abs().argsort()[:1]]['fdminf'].values[0]
    ax.scatter(q75snap_val, fdminf_at_q75, color=style['color'], s=120, zorder=4, marker='o', linewidths=2)

    ax.annotate(
        f'rperi={rperi_val:.3f}',
        xy=(snapperiREAL, fdminf_at_peri),
        xytext=(snapperiREAL + offset[0], fdminf_at_peri + offset[1]),  # <-- offset
        fontsize=10,
        color=style['color'],
        arrowprops=dict(arrowstyle='->', color=style['color'], lw=1.2)
    )

ax.axhline(0.5, color='black', linestyle=':', linewidth=0.9)
ax.axhline(0.75, color='black', linestyle=':', linewidth=0.9)
ax.axhline(0.25, color='black', linestyle=':', linewidth=0.9)
ax.set_xlabel('Time since infall [snaptkinfsnap (Gyr)]', fontsize=13)
ax.set_ylabel('Mass loss since infall [fdminf ]', fontsize=13)
ax.set_title('Líneas evolutivas', fontsize=13)
ax.legend(fontsize=9, framealpha=0.9, ncol=2)
ax.set_facecolor('#f0f0f0')   # fondo gris como el grafico de referencia
fig.patch.set_facecolor('white')
#plt.xlim(0.3,0.6)
#plt.ylim(0.7,0.8)
# grid estilo referencia
ax.yaxis.grid(True, linestyle='--', color='white', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('evolutionary_styled.pdf', dpi=300)
plt.show()


# Acabo de arreglar en el error en la marcacion de los halfsnap. Ahora se marcan todos *DESPUES* de que pasen .75,.5 y .25. Así se asegura uno de que pasó. Además, que se marque solo el primero. Tenía la duda de porque no ocurría con halfsnap, pero supongo que es por la forma en que se asigna el valor con la menor distancia. De esa forma el más cercano a 0.5 o 0.75 era la segunda pasada. Habiendo hecho esto, ahora descubrí que hay lineas evolutivas que se pasan del punto y por mucho. Por lo que hice una nueva columna que recopile la distancia en y de los valores, ya que hay lineas que tienen marcas muy cerca de su objetivo y otras que no, supongo por el hecho de que algunas pierden masa mucho más rapidamente asi que la simulacion no alcanza a plotear esos puntos, y los marca más abajo. Plotee eso en funcion del valor de halfsnap y q25; encontre que hay un limite en el que para valores bajos de distancia, (es decir, cuando la simulacion si puede plotear puntos cerca de la marca, lo que se traduce a su vez en que la perdida de masa por step de la simulacion es baja), no hay preferencia, y los valores de halfsnap o el que sea pueden tomar valores altos o bajos. El promedio era alrededor de los bajos, ya que seguramente hay más valores, en general, la mayoría de los datos estaban cerca del 0,0. Supongo por que hay más datos, y a mayor datos, se pierden esos puntos(comparando con q25). Además, encontre que para valores bajos de halfsnap la distribucion se reparte mucho más, y aparecen valores altos de distancia, por lo que supongo que cuando la perdida de masa es muy repentina, es más probable que la perdida de masa en ese punto y el siguiente sea muy rapida y las distancias aumentan. Al final en el grafico se puede ver una distribucion inversa tipo 1/x, donde no hay ningun valor en el centro ni superior derecho del grafico. Habiendo hecho esto, tambien plotee los colores

# ### Mclinf

# In[44]:


maskperiHigh = df['mclinf'] > np.quantile(df['mclinf'], 0.9)
maskperiLow  = df['mclinf'] < np.quantile(df['mclinf'], 0.1)

df_periLow  = df[maskperiLow].reset_index(drop=True)
df_periHigh = df[maskperiHigh].reset_index(drop=True)
satelitesLow = df_periLow['treeidsat'].unique()
satelitesHigh = df_periHigh['treeidsat'].unique()

# ── lista de satelites a mostrar ──────────────────────────────────────────────
sat_ids = [
    satelitesLow[0],
    satelitesLow[1],
    satelitesLow[2],
    satelitesHigh[0],
    satelitesHigh[1],
    satelitesHigh[2]
]
fig, ax = plt.subplots(figsize=(10, 5))

# linestyles inspirados en el grafico adjunto
styles = [
    {'color': 'steelblue',   'linestyle': '-',              'linewidth': 2},
    {'color': 'dodgerblue',  'linestyle': '--',             'linewidth': 1.5},
    {'color': 'royalblue',   'linestyle': '-.',             'linewidth': 1.5},
    {'color': 'tomato',      'linestyle': '-',              'linewidth': 2},
    {'color': 'firebrick',   'linestyle': '--',             'linewidth': 1.5},
    {'color': 'salmon',      'linestyle': (0, (5, 2, 1, 2)),'linewidth': 1.5},
]
labels = ['Low peri 1', 'Low peri 2', 'Low peri 3',
          'High peri 1', 'High peri 2', 'High peri 3']

# (dx, dy) respecto al punto de snapperi — ajusta a mano
arrow_offsets = [
    ( 0.3,  0.01),  # Low peri 1
    (-.8, -0.05),  # Low peri 2
    (-1,  0),  # Low peri 3
    ( 0.3,  0.15),  # High peri 1
    ( 0.3, 0),  # High peri 2
    (-0.5, -0.15),  # High peri 3
]
mask= df['fdminf'] <= 0.5
for sat_id, style, label, offset in zip(sat_ids, styles, labels, arrow_offsets):
    sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')

    snapperiREAL = sat['snapperi'].iloc[0] - sat['snapinf'].iloc[0]
    rperi_val    = sat['rperi'].iloc[0]
    halfsnap_val = sat['50%mass'].iloc[0]
    q25snap_val = sat['25%mass'].iloc[0]
    q75snap_val = sat['75%mass'].iloc[0]

    ax.plot(sat['snaptkinfsnap'], sat['fdminf'], label=label, **style)
    fdminf_at_half = sat.iloc[(sat['snaptkinfsnap'] - halfsnap_val).abs().argsort()[:1]]['fdminf'].values[0]
    ax.scatter(halfsnap_val, fdminf_at_half, color=style['color'], s=120, zorder=4, marker='x', linewidths=2)

    fdminf_at_peri = sat.iloc[
        (sat['snaptkinfsnap'] - snapperiREAL).abs().argsort()[:1]
    ]['fdminf'].values[0]

    ax.scatter(snapperiREAL, fdminf_at_peri, color=style['color'], s=120, zorder=4, marker='|', linewidths=2)
    # punto final solo si cumple la mask
    #last_point = sat.iloc[-1]
    #if mask.loc[last_point.name]:
    #    ax.scatter(last_point['snaptkinfsnap'], last_point['fdminf'],
    #               color=style['color'], s=100, zorder=5,
     #              marker='o', edgecolor='black', linewidths=1)
# encontrar fdminf más cercano al tiempo q25snap_val
    fdminf_at_q25 = sat.iloc[(sat['snaptkinfsnap'] - q25snap_val).abs().argsort()[:1]]['fdminf'].values[0]
    ax.scatter(q25snap_val, fdminf_at_q25, color=style['color'], s=120, zorder=4, marker='o', linewidths=2)
    fdminf_at_q75 = sat.iloc[(sat['snaptkinfsnap'] - q75snap_val).abs().argsort()[:1]]['fdminf'].values[0]
    ax.scatter(q75snap_val, fdminf_at_q75, color=style['color'], s=120, zorder=4, marker='o', linewidths=2)

    # ax.annotate(
    #     f'rperi={rperi_val:.3f}',
    #     xy=(snapperiREAL, fdminf_at_peri),
    #     xytext=(snapperiREAL + offset[0], fdminf_at_peri + offset[1]),  # <-- offset
    #     fontsize=10,
    #     color=style['color'],
    #     arrowprops=dict(arrowstyle='->', color=style['color'], lw=1.2)
    # )

ax.axhline(0.5, color='black', linestyle=':', linewidth=0.9)
ax.axhline(0.75, color='black', linestyle=':', linewidth=0.9)
ax.axhline(0.25, color='black', linestyle=':', linewidth=0.9)
ax.set_xlabel('Time since infall [snaptkinfsnap (Gyr)]', fontsize=13)
ax.set_ylabel('Mass loss since infall [fdminf ]', fontsize=13)
ax.set_title('Líneas evolutivas', fontsize=13)
#ax.legend(fontsize=9, framealpha=0.9, ncol=2)
ax.set_facecolor('#f0f0f0')   # fondo gris como el grafico de referencia
fig.patch.set_facecolor('white')
#plt.xlim(0.3,0.6)
#plt.ylim(0.7,0.8)
# grid estilo referencia
# ... (todo tu código de plot, scatter y líneas hasta ax.set_axisbelow(True)) ...

# Crear el cuadro de zoom (inset)
# ax.inset_axes([x_origin, y_origin, width, height]) en coordenadas relativas (0 a 1)
ax_zoom = ax.inset_axes([0.55, 0.55, 0.4, 0.4])  # Posición: centro-derecha superior

# 1. Re-plotear las líneas en el zoom (necesario porque el inset no hereda el contenido automáticamente)
for sat_id, style, label, offset in zip(sat_ids, styles, labels, arrow_offsets):
    sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
    # Solo plotear en el zoom
    ax_zoom.plot(sat['snaptkinfsnap'], sat['fdminf'], **style) 

    # Re-añadir los marcadores en el zoom (opcional, si quieres que se vean dentro)
    # ... (puedes copiar aquí la lógica de los scatter si los necesitas visibles en el zoom) ...

# 2. Definir los límites del zoom (TU ZOOM SOLICITADO)
ax_zoom.set_xlim(0, 2)
ax_zoom.set_ylim(0.5, 2.3)  # Nota: Si tus datos máximos son ~1.0, verás espacio vacío arriba.

# 3. Estilar el zoom para que parezca un recuadro insertado
ax_zoom.spines['top'].set_visible(True)   # Borde superior visible
ax_zoom.spines['right'].set_visible(True) # Borde derecho visible
ax_zoom.spines['bottom'].set_visible(True)
ax_zoom.spines['left'].set_visible(True)
ax_zoom.set_facecolor('white')            # Fondo blanco para contraste
ax_zoom.grid(False)                       # Opcional: quitar grid dentro del zoom para limpieza

# Opcional: Dibujar líneas conectoras entre el marco del zoom y la región que amplía
ax.indicate_inset_zoom(ax_zoom, edgecolor="black", linewidth=1.2, linestyle='--')

# Asegurar que el grid y fondo principal se mantienen
ax.yaxis.grid(True, linestyle='--', color='white', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('evolutionary_styled_with_zoom.pdf', dpi=300)
plt.show()   


# ### Plotear evolucion de cada variable

# In[45]:


import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

discrimin = ['rperi', 'massinf', 'snapinf', 'dist_half', 'vperpinf']

fig, axes = plt.subplots(len(discrimin), 1, figsize=(12, 14), sharex=True)

font_scale = 1.4

for row, discri in enumerate(discrimin):
    ax = axes[row]

    if discri not in df.columns or df[discri].isna().all():
        ax.text(0.5, 0.5, f'Datos no disponibles para {discri}',
                transform=ax.transAxes, ha='center', va='center', fontsize=14)
        continue

    q3  = np.quantile(df[discri].dropna(), 0.3)
    q7  = np.quantile(df[discri].dropna(), 0.7)

    maskHigh = df[discri] > q7
    maskLow  = df[discri] < q3
    maskMid  = ~maskHigh & ~maskLow

    # ── density plot para todos los satelites ────────────────────────────────
    for mask_group, color, alpha, label in [
        (maskMid,  'gray',       0.3, 'Mid'),
        (maskLow,  'steelblue',  0.5, f'Low {discri} (< Q30)'),
        (maskHigh, 'tomato',     0.5, f'High {discri} (> Q70)'),
    ]:
        group_sats = df[mask_group]['treeidsat'].unique()
        first_label = True
        for sat_id in group_sats:
            sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
            if sat.empty:
                continue
            if np.max(sat['fdminf']) <= 1:
                ax.plot(sat['snaptkinfsnap'], sat['fdminf'],
                        color=color, alpha=alpha, linewidth=0.1,
                        label=label if first_label else None)
                first_label = False

    # ── mediana por grupo ─────────────────────────────────────────────────────
    for mask_group, color, ls in [
        (maskLow,  'steelblue', '--'),
        (maskHigh, 'tomato',    '--'),
    ]:
        group_df = df[mask_group]
        bins = np.linspace(group_df['snaptkinfsnap'].min(),
                           group_df['snaptkinfsnap'].max(), 20)
        bin_centers, medians = [], []
        for j in range(len(bins) - 1):
            b_mask = (group_df['snaptkinfsnap'] >= bins[j]) & \
                     (group_df['snaptkinfsnap'] <  bins[j+1])
            subset = group_df.loc[b_mask, 'fdminf']
            if len(subset) > 3:
                bin_centers.append((bins[j] + bins[j+1]) / 2)
                medians.append(subset.median())
        ax.plot(bin_centers, medians, color=color, linewidth=5.5,
                linestyle=ls, zorder=5)

    ax.axhline(0.5, color='black', linestyle=':', linewidth=0.9)
    ax.set_ylabel('fdminf', fontsize=11 * font_scale)
    ax.set_title(f'Evolutionary lines - {discri.upper()}', fontsize=12 * font_scale, fontweight='bold')
    ax.set_facecolor('#f0f0f0')
    ax.yaxis.grid(True, linestyle='-', color='white', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9 * font_scale)
    ax.set_yticks([0.25, 0.5, 0.75, 1])
    ax.legend(fontsize=8 * font_scale, loc='upper right', ncol=2)

axes[-1].set_xlabel('Time since infall [snaptkinfsnap (Gyr)]', fontsize=11 * font_scale)
fig.patch.set_facecolor('white')
plt.tight_layout()
plt.savefig('evolutionary_density.pdf', dpi=300, bbox_inches='tight')
plt.show()


# ## Evolucion de las distribuciones de snapinf.

# In[46]:


import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.animation import FuncAnimation

discri = 'snapinf'

# cuantiles continuos de 0.05 a 0.495
quantile_values = np.arange(0.05, 0.50, 0.01)

fig, ax = plt.subplots(figsize=(12, 6))
ax.set_facecolor('#f0f0f0')
fig.patch.set_facecolor('white')

# ── plot de fondo: todas las lineas en gris ───────────────────────────────────
for sat_id in df['treeidsat'].unique():
    sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
    if sat.empty or np.max(sat['fdminf']) > 1:
        continue
    ax.plot(sat['snaptkinfsnap'], sat['fdminf'],
            color='gray', alpha=0.08, linewidth=0.3, zorder=1)

ax.axhline(0.5, color='black', linestyle=':', linewidth=0.9, zorder=2)
ax.set_ylabel('fdminf', fontsize=14)
ax.set_xlabel('Time since infall [snaptkinfsnap (Gyr)]', fontsize=14)
ax.set_yticks([0.25, 0.5, 0.75, 1])
ax.yaxis.grid(True, linestyle='-', color='white', linewidth=0.8)
ax.set_axisbelow(True)

# ── elementos animados ────────────────────────────────────────────────────────
line_low,  = ax.plot([], [], color='steelblue', linewidth=4, linestyle='--', zorder=5)
line_high, = ax.plot([], [], color='tomato',    linewidth=4, linestyle='--', zorder=5)

fill_low  = ax.fill_between([], [], [], color='steelblue', alpha=0.2, zorder=4)
fill_high = ax.fill_between([], [], [], color='tomato',    alpha=0.2, zorder=4)

vline_low  = ax.axvline(0, color='steelblue', linewidth=1.5, linestyle='-', alpha=0.7)
vline_high = ax.axvline(0, color='tomato',    linewidth=1.5, linestyle='-', alpha=0.7)

title = ax.set_title('', fontsize=14, fontweight='bold')

def compute_median_line(mask_group):
    group_df = df[mask_group]
    if len(group_df) < 10:
        return [], []
    bins = np.linspace(group_df['snaptkinfsnap'].min(),
                       group_df['snaptkinfsnap'].max(), 20)
    bin_centers, medians = [], []
    for j in range(len(bins) - 1):
        b_mask = (group_df['snaptkinfsnap'] >= bins[j]) & \
                 (group_df['snaptkinfsnap'] <  bins[j+1])
        subset = group_df.loc[b_mask, 'fdminf']
        if len(subset) > 3:
            bin_centers.append((bins[j] + bins[j+1]) / 2)
            medians.append(subset.median())
    return bin_centers, medians

def update(frame):
    global fill_low, fill_high

    qlow  = quantile_values[frame]
    qhigh = 1 - qlow

    q_low_val  = np.quantile(df[discri].dropna(), qlow)
    q_high_val = np.quantile(df[discri].dropna(), qhigh)

    maskLow  = df[discri] <  q_low_val
    maskHigh = df[discri] >= q_high_val

    # medianas
    xL, yL = compute_median_line(maskLow)
    xH, yH = compute_median_line(maskHigh)
    line_low.set_data(xL, yL)
    line_high.set_data(xH, yH)

    # KDE
    for mask_group, color in [(maskLow, 'steelblue'), (maskHigh, 'tomato')]:
        vals = df[mask_group]['snaptkinfsnap'].dropna().values
        if len(vals) > 5:
            kde = gaussian_kde(vals, bw_method=0.3)
            x_range  = np.linspace(vals.min(), vals.max(), 300)
            kde_vals = kde(x_range)
            kde_scaled = 0.25 * kde_vals / kde_vals.max()
            if color == 'steelblue':
                fill_low.remove()
                fill_low  = ax.fill_between(x_range, 0, kde_scaled,
                                            color=color, alpha=0.25, zorder=4)
                vline_low.set_xdata([np.median(vals), np.median(vals)])
            else:
                fill_high.remove()
                fill_high = ax.fill_between(x_range, 0, kde_scaled,
                                            color=color, alpha=0.25, zorder=4)
                vline_high.set_xdata([np.median(vals), np.median(vals)])

    title.set_text(f'{discri.upper()} — Q{int(qlow*100)} vs Q{int(qhigh*100)}')
    return line_low, line_high, vline_low, vline_high, title

anim = FuncAnimation(fig, update, frames=len(quantile_values),
                     interval=120, blit=False)

anim.save(f'evolutionary_{discri}_animated.gif', writer='pillow', fps=8, dpi=120)
plt.show()


# In[47]:


# Sintaxis: !manim [opciones] [archivo] [NombreDeLaClase]
#!manim -pqh --fps 60 manim.py EvolutionaryAnimation


# Plotee estos graficos de la evolucion de cada satelite y los sume para obtener la mediana. Haciendo esto, descubrí que a medida que bajo los limites para discriminar entre valores altos y bajos de la variable snap inf, descubrí que los valores extremos de snapinf; los más altos tienen una evolucion promedio de 1 Gyr, mientras que los más bajos tienen una evolucion promedio de el triple de larga, como 4.5. Esto me indica que:
# 
# 1.- Los valores de snapinf estan inversos. A mayor valor, el objeto cayó en una parte temprana del universo.
# 2.- Los objetos al caer tan pronto, afecta cuan rapido evolucionan y eso causa una perdida mayor de masa o, a lo mucho, una interaccion más volatil de tidal forces que destruyen el objeto.
# 3.- El disminuir el limite para la discriminacion entre alto y bajo hace que los objetos obtengan mas datos del otro, por eso se acercan las medianas.

# In[48]:


import matplotlib.pyplot as plt
import numpy as np

discrim = ['mclinf','vperpinf','rperi','infsnapU']  # <-- cambia solo esto

quantile_pairs = [
    (0.1, 0.9),
    (0.3, 0.7),
    (0.5, 0.5),
]
for discri in discrim:
    fig, axes = plt.subplots(len(quantile_pairs), 1, figsize=(12, 14), sharex=True)
    font_scale = 1.4

    for row, (qlow, qhigh) in enumerate(quantile_pairs):
        ax = axes[row]

        q_low_val  = np.quantile(df[discri].dropna(), qlow)
        q_high_val = np.quantile(df[discri].dropna(), qhigh)

        maskHigh = df[discri] >= q_high_val
        maskLow  = df[discri] < q_low_val
        maskMid  = ~maskHigh & ~maskLow

        for mask_group, color, alpha, label in [
            (maskMid,  'gray',      0.15, 'Mid'),
            (maskLow,  'steelblue', 0.4,  f'Low (< Q{int(qlow*100)})'),
            (maskHigh, 'tomato',    0.4,  f'High (> Q{int(qhigh*100)})'),
        ]:
            group_sats = df[mask_group]['treeidsat'].unique()
            first_label = True
            for sat_id in group_sats:
                sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
                if sat.empty or np.max(sat['fdminf']) > 1:
                    continue
                ax.plot(sat['snaptkinfsnap'], sat['fdminf'],
                        color=color, alpha=alpha, linewidth=0.1,
                        label=label if first_label else None)
                first_label = False

        # mediana por grupo
        for mask_group, color, ls in [
            (maskLow,  'steelblue', '--'),
            (maskHigh, 'tomato',    '--'),
        ]:
            group_df = df[mask_group]
            bins = np.linspace(group_df['snaptkinfsnap'].min(),
                            group_df['snaptkinfsnap'].max(), 20)
            bin_centers, medians = [], []
            for j in range(len(bins) - 1):
                b_mask = (group_df['snaptkinfsnap'] >= bins[j]) & \
                        (group_df['snaptkinfsnap'] <  bins[j+1])
                subset = group_df.loc[b_mask, 'fdminf']
                if len(subset) > 3:
                    bin_centers.append((bins[j] + bins[j+1]) / 2)
                    medians.append(subset.median())
            ax.plot(bin_centers, medians, color=color, linewidth=5.5,
                    linestyle=ls, zorder=5)
        from scipy.stats import gaussian_kde

        for mask_group, color, label in [
            (maskLow,  'steelblue', f'Low (< Q{int(qlow*100)})'),
            (maskHigh, 'tomato',    f'High (> Q{int(qhigh*100)})'),
        ]:
            vals = df[mask_group]['snaptkinfsnap'].dropna().values
            if len(vals) < 5:
                continue

            # KDE
            kde  = gaussian_kde(vals, bw_method=0.3)
            x_range = np.linspace(vals.min(), vals.max(), 300)
            kde_vals = kde(x_range)

            # escalar el kde para que quepa en el eje y (0 a 0.3)
            kde_scaled = 0.3 * kde_vals / kde_vals.max()

            ax.plot(x_range, kde_scaled, color=color, linewidth=2, zorder=6)
            ax.fill_between(x_range, 0, kde_scaled, color=color, alpha=0.15, zorder=5)

            # mediana
            median_val = np.median(vals)
            ax.axvline(median_val, color=color, linewidth=2,
                    linestyle='--', zorder=7,
                    label=f'Median {label}: {median_val:.2f}')

            # outliers (fuera de 1.5 IQR)
            q25_v, q75_v = np.percentile(vals, 25), np.percentile(vals, 75)
            iqr = q75_v - q25_v
            outliers = vals[(vals < q25_v - 1.5*iqr) | (vals > q75_v + 1.5*iqr)]
            if len(outliers) > 0:
                ax.scatter(outliers, np.zeros_like(outliers) + 0.02,
                        color=color, s=40, zorder=8, marker='x',
                        label=f'Outliers {label}: {len(outliers)}')
        ax.axhline(0.5, color='black', linestyle=':', linewidth=0.9)
        ax.set_ylabel('fdminf', fontsize=11 * font_scale)
        ax.set_title(f'{discri.upper()} — Q{int(qlow*100)} vs Q{int(qhigh*100)}',
                    fontsize=12 * font_scale, fontweight='bold')
        ax.set_facecolor('#f0f0f0')
        ax.yaxis.grid(True, linestyle='-', color='white', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9 * font_scale)
        ax.set_yticks([0.25, 0.5, 0.75, 1])
        ax.legend(fontsize=8 * font_scale, loc='upper right', ncol=2)

    axes[-1].set_xlabel('Time since infall [snaptkinfsnap (Gyr)]', fontsize=11 * font_scale)
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.savefig(f'evolutionary_{discri}_quantiles.pdf', dpi=300, bbox_inches='tight')
    plt.show()


# ## Scatters de rperi, snapinf, mratinf, halfsnap, halfsnapperi

# In[49]:


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def make_scatter(ax,x_var, y_var, y_label, df_s, size_var, color_var, palette, size_labels_dict):
    # Nota: size_labels_dict se usa solo para 'size_order' si es necesario, 
    # pero 'sizes' se define explícitamente abajo.

    sns.scatterplot(
        x=df_s[x_var],
        y=df_s[y_var],
        hue=df_s[color_var],       # Esta columna ya tiene los nombres largos renombrados
        palette=palette,           # Las claves deben coincidir EXACTAMENTE con df_s[color_var]
        size=df_s[size_var],       # Esta columna ya tiene los nombres largos renombrados
        size_order=list(size_labels_dict.values()), 
        sizes={
            list(size_labels_dict.values())[0]: 20,
            list(size_labels_dict.values())[1]: 60,
            list(size_labels_dict.values())[2]: 150
        },
        ax=ax,
        legend=True
    )
    ax.set_xlabel(x_var, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)

# ── preparar datos ────────────────────────────────────────────────────────────
size_var  = 'massinf'
color_var = 'rperi'

n = len(df_sat)
idx   = np.random.choice(df_sat.index, n, replace=False)
df_s  = df_sat.loc[idx].copy()

# 1. Crear categorías
df_s[f'{size_var}_cat'] = pd.qcut(df_s[size_var], q=3, duplicates='drop')
df_s[f'{color_var}_cat'] = pd.qcut(df_s[color_var], q=3, duplicates='drop')

# 2. Renombrar columnas ANTES de crear etiquetas y paletas
df_s = df_s.rename(columns={
    f'{color_var}_cat': 'Tiempo de Infall [snapinf]',
    f'{size_var}_cat' : 'Velocidad perperdicular al caer [vperpinf]',
})

# Nombres reales de las columnas tras el renombrado
size_col_name = 'Velocidad perperdicular al caer [vperpinf]'
color_col_name = 'Tiempo de Infall [snapinf]'

# 3. Obtener los valores únicos exactos (categorías) que están AHORA en el DataFrame
unique_sizes = df_s[size_col_name].cat.categories.tolist()
unique_colors = df_s[color_col_name].cat.categories.tolist()

# Crear etiquetas legibles (opcional, si quieres mostrar rangos en la leyenda)
# Si prefieres los rangos automáticos de qcut, puedes saltar este paso y usar unique_colors directamente.
# Pero para mantener tu estilo de "Low (x-y)", reconstruimos los labels basados en los bordes originales.
# Sin embargo, lo más robusto es mapear directamente las categorías existentes.

# Opción A: Usar las categorías tal cual (más seguro)
size_labels = {cat: cat for cat in unique_sizes} 
color_labels = {cat: cat for cat in unique_colors}

# Opción B: Si quieres forzar el formato "Low (x-y)", debes asegurarte de que la clave del diccionario
# sea EXACTAMENTE igual a lo que hay en df_s. 
# Dado que usaste qcut directo en el rename, df_s tiene los intervalos (Intervalo(...)).
# Vamos a asumir que quieres usar los intervalos como claves.

# Construir palette basándose en las categorías REALES del dataframe
palette = {
    unique_colors[0]: 'steelblue',
    unique_colors[1]: 'green',
    unique_colors[2]: 'tomato',
}

# Asegurar que size_labels tenga las claves correctas para size_order
size_labels = {cat: cat for cat in unique_sizes}

# ── plot lado a lado ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(22, 6))

make_scatter(
    axes[0], 'dist_half',
    '50%mass', 
    'halfsnap (Gyr)', 
    df_s, 
    size_col_name, 
    color_col_name, 
    palette, 
    size_labels
)

make_scatter(
    axes[1], 'dist_q75',
    '75%mass', 
    'q25snap (Gyr)', 
    df_s, 
    size_col_name, 
    color_col_name, 
    palette, 
    size_labels
)

# Leyenda
if axes[0].get_legend():
    axes[0].get_legend().remove()

# Ajustar leyenda del segundo plot
legend = axes[1].get_legend()
if legend:
    legend.set_bbox_to_anchor((1.05, 1))
    legend.set_loc('upper left')
 #   legend.set_fontsize(9)

# ANN_X = 0
# ANN_Y = 0
# axes[1].annotate(
#     "",
#     xy=(ANN_X + .25, ANN_Y+7),
#     xytext=(ANN_X, ANN_Y),
#     arrowprops=dict(
#         arrowstyle="->",
#         color="#000000",
#         lw=1.6,
#         connectionstyle="arc3,rad=-0.2"
#     ),
#     annotation_clip=False,
# )

# axes[1].text(
#     ANN_X, ANN_Y + 6,
#     "Condición?",
#     color="#000000", fontsize=20, va="bottom",
#     fontstyle="italic",
# )

plt.suptitle(f'size={size_var} | color={color_var}', fontsize=13)
plt.tight_layout()
plt.savefig('scatter_side_by_side.pdf', dpi=300, bbox_inches='tight')
plt.show()   


# # Modelo random forest

# In[50]:


mask = df_sat['75%mass'].notna()
df_s=df_sat[mask]
feat3=['vradinf', 'massinf', 'mratInf1']

X = np.array([df_s['vradinf'], df_s['rperi'], df_s['mratInf1']]).T
y = df_s['75%mass']

splitter = GroupShuffleSplit(test_size=.20, n_splits=10, random_state = 7)
split = splitter.split(df_s, groups=df_s['treeidhost'])
train_inds, test_inds = next(split)

train = df_s.iloc[train_inds]
test = df_s.iloc[test_inds]
X_train=train[['vradinf', 'rperi', 'mratInf1']]
y_train=train['75%mass']



X_test=test[['vradinf', 'rperi', 'mratInf1']]
y_test=test['75%mass']


#-------------------------De la pagina de Sci-kit learn

RFregr = RandomForestRegressor(criterion='absolute_error',n_estimators=100,max_depth=8, random_state=5)
RFregr.fit(X_train, y_train)
y_pred = RFregr.predict(X_test)

mae=np.mean(np.abs(y_test - y_pred))
std=np.std(np.abs(y_test - y_pred))
r2=r2_score(y_test, y_pred)
print(f'MAE: {mae:.2f} Gyr')
print(f'Std: {std:.2f}')
print(f'R2: {r2:.2f}') # But  means moderately low variance.


# In[ ]:


import seaborn as sns
import matplotlib.pyplot as plt

sns.jointplot(x=y_test,y=y_test-y_pred,kind='scatter',hue=X_test['mratInf1'],palette='viridis',height=8, s=100, edgecolor='black', linewidth=0.5)
plt.plot([0, y_test.max()],
         [0, 0 ],
         'r--')
plt.xlabel('Predicted Half Snap (Myr)')
plt.ylabel('Residuals')
#plt.xlim(0, y_test.max())
#plt.ylim(-2, 3)

sns.jointplot(x=X_test['mratInf1'],y=y_test-y_pred,kind='scatter',hue=X_test['mratInf1'],palette='viridis',height=8, s=100, edgecolor='black', linewidth=0.5)
plt.plot([0, y_test.max()],
         [0, 0 ],
         'r--')
plt.xlabel('Predicted Half Snap (Myr)')
plt.ylabel('Residuals')
plt.xlim(-4, 0)
#plt.ylim(-2, 3)

sns.jointplot(x=X_test['vradinf'],y=y_test-y_pred,kind='scatter',hue=X_test['mratInf1'],palette='viridis',height=8, s=100, edgecolor='black', linewidth=0.5)
plt.plot([0, y_test.max()],
         [0, 0 ],
         'r--')
plt.xlabel('Predicted Half Snap (Myr)')
plt.ylabel('Residuals')
plt.xlim(0, 2)
#plt.ylim(-2, 3)

sns.jointplot(x=X_test['rperi'],y=y_test-y_pred,kind='scatter',hue=X_test['mratInf1'],palette='viridis',height=8, s=100, edgecolor='black', linewidth=0.5)
plt.plot([0, y_test.max()],
         [0, 0 ],
         'r--')
plt.xlabel('Predicted Half Snap (Myr)')
plt.ylabel('Residuals')
plt.xlim(0, 1)
#plt.ylim(-2, 3)


from sklearn import set_config
set_config(enable_metadata_routing=False)

from sklearn.model_selection import GroupKFold, cross_validate

cv = GroupKFold(n_splits=10)
groups = df_s['treeidhost']

results = cross_validate(
    RFregr, X, y,
    cv=cv,
    groups=groups,
    scoring='neg_mean_absolute_error',
    return_train_score=True,
    n_jobs=-1
)

resultSat1 = pd.DataFrame(results)
print(f"\nMAE medio: {-resultSat1['test_score'].mean():.4f} ± {resultSat1['test_score'].std():.4f} Gyr")


plt.text(3  , -1.4, f"$r^2$: {r2:.2f}")
plt.text(3  , -1.6, f"$\mu_\epsilon$: {mae.mean():.2f}")
plt.text(3. , -1.8, f"\nMAE de CV: {-resultSat1['test_score'].mean():.2f} ± {resultSat1['test_score'].std():.2f} Gyr")
plt.savefig('images/Res_RF_3feat.png',dpi=300)
plt.show()


# In[ ]:


all_features = ['vradinf', 'rperi', 'mratInf1','massinf', 'mclinf','btoa','conc','tlookback_peri','scaleoflastMM']
featuresOrb = ['massinf', 'vperpinf', 'vtotinf','mclinf','mratInf1']

models = {
    'Almost all'   : all_features,
    'Orbital only'          : featuresOrb,
}

hue_vars = ['massinf', 'mratInf1','massinf']  # one per model

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

cv = GroupKFold(n_splits=10)

for ax, (name, features), hue_var in zip(axes, models.items(), hue_vars):
    mask = df_sat['halfsnap'].notna()
    df_s=df_sat[mask]
    X = df_s[features]
    y = df_s['halfsnap']


    splitter = GroupShuffleSplit(test_size=.20, n_splits=10, random_state = 7)
    split = splitter.split(df_s, groups=df_s['treeidhost'])
    train_inds, test_inds = next(split)

    train = df_s.iloc[train_inds]
    test = df_s.iloc[test_inds]
    X_train = train[features]
    y_train = train['halfsnap']
    X_test = test[features]
    y_test = test['halfsnap']
    groups = df_s['treeidhost']

    model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1,bootstrap=True)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)

    residuals = y_test.values - y_pred
    hue_vals  = X_test[hue_var].values

    results = cross_validate(
    model, X, y,
    cv=cv,
    groups=groups,
    scoring='neg_mean_absolute_error',
    return_train_score=True,
    n_jobs=-1
    )

    results= pd.DataFrame(results)

    sc = ax.scatter(
        y_test, residuals,
        c=hue_vals, cmap='mako_r',
        edgecolor='k', linewidths=0.3, s=35, alpha=0.85
    )
    ax.axhline(0, color='r', linestyle='--', linewidth=1)
    ax.set_xlabel('Predicted Half Snap (Tcross)')
    ax.set_ylabel('Residuals')
    ax.set_xlim(0, y_test.max())
    ax.set_ylim(-2, 3)
    ax.set_title(f'{name}\ncolor: {hue_var}', fontsize=18)
    ax.text(0.5, 0.14, f"MAE: {mae:.2f} t_cross",        transform=ax.transAxes, fontsize=10)
    ax.text(0.5, 0.1, f"$r^2$: {r2:.2f}",           transform=ax.transAxes, fontsize=10)
    ax.text(0.5, 0.06, f"CV: {-results['test_score'].mean():.4f} ± {results['test_score'].std():.4f} t_cross", transform=ax.transAxes, fontsize=10)
    plt.colorbar(sc, ax=ax, label=hue_var)

plt.tight_layout()
plt.savefig('images/Res_RF_3models_norm.png', dpi=300, bbox_inches='tight')
plt.show()
plt.close()


# In[ ]:


all_features = ['vradinf', 'rperi', 'mratInf1', 'massinf', 'mclinf', 'btoa', 'conc', 'tlookback_peri', 'scaleoflastMM']
featuresOrb  = ['massinf', 'vperpinf', 'vtotinf', 'mclinf', 'mratInf1']

models = {
 #   'Almost all'   : all_features,
    'Orbital only' : featuresOrb,
}

# config por fila: (target, x_axis, hue_vars, row_title)
row_configs = [
    {
        'target'    : 'halfsnap',
        'x_var'     : 'massinf',           # None = usa y_test
        'hue_vars'  : ['q25snap', 'mratInf1'],
        'row_title' : 'Target: halfsnap',
    },
    {
        'target'    : 'q25snap',
        'x_var'     : 'massinf',      # eje x del scatter
        'hue_vars'  : ['q25snap', 'mratInf1'],
        'row_title' : 'Target: q25snap',
    },    {
        'target'    : 'q75snap',
        'x_var'     : 'massinf',      # eje x del scatter
        'hue_vars'  : ['q25snap', 'mratInf1'],
        'row_title' : 'Target: q75snap',
    },
]

cv = GroupKFold(n_splits=10)
fig, axes = plt.subplots(3, 1, figsize=(12, 18))

for row, cfg in enumerate(row_configs):
    for col, (name, features) in enumerate(models.items()):

        ax      = axes[row]
        hue_var = cfg['hue_vars'][col]
        target  = cfg['target']

        mask = df_sat[target].notna()
        df_s=df_sat[mask]

        X = df_s[features]
        y = df_s[target]

        splitter = GroupShuffleSplit(test_size=.20, n_splits=10, random_state=7)
        split = splitter.split(df_s, groups=df_s['treeidhost'])
        train_inds, test_inds = next(split)

        train   = df_s.iloc[train_inds]
        test    = df_s.iloc[test_inds]
        X_train = train[features]
        y_train = train[target]
        X_test  = test[features]
        y_test  = test[target]
        groups  = df_s['treeidhost']

        model = RandomForestRegressor(n_estimators=20, max_depth=8,
                                      random_state=42, n_jobs=-1, bootstrap=True) 
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        r2        = r2_score(y_test, y_pred)
        mae       = mean_absolute_error(y_test, y_pred)
        residuals = y_test.values - y_pred
        hue_vals  = y_test.values

        results = cross_validate(model, X, y, cv=cv, groups=groups,
                                 scoring='neg_mean_absolute_error',
                                 return_train_score=True, n_jobs=-1)
        results = pd.DataFrame(results)

        # eje x: y_test o una feature
        x_vals = y_test if cfg['x_var'] is None else X_test[cfg['x_var']]
        x_label = f'Predicted {target} (gyr)' if cfg['x_var'] is None else cfg['x_var']

        sc = ax.scatter(x_vals, residuals, c=hue_vals, cmap='mako_r',
                        edgecolor='k', linewidths=0.3, s=35, alpha=0.85)
        ax.axhline(0, color='r', linestyle='--', linewidth=1)
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel('Residuals', fontsize=11)
        #ax.set_ylim(-2, 3)
        ax.set_title(f'{name} | {cfg["row_title"]}\ncolor: {hue_var}', fontsize=20)
        ax.text(0.46, 0.16, f"MAE: {mae:.2f} gyr",  transform=ax.transAxes, fontsize=18)
        ax.text(0.46, 0.10, f"$r^2$: {r2:.2f}",         transform=ax.transAxes, fontsize=18)
        ax.text(0.46, 0.04, f"CV: {-results['test_score'].mean():.4f} ± {results['test_score'].std():.4f} gyr",
                transform=ax.transAxes, fontsize=18)
        plt.colorbar(sc, ax=ax, label=hue_var)

plt.suptitle('halfsnap vs q25snap — comparación de modelos', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig('images/comparisonNone.png', dpi=300, bbox_inches='tight')
plt.show()
plt.close()


# In[ ]:





# In[ ]:


all_features = ['peritkpeaksnap','inftkpeaksnap','peakmmean','vradinf', 'rperi', 'mratInf1','infsnapU','massinf', 'mclinf','btoa','conc','tlookback_peri','scaleoflastMM','snaptkpeaksnap','fml_b4inf']
featuresOrb = ['massinf', 'vradinf','mclinf','fml_b4inf','infsnapU']

target = '75%mass'
features = featuresOrb
name = 'Orbital only'

mask = df_sat[target].notna()
df_s = df_sat[mask]

cv = GroupKFold(n_splits=10)

for fe in featuresOrb:
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    X = df_s[features]
    y = df_s[target]

    splitter = GroupShuffleSplit(test_size=.20, n_splits=10, random_state=7)
    split = splitter.split(df_s, groups=df_s['treeidhost'])
    train_inds, test_inds = next(split)

    train   = df_s.iloc[train_inds]
    test    = df_s.iloc[test_inds]
    X_train = train[features]
    y_train = train[target]
    X_test  = test[features]
    y_test  = test[target]
    groups  = df_s['treeidhost']

    model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1, bootstrap=True)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    residuals = y_test.values - y_pred
    hue_vals  = y_pred  # color = predicción

    results = cross_validate(
        model, X, y,
        cv=cv,
        groups=groups,
        scoring='neg_mean_absolute_error',
        return_train_score=True,
        n_jobs=-1
    )
    results = pd.DataFrame(results)

    sc = ax.scatter(
        X_test[fe], residuals,
        c=hue_vals, cmap='mako_r',
        edgecolor='k', linewidths=0.3, s=35, alpha=0.85
    )
    ax.axhline(0, color='r', linestyle='--', linewidth=1)
    ax.set_xlabel(fe)
    ax.set_ylabel('Residuals')
    ax.set_title(f'{name} | Target: {target}\ncolor: predicted {target}', fontsize=18)
    ax.text(0.5, 0.14, f"MAE: {mae:.2f} Gyr",  transform=ax.transAxes, fontsize=10)
    ax.text(0.5, 0.10, f"$r^2$: {r2:.2f}",         transform=ax.transAxes, fontsize=10)
    ax.text(0.5, 0.06, f"CV: {-results['test_score'].mean():.4f} ± {results['test_score'].std():.4f} Gyr",
            transform=ax.transAxes, fontsize=10)
    plt.colorbar(sc, ax=ax, label=f'Predicted {target}')

    plt.tight_layout()
    plt.savefig(f'images/Res_RF_75%mass_orbital_{fe}.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


# # LaTeX macros

# In[ ]:


resultados = [
    ("cant.Q75", q75pass),
    ("cant.Q50", q50pass),
]

with open(".build/analysis/valores.tex", "w") as f:
    for nombre, valor in resultados:
        f.write(f"\\newcommand{{\\{nombre}}}{{{valor:.3f}}}\n")


# In[ ]:


import subprocess
