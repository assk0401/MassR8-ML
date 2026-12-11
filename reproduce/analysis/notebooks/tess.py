#!/usr/bin/env python
# coding: utf-8

# # Paquetes
# 

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
from matplotlib.colors import to_rgb
import pandas as pd

from astropy.io import fits
from astropy.cosmology import Planck15
from astropy import units as u
from astropy import constants as const

from sklearn.model_selection import GroupKFold, cross_validate, learning_curve,cross_val_predict
from sklearn.metrics import mean_absolute_error, make_scorer
from sklearn.base import clone
from sklearn.utils.parallel import Parallel, delayed
from scipy.stats import gaussian_kde, bootstrap
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import scipy
import joblib
import optuna
import scienceplots
import subprocess
import os
import math
import shap
from sklearn.inspection import permutation_importance,PartialDependenceDisplay
plt.style.use(['science', 'no-latex'])  # 'no-latex' evita que scienceplots reactive LaTeX


# REVISAR SI HAY ALGUN PATRON ENTRE HOSTS DE CLUSTERS Y SUS SATELITES, tipo si el cluster es masivo y concentrado y spinea en vola los satelites son mas masivos o caen antes o lo que sea (IMPOSIBLE)
# 

# Tiempo entre infall y pericentro (tsnaptktperi)
# 

# EL tiempo que demora en caer un cumulo difiere segun el tamaño del cluster, si es pequeño demora menos.
# 

# Normalizar 75%mass,50%,25%. para mostrar variables de tiempo, snapinf, etc.
# 

# Mas spin es que fusionó mas satelites mas masivos, afectando vperp, afectando la masa y finalmente rperi.
# 

# 
# Separar entre medianas a la izq y no a la izq segun el grupo, ¿Pierde mas masa y tiene rperi mas chico? o Pierde mas masa y tiene rperi mas grande? y viceversa. Esto puede indicar efectos secundarios en como evoluciona pero no directamente a la perdida de masa. En tales variables tal vez acotar en grupos que SI afecten la masa, como un snapinf alto o conc alta o vperp bajo, etc. Para mostrar en scatter que el grupo en EFECTO se acota.
# 
# 

# Explicar la definicion de Low y High claramente en diapos y el texto
# 

# Resumen con las variables mas significativas, (vperp obvio pero despues las otras), y las que tienen una relacion con rperi mostrarlas y categorizarlas, incluyendo las que notienen ninguna relacion o efecto en la masa.
# 

# Poder acotar la poblacion de satelites a traves de varias variables (dejar solo masivos, early infall, etc.), y mostrarla en un scatter puede agudizar el efecto de correlacion entre rperi y time to 75%mass
# 

# ¿Que parametro de RF sirve para el problema? ¿Que feature sirve?
# 

# Categorizar los features cada uno si tiene relacion o si tiene efecto, etc. Mostrar parametros que use y que ocurre con cada uno. Mostrar el feature importance, el modelo como funciona con cada parametro, empezar con un arbol. Crear preguntas en cada seccion de la presentacion, lo que nos llevó a hacer cada cosa. 
# 
# - ¿Se puede predecir la perdida de masa?
# - ¿Como creamos una variable representativa de la perdida de masa? ¿Que opciones tenemos?
# - ¿Como interactua nuestra variable con los datos y los efectos fisicos? ¿Que representa mas perdida de masa, como visualizarlo? ¿Vperp o rperi?
# - ¿Hay variable nueva aparte de rperi o vperp que afecte la masa o que afecte rperi?
# - ¿Cual variable sirve más para los modelos de predicción? ¿Hay que separar las variables en fisico y predictivo? ¿Cual puede indicar más perdida de masa?
# - ¿Podemos utilizar RF? ¿Un solo arbol? ¿Que fold utilizar? ¿Como evitar data leakage? ¿Como evitar relaciones entre variables?
# 

# Mucho texto, falta mas figuras explicativas/dibujos a mano de los objetos fisicos
# 

# Justificar las diferencias con el dato
# 

# Añadir los contour con el target y pensasr en una hipotesis para justificar los graficos que lo expliquen. Responder las preguntas (¿Afecta al massloss el ancho? ¿La concentracion?)
# 

# Rperi solo no puede predecir, las demas variables tienen un efecto
# 

# Empezar con los dos sistemas, uno con valores orbitales y otro con todos al comienzo de la presentacion, explicando que necesitamos ver su diferencia y su posibilidad predictiva
# 

# RESPONDER QUE VARIABLES AFECTAN EL MASS LOSS
# 

# # Data Load
# 

# In[2]:


#-----------------------------------------------------------------------------#
#                                                                             |
#                              DATA LOAD                                      |
#                                                                             |
#-----------------------------------------------------------------------------#
with fits.open('datos/output_file.fits') as hdul:
    print(hdul.info())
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
if False:
    dfFULL['mratInf1'] = dfFULL['massinf'] / dfFULL['mclinf'] #Division de logaritmos
    nsats = dfFULL.groupby('treeidhost')['treeidsat'].nunique().reset_index(name='nsats')
    dfFULL = dfFULL.merge(nsats, on='treeidhost', how='left')

    #dfFULL['peakmmean'] = np.log10(dfFULL['peakmmean'])
    dfFULL['passed_above_1'] = dfFULL.groupby('treeidsat')['fdminf'].transform(lambda x: (x > 1).any())
    dfFULL['mclinf']= np.log10(dfFULL['mclinf'])
    dfFULL['mratInf1'] =np.log10(dfFULL['mratInf1'])
    dfFULL['snapinf'] = (dfFULL['snapinf']-np.max(dfFULL['snapinf']))*-1
    dfFULL['snap_inf-peri'] = (dfFULL['snapinf']-dfFULL['snapperi'])
    dfFULL['mlr8_75-50'] = dfFULL['50%massLost']- dfFULL['25%massLost'] # cuanto demora de 75% al 50% en perder la masa
    dfFULL['mlr8_50-25'] = dfFULL['75%massLost']- dfFULL['50%massLost']
    dfFULL['mlr8_75-25'] = dfFULL['75%massLost']- dfFULL['25%massLost']
    #dfFULL['fastML_75-50'] = dfFULL['50%massLost']- dfFULL['25%massLost'] # nuevo criterio que dice si la masa entre 75 y 25 va bajando o va subiendo (desde 75-50, tengoun numero, es este numero más bajo que 50-25? si es así, va perdiendo más masa mas rapido con el tiempo, si no no. (como una derivada del mass loss))
    #dfFULL['inst75'] = dfFULL['25%massLost']
    #dfFULL['instantML?'] =
    dfFULL['fastML?'] = dfFULL['mlr8_75-50'] > dfFULL['mlr8_50-25']
    dfFULL['snapperi'] = np.max(dfFULL['snapperi']) - dfFULL['snapperi'] # Dar vuelta snapperi, antes estaba mientras más grande mas temprano en el universo.
    dfFULL.rename(columns={'snap_1': 'infsnapU'}, inplace=True) #Renombrar snap_1 para que no me reten


df['btoc'] = df['btoa'] / df['ctoa']
nsats = df.groupby('treeidhost')['treeidsat'].nunique().reset_index(name='nsats')
df = df.merge(nsats, on='treeidhost', how='left')
df['snaptkperisnap'] = -1*df['snaptkperisnap'] # Así esta variable queda como más grande demora mas en llegar a peri
#df['peakmass'] = np.log10(df['peakmass'])
df['passed_above_1'] = df.groupby('treeidsat')['fdminf'].transform(lambda x: (x > 2).any())
#df['snap_inf-peri'] = (df['snapinf']-df['snapperi'])
#df['fastML_75-50'] = df['50%massLost']- df['25%massLost'] # nuevo criterio que dice si la masa entre 75 y 25 va bajando o va subiendo (desde 75-50, tengoun numero, es este numero más bajo que 50-25? si es así, va perdiendo más masa mas rapido con el tiempo, si no no. (como una derivada del mass loss))
#df['inst75'] = df['25%massLost']
#df['instantML?'] =
df.rename(columns={'snap_1': 'infsnapU'}, inplace=True) #Renombrar snap_1 para que no me reten
#df.rename(columns={'peaksnap': 'peakmass_timeInf'}, inplace=True) #Renombrar snap_1 para que no me reten
#df.rename(columns={'nsats': 'Ninfallers'}, inplace=True) #Renombrar snap_1 para que no me reten
#df.rename(columns={'SpinBullock': 'ClusterSpin_Bullock'}, inplace=True) #Renombrar snap_1 para que no me reten
#df.rename(columns={'peaksnap': 'peakmass_time'}, inplace=True) #Renombrar snap_1 para que no me reten

df_sat = df.drop_duplicates(subset='treeidsat') #TODOS LOS SNAP ESTAN EN Gyr y tambien saque los satelites que no tienen 0.5 en fdminf

##################################################################################
#                                                                                #
#                     CALCULATE R200, V200, t_cross en m y s                     #
##################################################################################
cosmo = Planck15 

# Densidad crítica actual (z=0)
rho_crit_now = cosmo.critical_density(0)

if True:
    # ── Estimar R200 desde M200 ───────────────────────────────────────────────────
    # R200 = (3 * M200 / (4 * pi * 200 * rho_crit))^(1/3)
    rho_crit = rho_crit_now.to(u.kg / u.m**3)

    df_sat['R200'] = (3 * df_sat['mclinf']*u.Msun.to(u.kg) / (4 * np.pi * 200 * rho_crit)) ** (1/3)  # Mpc
    df_sat['R200'] = df_sat['R200']
    print(df_sat['R200'][0]*u.m)
    print(df_sat['mclinf'][0]*u.Msun.to(u.kg)*u.kg)
    # ── Estimar V200 ──────────────────────────────────────────────────────────────
    G = const.G
    df_sat['V200'] = np.sqrt(G * df_sat['mclinf']*u.Msun.to(u.kg) / df_sat['R200'])
    # ── Tiempo de cruce virial ────────────────────────────────────────────────────
    print(df_sat['V200'][0]*u.m/u.s)
    df_sat['t_cross_Gyr'] = (df_sat['R200'] / df_sat['V200'])*u.s.to(u.Gyr)
    print(df_sat['t_cross_Gyr'][0]*u.s)
    print(df_sat['t_cross_Gyr'].describe())
    # ── Normalizar snap variables ─────────────────────────────────────────────────

    #snap_cols = [col for col in df_sat.columns if col in feats]

    #for col in snap_cols:
    #    df_sat[col] = df_sat[col] / df_sat['t_cross_Gyr']

    #print(df_sat[[f'{col}' for col in snap_cols]].describe())


# peakmmean finding parte del EDA, puede servir para explicar porque utilizamos desde infall
# 

# Se puede explicar el punto de los peak mass, a partir del pre-processing que ocurre debido a satellites que entran en un grupo y caen al cluster
# 

# SI el fml_b4inf es alto, puede ser debido al pre-processing 
# 

# Si demoran en caer mclinf es mas grande...
# 

# ojo con que los peakmmean bajos desaparecen rapido...
# 
# fml_b4inf y peakmmean correlacionados?
# 
# fmlb4inf la mayoria no pierde masa
# 

# In[3]:


plt.figure(figsize=(8, 5))
plt.hist(df_sat['snapinf'], bins=15)
plt.xlabel('snapinf',fontsize=17)
plt.ylabel('Frecuencia',fontsize=17)
plt.title('Distribución de snapinf',fontsize=25)
plt.show()   


# In[4]:


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

# --- Panel 1: peaksnap ---
N, bins, patches = ax1.hist(df_sat['peaksnap'], bins=16, color='steelblue')
for p in patches:
    if p.get_x() >= 0:
        p.set_facecolor('salmon')
ax1.set_xlabel('Time of peak mass since infall', fontsize=17)
ax1.set_ylabel('Satellite count', fontsize=17)
ax1.text(1.3, 300, f'Peaks after infall:\n{np.sum(df_sat["peaksnap"]>0)/len(df_sat["peaksnap"])*100:.1f}%',
         fontsize=19, color='salmon')
ax1.axvline(x=0, color='grey', linestyle='--', linewidth=1)

# --- Panel 2: sats per host ---
sats_per_host = df_sat['treeidhost'].value_counts()
ax2.hist(sats_per_host, color='steelblue', edgecolor='white')
ax2.set_xlabel('Nº of satellites per host', fontsize=17)
ax2.set_ylabel('Nº of hosts', fontsize=17)

# --- Letras A y B ---
ax1.text(0.02, 0.95, 'A', transform=ax1.transAxes, fontsize=28, fontweight='bold', va='top')
ax2.text(0.02, 0.95, 'B', transform=ax2.transAxes, fontsize=28, fontweight='bold', va='top')

plt.tight_layout()
plt.savefig('dist_peaksnap_sats_per_host.pdf', dpi=300, bbox_inches='tight')
plt.show()   


# In[5]:


sats_per_host


# In[6]:


sats_per_host.mean()


# In[7]:


np.sum(df_sat['masslostP']<0.8)/len(df_sat)


# In[8]:


plt.scatter(df_sat['rperi'],df_sat['snaptkperisnap'],s=0.1)


# In[9]:


plt.scatter(df_sat['snapinf'],df_sat['mclinf'],s=0.1)


# In[10]:


plt.figure(figsize=(8, 5))
vals = df_sat['masslostP'].dropna()
plt.hist(vals, bins=25)
plt.xlabel('masslost b4 after Peak', fontsize=17)
plt.ylabel('Frecuencia', fontsize=17)
plt.title('Distribución de masslostP', fontsize=25)
plt.show()   


# In[11]:


#!manim -pqh --fps 60 evolution_reveal.py EvolutionLinesReveal


# In[12]:


# correcto: el satelite HA PASADO 0.5 si su fdminf minimo es menor a 0.5
mask_passed = df.groupby('treeidsat')['fdminf'].min() < 0.75
q75pass=mask_passed.sum()
mask_passed = df.groupby('treeidsat')['fdminf'].min() < 0.65
q75pass=mask_passed.sum()
print(f"Satelites que pasaron 0.75: {mask_passed.sum()} / {len(mask_passed)}, es decir {mask_passed.sum()/len(mask_passed):f}%")
mask_passed = df.groupby('treeidsat')['fdminf'].min() < 0.5
q50pass=mask_passed.sum()
print(f"Satelites que pasaron 0.5: {mask_passed.sum()} / {len(mask_passed)}, es decir {mask_passed.sum()/len(mask_passed):1f}%")
mask_passed = df.groupby('treeidsat')['fdminf'].min() < 0.25
print(f"Satelites que pasaron 0.25: {mask_passed.sum()} / {len(mask_passed)}, es decir {mask_passed.sum()/len(mask_passed):1f}%")


# # EDA
# 

# ## Lineas de evolucion
# 

# In[13]:


maskperiHigh = df['rperi'] > np.quantile(df['rperi'], 0.9)
maskperiLow  = df['rperi'] < np.quantile(df['rperi'], 0.1)

df_periLow  = df[maskperiLow].reset_index(drop=True)
df_periHigh = df[maskperiHigh].reset_index(drop=True)
satelitesLow = df_periLow['treeidsat'].unique()
satelitesHigh = df_periHigh['treeidsat'].unique()

sat_ids = [
    satelitesLow[0], satelitesLow[1], satelitesLow[2],
    satelitesHigh[0], satelitesHigh[1], satelitesHigh[2]
]

fig, ax = plt.subplots(figsize=(10, 5))

styles = [
    {'color': 'steelblue',   'linestyle': '-',               'linewidth': 2},
    {'color': 'dodgerblue',  'linestyle': '--',              'linewidth': 1.5},
    {'color': 'royalblue',   'linestyle': '-.',              'linewidth': 1.5},
    {'color': 'tomato',      'linestyle': '-',               'linewidth': 2},
    {'color': 'firebrick',   'linestyle': '--',              'linewidth': 1.5},
    {'color': 'salmon',      'linestyle': (0, (5, 2, 1, 2)), 'linewidth': 1.5},
]
labels = ['Low peri 1', 'Low peri 2', 'Low peri 3',
          'High peri 1', 'High peri 2', 'High peri 3']

arrow_offsets = [
    ( 0.3,  0.01), (.8, 0.1), (-1, 0),
    ( 0.3,  0.15), ( 0.3, 0), (-0.5, -0.15),
]

# ── zoom arriba a la derecha ──────────────────────────────────────────────────
ax_zoom = ax.inset_axes([0.55, 0.38, 0.38, 0.3])  # [x, y, width, height] relativo
ax_zoom.set_xlim(0.4, 1.3)
ax_zoom.set_ylim(0.67, 0.8)
ax_zoom.set_yticks([0.75])
ax_zoom.axhline(0.75, color='black', linestyle=':', linewidth=2)
ax_zoom.set_facecolor('white')
ax_zoom.tick_params(axis='y', labelsize=20)  # cambia 11 al tamaño que quieras

ax_zoom.set_title('Zoom near 75% mass', fontsize=12, pad=2)

for sat_id, style, label, offset in zip(sat_ids, styles, labels, arrow_offsets):
    sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')

    snapperiREAL = sat['snapperi'].iloc[0] - sat['snapinf'].iloc[0]
    halfsnap_val = sat['50%massLost'].iloc[0]
    q25snap_val  = sat['75%massLost'].iloc[0]
    q75snap_val  = sat['25%massLost'].iloc[0]

    ax.plot(sat['snaptkinfsnap'], sat['fdminf'], label=label, **style)

    # 50% mass
    #if not pd.isna(halfsnap_val):
    #    fdminf_at_half = sat.iloc[(sat['snaptkinfsnap'] - halfsnap_val).abs().argsort()[:1]]['fdminf'].values[0]
    #    ax.scatter(halfsnap_val, fdminf_at_half, color=style['color'], s=120, zorder=4, marker='x', linewidths=2)


    # 25% mass
    #if not pd.isna(q25snap_val):
    #    fdminf_at_q25 = sat.iloc[(sat['snaptkinfsnap'] - q25snap_val).abs().argsort()[:1]]['fdminf'].values[0]
    #    ax.scatter(q25snap_val, fdminf_at_q25, color=style['color'], s=120, zorder=4, marker='o', linewidths=2)


    # 75% mass — también en zoom
    if not pd.isna(q75snap_val):
        fdminf_at_q75 = sat.iloc[(sat['snaptkinfsnap'] - q75snap_val).abs().argsort()[:1]]['fdminf'].values[0]
        ax.scatter(q75snap_val, fdminf_at_q75, color=style['color'], s=120, zorder=4, marker='v', linewidths=2,label='75% mass')


        # replicar en zoom
        ax_zoom.plot(sat['snaptkinfsnap'], sat['fdminf'], **style, alpha=0.9)
        ax_zoom.scatter(q75snap_val, fdminf_at_q75, color=style['color'], s=80,
                        zorder=4, marker='v', linewidths=2)

#ax.axhline(0.5,  color='black', linestyle=':', linewidth=0.9)
ax.axhline(0.75, color='black', linestyle=':', linewidth=0.9)
#ax.axhline(0.25, color='black', linestyle=':', linewidth=0.9)
ax.set_xlabel('Time since infall (Gyr)', fontsize=18)
ax.set_ylabel('% of mass since infall', fontsize=18)

ax.legend(fontsize=9, framealpha=0.9, ncol=2)
ax.set_facecolor('#f0f0f0')
fig.patch.set_facecolor('white')
ax.set_yticks([ 0.5, 0.75, 1])
ax.tick_params( labelsize=18)  # cambia 11 al tamaño que quieras
ax.yaxis.grid(True, linestyle='--', color='white', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('evolutionary_styled.pdf', dpi=300)
plt.show()


# In[14]:


styles = [
    {'color': 'steelblue',  'linestyle': '-',                'linewidth': 2},
    {'color': 'dodgerblue', 'linestyle': '--',               'linewidth': 1.5},
    {'color': 'royalblue',  'linestyle': '-.',               'linewidth': 1.5},
    {'color': 'tomato',     'linestyle': '-',                'linewidth': 2},
    {'color': 'firebrick',  'linestyle': '--',               'linewidth': 1.5},
    {'color': 'salmon',     'linestyle': (0, (5, 2, 1, 2)),  'linewidth': 1.5},
]

def select_sats(data, n_each=3, q=0.1):
    """Primeros n_each satélites con rperi en el 10% más bajo y en el 10% más alto."""
    low  = data[data['rperi'] < np.quantile(data['rperi'], q)]['treeidsat'].unique()
    high = data[data['rperi'] > np.quantile(data['rperi'], 1 - q)]['treeidsat'].unique()
    return list(low[:n_each]) + list(high[:n_each])

def plot_evolution(ax, data, title, legend_vars=('rperi', 'fml_b4inf'), legend_loc='best'):
    sat_ids = select_sats(data)

    def fmt(sat, var):
        if var in sat.columns and sat[var].notna().any():
            return f'{var} = {sat[var].iloc[0]:.3f}'
        return f'{var} = n/a'

    for sat_id, style in zip(sat_ids, styles):
        sat = data[data['treeidsat'] == sat_id].sort_values('snaptkinfsnap')

        # ── etiqueta: una entrada por variable, separadas por coma ─────────────
        lbl = ', '.join(fmt(sat, v) for v in legend_vars)

        ax.plot(sat['snaptkinfsnap'], sat['fdminf'], label=lbl, **style)

        # marcadores de 50% y 75% de masa (si la columna existe y no es NaN)
        for col, marker, frac in [('50%mass', 'x', 0.5), ('75%mass', 'o', 0.75)]:
            if col in sat.columns and sat[col].notna().any():
                t = sat[col].iloc[0]
                ax.scatter(t, frac, color=style['color'], s=120, zorder=4,
                           marker=marker, linewidths=2)

        # ── punto según snaptkpeaksnap (tiempo infall → peak) ──────────────────
        tie = 'snaptkpeaksnap'
        if tie in sat.columns and sat[tie].notna().any():
            t_peak = sat[tie].iloc[0]
            idx = (sat['snaptkinfsnap'] - t_peak).abs().idxmin()
            y_peak = sat.loc[idx, 'fdminf']
            #ax.scatter(-t_peak, y_peak, color=style['color'], s=220, zorder=6,
            #           marker='*', edgecolor='black', linewidths=1)

    for y in (0.25, 0.5, 0.75):
        ax.axhline(y, color='black', linestyle=':', linewidth=0.9)

    ax.set_ylabel('% of mass since infall', fontsize=18)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_facecolor('#f0f0f0')
    ax.set_yticks([0.25, 0.5, 0.75, 1,2,3])
    ax.tick_params(labelsize=16)
    ax.yaxis.grid(True, linestyle='--', color='white', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=15, loc=legend_loc, framealpha=0.9)
    return sat_ids

fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
fig.patch.set_facecolor('white')

ids_top = plot_evolution(ax_top, df,     'df',     legend_vars=('masslostP', 'fml_b4inf'))
ids_bot = plot_evolution(ax_bot, dfFULL, 'dfFULL', legend_vars=('masslostP', 'fml_b4inf'))

# ── mismos límites en x para ambos: unión del rango de los satélites mostrados ──
def x_range(data, ids):
    t = data.loc[data['treeidsat'].isin(ids), 'snaptkinfsnap']
    return t.min(), t.max()

lo_t, hi_t = x_range(df, ids_top)
lo_b, hi_b = x_range(dfFULL, ids_bot)
ax_bot.set_xlim(min(lo_t, lo_b), max(hi_t, hi_b))   # sharex lo propaga al panel de arriba

ax_bot.set_xlabel('Time since infall (Gyr)', fontsize=18)

plt.tight_layout()
plt.savefig('evolutionary_styled_df_vs_dfFULL.pdf', dpi=300)
plt.show()


# Segun esto, si el satelite empezó en la simulación antes, su linea de evolucion termina antes.
# 

# Descubri que los datos con tk o snaptkt en el nombre están al reves. Por lo menos eso fue el caso de 'inftkpeaksnap', el cual al multiplicar por -1 se ploteaba correctamente en las lineas de evolución ploteadas con snaptkinfsnap. Descubrí que es porque como estos tienen el cero en el punto de peak o de peri, como snaptkperisnap, eran negativos porque en la secuencia de tiempo iban -0.8,-0.7,-0.6, y como cae en -0.6, es decir, 0.6 snaps antes de peri, significa que es cuando cayó desde peri. Por lo que este ahora lo multiplique en los datos por -1 para que ahora sea directamente solo Cuanto demora hasta pericentro. Osea, que todos los objetos que tenemos tienen pericentro despues de caer.
# 

# Necesito revisar la columna 'peritkpeaksnap', no se que es, si el tiempo para llegar a peak desde peri o viceversa. En teoría, si le resto el tiempo de peri, deberia darme el tiempo de peak, pero no lo hizo. Con la misma logica, si resto cuando ocurrió peak, debería obtener cuando ocurrió peri, que es lo que quiero.
# 

# In[15]:


import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

mask = df_sat['rperi'].notna() & df_sat['25%massLost'].notna()
x = df_sat.loc[mask, 'rperi'].values
y = df_sat.loc[mask, '25%massLost'].values

x = x[:539]
y = y[:539]


# ajuste lineal y = m·x + b
m, b = np.polyfit(x, y, deg=1)
y_fit = m * x + b

# R² del ajuste
ss_res = np.sum((y - y_fit) ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
from scipy.stats import median_abs_deviation

res = y - y_fit
mae_linealFit  = np.mean(np.abs(res))
nmad_linealFit = 1.4826 * median_abs_deviation(res, scale=1)   # equivalente a la definición estándar de NMAD

r, p = pearsonr(x, y)

fig, ax = plt.subplots(figsize=(8, 6))

ax.scatter(x, y, s=30, color='steelblue', alpha=0.6, edgecolor='black', linewidths=0.4,
           label='Dataset. n=539')

x_line = np.linspace(x.min(), x.max(), 200)
ax.plot(x_line, m * x_line + b, color='tomato', linewidth=2.5,
        label=f'Linear fit\ny = {m:.3f}x + {b:.3f}')

ax.text(0.02, 0.98,
        f'MAE = {mae_linealFit:.3f}\nNMAD = {nmad_linealFit:.3f}',
        transform=ax.transAxes, fontsize=17, va='top',
        bbox=dict(facecolor='white', edgecolor='gray', alpha=0.9, boxstyle='round,pad=0.4'))
ax.set_xlabel('Pericenter distance', fontsize=13)
ax.set_ylabel('25% mass lost', fontsize=13)
ax.set_title('Pericenter distance vs 25% mass lost', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=14)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rperi_vs_25massLost_fit.pdf', dpi=300, bbox_inches='tight')
plt.show()


# In[16]:


plt.rcdefaults()
plt.style.use(['science', 'no-latex'])  # 'no-latex' evita que scienceplots reactive LaTeX


# ## discirminations
# 

# In[17]:


discri = 'rperi'

qlow, qhigh = 0.4, 0.6

q_low_val  = np.quantile(df[discri].dropna(), qlow)
q_high_val = np.quantile(df[discri].dropna(), qhigh)

maskHigh = df[discri] >= q_high_val
maskLow  = df[discri] <  q_low_val

col = '25%massLost'
titulo = 'At 75% mass'

fig, ax = plt.subplots(1, 1, figsize=(10, 6))
font_scale = 1.5

_, bins_global = np.histogram(df[col].dropna(), bins=24)
bin_widths  = np.diff(bins_global)

means = {}

for mask_group, color, grp in [
    (maskLow,  'steelblue', 'Low'),
    (maskHigh, 'tomato',    'High'),
]:
    df_group    = df[mask_group]
    sats_puntos = df_group.groupby('treeidsat')[col].first()
    vals        = sats_puntos.dropna().values
    n_valid     = len(vals)

    if n_valid < 3:
        continue

    counts, _ = np.histogram(vals, bins=bins_global)
    density_hist = counts / (counts.sum() * bin_widths)

    ax.bar(bins_global[:-1], density_hist,
           width=bin_widths, align='edge',
           color=color, alpha=0.05,
           edgecolor='gray',
           zorder=9)

    hist_step = np.append(density_hist, density_hist[-1])
    ax.step(bins_global, hist_step,
            where='post', color=color, alpha=.2,
            linewidth=2, zorder=10)

    if len(vals) > 5:
        kde      = gaussian_kde(vals, bw_method=0.3)
        x_kde    = np.linspace(vals.min(), vals.max(), 300)
        kde_vals = kde(x_kde)
        ax.plot(x_kde, kde_vals,
                color=color, linewidth=2.5,
                linestyle='--', alpha=0.75, zorder=9)

    if len(vals) > 5:
        n_boot = 1000
        boot_medians = np.array([
            np.mean(np.random.choice(vals, size=len(vals), replace=True))
            for _ in range(n_boot)
        ])
        median_val = np.mean(vals)
        ci_low  = np.percentile(boot_medians, 5)
        ci_high = np.percentile(boot_medians, 95)

        ax.axvline(median_val, color=color, linewidth=2,
                   linestyle='-', zorder=7)
        ax.axvspan(ci_low, ci_high, color=color, alpha=0.25, zorder=0)

        means[grp] = {'mean': median_val, 'ci_low': ci_low, 'ci_high': ci_high, 'color': color}

# ── labels ──
if 'Low' in means and 'High' in means:
    y_top = ax.get_ylim()[1] * 0.9

    if means['Low']['mean'] < means['High']['mean']:
        ax.text(means['Low']['ci_low'], y_top, f"{means['Low']['mean']:.2f}",
                color=means['Low']['color'], fontsize=11 * font_scale,
                fontweight='bold', ha='right', va='center', zorder=11)
        ax.text(means['High']['ci_high'], y_top, f"{means['High']['mean']:.2f}",
                color=means['High']['color'], fontsize=11 * font_scale,
                fontweight='bold', ha='left', va='center', zorder=11)
    else:
        ax.text(means['Low']['ci_high'], y_top, f"{means['Low']['mean']:.2f}",
                color=means['Low']['color'], fontsize=11 * font_scale,
                fontweight='bold', ha='left', va='center', zorder=11)
        ax.text(means['High']['ci_low'], y_top, f"{means['High']['mean']:.2f}",
                color=means['High']['color'], fontsize=11 * font_scale,
                fontweight='bold', ha='right', va='center', zorder=11)

# ── linea horizontal mostrando la diferencia ──
if 'Low' in means and 'High' in means:
    y_diff = ax.get_ylim()[1] * 0.75

    low_mean  = means['Low']['mean']
    high_mean = means['High']['mean']

    if low_mean < high_mean:
        x_low  =  means['Low']['ci_high']
        x_high =  means['High']['ci_low']
    else:
        x_low  =  means['High']['ci_high']
        x_high =  means['Low']['ci_low']

    gap = x_high - x_low
    overlap_tolerance = 0.02

    if gap <= overlap_tolerance:
        x_mid = (x_low + x_high) / 2
        ax.text(x_mid+.6, y_diff,
                'Δ = 0', color='#B9B84E',
                fontsize=13 * font_scale, fontweight='bold',
                ha='center', va='center', zorder=11)
    else:
        ax.plot([x_low + 0.03, x_high - 0.03], [y_diff, y_diff],
                color='#B9B84E', linewidth=2.5, zorder=8)
        ax.plot([x_low, x_low], [y_diff - 0.01, y_diff + 0.01],
                color='#B9B84E', linewidth=2.5, zorder=8)
        ax.plot([x_high, x_high], [y_diff - 0.01, y_diff + 0.01],
                color='#B9B84E', linewidth=2.5, zorder=8)

        ax.text(x_high + 0.25, y_diff,
                f'Δ = {gap:.2f}', color='#B9B84E',
                fontsize=13 * font_scale, fontweight='bold',
                ha='left', va='center', zorder=11)

ax.set_ylabel('Density', fontsize=15 * font_scale)
ax.set_facecolor("#faf7f6")
ax.yaxis.grid(True, linestyle='-', color='white', linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(labelsize=10 * font_scale)
ax.set_xlabel('Target (Time to reach 75% mass)[Gyr]', fontsize=18 * font_scale)   
from matplotlib.patches import Patch

legend_elements = [
    Patch(facecolor='steelblue', alpha=0.3, label=f'Low $r_{{\\mathrm{{peri}}}} population$ (< Q{int(qlow*100)})'),
    Patch(facecolor='tomato', alpha=0.3, label=f'High $r_{{\\mathrm{{peri}}}} population$ (> Q{int(qhigh*100)})'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=10 * font_scale,
          framealpha=0.9, edgecolor='gray')   
plt.savefig(f'histogramas_masa_{discri}_perionly.pdf', dpi=300, bbox_inches='tight')
plt.show()
plt.close()   


# fdmpk puede ser importante
# 

# ### Gif
# 

# In[18]:


if False:
    import imageio
    import os
    from scipy.stats import gaussian_kde

    discri   = 'mclinf'
    tmp_dir  = 'hist_gif_frames'
    out_gif  = f'histogramas_{discri}_evolution.gif'
    os.makedirs(tmp_dir, exist_ok=True)

    plot_configs = [
        (0, 0, '25%massLost',     '75% mass — infsnap',  {'hatch': '', 'edgecolor': 'none', 'linestyle': '-'}),
        (1, 0, '50%massLost',     '50% mass — infsnap',  {'hatch': '', 'edgecolor': 'none', 'linestyle': '-'}),
        (0, 1, '75%massperi', '75% mass — perisnap', {'hatch': '', 'edgecolor': 'gray', 'linestyle': '-'}),
        (1, 1, '50%massperi', '50% mass — perisnap', {'hatch': '', 'edgecolor': 'gray', 'linestyle': '-'}),
    ]
    # ── calcular xlim e ylim globales desde el frame final (q40/q60) ──────────────
    qlow_final  = 0.40
    qhigh_final = 0.60

    q_low_final  = np.quantile(df[discri].dropna(), qlow_final)
    q_high_final = np.quantile(df[discri].dropna(), qhigh_final)

    maskLow_final  = df[discri] <  q_low_final
    maskHigh_final = df[discri] >= q_high_final

    x_min_global, x_max_global = np.inf, -np.inf
    y_min_global, y_max_global = 0, -np.inf

    for col in ['25%massLost', '50%massLost', '75%massperi', '50%massperi']:
        for mask_group in [maskLow_final, maskHigh_final]:
            df_group    = df[mask_group]
            sats_puntos = df_group.groupby('treeidsat')[col].first().dropna()
            vals        = sats_puntos.values
            if len(vals) < 3:
                continue
            x_min_global = min(x_min_global, vals.min())
            x_max_global = max(x_max_global, vals.max())

            _, bins_g   = np.histogram(vals, bins=24)
            bw          = np.diff(bins_g)
            counts, _   = np.histogram(vals, bins=bins_g)
            dens        = counts / (counts.sum() * bw)

            kde      = gaussian_kde(vals, bw_method=0.3)
            x_kde    = np.linspace(vals.min(), vals.max(), 300)
            kde_vals = kde(x_kde)

            y_max_global = max(y_max_global, dens.max(), kde_vals.max())

    # añadir padding
    pad_x = (x_max_global - x_min_global) * 0.05
    pad_y = y_max_global * 0.1
    x_min_global -= pad_x
    x_max_global += pad_x
    y_max_global += pad_y

    print(f"xlim: [{x_min_global:.2f}, {x_max_global:.2f}]")
    print(f"ylim: [0, {y_max_global:.3f}]")
    q_steps = np.arange(0.01, 0.41, 0.01)

    frame_files = []
    font_scale=1.5
    for i, step in enumerate(q_steps):
        qlow  = step          # 0.01 → 0.40
        qhigh = 1 - step      # 0.99 → 0.60  <-- desde Q100 hacia Q60

        q_low_val  = np.quantile(df[discri].dropna(), qlow)
        q_high_val = np.quantile(df[discri].dropna(), qhigh)

        maskLow  = df[discri] <  q_low_val
        maskHigh = df[discri] >= q_high_val

        fig, axes = plt.subplots(2, 2, figsize=(16, 10),
                                sharey='row', sharex='all',
                                gridspec_kw={'wspace': 0, 'hspace': .1})

        for row, col_idx, col, titulo, estilo in plot_configs:
            ax = axes[row, col_idx]

            _, bins_global = np.histogram(df[col].dropna(), bins=24)
            bin_widths  = np.diff(bins_global)

            for mask_group, color, grp in [
                (maskLow,  'steelblue', f'Low  Q{int(qlow*100):02d}'),
                (maskHigh, 'tomato',    f'High Q{int(qhigh*100):02d}'),
            ]:
                df_group    = df[mask_group]
                sats_puntos = df_group.groupby('treeidsat')[col].first()
                n_nulos     = sats_puntos.isna().sum()
                vals        = sats_puntos.dropna().values
                n_valid     = len(vals)

                if n_valid < 3:
                    continue

                counts, _ = np.histogram(vals, bins=bins_global)
                density_hist = counts / (counts.sum() * bin_widths)

                ax.bar(bins_global[:-1], density_hist,
                    width=bin_widths, align='edge',
                    color=color, alpha=0.15,
                    edgecolor=estilo['edgecolor'],
                    hatch=estilo['hatch'], zorder=9)

                hist_step = np.append(density_hist, density_hist[-1])
                ax.step(bins_global, hist_step,
                        where='post', color=color, alpha=0.3,
                        linewidth=2, zorder=10,
                        label=f'{grp} n={n_valid} None={n_nulos}')

                if len(vals) > 5:
                    kde      = gaussian_kde(vals, bw_method=0.3)
                    x_kde    = np.linspace(vals.min(), vals.max(), 300)
                    kde_vals = kde(x_kde)
                    ax.plot(x_kde, kde_vals, color=color,
                            linewidth=2.5, linestyle='--', alpha=0.95, zorder=9)

                    n_boot = 500
                    boot_means = np.array([
                        np.mean(np.random.choice(vals, size=len(vals), replace=True))
                        for _ in range(n_boot)
                    ])
                    mean_val = np.mean(vals)
                    ci_low   = np.percentile(boot_means, 5)
                    ci_high  = np.percentile(boot_means, 95)

                    ax.axvline(mean_val, color=color, linewidth=2,
                            linestyle='-', zorder=7,
                            label=f'Mean={mean_val:.2f} [{ci_low:.2f},{ci_high:.2f}]')
                    ax.axvspan(ci_low, ci_high, color=color, alpha=0.1, zorder=0)

            title_colors = {0: 'steelblue', 1: 'tomato'}
            ax.set_title(titulo, color=title_colors[col_idx],
                        fontsize=10 * font_scale, fontweight='bold')
            ax.set_facecolor('#f0f0f0')
            ax.yaxis.grid(True, linestyle='-', color='white', linewidth=0.8)
            ax.set_axisbelow(True)
            ax.legend(fontsize=7 * font_scale, loc='upper right')

        for r in range(2):
            axes[r, 1].set_ylabel('')
            axes[r, 1].tick_params(labelleft=False)
            axes[r, 0].set_facecolor('#e8f0f7')
            axes[r, 1].set_facecolor('#f7ede8')
        for c in range(2):
            axes[0, c].set_xlabel('')
            axes[0, c].tick_params(labelbottom=False)
        for ax in axes.flatten():
            ax.tick_params(labelsize=8 * font_scale)
            ax.set_xlim(x_min_global, x_max_global)
            ax.set_ylim(0, y_max_global*.7)

        axes[1, 0].set_xlabel('Tiempo (Gyr)', fontsize=10 * font_scale)
        axes[1, 1].set_xlabel('Tiempo (Gyr)', fontsize=10 * font_scale)
        axes[0, 0].set_ylabel('Density', fontsize=10 * font_scale)
        axes[1, 0].set_ylabel('Density', fontsize=10 * font_scale)

        plt.suptitle(
            f'{discri.upper()} — Azul < Q{int(qlow*100):02d} | Rojo > Q{int(qhigh*100):02d}',
            fontsize=12 * font_scale, fontweight='bold'
        )

        fname = os.path.join(tmp_dir, f'frame_{i:03d}.pdf')
        fig.savefig(fname, dpi=100, facecolor='white')
        plt.close(fig)
        frame_files.append(fname)

    # ── construir GIF con pausas ──────────────────────────────────────────────────
    images = [imageio.imread(f) for f in frame_files]

    # pausa breve al inicio (primer frame), normal en medio, larga al final
    durations = (
        [800]                          # pausa inicial
        + [150] * (len(images) - 2)    # frames intermedios
        + [3000]                       # pausa larga al final (Q40/Q60)
    )

    imageio.mimsave(out_gif, images, format='GIF', duration=durations, loop=0)
    print(f"GIF guardado: {out_gif}")


# ## Scatters
# 

# In[19]:


xvar_labels = {
    'massinf'        : r'Satellite mass at infall $\log M_{\mathrm{sat}}$ [dex]',   
    'mclinf'         : r'Cluster mass at infall $\log M_{\mathrm{cl}}$ [dex]',   
    'mratInf1'       : r'Mass ratio at infall $\frac{\log M_{\mathrm{sat}}}{\log M_{\mathrm{cl}}}$',
    'btoa'           : r'Cluster flattening ($b/a$)',
    'snapinf'        : 'Age of Universe at Time of satellite infall [Gyr]',
    'pkmsnap'        : 'Age of Universe at moment of peak mass [Gyr]',
    'peaksnap'       : 'Time of peak mass since infall [Gyr]',
    'snaptkperisnap' : 'Time to peri. since infall [Gyr]',
    'scaleoflastMM'  : 'Universe Scale at Last Cluster Merger',
    'snapperi'       : 'Time to peri. since Big Bang [Gyr]',
    'tsnaptktperi'   : 'Time of infall since pericenter [Gyr]',
    'SpinBullock'    : r'Bullock spin parameter $\lambda_{\mathrm{B}}$)',
    'conc'           : 'Concentration parameter',
    'fml_b4inf'      : r'Mass lost since last mass increase [\%]',
    'nsats'          : 'Satell. count',
    'rperi'          : r'Pericenter distance $r_{\mathrm{peri}}$',   
    'vperpinf'       : r'Perpendicular vel. at infall $v_{\perp}$ [km/s]',   
    'fdmpk'          : r'Mass fraction relative to peak $M/M_{\mathrm{pk}}$',   
    'peakmmean'       : r'Peak mass $\log M_{\mathrm{pk}}$ [dex]',
    'masslostP'      : r'Mass lost between peak and infall [\%]',   
}

var_labels = xvar_labels


# In[20]:


var_styles = {
    'mclinf': {
        'bg_color': '#0d1b2a',
        'title_color': '#FF0000',  # Rojo
        'title': xvar_labels['mclinf'],
        'fig_facecolor': '#0d1b2a',
        'text_color': '#e8e8f0',
        'grid_color': '#1b2a41',
    },
    'mratinf': {
        'bg_color': '#0d1b2a',
        'title_color': '#FF3300',  # Rojo anaranjado
        'title': xvar_labels['mratInf1'],
        'fig_facecolor': '#0d1b2a',
        'text_color': '#e8e8f0',
        'grid_color': '#1b2a41',
    },
    'mratInf1': {
        'bg_color': '#0d1b2a',
        'title_color': '#FF6600',  # Naranja rojizo
        'title': xvar_labels['mratInf1'],
        'fig_facecolor': '#0d1b2a',
        'text_color': '#e8e8f0',
        'grid_color': '#1b2a41',
    },
    'btoa': {
        'bg_color': '#1a0f1f',
        'title_color': '#FF9900',  # Naranja
        'title': xvar_labels['btoa'],
        'fig_facecolor': '#1a0f1f',
        'text_color': '#f0e8f5',
        'grid_color': '#2e1b38',
    },
    'snapperi': {
        'bg_color': '#1a0f1f',
        'title_color': '#FFCC00',  # Amarillo anaranjado
        'title': xvar_labels['snapperi'],
        'fig_facecolor': '#1a0f1f',
        'text_color': '#f0e8f5',
        'grid_color': '#2e1b38',
    },
    'tsnaptktperi': {
        'bg_color': '#1a0f1f',
        'title_color': '#FFFF00',  # Amarillo
        'title': xvar_labels['tsnaptktperi'],
        'fig_facecolor': '#1a0f1f',
        'text_color': '#f0e8f5',
        'grid_color': '#2e1b38',
    },
    'SpinBullock': {
        'bg_color': '#141026',
        'title_color': '#CCFF00',  # Amarillo verdoso
        'title': xvar_labels['SpinBullock'],
        'fig_facecolor': '#141026',
        'text_color': '#eae6f7',
        'grid_color': '#2a2147',
    },
    'conc': {
        'bg_color': '#0f1f1a',
        'title_color': '#99FF00',  # Lima
        'title': xvar_labels['conc'],
        'fig_facecolor': '#0f1f1a',
        'text_color': '#e4f5ec',
        'grid_color': '#1c3a2f',
    },
    'fml_b4inf': {
        'bg_color': '#1a1005',
        'title_color': '#66FF00',  # Verde lima
        'title': xvar_labels['fml_b4inf'],
        'fig_facecolor': '#50667B',
        'text_color': '#f5efe0',
        'grid_color': '#3a2a0f',
    },
    'snaptkperisnap': {
        'bg_color': '#D5DCE4',
        'title_color': '#00FF00',  # Verde
        'title': xvar_labels['snaptkperisnap'],
        'fig_facecolor': '#50667B',
        'text_color': '#f5efe0',
        'grid_color': '#3a2a0f',
    },
    'scaleoflastMM': {
        'bg_color': '#D5DCE4',
        'title_color': '#00FF66',  # Verde esmeralda claro
        'title': xvar_labels['scaleoflastMM'],
        'fig_facecolor': '#50667B',
        'text_color': '#f8e0ea',
        'grid_color': '#3a1524',
    },
    'snapinf': {
        'bg_color': '#D5DCE4',
        'title_color': '#00FFCC',  # Turquesa
        'title': xvar_labels['snapinf'],
        'fig_facecolor': '#50667B',
        'text_color': '#e4e6f8',
        'grid_color': '#1a2142',
    },
    'peaksnap': {
        'bg_color': '#D5DCE4',
        'title_color': '#00FFFF',  # Cian
        'title': xvar_labels['peaksnap'],
        'fig_facecolor': '#50667B',
        'text_color': '#f8f0e0',
        'grid_color': '#3a2c14',
    },
    'nsats': {
        'bg_color': '#D5DCE4',
        'title_color': '#00CCFF',  # Azul celeste
        'title': xvar_labels['nsats'],
        'fig_facecolor': '#50667B',
        'text_color': '#e0eef8',
        'grid_color': '#123048',
    },
    'massinf': {
        'bg_color': '#D5DCE4',
        'title_color': '#0099FF',  # Azul brillante
        'title': xvar_labels['massinf'],
        'fig_facecolor': '#50667B',
        'text_color': '#f2e6d8',
        'grid_color': '#3a2a12',
    },
    'rperi': {
        'bg_color': '#D5DCE4',
        'title_color': '#0066FF',  # Azul
        'title': xvar_labels['rperi'],
        'fig_facecolor': '#50667B',
        'text_color': '#f2e6d8',
        'grid_color': '#3a2a12',
    },
    'vperpinf': {
        'bg_color': '#D5DCE4',
        'title_color': "#FFD000",  
        'title': xvar_labels['vperpinf'],
        'fig_facecolor': '#50667B',
        'text_color': '#f2e6d8',
        'grid_color': '#3a2a12',
    },
    'fdmpk': {
        'bg_color': "#D5DCE4",
        'title_color': '#3300CC',  # Azul violáceo
        'title': xvar_labels['fdmpk'],
        'fig_facecolor': "#50667B",
        'text_color': '#f2e6d8',
        'grid_color': '#3a2a12',
    },
    'peakmmean': {
        'bg_color': '#D5DCE4',
        'title_color': '#6600CC',  # Violeta azulado
        'title': xvar_labels['peakmmean'],
        'fig_facecolor': '#50667B',
        'text_color': '#f2e6d8',
        'grid_color': '#3a2a12',
    },
    'masslostP': {
        'bg_color': '#1a1206',
        'title_color': '#9900FF',  # Violeta
        'title': xvar_labels['masslostP'],
        'fig_facecolor': '#1a1206',
        'text_color': '#f2e6d8',
        'grid_color': '#3a2a12',
    },
}


#     'massinf'        : r'Satellite mass at infall $\log M_{\mathrm{sat}}$ [dex]',   
#     'mclinf'         : r'Cluster mass at infall $\log M_{\mathrm{cl}}$ [dex]',   
#     'mratInf1'       : r'Mass ratio at infall $\frac{\log M_{\mathrm{sat}}}{\log M_{\mathrm{cl}}}$',
#     'btoa'           : r'Cluster flattening ($b/a$)',
#     'snapinf'        : 'Time to satellite infall since Big Bang [Gyr]',
#     'peaksnap'       : 'Time of peak mass since infall [Gyr]',
#     'snaptkperisnap' : 'Time to peri. since infall [Gyr]',
#     'scaleoflastMM'  : 'Universe Scale at Last Cluster Merger',
#     'snapperi'       : 'Time to peri. since Big Bang [Gyr]',
#     'tsnaptktperi'   : 'Time of infall since pericenter [Gyr]',
#     'SpinBullock'    : r'Bullock spin parameter ($\lambda_{\mathrm{B}}$)',
#     'conc'           : 'Concentration parameter',
#     'fml_b4inf'      : r'Mass lost since last mass increase [\%]',
#     'nsats'          : 'Satell. count',
#     'rperi'          : r'Pericenter distance $r_{\mathrm{peri}}$ [kpc]',   
#     'vperpinf'       : r'Perpendicular vel. at infall $v_{\perp}$ [km/s]',   
#     'fdmpk'          : r'Mass fraction relative to peak $M/M_{\mathrm{pk}}$',   
#     'peakmmean'       : r'Peak mass $\log M_{\mathrm{pk}}$ [dex]',
#     'masslostP'      : r'Mass lost between peak and infall [\%]',   
# 

# In[21]:


filas = [
    (1,  r"Pericenter distance $r_{\text{peri}}$",                    'future'),
    (2,  r"Time to pericenter since infall [Gyr]",                          'future'),
    (3, r"Universe scale at last cluster merger*",                          'future'),
    (4,  r"Peak mass $\log M_{\text{pk}}$ [dex]",                           'depends'),
    (5,  r"Mass lost between peak and infall [%]",                          'depends'),
    (6,  r"Time of peak mass since infall [Gyr]",                           'depends'),
    (7,  r"Mass lost since last mass increase [%]",                         'initial'),
    (8,  r"Mass ratio at infall $\log M_{\text{sat}} / \log M_{\text{cl}}$", 'initial'),
    (9,  r"Perpendicular velocity at infall $v_{\perp}$ [km/s]",            'initial'),
    (10,  r"Age of Universe at satellite infall [Gyr]",                      'initial'),
    (11, r"Satellite count*",                                                'initial'),
    (12, r"Cluster flattening ($b/a$)*",                                     'initial'),
    (13, r"Bullock spin parameter $\lambda_{\text{B}}$*",                    'initial'),
    (14, r"Concentration parameter*",                                        'initial'),
]

df_tabla = pd.DataFrame(filas, columns=['#', 'Description', 'Tipe'])

paleta_tipo = {
    'initial': {'fondo': '#e8f0f7', 'texto': 'steelblue', 'etiqueta': 'Initial'},
    'future' : {'fondo': '#f7ede8', 'texto': 'tomato',    'etiqueta': 'Future'},
    'depends': {'fondo': '#f1ebf7', 'texto': '#9b59b6',   'etiqueta': 'Depends'},
}
n = len(df_tabla)
fig, ax = plt.subplots(figsize=(7, 0.47 * n), facecolor='white')
ax.axis('off')

# columna 3 vacía: aquí va la etiqueta de cada bloque
tabla = ax.table(
    cellText=[[r['#'], r['Description'], ''] for _, r in df_tabla.iterrows()],
    colLabels=['#', 'Description', ''],
    cellLoc='left',
    colWidths=[0.05, 0.75, 0.20],
    loc='center',
)
tabla.auto_set_font_size(False)
tabla.set_fontsize(15)
tabla.scale(1, 2.0) 

# encabezado
for j in range(3):
    celda = tabla[(0, j)]
    celda.set_facecolor('#1f3b57')
    celda.set_text_props(color='white', fontweight='bold')
    celda.set_edgecolor('white' if j < 2 else 'none')

# filas: fondo según el tipo; borde horizontal solo en columnas 1 y 2
for i, (_, r) in enumerate(df_tabla.iterrows(), start=1):
    p = paleta_tipo[r['Tipe']]
    for j in range(3):
        celda = tabla[(i, j)]
        celda.set_facecolor(p['fondo'])
        if j < 2:
            celda.set_edgecolor('#d0d7de')
        else:
            celda.set_edgecolor('none')   # sin líneas en la columna 3

# etiqueta en la columna 3, una sola vez por bloque (centrada verticalmente)
for tipo, p in paleta_tipo.items():
    filas_tipo = [i + 1 for i in df_tabla.index[df_tabla['Tipe'] == tipo]]
    if not filas_tipo:
        continue
    mitad = filas_tipo[len(filas_tipo) // 2]   # fila central del bloque
    tabla[(filas_tipo[0], 2)].get_text().set_text('')  # limpia la primera del bloque
    # la etiqueta va en la fila central, las demás del bloque quedan vacías
    tabla[(mitad, 2)].get_text().set_text(p['etiqueta'])
    tabla[(mitad, 2)].get_text().set_fontsize(21)
    tabla[(mitad, 2)].get_text().set_fontweight('bold')
    tabla[(mitad, 2)].get_text().set_color(p['texto'])
    tabla[(mitad, 2)].get_text().set_ha('center')

ax.set_title('Variables to study', fontsize=24,
             fontweight='bold', color='#1f3b57', pad=2)

plt.savefig('tabla_variables.pdf', bbox_inches='tight', facecolor='white')
plt.close(fig)
print("Guardado: tabla_variables.pdf")


# In[22]:


plt.close('all')


# Crear los gaussian kde con los sigma de gauss
# 

# Expliar en unas slides las variables de tiempo de las que voy a hablar, time of infall, time since peri, time 
# 

# Solo poner infall para probar
# 

# In[ ]:


xvar = 'rperi'
mass = '25'
peri = ''
yvar = mass + '%massLost' + peri
xlabel_text = xvar_labels.get(xvar, xvar)

#contour_fractions = [0.25, 0.50, 0.75, 0.90]   # % de la población que encierra cada contorno
contour_fractions = [0.3413,0.6827, 0.9544]

exceptions = {xvar, yvar, 'treeidsat', 'treeidhost', 'fdminf', 'snaptkinfsnap','infsnapU','mratinf','tlookback_peri','finalsnap','snap_inf-peri','ctoa','finalmass','vtotinf','peakmass',
              '25%massLost', '50%massLost', '75%massLost', '75%massLostperi', '50%massLostperi', '25%massLostperi','V200','R200','pkmsnap','btoc','t_cross_Gyr','snaptkpeaksnap',
              'tsnaptktperi','masslostinf','passed_above_1','peritkpeaksnap'}

vars_to_run = [c for c in df_sat.columns
               if c == 'masslostP'
               or (c not in exceptions
                   and pd.api.types.is_numeric_dtype(df_sat[c])
                   and not pd.api.types.is_bool_dtype(df_sat[c]))]   

group_names  = ['Low', 'High']
group_colors = {'Low': 'steelblue', 'High': 'tomato'}
group_label_angles = {'Low': 135, 'High': 45}   # Low apunta arriba-izq, High arriba-der

default_style = {
    'bg_color': 'white', 'title_color': 'black', 'fig_facecolor': 'white',
    'text_color': 'black', 'grid_color': '#cccccc',
}

# ══════════════════════════════════════════════════════════════════════════════
# ── funciones auxiliares ───────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
from scipy.stats import chi2

def draw_delta_indicator(ax, low_stats, high_stats, key_mean, key_ci_low, key_ci_high,
                          orientation='horizontal', overlap_tolerance=0.02, delta_color='#B9B84E'):
    low_mean  = low_stats[key_mean]
    high_mean = high_stats[key_mean]

    if low_mean < high_mean:
        edge_low  = low_stats[key_ci_high]
        edge_high = high_stats[key_ci_low]
    else:
        edge_low  = high_stats[key_ci_high]
        edge_high = low_stats[key_ci_low]

    gap = edge_high - edge_low

    if orientation == 'horizontal':
        y_pos = ax.get_ylim()[1] * 0.15
        if gap <= overlap_tolerance:
            x_mid = (edge_low + edge_high) / 2
            ax.text(x_mid, y_pos, 'Δ = 0', color=delta_color,
                    fontsize=19, fontweight='bold', ha='center', va='center', zorder=11)
        else:
            ax.plot([edge_low, edge_high], [y_pos, y_pos], color=delta_color, linewidth=2, zorder=8)
            ax.plot([edge_low, edge_low], [y_pos*0.95, y_pos*1.05], color=delta_color, linewidth=2, zorder=8)
            ax.plot([edge_high, edge_high], [y_pos*0.95, y_pos*1.05], color=delta_color, linewidth=2, zorder=8)
            ax.text((edge_low + edge_high) / 2, y_pos * 1.01, f'Δ = {gap:.2f}',
                    color=delta_color, fontsize=20, fontweight='bold', ha='center', va='bottom', zorder=11)
    else:
        x_pos = ax.get_xlim()[1] * 0.15
        if gap <= overlap_tolerance:
            y_mid = (edge_low + edge_high) / 2
            ax.text(x_pos, y_mid, 'Δ = 0', color=delta_color,
                    fontsize=19, fontweight='bold', ha='center', va='center', zorder=11, rotation=270)
        else:
            ax.plot([x_pos, x_pos], [edge_low, edge_high], color=delta_color, linewidth=2, zorder=8)
            ax.plot([x_pos*0.9, x_pos*1.1], [edge_low, edge_low], color=delta_color, linewidth=2, zorder=8)
            ax.plot([x_pos*0.9, x_pos*1.1], [edge_high, edge_high], color=delta_color, linewidth=2, zorder=8)
            ax.text(x_pos * 1.26, (edge_low + edge_high) / 2, f'Δ = {gap:.2f}',
                    color=delta_color, fontsize=20, fontweight='bold', ha='left', va='center',
                    zorder=11, rotation=270)


def gaussian_levels_for_fractions(density, fractions):
    """
    Calcula niveles de densidad correspondientes a las regiones
    de confianza de una gaussiana bivariante.

    fractions: probabilidades encerradas por cada contorno.
    """
    fractions = np.asarray(fractions, dtype=float)

    # Radio de Mahalanobis al cuadrado para cada probabilidad
    chi2_levels = chi2.ppf(fractions, df=2)

    # Para una gaussiana bivariante, la densidad decrece
    # exponencialmente con la distancia de Mahalanobis.
    levels = density.max() * np.exp(-chi2_levels / 2)

    # Matplotlib requiere niveles de densidad ascendentes
    order = np.argsort(levels)

    return levels[order], fractions[order]

def plot_contours_with_labels(
    xg, yg, XX, YY, density, levels,
    ax_main, color, group_name,
    label_angle_deg=45, bg='white',
    fractions=None
):
    """
    Dibuja los contornos KDE con etiquetas 1σ, 2σ y 3σ.
    """

    if fractions is None:
        fractions = [0.6827, 0.9545, 0.9973]

    sigma_labels = ['3σ', '2σ', '1σ']

    contour = ax_main.contour(
        XX, YY, density,
        levels=levels,
        colors=color,
        linewidths=1.3
    )

    target_dir = np.array([
        np.cos(np.radians(label_angle_deg)),
        np.sin(np.radians(label_angle_deg))
    ])

    data_list = []

    for level_idx, level_value in enumerate(contour.levels):
        segments = contour.allsegs[level_idx]

        fraction_idx = np.argmin(np.abs(levels - level_value))
        percentage = fractions[fraction_idx] * 100
        sigma_label = sigma_labels[fraction_idx]

        data_list.append({
            'Grupo': group_name,
            'Contorno': level_idx + 1,
            'Valor Densidad': level_value,
            'Porcentaje Gaussiano': percentage,
            'Sigma': sigma_label,
            'Regiones': len(segments)
        })

        if not segments:
            continue

        main_segment = max(segments, key=len)
        seg_array = np.asarray(main_segment)

        if len(seg_array) < 3:
            continue

        center = seg_array.mean(axis=0)
        rel = seg_array - center
        proj = rel @ target_dir
        best_idx = np.argmax(proj)

        label_x, label_y = seg_array[best_idx]

        offset_dir = seg_array[best_idx] - center
        norm = np.linalg.norm(offset_dir)

        if norm > 1e-9:
            offset_dir /= norm
        else:
            offset_dir = target_dir

        label_x += offset_dir[0] * 0.02 * (XX.max() - XX.min())
        label_y += offset_dir[1] * 0.02 * (YY.max() - YY.min())

        ax_main.text(
            label_x, label_y,
            sigma_label,
            fontsize=15,
            fontweight='bold',
            color=color,
            bbox=dict(
                boxstyle='round,pad=0.1',
                facecolor=bg,
                edgecolor='none'
            ),
            ha='center',
            va='center',
            zorder=10
        )

    return pd.DataFrame(data_list), contour


def classify_position(d_x, d_y):
    """d = Low - High. Low a la izquierda de High => d_x < 0; Low arriba => d_y > 0."""
    if d_x < 0 and d_y > 0:
        return 'izquierda arriba'
    if d_x < 0 and d_y < 0:
        return 'izquierda abajo'
    if d_x > 0 and d_y > 0:
        return 'derecha arriba'
    if d_x > 0 and d_y < 0:
        return 'derecha abajo'
    return 'otros'

def empty_row(var):
    return {'variable': var, 'low_x': np.nan, 'low_y': np.nan, 'high_x': np.nan,
            'high_y': np.nan, 'dx': np.nan, 'dy': np.nan, 'categoria': 'sin datos'}


def save_summary_table(rows, path):
    df_sum = pd.DataFrame(rows)

    order = {
        'izquierda arriba': 0,
        'izquierda abajo': 1,
        'otros': 2,
        'sin datos': 3,
        'derecha abajo': 4,
        'derecha arriba': 5
    }

    df_sum = (
        df_sum.sort_values(
            by='categoria',
            key=lambda s: s.map(order),
            kind='stable'
        ).reset_index(drop=True)
    )

    def fmt_pair(a, b):
        return '—' if (np.isnan(a) or np.isnan(b)) else f'({a:.3f}, {b:.3f})'

    cell_text = [
    [
        var_labels.get(r.variable, r.variable),
        fmt_pair(r.low_x, r.low_y),
        fmt_pair(r.high_x, r.high_y),
        fmt_pair(r.dx, r.dy),
        r.categoria
    ]
    for r in df_sum.itertuples()
]

    col_labels = [
        'Variable',
        'Mediana Low (x, y)',
        'Mediana High (x, y)',
        'Δ = Low − High (Δx, Δy)',
        'Categoría'
    ]

    # Colores base por categoría
    row_colors = {
        'izquierda arriba': '#d6f0e0',
        'izquierda abajo': '#b1cef5',
        'otros': '#eeeeee',
        'sin datos': '#f8f8f8',
        'derecha abajo': '#f88484',
        'derecha arriba': '#f5d69e'
    }

    # ---------------------------------------------------------
    # Intensidad del color según el tamaño de dx y dy
    # ---------------------------------------------------------

    # Magnitud conjunta del desplazamiento
    df_sum['magnitud_delta'] = np.sqrt(
        df_sum['dx']**2 + df_sum['dy']**2
    )

    magnitudes = df_sum['magnitud_delta'].replace(
        [np.inf, -np.inf], np.nan
    )

    # Normalización robusta: el percentil 95 evita que un valor
    # extremo haga que casi todas las filas queden muy pálidas.
    referencia = magnitudes.quantile(0.95)

    if pd.isna(referencia) or referencia <= 0:
        referencia = magnitudes.max()

    if pd.isna(referencia) or referencia <= 0:
        referencia = 1.0

    # Intensidad entre 0 y 1
    intensidad = (magnitudes / referencia).clip(0, 1).fillna(0)

    # Permite mantener un color visible incluso con diferencias pequeñas.
    # 0 = color suave; 1 = color base completamente saturado.
    intensidad_min = 0.15
    intensidad_max = 1.0

    def color_intensificado(color_base, intensidad_fila):
        """
        Mezcla el color base con blanco.
        Mayor intensidad -> color más saturado.
        """
        rgb = np.array(to_rgb(color_base))
        blanco = np.ones(3)

        factor = intensidad_min + (
            intensidad_max - intensidad_min
        ) * intensidad_fila

        resultado = blanco * (1 - factor) + rgb * factor

        return resultado

    fig_t, ax_t = plt.subplots(
        figsize=(13, 0.4 * len(df_sum) + 1.8),
        facecolor='white'
    )
    ax_t.axis('off')

    tbl = ax_t.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc='center',
        loc='center'
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.5)
    tbl.auto_set_column_width(list(range(len(col_labels))))

    # Cabecera
    for j in range(len(col_labels)):
        tbl[(0, j)].set_facecolor('#333333')
        tbl[(0, j)].set_text_props(
            color='white',
            fontweight='bold'
        )

    # Filas: categoría + intensidad del desplazamiento
    for i, row in enumerate(df_sum.itertuples(), start=1):
        categoria = row.categoria
        color_base = row_colors.get(categoria, 'white')
        factor = intensidad.iloc[i - 1]

        color_fila = color_intensificado(color_base, factor)

        for j in range(len(col_labels)):
            tbl[(i, j)].set_facecolor(color_fila)

    ax_t.set_title(
        f'Posición de las medianas bootstrap Low vs High — '
        f'x = {xvar}, y = {yvar}\n'
        'El color se intensifica con la magnitud '
        r'$\sqrt{\Delta x^2 + \Delta y^2}$',
        fontsize=12,
        fontweight='bold'
    )

    fig_t.savefig(
        path,
        dpi=200,
        bbox_inches='tight',
        facecolor='white'
    )

    plt.show()
    return df_sum
# ══════════════════════════════════════════════════════════════════════════════
# ── loop principal ─────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
summary_rows = []


for var in vars_to_run:
    try:
        x_raw = df_sat[xvar].values.astype(float)
        y_raw = df_sat[yvar].values.astype(float)
        v_raw = df_sat[var].values.astype(float)

        mask_valid = np.isfinite(x_raw) & np.isfinite(y_raw) & np.isfinite(v_raw)
        x, y, vals_var = x_raw[mask_valid], y_raw[mask_valid], v_raw[mask_valid]

        low_data = len(x) < 400
        n_bins = 15 if low_data else 23
        contour_alpha = 0.1 if low_data else 0.85
        show_scatter = low_data

        q_low_val  = np.quantile(vals_var, 0.33)
        q_high_val = np.quantile(vals_var, 0.67)
        cat = np.where(vals_var < q_low_val, 'Low',
               np.where(vals_var > q_high_val, 'High', 'Medium'))

        style = {**default_style, 'title': f'{var}: Low vs High', **var_styles.get(var, {})}

        fig = plt.figure(figsize=(11, 9), facecolor=style['fig_facecolor'])
        x_buffer = (x.max() - x.min()) * 0.15
        y_buffer = (y.max() - y.min()) * 0.15

        x_grid = np.linspace(x.min() - x_buffer, x.max() + x_buffer, 200)
        y_grid = np.linspace(y.min() - y_buffer, y.max() + y_buffer, 200)
        cell_dx, cell_dy = x_grid[1] - x_grid[0], y_grid[1] - y_grid[0]
        XX, YY = np.meshgrid(x_grid, y_grid)
        positions = np.vstack([XX.ravel(), YY.ravel()])

        gs = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                            hspace=0.05, wspace=0.05)
        ax_main  = fig.add_subplot(gs[1, 0])
        ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_main)
        ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main)
        # ── histograma de snapinf en la esquina superior derecha ──────────────────────
        ax_snap = fig.add_subplot(gs[0, 1])
        snap_vals = df_sat.loc[mask_valid, var].values
        ax_snap.hist(snap_vals, bins=15, density=True,
                    color=style['title_color'], edgecolor=style['title_color'],
                    linewidth=0.5)
        ax_snap.axvline(q_low_val, color='white', linewidth=3, linestyle='--', zorder=5)
        ax_snap.axvline(q_high_val, color='white', linewidth=3, linestyle='--', zorder=5)   
        ax_snap.set_xlim(snap_vals.min(), snap_vals.max())
        ax_snap.set_xticks([snap_vals.min(), snap_vals.max()])
        ax_snap.set_xticklabels([f'{v:.1f}' for v in ax_snap.get_xticks()])   
        for label in ax_snap.get_xticklabels():
            label.set_fontweight('bold')
        ax_snap.set_yticks([])
        import matplotlib.colors as mcolors

        ax_snap.set_title('Tercile boundaries for\n'+style['title'],
                        fontsize=16,
                        color=style['title_color'],
                        loc='right',
                        fontweight='bold')          # cursiva   
        ax_snap.tick_params(axis='x', labelsize=11, colors=style['text_color'])
        ax_snap.set_facecolor(style['bg_color'])
        for spine in ax_snap.spines.values():
            spine.set_color(style['text_color'])
        ax_snap.grid(True, color=style['grid_color'], linewidth=0.5, alpha=0.6)   
        ax_main.set_xlim(x.min() - x_buffer, x.max() + x_buffer)
        ax_main.set_ylim(y.min() - y_buffer, y.max() + y_buffer)

        for ax in [ax_main, ax_histx, ax_histy]:
            ax.set_facecolor(style['bg_color'])
            ax.tick_params(colors=style['text_color'])
            for spine in ax.spines.values():
                spine.set_color(style['text_color'])
            #ax.grid(True, color=style['grid_color'], linewidth=0.5, alpha=0.6)

        stats, raw_vals, extents = {}, {}, []

        _, bins_x_shared = np.histogram(x, bins=n_bins)
        _, bins_y_shared = np.histogram(y, bins=n_bins)

        for grp in group_names:
            mask = cat == grp
            xg, yg = x[mask], y[mask]
            color = group_colors[grp]

            if len(xg) < 5:
                continue
            raw_vals[grp] = {'x': xg, 'y': yg}

            # ── KDE ──────────────────────────────────────────────────────────────
            kde = gaussian_kde(np.vstack([xg, yg]), bw_method=0.25)
            density = kde(positions).reshape(XX.shape)
            levels, fracs = gaussian_levels_for_fractions(
                density, contour_fractions
            )
            cs = ax_main.contour(XX, YY, density, levels=levels, colors=color,
                                 linewidths=1.3, alpha=contour_alpha)
            #fmt = dict(zip(cs.levels, [f'{int(round(f * 100))}%' for f in fracs]))
            #for t in ax_main.clabel(cs, fmt=fmt, fontsize=9, inline=True):
            #    t.set_alpha(1.0)   # las etiquetas heredan el alpha del contorno; se fuerza a 1

            # ── contorno con % real de puntos + etiqueta anclada al borde ──────
            df_contour_info, css = plot_contours_with_labels(
                xg, yg, XX, YY, density, levels,
                ax_main, color, grp,
                label_angle_deg=group_label_angles[grp],
                bg=style['bg_color'],
                fractions=fracs
            )

            # extensión del contorno más externo (el de mayor % de población)
            inside = density >= levels[0]
            if inside.any():
                extents.append((XX[inside].min(), XX[inside].max(),
                                YY[inside].min(), YY[inside].max()))

            if show_scatter:
                ax_main.scatter(xg, yg, s=22, color=color, edgecolor=style['text_color'],
                                linewidths=0.4, alpha=0.13, zorder=5)

            rng = np.random.default_rng()
            res_x = bootstrap((xg,), np.median, n_resamples=10000, random_state=rng,
                              confidence_level=0.95, method='percentile')
            res_y = bootstrap((yg,), np.median, n_resamples=10000, random_state=rng,
                              confidence_level=0.95, method='percentile')
            mean_x, mean_y = np.median(xg), np.median(yg)
            ci_x_low, ci_x_high = res_x.confidence_interval
            ci_y_low, ci_y_high = res_y.confidence_interval

            stats[grp] = {
                'mean_x': mean_x, 'ci_x_low': ci_x_low, 'ci_x_high': ci_x_high,
                'mean_y': mean_y, 'ci_y_low': ci_y_low, 'ci_y_high': ci_y_high,
                'color': color,
            }

            ax_main.plot(mean_x, mean_y, marker='*', markersize=22, color=color,
                         markeredgecolor=style['text_color'], markeredgewidth=1.3, zorder=6,
                         label=f'{grp} median ({mean_x:.2f}, {mean_y:.2f})')

            ax_histx.hist(xg, bins=bins_x_shared, density=True,
                          histtype='step', color=color, linewidth=1.8,label=f'High tercile ($>Q_{{66,n=502}}$)' if color == 'tomato' else f'Low tercile ($<Q_{{33,n=502}}$)')
            ax_histx.axvline(mean_x, color=color, linestyle='-', linewidth=2.5, zorder=5)
            ax_histx.axvspan(ci_x_low, ci_x_high, color=color, alpha=0.2, zorder=4)

            ax_histy.hist(yg, bins=bins_y_shared, density=True, orientation='horizontal',
                          histtype='step', color=color, linewidth=1.8)
            ax_histy.axhline(mean_y, color=color, linestyle='-', linewidth=2.5, zorder=5)
            ax_histy.axhspan(ci_y_low, ci_y_high, color=color, alpha=0.2, zorder=4)

        # ── límites = extensión del contorno más externo (+ las medianas) ──────
        if extents:
            x_lo, x_hi = min(e[0] for e in extents), max(e[1] for e in extents)
            y_lo, y_hi = min(e[2] for e in extents), max(e[3] for e in extents)
            for g in stats.values():
                x_lo, x_hi = min(x_lo, g['mean_x']), max(x_hi, g['mean_x'])
                y_lo, y_hi = min(y_lo, g['mean_y']), max(y_hi, g['mean_y'])
            pad_x, pad_y = 0.1 * (x_hi - x_lo), 0.1 * (y_hi - y_lo)
            y_lo_final = y_lo - pad_y
            if y.min() >= 0:
                y_lo_final = max(0, y_lo_final)
            ax_main.set_xlim(x_lo - pad_x, x_hi + pad_x)
            ax_main.set_ylim(y_lo_final - 0.12, y_hi + pad_y + 0.05)

        # ── indicadores de diferencia, KS y conteo ─────────────────────────────
        if 'Low' in stats and 'High' in stats:
            draw_delta_indicator(ax_histx, stats['Low'], stats['High'],
                                 'mean_x', 'ci_x_low', 'ci_x_high', orientation='horizontal')
            draw_delta_indicator(ax_histy, stats['Low'], stats['High'],
                                 'mean_y', 'ci_y_low', 'ci_y_high', orientation='vertical')


            # ax_main.text(0.98, 0.98,
            #              f"Low sat. count = {len(raw_vals['Low']['x'])}\nHigh sat. count = {len(raw_vals['High']['x'])}",
            #              transform=ax_main.transAxes, fontsize=12, fontweight='bold',
            #              color=style['text_color'], ha='right', va='top', zorder=12,
            #              bbox=dict(facecolor=style['bg_color'], edgecolor=style['text_color'],
            #                        alpha=0.75, boxstyle='round,pad=0.4'))

            lx, ly = stats['Low']['mean_x'],  stats['Low']['mean_y']
            hx, hy = stats['High']['mean_x'], stats['High']['mean_y']
            d_x, d_y = lx - hx, ly - hy
            categoria = classify_position(d_x, d_y)
            summary_rows.append({'variable': var, 'low_x': lx, 'low_y': ly,
                                 'high_x': hx, 'high_y': hy, 'dx': d_x, 'dy': d_y,
                                 'categoria': categoria})
        else:
            summary_rows.append(empty_row(var))

        ax_main.set_xlabel(xlabel_text, fontsize=18, color=style['text_color'])
        ax_main.set_ylabel(rf'Time to lose {mass}\% of infall mass [Gyr]', fontsize=18, color=style['text_color'])
        legend = ax_main.legend(fontsize=13, loc='best', facecolor='black',
                                edgecolor='black')
        for text in legend.get_texts():
            text.set_color('black')

        #ax_histx.set_title(style['title'], fontsize=24, fontweight='bold', color=style['title_color'])
        ax_histx.set_ylabel('Density', fontsize=20, color=style['text_color'])
        ax_histx.tick_params(labelbottom=False)
        ax_histx.legend(fontsize=13)
        ax_histy.set_xlabel('Density', fontsize=20, color=style['text_color'])
        ax_histy.tick_params(labelleft=False)

        plt.savefig(f'{xvar}_{mass}{peri}mass_{var}_combined.pdf', dpi=300,
                    bbox_inches='tight', facecolor=fig.get_facecolor())
        plt.close(fig)

    except Exception as e:
        print(f"Error con var={var}: {e}")
        plt.close('all')
        if not any(r['variable'] == var for r in summary_rows):
            summary_rows.append(empty_row(var))

# ══════════════════════════════════════════════════════════════════════════════
# ── tabla resumen ──────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
if False:
    df_summary = save_summary_table(summary_rows, f'tabla_medianas_{xvar}_{yvar}.pdf')


# rperi afecta al conc? o viceversa
# 
# si snapinf es alto (universo temprano, porque es lookback), la pericenter distance aumenta. Cayó en el universo temprano y obtuvo una dist. pericentro más grande? 
# 

# - Relacion de mratInf1 se pasa a peakmmean, siendo el peakmmean masindirecto y mas secundario efecto.
# 

# alto concentrados son mas relajados, llegan al cluster con vperp  mas baja
# 

# - Relacion snapinf con mratinf, a mayor diferencia entre sat y clust (high mratinf), snap inf demora más (relacion lineal).
# - mratinf lineal con peakmmean
# - fml_b4inf no afecta 75%mass,
# - Peakmmean lineal con massinf, a mayor peak mass, mayor mass inf y además más perdida de masa. Massinf y peakmmean altamente correlacionados. Massinf por sí solo tiene distribución más distinta entre grupo alto y bajo que peakmmean, peakmmean tiene Δ=0.05, massinf tiene Δ=0.10
# - Ninguna relacion entre fml_b4inf y snapinf.
# - Mediana-alta relacion entre mratInf1 y tlookback_peri, e 75%mass
# 

# Encontre que los puntos 75%, 50% y 25%mass son discretos. Varios puntos tienen el mismo 75%mass pero distinto vperp o mclinf. Esto muestra un posible problema. Varios puntos dan el mismo resultado (no es inyectiva la funcion), por lo que seria muy dificil tratar de encontrar el origen de ese punto con esa sola variable, es decir, esto recalca que es un problema multi-dimensional.
# 

# Variables con algo... (todos vistos en histograma 75% y 50%mass)
# 
# massinf
# mclinf (pero solo evidente en 50%mass y since pericenter)
# peakmmean
# pkmsnap (only in 50%mass)
# snapinf (really high in 50%mass y since pericenter, same effect with snapperi)
# really low but SpinBullock kinda affects 
# 

# ### Feature
# 

# categorizar para los distintos features, mratinf (hacer los circulos del scatter mas grande o chicos con eso), si es mas estirado o circular usando btoa (añadir un simbolo).
# 

# que causa el scatter, rperi no es suficiente por si solo para predecir 75%mass o 50%mass, es un problema mas ccomplicado.
# 

# Hacer un resumen/historia desde el inicio del problema, que responden los graficos, hacer las preguntas... rperi afecta, pero tambien lo hace scaleoflastMM, conc o tambien snapperi, etc.
# 

# Primero, en el eje x Tenemos el tiempo que demoro en caer, 0 es mas cerca del inicio del universo asi que cayó muy rapido. Y en el eje y, tenemos la masa del cluster en infall. Podemos ver que la relación es directa y negativa (pearson -0.6). Además, en color tenemos el tiempo en el que ocurrió el peak de masa. viendo esto, podemos ver que a medida que el objeto cayó muy rapido (los de la izquierda), tambien estos tuvieron su peak de masa muy temprano (valor alto de color amarillo)
# 

# ### Manim animation run
# 

# In[24]:


# Sintaxis: !manim [opciones] [archivo] [NombreDeLaClase]
#!manim -pqh --fps 60 manim.py EvolutionaryAnimation


# # Modelo decision Tree
# 

# In[25]:


def normalized_median_absolute_deviation(y_true, y_pred):
        # 1. Calcular los residuos individuales (errores)
        residuos = y_pred - y_true

        # 2. Calcular la mediana central de los residuos
        mediana_residuos = np.median(residuos)

        # 3. CALCULAR LAS DESVIACIONES ABSOLUTAS (el paso que faltaba)
        # Mide qué tan lejos está cada error individual de la mediana de errores
        dev_absoluta = np.abs(residuos - mediana_residuos)

        # 4. Calcular la mediana de esas desviaciones y normalizar con SciPy
        # Dividir por la mediana de una distribución half-normal estándar 
        nmad = np.median(dev_absoluta) / scipy.stats.halfnorm.median()

        return nmad

nmad_scorer = make_scorer(normalized_median_absolute_deviation, greater_is_better=False)


# In[26]:


from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold
from sklearn.metrics import mean_absolute_error

# ── Variables ──
todas_vari = ['fml_b4inf', 'mratInf1', 'vperpinf', 'snapinf',
              'peakmmean', 'masslostP', 'rperi', 'snaptkperisnap', 'peaksnap']
predic_vari = ['fml_b4inf', 'mratInf1', 'vperpinf', 'snapinf',
               'peakmmean', 'masslostP', 'peaksnap']

# ── Limpiar NaN ──
mask_valid = (
    df_sat['25%massLost'].notna()
)
print(f"NaN eliminados: {(~mask_valid).sum()}")
print(f"Samples válidos: {mask_valid.sum()}")

X = df_sat.loc[mask_valid, todas_vari].values
y = df_sat.loc[mask_valid, '25%massLost'].values
groups = df_sat.loc[mask_valid, 'treeidhost'].values

# ── Train/Test split ──
X_train, X_test, y_train, y_test, groups_train, groups_test = train_test_split(
    X, y, groups, test_size=0.354, random_state=42
)

model = DecisionTreeRegressor(max_depth=8, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ── Métricas ──
mae = mean_absolute_error(y_test, y_pred)
nmad = normalized_median_absolute_deviation(y_test, y_pred)

# ── Cross-validation ──
gkf = GroupKFold(n_splits=3)
cv_scores = cross_val_score(
    DecisionTreeRegressor(max_depth=8, random_state=42),
    X, y, groups=groups, cv=gkf, scoring='neg_mean_absolute_error'
)

# ── Print ──
print("=== Indicadores de Error (Test Set) ===")
print(f"MAE:  {mae:.4f}")
print(f"nMAD: {nmad:.4f}")
print(f"\nCV (GroupKFold, -MAE): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── Importancia de features ──
importances = model.feature_importances_
for name, imp in sorted(zip(todas_vari, importances), key=lambda x: -x[1]):
    print(f"  {name:20s} {imp:.4f}")

# ── Plot Real vs Predicción ──
# ── Plot Real vs Predicción ──
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, edgecolor='k', s=20, alpha=0.6,
            label=f'Test set (N = {len(y_test)})')
lims = [0, 5.5]
plt.plot(lims, lims, 'r--', linewidth=1, label='1:1 line')

plt.xlim(0, 5.5)
plt.ylim(0, 5)
plt.xlabel("True value [Gyr]", fontsize=14)
plt.ylabel("Prediction [Gyr]", fontsize=14)
plt.legend(loc='upper left', fontsize=11, framealpha=0.9)
plt.gca().set_facecolor("#eafcff")   
stats_text = f'MAE  = {mae:.3f} Gyr\nnMAD = {nmad:.3f}'
plt.text(0.95, 0.05, stats_text,
         transform=plt.gca().transAxes,
         fontsize=12, fontweight='bold',
         ha='right', va='bottom',
         bbox=dict(facecolor='white', edgecolor='gray',
                   alpha=0.85, boxstyle='round,pad=0.4'))

plt.tight_layout()
plt.savefig('dt_real_vs_pred.pdf', dpi=300)
plt.show()   


# ## Group Split
# 

# In[27]:


predic_vari = ['fml_b4inf','mratInf1','vperpinf','snapinf','peakmmean','masslostP','peaksnap']

todas_vari = ['fml_b4inf','mratInf1','vperpinf','snapinf','peakmmean','masslostP','rperi','snaptkperisnap','peaksnap']

feature = '25%massLost'


X_ALL = df_sat.loc[:, todas_vari].values

df_satP = df_sat.copy()
df_satP.loc[df_satP['peaksnap'] > 0, ['peaksnap', 'peakmmean']] = np.nan

X_PREDIC = df_satP.loc[:, predic_vari].values

y = df_sat[feature].values

groups = df_sat['treeidhost'].values
print(groups.shape)

mask_validos = ~np.isnan(y)

print(f"Datos originales: {len(y)}")
print(f"NaN en y: {np.isnan(y).sum()}")
print(f"Datos válidos: {mask_validos.sum()}")
print()


X_ALL = X_ALL[mask_validos]
X_PREDIC = X_PREDIC[mask_validos]
y = y[mask_validos]
groups = groups[mask_validos]

gss = GroupKFold(n_splits=3,shuffle=True ,random_state=42)
gss.get_n_splits()
print(gss)


# Time from infall to pericenter, Time of peak mass. Definir claro desde donde se miden estos valores
# 

# El tiempo total en caer?
# 

# Normalizar con el tiempo de pericentro? (Si es así, asegurar que todos los satelites pasen lleguen a rperi y no termine su evolucion antes de llegar)
# 

# Normalizar final snap, o otros snaps, etc.
# 

# Todo esta igual, excepto que ahora aplique crossvalidation para que lo haga automatico, me asegure que los peakmmean y peaksnap solo sean los de antes de caer, pero solo para el modelo PRED. Y encontre una posible nueva variable, finalmass y finalsnap, que es la masa final del satelite y cuando llegó a esa masa. Creo buena idea añadir el cuando llegó a la masa final, pero el valor de la masa creo que es data leakage. De todas maneras, esta bastante igual y sin embargo traté de hacer multivariado, poniendo 75% y 50%mass.
# 

# RECordar: El set de datos para el modelo predictivo no tiene los peakmmean o peaksnap despues de que caigan, para que no utilice un peak mas tardio. 
# 

# Nueva
# 

# Revisar variable de tiempo en los graficos de contour
# 

# Si disminuyo el test sample el error aumenta, osea, que se le hace mas dificil al sistema encontrar los casos unicos, osea, que no puede generalizar.
# 

# With this we know how the forest works and how a single tree is just not enough and not that exact
# 

# Ver los datos distribucion de 75%mass
# 

# Aumentar el learning sample no afecta el MAE en predictor, pero si afecta al de todas las variables. Sin embargo, en ambos casos, el sistema aprende y se ajusta demasiado a los datos, es deecir, no puede generalizar; overfitting.
# 

# 

# ****IDEA**** Crear un modelo (IMPOSIBLE), que logre predecir o intentar conocer la duracion de cada linea de evolucion. De esa manera podemos plotear todos los sat. (1915), y además conocer el criterio para el cual la simulacion se deshace de los satelites poco masivos.
# 

# Crear un modelo que prediga cuando ocurre la massloss y que porcentaje es realmente, ya que los 0.75 son numeros fijos que ponemos nosotros y solo obtenemos el punto mas cercano a este, y este no tiene realmente el 0.75, puede tener 0.78,0.74,etc.
# 

# Graficar los efectos de time to peakmmean y como afecta al target, da ruido los que tienen peak mass after de infall?
# 

# Optuna libreria de python
# 

# real v pred
# 

# # Modelo RF
# 

# params = {
#         'n_estimators': trial.suggest_int('n_estimators', 50, 300, step=50),
#         'max_depth': trial.suggest_int('max_depth', 4, 15),
#         'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
#         'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
#         'max_features': trial.suggest_float('max_features', 0.5, 1.0),
#         'random_state': 67,
#         'n_jobs': -1
#     }
# 
# Al inicio utilicé estos valores para optuna, ahora aumenté los rangos drasticamente para ver que sucede, ya que el MAE esta atorado, tambien haré otra optuna usando NMAD.
# 

# In[28]:


todas_vari = ['fml_b4inf','mratInf1','vperpinf','snapinf','peakmmean','masslostP','conc','nsats','btoa','SpinBullock','scaleoflastMM','rperi','snaptkperisnap','peaksnap'] # Este utiliza df_sat que tiene más datos de peaksnap e peakmmean que predic.

predic_vari = ['fml_b4inf','mratInf1','vperpinf','snapinf','peakmmean','masslostP','peaksnap','conc','nsats','btoa','SpinBullock','scaleoflastMM']

feature = '25%massLost'

X_ALL = df_sat.loc[:, todas_vari].values
X_PREDIC = df_satP.loc[:, predic_vari].values
y_PREDIC = df_satP[feature].values
y = df_sat[feature].values
groups = df_sat['treeidhost'].values

n_est = 100  # número de árboles en el RF
max_dept = 8
variri= 'vperpinf'
# ============================================
# FILTRAR NaN EN y
# ============================================

mask_validos = ~np.isnan(y)
mask_validosP = ~np.isnan(y_PREDIC)

print(f"Datos originales: {len(y)}")
print(f"NaN en y: {np.isnan(y).sum()}")
print(f"Datos válidos: {mask_validos.sum()}")
print()
print(f"Datos originales: {len(y_PREDIC)}")
print(f"NaN en y: {np.isnan(y_PREDIC).sum()}")
print(f"Datos válidos: {mask_validosP.sum()}")
print()


X_ALL = X_ALL[mask_validos]
X_PREDIC = X_PREDIC[mask_validosP]
y_PREDIC = y_PREDIC[mask_validosP]
groupsP = groups[mask_validosP]
y = y[mask_validos]
groups = groups[mask_validos]

# ============================================
# MODELOS Y VALIDACIÓN CRUZADA
# ============================================

modelo_ALL = RandomForestRegressor(
    n_estimators=n_est,
    max_depth=max_dept,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

modelo_PREDIC = RandomForestRegressor(
    n_estimators=n_est,
    max_depth=max_dept,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

gss = GroupKFold(n_splits=3, shuffle=True,random_state=42)

# Tu diccionario de métricas modificado
scoring = {
    'mae': 'neg_mean_absolute_error',
    'nmad': nmad_scorer
}

scoresALL = cross_validate(
    modelo_ALL, X_ALL, y,
    groups=groups,
    cv=gss,
    scoring=scoring,
    return_train_score=True,
    n_jobs=-1
)

scoresPRED = cross_validate(
    modelo_PREDIC, X_PREDIC, y_PREDIC,
    groups=groupsP,
    cv=gss,
    scoring=scoring,
    return_train_score=True,
    n_jobs=-1
)


# ============================================
# SPLITS FIJOS PARA GRÁFICOS
# ============================================

splitter = GroupKFold(n_splits=3, shuffle=True, random_state=42)
train_idx_ALL, test_idx_ALL = next(splitter.split(X_ALL, y, groups))

df_sat_valid = df_sat.loc[mask_validos].reset_index(drop=True)

peakmmean_test_ALL = df_sat_valid.iloc[test_idx_ALL][variri].to_numpy()

X_trainALL, X_testALL = X_ALL[train_idx_ALL], X_ALL[test_idx_ALL]
y_trainALL, y_testALL = y[train_idx_ALL], y[test_idx_ALL]

modelo_ALL.fit(X_trainALL, y_trainALL)
y_predALL = modelo_ALL.predict(X_testALL)
resALL = y_testALL - y_predALL

#train_idx_PREDIC, test_idx_PREDIC = next(splitter.split(X_PREDIC, y_PREDIC, groupsP))
df_satP_valid = df_satP.loc[mask_validosP].reset_index(drop=True)

peakmmean_test_PRED = df_satP_valid.iloc[test_idx_ALL][variri].to_numpy()

X_trainPRED, X_testPRED = X_PREDIC[train_idx_ALL], X_PREDIC[test_idx_ALL]
y_trainPRED, y_testPRED = y_PREDIC[train_idx_ALL], y_PREDIC[test_idx_ALL]

modelo_PREDIC.fit(X_trainPRED, y_trainPRED)
y_predPRED = modelo_PREDIC.predict(X_testPRED)
resPRED = y_testPRED - y_predPRED

# ── umbrales de peakmmean ─────────────────────────────────────────────────────
q_low_peakmmean  = np.quantile(df_sat[variri], 0.33)
q_high_peakmmean = np.quantile(df_sat[variri], 0.67)

def get_markers_peakmmean(peaksnap_test):
    markers = []
    for v in peaksnap_test:
        if v < q_low_peakmmean:
            markers.append('s')    # cuadrado = Low
        elif v > q_high_peakmmean:
            markers.append('x')    # cruz = High
        else:
            markers.append('o')    # círculo = Medium
    return markers

# ============================================
# GRÁFICO 1: PREDICHO vs REAL, CON BANDA ±MAE
# ============================================

mae_ALL  = -scoresALL['test_mae'].mean()
mae_PRED = -scoresPRED['test_mae'].mean()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

def plot_pred_vs_real(ax, y_true, y_pred, mae, color, title, text, text_x, ha, edge, backcolor, markers):
    lims = np.array([min(y_true.min(), y_pred.min()),
                     max(y_true.max(), y_pred.max())])

    #ax.fill_between(lims, lims - mae, lims + mae,
    #                color='red', alpha=0.2, zorder=1)

    # ── scatter por tipo de marker ──────────────────────────────────────────
    for mk, label in [('.', f'Medium {variri}'), ('s', f'Low {variri}'), ('x', f'High {variri}')]:
        mask = np.array([m == mk for m in markers])
        if mask.any():
            ax.scatter(y_true[mask], y_pred[mask], color=color,
                       alpha=0.6, s=50, zorder=2, label=label)

    ax.plot(lims, lims, color='r', ls='--', zorder=3)
    ax.set_facecolor(backcolor)
    ax.set_xlim(lims)
    ax.set_ylim(0.5, 3.1)
    ax.set_xlabel('Real value', fontsize=14)
    if title == 'Modelo PRED':
        ax.set_ylabel('', fontsize=16)
        ax.tick_params(left=False, labelleft=False)
    else:
        ax.set_ylabel('Predicted value', fontsize=14)
    ax.set_title(title, fontsize=22, fontweight='bold')
    #ax.grid(True, alpha=0.3)
    #ax.legend(loc='lower right', fontsize=12)

    ax.text(text_x, 0.76, text, transform=ax.transAxes,
            fontsize=19, fontweight='bold', color='black', ha=ha, va='bottom',
            bbox=dict(facecolor='white', edgecolor=edge, alpha=0.9,
                      boxstyle='round,pad=0.5', linewidth=2))   

def metrics_from_cv(scores):
    return {
        'mae' : (-scores['test_mae'].mean(),  scores['test_mae'].std()),
        'nmad': (-scores['test_nmad'].mean(), scores['test_nmad'].std()),
    }

m_ALL  = metrics_from_cv(scoresALL)
m_PRED = metrics_from_cv(scoresPRED)

def metrics_text(m):
    return (f"MAE = {m['mae'][0]:.3f} ± {m['mae'][1]:.3f}\n"
            f"NMAD = {m['nmad'][0]:.3f} ± {m['nmad'][1]:.3f}")

mae_ALL,  mae_PRED  = m_ALL['mae'][0],  m_PRED['mae'][0]
text_ALL,  text_PRED = metrics_text(m_ALL), metrics_text(m_PRED)

plot_pred_vs_real(axes[0], y_testALL,  y_predALL,  mae_ALL,  'steelblue',
                  'ALL model',  text_ALL,  0.98, 'right', 'steelblue', '#e6f7ff',
                  get_markers_peakmmean(peakmmean_test_ALL))
plot_pred_vs_real(axes[1], y_testPRED, y_predPRED, mae_PRED, 'green',
                  'PRED model', text_PRED, 0.02, 'left',  'green', '#e6ffe6',
                  get_markers_peakmmean(peakmmean_test_PRED))   

#plt.suptitle(f'Target: {feature}', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'residuals_{feature}.pdf', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# GRÁFICO 2: FEATURE IMPORTANCE
# ============================================


# Compute permutation importance for both models
result_ALL = permutation_importance(
    modelo_ALL, X_testALL, y_testALL,
    n_repeats=30, random_state=42, n_jobs=-1
)
result_PREDIC = permutation_importance(
    modelo_PREDIC, X_testPRED, y_testPRED,
    n_repeats=30, random_state=42, n_jobs=-1
)

importancias_ALL = result_ALL.importances_mean
importancias_PREDIC = result_PREDIC.importances_mean

fig, axes = plt.subplots(1, 2, figsize=(18, max(8, len(todas_vari) * 0.35)))

# --- ALL model ---
orden_ALL = np.argsort(importancias_ALL)
labels_ALL = [var_labels.get(todas_vari[i], todas_vari[i]) for i in orden_ALL]
colors_ALL = ['darkblue' if importancias_ALL[i] > importancias_ALL.mean() else 'lightblue'
              for i in orden_ALL]

axes[0].barh(range(len(orden_ALL)), importancias_ALL[orden_ALL],
             xerr=result_ALL.importances_std[orden_ALL],
             color=colors_ALL, edgecolor='black')
axes[0].set_yticks(range(len(orden_ALL)))
axes[0].set_yticklabels(labels_ALL, fontsize=18)
axes[0].set_xlabel('Increase in mae [Gyr]', fontsize=19, fontweight='bold')
#axes[0].set_title(f'Permutation Importance — ALL ({len(todas_vari)} variables)',
#                  fontsize=13, fontweight='bold')
axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
axes[0].grid(True, alpha=0.3, axis='x')

# --- PREDIC model ---
orden_PREDIC = np.argsort(importancias_PREDIC)
labels_PREDIC = [var_labels.get(predic_vari[i], predic_vari[i]) for i in orden_PREDIC]
colors_PREDIC = ['darkgreen' if importancias_PREDIC[i] > importancias_PREDIC.mean() else 'lightgreen'
                 for i in orden_PREDIC]

axes[1].barh(range(len(orden_PREDIC)), importancias_PREDIC[orden_PREDIC],
             xerr=result_PREDIC.importances_std[orden_PREDIC],
             color=colors_PREDIC, edgecolor='black')
axes[1].set_yticks(range(len(orden_PREDIC)))
axes[1].set_yticklabels(labels_PREDIC, fontsize=18)
axes[1].set_xlabel('Increase in mae [Gyr]', fontsize=19, fontweight='bold')
#axes[1].set_title(f'Permutation Importance — PREDIC ({len(predic_vari)} variables)',
   #               fontsize=13, fontweight='bold')
axes[1].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
axes[1].grid(True, alpha=0.3, axis='x')

#plt.suptitle(f'Permutation Importance — Target: {feature}, Optimized hyperparameters',
#             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'permutation_importance_{feature}.pdf', dpi=300, bbox_inches='tight')
plt.show()   
# ============================================
# GRÁFICO 3: CURVAS DE APRENDIZAJE
# ============================================

train_sizes = np.linspace(0.1, 1.0, 10)

train_sizes_abs_ALL, train_scores_ALL, test_scores_ALL = learning_curve(modelo_ALL,
    X_ALL, y, groups=groups,
    cv=GroupKFold(n_splits=10, shuffle=True, random_state=42),
    train_sizes=train_sizes,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)

train_mae_ALL = -train_scores_ALL.mean(axis=1)
test_mae_ALL = -test_scores_ALL.mean(axis=1)
train_std_ALL = train_scores_ALL.std(axis=1)
test_std_ALL = test_scores_ALL.std(axis=1)

train_sizes_abs_PREDIC, train_scores_PREDIC, test_scores_PREDIC = learning_curve(modelo_PREDIC,
    X_PREDIC, y_PREDIC, groups=groupsP,
    cv=GroupKFold(n_splits=10, shuffle=True, random_state=42),
    train_sizes=train_sizes,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)

train_mae_PREDIC = -train_scores_PREDIC.mean(axis=1)
test_mae_PREDIC = -test_scores_PREDIC.mean(axis=1)
train_std_PREDIC = train_scores_PREDIC.std(axis=1)
test_std_PREDIC = test_scores_PREDIC.std(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Gráfico ALL
axes[0].plot(train_sizes_abs_ALL, train_mae_ALL, 'o-', color='steelblue', linewidth=2.5, 
            markersize=8, label='Train MAE')
axes[0].plot(train_sizes_abs_ALL, test_mae_ALL, 'o-', color='tomato', linewidth=2.5, 
            markersize=8, label='Test MAE')
axes[0].fill_between(train_sizes_abs_ALL, train_mae_ALL - train_std_ALL, train_mae_ALL + train_std_ALL,
                     alpha=0.2, color='steelblue')
axes[0].fill_between(train_sizes_abs_ALL, test_mae_ALL - test_std_ALL, test_mae_ALL + test_std_ALL,
                     alpha=0.2, color='tomato')

axes[0].set_ylim(0.25,.8)
axes[0].set_ylabel('MAE',fontsize=17)
axes[0].set_title('Todas las var.')
axes[0].legend(fontsize=15)
axes[0].grid(True, alpha=0.3)

axes[1].plot(train_sizes_abs_PREDIC, train_mae_PREDIC, 'o-', color='steelblue', linewidth=2.5, 
            markersize=8, label='Train MAE')
axes[1].plot(train_sizes_abs_PREDIC, test_mae_PREDIC, 'o-', color='tomato', linewidth=2.5, 
            markersize=8, label='Test MAE')
axes[1].fill_between(train_sizes_abs_PREDIC, train_mae_PREDIC - train_std_PREDIC, train_mae_PREDIC + train_std_PREDIC,
                     alpha=0.2, color='steelblue')
axes[1].fill_between(train_sizes_abs_PREDIC, test_mae_PREDIC - test_std_PREDIC, test_mae_PREDIC + test_std_PREDIC,
                     alpha=0.2, color='tomato')
axes[1].set_ylim(0.25,.8)
axes[1].set_ylabel('MAE',fontsize=17)
axes[1].set_title('SOLO PREDICTORAS')
axes[1].legend(fontsize=15)
axes[1].grid(True, alpha=0.3)
plt.savefig(f'RF_ln_ALL{feature}.pdf', dpi=300, bbox_inches='tight')

plt.show()


# ## Mejor optimizao MAE
# 

# Recordar: AL principio utilizamos 'fml_b4inf','mratInf1','vperpinf','conc','SpinBullock','snapinf','scaleoflastMM',
#                'nsats','peakmmean','btoa','masslostP','peaksnap' + (No predictivo:) snaptkperisnap y 'rperi'.
# 
# Ya que las variables de clusters no ayudan en nada y de hecho aumentan el error del RF, sacamos esas variables: conc, scaleoflastMM, btoa y nsats, SpinBullock.
# 

# 
# 
# Sacar las variables de cluster mejoró el modelo, y poner massinf no le afectó y sacar mclinf ayudó.
# 

# In[29]:


if 'p' in 'q_PePe':
    print('yes')


# In[30]:


todas_vari = ['mratInf1','snapinf','peakmmean','masslostP','SpinBullock','scaleoflastMM','rperi','snaptkperisnap','peaksnap'] # Este utiliza df_sat que tiene más datos de peaksnap e peakmmean que predic.

predic_vari = ['fml_b4inf','vperpinf','snapinf','peakmmean','masslostP','peaksnap','scaleoflastMM']

feature = '25%massLost'

X_ALL = df_sat.loc[:, todas_vari].values
X_PREDIC = df_satP.loc[:, predic_vari].values
y_PREDIC = df_satP[feature].values
y = df_sat[feature].values
groups = df_sat['treeidhost'].values

n_est = 100  # número de árboles en el RF
max_dept = 8
variri_pred= 'vperpinf'
variri_all= 'rperi'
# ============================================
# FILTRAR NaN EN y
# ============================================

mask_validos = ~np.isnan(y)
mask_validosP = ~np.isnan(y_PREDIC)

print(f"Datos originales: {len(y)}")
print(f"NaN en y: {np.isnan(y).sum()}")
print(f"Datos válidos: {mask_validos.sum()}")
print()
print(f"Datos originales: {len(y_PREDIC)}")
print(f"NaN en y: {np.isnan(y_PREDIC).sum()}")
print(f"Datos válidos: {mask_validosP.sum()}")
print()


X_ALL = X_ALL[mask_validos]
X_PREDIC = X_PREDIC[mask_validosP]
y_PREDIC = y_PREDIC[mask_validosP]
groupsP = groups[mask_validosP]
y = y[mask_validos]
groups = groups[mask_validos]

# ============================================
# MODELOS Y VALIDACIÓN CRUZADA
# ============================================

modelo_ALL = RandomForestRegressor(
    n_estimators=n_est,
    max_depth=max_dept,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

modelo_PREDIC = RandomForestRegressor(
    n_estimators=n_est,
    max_depth=max_dept,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

gss = GroupKFold(n_splits=3, shuffle=True,random_state=42)

# Tu diccionario de métricas modificado
scoring = {
    'mae': 'neg_mean_absolute_error',
    'nmad': nmad_scorer
}

scoresALL = cross_validate(
    modelo_ALL, X_ALL, y,
    groups=groups,
    cv=gss,
    scoring=scoring,
    return_train_score=True,
    n_jobs=-1
)

scoresPRED = cross_validate(
    modelo_PREDIC, X_PREDIC, y_PREDIC,
    groups=groupsP,
    cv=gss,
    scoring=scoring,
    return_train_score=True,
    n_jobs=-1
)


# ============================================
# SPLITS FIJOS PARA GRÁFICOS
# ============================================

splitter = GroupKFold(n_splits=3, shuffle=True, random_state=42)
train_idx_ALL, test_idx_ALL = next(splitter.split(X_ALL, y, groups))

df_sat_valid = df_sat.loc[mask_validos].reset_index(drop=True)

peakmmean_test_ALL = df_sat_valid.iloc[test_idx_ALL][variri_all].to_numpy()

X_trainALL, X_testALL = X_ALL[train_idx_ALL], X_ALL[test_idx_ALL]
y_trainALL, y_testALL = y[train_idx_ALL], y[test_idx_ALL]

modelo_ALL.fit(X_trainALL, y_trainALL)
y_predALL = modelo_ALL.predict(X_testALL)
resALL = y_testALL - y_predALL

#train_idx_PREDIC, test_idx_PREDIC = next(splitter.split(X_PREDIC, y_PREDIC, groupsP))
df_satP_valid = df_satP.loc[mask_validosP].reset_index(drop=True)

peakmmean_test_PRED = df_satP_valid.iloc[test_idx_ALL][variri_pred].to_numpy()

X_trainPRED, X_testPRED = X_PREDIC[train_idx_ALL], X_PREDIC[test_idx_ALL]
y_trainPRED, y_testPRED = y_PREDIC[train_idx_ALL], y_PREDIC[test_idx_ALL]

modelo_PREDIC.fit(X_trainPRED, y_trainPRED)
y_predPRED = modelo_PREDIC.predict(X_testPRED)
resPRED = y_testPRED - y_predPRED

# ── umbrales de peakmmean ─────────────────────────────────────────────────────
q_low_peakmmean  = np.quantile(df_sat[variri_all], 0.33)
q_high_peakmmean = np.quantile(df_sat[variri_all], 0.67)
q_low_peakmmeanP  = np.quantile(df_sat[variri_pred], 0.33)
q_high_peakmmeanP = np.quantile(df_sat[variri_pred], 0.67)

def get_markers_peakmmean(values, pred=False):
    """Asigna marcadores según los terciles de la variable ALL o PRED."""
    if pred:
        q_low, q_high = q_low_peakmmeanP, q_high_peakmmeanP
    else:
        q_low, q_high = q_low_peakmmean, q_high_peakmmean

    return [
        's' if v < q_low else 'x' if v > q_high else 'o'
        for v in values
    ]

# ============================================
# GRÁFICO 1: PREDICHO vs REAL, CON BANDA ±MAE
# ============================================

mae_ALL  = -scoresALL['test_mae'].mean()
mae_PRED = -scoresPRED['test_mae'].mean()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

def plot_pred_vs_real(ax, y_true, y_pred, mae, color, title, text, text_x, ha, edge, backcolor, markers):
    lims = np.array([min(y_true.min(), y_pred.min()),
                     max(y_true.max(), y_pred.max())])

    #ax.fill_between(lims, lims - mae, lims + mae,
    #                color='red', alpha=0.2, zorder=1)

    # ── scatter por tipo de marker ──────────────────────────────────────────
    for mk, label in [('.', f'Medium {variri}'), ('s', f'Low {variri}'), ('x', f'High {variri}')]:
        mask = np.array([m == mk for m in markers])
        if mask.any():
            ax.scatter(y_true[mask], y_pred[mask], color=color,
                       alpha=0.6, s=50, zorder=2, label=label)

    ax.plot(lims, lims, color='r', ls='--', zorder=3)
    ax.set_facecolor(backcolor)
    ax.set_xlim(lims)
    ax.set_ylim(0.5, 3.1)
    ax.set_xlabel('Real value', fontsize=14)
    if title == 'Modelo PRED':
        ax.set_ylabel('', fontsize=16)
        ax.tick_params(left=False, labelleft=False)
    else:
        ax.set_ylabel('Predicted value', fontsize=14)
    ax.set_title(title, fontsize=22, fontweight='bold')
    ax.grid(True, alpha=0.3)
    #ax.legend(loc='lower right', fontsize=12)

    ax.text(text_x, 0.76, text, transform=ax.transAxes,
            fontsize=19, fontweight='bold', color='black', ha=ha, va='bottom',
            bbox=dict(facecolor='white', edgecolor=edge, alpha=0.9,
                      boxstyle='round,pad=0.5', linewidth=2))   

def metrics_from_cv(scores):
    return {
        'mae' : (-scores['test_mae'].mean(),  scores['test_mae'].std()),
        'nmad': (-scores['test_nmad'].mean(), scores['test_nmad'].std()),
    }

m_ALL  = metrics_from_cv(scoresALL)
m_PRED = metrics_from_cv(scoresPRED)

def metrics_text(m):
    return (f"MAE = {m['mae'][0]:.3f} ± {m['mae'][1]:.3f}\n"
            f"NMAD = {m['nmad'][0]:.3f} ± {m['nmad'][1]:.3f}")

mae_ALL,  mae_PRED  = m_ALL['mae'][0],  m_PRED['mae'][0]
text_ALL,  text_PRED = metrics_text(m_ALL), metrics_text(m_PRED)

plot_pred_vs_real(axes[0], y_testALL,  y_predALL,  mae_ALL,  'steelblue',
                  'Modelo ALL',  text_ALL,  0.98, 'right', 'steelblue', '#e6f7ff',
                  get_markers_peakmmean(peakmmean_test_ALL))
plot_pred_vs_real(axes[1], y_testPRED, y_predPRED, mae_PRED, 'green',
                  'Modelo PRED', text_PRED, 0.02, 'left',  'green', '#e6ffe6',
                  get_markers_peakmmean(peakmmean_test_PRED,True))   

plt.suptitle(f'Reduced variables', fontsize=22, fontweight='bold')
plt.tight_layout()
plt.savefig(f'residuals_{feature}.pdf', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# GRÁFICO 2: FEATURE IMPORTANCE
# ============================================


fig, axes = plt.subplots(1, 2, figsize=(18, max(8, len(todas_vari) * 0.35)))

importancias_ALL = modelo_ALL.feature_importances_
orden_ALL = np.argsort(importancias_ALL)
labels_ALL = [var_labels.get(todas_vari[i], todas_vari[i]) for i in orden_ALL]
colors_ALL = ['darkblue' if importancias_ALL[i] > importancias_ALL.mean() else 'lightblue' 
              for i in orden_ALL]

axes[0].barh(range(len(orden_ALL)), importancias_ALL[orden_ALL], color=colors_ALL, edgecolor='black')
axes[0].set_yticks(range(len(orden_ALL)))
axes[0].set_yticklabels(labels_ALL, fontsize=10)
axes[0].set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
axes[0].set_title(f'Random Forest — ALL ({len(todas_vari)} variables)', fontsize=13, fontweight='bold')
axes[0].grid(True, alpha=0.3, axis='x')

importancias_PREDIC = modelo_PREDIC.feature_importances_
orden_PREDIC = np.argsort(importancias_PREDIC)
labels_PREDIC = [var_labels.get(predic_vari[i], predic_vari[i]) for i in orden_PREDIC]
colors_PREDIC = ['darkgreen' if importancias_PREDIC[i] > importancias_PREDIC.mean() else 'lightgreen' 
                 for i in orden_PREDIC]

axes[1].barh(range(len(orden_PREDIC)), importancias_PREDIC[orden_PREDIC], color=colors_PREDIC, edgecolor='black')
axes[1].set_yticks(range(len(orden_PREDIC)))
axes[1].set_yticklabels(labels_PREDIC, fontsize=10)
axes[1].set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
axes[1].set_title(f'Random Forest — PREDIC ({len(predic_vari)} variables)', fontsize=13, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='x')

plt.suptitle(f'Feature Importance — Target: {feature}', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'feature_importance_{feature}.pdf', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# GRÁFICO 3: CURVAS DE APRENDIZAJE
# ============================================

train_sizes = np.linspace(0.1, 1.0, 10)

train_sizes_abs_ALL, train_scores_ALL, test_scores_ALL = learning_curve(modelo_ALL,
    X_ALL, y, groups=groups,
    cv=GroupKFold(n_splits=10, shuffle=True, random_state=42),
    train_sizes=train_sizes,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)

train_mae_ALL = -train_scores_ALL.mean(axis=1)
test_mae_ALL = -test_scores_ALL.mean(axis=1)
train_std_ALL = train_scores_ALL.std(axis=1)
test_std_ALL = test_scores_ALL.std(axis=1)

train_sizes_abs_PREDIC, train_scores_PREDIC, test_scores_PREDIC = learning_curve(modelo_PREDIC,
    X_PREDIC, y_PREDIC, groups=groupsP,
    cv=GroupKFold(n_splits=10, shuffle=True, random_state=42),
    train_sizes=train_sizes,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)

train_mae_PREDIC = -train_scores_PREDIC.mean(axis=1)
test_mae_PREDIC = -test_scores_PREDIC.mean(axis=1)
train_std_PREDIC = train_scores_PREDIC.std(axis=1)
test_std_PREDIC = test_scores_PREDIC.std(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Gráfico ALL
axes[0].plot(train_sizes_abs_ALL, train_mae_ALL, 'o-', color='steelblue', linewidth=2.5, 
            markersize=8, label='Train MAE')
axes[0].plot(train_sizes_abs_ALL, test_mae_ALL, 'o-', color='tomato', linewidth=2.5, 
            markersize=8, label='Test MAE')
axes[0].fill_between(train_sizes_abs_ALL, train_mae_ALL - train_std_ALL, train_mae_ALL + train_std_ALL,
                     alpha=0.2, color='steelblue')
axes[0].fill_between(train_sizes_abs_ALL, test_mae_ALL - test_std_ALL, test_mae_ALL + test_std_ALL,
                     alpha=0.2, color='tomato')

axes[0].set_ylim(0.25,.8)
axes[0].set_ylabel('MAE',fontsize=17)
axes[0].set_title('Todas las var.')
axes[0].legend(fontsize=15)
axes[0].grid(True, alpha=0.3)

axes[1].plot(train_sizes_abs_PREDIC, train_mae_PREDIC, 'o-', color='steelblue', linewidth=2.5, 
            markersize=8, label='Train MAE')
axes[1].plot(train_sizes_abs_PREDIC, test_mae_PREDIC, 'o-', color='tomato', linewidth=2.5, 
            markersize=8, label='Test MAE')
axes[1].fill_between(train_sizes_abs_PREDIC, train_mae_PREDIC - train_std_PREDIC, train_mae_PREDIC + train_std_PREDIC,
                     alpha=0.2, color='steelblue')
axes[1].fill_between(train_sizes_abs_PREDIC, test_mae_PREDIC - test_std_PREDIC, test_mae_PREDIC + test_std_PREDIC,
                     alpha=0.2, color='tomato')
axes[1].set_ylim(0.25,.8)
axes[1].set_ylabel('MAE',fontsize=17)
axes[1].set_title('SOLO PREDICTORAS')
axes[1].legend(fontsize=15)
axes[1].grid(True, alpha=0.3)
plt.savefig(f'RF_ln_ALL{feature}.pdf', dpi=300, bbox_inches='tight')

plt.show()


# En ambos modelos no importan demasiado los sgtes:
# 
# - Sat. count
# - Cluster flattening (b/a)
# - Conc
# - Scale of last MM
# - Mass lost between peak and infall
# - Bullock spin
# 
# Los que si importan:
# 
# - Rperi (Solo modelo ALL)
# - Vperp
# - Peak mass
# - masslostP (Mass lost b4 infall since peak)
# - snapinf
# - peaksnap
# - snapperi-snapinf
# 

# ### Sin parametrizar:
# Modelo ALL:                 Modelo PRED:    
# R²=     0.137 +- 0.045      0.149 +- 0.011
# MAE=    0.566               0.568
# NMAD=   0.587               0.604
# 
# ### Con optimizacion OPTUNA:
# Modelo ALL:                 Modelo PRED:    
# R²=     0.137 +- 0.045      0.149 +- 0.011
# MAE=    0.566               0.568
# NMAD=   0.259               0.259
# 

# ### OPtimizao
# 

# In[31]:


if False:
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 10, 50),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 32),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15),
            'max_features': trial.suggest_float('max_features', 0.3, 1),
            'random_state': 42,
            'n_jobs': 1
        }

        model = RandomForestRegressor(**params)
        gss = GroupKFold(n_splits=3, shuffle=True, random_state=42)

        scoring_dict = {
            'mae': 'neg_mean_absolute_error',
            'nmad': nmad_scorer
        }

        scores = cross_validate(
            model, X_PREDIC, y_PREDIC,
            groups=groupsP,
            cv=gss,
            scoring=scoring_dict,
            n_jobs=1
        )

        mean_mae = np.mean(scores['test_mae'])
        mean_nmad = np.mean(scores['test_nmad'])
        print(f"  MAE: {mean_mae:.4f} | nMAD: {mean_nmad:.4f}")   
        return mean_mae, mean_nmad   


    study_PRED = optuna.create_study(directions=['maximize', 'maximize'])
    study_PRED.optimize(objective, n_trials=2000, n_jobs=-1)

    # Resultados del mejor modelo
    for idx, trial in enumerate(study_PRED.best_trials):
        mae_val, nmad_val = trial.values
        print(f"\n[Modelo Opción {idx+1}]:")
        print(f"  MAE:  {-mae_val:.4f}")   # Volver a positivo para lectura
        print(f"  NMAD: {-nmad_val:.4f}")  # Volver a positivo para lectura
        print(f"  Parámetros clave: max_depth={trial.params['max_depth']}, min_samples_leaf={trial.params['min_samples_leaf']}")

    optuna.visualization.plot_pareto_front(
        study_PRED, target_names=["MAE", "NMAD"]
    )

    optuna.visualization.plot_param_importances(
        study_PRED,
        target=lambda t: -t.values[0],  # negar porque maximizas neg_MAE
        target_name="MAE"
    )   


# In[ ]:





# ![](attachment:image.pdf)
# 

# In[ ]:





# ![](attachment:image.pdf)
# 

# In[32]:


if False:
    def objective(trial):
        params = {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                    'max_depth': trial.suggest_int('max_depth', 10, 50),
                    'min_samples_split': trial.suggest_int('min_samples_split', 2, 32),
                    'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15),
                    'max_features': trial.suggest_float('max_features', 0.3, 1),
                    'random_state': 42,
                    'n_jobs': 1
                }

        model = RandomForestRegressor(**params)
        gss = GroupKFold(n_splits=3, shuffle=True, random_state=42)

        scoring_dict = {
            'mae': 'neg_mean_absolute_error',
            'nmad': nmad_scorer
        }

        scores = cross_validate(
            model, X_ALL, y,
            groups=groups,
            cv=gss,
            scoring=scoring_dict,
            n_jobs=1
        )

        mean_mae = np.mean(scores['test_mae'])
        mean_nmad = np.mean(scores['test_nmad'])

        return mean_mae, mean_nmad


    study_ALL = optuna.create_study(directions=['maximize', 'maximize'])
    study_ALL.optimize(objective, n_trials=2000, n_jobs=-1)
    # Resultados del mejor modelo
    for idx, trial in enumerate(study_ALL.best_trials):
        mae_val, nmad_val = trial.values
        print(f"\n[Modelo Opción {idx+1}]:")
        print(f"  MAE:  {-mae_val:.4f}")   # Volver a positivo para lectura
        print(f"  NMAD: {-nmad_val:.4f}")  # Volver a positivo para lectura
        print(f"  Parámetros clave: max_depth={trial.params['max_depth']}, min_samples_leaf={trial.params['min_samples_leaf']}")

    optuna.visualization.plot_pareto_front(
        study_ALL, target_names=["MAE", "NMAD"]
    )
    optuna.visualization.plot_param_importances(
        study_ALL,
        target=lambda t: -t.values[0],  # negar porque maximizas neg_MAE
        target_name="MAE"
    )   


# In[ ]:





# ![](attachment:image.pdf)
# 

# In[ ]:





# ![](attachment:image.pdf)
# 

# In[33]:


if False:
    splitter = GroupKFold(n_splits=3, shuffle=True, random_state=42)

    train_idx_PRED, test_idx_PRED = next(splitter.split(X_PREDIC, y, groups))

    X_trainPRED, X_testPRED = X_PREDIC[train_idx_PRED], X_PREDIC[test_idx_PRED]
    y_trainPRED, y_testPRED = y[train_idx_PRED], y[test_idx_PRED]
    # Triales no dominados (front de Pareto)
    pareto_trials = study_PRED.best_trials  # lista de todos los no-dominados

    # Elegir el de mejor MAE dentro del front
    best = min(pareto_trials, key=lambda t: -t.values[0])  # neg_MAE más alto = MAE más bajo
    print(f"MAE: {-best.values[0]:.4f}, NMAD: {best.values[1]:.4f}")
    print(best.params)   
    mejores_params = best.params
    # Asegurar que use todos los núcleos para el entrenamiento final
    mejores_params['n_jobs'] = -1 

    modelo_final_PREDIC = RandomForestRegressor(**mejores_params, random_state=42)

    print("=== Best parameters ===")
    for k, v in mejores_params.items():
        print(f"{k}: {v}")

    train_idx_ALL, test_idx_ALL = next(splitter.split(X_ALL, y, groups))

    X_trainALL, X_testALL = X_ALL[train_idx_ALL], X_ALL[test_idx_ALL]
    y_trainALL, y_testALL = y[train_idx_ALL], y[test_idx_ALL]

    # Triales no dominados (front de Pareto)
    pareto_trials = study_ALL.best_trials  # lista de todos los no-dominados

    # Elegir el de mejor MAE dentro del front
    best = min(pareto_trials, key=lambda t: -t.values[0])  # neg_MAE más alto = MAE más bajo
    print(f"MAE: {-best.values[0]:.4f}, NMAD: {best.values[1]:.4f}")
    print(best.params)   
    mejores_params = best.params
    # Asegurar que use todos los núcleos para el entrenamiento final
    mejores_params['n_jobs'] = -1 

    modelo_final_ALL = RandomForestRegressor(**mejores_params, random_state=42)

    print("=== Best parameters ===")
    for k, v in mejores_params.items():
        print(f"{k}: {v}")


    joblib.dump(modelo_final_ALL,    'modelo_final_ALL.joblib')
    joblib.dump(modelo_final_PREDIC, 'modelo_final_PREDIC.joblib')


# # Carga modelos antiguos
# 

# In[34]:


# para cargar:
modelo_final_ALL    = joblib.load('modelo_final_ALL.joblib')
modelo_final_PREDIC = joblib.load('modelo_final_PREDIC.joblib')


# In[35]:


feature = '25%massLost'

# ============================================
# FILTRAR NaN EN y
# ============================================

#gss = GroupKFold(n_splits=3, shuffle=True, random_state=1)

gss= GroupKFold(n_splits=3,shuffle=True,random_state=42)

# Tu diccionario de métricas modificado
scoring = {'mae': 'neg_mean_absolute_error',
    'nmad': nmad_scorer
}

scoresALL = cross_validate(
    modelo_final_ALL, X_ALL, y,
    groups=groups,
    cv=gss,
    scoring=scoring,
    return_train_score=True,
    n_jobs=-1
)

scoresPRED = cross_validate(
    modelo_final_PREDIC, X_PREDIC, y_PREDIC,
    groups=groupsP,
    cv=gss,
    scoring=scoring,
    return_train_score=True,
    n_jobs=-1
)

# ============================================
# SPLITS FIJOS PARA GRÁFICOS
# ============================================

# Usamos el mismo GroupKFold que ya definiste (gss) y tomamos el primer fold
train_idx_ALL, test_idx_ALL = next(gss.split(X_ALL, y, groups))

q_low_peakmmean  = np.quantile(df_sat[variri_all], 0.33)
q_high_peakmmean = np.quantile(df_sat[variri_all], 0.67)
q_low_peakmmeanP  = np.quantile(df_sat[variri_pred], 0.33)
q_high_peakmmeanP = np.quantile(df_sat[variri_pred], 0.67)


X_trainALL, X_testALL = X_ALL[train_idx_ALL], X_ALL[test_idx_ALL]
y_trainALL, y_testALL = y[train_idx_ALL], y[test_idx_ALL]

modelo_final_ALL.fit(X_trainALL, y_trainALL)

peakmmean_test_ALL = df_sat_valid.iloc[test_idx_ALL][variri_all].to_numpy()

y_predALL = modelo_final_ALL.predict(X_testALL)
resALL = y_testALL - y_predALL

train_idx_PREDIC, test_idx_PREDIC = next(gss.split(X_PREDIC, y_PREDIC, groups))

X_trainPRED, X_testPRED = X_PREDIC[train_idx_ALL], X_PREDIC[test_idx_ALL]
y_trainPRED, y_testPRED = y_PREDIC[train_idx_ALL], y_PREDIC[test_idx_ALL]


df_satP_valid = df_satP.loc[mask_validosP].reset_index(drop=True)

peakmmean_test_PRED = df_satP_valid.iloc[test_idx_PREDIC][variri_pred].to_numpy()

modelo_final_PREDIC.fit(X_trainPRED, y_trainPRED)

y_predPRED = modelo_final_PREDIC.predict(X_testPRED)
resPRED = y_testPRED - y_predPRED   
# ============================================
# GRÁFICO 1: PREDICHO vs REAL, CON BANDA ±MAE
# ============================================

def metrics_from_cv(scores):
    return {'mae' : (-scores['test_mae'].mean(),  scores['test_mae'].std()),
        'nmad': (-scores['test_nmad'].mean(), scores['test_nmad'].std()),
    }

m_ALL  = metrics_from_cv(scoresALL)
m_PRED = metrics_from_cv(scoresPRED)

def metrics_text(m):
    return (f"MAE = {m['mae'][0]:.3f} ± {m['mae'][1]:.3f}\n"
            f"NMAD = {m['nmad'][0]:.3f} ± {m['nmad'][1]:.3f}")

mae_ALL,  mae_PRED  = m_ALL['mae'][0],  m_PRED['mae'][0]
text_ALL,  text_PRED = metrics_text(m_ALL), metrics_text(m_PRED)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

def plot_pred_vs_real(ax, y_true, y_pred, mae, color, title, text, text_x, ha, edge, backcolor, markers):
    lims = np.array([min(y_true.min(), y_pred.min()),
                     max(y_true.max(), y_pred.max())])

    #ax.fill_between(lims, lims - mae, lims + mae,
    #                color='red', alpha=0.2, zorder=1)

    # ── scatter por tipo de marker ──────────────────────────────────────────
    if color == 'green':
        for mk, label in [('.', f'Medium {variri_pred}'), ('s', f'Low {variri_pred}'), ('x', f'High {variri_pred}')]:
            mask = np.array([m == mk for m in markers])
            if mask.any():
                ax.scatter(y_true[mask], y_pred[mask],marker=mk, color=color,
                        alpha=0.6, s=50, zorder=2, label=label)
    else:
        for mk, label in [('.', f'Medium {variri_all}'), ('s', f'Low {variri_all}'), ('x', f'High {variri_all}')]:
            mask = np.array([m == mk for m in markers])
            if mask.any():
                ax.scatter(y_true[mask], y_pred[mask],marker=mk, color=color,
                        alpha=0.6, s=50, zorder=2, label=label)

    ax.plot(lims, lims, color='r', ls='--', zorder=3)
    ax.set_facecolor(backcolor)
    ax.set_xlim(lims)
    ax.set_ylim(0.5, 3.1)
    ax.set_xlabel('Real value', fontsize=14)
    if title == 'PRED model':
        ax.set_ylabel('', fontsize=16)
        ax.tick_params(left=False, labelleft=False)
    else:
        ax.set_ylabel('Predicted value', fontsize=14)
    ax.set_title(title, fontsize=22, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=12)

    ax.text(text_x, 0.76, text, transform=ax.transAxes,
            fontsize=19, fontweight='bold', color='black', ha=ha, va='bottom',
            bbox=dict(facecolor='white', edgecolor=edge, alpha=0.9,
                      boxstyle='round,pad=0.5', linewidth=2))   


plot_pred_vs_real(axes[0], y_testALL,  y_predALL,  mae_ALL,  'steelblue',
                  'ALL model',  text_ALL,  0.98, 'right', 'steelblue', '#e6f7ff',
                  get_markers_peakmmean(peakmmean_test_ALL))
plot_pred_vs_real(axes[1], y_testPRED, y_predPRED, mae_PRED, 'green',
                  'PRED model', text_PRED, 0.02, 'left',  'green', '#e6ffe6',
                  get_markers_peakmmean(peakmmean_test_PRED,True))   

plt.suptitle(f'Reduced variables and Optimized hyperparameters', fontsize=22, fontweight='bold')
plt.tight_layout()
plt.savefig(f'residuals_{feature}_optimized.pdf', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# GRÁFICO 2: FEATURE IMPORTANCE
# ============================================
from sklearn.inspection import permutation_importance

# Compute permutation importance for both models
result_ALL = permutation_importance(
    modelo_final_ALL, X_testALL, y_testALL,
    n_repeats=30, random_state=42, n_jobs=-1
)
result_PREDIC = permutation_importance(
    modelo_final_PREDIC, X_testPRED, y_testPRED,
    n_repeats=30, random_state=42, n_jobs=-1
)

importancias_ALL = result_ALL.importances_mean
importancias_PREDIC = result_PREDIC.importances_mean

fig, axes = plt.subplots(1, 2, figsize=(18, max(8, len(todas_vari) * 0.35)))

# --- ALL model ---
orden_ALL = np.argsort(importancias_ALL)
labels_ALL = [var_labels.get(todas_vari[i], todas_vari[i]) for i in orden_ALL]
colors_ALL = ['darkblue' if importancias_ALL[i] > importancias_ALL.mean() else 'lightblue'
              for i in orden_ALL]

axes[0].barh(range(len(orden_ALL)), importancias_ALL[orden_ALL],
             xerr=result_ALL.importances_std[orden_ALL],
             color=colors_ALL, edgecolor='black')
axes[0].set_yticks(range(len(orden_ALL)))
axes[0].set_yticklabels(labels_ALL, fontsize=10)
axes[0].set_xlabel('Permutation Importance (Δ Score)', fontsize=12, fontweight='bold')
axes[0].set_title(f'Permutation Importance — ALL ({len(todas_vari)} variables)',
                  fontsize=13, fontweight='bold')
axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
axes[0].grid(True, alpha=0.3, axis='x')

# --- PREDIC model ---
orden_PREDIC = np.argsort(importancias_PREDIC)
labels_PREDIC = [var_labels.get(predic_vari[i], predic_vari[i]) for i in orden_PREDIC]
colors_PREDIC = ['darkgreen' if importancias_PREDIC[i] > importancias_PREDIC.mean() else 'lightgreen'
                 for i in orden_PREDIC]

axes[1].barh(range(len(orden_PREDIC)), importancias_PREDIC[orden_PREDIC],
             xerr=result_PREDIC.importances_std[orden_PREDIC],
             color=colors_PREDIC, edgecolor='black')
axes[1].set_yticks(range(len(orden_PREDIC)))
axes[1].set_yticklabels(labels_PREDIC, fontsize=10)
axes[1].set_xlabel('Permutation Importance (Δ Score)', fontsize=12, fontweight='bold')
axes[1].set_title(f'Permutation Importance — PREDIC ({len(predic_vari)} variables)',
                  fontsize=13, fontweight='bold')
axes[1].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
axes[1].grid(True, alpha=0.3, axis='x')

plt.suptitle(f'Permutation Importance — Target: {feature}, Optimized hyperparameters',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'permutation_importance_{feature}_optimized.pdf', dpi=300, bbox_inches='tight')
plt.show()   
# ============================================
# GRÁFICO 3: CURVAS DE APRENDIZAJE
# ============================================
train_sizes = np.linspace(0.1, 1.0, 10)
cv_lc = GroupKFold(n_splits=10, shuffle=True, random_state=42)   

def lc(model, X, scoring, sign):
    sizes, tr, te = learning_curve(model, X, y, groups=groups, cv=cv_lc,
                                   train_sizes=train_sizes, scoring=scoring, n_jobs=-1)
    return sizes, sign * tr, sign * te

metric_cfg = [
    ('MAE',  'neg_mean_absolute_error', -1, 'mae'),
    ('NMAD', nmad_scorer,               -1, 'nmad')
]

fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex='col')

for row, (name, scoring, sign, key) in enumerate(metric_cfg):
    for col, (model, X, m, title) in enumerate([
        (modelo_final_ALL,    X_ALL,    m_ALL,  'All variables.'),
        (modelo_final_PREDIC, X_PREDIC, m_PRED, 'Predictive only'),
    ]):
        ax = axes[row, col]
        sizes, tr, te = lc(model, X, scoring, sign)
        tr_m, te_m = tr.mean(axis=1), te.mean(axis=1)
        tr_s, te_s = tr.std(axis=1),  te.std(axis=1)

        ax.plot(sizes, tr_m, 'o-', color='steelblue', linewidth=2.5, markersize=8, label=f'Train {name}')
        ax.plot(sizes, te_m, 'o-', color='tomato',    linewidth=2.5, markersize=8, label=f'Test {name}')
        ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, alpha=0.2, color='steelblue')
        ax.fill_between(sizes, te_m - te_s, te_m + te_s, alpha=0.2, color='tomato')

        ax.set_ylabel(name, fontsize=17)
        if row == 0:
            ax.set_title(title, fontsize=16, fontweight='bold')
            ax.set_ylim(0.25, 0.8)       # tu límite original, solo para MAE
        if row == 1:
            ax.set_ylim(0.4, 0.77)       # tu límite original, solo para MAE
        if row == 2:
            ax.set_xlabel('Número de muestras de entrenamiento', fontsize=14)
        ax.legend(fontsize=11, loc='best')
        ax.grid(True, alpha=0.3)

#plt.suptitle(f'Reduced variables and Optimized hyperparameters', fontsize=22, fontweight='bold')
plt.tight_layout()
plt.savefig(f'RF_ln_ALL{feature}_optimized.pdf', dpi=300, bbox_inches='tight')   # antes de show()
plt.show()


# Luego de eliminar las cluster variables, el modelo optimizado ALL no utiliza PEAK MASS (peakmmean) y mass ratio at inf. Mientras que el PRED no utiliza mratinf ni fml_b4inf.
# 

# Escoger uno de los modelos 
# 

# SO, hay un tope de aprendizaje al optimizar los hyperparametros. A más datos de entrenamiento NO MEJORAN ambos errores, MAE y NMAD. Además, tenemos que en ambos se ve el high bias, ya que el test y train errors ambos bajan juntos a medida que aumenta el training set. Esto significa que el grupo de prueba se parece bastante al de train.
# 

# # Limitations on RF
# 

# ## Replacing with permutation importance
# 

# Tenemos que las variables dentro de las ramas más profundas menos usadas son las de CLUSTER, es decir, btoa, conc, nsats, SpinB, solMM, etc. Además, en las ramas padres, (los nodos más arriba del RF), tenemos como protagonista RPERI, VPERPINF y SNAPINF. Sin embargo las que más usa el RF son RPERI y snapinf, repitiendolo a lo largo de las ramas y nodos profundos.
# 
# Esto me lleva a pensar que luego de exhaustivamente profundizar utilizando estas 3 variables, que son las que más aparecen. Utilizando el 33.53% del total de las ramas del RF. (3386 ramas de 10153).
# 

# ## Residuo y barra error
# 

# In[36]:


# ============================================
# 1. PREDICCIONES FUERA DE MUESTRA POR FOLD
# ============================================

groups = df_sat[mask_valid]['treeidhost'].values
def oof_por_fold(modelo, X, y, groups, cv):
    """Entrena un modelo por fold y devuelve predicciones solo para su test."""
    filas = []
    for i, (tr, te) in enumerate(cv.split(X, y, groups)):
        m = clone(modelo)
        m.fit(X[tr], y[tr])
        filas.append(pd.DataFrame({
            'idx'  : te,
            'fold' : i + 1,
            'y'    : y[te],
            'pred' : m.predict(X[te]),
            'host' : groups[te],
        }))
    out = pd.concat(filas, ignore_index=True)
    out['res'] = out['y'] - out['pred']
    out['abs'] = out['res'].abs()
    return out

oof_ALL  = oof_por_fold(modelo_final_ALL,    X_ALL,    y, groups, gss)
oof_PRED = oof_por_fold(modelo_final_PREDIC, X_PREDIC, y, groups, gss)

# comprobación: el MAE global debe coincidir con cross_validate
mae_cv_ALL  = -scoresALL['test_mae'].mean()
mae_cv_PRED = -scoresPRED['test_mae'].mean()
print(f"MAE ALL  por folds: {oof_ALL['abs'].mean():.4f}  (cross_validate: {mae_cv_ALL:.4f})")
print(f"MAE PRED por folds: {oof_PRED['abs'].mean():.4f}  (cross_validate: {mae_cv_PRED:.4f})")
# MAE como lo hace cross_validate: promedio de MAE por fold
mae_por_fold = oof_ALL.groupby('fold')['abs'].mean()
print(mae_por_fold)
print(f"Mean de MAE por fold: {mae_por_fold.mean():.4f}  (cross_validate: {mae_cv_ALL:.4f})")   
# MAE como lo hace cross_validate: promedio de MAE por fold
mae_por_fold = oof_PRED.groupby('fold')['abs'].mean()
print(mae_por_fold)
print(f"Mean de MAE por fold: {mae_por_fold.mean():.4f}  (cross_validate: {mae_cv_PRED:.4f})")   
# ============================================
# 2. MÉTRICAS POR HOST (sobre todos los folds)
# ============================================
def nmad(r):
    return 1.4826 * np.median(np.abs(r - np.median(r)))

def resumen_hosts(oof):
    g = oof.groupby('host')
    return pd.DataFrame({
        'n'    : g.size(),
        'MAE'  : g['abs'].mean(),
        'NMAD' : g['res'].apply(nmad),
        'bias' : g['res'].mean(),
        'fold' : g['fold'].first(),
    }).sort_values('fold', ascending=False)

res_ALL  = resumen_hosts(oof_ALL)
res_PRED = resumen_hosts(oof_PRED)

# ============================================
# 3. TRES GRÁFICOS SEGUIDOS POR HOST
# ============================================
def graficos_por_host(res, titulo):
    # Mapeo host → fold (es único por host en GroupKFold)
    host_fold = oof_ALL.groupby('host')['fold'].first().reindex(res.index) if 'ALL' in titulo else oof_PRED.groupby('host')['fold'].first().reindex(res.index)
    folds_unicos = sorted(host_fold.unique())
    res = res.assign(fold=host_fold.values).sort_values('fold')   
    # Colormap: un color por fold
    cmap = plt.cm.get_cmap('tab10', len(folds_unicos))
    colores = [cmap(folds_unicos.index(int(f))) for f in host_fold]

    hosts = [str(h) for h in res.index]
    x = np.arange(len(res))

    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(res) * 0.35), 14), sharex=True)
    fig.patch.set_facecolor("#FFF1EC")
    for ax in axes:
        ax.set_facecolor("#FDF9F8")   

    # (a) MAE por host, con línea de referencia del MAE global
    axes[0].bar(x, res['MAE'], color=colores, edgecolor='black', alpha=0.8)
    maeM = np.mean(oof_ALL.groupby('fold')['abs'].mean()) if 'ALL' in titulo else np.mean(oof_PRED.groupby('fold')['abs'].mean())
    axes[0].axhline(maeM,
                    color='red', linestyle='--', label='MAE global')
    axes[0].text(0.55,maeM,f'MAE: {maeM:.4f}',transform=axes[0].get_yaxis_transform(),
                     va='bottom', ha='right', fontsize=26, color='red')
    axes[0].set_ylabel('MAE', fontsize=28)
    #axes[0].set_title(f'{titulo} — MAE por host', fontweight='bold')


    # (b) NMAD por host
    axes[1].bar(x, res['NMAD'], color=colores, edgecolor='black', alpha=0.8)

    nmadM = np.mean(oof_ALL.groupby('fold')['res'].apply(nmad)) if 'ALL' in titulo else np.mean(oof_PRED.groupby('fold')['res'].apply(nmad))

    #nmadM = oof_ALL.groupby('fold')['abs'].mean() if 'ALL' in titulo else oof_PRED.groupby('fold')['abs'].mean()
    axes[1].axhline(nmadM,
                    color='red', linestyle='--', label='NMAD global')
    axes[1].text(0.55, nmadM, f'NMAD: {nmadM:.4f}',
                transform=axes[1].get_yaxis_transform(),
                va='bottom', ha='right', fontsize=26, color='red')
    axes[1].set_ylabel('NMAD', fontsize=28)
    #axes[1].set_title('NMAD por host', fontweight='bold')

    # (c) número de satélites y sesgo (bias) por host
    # axes[2].bar(x, res['bias'], color=colores, edgecolor='black', alpha=0.8)
    # axes[2].axhline(0, color='black', linewidth=0.8)
    # axes[2].set_ylabel('Bias (media residuo)', fontsize=12)
    # axes[2].set_title('Sesgo por host (n satélites en la etiqueta)', fontweight='bold')
    for xi, (h, n) in enumerate(zip(hosts, res['n'])):
        axes[0].text(xi, 0, str(n), ha='center', va='bottom', fontsize=11)
        axes[1].text(xi, 0, str(n), ha='center', va='bottom', fontsize=11)


    # axes[2].set_xticks(x)
    # axes[2].set_xticklabels(hosts, rotation=60, ha='right', fontsize=14)
    from matplotlib.patches import Patch

    # Leyenda de folds
    handles = [Patch(facecolor=cmap(i), edgecolor='black', alpha=0.8,
                    label=f'Fold {folds_unicos[i]}')
            for i in range(len(folds_unicos))]

    fig.legend(handles=handles,
            loc='upper right',
            ncol=len(folds_unicos),
            fontsize=16,
            title='   ')
    plt.tight_layout()
    plt.savefig(f'por_host_{titulo.replace(" ", "_")}.pdf', dpi=300, bbox_inches='tight')
    plt.show()

graficos_por_host(res_ALL,  'Modelo ALL')
#graficos_por_host(res_PRED, 'Modelo PRED')


# ## Feats vs residuo
# 

# In[37]:


fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for i, (ax, var) in enumerate(zip(axes.flatten(), todas_vari)):
    vals = X_testALL[:, i]
    ax.scatter(vals, resALL, s=10, alpha=0.4, edgecolor='none')
    ax.axhline(0, color='k', linestyle='--', linewidth=0.8)
    ax.set_xlabel(xvar_labels.get(var, var), fontsize=13)
    if i % 4 == 0:
        ax.set_ylabel('Residual [Gyr]', fontsize=20)

#plt.suptitle('Residuals vs. Features (ALL model)', fontsize=13)
plt.tight_layout()
plt.savefig('resid_vs_feats_ALL.pdf', dpi=300, bbox_inches='tight')
plt.show()   


# Al pareer sobbreestima los mas baos, pero en los rperi medios y altos hay un spike de error entremedio de los bajos. En el mid es la barra alta a la izquierda y en el High es el de la derecha... Al parecer luego de que rperi sea muy bajo, ya no hay mucha forma de seguir la perdida de masa. Es decir, hay otros culpables detrás de la perdida de masa, tal vez otros satelites? Perdida de masa aleatoria?
# 

# ### SHAP
# 

# In[38]:


explainer = shap.TreeExplainer(modelo_final_ALL)
sv = explainer(X_testALL)
sv.feature_names = [xvar_labels.get(f, f) for f in todas_vari]
shap.plots.beeswarm(sv, show=False)  # show=False para no abrir ventana
plt.savefig(f'shap_beeswarm.pdf', dpi=300, bbox_inches='tight')
plt.show()


# Por lo que veo de la dependencia SHAP, rperi es el mejor de todos los predictores y el modelo se ajusta perfectamente para depender solo de él, luego de confirmar que es ese, utiliza las demás variables para hacer pequeños ajustes en la dirección correcta, es decir, rperi mide básicamente el X.00, perisnap el 0.X0 y así con las demás variables. Por lo que el underestimating y el overestimating es solo culpa de rperi, debido a que es solo una de las variables que reflejan la perdida de masa. Esto implica que las demás variables no afectan/no logran dar informacion correcta de la perdida de masa, que es lo que se está apuntando debido a que los errores en los demás graficos de scatter, o de cluster, que es que el error es aleatorio. No es sistemático: no hay una variable que engañe el modelo. Tampoco es que hayan valores extraños y que esa tendencia de valores contamine el modelo, si no que simplemente al promediar todos estos casos, nuevamente, el modelo se sobreajusta a los datos que conoce, no puede extrapolar (ya que solo una variable le da buena info), y termina con el típico error de RF: promediar las predicciones y bajo estimar demasiado o sobreestimar los valores extremos o casos desconocidos. Esto ultimo, es solo una limitacion de los datos entregados junto con la consecuencia de que RF promedia siempre.
# 

# Okay, ahora tengo otra explicación (mas fundamentada en esto), que los datos de entrenamiento estan obviamente sesgados, por eso, nuevamente, los casos más extremos e inusuales se les escapa al RF, ya que no están en la training data. Por otro lado, la variable que más errores comete es la misma rperi, la que se supone tiene que saber exactamente donde estan los datos, no lo hace.
# 

# # Modelo con held-out data y mas folds
# 

# In[39]:


len(y)


# In[40]:


from sklearn.model_selection import permutation_test_score

# Permutation test: shuffle y DENTRO de cada host
pt = permutation_test_score(
    modelo_final_ALL, X_ALL, y,
    groups=groupsP,
    cv=GroupKFold(n_splits=5),
    scoring='neg_mean_absolute_error',
    n_permutations=50,
    random_state=42,
    n_jobs=-1
)

print(f"Score del modelo:  {-pt[0]:.4f}")
print(f"Score aleatorio:   {-pt[1].mean():.4f} ± {pt[1].std():.4f}")
print(f"p-value:           {pt[2]:.4f}")


# # Comparacion baseline/RF
# 

# In[41]:


from scipy.stats import median_abs_deviation

# ── residuos del RF (test) ─────────────────────────────────────────────────────
#y_predALL       = modelo_final_ALL.predict(X_testALL)
#y_predTRAIN_ALL = modelo_final_ALL.predict(X_trainALL)
#resALL          = y_testALL - y_predALL

# ── baseline lineal (mismo recorte que tu código) ─────────────────────────────
mask = df_sat['rperi'].notna() & df_sat['25%massLost'].notna()
x_bl = df_sat.loc[mask, 'rperi'].values[:539]
y_bl = df_sat.loc[mask, '25%massLost'].values[:539]
m, b = np.polyfit(x_bl, y_bl, deg=1)
res_bl = y_bl - (m * x_bl + b)

def mae(r):  return np.mean(np.abs(r))
def nmad(r): return 1.4826 * median_abs_deviation(r, scale=1)

mae_ALL,  mae_PRED  = m_ALL['mae'][0],  m_PRED['mae'][0]
text_ALL,  text_PRED = metrics_text(m_ALL), metrics_text(m_PRED)

mae_rf,  nmad_rf  = mae_ALL, nmad(resALL)

mae_bl,  nmad_bl  = mae(res_bl), nmad(res_bl)

# ── gráfico: residuos RF vs predicho, y residuos del baseline vs su x ─────────
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# panel izquierdo: RF (residuos vs predicho)
axes[0].scatter(y_predALL, resALL, s=40, color='steelblue', alpha=0.6,
                edgecolor='navy', linewidths=0.4, label='RF (test)')
axes[0].axhline(0, color='red', linestyle='--', linewidth=2)
axes[0].axhspan(-mae_rf, mae_rf, color='red', alpha=0.12, label=f'±MAE = {mae_rf:.3f}')
axes[0].set_xlabel('Valor predicho (RF)', fontsize=13)
axes[0].set_ylabel('Residuo', fontsize=13)
#axes[0].set_title('Random Forest — 14 variables', fontsize=14, fontweight='bold')
axes[0].set_ylim(-2.2,5.2)
axes[0].text(0.98, 0.04, text_ALL,
             transform=axes[0].transAxes, ha='right', va='bottom', fontsize=15,
             bbox=dict(facecolor='white', edgecolor='steelblue', alpha=0.9, boxstyle='round,pad=0.4'))
axes[0].text(0.98, 0.97, 'Random Forest',
             transform=axes[0].transAxes, ha='right', va='top',
             fontsize=14, fontweight='bold',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.3'))
axes[0].legend(loc='upper left', fontsize=11)

# panel derecho: baseline lineal (residuos vs x)
axes[1].scatter(x_bl, res_bl, s=40, color='tomato', alpha=0.6,
                edgecolor='darkred', linewidths=0.4, label='Ajuste lineal')
axes[1].axhline(0, color='black', linestyle='--', linewidth=2)
axes[1].axhspan(-mae_bl, mae_bl, color='tomato', alpha=0.12, label=f'±MAE = {mae_bl:.3f}')
axes[1].set_xlabel('Pericenter distance [rperi]', fontsize=13)
axes[1].set_ylabel('Residuo', fontsize=13)
#axes[1].set_title('Baseline lineal — solo rperi', fontsize=14, fontweight='bold')
axes[1].set_ylim(-2.2,5.2)
axes[1].text(0.98, 0.97, 'Baseline lineal',
             transform=axes[1].transAxes, ha='right', va='top',
             fontsize=14, fontweight='bold',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.3'))
axes[1].text(0.24, 0.04, f'MAE = {mae_bl:.3f}\nNMAD = {nmad_bl:.3f}',
             transform=axes[1].transAxes, ha='right', va='bottom', fontsize=15,
             bbox=dict(facecolor='white', edgecolor='tomato', alpha=0.9, boxstyle='round,pad=0.4'))
axes[1].legend(loc='upper left', fontsize=11)

for ax in axes:
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('residuos_RF_vs_baseline.pdf', dpi=300, bbox_inches='tight')
plt.show()


# Intro:
# 
# 
# 
# Escribrir la pregunta cientifica. Que variables afectan la perdida de masa.
# 
# Metodo:
# 
# Simulaciones, los parametros, cosmologia, etc..
# 
# RF, las metricas, los hyperparametros, permutation importance y feature importance; separacion en var predictivas y todas las var.
# 
# Resultados:
# 
# Rperi, es lo que sabemos está ligado. Primero mostrar en una dimensión como funciona, luego complicamos a 2D y luego 3D y finalmente RF porque el problema es multivarial.
# 
# Una figura, con rperi en X, luego cambiando entre 4 plots en la figura cambiando Y. Por orden de importance, rperi -> vperp -> snapinf -> etc...
# 
# Primero, correlaciones, EDA, etc. Las variables  que importan y las que haremos más adelante...
# 
# Que funciono mal que funciono bien, y mostrar el modelo final 'mejorado' y lo que aprendimos
# 
# Graficos que cuenten la historia, no todo.
# 
# Este grafico tiene dispersión, porque, los efectos.
# 
# ANEXO:
# 
# Todos los graficos?
# 
# 
# 

# # ESQUELETO TESIS
# 

# # *Introducción*
# 
# 
# 
# ## Contexto actual
# Datos astronomicos abundan pero no hay persona que analize tal cantidad. Por eso los astronomos recurren a ML. Pueden procesar una gran cantidad de datos y otorgar un analisis multi-variado del cual podemos hacer conclusiones. Hay algunos ejemplos hoy de modelos que pueden predecir la forma de galaxias o incluso los redshift (\ref). 
# 
# 
# ## Contexto de las Simulaciones de DM
# 
# Tal gran cantidad de datos tambien se puede obtener a partir de simulaciones, como IllustrisTNG, que tambien ha sido usado para predecir los efectos de las interacciones en simulaciones cosmologicas de DM e hydrodinamica. Obteniendo favorables resultados que pueden agilizar el analisis del Big Data y incluso dar nuevos insights que un humano no podria encontrar solo.
# 
# ### Conceptos de ML
# 
# Para hacerlo, se utilizan modelos de RF, SVM, etc. Los cuales son capaces de procesar esta gran cantidad de datos multivariados. En este paper utilizaremos especificamente RF. 
# 
# #### Regression Tree
# 
# Este utiliza Decision Trees de Regresión. Toman cada columna de los datos y los dividen para hacer una predicción. En tal caso, preguntan, por ej:
# 
# - Tiene una edad mayor que 60? -> Sí -> Altura mayor a 1.70? -> Sí -> Peso = 70 Kg.
#                     |
# -                   ------------> No -> Altura mayor a 1.70 -> Sí -> Peso = 65 Kg
# 
# El arbol actua de esta manera dividiendo los datos segun las variables que le otorguemos. 
# 
# #### Random Forest
# 
# Un random forest, es, por consecuente, un conjunto de Regression Trees, pueden ser 100, 200 o 1000. Al crearse aleatoriamente, se suman los resultados de cada uno y promedian sus resultados. Esto es mucho más robusto que un solo Tree. 
# 
# #### Limitaciones
# 
# Sin embargo, los RF suelen promediar que no pueden predecir bien los datos más extremos o sesgados. Además, tambien son victimas del _overfitting_, que es cuando un modelo se ajusta demasiado a los datos de entrenamiento que no predice bien cualquier dato fuera de este set. Para evitarlo, debemos tener un buen conjunto de datos bien divididos en training y test, y tambien debemos definir bien los _hyperparametros_ del modelo.
# 
# #### Cross validation
# 
# Para hacerlo, usaremos cross validation. Un metodo en el cual se dividen los datos en entrenamiento y prueba para comprobar que el modelo no tenga overfitting y que se mantiene robusto con nuevos datos. 
# 
# Para esto, utilizaremos GroupKFold, debido a la naturaleza satelite-cluster de nuestros datos. Queremos que los datos de distintos clusters no se mezclen. Sin embargo, vale notar que los clusters no tienen las mismas cantidad de satelites. Por lo que pueden haber clusters con muy pocos satelites (de 18 a 109 max.), o muchos satelites.
# 
# #### Interpretabilidad
# 
# Todo perfecto, sin embargo, interpretar un modelo de RF es complicado, los arboles pueden ser muy profundos además de numerosos; no podemos analizar los resultados disecando un Random Forest. Y ya que en este paper analizaremos un problema que utiliza multiples variables, primero necesitamos entenderlas individualmente, y como afectan nuestro target. Cosa que exploraremos en la sección _EDA_. 
# 
# Para poder interpretar los resultados de RF, utilizaremos MAE y nMAD. _Mean Absolute Error_ (MAE), es el error absoluto de los datos promediado, es valor simple y tiene la misma unidad de medida que el target, a mayor error, más dificil es para el modelo predecir. _Normalized Median Absolute Deviance_ (nMAD), es la desviación absoluta según la mediana de los datos, normalizada; esta es mucho más complicada, pero en resumen, mide cuan lejos se encuentran los datos de la mediana, normalizado debido a la naturaleza de los datos, un valor más alto indica que los datos se alejan mucho y el modelo es malo.
# 
# Queremos que ambos MAE y NMAD sean bajos. Esto indicaría que el modelo es bueno.
# 
# ## Contexto de nuestros datos
# Rory Smith creó y analizó este conjunto de datos, encontrando que algunas variables son importantes como Rperi o vperp; considerando que si tenemos estos datos de la evolucion de masa de cada satelite, podemos pensar igual que IllustrisTNG y crear un modelo para predecir la perdida de masa en un satelite. Por esto preguntamos:
# 
# ¿Podemos predecir la perdida de masa de un satelite, luego de caer en un cluster?
# 
# ¿Encontraremos la importancia de rperi? ¿Que nueva variable afecta la perdida de masa?
# 
# 
# 
# 
# 
# # *Metodología*
# 
# 
# 
# ## Los Datos
# 
# 
# 
# ### Preprocessing
# 
# Los datos son cosmologicos, tienen 25 columnas y 800 mil filas. Esto porque son datos de evolución temporal de la masa. Ya que queremos predecir, nos quedamos con solo los datos de cada satellite al caer. Sin embargo, tambien guardamos variables futuras para su analisis y comparacion. Limpiaremos los datos de valores vacíos, columnas redundantes y creamos estas nuevas variables que usamos luego en la creación de ML.
# 
# ### Las variables a utilizar
# 
# Utilizaremos 14 variables para el modelo ALL VARIABLES:
# 
# | # | Descripción |
# |---|-------------|
# | 1 | Mass lost since last mass increase [%] |
# | 2 | Mass ratio at infall $\log M_{\text{sat}} / \log M_{\text{cl}}$ |
# | 3 | Perpendicular velocity at infall $v_{\perp}$ [km/s] |
# | 4 | Age of Universe at satellite infall [Gyr] |
# | 5 | Peak mass $\log M_{\text{pk}}$ [dex] |
# | 6 | Mass lost between peak and infall [%] |
# | 7 | Pericenter distance $r_{\text{peri}}$ [kpc] |
# | 8 | Time to pericenter since infall [Gyr] |
# | 9 | Time of peak mass since infall [Gyr] |
# | 10 | Satellite count |
# | 11 | Universe scale at last cluster merger |
# | 12 | Cluster flattening ($b/a$) |
# | 13 | Bullock spin parameter $\lambda_{\text{B}}$ |
# | 14 | Concentration parameter |
# 
# Para el modelo predictivo nos aseguramos que los datos como el tiempo en el que  llegó a Peak no sea despues de caer. Aproximadamente el 15% de los satelites tienen peak despues de caer, por lo que no se pierde mucha información,
# 
# Utilizaremos 12 variables para el modelo PREDICTIVE, todas las anteriores, menos Pericenter distance ya que es una variable futura, ni tampoco time to pericenter since infall, ya que siempre ocurre despues de caer.
# 
# 
# 
# #### Feature engineering
# 
# Creamos nuevas columnas: Una mide la cantidad de satelites por cluster, otra mide la masa perdida desde su peak hasta infall [%], etc.
# 
# 
# 
# ## EDA
# 
# 
# 
# ### Grafico de histogramas simples
# 
# Mostrar la distribución de algunas variables si ayudan a entender el problema
# 
# ### Grafico representativo de las interacciones entre satelite y cluster (?)
# 
# Dibujo conceptual de las interacciones. Enfocado en explicar que representan los datos y como interactuan los satelites. Tal vez tambien mencionar las variables importantes. 
# 
# ### Graficos de las lineas evolutivas
# 
# Graficos y graficos de la relacion de rperi y otros. Primero las lineas evolutivas de pocos satelites para explicar que los datos en efecto son datos evolutivos temporales de masa. 
# 
# ### Graficos de histograma de rperi
# 
# Luego, para mostrar que hay dependencia los histogramas de una dimension para mostrarla.
# 
# ### Graficos de countour.
# 
# Luego los de countour para relacionar esta dependencia de perdida de masa de rperi con otras variables, y ver si encontramos una nueva. Mencionar que se encuentran las ya conocidas como vperp, pero que hay potencial de unas nuevas.
# 
# Así nos damos cuenta que esto es un problema MULTIVARIADO que no puede ser explicado con este analisis 3D. Por esto es que ahora creamos ML:
# 
# ## ML
# 
# 
# ### Primer intento con un fit lineal.
# 
# Para poder comparar los resultados, primero haremos un fit lineal usando la variable más importante _pericenter distance_ y nuestro target.  
# 
# ### Primeros intentos con Regression Tree
# 
# Explicar como funciona esto a partir del caso simple de regression tree. Como explicamos antes, estos dividen las columnas de datos en dos y según como definamos nuestros parametros, podemos hacer que un arbol sea más profundo o no. Para poder interpretar los resultados, utilizaremos MAE y NMAD.
# 
# 
# ### RF
# 
# 
# #### Dos modelos: Predictivo y no predictivo (ALL)
# 
# Además, aunque nos interesa solo predecir, crearemos un modelo extra usando todas las variables, incluyendo las que otorgan información luego de caer en el cluster, para analizar la potenciabilidad de RF en general y si logra ajustarse a los datos mejor o pero.
# 
# #### Hyperparameters
# 
# #### Cross validation
# 
# Utilizamos GroupKFold. Realizamos 3 en total, esto para tener el 67% de los datos en entrenamiento (~1000 sats.) y el 33% restante para la prueba (~500 sats.).
# 
# #### Feature permutation
# 
# Encontramos que las variables nivel cluster en realidad _EMPEORAN_ el modelo. Por lo que para los siguientes modelos eliminamos: N° satellites per cluster, Cluster flattening (b/a), Concentration,  Bullock Spin Parameter y Universe Scale at last Major Merger.
# 
# ### Optimizando con Optuna
# 
# Para ambos modelos, minimizamos MAE y NMAD simultaneamente. Esto en optuna se conoce como multi-objective optimization. Debido a que se abren muchas posibilidades para modelos, contrario a solo minimizar un parametro, corrimos 2000 trials. Los parametros a ajustar para ambos modelos ALL y PREDICTIVE fueron:
# 
# | Parámetro | Rango |
# |-----------|---------|
# | `n_estimators`  | 100 – 1000 |
# | `max_depth`  | 10 – 50 |
# | `min_samples_split`  | 2 – 32 |
# | `min_samples_leaf`  | 1 – 15 |
# | `max_features`  | 0.3 – 1.0 |
# | `random_state`  | 42 |
# | `n_jobs` | 1 |
# 
# 
# 
# Esto nos dio los siguientes 'mejores' hyperparametros:
# 
# 
# MODELO FINAL ALL VARIABLES
# 
# | Parámetro | Valor |
# |-----------|-------|
# | n_estimators | 584 |
# | criterion | 'squared_error' |
# | max_depth | 12 |
# | min_samples_split | 10 |
# | min_samples_leaf | 8 |
# | min_weight_fraction_leaf | 0.0 |
# | max_features | 0.7339644667823332 |
# | max_leaf_nodes | None |
# | min_impurity_decrease | 0.0 |
# | bootstrap | True |
# | oob_score | False |
# | n_jobs | -1 |
# | random_state | 42 |
# | verbose | 0 |
# | warm_start | False |
# | ccp_alpha | 0.0 |
# | max_samples | None |
# | monotonic_cst | None |
# 
# 
# MODELO FINAL PREDICTIVE
# 
# | Parámetro | Valor |
# |-----------|-------|
# | n_estimators | 385 |
# | criterion | 'squared_error' |
# | max_depth | 10 |
# | min_samples_split | 26 |
# | min_samples_leaf | 12 |
# | min_weight_fraction_leaf | 0.0 |
# | max_features | 0.8519052663027175 |
# | max_leaf_nodes | None |
# | min_impurity_decrease | 0.0 |
# | bootstrap | True |
# | oob_score | False |
# | n_jobs | -1 |
# | random_state | 42 |
# | verbose | 0 |
# | warm_start | False |
# | ccp_alpha | 0.0 |
# | max_samples | None |
# | monotonic_cst | None |
# 
# # *Resultados*
# 
# 
# Finalmente presentamos el modelo final de RF, luego de optimizar los hyperparametros y eliminar variables. 
# 
# ## Final RF model
# 
# ## Cross validation
# 
# En efecto hay un sesgo en los valores más extremos de nuestro target. Para los valores bajos y altos el modelo falla. Esto se debe a la naturaleza de RF, que promedia la salida de todos los arboles.
# 
# ## Multi-way importance
# 
# ## Feature importance y permutation
# 
# ## Comparación
# 
# ### Modelo ALL VARIABLES
# 
# En el modelo fit lineal de la primera sección obtuvimos un MAE y nMAD de 0.615 y 0.685.
# 
#                 En el modelo inicial RF un MAE de 0.561 ± 0.026 y nMAD de 0.612 ± 0.045.
# 
#                 El modelo final obtuvo un MAE de 0.552 ± 0.026 y nMAD de 0.606 ± 0.025   
# 
# ### Modelo PREDICTIVE
# 
# En el modelo fit lineal de la primera sección obtuvimos un MAE y nMAD de 0.633 y 0.683.
# 
#                 En el modelo inicial RF un MAE de 0.576 ± 0.026 y nMAD de 0.633 ± 0.030   
# 
#                 El modelo final obtuvo un MAE de 0.569 ± 0.031 y nMAD de 0.615 ± 0.047   
# 
# # *Discusión*
# 
# Optuna es muy bueno para minimizar errores y para minimizar costos computacionales.
# 
# Obtener una base de datos más grande puede ser beneficioso y abrir las puertas a usar otros modelos de ML como Neural Networks.
# 
# # *Conclusiones*
# 

# Viendo Dist. of minimal depth, ahora vemos como se distribuyen los arboles. Primero, Rperi es el que se usa en absolutamente todos los arboles como primer split, segundo lo lleva por poco vperpinf. Luego, en prioridad de segunda y tercera profundidad, snaptkperisnap e snapinf. Luego Todos las demás variables se utilizan de segunda en adelante, pero la mayoría en quinta y sexta profundidad. Sumando todos los otros datos de antes, podemos ver que en efecto debido a la poca significancia de las otras variables secundarias, el modelo se apoya muchisimo solo en rperi y vperpinf. Luego, divide y divide usando los mismo, hasta que no puede más, luego usa los secundarios, que como no tienen mucha relacion con el target, el modelo les da una relación y los utiliza. Ahí es cuando se equivoca.
# 

# Por lo que puedo concluir sumando todo el analisis, como bien se sabe, rperi, snapinf y vperpinf son los mejores. Por otro lado, la forma en que falla cada arbol varía increiblemente. Por lo que se puede decir que RF realmente es RANDOM. Asi mismo, con esta aleatoriedad podemos decir con certeza que los valores fisicos y temporales por satelite son más importantes y valiosos que los de cluster. Tiene sentido ya que hay una disminución de los casos considerable (1915 sat/44 clusters). Por lo mismo, al analizar los casos unicos en cada grupo de cluster como test, encontramos que hay variaciones increibles. Hay unos que tienen R2 muy bajo pero MAE mas bajo que los modelos base. Es decir, reforzamos que falta generalizar. Para toda la base de datos, de todas maneras el RF está sesgado y no puede predecir o aproximarse a los valores más pequeños y a los más altos. Esto, nuevamente por la promediación de los arboles y sus cortes. Esto, sin duda, esta ligado al hecho de que como es aleatorio, estos valores más altos y más pequeños no tienen un patron claro, debido a que las variables con las que depende el RF son muy pocas ligadas alos efectos fisicos. Al usar otras como de clusters, o de fml_b4inf, mratInf, peaksnap, etc. Realmente es un achunte más que una predicción de entender que patrón escondido entre los datos. Esto debido a que con las tablas antes hechas, hay variables que si las elimino del modelo, puede potencialmente mejorar. Sin embargo, esto no es estadisticamente significativo, debido a lo aleatorio de RF. Una vez me encontré con que peakmmean al eliminarlo mejoraba el modelo, pero esto es porque se reducen los folds, no porque sea algo general (es solo un sistema que por aleatoriedad achunta mejor sin esa variable). Por eso lo bueno de RF es usar varios arboles para promediar los errores malos y buenos. En general, el modelo mejora si eliminamos las variables de cluster. (Nuevamente, sigue sin ser significativo por la poca cantidad de datos).
# 
# Luego, analizando la correlacion de spearman entre los features y el target, podemos ver una diferencia entre las correlaciones reales y las predichas por RF. Por ejemplo:
#   var  rho_real  rho_pred  rho_residuo  capturada
#          rperi     0.349     0.737       -0.049      2.111
#       vperpinf     0.280     0.610       -0.052      2.177
# snaptkperisnap     0.224     0.259        0.091      1.155
#      peakmmean    -0.133    -0.185       -0.038      1.387
#       mratInf1    -0.109    -0.153       -0.028      1.407
#           conc    -0.090    -0.105       -0.034      1.177
#        snapinf     0.079     0.092        0.028      1.172
#    SpinBullock     0.073     0.087        0.024      1.183
#      fml_b4inf    -0.057     0.007       -0.078      0.119
#           btoa    -0.046     0.002       -0.053      0.037
#      masslostP    -0.044    -0.015       -0.055      0.338
#  scaleoflastMM     0.039     0.022        0.026      0.553
#          nsats    -0.035    -0.058       -0.003      1.621
#       peaksnap    -0.029    -0.003       -0.018      0.105
# 
# El modelo sobreestima la correlacion entre rperi y vperp. Encontrando que es es el doble de correlacionada comparado a lo real. Para otras variables no importantes segun el modelo, tenemos snaptkperisnap (Time to peri since infall), que encuentra la correlación y los relaciona casi igual que los datos. Sin embargo Para otras, no logra encontrar la relacion entre fml_b4inf, btoa, masslostP, solMM y peaksnap. 
# 
# Para los que si encuentra o no encuentra relacion, es directa relacion en como se equivoca. Por ejemplo nsats tiene una alta correlacion, cuando la real correlacion es mucho más baja de lo que piensa el sistema, por lo que nsats realmente no tiene correlacion entre el y el target. Pero el modelo encuentra que sí, por lo que se equivoca.
# 
# Por otro lado, las variables si significativas e correlacionadas con el target, el modelo tiende a sobreestimarlas, porloque por ej. rperi dice que es la unica responsable junto con vperpinf, pero al sobreestimarlas, el sistema depende unicamente de ellas para poder predecir bien. Por lo mismo, desestima las otras variables. Por ejemplo, con las significativas pero no tan correlacionadas podemos ver que no puede encontrar relacion, como con masslostP y peaksnap. Estas son significativas segun el modelo PRED, pero en el modelo ALL no las utiliza en lo absoluto.
# 
# 
# ______________________________________
# 
# 
# 
# En resumen, el modelo esta altamente ligado a lo aleatorio. Por otro lado, diferenciando entre modelo ALL y PRED, podemos ver que a falta de las indicativas más importantes (rperi, snaptkperisnap), el modelo PRED trata de encontrar un patrón en las variables que ALL no utiliza. En general, las variables de cluster son las menos importantes y las que no se correlacionan en nada con el target. El modelo ALL en especifico sobreestima la correlacion entre las variables más importantes y el target. Por lo que se podría decir que depende demasiado de ellas y no utiliza las otras, y/o que las otras no sirven para el target, y que al usarlas el modelo falla y no estima correctamente. Esto debido a que al ver las ramas, en satelites más equivocados depende más de variables no significativas (no rperi, vperp, etc.), y estas no son indicativas y falla constantemente.
# 

# # LaTeX macros
# 

# In[42]:


resultados = [
    ("maeLinealFit", mae_linealFit),
    ("nmadLinealFit", nmad_linealFit),
]

with open("tex/valores.tex", "w") as f:
    for nombre, valor in resultados:
        f.write(f"\\newcommand{{\\{nombre}}}{{{valor:.0f}}}\n")


# In[43]:
