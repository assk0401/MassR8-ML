# /// script
# dependencies = [
#     "marimo>=0.25.2",
# ]
# [tool.marimo.venv]
# path = "/home/tomate/Documentos/tesis/venv"
# writable = false
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Paquetes
    """)
    return


@app.cell
def _():
    import marimo as mo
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
    from sklearn.model_selection import GroupKFold, cross_validate, learning_curve, cross_val_predict
    from sklearn.metrics import mean_absolute_error, make_scorer
    from sklearn.base import clone
    from sklearn.utils.parallel import Parallel, delayed
    from scipy.stats import gaussian_kde, bootstrap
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
    from sklearn.inspection import permutation_importance, PartialDependenceDisplay
    plt.style.use(['science', 'no-latex'])  # 'no-latex' evita que scienceplots reactive LaTeX
    return (
        GroupKFold,
        Planck15,
        RandomForestRegressor,
        bootstrap,
        clone,
        const,
        cross_validate,
        fits,
        gaussian_kde,
        gridspec,
        joblib,
        learning_curve,
        make_scorer,
        mean_absolute_error,
        mo,
        np,
        optuna,
        os,
        pd,
        permutation_importance,
        plt,
        scipy,
        shap,
        subprocess,
        to_rgb,
        u,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    REVISAR SI HAY ALGUN PATRON ENTRE HOSTS DE CLUSTERS Y SUS SATELITES, tipo si el cluster es masivo y concentrado y spinea en vola los satelites son mas masivos o caen antes o lo que sea (IMPOSIBLE)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Tiempo entre infall y pericentro (tsnaptktperi)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    EL tiempo que demora en caer un cumulo difiere segun el tamaño del cluster, si es pequeño demora menos.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Normalizar 75%mass,50%,25%. para mostrar variables de tiempo, snapinf, etc.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Mas spin es que fusionó mas satelites mas masivos, afectando vperp, afectando la masa y finalmente rperi.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Separar entre medianas a la izq y no a la izq segun el grupo, ¿Pierde mas masa y tiene rperi mas chico? o Pierde mas masa y tiene rperi mas grande? y viceversa. Esto puede indicar efectos secundarios en como evoluciona pero no directamente a la perdida de masa. En tales variables tal vez acotar en grupos que SI afecten la masa, como un snapinf alto o conc alta o vperp bajo, etc. Para mostrar en scatter que el grupo en EFECTO se acota.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Explicar la definicion de Low y High claramente en diapos y el texto
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Resumen con las variables mas significativas, (vperp obvio pero despues las otras), y las que tienen una relacion con rperi mostrarlas y categorizarlas, incluyendo las que notienen ninguna relacion o efecto en la masa.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Poder acotar la poblacion de satelites a traves de varias variables (dejar solo masivos, early infall, etc.), y mostrarla en un scatter puede agudizar el efecto de correlacion entre rperi y time to 75%mass
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ¿Que parametro de RF sirve para el problema? ¿Que feature sirve?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Categorizar los features cada uno si tiene relacion o si tiene efecto, etc. Mostrar parametros que use y que ocurre con cada uno. Mostrar el feature importance, el modelo como funciona con cada parametro, empezar con un arbol. Crear preguntas en cada seccion de la presentacion, lo que nos llevó a hacer cada cosa.

    - ¿Se puede predecir la perdida de masa?
    - ¿Como creamos una variable representativa de la perdida de masa? ¿Que opciones tenemos?
    - ¿Como interactua nuestra variable con los datos y los efectos fisicos? ¿Que representa mas perdida de masa, como visualizarlo? ¿Vperp o rperi?
    - ¿Hay variable nueva aparte de rperi o vperp que afecte la masa o que afecte rperi?
    - ¿Cual variable sirve más para los modelos de predicción? ¿Hay que separar las variables en fisico y predictivo? ¿Cual puede indicar más perdida de masa?
    - ¿Podemos utilizar RF? ¿Un solo arbol? ¿Que fold utilizar? ¿Como evitar data leakage? ¿Como evitar relaciones entre variables?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Mucho texto, falta mas figuras explicativas/dibujos a mano de los objetos fisicos
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Justificar las diferencias con el dato
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Añadir los contour con el target y pensasr en una hipotesis para justificar los graficos que lo expliquen. Responder las preguntas (¿Afecta al massloss el ancho? ¿La concentracion?)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Rperi solo no puede predecir, las demas variables tienen un efecto
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Empezar con los dos sistemas, uno con valores orbitales y otro con todos al comienzo de la presentacion, explicando que necesitamos ver su diferencia y su posibilidad predictiva
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    RESPONDER QUE VARIABLES AFECTAN EL MASS LOSS
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data Load
    """)
    return


@app.cell
def _(Planck15, const, fits, np, pd, u):
    #-----------------------------------------------------------------------------#
    #                                                                             |
    #                              DATA LOAD                                      |
    with fits.open('datos/output_file.fits') as hdul:
        print(hdul.info())
        data = hdul[1].data
        dic = {col.name: data[col.name] for col in hdul[1].columns}
    for _key, arr in dic.items():
        if arr.dtype.byteorder == '>':
            dic[_key] = arr.byteswap().view(arr.dtype.newbyteorder())
    df = pd.DataFrame(dic)
    df = df.drop('fdminf_D_snaptkinf', axis=1)
    df = df.drop('tlookback_snap', axis=1)
    df = df.drop('inftkpeaksnap', axis=1)
    #--------------------------------------------------------------------------------
    df = df.reset_index(drop=True)
    #----------------------------------DATA FILTERS----------------------------------
    feats = ['halfsnap', 'snaptkpeaksnap', 'snaptkinfsnap', 'pkmsnap', 'inftkpeaksnap', 'snaptkperisnap', 'peritkpeaksnap', 'snapperi', 'snap_1', 'snapinf']
    t_cols = [col for col in df.columns if col in feats]  # drop meaningless columns
    #df = df.drop('snap_1', axis=1)
    df[t_cols] = df[t_cols] * 0.1
    df['massinf'] = np.log10(df['massinf'])
    df['mclinf'] = np.log10(df['mclinf'])
    df['mratInf1'] = df['massinf'] / df['mclinf']
    df['mratInf1'] = np.log10(df['mratInf1'])
    df['peakmmean'] = np.log10(df['peakmmean'])
    idx_peak = df.groupby('treeidsat')['fdminf'].idxmax()
    peaksnap_series = df.loc[idx_peak, 'snaptkinfsnap'].set_axis(df.loc[idx_peak, 'treeidsat'])
    df['peaksnap'] = peaksnap_series.reindex(df['treeidsat']).values  # Pasar todos los snap a Gyr
    mask_before_infall = df['peaksnap'] < 0
    df['masslostinf'] = np.where(mask_before_infall, df['peakmmean'] - df['massinf'], None)
    df['masslostP'] = np.where(mask_before_infall, (df['peakmmean'] - df['massinf']) / df['peakmmean'] * 100, None)  #Division de logaritmos
    dfFULL = df
    #df['snapinf'] = (df['snapinf']-np.max(df['snapinf']))*-1
    df = df[df['snaptkinfsnap'] >= 0]  # Apply log to masses
    #df['snapperi'] = np.max(df['snapperi']) - df['snapperi'] # Dar vuelta snapperi, antes estaba mientras más grande mas temprano en el universo.
    predictions = {'50%massLost': 0.5, '25%massLost': 0.75, '75%massLost': 0.25}
    time_cols = [('', 'snaptkinfsnap'), ('peri', 'snaptkperisnap')]
    for _nombre, val in predictions.items():
    # peakmmean_series = (df.loc[idx_peak, 'fdminf'] * df.loc[idx_peak, 'massinf']).set_axis(
    #     df.loc[idx_peak, 'treeidsat']
    # )
    #df['peakmmean'] = peakmmean_series.reindex(df['treeidsat']).values
        for suffix, time_col in time_cols:
            col_name = f'{_nombre}{suffix}' if suffix else _nombre

            def get_best_idx(x, v=val):
                crossed = x[x['fdminf'] <= v]
                if crossed.empty:
                    return None
    # ── masa final (ultimo fdminf de cada satelite) ────────────────────────────────
    # idx_final = df.groupby('treeidsat')['snaptkinfsnap'].idxmax()
                first_crossed_idx = crossed.index.min()
    # finalmass_series = (df.loc[idx_final, 'fdminf'] * df.loc[idx_final, 'massinf']).set_axis(
    #     df.loc[idx_final, 'treeidsat']
                first_crossed_val = x.loc[first_crossed_idx, 'fdminf']
    # df['finalmass'] = finalmass_series.reindex(df['treeidsat']).values
    # df['finalmass'] = np.log10(df['finalmass'])
    # # Obtener los valores de snaptkinfsnap para cada grupo (máximo por grupo)
    # finalsnap_series = df.loc[idx_final, 'snaptkinfsnap'].set_axis(
                closest_idx = (x['fdminf'] - v).abs().idxmin()
                closest_val = x.loc[closest_idx, 'fdminf']
    # df['finalsnap'] = finalsnap_series.reindex(df['treeidsat']).values
                dist_crossed = abs(first_crossed_val - v)
    # ── masa perdida antes del infall (solo si peaksnap es negativo) ───────────────
                dist_closest = abs(closest_val - v)
                if dist_closest < dist_crossed:
                    return min(first_crossed_idx, closest_idx)
                else:
                    return first_crossed_idx
            idx_final = df.groupby('treeidsat').apply(get_best_idx).dropna().astype(int)
            series = df.loc[idx_final.values].set_index(df.loc[idx_final.values, 'treeidsat'])[time_col].copy()
    # ── masa perdida antes del infall, en porcentaje ────────────────────────────────
            all_sats = df['treeidsat'].unique()
            missing = set(all_sats) - set(idx_final.index)
            for s in missing:
                series[s] = None
            df[col_name] = series.reindex(df['treeidsat']).values
            dfFULL[col_name] = series.reindex(dfFULL['treeidsat']).values
    if False:
        dfFULL['mratInf1'] = dfFULL['massinf'] / dfFULL['mclinf']
        nsats = dfFULL.groupby('treeidhost')['treeidsat'].nunique().reset_index(name='nsats')
        dfFULL = dfFULL.merge(nsats, on='treeidhost', how='left')
    # ── halfsnap: satelites que pasan fdminf < 0.5 ────────────────────────────────
        dfFULL['passed_above_1'] = dfFULL.groupby('treeidsat')['fdminf'].transform(lambda x: (x > 1).any())
        dfFULL['mclinf'] = np.log10(dfFULL['mclinf'])
        dfFULL['mratInf1'] = np.log10(dfFULL['mratInf1'])
        dfFULL['snapinf'] = (dfFULL['snapinf'] - np.max(dfFULL['snapinf'])) * -1
        dfFULL['snap_inf-peri'] = dfFULL['snapinf'] - dfFULL['snapperi']
        dfFULL['mlr8_75-50'] = dfFULL['50%massLost'] - dfFULL['25%massLost']
    # columnas a guardar por prediccion: (nombre_col, columna_tiempo)
        dfFULL['mlr8_50-25'] = dfFULL['75%massLost'] - dfFULL['50%massLost']
        dfFULL['mlr8_75-25'] = dfFULL['75%massLost'] - dfFULL['25%massLost']  # original
        dfFULL['fastML?'] = dfFULL['mlr8_75-50'] > dfFULL['mlr8_50-25']  # nueva
        dfFULL['snapperi'] = np.max(dfFULL['snapperi']) - dfFULL['snapperi']
        dfFULL.rename(columns={'snap_1': 'infsnapU'}, inplace=True)
    df['btoc'] = df['btoa'] / df['ctoa']
    nsats = df.groupby('treeidhost')['treeidsat'].nunique().reset_index(name='nsats')
    df = df.merge(nsats, on='treeidhost', how='left')
    df['snaptkperisnap'] = -1 * df['snaptkperisnap']
    df['passed_above_1'] = df.groupby('treeidsat')['fdminf'].transform(lambda x: (x > 2).any())
    df.rename(columns={'snap_1': 'infsnapU'}, inplace=True)
    df_sat = df.drop_duplicates(subset='treeidsat')
    cosmo = Planck15
    rho_crit_now = cosmo.critical_density(0)
    if True:
        rho_crit = rho_crit_now.to(u.kg / u.m ** 3)
        df_sat['R200'] = (3 * df_sat['mclinf'] * u.Msun.to(u.kg) / (4 * np.pi * 200 * rho_crit)) ** (1 / 3)
        df_sat['R200'] = df_sat['R200']
        print(df_sat['R200'][0] * u.m)
        print(df_sat['mclinf'][0] * u.Msun.to(u.kg) * u.kg)
        G = const.G
        df_sat['V200'] = np.sqrt(G * df_sat['mclinf'] * u.Msun.to(u.kg) / df_sat['R200'])
        print(df_sat['V200'][0] * u.m / u.s)
        df_sat['t_cross_Gyr'] = df_sat['R200'] / df_sat['V200'] * u.s.to(u.Gyr)
        print(df_sat['t_cross_Gyr'][0] * u.s)
    #df['peakmass'] = np.log10(df['peakmass'])
    #df['snap_inf-peri'] = (df['snapinf']-df['snapperi'])
    #df['fastML_75-50'] = df['50%massLost']- df['25%massLost'] # nuevo criterio que dice si la masa entre 75 y 25 va bajando o va subiendo (desde 75-50, tengoun numero, es este numero más bajo que 50-25? si es así, va perdiendo más masa mas rapido con el tiempo, si no no. (como una derivada del mass loss))
    #df['inst75'] = df['25%massLost']
    #df['instantML?'] =
    #df.rename(columns={'peaksnap': 'peakmass_timeInf'}, inplace=True) #Renombrar snap_1 para que no me reten
    #df.rename(columns={'nsats': 'Ninfallers'}, inplace=True) #Renombrar snap_1 para que no me reten
    #df.rename(columns={'SpinBullock': 'ClusterSpin_Bullock'}, inplace=True) #Renombrar snap_1 para que no me reten
    #df.rename(columns={'peaksnap': 'peakmass_time'}, inplace=True) #Renombrar snap_1 para que no me reten
    ##################################################################################
    #                                                                                #
    #                     CALCULATE R200, V200, t_cross en m y s                     #
    # Densidad crítica actual (z=0)
        print(df_sat['t_cross_Gyr'].describe())  #print(f"{col_name} ({time_col}) no-nulos: {df[col_name].notna().sum()}")  #Division de logaritmos  #dfFULL['peakmmean'] = np.log10(dfFULL['peakmmean'])  # cuanto demora de 75% al 50% en perder la masa  #dfFULL['fastML_75-50'] = dfFULL['50%massLost']- dfFULL['25%massLost'] # nuevo criterio que dice si la masa entre 75 y 25 va bajando o va subiendo (desde 75-50, tengoun numero, es este numero más bajo que 50-25? si es así, va perdiendo más masa mas rapido con el tiempo, si no no. (como una derivada del mass loss))  #dfFULL['inst75'] = dfFULL['25%massLost']  #dfFULL['instantML?'] =  # Dar vuelta snapperi, antes estaba mientras más grande mas temprano en el universo.  #Renombrar snap_1 para que no me reten  # Así esta variable queda como más grande demora mas en llegar a peri  #Renombrar snap_1 para que no me reten  #TODOS LOS SNAP ESTAN EN Gyr y tambien saque los satelites que no tienen 0.5 en fdminf  # ── Estimar R200 desde M200 ───────────────────────────────────────────────────  # R200 = (3 * M200 / (4 * pi * 200 * rho_crit))^(1/3)  # Mpc  # ── Estimar V200 ──────────────────────────────────────────────────────────────  # ── Tiempo de cruce virial ────────────────────────────────────────────────────  # ── Normalizar snap variables ─────────────────────────────────────────────────  #snap_cols = [col for col in df_sat.columns if col in feats]  #for col in snap_cols:  #    df_sat[col] = df_sat[col] / df_sat['t_cross_Gyr']  #print(df_sat[[f'{col}' for col in snap_cols]].describe())
    return df, dfFULL, df_sat


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    peakmmean finding parte del EDA, puede servir para explicar porque utilizamos desde infall
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Se puede explicar el punto de los peak mass, a partir del pre-processing que ocurre debido a satellites que entran en un grupo y caen al cluster
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    SI el fml_b4inf es alto, puede ser debido al pre-processing
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Si demoran en caer mclinf es mas grande...
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ojo con que los peakmmean bajos desaparecen rapido...

    fml_b4inf y peakmmean correlacionados?

    fmlb4inf la mayoria no pierde masa
    """)
    return


@app.cell
def _(df_sat, plt):
    plt.figure(figsize=(8, 5))
    plt.hist(df_sat['snapinf'], bins=15)
    plt.xlabel('snapinf',fontsize=17)
    plt.ylabel('Frecuencia',fontsize=17)
    plt.title('Distribución de snapinf',fontsize=25)
    plt.show()
    return


@app.cell
def _(df_sat, np, plt):
    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    N, bins, patches = ax1.hist(df_sat['peaksnap'], bins=16, color='steelblue')
    # --- Panel 1: peaksnap ---
    for _p in patches:
        if _p.get_x() >= 0:
            _p.set_facecolor('salmon')
    ax1.set_xlabel('Time of peak mass since infall', fontsize=17)
    ax1.set_ylabel('Satellite count', fontsize=17)
    ax1.text(1.3, 300, f"Peaks after infall:\n{np.sum(df_sat['peaksnap'] > 0) / len(df_sat['peaksnap']) * 100:.1f}%", fontsize=19, color='salmon')
    ax1.axvline(x=0, color='grey', linestyle='--', linewidth=1)
    sats_per_host = df_sat['treeidhost'].value_counts()
    ax2.hist(sats_per_host, color='steelblue', edgecolor='white')
    ax2.set_xlabel('Nº of satellites per host', fontsize=17)
    # --- Panel 2: sats per host ---
    ax2.set_ylabel('Nº of hosts', fontsize=17)
    ax1.text(0.02, 0.95, 'A', transform=ax1.transAxes, fontsize=28, fontweight='bold', va='top')
    ax2.text(0.02, 0.95, 'B', transform=ax2.transAxes, fontsize=28, fontweight='bold', va='top')
    plt.tight_layout()
    plt.savefig('dist_peaksnap_sats_per_host.pdf', dpi=300, bbox_inches='tight')
    # --- Letras A y B ---
    plt.show()
    return (sats_per_host,)


@app.cell
def _(sats_per_host):
    sats_per_host
    return


@app.cell
def _(sats_per_host):
    sats_per_host.mean()
    return


@app.cell
def _(df_sat, np):
    np.sum(df_sat['masslostP']<0.8)/len(df_sat)
    return


@app.cell
def _(df_sat, plt):
    plt.scatter(df_sat['rperi'],df_sat['snaptkperisnap'],s=0.1)
    return


@app.cell
def _(df_sat, plt):
    plt.scatter(df_sat['snapinf'],df_sat['mclinf'],s=0.1)
    return


@app.cell
def _(df_sat, plt):
    plt.figure(figsize=(8, 5))
    _vals = df_sat['masslostP'].dropna()
    plt.hist(_vals, bins=25)
    plt.xlabel('masslost b4 after Peak', fontsize=17)
    plt.ylabel('Frecuencia', fontsize=17)
    plt.title('Distribución de masslostP', fontsize=25)
    plt.show()
    return


@app.cell
def _():
    #!manim -pqh --fps 60 evolution_reveal.py EvolutionLinesReveal
    return


@app.cell
def _(df):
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
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # EDA
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Lineas de evolucion
    """)
    return


@app.cell
def _(df, np, pd, plt):
    maskperiHigh = df['rperi'] > np.quantile(df['rperi'], 0.9)
    maskperiLow = df['rperi'] < np.quantile(df['rperi'], 0.1)
    df_periLow = df[maskperiLow].reset_index(drop=True)
    df_periHigh = df[maskperiHigh].reset_index(drop=True)
    satelitesLow = df_periLow['treeidsat'].unique()
    satelitesHigh = df_periHigh['treeidsat'].unique()
    sat_ids = [satelitesLow[0], satelitesLow[1], satelitesLow[2], satelitesHigh[0], satelitesHigh[1], satelitesHigh[2]]
    _fig, _ax = plt.subplots(figsize=(10, 5))
    _styles = [{'color': 'steelblue', 'linestyle': '-', 'linewidth': 2}, {'color': 'dodgerblue', 'linestyle': '--', 'linewidth': 1.5}, {'color': 'royalblue', 'linestyle': '-.', 'linewidth': 1.5}, {'color': 'tomato', 'linestyle': '-', 'linewidth': 2}, {'color': 'firebrick', 'linestyle': '--', 'linewidth': 1.5}, {'color': 'salmon', 'linestyle': (0, (5, 2, 1, 2)), 'linewidth': 1.5}]
    labels = ['Low peri 1', 'Low peri 2', 'Low peri 3', 'High peri 1', 'High peri 2', 'High peri 3']
    arrow_offsets = [(0.3, 0.01), (0.8, 0.1), (-1, 0), (0.3, 0.15), (0.3, 0), (-0.5, -0.15)]
    ax_zoom = _ax.inset_axes([0.55, 0.38, 0.38, 0.3])
    ax_zoom.set_xlim(0.4, 1.3)
    ax_zoom.set_ylim(0.67, 0.8)
    ax_zoom.set_yticks([0.75])
    ax_zoom.axhline(0.75, color='black', linestyle=':', linewidth=2)
    ax_zoom.set_facecolor('white')
    ax_zoom.tick_params(axis='y', labelsize=20)
    ax_zoom.set_title('Zoom near 75% mass', fontsize=12, pad=2)
    for sat_id, _style, _label, offset in zip(sat_ids, _styles, labels, arrow_offsets):
        sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
        snapperiREAL = sat['snapperi'].iloc[0] - sat['snapinf'].iloc[0]
        halfsnap_val = sat['50%massLost'].iloc[0]
        q25snap_val = sat['75%massLost'].iloc[0]
        q75snap_val = sat['25%massLost'].iloc[0]
        _ax.plot(sat['snaptkinfsnap'], sat['fdminf'], label=_label, **_style)
        if not pd.isna(q75snap_val):
            fdminf_at_q75 = sat.iloc[(sat['snaptkinfsnap'] - q75snap_val).abs().argsort()[:1]]['fdminf'].values[0]
            _ax.scatter(q75snap_val, fdminf_at_q75, color=_style['color'], s=120, zorder=4, marker='v', linewidths=2, label='75% mass')
            ax_zoom.plot(sat['snaptkinfsnap'], sat['fdminf'], **_style, alpha=0.9)
            ax_zoom.scatter(q75snap_val, fdminf_at_q75, color=_style['color'], s=80, zorder=4, marker='v', linewidths=2)
    # ── zoom arriba a la derecha ──────────────────────────────────────────────────
    _ax.axhline(0.75, color='black', linestyle=':', linewidth=0.9)  # [x, y, width, height] relativo
    _ax.set_xlabel('Time since infall (Gyr)', fontsize=18)
    _ax.set_ylabel('% of mass since infall', fontsize=18)
    _ax.legend(fontsize=9, framealpha=0.9, ncol=2)
    _ax.set_facecolor('#f0f0f0')
    _fig.patch.set_facecolor('white')
    _ax.set_yticks([0.5, 0.75, 1])  # cambia 11 al tamaño que quieras
    _ax.tick_params(labelsize=18)
    _ax.yaxis.grid(True, linestyle='--', color='white', linewidth=0.8)
    _ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig('evolutionary_styled.pdf', dpi=300)
    #ax.axhline(0.5,  color='black', linestyle=':', linewidth=0.9)
    #ax.axhline(0.25, color='black', linestyle=':', linewidth=0.9)
    plt.show()  # 50% mass  #if not pd.isna(halfsnap_val):  #    fdminf_at_half = sat.iloc[(sat['snaptkinfsnap'] - halfsnap_val).abs().argsort()[:1]]['fdminf'].values[0]  #    ax.scatter(halfsnap_val, fdminf_at_half, color=style['color'], s=120, zorder=4, marker='x', linewidths=2)  # 25% mass  #if not pd.isna(q25snap_val):  #    fdminf_at_q25 = sat.iloc[(sat['snaptkinfsnap'] - q25snap_val).abs().argsort()[:1]]['fdminf'].values[0]  #    ax.scatter(q25snap_val, fdminf_at_q25, color=style['color'], s=120, zorder=4, marker='o', linewidths=2)  # 75% mass — también en zoom  # replicar en zoom  # cambia 11 al tamaño que quieras
    return


@app.cell
def _(df, dfFULL, np, plt):
    _styles = [{'color': 'steelblue', 'linestyle': '-', 'linewidth': 2}, {'color': 'dodgerblue', 'linestyle': '--', 'linewidth': 1.5}, {'color': 'royalblue', 'linestyle': '-.', 'linewidth': 1.5}, {'color': 'tomato', 'linestyle': '-', 'linewidth': 2}, {'color': 'firebrick', 'linestyle': '--', 'linewidth': 1.5}, {'color': 'salmon', 'linestyle': (0, (5, 2, 1, 2)), 'linewidth': 1.5}]

    def select_sats(data, n_each=3, q=0.1):
        """Primeros n_each satélites con rperi en el 10% más bajo y en el 10% más alto."""
        low = data[data['rperi'] < np.quantile(data['rperi'], q)]['treeidsat'].unique()
        high = data[data['rperi'] > np.quantile(data['rperi'], 1 - q)]['treeidsat'].unique()
        return list(low[:n_each]) + list(high[:n_each])

    def plot_evolution(ax, data, title, legend_vars=('rperi', 'fml_b4inf'), legend_loc='best'):
        sat_ids = select_sats(data)

        def fmt(sat, var):
            if var in sat.columns and sat[var].notna().any():
                return f'{var} = {sat[var].iloc[0]:.3f}'
            return f'{var} = n/a'
        for sat_id, style in zip(sat_ids, _styles):
            sat = data[data['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
            lbl = ', '.join((fmt(sat, v) for v in legend_vars))
            ax.plot(sat['snaptkinfsnap'], sat['fdminf'], label=lbl, **style)
            for col, marker, frac in [('50%mass', 'x', 0.5), ('75%mass', 'o', 0.75)]:
                if col in sat.columns and sat[col].notna().any():
                    t = sat[col].iloc[0]
                    ax.scatter(t, frac, color=style['color'], s=120, zorder=4, marker=marker, linewidths=2)
            tie = 'snaptkpeaksnap'
            if tie in sat.columns and sat[tie].notna().any():
                t_peak = sat[tie].iloc[0]
                idx = (sat['snaptkinfsnap'] - t_peak).abs().idxmin()  # ── etiqueta: una entrada por variable, separadas por coma ─────────────
                y_peak = sat.loc[idx, 'fdminf']
        for y in (0.25, 0.5, 0.75):
            ax.axhline(y, color='black', linestyle=':', linewidth=0.9)
        ax.set_ylabel('% of mass since infall', fontsize=18)
        ax.set_title(title, fontsize=16, fontweight='bold')  # marcadores de 50% y 75% de masa (si la columna existe y no es NaN)
        ax.set_facecolor('#f0f0f0')
        ax.set_yticks([0.25, 0.5, 0.75, 1, 2, 3])
        ax.tick_params(labelsize=16)
        ax.yaxis.grid(True, linestyle='--', color='white', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(fontsize=15, loc=legend_loc, framealpha=0.9)
        return sat_ids  # ── punto según snaptkpeaksnap (tiempo infall → peak) ──────────────────
    _fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    _fig.patch.set_facecolor('white')
    ids_top = plot_evolution(ax_top, df, 'df', legend_vars=('masslostP', 'fml_b4inf'))
    ids_bot = plot_evolution(ax_bot, dfFULL, 'dfFULL', legend_vars=('masslostP', 'fml_b4inf'))

    def x_range(data, ids):  #ax.scatter(-t_peak, y_peak, color=style['color'], s=220, zorder=6,
        t = data.loc[data['treeidsat'].isin(ids), 'snaptkinfsnap']  #           marker='*', edgecolor='black', linewidths=1)
        return (t.min(), t.max())
    lo_t, hi_t = x_range(df, ids_top)
    lo_b, hi_b = x_range(dfFULL, ids_bot)
    ax_bot.set_xlim(min(lo_t, lo_b), max(hi_t, hi_b))
    ax_bot.set_xlabel('Time since infall (Gyr)', fontsize=18)
    plt.tight_layout()
    plt.savefig('evolutionary_styled_df_vs_dfFULL.pdf', dpi=300)
    # ── mismos límites en x para ambos: unión del rango de los satélites mostrados ──
    plt.show()  # sharex lo propaga al panel de arriba
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Segun esto, si el satelite empezó en la simulación antes, su linea de evolucion termina antes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Descubri que los datos con tk o snaptkt en el nombre están al reves. Por lo menos eso fue el caso de 'inftkpeaksnap', el cual al multiplicar por -1 se ploteaba correctamente en las lineas de evolución ploteadas con snaptkinfsnap. Descubrí que es porque como estos tienen el cero en el punto de peak o de peri, como snaptkperisnap, eran negativos porque en la secuencia de tiempo iban -0.8,-0.7,-0.6, y como cae en -0.6, es decir, 0.6 snaps antes de peri, significa que es cuando cayó desde peri. Por lo que este ahora lo multiplique en los datos por -1 para que ahora sea directamente solo Cuanto demora hasta pericentro. Osea, que todos los objetos que tenemos tienen pericentro despues de caer.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Necesito revisar la columna 'peritkpeaksnap', no se que es, si el tiempo para llegar a peak desde peri o viceversa. En teoría, si le resto el tiempo de peri, deberia darme el tiempo de peak, pero no lo hizo. Con la misma logica, si resto cuando ocurrió peak, debería obtener cuando ocurrió peri, que es lo que quiero.
    """)
    return


@app.cell
def _(df_sat, np, plt):
    from scipy.stats import pearsonr
    _mask = df_sat['rperi'].notna() & df_sat['25%massLost'].notna()
    _x = df_sat.loc[_mask, 'rperi'].values
    y = df_sat.loc[_mask, '25%massLost'].values
    _x = _x[:539]
    y = y[:539]
    _m, _b = np.polyfit(_x, y, deg=1)
    y_fit = _m * _x + _b
    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    from scipy.stats import median_abs_deviation
    res = y - y_fit
    mae_linealFit = np.mean(np.abs(res))
    nmad_linealFit = 1.4826 * median_abs_deviation(res, scale=1)
    _r, _p = pearsonr(_x, y)
    _fig, _ax = plt.subplots(figsize=(8, 6))
    _ax.scatter(_x, y, s=30, color='steelblue', alpha=0.6, edgecolor='black', linewidths=0.4, label='Dataset. n=539')
    x_line = np.linspace(_x.min(), _x.max(), 200)
    _ax.plot(x_line, _m * x_line + _b, color='tomato', linewidth=2.5, label=f'Linear fit\ny = {_m:.3f}x + {_b:.3f}')
    _ax.text(0.02, 0.98, f'MAE = {mae_linealFit:.3f}\nNMAD = {nmad_linealFit:.3f}', transform=_ax.transAxes, fontsize=17, va='top', bbox=dict(facecolor='white', edgecolor='gray', alpha=0.9, boxstyle='round,pad=0.4'))
    _ax.set_xlabel('Pericenter distance', fontsize=13)
    _ax.set_ylabel('25% mass lost', fontsize=13)
    _ax.set_title('Pericenter distance vs 25% mass lost', fontsize=14, fontweight='bold')
    _ax.legend(loc='upper right', fontsize=14)
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('rperi_vs_25massLost_fit.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    return mae_linealFit, median_abs_deviation, nmad_linealFit


@app.cell
def _(plt):
    plt.rcdefaults()
    plt.style.use(['science', 'no-latex'])  # 'no-latex' evita que scienceplots reactive LaTeX
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## discirminations
    """)
    return


@app.cell
def _(df, gaussian_kde, np, plt):
    _discri = 'rperi'
    _qlow, _qhigh = (0.4, 0.6)
    _q_low_val = np.quantile(df[_discri].dropna(), _qlow)
    _q_high_val = np.quantile(df[_discri].dropna(), _qhigh)
    _maskHigh = df[_discri] >= _q_high_val
    _maskLow = df[_discri] < _q_low_val
    _col = '25%massLost'
    _titulo = 'At 75% mass'
    _fig, _ax = plt.subplots(1, 1, figsize=(10, 6))
    _font_scale = 1.5
    _, _bins_global = np.histogram(df[_col].dropna(), bins=24)
    _bin_widths = np.diff(_bins_global)
    means = {}
    for _mask_group, _color, _grp in [(_maskLow, 'steelblue', 'Low'), (_maskHigh, 'tomato', 'High')]:
        _df_group = df[_mask_group]
        _sats_puntos = _df_group.groupby('treeidsat')[_col].first()
        _vals = _sats_puntos.dropna().values
        _n_valid = len(_vals)
        if _n_valid < 3:
            continue
        _counts, _ = np.histogram(_vals, bins=_bins_global)
        _density_hist = _counts / (_counts.sum() * _bin_widths)
        _ax.bar(_bins_global[:-1], _density_hist, width=_bin_widths, align='edge', color=_color, alpha=0.05, edgecolor='gray', zorder=9)
        _hist_step = np.append(_density_hist, _density_hist[-1])
        _ax.step(_bins_global, _hist_step, where='post', color=_color, alpha=0.2, linewidth=2, zorder=10)
        if len(_vals) > 5:
            _kde = gaussian_kde(_vals, bw_method=0.3)
            _x_kde = np.linspace(_vals.min(), _vals.max(), 300)
            _kde_vals = _kde(_x_kde)
            _ax.plot(_x_kde, _kde_vals, color=_color, linewidth=2.5, linestyle='--', alpha=0.75, zorder=9)
        if len(_vals) > 5:
            _n_boot = 1000
            boot_medians = np.array([np.mean(np.random.choice(_vals, size=len(_vals), replace=True)) for _ in range(_n_boot)])
            median_val = np.mean(_vals)
            _ci_low = np.percentile(boot_medians, 5)
            _ci_high = np.percentile(boot_medians, 95)
            _ax.axvline(median_val, color=_color, linewidth=2, linestyle='-', zorder=7)
            _ax.axvspan(_ci_low, _ci_high, color=_color, alpha=0.25, zorder=0)
            means[_grp] = {'mean': median_val, 'ci_low': _ci_low, 'ci_high': _ci_high, 'color': _color}
    if 'Low' in means and 'High' in means:
        y_top = _ax.get_ylim()[1] * 0.9
        if means['Low']['mean'] < means['High']['mean']:
            _ax.text(means['Low']['ci_low'], y_top, f"{means['Low']['mean']:.2f}", color=means['Low']['color'], fontsize=11 * _font_scale, fontweight='bold', ha='right', va='center', zorder=11)
            _ax.text(means['High']['ci_high'], y_top, f"{means['High']['mean']:.2f}", color=means['High']['color'], fontsize=11 * _font_scale, fontweight='bold', ha='left', va='center', zorder=11)
        else:
            _ax.text(means['Low']['ci_high'], y_top, f"{means['Low']['mean']:.2f}", color=means['Low']['color'], fontsize=11 * _font_scale, fontweight='bold', ha='left', va='center', zorder=11)
            _ax.text(means['High']['ci_low'], y_top, f"{means['High']['mean']:.2f}", color=means['High']['color'], fontsize=11 * _font_scale, fontweight='bold', ha='right', va='center', zorder=11)
    if 'Low' in means and 'High' in means:
        y_diff = _ax.get_ylim()[1] * 0.75
        low_mean = means['Low']['mean']
        high_mean = means['High']['mean']
        if low_mean < high_mean:
            x_low = means['Low']['ci_high']
            x_high = means['High']['ci_low']
        else:
            x_low = means['High']['ci_high']
            x_high = means['Low']['ci_low']
        gap = x_high - x_low
        overlap_tolerance = 0.02
        if gap <= overlap_tolerance:
            x_mid = (x_low + x_high) / 2
            _ax.text(x_mid + 0.6, y_diff, 'Δ = 0', color='#B9B84E', fontsize=13 * _font_scale, fontweight='bold', ha='center', va='center', zorder=11)
        else:
            _ax.plot([x_low + 0.03, x_high - 0.03], [y_diff, y_diff], color='#B9B84E', linewidth=2.5, zorder=8)
            _ax.plot([x_low, x_low], [y_diff - 0.01, y_diff + 0.01], color='#B9B84E', linewidth=2.5, zorder=8)
            _ax.plot([x_high, x_high], [y_diff - 0.01, y_diff + 0.01], color='#B9B84E', linewidth=2.5, zorder=8)
            _ax.text(x_high + 0.25, y_diff, f'Δ = {gap:.2f}', color='#B9B84E', fontsize=13 * _font_scale, fontweight='bold', ha='left', va='center', zorder=11)
    _ax.set_ylabel('Density', fontsize=15 * _font_scale)
    _ax.set_facecolor('#faf7f6')
    _ax.yaxis.grid(True, linestyle='-', color='white', linewidth=0.8)
    _ax.set_axisbelow(True)
    # ── labels ──
    _ax.tick_params(labelsize=10 * _font_scale)
    _ax.set_xlabel('Target (Time to reach 75% mass)[Gyr]', fontsize=18 * _font_scale)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='steelblue', alpha=0.3, label=f'Low $r_{{\\mathrm{{peri}}}} population$ (< Q{int(_qlow * 100)})'), Patch(facecolor='tomato', alpha=0.3, label=f'High $r_{{\\mathrm{{peri}}}} population$ (> Q{int(_qhigh * 100)})')]
    _ax.legend(handles=legend_elements, loc='upper right', fontsize=10 * _font_scale, framealpha=0.9, edgecolor='gray')
    plt.savefig(f'histogramas_masa_{_discri}_perionly.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    # ── linea horizontal mostrando la diferencia ──
    plt.close()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    fdmpk puede ser importante
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Gif
    """)
    return


@app.cell
def _(df, gaussian_kde, np, os, plt):
    if False:
        import imageio
        _discri = 'mclinf'
        tmp_dir = 'hist_gif_frames'
        out_gif = f'histogramas_{_discri}_evolution.gif'
        os.makedirs(tmp_dir, exist_ok=True)
        plot_configs = [(0, 0, '25%massLost', '75% mass — infsnap', {'hatch': '', 'edgecolor': 'none', 'linestyle': '-'}), (1, 0, '50%massLost', '50% mass — infsnap', {'hatch': '', 'edgecolor': 'none', 'linestyle': '-'}), (0, 1, '75%massperi', '75% mass — perisnap', {'hatch': '', 'edgecolor': 'gray', 'linestyle': '-'}), (1, 1, '50%massperi', '50% mass — perisnap', {'hatch': '', 'edgecolor': 'gray', 'linestyle': '-'})]
        qlow_final = 0.4
        qhigh_final = 0.6
        q_low_final = np.quantile(df[_discri].dropna(), qlow_final)
        q_high_final = np.quantile(df[_discri].dropna(), qhigh_final)
        maskLow_final = df[_discri] < q_low_final
        maskHigh_final = df[_discri] >= q_high_final
        x_min_global, x_max_global = (np.inf, -np.inf)
        y_min_global, y_max_global = (0, -np.inf)
        for _col in ['25%massLost', '50%massLost', '75%massperi', '50%massperi']:
            for _mask_group in [maskLow_final, maskHigh_final]:
                _df_group = df[_mask_group]
                _sats_puntos = _df_group.groupby('treeidsat')[_col].first().dropna()
                _vals = _sats_puntos.values
                if len(_vals) < 3:
                    continue
                x_min_global = min(x_min_global, _vals.min())
                x_max_global = max(x_max_global, _vals.max())
                _, bins_g = np.histogram(_vals, bins=24)
                bw = np.diff(bins_g)
                _counts, _ = np.histogram(_vals, bins=bins_g)
                dens = _counts / (_counts.sum() * bw)
                _kde = gaussian_kde(_vals, bw_method=0.3)
                _x_kde = np.linspace(_vals.min(), _vals.max(), 300)
                _kde_vals = _kde(_x_kde)
                y_max_global = max(y_max_global, dens.max(), _kde_vals.max())
        _pad_x = (x_max_global - x_min_global) * 0.05
        _pad_y = y_max_global * 0.1
        x_min_global = x_min_global - _pad_x
        x_max_global = x_max_global + _pad_x
        y_max_global = y_max_global + _pad_y
        print(f'xlim: [{x_min_global:.2f}, {x_max_global:.2f}]')
        print(f'ylim: [0, {y_max_global:.3f}]')
        q_steps = np.arange(0.01, 0.41, 0.01)
        frame_files = []
        _font_scale = 1.5
        for _i, step in enumerate(q_steps):
            _qlow = step
            _qhigh = 1 - step
            _q_low_val = np.quantile(df[_discri].dropna(), _qlow)
            _q_high_val = np.quantile(df[_discri].dropna(), _qhigh)
            _maskLow = df[_discri] < _q_low_val
            _maskHigh = df[_discri] >= _q_high_val
            _fig, _axes = plt.subplots(2, 2, figsize=(16, 10), sharey='row', sharex='all', gridspec_kw={'wspace': 0, 'hspace': 0.1})
            for _row, col_idx, _col, _titulo, estilo in plot_configs:
                _ax = _axes[_row, col_idx]
                _, _bins_global = np.histogram(df[_col].dropna(), bins=24)
                _bin_widths = np.diff(_bins_global)
                for _mask_group, _color, _grp in [(_maskLow, 'steelblue', f'Low  Q{int(_qlow * 100):02d}'), (_maskHigh, 'tomato', f'High Q{int(_qhigh * 100):02d}')]:
                    _df_group = df[_mask_group]
                    _sats_puntos = _df_group.groupby('treeidsat')[_col].first()
                    n_nulos = _sats_puntos.isna().sum()
                    _vals = _sats_puntos.dropna().values
                    _n_valid = len(_vals)
                    if _n_valid < 3:
                        continue
                    _counts, _ = np.histogram(_vals, bins=_bins_global)
                    _density_hist = _counts / (_counts.sum() * _bin_widths)
                    _ax.bar(_bins_global[:-1], _density_hist, width=_bin_widths, align='edge', color=_color, alpha=0.15, edgecolor=estilo['edgecolor'], hatch=estilo['hatch'], zorder=9)
                    _hist_step = np.append(_density_hist, _density_hist[-1])
                    _ax.step(_bins_global, _hist_step, where='post', color=_color, alpha=0.3, linewidth=2, zorder=10, label=f'{_grp} n={_n_valid} None={n_nulos}')
                    if len(_vals) > 5:
                        _kde = gaussian_kde(_vals, bw_method=0.3)
                        _x_kde = np.linspace(_vals.min(), _vals.max(), 300)
                        _kde_vals = _kde(_x_kde)
                        _ax.plot(_x_kde, _kde_vals, color=_color, linewidth=2.5, linestyle='--', alpha=0.95, zorder=9)
                        _n_boot = 500
                        boot_means = np.array([np.mean(np.random.choice(_vals, size=len(_vals), replace=True)) for _ in range(_n_boot)])
                        mean_val = np.mean(_vals)
                        _ci_low = np.percentile(boot_means, 5)
                        _ci_high = np.percentile(boot_means, 95)
                        _ax.axvline(mean_val, color=_color, linewidth=2, linestyle='-', zorder=7, label=f'Mean={mean_val:.2f} [{_ci_low:.2f},{_ci_high:.2f}]')
                        _ax.axvspan(_ci_low, _ci_high, color=_color, alpha=0.1, zorder=0)
                title_colors = {0: 'steelblue', 1: 'tomato'}
                _ax.set_title(_titulo, color=title_colors[col_idx], fontsize=10 * _font_scale, fontweight='bold')
                _ax.set_facecolor('#f0f0f0')
                _ax.yaxis.grid(True, linestyle='-', color='white', linewidth=0.8)
                _ax.set_axisbelow(True)
                _ax.legend(fontsize=7 * _font_scale, loc='upper right')
            for _r in range(2):
                _axes[_r, 1].set_ylabel('')
                _axes[_r, 1].tick_params(labelleft=False)
                _axes[_r, 0].set_facecolor('#e8f0f7')
                _axes[_r, 1].set_facecolor('#f7ede8')
            for c in range(2):
                _axes[0, c].set_xlabel('')
                _axes[0, c].tick_params(labelbottom=False)
            for _ax in _axes.flatten():
                _ax.tick_params(labelsize=8 * _font_scale)
                _ax.set_xlim(x_min_global, x_max_global)
                _ax.set_ylim(0, y_max_global * 0.7)
            _axes[1, 0].set_xlabel('Tiempo (Gyr)', fontsize=10 * _font_scale)
            _axes[1, 1].set_xlabel('Tiempo (Gyr)', fontsize=10 * _font_scale)
            _axes[0, 0].set_ylabel('Density', fontsize=10 * _font_scale)
            _axes[1, 0].set_ylabel('Density', fontsize=10 * _font_scale)
            plt.suptitle(f'{_discri.upper()} — Azul < Q{int(_qlow * 100):02d} | Rojo > Q{int(_qhigh * 100):02d}', fontsize=12 * _font_scale, fontweight='bold')
            fname = os.path.join(tmp_dir, f'frame_{_i:03d}.pdf')
            _fig.savefig(fname, dpi=100, facecolor='white')
            plt.close(_fig)
            frame_files.append(fname)
        images = [imageio.imread(f) for f in frame_files]
        durations = [800] + [150] * (len(images) - 2) + [3000]
        imageio.mimsave(out_gif, images, format='GIF', duration=durations, loop=0)
        print(f'GIF guardado: {out_gif}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scatters
    """)
    return


@app.cell
def _():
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
    return var_labels, xvar_labels


@app.cell
def _(xvar_labels):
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
    return (var_styles,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    'massinf'        : r'Satellite mass at infall $\log M_{\mathrm{sat}}$ [dex]',
        'mclinf'         : r'Cluster mass at infall $\log M_{\mathrm{cl}}$ [dex]',
        'mratInf1'       : r'Mass ratio at infall $\frac{\log M_{\mathrm{sat}}}{\log M_{\mathrm{cl}}}$',
        'btoa'           : r'Cluster flattening ($b/a$)',
        'snapinf'        : 'Time to satellite infall since Big Bang [Gyr]',
        'peaksnap'       : 'Time of peak mass since infall [Gyr]',
        'snaptkperisnap' : 'Time to peri. since infall [Gyr]',
        'scaleoflastMM'  : 'Universe Scale at Last Cluster Merger',
        'snapperi'       : 'Time to peri. since Big Bang [Gyr]',
        'tsnaptktperi'   : 'Time of infall since pericenter [Gyr]',
        'SpinBullock'    : r'Bullock spin parameter ($\lambda_{\mathrm{B}}$)',
        'conc'           : 'Concentration parameter',
        'fml_b4inf'      : r'Mass lost since last mass increase [\%]',
        'nsats'          : 'Satell. count',
        'rperi'          : r'Pericenter distance $r_{\mathrm{peri}}$ [kpc]',
        'vperpinf'       : r'Perpendicular vel. at infall $v_{\perp}$ [km/s]',
        'fdmpk'          : r'Mass fraction relative to peak $M/M_{\mathrm{pk}}$',
        'peakmmean'       : r'Peak mass $\log M_{\mathrm{pk}}$ [dex]',
        'masslostP'      : r'Mass lost between peak and infall [\%]',
    """)
    return


@app.cell
def _(pd, plt):
    filas = [(1, 'Pericenter distance $r_{\\text{peri}}$', 'future'), (2, 'Time to pericenter since infall [Gyr]', 'future'), (3, 'Universe scale at last cluster merger*', 'future'), (4, 'Peak mass $\\log M_{\\text{pk}}$ [dex]', 'depends'), (5, 'Mass lost between peak and infall [%]', 'depends'), (6, 'Time of peak mass since infall [Gyr]', 'depends'), (7, 'Mass lost since last mass increase [%]', 'initial'), (8, 'Mass ratio at infall $\\log M_{\\text{sat}} / \\log M_{\\text{cl}}$', 'initial'), (9, 'Perpendicular velocity at infall $v_{\\perp}$ [km/s]', 'initial'), (10, 'Age of Universe at satellite infall [Gyr]', 'initial'), (11, 'Satellite count*', 'initial'), (12, 'Cluster flattening ($b/a$)*', 'initial'), (13, 'Bullock spin parameter $\\lambda_{\\text{B}}$*', 'initial'), (14, 'Concentration parameter*', 'initial')]
    df_tabla = pd.DataFrame(filas, columns=['#', 'Description', 'Tipe'])
    paleta_tipo = {'initial': {'fondo': '#e8f0f7', 'texto': 'steelblue', 'etiqueta': 'Initial'}, 'future': {'fondo': '#f7ede8', 'texto': 'tomato', 'etiqueta': 'Future'}, 'depends': {'fondo': '#f1ebf7', 'texto': '#9b59b6', 'etiqueta': 'Depends'}}
    n = len(df_tabla)
    _fig, _ax = plt.subplots(figsize=(7, 0.47 * n), facecolor='white')
    _ax.axis('off')
    tabla = _ax.table(cellText=[[r['#'], r['Description'], ''] for _, r in df_tabla.iterrows()], colLabels=['#', 'Description', ''], cellLoc='left', colWidths=[0.05, 0.75, 0.2], loc='center')
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(15)
    tabla.scale(1, 2.0)
    for j in range(3):
        celda = tabla[0, j]
        celda.set_facecolor('#1f3b57')
        celda.set_text_props(color='white', fontweight='bold')
        celda.set_edgecolor('white' if j < 2 else 'none')
    for _i, (_, _r) in enumerate(df_tabla.iterrows(), start=1):
        _p = paleta_tipo[_r['Tipe']]
        for j in range(3):
            celda = tabla[_i, j]
            celda.set_facecolor(_p['fondo'])
            if j < 2:
                celda.set_edgecolor('#d0d7de')
            else:
                celda.set_edgecolor('none')
    for tipo, _p in paleta_tipo.items():
        filas_tipo = [i + 1 for i in df_tabla.index[df_tabla['Tipe'] == tipo]]
        if not filas_tipo:
            continue
    # columna 3 vacía: aquí va la etiqueta de cada bloque
        mitad = filas_tipo[len(filas_tipo) // 2]
        tabla[filas_tipo[0], 2].get_text().set_text('')
        tabla[mitad, 2].get_text().set_text(_p['etiqueta'])
        tabla[mitad, 2].get_text().set_fontsize(21)
        tabla[mitad, 2].get_text().set_fontweight('bold')
        tabla[mitad, 2].get_text().set_color(_p['texto'])
        tabla[mitad, 2].get_text().set_ha('center')
    _ax.set_title('Variables to study', fontsize=24, fontweight='bold', color='#1f3b57', pad=2)
    plt.savefig('tabla_variables.pdf', bbox_inches='tight', facecolor='white')
    plt.close(_fig)
    # encabezado
    # filas: fondo según el tipo; borde horizontal solo en columnas 1 y 2
    # etiqueta en la columna 3, una sola vez por bloque (centrada verticalmente)
    print('Guardado: tabla_variables.pdf')  # sin líneas en la columna 3  # fila central del bloque  # limpia la primera del bloque  # la etiqueta va en la fila central, las demás del bloque quedan vacías
    return


@app.cell
def _(plt):
    plt.close('all')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Crear los gaussian kde con los sigma de gauss
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Expliar en unas slides las variables de tiempo de las que voy a hablar, time of infall, time since peri, time
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Solo poner infall para probar
    """)
    return


@app.cell
def _(
    bootstrap,
    df_sat,
    draw_delta_indicator,
    gaussian_kde,
    gridspec,
    np,
    pd,
    plt,
    to_rgb,
    var_labels,
    var_styles,
    xvar_labels,
):
    _xvar = 'rperi'
    _mass = '25'
    _peri = ''
    _yvar = _mass + '%massLost' + _peri
    _xlabel_text = xvar_labels.get(_xvar, _xvar)
    _contour_fractions = [0.3413, 0.6827, 0.9544]
    _exceptions = {_xvar, _yvar, 'treeidsat', 'treeidhost', 'fdminf', 'snaptkinfsnap', 'infsnapU', 'mratinf', 'tlookback_peri', 'finalsnap', 'snap_inf-peri', 'ctoa', 'finalmass', 'vtotinf', 'peakmass', '25%massLost', '50%massLost', '75%massLost', '75%massLostperi', '50%massLostperi', '25%massLostperi', 'V200', 'R200', 'pkmsnap', 'btoc', 't_cross_Gyr', 'snaptkpeaksnap', 'tsnaptktperi', 'masslostinf', 'passed_above_1', 'peritkpeaksnap'}
    _vars_to_run = [c for c in df_sat.columns if c == 'masslostP' or (c not in _exceptions and pd.api.types.is_numeric_dtype(df_sat[c]) and (not pd.api.types.is_bool_dtype(df_sat[c])))]
    _group_names = ['Low', 'High']
    _group_colors = {'Low': 'steelblue', 'High': 'tomato'}
    _group_label_angles = {'Low': 135, 'High': 45}
    _default_style = {'bg_color': 'white', 'title_color': 'black', 'fig_facecolor': 'white', 'text_color': 'black', 'grid_color': '#cccccc'}
    from scipy.stats import chi2

    def _gaussian_levels_for_fractions(density, fractions):
        """
        Calcula niveles de densidad correspondientes a las regiones
        de confianza de una gaussiana bivariante.

        fractions: probabilidades encerradas por cada contorno.
        """
        fractions = np.asarray(fractions, dtype=float)
        chi2_levels = chi2.ppf(fractions, df=2)
        levels = density.max() * np.exp(-chi2_levels / 2)
        order = np.argsort(levels)
        return (levels[order], fractions[order])

    def _plot_contours_with_labels(xg, yg, XX, YY, density, levels, ax_main, color, group_name, label_angle_deg=45, bg='white', fractions=None):
        """
        Dibuja los contornos KDE con etiquetas 1σ, 2σ y 3σ.
        """
        if fractions is None:
            fractions = [0.6827, 0.9545, 0.9973]
        sigma_labels = ['3σ', '2σ', '1σ']
        contour = ax_main.contour(XX, YY, density, levels=levels, colors=color, linewidths=1.3)
        target_dir = np.array([np.cos(np.radians(label_angle_deg)), np.sin(np.radians(label_angle_deg))])
        data_list = []
        for level_idx, level_value in enumerate(contour.levels):
            segments = contour.allsegs[level_idx]
            fraction_idx = np.argmin(np.abs(levels - level_value))
            percentage = fractions[fraction_idx] * 100
            sigma_label = sigma_labels[fraction_idx]
            data_list.append({'Grupo': group_name, 'Contorno': level_idx + 1, 'Valor Densidad': level_value, 'Porcentaje Gaussiano': percentage, 'Sigma': sigma_label, 'Regiones': len(segments)})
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
            if norm > 1e-09:
                offset_dir = offset_dir / norm
            else:
                offset_dir = target_dir
            label_x = label_x + offset_dir[0] * 0.02 * (XX.max() - XX.min())
            label_y = label_y + offset_dir[1] * 0.02 * (YY.max() - YY.min())
            ax_main.text(label_x, label_y, sigma_label, fontsize=15, fontweight='bold', color=color, bbox=dict(boxstyle='round,pad=0.1', facecolor=bg, edgecolor='none'), ha='center', va='center', zorder=10)
        return (pd.DataFrame(data_list), contour)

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
        return {'variable': var, 'low_x': np.nan, 'low_y': np.nan, 'high_x': np.nan, 'high_y': np.nan, 'dx': np.nan, 'dy': np.nan, 'categoria': 'sin datos'}

    def save_summary_table(rows, path):
        df_sum = pd.DataFrame(rows)
        order = {'izquierda arriba': 0, 'izquierda abajo': 1, 'otros': 2, 'sin datos': 3, 'derecha abajo': 4, 'derecha arriba': 5}
        df_sum = df_sum.sort_values(by='categoria', key=lambda s: s.map(order), kind='stable').reset_index(drop=True)

        def fmt_pair(a, b):
            return '—' if np.isnan(a) or np.isnan(b) else f'({a:.3f}, {b:.3f})'
        cell_text = [[var_labels.get(r.variable, r.variable), fmt_pair(r.low_x, r.low_y), fmt_pair(r.high_x, r.high_y), fmt_pair(r.dx, r.dy), r.categoria] for r in df_sum.itertuples()]
        col_labels = ['Variable', 'Mediana Low (x, y)', 'Mediana High (x, y)', 'Δ = Low − High (Δx, Δy)', 'Categoría']
        row_colors = {'izquierda arriba': '#d6f0e0', 'izquierda abajo': '#b1cef5', 'otros': '#eeeeee', 'sin datos': '#f8f8f8', 'derecha abajo': '#f88484', 'derecha arriba': '#f5d69e'}
        df_sum['magnitud_delta'] = np.sqrt(df_sum['dx'] ** 2 + df_sum['dy'] ** 2)
        magnitudes = df_sum['magnitud_delta'].replace([np.inf, -np.inf], np.nan)
        referencia = magnitudes.quantile(0.95)
        if pd.isna(referencia) or referencia <= 0:
            referencia = magnitudes.max()
        if pd.isna(referencia) or referencia <= 0:
            referencia = 1.0
        intensidad = (magnitudes / referencia).clip(0, 1).fillna(0)
        intensidad_min = 0.15
        intensidad_max = 1.0

        def color_intensificado(color_base, intensidad_fila):
            """
            Mezcla el color base con blanco.
            Mayor intensidad -> color más saturado.
            """
            rgb = np.array(to_rgb(color_base))
            blanco = np.ones(3)
            factor = intensidad_min + (intensidad_max - intensidad_min) * intensidad_fila
            resultado = blanco * (1 - factor) + rgb * factor
            return resultado
        fig_t, ax_t = plt.subplots(figsize=(13, 0.4 * len(df_sum) + 1.8), facecolor='white')
        ax_t.axis('off')
        tbl = ax_t.table(cellText=cell_text, colLabels=col_labels, cellLoc='center', loc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1, 1.5)
        tbl.auto_set_column_width(list(range(len(col_labels))))
        for j in range(len(col_labels)):
            tbl[0, j].set_facecolor('#333333')
            tbl[0, j].set_text_props(color='white', fontweight='bold')
        for i, row in enumerate(df_sum.itertuples(), start=1):
            categoria = row.categoria
            color_base = row_colors.get(categoria, 'white')
            factor = intensidad.iloc[i - 1]
            color_fila = color_intensificado(color_base, factor)
            for j in range(len(col_labels)):
                tbl[i, j].set_facecolor(color_fila)
        ax_t.set_title(f'Posición de las medianas bootstrap Low vs High — x = {_xvar}, y = {_yvar}\nEl color se intensifica con la magnitud $\\sqrt{{\\Delta x^2 + \\Delta y^2}}$', fontsize=12, fontweight='bold')
        fig_t.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.show()
        return df_sum
    summary_rows = []
    for _var in _vars_to_run:
        try:
            _x_raw = df_sat[_xvar].values.astype(float)
            _y_raw = df_sat[_yvar].values.astype(float)
            _v_raw = df_sat[_var].values.astype(float)
            mask_valid = np.isfinite(_x_raw) & np.isfinite(_y_raw) & np.isfinite(_v_raw)
            _x, y_1, _vals_var = (_x_raw[mask_valid], _y_raw[mask_valid], _v_raw[mask_valid])
            _low_data = len(_x) < 400
            _n_bins = 15 if _low_data else 23
            _contour_alpha = 0.1 if _low_data else 0.85
            _show_scatter = _low_data
            _q_low_val = np.quantile(_vals_var, 0.33)
            _q_high_val = np.quantile(_vals_var, 0.67)
            _cat = np.where(_vals_var < _q_low_val, 'Low', np.where(_vals_var > _q_high_val, 'High', 'Medium'))
            _style = {**_default_style, 'title': f'{_var}: Low vs High', **var_styles.get(_var, {})}
            _fig = plt.figure(figsize=(11, 9), facecolor=_style['fig_facecolor'])
            _x_buffer = (_x.max() - _x.min()) * 0.15
            _y_buffer = (y_1.max() - y_1.min()) * 0.15
            _x_grid = np.linspace(_x.min() - _x_buffer, _x.max() + _x_buffer, 200)
            _y_grid = np.linspace(y_1.min() - _y_buffer, y_1.max() + _y_buffer, 200)
            _cell_dx, _cell_dy = (_x_grid[1] - _x_grid[0], _y_grid[1] - _y_grid[0])
            _XX, _YY = np.meshgrid(_x_grid, _y_grid)
            _positions = np.vstack([_XX.ravel(), _YY.ravel()])
            _gs = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], hspace=0.05, wspace=0.05)
            _ax_main = _fig.add_subplot(_gs[1, 0])
            _ax_histx = _fig.add_subplot(_gs[0, 0], sharex=_ax_main)
            _ax_histy = _fig.add_subplot(_gs[1, 1], sharey=_ax_main)
            _ax_snap = _fig.add_subplot(_gs[0, 1])
            _snap_vals = df_sat.loc[mask_valid, _var].values
            _ax_snap.hist(_snap_vals, bins=15, density=True, color=_style['title_color'], edgecolor=_style['title_color'], linewidth=0.5)
            _ax_snap.axvline(_q_low_val, color='white', linewidth=3, linestyle='--', zorder=5)
            _ax_snap.axvline(_q_high_val, color='white', linewidth=3, linestyle='--', zorder=5)
            _ax_snap.set_xlim(_snap_vals.min(), _snap_vals.max())
            _ax_snap.set_xticks([_snap_vals.min(), _snap_vals.max()])
            _ax_snap.set_xticklabels([f'{v:.1f}' for v in _ax_snap.get_xticks()])
            for _label in _ax_snap.get_xticklabels():
                _label.set_fontweight('bold')
            _ax_snap.set_yticks([])
            import matplotlib.colors as mcolors
            _ax_snap.set_title('Tercile boundaries for\n' + _style['title'], fontsize=16, color=_style['title_color'], loc='right', fontweight='bold')
            _ax_snap.tick_params(axis='x', labelsize=11, colors=_style['text_color'])
            _ax_snap.set_facecolor(_style['bg_color'])
            for _spine in _ax_snap.spines.values():
                _spine.set_color(_style['text_color'])
            _ax_snap.grid(True, color=_style['grid_color'], linewidth=0.5, alpha=0.6)
            _ax_main.set_xlim(_x.min() - _x_buffer, _x.max() + _x_buffer)
            _ax_main.set_ylim(y_1.min() - _y_buffer, y_1.max() + _y_buffer)
            for _ax in [_ax_main, _ax_histx, _ax_histy]:
                _ax.set_facecolor(_style['bg_color'])
                _ax.tick_params(colors=_style['text_color'])
                for _spine in _ax.spines.values():
                    _spine.set_color(_style['text_color'])
            _stats, _raw_vals, _extents = ({}, {}, [])
            _, _bins_x_shared = np.histogram(_x, bins=_n_bins)
            _, _bins_y_shared = np.histogram(y_1, bins=_n_bins)
            for _grp in _group_names:
                _mask = _cat == _grp
                _xg, _yg = (_x[_mask], y_1[_mask])
                _color = _group_colors[_grp]
                if len(_xg) < 5:
                    continue
                _raw_vals[_grp] = {'x': _xg, 'y': _yg}
                _kde = gaussian_kde(np.vstack([_xg, _yg]), bw_method=0.25)
                _density = _kde(_positions).reshape(_XX.shape)
                _levels, _fracs = _gaussian_levels_for_fractions(_density, _contour_fractions)
                _cs = _ax_main.contour(_XX, _YY, _density, levels=_levels, colors=_color, linewidths=1.3, alpha=_contour_alpha)
                _df_contour_info, _css = _plot_contours_with_labels(_xg, _yg, _XX, _YY, _density, _levels, _ax_main, _color, _grp, label_angle_deg=_group_label_angles[_grp], bg=_style['bg_color'], fractions=_fracs)
                _inside = _density >= _levels[0]
                if _inside.any():
                    _extents.append((_XX[_inside].min(), _XX[_inside].max(), _YY[_inside].min(), _YY[_inside].max()))
                if _show_scatter:
                    _ax_main.scatter(_xg, _yg, s=22, color=_color, edgecolor=_style['text_color'], linewidths=0.4, alpha=0.13, zorder=5)
                _rng = np.random.default_rng()
                _res_x = bootstrap((_xg,), np.median, n_resamples=10000, random_state=_rng, confidence_level=0.95, method='percentile')
                _res_y = bootstrap((_yg,), np.median, n_resamples=10000, random_state=_rng, confidence_level=0.95, method='percentile')
                _mean_x, _mean_y = (np.median(_xg), np.median(_yg))
                _ci_x_low, _ci_x_high = _res_x.confidence_interval
                _ci_y_low, _ci_y_high = _res_y.confidence_interval
                _stats[_grp] = {'mean_x': _mean_x, 'ci_x_low': _ci_x_low, 'ci_x_high': _ci_x_high, 'mean_y': _mean_y, 'ci_y_low': _ci_y_low, 'ci_y_high': _ci_y_high, 'color': _color}
                _ax_main.plot(_mean_x, _mean_y, marker='*', markersize=22, color=_color, markeredgecolor=_style['text_color'], markeredgewidth=1.3, zorder=6, label=f'{_grp} median ({_mean_x:.2f}, {_mean_y:.2f})')
                _ax_histx.hist(_xg, bins=_bins_x_shared, density=True, histtype='step', color=_color, linewidth=1.8, label=f'High tercile ($>Q_{{66,n=502}}$)' if _color == 'tomato' else f'Low tercile ($<Q_{{33,n=502}}$)')
                _ax_histx.axvline(_mean_x, color=_color, linestyle='-', linewidth=2.5, zorder=5)
                _ax_histx.axvspan(_ci_x_low, _ci_x_high, color=_color, alpha=0.2, zorder=4)
                _ax_histy.hist(_yg, bins=_bins_y_shared, density=True, orientation='horizontal', histtype='step', color=_color, linewidth=1.8)
                _ax_histy.axhline(_mean_y, color=_color, linestyle='-', linewidth=2.5, zorder=5)
                _ax_histy.axhspan(_ci_y_low, _ci_y_high, color=_color, alpha=0.2, zorder=4)
            if _extents:
                _x_lo, _x_hi = (min((e[0] for e in _extents)), max((e[1] for e in _extents)))
                _y_lo, _y_hi = (min((e[2] for e in _extents)), max((e[3] for e in _extents)))
                for _g in _stats.values():
                    _x_lo, _x_hi = (min(_x_lo, _g['mean_x']), max(_x_hi, _g['mean_x']))
                    _y_lo, _y_hi = (min(_y_lo, _g['mean_y']), max(_y_hi, _g['mean_y']))
                _pad_x, _pad_y = (0.1 * (_x_hi - _x_lo), 0.1 * (_y_hi - _y_lo))
                _y_lo_final = _y_lo - _pad_y
                if y_1.min() >= 0:
                    _y_lo_final = max(0, _y_lo_final)
                _ax_main.set_xlim(_x_lo - _pad_x, _x_hi + _pad_x)
                _ax_main.set_ylim(_y_lo_final - 0.12, _y_hi + _pad_y + 0.05)
            if 'Low' in _stats and 'High' in _stats:
                draw_delta_indicator(_ax_histx, _stats['Low'], _stats['High'], 'mean_x', 'ci_x_low', 'ci_x_high', orientation='horizontal')
                draw_delta_indicator(_ax_histy, _stats['Low'], _stats['High'], 'mean_y', 'ci_y_low', 'ci_y_high', orientation='vertical')
                lx, ly = (_stats['Low']['mean_x'], _stats['Low']['mean_y'])
                hx, hy = (_stats['High']['mean_x'], _stats['High']['mean_y'])
                d_x, d_y = (lx - hx, ly - hy)
                categoria = classify_position(d_x, d_y)
                summary_rows.append({'variable': _var, 'low_x': lx, 'low_y': ly, 'high_x': hx, 'high_y': hy, 'dx': d_x, 'dy': d_y, 'categoria': categoria})
            else:
                summary_rows.append(empty_row(_var))
            _ax_main.set_xlabel(_xlabel_text, fontsize=18, color=_style['text_color'])
            _ax_main.set_ylabel(f'Time to lose {_mass}\\% of infall mass [Gyr]', fontsize=18, color=_style['text_color'])
            _legend = _ax_main.legend(fontsize=13, loc='best', facecolor='black', edgecolor='black')
            for _text in _legend.get_texts():
                _text.set_color('black')
            _ax_histx.set_ylabel('Density', fontsize=20, color=_style['text_color'])
            _ax_histx.tick_params(labelbottom=False)
            _ax_histx.legend(fontsize=13)
            _ax_histy.set_xlabel('Density', fontsize=20, color=_style['text_color'])
            _ax_histy.tick_params(labelleft=False)
            plt.savefig(f'{_xvar}_{_mass}{_peri}mass_{_var}_combined.pdf', dpi=300, bbox_inches='tight', facecolor=_fig.get_facecolor())
            plt.close(_fig)
        except Exception as e:
            print(f'Error con var={_var}: {e}')
            plt.close('all')
            if not any((r['variable'] == _var for r in summary_rows)):
                summary_rows.append(empty_row(_var))
    if False:
        df_summary = save_summary_table(summary_rows, f'tabla_medianas_{_xvar}_{_yvar}.pdf')
    return chi2, empty_row, summary_rows


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    rperi afecta al conc? o viceversa

    si snapinf es alto (universo temprano, porque es lookback), la pericenter distance aumenta. Cayó en el universo temprano y obtuvo una dist. pericentro más grande?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Relacion de mratInf1 se pasa a peakmmean, siendo el peakmmean masindirecto y mas secundario efecto.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    alto concentrados son mas relajados, llegan al cluster con vperp  mas baja
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Relacion snapinf con mratinf, a mayor diferencia entre sat y clust (high mratinf), snap inf demora más (relacion lineal).
    - mratinf lineal con peakmmean
    - fml_b4inf no afecta 75%mass,
    - Peakmmean lineal con massinf, a mayor peak mass, mayor mass inf y además más perdida de masa. Massinf y peakmmean altamente correlacionados. Massinf por sí solo tiene distribución más distinta entre grupo alto y bajo que peakmmean, peakmmean tiene Δ=0.05, massinf tiene Δ=0.10
    - Ninguna relacion entre fml_b4inf y snapinf.
    - Mediana-alta relacion entre mratInf1 y tlookback_peri, e 75%mass
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Encontre que los puntos 75%, 50% y 25%mass son discretos. Varios puntos tienen el mismo 75%mass pero distinto vperp o mclinf. Esto muestra un posible problema. Varios puntos dan el mismo resultado (no es inyectiva la funcion), por lo que seria muy dificil tratar de encontrar el origen de ese punto con esa sola variable, es decir, esto recalca que es un problema multi-dimensional.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Variables con algo... (todos vistos en histograma 75% y 50%mass)

    massinf
    mclinf (pero solo evidente en 50%mass y since pericenter)
    peakmmean
    pkmsnap (only in 50%mass)
    snapinf (really high in 50%mass y since pericenter, same effect with snapperi)
    really low but SpinBullock kinda affects
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Feature
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    categorizar para los distintos features, mratinf (hacer los circulos del scatter mas grande o chicos con eso), si es mas estirado o circular usando btoa (añadir un simbolo).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    que causa el scatter, rperi no es suficiente por si solo para predecir 75%mass o 50%mass, es un problema mas ccomplicado.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Hacer un resumen/historia desde el inicio del problema, que responden los graficos, hacer las preguntas... rperi afecta, pero tambien lo hace scaleoflastMM, conc o tambien snapperi, etc.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Primero, en el eje x Tenemos el tiempo que demoro en caer, 0 es mas cerca del inicio del universo asi que cayó muy rapido. Y en el eje y, tenemos la masa del cluster en infall. Podemos ver que la relación es directa y negativa (pearson -0.6). Además, en color tenemos el tiempo en el que ocurrió el peak de masa. viendo esto, podemos ver que a medida que el objeto cayó muy rapido (los de la izquierda), tambien estos tuvieron su peak de masa muy temprano (valor alto de color amarillo)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Manim animation run
    """)
    return


@app.cell
def _():
    # Sintaxis: !manim [opciones] [archivo] [NombreDeLaClase]
    #!manim -pqh --fps 60 manim.py EvolutionaryAnimation
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Modelo decision Tree
    """)
    return


@app.cell
def _(make_scorer, np, scipy):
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
    return nmad_scorer, normalized_median_absolute_deviation


@app.cell
def _(
    GroupKFold,
    df_sat,
    mean_absolute_error,
    normalized_median_absolute_deviation,
    plt,
):
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.model_selection import train_test_split, cross_val_score
    todas_vari = ['fml_b4inf', 'mratInf1', 'vperpinf', 'snapinf', 'peakmmean', 'masslostP', 'rperi', 'snaptkperisnap', 'peaksnap']
    predic_vari = ['fml_b4inf', 'mratInf1', 'vperpinf', 'snapinf', 'peakmmean', 'masslostP', 'peaksnap']
    mask_valid_1 = df_sat['25%massLost'].notna()
    print(f'NaN eliminados: {(~mask_valid_1).sum()}')
    print(f'Samples válidos: {mask_valid_1.sum()}')
    _X = df_sat.loc[mask_valid_1, todas_vari].values
    y_2 = df_sat.loc[mask_valid_1, '25%massLost'].values
    groups = df_sat.loc[mask_valid_1, 'treeidhost'].values
    X_train, X_test, y_train, y_test, groups_train, groups_test = train_test_split(_X, y_2, groups, test_size=0.354, random_state=42)
    _model = DecisionTreeRegressor(max_depth=8, random_state=42)
    _model.fit(X_train, y_train)
    y_pred = _model.predict(X_test)
    _mae = mean_absolute_error(y_test, y_pred)
    _nmad = normalized_median_absolute_deviation(y_test, y_pred)
    gkf = GroupKFold(n_splits=3)
    cv_scores = cross_val_score(DecisionTreeRegressor(max_depth=8, random_state=42), _X, y_2, groups=groups, cv=gkf, scoring='neg_mean_absolute_error')
    print('=== Indicadores de Error (Test Set) ===')
    print(f'MAE:  {_mae:.4f}')
    print(f'nMAD: {_nmad:.4f}')
    print(f'\nCV (GroupKFold, -MAE): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}')
    importances = _model.feature_importances_
    for _name, imp in sorted(zip(todas_vari, importances), key=lambda x: -x[1]):
        print(f'  {_name:20s} {imp:.4f}')
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, edgecolor='k', s=20, alpha=0.6, label=f'Test set (N = {len(y_test)})')
    lims = [0, 5.5]
    plt.plot(lims, lims, 'r--', linewidth=1, label='1:1 line')
    plt.xlim(0, 5.5)
    plt.ylim(0, 5)
    plt.xlabel('True value [Gyr]', fontsize=14)
    plt.ylabel('Prediction [Gyr]', fontsize=14)
    plt.legend(loc='upper left', fontsize=11, framealpha=0.9)
    plt.gca().set_facecolor('#eafcff')
    stats_text = f'MAE  = {_mae:.3f} Gyr\nnMAD = {_nmad:.3f}'
    plt.text(0.95, 0.05, stats_text, transform=plt.gca().transAxes, fontsize=12, fontweight='bold', ha='right', va='bottom', bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.4'))
    plt.tight_layout()
    plt.savefig('dt_real_vs_pred.pdf', dpi=300)
    plt.show()
    return (mask_valid_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Group Split
    """)
    return


@app.cell
def _(GroupKFold, df_sat, np):
    predic_vari_1 = ['fml_b4inf', 'mratInf1', 'vperpinf', 'snapinf', 'peakmmean', 'masslostP', 'peaksnap']
    todas_vari_1 = ['fml_b4inf', 'mratInf1', 'vperpinf', 'snapinf', 'peakmmean', 'masslostP', 'rperi', 'snaptkperisnap', 'peaksnap']
    _feature = '25%massLost'
    X_ALL = df_sat.loc[:, todas_vari_1].values
    df_satP = df_sat.copy()
    df_satP.loc[df_satP['peaksnap'] > 0, ['peaksnap', 'peakmmean']] = np.nan
    X_PREDIC = df_satP.loc[:, predic_vari_1].values
    y_3 = df_sat[_feature].values
    groups_1 = df_sat['treeidhost'].values
    print(groups_1.shape)
    _mask_validos = ~np.isnan(y_3)
    print(f'Datos originales: {len(y_3)}')
    print(f'NaN en y: {np.isnan(y_3).sum()}')
    print(f'Datos válidos: {_mask_validos.sum()}')
    print()
    X_ALL = X_ALL[_mask_validos]
    X_PREDIC = X_PREDIC[_mask_validos]
    y_3 = y_3[_mask_validos]
    groups_1 = groups_1[_mask_validos]
    gss = GroupKFold(n_splits=3, shuffle=True, random_state=42)
    gss.get_n_splits()
    print(gss)
    return (df_satP,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Time from infall to pericenter, Time of peak mass. Definir claro desde donde se miden estos valores
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El tiempo total en caer?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Normalizar con el tiempo de pericentro? (Si es así, asegurar que todos los satelites pasen lleguen a rperi y no termine su evolucion antes de llegar)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Normalizar final snap, o otros snaps, etc.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Todo esta igual, excepto que ahora aplique crossvalidation para que lo haga automatico, me asegure que los peakmmean y peaksnap solo sean los de antes de caer, pero solo para el modelo PRED. Y encontre una posible nueva variable, finalmass y finalsnap, que es la masa final del satelite y cuando llegó a esa masa. Creo buena idea añadir el cuando llegó a la masa final, pero el valor de la masa creo que es data leakage. De todas maneras, esta bastante igual y sin embargo traté de hacer multivariado, poniendo 75% y 50%mass.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    RECordar: El set de datos para el modelo predictivo no tiene los peakmmean o peaksnap despues de que caigan, para que no utilice un peak mas tardio.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Nueva
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Revisar variable de tiempo en los graficos de contour
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Si disminuyo el test sample el error aumenta, osea, que se le hace mas dificil al sistema encontrar los casos unicos, osea, que no puede generalizar.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With this we know how the forest works and how a single tree is just not enough and not that exact
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ver los datos distribucion de 75%mass
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Aumentar el learning sample no afecta el MAE en predictor, pero si afecta al de todas las variables. Sin embargo, en ambos casos, el sistema aprende y se ajusta demasiado a los datos, es deecir, no puede generalizar; overfitting.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ****IDEA**** Crear un modelo (IMPOSIBLE), que logre predecir o intentar conocer la duracion de cada linea de evolucion. De esa manera podemos plotear todos los sat. (1915), y además conocer el criterio para el cual la simulacion se deshace de los satelites poco masivos.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Crear un modelo que prediga cuando ocurre la massloss y que porcentaje es realmente, ya que los 0.75 son numeros fijos que ponemos nosotros y solo obtenemos el punto mas cercano a este, y este no tiene realmente el 0.75, puede tener 0.78,0.74,etc.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Graficar los efectos de time to peakmmean y como afecta al target, da ruido los que tienen peak mass after de infall?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Optuna libreria de python
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    real v pred
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Modelo RF
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300, step=50),
            'max_depth': trial.suggest_int('max_depth', 4, 15),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_float('max_features', 0.5, 1.0),
            'random_state': 67,
            'n_jobs': -1
        }

    Al inicio utilicé estos valores para optuna, ahora aumenté los rangos drasticamente para ver que sucede, ya que el MAE esta atorado, tambien haré otra optuna usando NMAD.
    """)
    return


@app.cell
def _(
    GroupKFold,
    RandomForestRegressor,
    cross_validate,
    df_sat,
    df_satP,
    learning_curve,
    nmad_scorer,
    np,
    permutation_importance,
    plt,
    var_labels,
):
    todas_vari_2 = ['fml_b4inf', 'mratInf1', 'vperpinf', 'snapinf', 'peakmmean', 'masslostP', 'conc', 'nsats', 'btoa', 'SpinBullock', 'scaleoflastMM', 'rperi', 'snaptkperisnap', 'peaksnap']
    predic_vari_2 = ['fml_b4inf', 'mratInf1', 'vperpinf', 'snapinf', 'peakmmean', 'masslostP', 'peaksnap', 'conc', 'nsats', 'btoa', 'SpinBullock', 'scaleoflastMM']
    _feature = '25%massLost'
    X_ALL_1 = df_sat.loc[:, todas_vari_2].values
    X_PREDIC_1 = df_satP.loc[:, predic_vari_2].values
    y_PREDIC = df_satP[_feature].values
    y_4 = df_sat[_feature].values
    groups_2 = df_sat['treeidhost'].values
    _n_est = 100
    _max_dept = 8
    variri = 'vperpinf'
    _mask_validos = ~np.isnan(y_4)
    mask_validosP = ~np.isnan(y_PREDIC)
    print(f'Datos originales: {len(y_4)}')
    print(f'NaN en y: {np.isnan(y_4).sum()}')
    print(f'Datos válidos: {_mask_validos.sum()}')
    print()
    print(f'Datos originales: {len(y_PREDIC)}')
    print(f'NaN en y: {np.isnan(y_PREDIC).sum()}')
    print(f'Datos válidos: {mask_validosP.sum()}')
    print()
    X_ALL_1 = X_ALL_1[_mask_validos]
    X_PREDIC_1 = X_PREDIC_1[mask_validosP]
    y_PREDIC = y_PREDIC[mask_validosP]
    groupsP = groups_2[mask_validosP]
    y_4 = y_4[_mask_validos]
    groups_2 = groups_2[_mask_validos]
    _modelo_ALL = RandomForestRegressor(n_estimators=_n_est, max_depth=_max_dept, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
    _modelo_PREDIC = RandomForestRegressor(n_estimators=_n_est, max_depth=_max_dept, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
    gss_1 = GroupKFold(n_splits=3, shuffle=True, random_state=42)
    _scoring = {'mae': 'neg_mean_absolute_error', 'nmad': nmad_scorer}
    scoresALL = cross_validate(_modelo_ALL, X_ALL_1, y_4, groups=groups_2, cv=gss_1, scoring=_scoring, return_train_score=True, n_jobs=-1)
    scoresPRED = cross_validate(_modelo_PREDIC, X_PREDIC_1, y_PREDIC, groups=groupsP, cv=gss_1, scoring=_scoring, return_train_score=True, n_jobs=-1)
    _splitter = GroupKFold(n_splits=3, shuffle=True, random_state=42)
    _train_idx_ALL, _test_idx_ALL = next(_splitter.split(X_ALL_1, y_4, groups_2))
    df_sat_valid = df_sat.loc[_mask_validos].reset_index(drop=True)
    _peakmmean_test_ALL = df_sat_valid.iloc[_test_idx_ALL][variri].to_numpy()
    _X_trainALL, X_testALL = (X_ALL_1[_train_idx_ALL], X_ALL_1[_test_idx_ALL])
    _y_trainALL, _y_testALL = (y_4[_train_idx_ALL], y_4[_test_idx_ALL])
    _modelo_ALL.fit(_X_trainALL, _y_trainALL)
    y_predALL = _modelo_ALL.predict(X_testALL)
    resALL = _y_testALL - y_predALL
    _df_satP_valid = df_satP.loc[mask_validosP].reset_index(drop=True)
    _peakmmean_test_PRED = _df_satP_valid.iloc[_test_idx_ALL][variri].to_numpy()
    _X_trainPRED, _X_testPRED = (X_PREDIC_1[_train_idx_ALL], X_PREDIC_1[_test_idx_ALL])
    _y_trainPRED, _y_testPRED = (y_PREDIC[_train_idx_ALL], y_PREDIC[_test_idx_ALL])
    _modelo_PREDIC.fit(_X_trainPRED, _y_trainPRED)
    _y_predPRED = _modelo_PREDIC.predict(_X_testPRED)
    _resPRED = _y_testPRED - _y_predPRED
    _q_low_peakmmean = np.quantile(df_sat[variri], 0.33)
    _q_high_peakmmean = np.quantile(df_sat[variri], 0.67)

    def get_markers_peakmmean(peaksnap_test):
        markers = []
        for v in peaksnap_test:
            if v < _q_low_peakmmean:
                markers.append('s')
            elif v > _q_high_peakmmean:
                markers.append('x')
            else:
                markers.append('o')
        return markers
    _mae_ALL = -scoresALL['test_mae'].mean()
    _mae_PRED = -scoresPRED['test_mae'].mean()
    _fig, _axes = plt.subplots(1, 2, figsize=(16, 6))

    def _plot_pred_vs_real(ax, y_true, y_pred, mae, color, title, text, text_x, ha, edge, backcolor, markers):
        lims = np.array([min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())])
        for mk, label in [('.', f'Medium {variri}'), ('s', f'Low {variri}'), ('x', f'High {variri}')]:
            mask = np.array([m == mk for m in markers])
            if mask.any():
                ax.scatter(y_true[mask], y_pred[mask], color=color, alpha=0.6, s=50, zorder=2, label=label)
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
        ax.text(text_x, 0.76, text, transform=ax.transAxes, fontsize=19, fontweight='bold', color='black', ha=ha, va='bottom', bbox=dict(facecolor='white', edgecolor=edge, alpha=0.9, boxstyle='round,pad=0.5', linewidth=2))

    def _metrics_from_cv(scores):
        return {'mae': (-scores['test_mae'].mean(), scores['test_mae'].std()), 'nmad': (-scores['test_nmad'].mean(), scores['test_nmad'].std())}
    m_ALL = _metrics_from_cv(scoresALL)
    m_PRED = _metrics_from_cv(scoresPRED)

    def metrics_text(m):
        return f"MAE = {m['mae'][0]:.3f} ± {m['mae'][1]:.3f}\nNMAD = {m['nmad'][0]:.3f} ± {m['nmad'][1]:.3f}"
    _mae_ALL, _mae_PRED = (m_ALL['mae'][0], m_PRED['mae'][0])
    _text_ALL, _text_PRED = (metrics_text(m_ALL), metrics_text(m_PRED))
    _plot_pred_vs_real(_axes[0], _y_testALL, y_predALL, _mae_ALL, 'steelblue', 'ALL model', _text_ALL, 0.98, 'right', 'steelblue', '#e6f7ff', get_markers_peakmmean(_peakmmean_test_ALL))
    _plot_pred_vs_real(_axes[1], _y_testPRED, _y_predPRED, _mae_PRED, 'green', 'PRED model', _text_PRED, 0.02, 'left', 'green', '#e6ffe6', get_markers_peakmmean(_peakmmean_test_PRED))
    plt.tight_layout()
    plt.savefig(f'residuals_{_feature}.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    _result_ALL = permutation_importance(_modelo_ALL, X_testALL, _y_testALL, n_repeats=30, random_state=42, n_jobs=-1)
    _result_PREDIC = permutation_importance(_modelo_PREDIC, _X_testPRED, _y_testPRED, n_repeats=30, random_state=42, n_jobs=-1)
    _importancias_ALL = _result_ALL.importances_mean
    _importancias_PREDIC = _result_PREDIC.importances_mean
    _fig, _axes = plt.subplots(1, 2, figsize=(18, max(8, len(todas_vari_2) * 0.35)))
    _orden_ALL = np.argsort(_importancias_ALL)
    _labels_ALL = [var_labels.get(todas_vari_2[i], todas_vari_2[i]) for i in _orden_ALL]
    _colors_ALL = ['darkblue' if _importancias_ALL[i] > _importancias_ALL.mean() else 'lightblue' for i in _orden_ALL]
    _axes[0].barh(range(len(_orden_ALL)), _importancias_ALL[_orden_ALL], xerr=_result_ALL.importances_std[_orden_ALL], color=_colors_ALL, edgecolor='black')
    _axes[0].set_yticks(range(len(_orden_ALL)))
    _axes[0].set_yticklabels(_labels_ALL, fontsize=18)
    _axes[0].set_xlabel('Increase in mae [Gyr]', fontsize=19, fontweight='bold')
    _axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    _axes[0].grid(True, alpha=0.3, axis='x')
    _orden_PREDIC = np.argsort(_importancias_PREDIC)
    _labels_PREDIC = [var_labels.get(predic_vari_2[i], predic_vari_2[i]) for i in _orden_PREDIC]
    _colors_PREDIC = ['darkgreen' if _importancias_PREDIC[i] > _importancias_PREDIC.mean() else 'lightgreen' for i in _orden_PREDIC]
    _axes[1].barh(range(len(_orden_PREDIC)), _importancias_PREDIC[_orden_PREDIC], xerr=_result_PREDIC.importances_std[_orden_PREDIC], color=_colors_PREDIC, edgecolor='black')
    _axes[1].set_yticks(range(len(_orden_PREDIC)))
    _axes[1].set_yticklabels(_labels_PREDIC, fontsize=18)
    _axes[1].set_xlabel('Increase in mae [Gyr]', fontsize=19, fontweight='bold')
    _axes[1].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    _axes[1].grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f'permutation_importance_{_feature}.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    _train_sizes = np.linspace(0.1, 1.0, 10)
    _train_sizes_abs_ALL, _train_scores_ALL, _test_scores_ALL = learning_curve(_modelo_ALL, X_ALL_1, y_4, groups=groups_2, cv=GroupKFold(n_splits=10, shuffle=True, random_state=42), train_sizes=_train_sizes, scoring='neg_mean_absolute_error', n_jobs=-1)
    _train_mae_ALL = -_train_scores_ALL.mean(axis=1)
    _test_mae_ALL = -_test_scores_ALL.mean(axis=1)
    _train_std_ALL = _train_scores_ALL.std(axis=1)
    _test_std_ALL = _test_scores_ALL.std(axis=1)
    _train_sizes_abs_PREDIC, _train_scores_PREDIC, _test_scores_PREDIC = learning_curve(_modelo_PREDIC, X_PREDIC_1, y_PREDIC, groups=groupsP, cv=GroupKFold(n_splits=10, shuffle=True, random_state=42), train_sizes=_train_sizes, scoring='neg_mean_absolute_error', n_jobs=-1)
    _train_mae_PREDIC = -_train_scores_PREDIC.mean(axis=1)
    _test_mae_PREDIC = -_test_scores_PREDIC.mean(axis=1)
    _train_std_PREDIC = _train_scores_PREDIC.std(axis=1)
    _test_std_PREDIC = _test_scores_PREDIC.std(axis=1)
    _fig, _axes = plt.subplots(1, 2, figsize=(16, 6))
    _axes[0].plot(_train_sizes_abs_ALL, _train_mae_ALL, 'o-', color='steelblue', linewidth=2.5, markersize=8, label='Train MAE')
    _axes[0].plot(_train_sizes_abs_ALL, _test_mae_ALL, 'o-', color='tomato', linewidth=2.5, markersize=8, label='Test MAE')
    _axes[0].fill_between(_train_sizes_abs_ALL, _train_mae_ALL - _train_std_ALL, _train_mae_ALL + _train_std_ALL, alpha=0.2, color='steelblue')
    _axes[0].fill_between(_train_sizes_abs_ALL, _test_mae_ALL - _test_std_ALL, _test_mae_ALL + _test_std_ALL, alpha=0.2, color='tomato')
    _axes[0].set_ylim(0.25, 0.8)
    _axes[0].set_ylabel('MAE', fontsize=17)
    _axes[0].set_title('Todas las var.')
    _axes[0].legend(fontsize=15)
    _axes[0].grid(True, alpha=0.3)
    _axes[1].plot(_train_sizes_abs_PREDIC, _train_mae_PREDIC, 'o-', color='steelblue', linewidth=2.5, markersize=8, label='Train MAE')
    _axes[1].plot(_train_sizes_abs_PREDIC, _test_mae_PREDIC, 'o-', color='tomato', linewidth=2.5, markersize=8, label='Test MAE')
    _axes[1].fill_between(_train_sizes_abs_PREDIC, _train_mae_PREDIC - _train_std_PREDIC, _train_mae_PREDIC + _train_std_PREDIC, alpha=0.2, color='steelblue')
    _axes[1].fill_between(_train_sizes_abs_PREDIC, _test_mae_PREDIC - _test_std_PREDIC, _test_mae_PREDIC + _test_std_PREDIC, alpha=0.2, color='tomato')
    _axes[1].set_ylim(0.25, 0.8)
    _axes[1].set_ylabel('MAE', fontsize=17)
    _axes[1].set_title('SOLO PREDICTORAS')
    _axes[1].legend(fontsize=15)
    _axes[1].grid(True, alpha=0.3)
    plt.savefig(f'RF_ln_ALL{_feature}.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    return (variri,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mejor optimizao MAE
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Recordar: AL principio utilizamos 'fml_b4inf','mratInf1','vperpinf','conc','SpinBullock','snapinf','scaleoflastMM',
                   'nsats','peakmmean','btoa','masslostP','peaksnap' + (No predictivo:) snaptkperisnap y 'rperi'.

    Ya que las variables de clusters no ayudan en nada y de hecho aumentan el error del RF, sacamos esas variables: conc, scaleoflastMM, btoa y nsats, SpinBullock.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sacar las variables de cluster mejoró el modelo, y poner massinf no le afectó y sacar mclinf ayudó.
    """)
    return


@app.cell
def _():
    if 'p' in 'q_PePe':
        print('yes')
    return


@app.cell
def _(
    GroupKFold,
    RandomForestRegressor,
    cross_validate,
    df_sat,
    df_satP,
    learning_curve,
    nmad_scorer,
    np,
    plt,
    var_labels,
    variri,
):
    todas_vari_3 = ['mratInf1', 'snapinf', 'peakmmean', 'masslostP', 'SpinBullock', 'scaleoflastMM', 'rperi', 'snaptkperisnap', 'peaksnap']
    predic_vari_3 = ['fml_b4inf', 'vperpinf', 'snapinf', 'peakmmean', 'masslostP', 'peaksnap', 'scaleoflastMM']
    _feature = '25%massLost'
    X_ALL_2 = df_sat.loc[:, todas_vari_3].values
    X_PREDIC_2 = df_satP.loc[:, predic_vari_3].values
    y_PREDIC_1 = df_satP[_feature].values
    y_5 = df_sat[_feature].values
    groups_3 = df_sat['treeidhost'].values
    _n_est = 100
    _max_dept = 8
    variri_pred = 'vperpinf'
    variri_all = 'rperi'
    _mask_validos = ~np.isnan(y_5)
    mask_validosP_1 = ~np.isnan(y_PREDIC_1)
    print(f'Datos originales: {len(y_5)}')
    print(f'NaN en y: {np.isnan(y_5).sum()}')
    print(f'Datos válidos: {_mask_validos.sum()}')
    print()
    print(f'Datos originales: {len(y_PREDIC_1)}')
    print(f'NaN en y: {np.isnan(y_PREDIC_1).sum()}')
    print(f'Datos válidos: {mask_validosP_1.sum()}')
    print()
    X_ALL_2 = X_ALL_2[_mask_validos]
    X_PREDIC_2 = X_PREDIC_2[mask_validosP_1]
    y_PREDIC_1 = y_PREDIC_1[mask_validosP_1]
    groupsP_1 = groups_3[mask_validosP_1]
    y_5 = y_5[_mask_validos]
    groups_3 = groups_3[_mask_validos]
    _modelo_ALL = RandomForestRegressor(n_estimators=_n_est, max_depth=_max_dept, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
    _modelo_PREDIC = RandomForestRegressor(n_estimators=_n_est, max_depth=_max_dept, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
    gss_2 = GroupKFold(n_splits=3, shuffle=True, random_state=42)
    _scoring = {'mae': 'neg_mean_absolute_error', 'nmad': nmad_scorer}
    scoresALL_1 = cross_validate(_modelo_ALL, X_ALL_2, y_5, groups=groups_3, cv=gss_2, scoring=_scoring, return_train_score=True, n_jobs=-1)
    scoresPRED_1 = cross_validate(_modelo_PREDIC, X_PREDIC_2, y_PREDIC_1, groups=groupsP_1, cv=gss_2, scoring=_scoring, return_train_score=True, n_jobs=-1)
    _splitter = GroupKFold(n_splits=3, shuffle=True, random_state=42)
    _train_idx_ALL, _test_idx_ALL = next(_splitter.split(X_ALL_2, y_5, groups_3))
    df_sat_valid_1 = df_sat.loc[_mask_validos].reset_index(drop=True)
    _peakmmean_test_ALL = df_sat_valid_1.iloc[_test_idx_ALL][variri_all].to_numpy()
    _X_trainALL, X_testALL_1 = (X_ALL_2[_train_idx_ALL], X_ALL_2[_test_idx_ALL])
    _y_trainALL, _y_testALL = (y_5[_train_idx_ALL], y_5[_test_idx_ALL])
    _modelo_ALL.fit(_X_trainALL, _y_trainALL)
    y_predALL_1 = _modelo_ALL.predict(X_testALL_1)
    resALL_1 = _y_testALL - y_predALL_1
    _df_satP_valid = df_satP.loc[mask_validosP_1].reset_index(drop=True)
    _peakmmean_test_PRED = _df_satP_valid.iloc[_test_idx_ALL][variri_pred].to_numpy()
    _X_trainPRED, _X_testPRED = (X_PREDIC_2[_train_idx_ALL], X_PREDIC_2[_test_idx_ALL])
    _y_trainPRED, _y_testPRED = (y_PREDIC_1[_train_idx_ALL], y_PREDIC_1[_test_idx_ALL])
    _modelo_PREDIC.fit(_X_trainPRED, _y_trainPRED)
    _y_predPRED = _modelo_PREDIC.predict(_X_testPRED)
    _resPRED = _y_testPRED - _y_predPRED
    _q_low_peakmmean = np.quantile(df_sat[variri_all], 0.33)
    _q_high_peakmmean = np.quantile(df_sat[variri_all], 0.67)
    _q_low_peakmmeanP = np.quantile(df_sat[variri_pred], 0.33)
    _q_high_peakmmeanP = np.quantile(df_sat[variri_pred], 0.67)

    def get_markers_peakmmean_1(values, pred=False):
        """Asigna marcadores según los terciles de la variable ALL o PRED."""
        if pred:
            q_low, q_high = (_q_low_peakmmeanP, _q_high_peakmmeanP)
        else:
            q_low, q_high = (_q_low_peakmmean, _q_high_peakmmean)
        return ['s' if v < q_low else 'x' if v > q_high else 'o' for v in values]
    _mae_ALL = -scoresALL_1['test_mae'].mean()
    _mae_PRED = -scoresPRED_1['test_mae'].mean()
    _fig, _axes = plt.subplots(1, 2, figsize=(16, 6))

    def _plot_pred_vs_real(ax, y_true, y_pred, mae, color, title, text, text_x, ha, edge, backcolor, markers):
        lims = np.array([min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())])
        for mk, label in [('.', f'Medium {variri}'), ('s', f'Low {variri}'), ('x', f'High {variri}')]:
            mask = np.array([m == mk for m in markers])
            if mask.any():
                ax.scatter(y_true[mask], y_pred[mask], color=color, alpha=0.6, s=50, zorder=2, label=label)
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
        ax.text(text_x, 0.76, text, transform=ax.transAxes, fontsize=19, fontweight='bold', color='black', ha=ha, va='bottom', bbox=dict(facecolor='white', edgecolor=edge, alpha=0.9, boxstyle='round,pad=0.5', linewidth=2))

    def _metrics_from_cv(scores):
        return {'mae': (-scores['test_mae'].mean(), scores['test_mae'].std()), 'nmad': (-scores['test_nmad'].mean(), scores['test_nmad'].std())}
    m_ALL_1 = _metrics_from_cv(scoresALL_1)
    m_PRED_1 = _metrics_from_cv(scoresPRED_1)

    def metrics_text_1(m):
        return f"MAE = {m['mae'][0]:.3f} ± {m['mae'][1]:.3f}\nNMAD = {m['nmad'][0]:.3f} ± {m['nmad'][1]:.3f}"
    _mae_ALL, _mae_PRED = (m_ALL_1['mae'][0], m_PRED_1['mae'][0])
    _text_ALL, _text_PRED = (metrics_text_1(m_ALL_1), metrics_text_1(m_PRED_1))
    _plot_pred_vs_real(_axes[0], _y_testALL, y_predALL_1, _mae_ALL, 'steelblue', 'Modelo ALL', _text_ALL, 0.98, 'right', 'steelblue', '#e6f7ff', get_markers_peakmmean_1(_peakmmean_test_ALL))
    _plot_pred_vs_real(_axes[1], _y_testPRED, _y_predPRED, _mae_PRED, 'green', 'Modelo PRED', _text_PRED, 0.02, 'left', 'green', '#e6ffe6', get_markers_peakmmean_1(_peakmmean_test_PRED, True))
    plt.suptitle(f'Reduced variables', fontsize=22, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'residuals_{_feature}.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    _fig, _axes = plt.subplots(1, 2, figsize=(18, max(8, len(todas_vari_3) * 0.35)))
    _importancias_ALL = _modelo_ALL.feature_importances_
    _orden_ALL = np.argsort(_importancias_ALL)
    _labels_ALL = [var_labels.get(todas_vari_3[i], todas_vari_3[i]) for i in _orden_ALL]
    _colors_ALL = ['darkblue' if _importancias_ALL[i] > _importancias_ALL.mean() else 'lightblue' for i in _orden_ALL]
    _axes[0].barh(range(len(_orden_ALL)), _importancias_ALL[_orden_ALL], color=_colors_ALL, edgecolor='black')
    _axes[0].set_yticks(range(len(_orden_ALL)))
    _axes[0].set_yticklabels(_labels_ALL, fontsize=10)
    _axes[0].set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    _axes[0].set_title(f'Random Forest — ALL ({len(todas_vari_3)} variables)', fontsize=13, fontweight='bold')
    _axes[0].grid(True, alpha=0.3, axis='x')
    _importancias_PREDIC = _modelo_PREDIC.feature_importances_
    _orden_PREDIC = np.argsort(_importancias_PREDIC)
    _labels_PREDIC = [var_labels.get(predic_vari_3[i], predic_vari_3[i]) for i in _orden_PREDIC]
    _colors_PREDIC = ['darkgreen' if _importancias_PREDIC[i] > _importancias_PREDIC.mean() else 'lightgreen' for i in _orden_PREDIC]
    _axes[1].barh(range(len(_orden_PREDIC)), _importancias_PREDIC[_orden_PREDIC], color=_colors_PREDIC, edgecolor='black')
    _axes[1].set_yticks(range(len(_orden_PREDIC)))
    _axes[1].set_yticklabels(_labels_PREDIC, fontsize=10)
    _axes[1].set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    _axes[1].set_title(f'Random Forest — PREDIC ({len(predic_vari_3)} variables)', fontsize=13, fontweight='bold')
    _axes[1].grid(True, alpha=0.3, axis='x')
    plt.suptitle(f'Feature Importance — Target: {_feature}', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'feature_importance_{_feature}.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    _train_sizes = np.linspace(0.1, 1.0, 10)
    _train_sizes_abs_ALL, _train_scores_ALL, _test_scores_ALL = learning_curve(_modelo_ALL, X_ALL_2, y_5, groups=groups_3, cv=GroupKFold(n_splits=10, shuffle=True, random_state=42), train_sizes=_train_sizes, scoring='neg_mean_absolute_error', n_jobs=-1)
    _train_mae_ALL = -_train_scores_ALL.mean(axis=1)
    _test_mae_ALL = -_test_scores_ALL.mean(axis=1)
    _train_std_ALL = _train_scores_ALL.std(axis=1)
    _test_std_ALL = _test_scores_ALL.std(axis=1)
    _train_sizes_abs_PREDIC, _train_scores_PREDIC, _test_scores_PREDIC = learning_curve(_modelo_PREDIC, X_PREDIC_2, y_PREDIC_1, groups=groupsP_1, cv=GroupKFold(n_splits=10, shuffle=True, random_state=42), train_sizes=_train_sizes, scoring='neg_mean_absolute_error', n_jobs=-1)
    _train_mae_PREDIC = -_train_scores_PREDIC.mean(axis=1)
    _test_mae_PREDIC = -_test_scores_PREDIC.mean(axis=1)
    _train_std_PREDIC = _train_scores_PREDIC.std(axis=1)
    _test_std_PREDIC = _test_scores_PREDIC.std(axis=1)
    _fig, _axes = plt.subplots(1, 2, figsize=(16, 6))
    _axes[0].plot(_train_sizes_abs_ALL, _train_mae_ALL, 'o-', color='steelblue', linewidth=2.5, markersize=8, label='Train MAE')
    _axes[0].plot(_train_sizes_abs_ALL, _test_mae_ALL, 'o-', color='tomato', linewidth=2.5, markersize=8, label='Test MAE')
    _axes[0].fill_between(_train_sizes_abs_ALL, _train_mae_ALL - _train_std_ALL, _train_mae_ALL + _train_std_ALL, alpha=0.2, color='steelblue')
    _axes[0].fill_between(_train_sizes_abs_ALL, _test_mae_ALL - _test_std_ALL, _test_mae_ALL + _test_std_ALL, alpha=0.2, color='tomato')
    _axes[0].set_ylim(0.25, 0.8)
    _axes[0].set_ylabel('MAE', fontsize=17)
    _axes[0].set_title('Todas las var.')
    _axes[0].legend(fontsize=15)
    _axes[0].grid(True, alpha=0.3)
    _axes[1].plot(_train_sizes_abs_PREDIC, _train_mae_PREDIC, 'o-', color='steelblue', linewidth=2.5, markersize=8, label='Train MAE')
    _axes[1].plot(_train_sizes_abs_PREDIC, _test_mae_PREDIC, 'o-', color='tomato', linewidth=2.5, markersize=8, label='Test MAE')
    _axes[1].fill_between(_train_sizes_abs_PREDIC, _train_mae_PREDIC - _train_std_PREDIC, _train_mae_PREDIC + _train_std_PREDIC, alpha=0.2, color='steelblue')
    _axes[1].fill_between(_train_sizes_abs_PREDIC, _test_mae_PREDIC - _test_std_PREDIC, _test_mae_PREDIC + _test_std_PREDIC, alpha=0.2, color='tomato')
    _axes[1].set_ylim(0.25, 0.8)
    _axes[1].set_ylabel('MAE', fontsize=17)
    _axes[1].set_title('SOLO PREDICTORAS')
    _axes[1].legend(fontsize=15)
    _axes[1].grid(True, alpha=0.3)
    plt.savefig(f'RF_ln_ALL{_feature}.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    return (
        X_ALL_2,
        X_PREDIC_2,
        df_sat_valid_1,
        get_markers_peakmmean_1,
        groupsP_1,
        groups_3,
        mask_validosP_1,
        predic_vari_3,
        todas_vari_3,
        variri_all,
        variri_pred,
        y_5,
        y_PREDIC_1,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    En ambos modelos no importan demasiado los sgtes:

    - Sat. count
    - Cluster flattening (b/a)
    - Conc
    - Scale of last MM
    - Mass lost between peak and infall
    - Bullock spin

    Los que si importan:

    - Rperi (Solo modelo ALL)
    - Vperp
    - Peak mass
    - masslostP (Mass lost b4 infall since peak)
    - snapinf
    - peaksnap
    - snapperi-snapinf
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Sin parametrizar:
    Modelo ALL:                 Modelo PRED:
    R²=     0.137 +- 0.045      0.149 +- 0.011
    MAE=    0.566               0.568
    NMAD=   0.587               0.604

    ### Con optimizacion OPTUNA:
    Modelo ALL:                 Modelo PRED:
    R²=     0.137 +- 0.045      0.149 +- 0.011
    MAE=    0.566               0.568
    NMAD=   0.259               0.259
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### OPtimizao
    """)
    return


@app.cell
def _(
    GroupKFold,
    RandomForestRegressor,
    X_PREDIC_2,
    cross_validate,
    groupsP_1,
    nmad_scorer,
    np,
    optuna,
    y_PREDIC_1,
):
    if False:

        def _objective(trial):
            params = {'n_estimators': trial.suggest_int('n_estimators', 100, 1000), 'max_depth': trial.suggest_int('max_depth', 10, 50), 'min_samples_split': trial.suggest_int('min_samples_split', 2, 32), 'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15), 'max_features': trial.suggest_float('max_features', 0.3, 1), 'random_state': 42, 'n_jobs': 1}
            model = RandomForestRegressor(**params)
            gss = GroupKFold(n_splits=3, shuffle=True, random_state=42)
            scoring_dict = {'mae': 'neg_mean_absolute_error', 'nmad': nmad_scorer}
            scores = cross_validate(model, X_PREDIC_2, y_PREDIC_1, groups=groupsP_1, cv=gss, scoring=scoring_dict, n_jobs=1)
            mean_mae = np.mean(scores['test_mae'])
            mean_nmad = np.mean(scores['test_nmad'])
            print(f'  MAE: {mean_mae:.4f} | nMAD: {mean_nmad:.4f}')
            return (mean_mae, mean_nmad)
        study_PRED = optuna.create_study(directions=['maximize', 'maximize'])
        study_PRED.optimize(_objective, n_trials=2000, n_jobs=-1)
        for _idx, _trial in enumerate(study_PRED.best_trials):
            _mae_val, _nmad_val = _trial.values
            print(f'\n[Modelo Opción {_idx + 1}]:')
            print(f'  MAE:  {-_mae_val:.4f}')
            print(f'  NMAD: {-_nmad_val:.4f}')
            print(f"  Parámetros clave: max_depth={_trial.params['max_depth']}, min_samples_leaf={_trial.params['min_samples_leaf']}")
        optuna.visualization.plot_pareto_front(study_PRED, target_names=['MAE', 'NMAD'])
        optuna.visualization.plot_param_importances(study_PRED, target=lambda t: -t.values[0], target_name='MAE')
    return (study_PRED,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![](attachment:image.pdf)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![](attachment:image.pdf)
    """)
    return


@app.cell
def _(
    GroupKFold,
    RandomForestRegressor,
    X_ALL_2,
    cross_validate,
    groups_3,
    nmad_scorer,
    np,
    optuna,
    y_5,
):
    if False:

        def _objective(trial):
            params = {'n_estimators': trial.suggest_int('n_estimators', 100, 1000), 'max_depth': trial.suggest_int('max_depth', 10, 50), 'min_samples_split': trial.suggest_int('min_samples_split', 2, 32), 'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15), 'max_features': trial.suggest_float('max_features', 0.3, 1), 'random_state': 42, 'n_jobs': 1}
            model = RandomForestRegressor(**params)
            gss = GroupKFold(n_splits=3, shuffle=True, random_state=42)
            scoring_dict = {'mae': 'neg_mean_absolute_error', 'nmad': nmad_scorer}
            scores = cross_validate(model, X_ALL_2, y_5, groups=groups_3, cv=gss, scoring=scoring_dict, n_jobs=1)
            mean_mae = np.mean(scores['test_mae'])
            mean_nmad = np.mean(scores['test_nmad'])
            return (mean_mae, mean_nmad)
        study_ALL = optuna.create_study(directions=['maximize', 'maximize'])
        study_ALL.optimize(_objective, n_trials=2000, n_jobs=-1)
        for _idx, _trial in enumerate(study_ALL.best_trials):
            _mae_val, _nmad_val = _trial.values
            print(f'\n[Modelo Opción {_idx + 1}]:')
            print(f'  MAE:  {-_mae_val:.4f}')
            print(f'  NMAD: {-_nmad_val:.4f}')
            print(f"  Parámetros clave: max_depth={_trial.params['max_depth']}, min_samples_leaf={_trial.params['min_samples_leaf']}")
        optuna.visualization.plot_pareto_front(study_ALL, target_names=['MAE', 'NMAD'])
        optuna.visualization.plot_param_importances(study_ALL, target=lambda t: -t.values[0], target_name='MAE')
    return (study_ALL,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![](attachment:image.pdf)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![](attachment:image.pdf)
    """)
    return


@app.cell
def _(
    GroupKFold,
    RandomForestRegressor,
    X_ALL_2,
    X_PREDIC_2,
    groups_3,
    joblib,
    study_ALL,
    study_PRED,
    y_5,
):
    if False:
        _splitter = GroupKFold(n_splits=3, shuffle=True, random_state=42)
        train_idx_PRED, test_idx_PRED = next(_splitter.split(X_PREDIC_2, y_5, groups_3))
        _X_trainPRED, _X_testPRED = (X_PREDIC_2[train_idx_PRED], X_PREDIC_2[test_idx_PRED])
        _y_trainPRED, _y_testPRED = (y_5[train_idx_PRED], y_5[test_idx_PRED])
        pareto_trials = study_PRED.best_trials
        best = min(pareto_trials, key=lambda t: -t.values[0])
        print(f'MAE: {-best.values[0]:.4f}, NMAD: {best.values[1]:.4f}')
        print(best.params)
        mejores_params = best.params
        mejores_params['n_jobs'] = -1
        modelo_final_PREDIC = RandomForestRegressor(**mejores_params, random_state=42)
        print('=== Best parameters ===')
        for k, v in mejores_params.items():
            print(f'{k}: {v}')
        _train_idx_ALL, _test_idx_ALL = next(_splitter.split(X_ALL_2, y_5, groups_3))
        _X_trainALL, X_testALL_2 = (X_ALL_2[_train_idx_ALL], X_ALL_2[_test_idx_ALL])
        _y_trainALL, _y_testALL = (y_5[_train_idx_ALL], y_5[_test_idx_ALL])
        pareto_trials = study_ALL.best_trials
        best = min(pareto_trials, key=lambda t: -t.values[0])
        print(f'MAE: {-best.values[0]:.4f}, NMAD: {best.values[1]:.4f}')
        print(best.params)
        mejores_params = best.params
        mejores_params['n_jobs'] = -1
        modelo_final_ALL = RandomForestRegressor(**mejores_params, random_state=42)
        print('=== Best parameters ===')
        for k, v in mejores_params.items():
            print(f'{k}: {v}')
        joblib.dump(modelo_final_ALL, 'modelo_final_ALL.joblib')
        joblib.dump(modelo_final_PREDIC, 'modelo_final_PREDIC.joblib')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Carga modelos antiguos
    """)
    return


@app.cell
def _(joblib):
    # para cargar:
    modelo_final_ALL_1 = joblib.load('modelo_final_ALL.joblib')
    modelo_final_PREDIC_1 = joblib.load('modelo_final_PREDIC.joblib')
    return modelo_final_ALL_1, modelo_final_PREDIC_1


@app.cell
def _(
    GroupKFold,
    X_ALL_2,
    X_PREDIC_2,
    cross_validate,
    df_sat,
    df_satP,
    df_sat_valid_1,
    get_markers_peakmmean_1,
    groupsP_1,
    groups_3,
    learning_curve,
    mask_validosP_1,
    modelo_final_ALL_1,
    modelo_final_PREDIC_1,
    nmad_scorer,
    np,
    permutation_importance,
    plt,
    predic_vari_3,
    todas_vari_3,
    var_labels,
    variri_all,
    variri_pred,
    y_5,
    y_PREDIC_1,
):
    _feature = '25%massLost'
    gss_3 = GroupKFold(n_splits=3, shuffle=True, random_state=42)
    _scoring = {'mae': 'neg_mean_absolute_error', 'nmad': nmad_scorer}
    scoresALL_2 = cross_validate(modelo_final_ALL_1, X_ALL_2, y_5, groups=groups_3, cv=gss_3, scoring=_scoring, return_train_score=True, n_jobs=-1)
    scoresPRED_2 = cross_validate(modelo_final_PREDIC_1, X_PREDIC_2, y_PREDIC_1, groups=groupsP_1, cv=gss_3, scoring=_scoring, return_train_score=True, n_jobs=-1)
    _train_idx_ALL, _test_idx_ALL = next(gss_3.split(X_ALL_2, y_5, groups_3))
    _q_low_peakmmean = np.quantile(df_sat[variri_all], 0.33)
    _q_high_peakmmean = np.quantile(df_sat[variri_all], 0.67)
    _q_low_peakmmeanP = np.quantile(df_sat[variri_pred], 0.33)
    _q_high_peakmmeanP = np.quantile(df_sat[variri_pred], 0.67)
    _X_trainALL, X_testALL_3 = (X_ALL_2[_train_idx_ALL], X_ALL_2[_test_idx_ALL])
    _y_trainALL, _y_testALL = (y_5[_train_idx_ALL], y_5[_test_idx_ALL])
    modelo_final_ALL_1.fit(_X_trainALL, _y_trainALL)
    _peakmmean_test_ALL = df_sat_valid_1.iloc[_test_idx_ALL][variri_all].to_numpy()
    y_predALL_2 = modelo_final_ALL_1.predict(X_testALL_3)
    resALL_2 = _y_testALL - y_predALL_2
    train_idx_PREDIC, test_idx_PREDIC = next(gss_3.split(X_PREDIC_2, y_PREDIC_1, groups_3))
    _X_trainPRED, _X_testPRED = (X_PREDIC_2[_train_idx_ALL], X_PREDIC_2[_test_idx_ALL])
    _y_trainPRED, _y_testPRED = (y_PREDIC_1[_train_idx_ALL], y_PREDIC_1[_test_idx_ALL])
    _df_satP_valid = df_satP.loc[mask_validosP_1].reset_index(drop=True)
    _peakmmean_test_PRED = _df_satP_valid.iloc[test_idx_PREDIC][variri_pred].to_numpy()
    modelo_final_PREDIC_1.fit(_X_trainPRED, _y_trainPRED)
    _y_predPRED = modelo_final_PREDIC_1.predict(_X_testPRED)
    _resPRED = _y_testPRED - _y_predPRED

    def _metrics_from_cv(scores):
        return {'mae': (-scores['test_mae'].mean(), scores['test_mae'].std()), 'nmad': (-scores['test_nmad'].mean(), scores['test_nmad'].std())}
    m_ALL_2 = _metrics_from_cv(scoresALL_2)
    m_PRED_2 = _metrics_from_cv(scoresPRED_2)

    def metrics_text_2(m):
        return f"MAE = {m['mae'][0]:.3f} ± {m['mae'][1]:.3f}\nNMAD = {m['nmad'][0]:.3f} ± {m['nmad'][1]:.3f}"
    _mae_ALL, _mae_PRED = (m_ALL_2['mae'][0], m_PRED_2['mae'][0])
    _text_ALL, _text_PRED = (metrics_text_2(m_ALL_2), metrics_text_2(m_PRED_2))
    _fig, _axes = plt.subplots(1, 2, figsize=(16, 6))

    def _plot_pred_vs_real(ax, y_true, y_pred, mae, color, title, text, text_x, ha, edge, backcolor, markers):
        lims = np.array([min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())])
        if color == 'green':
            for mk, label in [('.', f'Medium {variri_pred}'), ('s', f'Low {variri_pred}'), ('x', f'High {variri_pred}')]:
                mask = np.array([m == mk for m in markers])
                if mask.any():
                    ax.scatter(y_true[mask], y_pred[mask], marker=mk, color=color, alpha=0.6, s=50, zorder=2, label=label)
        else:
            for mk, label in [('.', f'Medium {variri_all}'), ('s', f'Low {variri_all}'), ('x', f'High {variri_all}')]:
                mask = np.array([m == mk for m in markers])
                if mask.any():
                    ax.scatter(y_true[mask], y_pred[mask], marker=mk, color=color, alpha=0.6, s=50, zorder=2, label=label)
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
        ax.text(text_x, 0.76, text, transform=ax.transAxes, fontsize=19, fontweight='bold', color='black', ha=ha, va='bottom', bbox=dict(facecolor='white', edgecolor=edge, alpha=0.9, boxstyle='round,pad=0.5', linewidth=2))
    _plot_pred_vs_real(_axes[0], _y_testALL, y_predALL_2, _mae_ALL, 'steelblue', 'ALL model', _text_ALL, 0.98, 'right', 'steelblue', '#e6f7ff', get_markers_peakmmean_1(_peakmmean_test_ALL))
    _plot_pred_vs_real(_axes[1], _y_testPRED, _y_predPRED, _mae_PRED, 'green', 'PRED model', _text_PRED, 0.02, 'left', 'green', '#e6ffe6', get_markers_peakmmean_1(_peakmmean_test_PRED, True))
    plt.suptitle(f'Reduced variables and Optimized hyperparameters', fontsize=22, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'residuals_{_feature}_optimized.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    _result_ALL = permutation_importance(modelo_final_ALL_1, X_testALL_3, _y_testALL, n_repeats=30, random_state=42, n_jobs=-1)
    _result_PREDIC = permutation_importance(modelo_final_PREDIC_1, _X_testPRED, _y_testPRED, n_repeats=30, random_state=42, n_jobs=-1)
    _importancias_ALL = _result_ALL.importances_mean
    _importancias_PREDIC = _result_PREDIC.importances_mean
    _fig, _axes = plt.subplots(1, 2, figsize=(18, max(8, len(todas_vari_3) * 0.35)))
    _orden_ALL = np.argsort(_importancias_ALL)
    _labels_ALL = [var_labels.get(todas_vari_3[i], todas_vari_3[i]) for i in _orden_ALL]
    _colors_ALL = ['darkblue' if _importancias_ALL[i] > _importancias_ALL.mean() else 'lightblue' for i in _orden_ALL]
    _axes[0].barh(range(len(_orden_ALL)), _importancias_ALL[_orden_ALL], xerr=_result_ALL.importances_std[_orden_ALL], color=_colors_ALL, edgecolor='black')
    _axes[0].set_yticks(range(len(_orden_ALL)))
    _axes[0].set_yticklabels(_labels_ALL, fontsize=10)
    _axes[0].set_xlabel('Permutation Importance (Δ Score)', fontsize=12, fontweight='bold')
    _axes[0].set_title(f'Permutation Importance — ALL ({len(todas_vari_3)} variables)', fontsize=13, fontweight='bold')
    _axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    _axes[0].grid(True, alpha=0.3, axis='x')
    _orden_PREDIC = np.argsort(_importancias_PREDIC)
    _labels_PREDIC = [var_labels.get(predic_vari_3[i], predic_vari_3[i]) for i in _orden_PREDIC]
    _colors_PREDIC = ['darkgreen' if _importancias_PREDIC[i] > _importancias_PREDIC.mean() else 'lightgreen' for i in _orden_PREDIC]
    _axes[1].barh(range(len(_orden_PREDIC)), _importancias_PREDIC[_orden_PREDIC], xerr=_result_PREDIC.importances_std[_orden_PREDIC], color=_colors_PREDIC, edgecolor='black')
    _axes[1].set_yticks(range(len(_orden_PREDIC)))
    _axes[1].set_yticklabels(_labels_PREDIC, fontsize=10)
    _axes[1].set_xlabel('Permutation Importance (Δ Score)', fontsize=12, fontweight='bold')
    _axes[1].set_title(f'Permutation Importance — PREDIC ({len(predic_vari_3)} variables)', fontsize=13, fontweight='bold')
    _axes[1].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    _axes[1].grid(True, alpha=0.3, axis='x')
    plt.suptitle(f'Permutation Importance — Target: {_feature}, Optimized hyperparameters', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'permutation_importance_{_feature}_optimized.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    _train_sizes = np.linspace(0.1, 1.0, 10)
    cv_lc = GroupKFold(n_splits=10, shuffle=True, random_state=42)

    def lc(model, X, scoring, sign):
        sizes, tr, te = learning_curve(model, X, y_5, groups=groups_3, cv=cv_lc, train_sizes=_train_sizes, scoring=scoring, n_jobs=-1)
        return (sizes, sign * tr, sign * te)
    metric_cfg = [('MAE', 'neg_mean_absolute_error', -1, 'mae'), ('NMAD', nmad_scorer, -1, 'nmad')]
    _fig, _axes = plt.subplots(2, 2, figsize=(16, 10), sharex='col')
    for _row, (_name, _scoring, sign, _key) in enumerate(metric_cfg):
        for _col, (_model, _X, _m, title) in enumerate([(modelo_final_ALL_1, X_ALL_2, m_ALL_2, 'All variables.'), (modelo_final_PREDIC_1, X_PREDIC_2, m_PRED_2, 'Predictive only')]):
            _ax = _axes[_row, _col]
            sizes, tr, te = lc(_model, _X, _scoring, sign)
            tr_m, te_m = (tr.mean(axis=1), te.mean(axis=1))
            tr_s, te_s = (tr.std(axis=1), te.std(axis=1))
            _ax.plot(sizes, tr_m, 'o-', color='steelblue', linewidth=2.5, markersize=8, label=f'Train {_name}')
            _ax.plot(sizes, te_m, 'o-', color='tomato', linewidth=2.5, markersize=8, label=f'Test {_name}')
            _ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, alpha=0.2, color='steelblue')
            _ax.fill_between(sizes, te_m - te_s, te_m + te_s, alpha=0.2, color='tomato')
            _ax.set_ylabel(_name, fontsize=17)
            if _row == 0:
                _ax.set_title(title, fontsize=16, fontweight='bold')
                _ax.set_ylim(0.25, 0.8)
            if _row == 1:
                _ax.set_ylim(0.4, 0.77)
            if _row == 2:
                _ax.set_xlabel('Número de muestras de entrenamiento', fontsize=14)
            _ax.legend(fontsize=11, loc='best')
            _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'RF_ln_ALL{_feature}_optimized.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    return (
        X_testALL_3,
        gss_3,
        m_ALL_2,
        m_PRED_2,
        metrics_text_2,
        resALL_2,
        scoresALL_2,
        scoresPRED_2,
        y_predALL_2,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Luego de eliminar las cluster variables, el modelo optimizado ALL no utiliza PEAK MASS (peakmmean) y mass ratio at inf. Mientras que el PRED no utiliza mratinf ni fml_b4inf.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Escoger uno de los modelos
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    SO, hay un tope de aprendizaje al optimizar los hyperparametros. A más datos de entrenamiento NO MEJORAN ambos errores, MAE y NMAD. Además, tenemos que en ambos se ve el high bias, ya que el test y train errors ambos bajan juntos a medida que aumenta el training set. Esto significa que el grupo de prueba se parece bastante al de train.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Limitations on RF
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Replacing with permutation importance
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Tenemos que las variables dentro de las ramas más profundas menos usadas son las de CLUSTER, es decir, btoa, conc, nsats, SpinB, solMM, etc. Además, en las ramas padres, (los nodos más arriba del RF), tenemos como protagonista RPERI, VPERPINF y SNAPINF. Sin embargo las que más usa el RF son RPERI y snapinf, repitiendolo a lo largo de las ramas y nodos profundos.

    Esto me lleva a pensar que luego de exhaustivamente profundizar utilizando estas 3 variables, que son las que más aparecen. Utilizando el 33.53% del total de las ramas del RF. (3386 ramas de 10153).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Residuo y barra error
    """)
    return


@app.cell
def _(
    X_ALL_2,
    X_PREDIC_2,
    clone,
    df_sat,
    gss_3,
    mask_valid_1,
    modelo_final_ALL_1,
    modelo_final_PREDIC_1,
    np,
    pd,
    plt,
    scoresALL_2,
    scoresPRED_2,
    y_5,
):
    groups_4 = df_sat[mask_valid_1]['treeidhost'].values

    def oof_por_fold(modelo, X, y, groups, cv):
        """Entrena un modelo por fold y devuelve predicciones solo para su test."""
        filas = []
        for i, (tr, te) in enumerate(cv.split(X, y, groups)):
            m = clone(modelo)
            m.fit(X[tr], y[tr])
            filas.append(pd.DataFrame({'idx': te, 'fold': i + 1, 'y': y[te], 'pred': m.predict(X[te]), 'host': groups[te]}))
        out = pd.concat(filas, ignore_index=True)
        out['res'] = out['y'] - out['pred']
        out['abs'] = out['res'].abs()
        return out
    oof_ALL = oof_por_fold(modelo_final_ALL_1, X_ALL_2, y_5, groups_4, gss_3)
    oof_PRED = oof_por_fold(modelo_final_PREDIC_1, X_PREDIC_2, y_5, groups_4, gss_3)
    mae_cv_ALL = -scoresALL_2['test_mae'].mean()
    mae_cv_PRED = -scoresPRED_2['test_mae'].mean()
    print(f"MAE ALL  por folds: {oof_ALL['abs'].mean():.4f}  (cross_validate: {mae_cv_ALL:.4f})")
    print(f"MAE PRED por folds: {oof_PRED['abs'].mean():.4f}  (cross_validate: {mae_cv_PRED:.4f})")
    mae_por_fold = oof_ALL.groupby('fold')['abs'].mean()
    print(mae_por_fold)
    print(f'Mean de MAE por fold: {mae_por_fold.mean():.4f}  (cross_validate: {mae_cv_ALL:.4f})')
    mae_por_fold = oof_PRED.groupby('fold')['abs'].mean()
    print(mae_por_fold)
    print(f'Mean de MAE por fold: {mae_por_fold.mean():.4f}  (cross_validate: {mae_cv_PRED:.4f})')

    def _nmad(r):
        return 1.4826 * np.median(np.abs(r - np.median(r)))

    def resumen_hosts(oof):
        g = oof.groupby('host')
        return pd.DataFrame({'n': g.size(), 'MAE': g['abs'].mean(), 'NMAD': g['res'].apply(_nmad), 'bias': g['res'].mean(), 'fold': g['fold'].first()}).sort_values('fold', ascending=False)
    res_ALL = resumen_hosts(oof_ALL)
    res_PRED = resumen_hosts(oof_PRED)

    def graficos_por_host(res, titulo):
        host_fold = oof_ALL.groupby('host')['fold'].first().reindex(res.index) if 'ALL' in titulo else oof_PRED.groupby('host')['fold'].first().reindex(res.index)
        folds_unicos = sorted(host_fold.unique())
        res = res.assign(fold=host_fold.values).sort_values('fold')
        cmap = plt.cm.get_cmap('tab10', len(folds_unicos))
        colores = [cmap(folds_unicos.index(int(f))) for f in host_fold]
        hosts = [str(h) for h in res.index]
        x = np.arange(len(res))
        fig, axes = plt.subplots(2, 1, figsize=(max(12, len(res) * 0.35), 14), sharex=True)
        fig.patch.set_facecolor('#FFF1EC')
        for ax in axes:
            ax.set_facecolor('#FDF9F8')
        axes[0].bar(x, res['MAE'], color=colores, edgecolor='black', alpha=0.8)
        maeM = np.mean(oof_ALL.groupby('fold')['abs'].mean()) if 'ALL' in titulo else np.mean(oof_PRED.groupby('fold')['abs'].mean())
        axes[0].axhline(maeM, color='red', linestyle='--', label='MAE global')
        axes[0].text(0.55, maeM, f'MAE: {maeM:.4f}', transform=axes[0].get_yaxis_transform(), va='bottom', ha='right', fontsize=26, color='red')
        axes[0].set_ylabel('MAE', fontsize=28)
        axes[1].bar(x, res['NMAD'], color=colores, edgecolor='black', alpha=0.8)
        nmadM = np.mean(oof_ALL.groupby('fold')['res'].apply(_nmad)) if 'ALL' in titulo else np.mean(oof_PRED.groupby('fold')['res'].apply(_nmad))
        axes[1].axhline(nmadM, color='red', linestyle='--', label='NMAD global')
        axes[1].text(0.55, nmadM, f'NMAD: {nmadM:.4f}', transform=axes[1].get_yaxis_transform(), va='bottom', ha='right', fontsize=26, color='red')
        axes[1].set_ylabel('NMAD', fontsize=28)
        for xi, (h, n) in enumerate(zip(hosts, res['n'])):
            axes[0].text(xi, 0, str(n), ha='center', va='bottom', fontsize=11)
            axes[1].text(xi, 0, str(n), ha='center', va='bottom', fontsize=11)
        from matplotlib.patches import Patch
        handles = [Patch(facecolor=cmap(i), edgecolor='black', alpha=0.8, label=f'Fold {folds_unicos[i]}') for i in range(len(folds_unicos))]
        fig.legend(handles=handles, loc='upper right', ncol=len(folds_unicos), fontsize=16, title='   ')
        plt.tight_layout()
        plt.savefig(f"por_host_{titulo.replace(' ', '_')}.pdf", dpi=300, bbox_inches='tight')
        plt.show()
    graficos_por_host(res_ALL, 'Modelo ALL')
    return (groups_4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Feats vs residuo
    """)
    return


@app.cell
def _(X_testALL_3, plt, resALL_2, todas_vari_3, xvar_labels):
    _fig, _axes = plt.subplots(2, 4, figsize=(16, 8))
    for _i, (_ax, _var) in enumerate(zip(_axes.flatten(), todas_vari_3)):
        _vals = X_testALL_3[:, _i]
        _ax.scatter(_vals, resALL_2, s=10, alpha=0.4, edgecolor='none')
        _ax.axhline(0, color='k', linestyle='--', linewidth=0.8)
        _ax.set_xlabel(xvar_labels.get(_var, _var), fontsize=13)
        if _i % 4 == 0:
            _ax.set_ylabel('Residual [Gyr]', fontsize=20)
    plt.tight_layout()
    plt.savefig('resid_vs_feats_ALL.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Al pareer sobbreestima los mas baos, pero en los rperi medios y altos hay un spike de error entremedio de los bajos. En el mid es la barra alta a la izquierda y en el High es el de la derecha... Al parecer luego de que rperi sea muy bajo, ya no hay mucha forma de seguir la perdida de masa. Es decir, hay otros culpables detrás de la perdida de masa, tal vez otros satelites? Perdida de masa aleatoria?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### SHAP
    """)
    return


@app.cell
def _(X_testALL_3, modelo_final_ALL_1, plt, shap, todas_vari_3, xvar_labels):
    explainer = shap.TreeExplainer(modelo_final_ALL_1)
    sv = explainer(X_testALL_3)
    sv.feature_names = [xvar_labels.get(f, f) for f in todas_vari_3]
    shap.plots.beeswarm(sv, show=False)  # show=False para no abrir ventana
    plt.savefig(f'shap_beeswarm.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Por lo que veo de la dependencia SHAP, rperi es el mejor de todos los predictores y el modelo se ajusta perfectamente para depender solo de él, luego de confirmar que es ese, utiliza las demás variables para hacer pequeños ajustes en la dirección correcta, es decir, rperi mide básicamente el X.00, perisnap el 0.X0 y así con las demás variables. Por lo que el underestimating y el overestimating es solo culpa de rperi, debido a que es solo una de las variables que reflejan la perdida de masa. Esto implica que las demás variables no afectan/no logran dar informacion correcta de la perdida de masa, que es lo que se está apuntando debido a que los errores en los demás graficos de scatter, o de cluster, que es que el error es aleatorio. No es sistemático: no hay una variable que engañe el modelo. Tampoco es que hayan valores extraños y que esa tendencia de valores contamine el modelo, si no que simplemente al promediar todos estos casos, nuevamente, el modelo se sobreajusta a los datos que conoce, no puede extrapolar (ya que solo una variable le da buena info), y termina con el típico error de RF: promediar las predicciones y bajo estimar demasiado o sobreestimar los valores extremos o casos desconocidos. Esto ultimo, es solo una limitacion de los datos entregados junto con la consecuencia de que RF promedia siempre.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Okay, ahora tengo otra explicación (mas fundamentada en esto), que los datos de entrenamiento estan obviamente sesgados, por eso, nuevamente, los casos más extremos e inusuales se les escapa al RF, ya que no están en la training data. Por otro lado, la variable que más errores comete es la misma rperi, la que se supone tiene que saber exactamente donde estan los datos, no lo hace.
    """)
    return


@app.cell
def _(
    GroupKFold,
    X_ALL_2,
    bootstrap,
    chi2,
    cross_validate,
    df_sat,
    draw_delta_indicator,
    empty_row,
    gaussian_kde,
    gridspec,
    groups_4,
    modelo_final_ALL_1,
    nmad_scorer,
    np,
    pd,
    plt,
    summary_rows,
    var_styles,
    variri_all,
    variri_pred,
    xvar_labels,
    y_5,
):
    _xvar = 'rperi'
    _mass = '25'
    _peri = ''
    _yvar = _mass + '%massLost' + _peri
    _xlabel_text = xvar_labels.get(_xvar, _xvar)
    _contour_fractions = [0.3413, 0.6827, 0.9544]
    _exceptions = {_xvar, _yvar, 'treeidsat', 'treeidhost', 'fdminf', 'snaptkinfsnap', 'infsnapU', 'mratinf', 'tlookback_peri', 'finalsnap', 'snap_inf-peri', 'ctoa', 'finalmass', 'vtotinf', 'peakmass', '25%massLost', '50%massLost', '75%massLost', '75%massLostperi', '50%massLostperi', '25%massLostperi', 'V200', 'R200', 'pkmsnap', 'btoc', 't_cross_Gyr', 'snaptkpeaksnap', 'tsnaptktperi', 'masslostinf', 'passed_above_1', 'peritkpeaksnap'}
    _vars_to_run = [c for c in df_sat.columns if c == 'masslostP' or (c not in _exceptions and pd.api.types.is_numeric_dtype(df_sat[c]) and (not pd.api.types.is_bool_dtype(df_sat[c])))]
    _group_names = ['Low', 'High']
    _group_colors = {'Low': 'steelblue', 'High': 'tomato'}
    _group_label_angles = {'Low': 135, 'High': 45}
    _default_style = {'bg_color': 'white', 'title_color': 'black', 'fig_facecolor': 'white', 'text_color': 'black', 'grid_color': '#cccccc'}

    def _gaussian_levels_for_fractions(density, fractions):
        """
        Calcula niveles de densidad correspondientes a las regiones
        de confianza de una gaussiana bivariante.

        fractions: probabilidades encerradas por cada contorno.
        """
        fractions = np.asarray(fractions, dtype=float)
        chi2_levels = chi2.ppf(fractions, df=2)
        levels = density.max() * np.exp(-chi2_levels / 2)
        order = np.argsort(levels)
        return (levels[order], fractions[order])

    def _plot_contours_with_labels(xg, yg, XX, YY, density, levels, ax_main, color, group_name, label_angle_deg=45, bg='white', fractions=None):
        """
        Dibuja los contornos KDE con etiquetas 1σ, 2σ y 3σ.
        """
        if fractions is None:
            fractions = [0.6827, 0.9545, 0.9973]
        sigma_labels = ['3σ', '2σ', '1σ']
        contour = ax_main.contour(XX, YY, density, levels=levels, colors=color, linewidths=1.3)
        target_dir = np.array([np.cos(np.radians(label_angle_deg)), np.sin(np.radians(label_angle_deg))])
        data_list = []
        for level_idx, level_value in enumerate(contour.levels):
            segments = contour.allsegs[level_idx]
            fraction_idx = np.argmin(np.abs(levels - level_value))
            percentage = fractions[fraction_idx] * 100
            sigma_label = sigma_labels[fraction_idx]
            data_list.append({'Grupo': group_name, 'Contorno': level_idx + 1, 'Valor Densidad': level_value, 'Porcentaje Gaussiano': percentage, 'Sigma': sigma_label, 'Regiones': len(segments)})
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
            if norm > 1e-09:
                offset_dir = offset_dir / norm
            else:
                offset_dir = target_dir
            label_x = label_x + offset_dir[0] * 0.02 * (XX.max() - XX.min())
            label_y = label_y + offset_dir[1] * 0.02 * (YY.max() - YY.min())
            ax_main.text(label_x, label_y, sigma_label, fontsize=15, fontweight='bold', color=color, bbox=dict(boxstyle='round,pad=0.1', facecolor=bg, edgecolor='none'), ha='center', va='center', zorder=10)
        return (pd.DataFrame(data_list), contour)
    for _var in _vars_to_run:
        try:
            _feature = '25%massLost'
            gss_4 = GroupKFold(n_splits=3, shuffle=True, random_state=42)
            _scoring = {'mae': 'neg_mean_absolute_error', 'nmad': nmad_scorer}
            scoresALL_3 = cross_validate(modelo_final_ALL_1, X_ALL_2, y_5, groups=groups_4, cv=gss_4, scoring=_scoring, return_train_score=True, n_jobs=-1)
            _train_idx_ALL, _test_idx_ALL = next(gss_4.split(X_ALL_2, y_5, groups_4))
            _q_low_peakmmean = np.quantile(df_sat[variri_all], 0.33)
            _q_high_peakmmean = np.quantile(df_sat[variri_all], 0.67)
            _q_low_peakmmeanP = np.quantile(df_sat[variri_pred], 0.33)
            _q_high_peakmmeanP = np.quantile(df_sat[variri_pred], 0.67)
            realFeats = pd.DataFrame(X_ALL_2[_test_idx_ALL], columns=X_ALL_2.columns)
            _y_testALL = y_5[_test_idx_ALL]
            vals_disc = sub[_var].values.astype(float)
            mask_nan = ~np.isfinite(vals_disc)
            maskl = (vals_disc < 33) & ~mask_nan
            maskk = (vals_disc > 67) & ~mask_nan
            x_rperi = x_rperi[~mask_nan]
            y_testALL_plot = _y_testALL[~mask_nan]
            _x_raw = df_sat[_xvar].values.astype(float)
            _y_raw = df_sat[_yvar].values.astype(float)
            _v_raw = df_sat[_var].values.astype(float)
            mask_valid_2 = np.isfinite(_x_raw) & np.isfinite(_y_raw) & np.isfinite(_v_raw)
            _x, y_6, _vals_var = (_x_raw[mask_valid_2], _y_raw[mask_valid_2], _v_raw[mask_valid_2])
            _low_data = len(_x) < 400
            _n_bins = 15 if _low_data else 23
            _contour_alpha = 0.1 if _low_data else 0.85
            _show_scatter = _low_data
            _q_low_val = np.quantile(_vals_var, 0.33)
            _q_high_val = np.quantile(_vals_var, 0.67)
            _cat = np.where(_vals_var < _q_low_val, 'Low', np.where(_vals_var > _q_high_val, 'High', 'Medium'))
            _style = {**_default_style, 'title': f'{_var}: Low vs High', **var_styles.get(_var, {})}
            _fig = plt.figure(figsize=(11, 9), facecolor=_style['fig_facecolor'])
            _x_buffer = (_x.max() - _x.min()) * 0.15
            _y_buffer = (y_6.max() - y_6.min()) * 0.15
            _x_grid = np.linspace(_x.min() - _x_buffer, _x.max() + _x_buffer, 200)
            _y_grid = np.linspace(y_6.min() - _y_buffer, y_6.max() + _y_buffer, 200)
            _cell_dx, _cell_dy = (_x_grid[1] - _x_grid[0], _y_grid[1] - _y_grid[0])
            _XX, _YY = np.meshgrid(_x_grid, _y_grid)
            _positions = np.vstack([_XX.ravel(), _YY.ravel()])
            _gs = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], hspace=0.05, wspace=0.05)
            _ax_main = _fig.add_subplot(_gs[1, 0])
            _ax_histx = _fig.add_subplot(_gs[0, 0], sharex=_ax_main)
            _ax_histy = _fig.add_subplot(_gs[1, 1], sharey=_ax_main)
            _ax_snap = _fig.add_subplot(_gs[0, 1])
            _snap_vals = df_sat.loc[mask_valid_2, _var].values
            _ax_snap.hist(_snap_vals, bins=15, density=True, color=_style['title_color'], edgecolor=_style['title_color'], linewidth=0.5)
            _ax_snap.axvline(_q_low_val, color='white', linewidth=3, linestyle='--', zorder=5)
            _ax_snap.axvline(_q_high_val, color='white', linewidth=3, linestyle='--', zorder=5)
            _ax_snap.set_xlim(_snap_vals.min(), _snap_vals.max())
            _ax_snap.set_xticks([_snap_vals.min(), _snap_vals.max()])
            _ax_snap.set_xticklabels([f'{v:.1f}' for v in _ax_snap.get_xticks()])
            for _label in _ax_snap.get_xticklabels():
                _label.set_fontweight('bold')
            _ax_snap.set_yticks([])
            _ax_snap.set_title('Tercile boundaries for\n' + _style['title'], fontsize=16, color=_style['title_color'], loc='right', fontweight='bold')
            _ax_snap.tick_params(axis='x', labelsize=11, colors=_style['text_color'])
            _ax_snap.set_facecolor(_style['bg_color'])
            for _spine in _ax_snap.spines.values():
                _spine.set_color(_style['text_color'])
            _ax_snap.grid(True, color=_style['grid_color'], linewidth=0.5, alpha=0.6)
            _ax_main.set_xlim(_x.min() - _x_buffer, _x.max() + _x_buffer)
            _ax_main.set_ylim(y_6.min() - _y_buffer, y_6.max() + _y_buffer)
            for _ax in [_ax_main, _ax_histx, _ax_histy]:
                _ax.set_facecolor(_style['bg_color'])
                _ax.tick_params(colors=_style['text_color'])
                for _spine in _ax.spines.values():
                    _spine.set_color(_style['text_color'])
            _stats, _raw_vals, _extents = ({}, {}, [])
            _, _bins_x_shared = np.histogram(_x, bins=_n_bins)
            _, _bins_y_shared = np.histogram(y_6, bins=_n_bins)
            for _grp in _group_names:
                _mask = _cat == _grp
                _xg, _yg = (_x[_mask], y_6[_mask])
                _color = _group_colors[_grp]
                if len(_xg) < 5:
                    continue
                _raw_vals[_grp] = {'x': _xg, 'y': _yg}
                _kde = gaussian_kde(np.vstack([_xg, _yg]), bw_method=0.25)
                _density = _kde(_positions).reshape(_XX.shape)
                _levels, _fracs = _gaussian_levels_for_fractions(_density, _contour_fractions)
                _cs = _ax_main.contour(_XX, _YY, _density, levels=_levels, colors=_color, linewidths=1.3, alpha=_contour_alpha)
                _df_contour_info, _css = _plot_contours_with_labels(_xg, _yg, _XX, _YY, _density, _levels, _ax_main, _color, _grp, label_angle_deg=_group_label_angles[_grp], bg=_style['bg_color'], fractions=_fracs)
                _inside = _density >= _levels[0]
                if _inside.any():
                    _extents.append((_XX[_inside].min(), _XX[_inside].max(), _YY[_inside].min(), _YY[_inside].max()))
                if _show_scatter:
                    _ax_main.scatter(_xg, _yg, s=22, color=_color, edgecolor=_style['text_color'], linewidths=0.4, alpha=0.13, zorder=5)
                _rng = np.random.default_rng()
                _res_x = bootstrap((_xg,), np.median, n_resamples=10000, random_state=_rng, confidence_level=0.95, method='percentile')
                _res_y = bootstrap((_yg,), np.median, n_resamples=10000, random_state=_rng, confidence_level=0.95, method='percentile')
                _mean_x, _mean_y = (np.median(_xg), np.median(_yg))
                _ci_x_low, _ci_x_high = _res_x.confidence_interval
                _ci_y_low, _ci_y_high = _res_y.confidence_interval
                _stats[_grp] = {'mean_x': _mean_x, 'ci_x_low': _ci_x_low, 'ci_x_high': _ci_x_high, 'mean_y': _mean_y, 'ci_y_low': _ci_y_low, 'ci_y_high': _ci_y_high, 'color': _color}
                _ax_main.plot(_mean_x, _mean_y, marker='*', markersize=22, color=_color, markeredgecolor=_style['text_color'], markeredgewidth=1.3, zorder=6, label=f'{_grp} median ({_mean_x:.2f}, {_mean_y:.2f})')
                _ax_histx.hist(_xg, bins=_bins_x_shared, density=True, histtype='step', color=_color, linewidth=1.8, label=f'High tercile ($>Q_{{66,n=502}}$)' if _color == 'tomato' else f'Low tercile ($<Q_{{33,n=502}}$)')
                _ax_histx.axvline(_mean_x, color=_color, linestyle='-', linewidth=2.5, zorder=5)
                _ax_histx.axvspan(_ci_x_low, _ci_x_high, color=_color, alpha=0.2, zorder=4)
                _ax_histy.hist(_yg, bins=_bins_y_shared, density=True, orientation='horizontal', histtype='step', color=_color, linewidth=1.8)
                _ax_histy.axhline(_mean_y, color=_color, linestyle='-', linewidth=2.5, zorder=5)
                _ax_histy.axhspan(_ci_y_low, _ci_y_high, color=_color, alpha=0.2, zorder=4)
            if _extents:
                _x_lo, _x_hi = (min((e[0] for e in _extents)), max((e[1] for e in _extents)))
                _y_lo, _y_hi = (min((e[2] for e in _extents)), max((e[3] for e in _extents)))
                for _g in _stats.values():
                    _x_lo, _x_hi = (min(_x_lo, _g['mean_x']), max(_x_hi, _g['mean_x']))
                    _y_lo, _y_hi = (min(_y_lo, _g['mean_y']), max(_y_hi, _g['mean_y']))
                _pad_x, _pad_y = (0.1 * (_x_hi - _x_lo), 0.1 * (_y_hi - _y_lo))
                _y_lo_final = _y_lo - _pad_y
                if y_6.min() >= 0:
                    _y_lo_final = max(0, _y_lo_final)
                _ax_main.set_xlim(_x_lo - _pad_x, _x_hi + _pad_x)
                _ax_main.set_ylim(_y_lo_final - 0.12, _y_hi + _pad_y + 0.05)
            if 'Low' in _stats and 'High' in _stats:
                draw_delta_indicator(_ax_histx, _stats['Low'], _stats['High'], 'mean_x', 'ci_x_low', 'ci_x_high', orientation='horizontal')
                draw_delta_indicator(_ax_histy, _stats['Low'], _stats['High'], 'mean_y', 'ci_y_low', 'ci_y_high', orientation='vertical')
            else:
                ''
            sub = realFeats
            x_rperi = sub['rperi'].values
            vals_disc = sub[_var].values
            maskl = vals_disc < 33
            maskk = vals_disc > 67
            _ax_main.scatter(x_rperi[maskl], _y_testALL[maskl], marker='s', color='steelblue', alpha=0.8, s=50, zorder=3, label=f'Bajo 33 ({_var})')
            _ax_main.scatter(x_rperi[maskk], _y_testALL[maskk], marker='^', color='tomato', alpha=0.8, s=50, zorder=3, label=f'Alto 67 ({_var})')
            _ax_main.set_xlabel(_xlabel_text, fontsize=18, color=_style['text_color'])
            _ax_main.set_ylabel(f'Time to lose {_mass}\\% of infall mass [Gyr]', fontsize=18, color=_style['text_color'])
            _legend = _ax_main.legend(fontsize=13, loc='best', facecolor='black', edgecolor='black')
            for _text in _legend.get_texts():
                _text.set_color('black')
            _ax_histx.set_ylabel('Density', fontsize=20, color=_style['text_color'])
            _ax_histx.tick_params(labelbottom=False)
            _ax_histx.legend(fontsize=13)
            _ax_histy.set_xlabel('Density', fontsize=20, color=_style['text_color'])
            _ax_histy.tick_params(labelleft=False)
            plt.savefig(f'{_xvar}_{_mass}{_peri}mass_{_var}_combined.pdf', dpi=300, bbox_inches='tight', facecolor=_fig.get_facecolor())
            plt.close(_fig)
        except Exception as e:
            print(f'Error con var={_var}: {e}')
            plt.close('all')
            if not any((r['variable'] == _var for r in summary_rows)):
                summary_rows.append(empty_row(_var))
    return sub, x_rperi, y_6


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Modelo con held-out data y mas folds
    """)
    return


@app.cell
def _(y_6):
    len(y_6)
    return


@app.cell
def _(GroupKFold, X_ALL_2, groupsP_1, modelo_final_ALL_1, y_6):
    from sklearn.model_selection import permutation_test_score
    pt = permutation_test_score(modelo_final_ALL_1, X_ALL_2, y_6, groups=groupsP_1, cv=GroupKFold(n_splits=5), scoring='neg_mean_absolute_error', n_permutations=50, random_state=42, n_jobs=-1)
    # Permutation test: shuffle y DENTRO de cada host
    print(f'Score del modelo:  {-pt[0]:.4f}')
    print(f'Score aleatorio:   {-pt[1].mean():.4f} ± {pt[1].std():.4f}')
    print(f'p-value:           {pt[2]:.4f}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Comparacion baseline/RF
    """)
    return


@app.cell
def _(
    df_sat,
    m_ALL_2,
    m_PRED_2,
    median_abs_deviation,
    metrics_text_2,
    np,
    plt,
    resALL_2,
    y_predALL_2,
):
    _mask = df_sat['rperi'].notna() & df_sat['25%massLost'].notna()
    x_bl = df_sat.loc[_mask, 'rperi'].values[:539]
    y_bl = df_sat.loc[_mask, '25%massLost'].values[:539]
    _m, _b = np.polyfit(x_bl, y_bl, deg=1)
    res_bl = y_bl - (_m * x_bl + _b)

    def _mae(r):
        return np.mean(np.abs(r))

    def _nmad(r):
        return 1.4826 * median_abs_deviation(r, scale=1)
    _mae_ALL, _mae_PRED = (m_ALL_2['mae'][0], m_PRED_2['mae'][0])
    _text_ALL, _text_PRED = (metrics_text_2(m_ALL_2), metrics_text_2(m_PRED_2))
    mae_rf, nmad_rf = (_mae_ALL, _nmad(resALL_2))
    mae_bl, nmad_bl = (_mae(res_bl), _nmad(res_bl))
    _fig, _axes = plt.subplots(1, 2, figsize=(15, 6))
    _axes[0].scatter(y_predALL_2, resALL_2, s=40, color='steelblue', alpha=0.6, edgecolor='navy', linewidths=0.4, label='RF (test)')
    _axes[0].axhline(0, color='red', linestyle='--', linewidth=2)
    _axes[0].axhspan(-mae_rf, mae_rf, color='red', alpha=0.12, label=f'±MAE = {mae_rf:.3f}')
    _axes[0].set_xlabel('Valor predicho (RF)', fontsize=13)
    _axes[0].set_ylabel('Residuo', fontsize=13)
    _axes[0].set_ylim(-2.2, 5.2)
    _axes[0].text(0.98, 0.04, _text_ALL, transform=_axes[0].transAxes, ha='right', va='bottom', fontsize=15, bbox=dict(facecolor='white', edgecolor='steelblue', alpha=0.9, boxstyle='round,pad=0.4'))
    _axes[0].text(0.98, 0.97, 'Random Forest', transform=_axes[0].transAxes, ha='right', va='top', fontsize=14, fontweight='bold', bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.3'))
    _axes[0].legend(loc='upper left', fontsize=11)
    _axes[1].scatter(x_bl, res_bl, s=40, color='tomato', alpha=0.6, edgecolor='darkred', linewidths=0.4, label='Ajuste lineal')
    _axes[1].axhline(0, color='black', linestyle='--', linewidth=2)
    _axes[1].axhspan(-mae_bl, mae_bl, color='tomato', alpha=0.12, label=f'±MAE = {mae_bl:.3f}')
    _axes[1].set_xlabel('Pericenter distance [rperi]', fontsize=13)
    _axes[1].set_ylabel('Residuo', fontsize=13)
    _axes[1].set_ylim(-2.2, 5.2)
    _axes[1].text(0.98, 0.97, 'Baseline lineal', transform=_axes[1].transAxes, ha='right', va='top', fontsize=14, fontweight='bold', bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.3'))
    _axes[1].text(0.24, 0.04, f'MAE = {mae_bl:.3f}\nNMAD = {nmad_bl:.3f}', transform=_axes[1].transAxes, ha='right', va='bottom', fontsize=15, bbox=dict(facecolor='white', edgecolor='tomato', alpha=0.9, boxstyle='round,pad=0.4'))
    _axes[1].legend(loc='upper left', fontsize=11)
    for _ax in _axes:
        _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('residuos_RF_vs_baseline.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Intro:

    Escribrir la pregunta cientifica. Que variables afectan la perdida de masa.

    Metodo:

    Simulaciones, los parametros, cosmologia, etc..

    RF, las metricas, los hyperparametros, permutation importance y feature importance; separacion en var predictivas y todas las var.

    Resultados:

    Rperi, es lo que sabemos está ligado. Primero mostrar en una dimensión como funciona, luego complicamos a 2D y luego 3D y finalmente RF porque el problema es multivarial.

    Una figura, con rperi en X, luego cambiando entre 4 plots en la figura cambiando Y. Por orden de importance, rperi -> vperp -> snapinf -> etc...

    Primero, correlaciones, EDA, etc. Las variables  que importan y las que haremos más adelante...

    Que funciono mal que funciono bien, y mostrar el modelo final 'mejorado' y lo que aprendimos

    Graficos que cuenten la historia, no todo.

    Este grafico tiene dispersión, porque, los efectos.

    ANEXO:

    Todos los graficos?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ESQUELETO TESIS
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # *Introducción*

    ## Contexto actual
    Datos astronomicos abundan pero no hay persona que analize tal cantidad. Por eso los astronomos recurren a ML. Pueden procesar una gran cantidad de datos y otorgar un analisis multi-variado del cual podemos hacer conclusiones. Hay algunos ejemplos hoy de modelos que pueden predecir la forma de galaxias o incluso los redshift (\ref).

    ## Contexto de las Simulaciones de DM

    Tal gran cantidad de datos tambien se puede obtener a partir de simulaciones, como IllustrisTNG, que tambien ha sido usado para predecir los efectos de las interacciones en simulaciones cosmologicas de DM e hydrodinamica. Obteniendo favorables resultados que pueden agilizar el analisis del Big Data y incluso dar nuevos insights que un humano no podria encontrar solo.

    ### Conceptos de ML

    Para hacerlo, se utilizan modelos de RF, SVM, etc. Los cuales son capaces de procesar esta gran cantidad de datos multivariados. En este paper utilizaremos especificamente RF.

    #### Regression Tree

    Este utiliza Decision Trees de Regresión. Toman cada columna de los datos y los dividen para hacer una predicción. En tal caso, preguntan, por ej:

    - Tiene una edad mayor que 60? -> Sí -> Altura mayor a 1.70? -> Sí -> Peso = 70 Kg.
                        |
    -                   ------------> No -> Altura mayor a 1.70 -> Sí -> Peso = 65 Kg

    El arbol actua de esta manera dividiendo los datos segun las variables que le otorguemos.

    #### Random Forest

    Un random forest, es, por consecuente, un conjunto de Regression Trees, pueden ser 100, 200 o 1000. Al crearse aleatoriamente, se suman los resultados de cada uno y promedian sus resultados. Esto es mucho más robusto que un solo Tree.

    #### Limitaciones

    Sin embargo, los RF suelen promediar que no pueden predecir bien los datos más extremos o sesgados. Además, tambien son victimas del _overfitting_, que es cuando un modelo se ajusta demasiado a los datos de entrenamiento que no predice bien cualquier dato fuera de este set. Para evitarlo, debemos tener un buen conjunto de datos bien divididos en training y test, y tambien debemos definir bien los _hyperparametros_ del modelo.

    #### Cross validation

    Para hacerlo, usaremos cross validation. Un metodo en el cual se dividen los datos en entrenamiento y prueba para comprobar que el modelo no tenga overfitting y que se mantiene robusto con nuevos datos.

    Para esto, utilizaremos GroupKFold, debido a la naturaleza satelite-cluster de nuestros datos. Queremos que los datos de distintos clusters no se mezclen. Sin embargo, vale notar que los clusters no tienen las mismas cantidad de satelites. Por lo que pueden haber clusters con muy pocos satelites (de 18 a 109 max.), o muchos satelites.

    #### Interpretabilidad

    Todo perfecto, sin embargo, interpretar un modelo de RF es complicado, los arboles pueden ser muy profundos además de numerosos; no podemos analizar los resultados disecando un Random Forest. Y ya que en este paper analizaremos un problema que utiliza multiples variables, primero necesitamos entenderlas individualmente, y como afectan nuestro target. Cosa que exploraremos en la sección _EDA_.

    Para poder interpretar los resultados de RF, utilizaremos MAE y nMAD. _Mean Absolute Error_ (MAE), es el error absoluto de los datos promediado, es valor simple y tiene la misma unidad de medida que el target, a mayor error, más dificil es para el modelo predecir. _Normalized Median Absolute Deviance_ (nMAD), es la desviación absoluta según la mediana de los datos, normalizada; esta es mucho más complicada, pero en resumen, mide cuan lejos se encuentran los datos de la mediana, normalizado debido a la naturaleza de los datos, un valor más alto indica que los datos se alejan mucho y el modelo es malo.

    Queremos que ambos MAE y NMAD sean bajos. Esto indicaría que el modelo es bueno.

    ## Contexto de nuestros datos
    Rory Smith creó y analizó este conjunto de datos, encontrando que algunas variables son importantes como Rperi o vperp; considerando que si tenemos estos datos de la evolucion de masa de cada satelite, podemos pensar igual que IllustrisTNG y crear un modelo para predecir la perdida de masa en un satelite. Por esto preguntamos:

    ¿Podemos predecir la perdida de masa de un satelite, luego de caer en un cluster?

    ¿Encontraremos la importancia de rperi? ¿Que nueva variable afecta la perdida de masa?

    # *Metodología*

    ## Los Datos

    ### Preprocessing

    Los datos son cosmologicos, tienen 25 columnas y 800 mil filas. Esto porque son datos de evolución temporal de la masa. Ya que queremos predecir, nos quedamos con solo los datos de cada satellite al caer. Sin embargo, tambien guardamos variables futuras para su analisis y comparacion. Limpiaremos los datos de valores vacíos, columnas redundantes y creamos estas nuevas variables que usamos luego en la creación de ML.

    ### Las variables a utilizar

    Utilizaremos 14 variables para el modelo ALL VARIABLES:

    | # | Descripción |
    |---|-------------|
    | 1 | Mass lost since last mass increase [%] |
    | 2 | Mass ratio at infall $\log M_{\text{sat}} / \log M_{\text{cl}}$ |
    | 3 | Perpendicular velocity at infall $v_{\perp}$ [km/s] |
    | 4 | Age of Universe at satellite infall [Gyr] |
    | 5 | Peak mass $\log M_{\text{pk}}$ [dex] |
    | 6 | Mass lost between peak and infall [%] |
    | 7 | Pericenter distance $r_{\text{peri}}$ [kpc] |
    | 8 | Time to pericenter since infall [Gyr] |
    | 9 | Time of peak mass since infall [Gyr] |
    | 10 | Satellite count |
    | 11 | Universe scale at last cluster merger |
    | 12 | Cluster flattening ($b/a$) |
    | 13 | Bullock spin parameter $\lambda_{\text{B}}$ |
    | 14 | Concentration parameter |

    Para el modelo predictivo nos aseguramos que los datos como el tiempo en el que  llegó a Peak no sea despues de caer. Aproximadamente el 15% de los satelites tienen peak despues de caer, por lo que no se pierde mucha información,

    Utilizaremos 12 variables para el modelo PREDICTIVE, todas las anteriores, menos Pericenter distance ya que es una variable futura, ni tampoco time to pericenter since infall, ya que siempre ocurre despues de caer.

    #### Feature engineering

    Creamos nuevas columnas: Una mide la cantidad de satelites por cluster, otra mide la masa perdida desde su peak hasta infall [%], etc.

    ## EDA

    ### Grafico de histogramas simples

    Mostrar la distribución de algunas variables si ayudan a entender el problema

    ### Grafico representativo de las interacciones entre satelite y cluster (?)

    Dibujo conceptual de las interacciones. Enfocado en explicar que representan los datos y como interactuan los satelites. Tal vez tambien mencionar las variables importantes.

    ### Graficos de las lineas evolutivas

    Graficos y graficos de la relacion de rperi y otros. Primero las lineas evolutivas de pocos satelites para explicar que los datos en efecto son datos evolutivos temporales de masa.

    ### Graficos de histograma de rperi

    Luego, para mostrar que hay dependencia los histogramas de una dimension para mostrarla.

    ### Graficos de countour.

    Luego los de countour para relacionar esta dependencia de perdida de masa de rperi con otras variables, y ver si encontramos una nueva. Mencionar que se encuentran las ya conocidas como vperp, pero que hay potencial de unas nuevas.

    Así nos damos cuenta que esto es un problema MULTIVARIADO que no puede ser explicado con este analisis 3D. Por esto es que ahora creamos ML:

    ## ML

    ### Primer intento con un fit lineal.

    Para poder comparar los resultados, primero haremos un fit lineal usando la variable más importante _pericenter distance_ y nuestro target.

    ### Primeros intentos con Regression Tree

    Explicar como funciona esto a partir del caso simple de regression tree. Como explicamos antes, estos dividen las columnas de datos en dos y según como definamos nuestros parametros, podemos hacer que un arbol sea más profundo o no. Para poder interpretar los resultados, utilizaremos MAE y NMAD.

    ### RF

    #### Dos modelos: Predictivo y no predictivo (ALL)

    Además, aunque nos interesa solo predecir, crearemos un modelo extra usando todas las variables, incluyendo las que otorgan información luego de caer en el cluster, para analizar la potenciabilidad de RF en general y si logra ajustarse a los datos mejor o pero.

    #### Hyperparameters

    #### Cross validation

    Utilizamos GroupKFold. Realizamos 3 en total, esto para tener el 67% de los datos en entrenamiento (~1000 sats.) y el 33% restante para la prueba (~500 sats.).

    #### Feature permutation

    Encontramos que las variables nivel cluster en realidad _EMPEORAN_ el modelo. Por lo que para los siguientes modelos eliminamos: N° satellites per cluster, Cluster flattening (b/a), Concentration,  Bullock Spin Parameter y Universe Scale at last Major Merger.

    ### Optimizando con Optuna

    Para ambos modelos, minimizamos MAE y NMAD simultaneamente. Esto en optuna se conoce como multi-objective optimization. Debido a que se abren muchas posibilidades para modelos, contrario a solo minimizar un parametro, corrimos 2000 trials. Los parametros a ajustar para ambos modelos ALL y PREDICTIVE fueron:

    | Parámetro | Rango |
    |-----------|---------|
    | `n_estimators`  | 100 – 1000 |
    | `max_depth`  | 10 – 50 |
    | `min_samples_split`  | 2 – 32 |
    | `min_samples_leaf`  | 1 – 15 |
    | `max_features`  | 0.3 – 1.0 |
    | `random_state`  | 42 |
    | `n_jobs` | 1 |

    Esto nos dio los siguientes 'mejores' hyperparametros:

    MODELO FINAL ALL VARIABLES

    | Parámetro | Valor |
    |-----------|-------|
    | n_estimators | 584 |
    | criterion | 'squared_error' |
    | max_depth | 12 |
    | min_samples_split | 10 |
    | min_samples_leaf | 8 |
    | min_weight_fraction_leaf | 0.0 |
    | max_features | 0.7339644667823332 |
    | max_leaf_nodes | None |
    | min_impurity_decrease | 0.0 |
    | bootstrap | True |
    | oob_score | False |
    | n_jobs | -1 |
    | random_state | 42 |
    | verbose | 0 |
    | warm_start | False |
    | ccp_alpha | 0.0 |
    | max_samples | None |
    | monotonic_cst | None |

    MODELO FINAL PREDICTIVE

    | Parámetro | Valor |
    |-----------|-------|
    | n_estimators | 385 |
    | criterion | 'squared_error' |
    | max_depth | 10 |
    | min_samples_split | 26 |
    | min_samples_leaf | 12 |
    | min_weight_fraction_leaf | 0.0 |
    | max_features | 0.8519052663027175 |
    | max_leaf_nodes | None |
    | min_impurity_decrease | 0.0 |
    | bootstrap | True |
    | oob_score | False |
    | n_jobs | -1 |
    | random_state | 42 |
    | verbose | 0 |
    | warm_start | False |
    | ccp_alpha | 0.0 |
    | max_samples | None |
    | monotonic_cst | None |

    # *Resultados*

    Finalmente presentamos el modelo final de RF, luego de optimizar los hyperparametros y eliminar variables.

    ## Final RF model

    ## Cross validation

    En efecto hay un sesgo en los valores más extremos de nuestro target. Para los valores bajos y altos el modelo falla. Esto se debe a la naturaleza de RF, que promedia la salida de todos los arboles.

    ## Multi-way importance

    ## Feature importance y permutation

    ## Comparación

    ### Modelo ALL VARIABLES

    En el modelo fit lineal de la primera sección obtuvimos un MAE y nMAD de 0.615 y 0.685.

                    En el modelo inicial RF un MAE de 0.561 ± 0.026 y nMAD de 0.612 ± 0.045.

                    El modelo final obtuvo un MAE de 0.552 ± 0.026 y nMAD de 0.606 ± 0.025

    ### Modelo PREDICTIVE

    En el modelo fit lineal de la primera sección obtuvimos un MAE y nMAD de 0.633 y 0.683.

                    En el modelo inicial RF un MAE de 0.576 ± 0.026 y nMAD de 0.633 ± 0.030

                    El modelo final obtuvo un MAE de 0.569 ± 0.031 y nMAD de 0.615 ± 0.047

    # *Discusión*

    Optuna es muy bueno para minimizar errores y para minimizar costos computacionales.

    Obtener una base de datos más grande puede ser beneficioso y abrir las puertas a usar otros modelos de ML como Neural Networks.

    # *Conclusiones*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Viendo Dist. of minimal depth, ahora vemos como se distribuyen los arboles. Primero, Rperi es el que se usa en absolutamente todos los arboles como primer split, segundo lo lleva por poco vperpinf. Luego, en prioridad de segunda y tercera profundidad, snaptkperisnap e snapinf. Luego Todos las demás variables se utilizan de segunda en adelante, pero la mayoría en quinta y sexta profundidad. Sumando todos los otros datos de antes, podemos ver que en efecto debido a la poca significancia de las otras variables secundarias, el modelo se apoya muchisimo solo en rperi y vperpinf. Luego, divide y divide usando los mismo, hasta que no puede más, luego usa los secundarios, que como no tienen mucha relacion con el target, el modelo les da una relación y los utiliza. Ahí es cuando se equivoca.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Por lo que puedo concluir sumando todo el analisis, como bien se sabe, rperi, snapinf y vperpinf son los mejores. Por otro lado, la forma en que falla cada arbol varía increiblemente. Por lo que se puede decir que RF realmente es RANDOM. Asi mismo, con esta aleatoriedad podemos decir con certeza que los valores fisicos y temporales por satelite son más importantes y valiosos que los de cluster. Tiene sentido ya que hay una disminución de los casos considerable (1915 sat/44 clusters). Por lo mismo, al analizar los casos unicos en cada grupo de cluster como test, encontramos que hay variaciones increibles. Hay unos que tienen R2 muy bajo pero MAE mas bajo que los modelos base. Es decir, reforzamos que falta generalizar. Para toda la base de datos, de todas maneras el RF está sesgado y no puede predecir o aproximarse a los valores más pequeños y a los más altos. Esto, nuevamente por la promediación de los arboles y sus cortes. Esto, sin duda, esta ligado al hecho de que como es aleatorio, estos valores más altos y más pequeños no tienen un patron claro, debido a que las variables con las que depende el RF son muy pocas ligadas alos efectos fisicos. Al usar otras como de clusters, o de fml_b4inf, mratInf, peaksnap, etc. Realmente es un achunte más que una predicción de entender que patrón escondido entre los datos. Esto debido a que con las tablas antes hechas, hay variables que si las elimino del modelo, puede potencialmente mejorar. Sin embargo, esto no es estadisticamente significativo, debido a lo aleatorio de RF. Una vez me encontré con que peakmmean al eliminarlo mejoraba el modelo, pero esto es porque se reducen los folds, no porque sea algo general (es solo un sistema que por aleatoriedad achunta mejor sin esa variable). Por eso lo bueno de RF es usar varios arboles para promediar los errores malos y buenos. En general, el modelo mejora si eliminamos las variables de cluster. (Nuevamente, sigue sin ser significativo por la poca cantidad de datos).

    Luego, analizando la correlacion de spearman entre los features y el target, podemos ver una diferencia entre las correlaciones reales y las predichas por RF. Por ejemplo:
      var  rho_real  rho_pred  rho_residuo  capturada
             rperi     0.349     0.737       -0.049      2.111
          vperpinf     0.280     0.610       -0.052      2.177
    snaptkperisnap     0.224     0.259        0.091      1.155
         peakmmean    -0.133    -0.185       -0.038      1.387
          mratInf1    -0.109    -0.153       -0.028      1.407
              conc    -0.090    -0.105       -0.034      1.177
           snapinf     0.079     0.092        0.028      1.172
       SpinBullock     0.073     0.087        0.024      1.183
         fml_b4inf    -0.057     0.007       -0.078      0.119
              btoa    -0.046     0.002       -0.053      0.037
         masslostP    -0.044    -0.015       -0.055      0.338
     scaleoflastMM     0.039     0.022        0.026      0.553
             nsats    -0.035    -0.058       -0.003      1.621
          peaksnap    -0.029    -0.003       -0.018      0.105

    El modelo sobreestima la correlacion entre rperi y vperp. Encontrando que es es el doble de correlacionada comparado a lo real. Para otras variables no importantes segun el modelo, tenemos snaptkperisnap (Time to peri since infall), que encuentra la correlación y los relaciona casi igual que los datos. Sin embargo Para otras, no logra encontrar la relacion entre fml_b4inf, btoa, masslostP, solMM y peaksnap.

    Para los que si encuentra o no encuentra relacion, es directa relacion en como se equivoca. Por ejemplo nsats tiene una alta correlacion, cuando la real correlacion es mucho más baja de lo que piensa el sistema, por lo que nsats realmente no tiene correlacion entre el y el target. Pero el modelo encuentra que sí, por lo que se equivoca.

    Por otro lado, las variables si significativas e correlacionadas con el target, el modelo tiende a sobreestimarlas, porloque por ej. rperi dice que es la unica responsable junto con vperpinf, pero al sobreestimarlas, el sistema depende unicamente de ellas para poder predecir bien. Por lo mismo, desestima las otras variables. Por ejemplo, con las significativas pero no tan correlacionadas podemos ver que no puede encontrar relacion, como con masslostP y peaksnap. Estas son significativas segun el modelo PRED, pero en el modelo ALL no las utiliza en lo absoluto.

    ______________________________________

    En resumen, el modelo esta altamente ligado a lo aleatorio. Por otro lado, diferenciando entre modelo ALL y PRED, podemos ver que a falta de las indicativas más importantes (rperi, snaptkperisnap), el modelo PRED trata de encontrar un patrón en las variables que ALL no utiliza. En general, las variables de cluster son las menos importantes y las que no se correlacionan en nada con el target. El modelo ALL en especifico sobreestima la correlacion entre las variables más importantes y el target. Por lo que se podría decir que depende demasiado de ellas y no utiliza las otras, y/o que las otras no sirven para el target, y que al usarlas el modelo falla y no estima correctamente. Esto debido a que al ver las ramas, en satelites más equivocados depende más de variables no significativas (no rperi, vperp, etc.), y estas no son indicativas y falla constantemente.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # LaTeX macros
    """)
    return


@app.cell
def _(mae_linealFit, nmad_linealFit):
    resultados = [('maeLinealFit', mae_linealFit), ('nmadLinealFit', nmad_linealFit)]
    with open('tex/valores.tex', 'w') as _f:
        for _nombre, valor in resultados:
            _f.write(f'\\newcommand{{\\{_nombre}}}{{{valor:.0f}}}\n')
    return


@app.cell
def _(os, subprocess):
    notebook_dir = '/home/tomate/Documentos/tesis'
    out_dir = '/home/tomate/Documentos/tesis/reproduce/analysis/notebooks'
    notebook_path = os.path.join(notebook_dir, 'finalnote?.ipynb')
    output_path = os.path.join(out_dir, 'tess')
    subprocess.run(['jupyter', 'nbconvert', '--to', 'script', notebook_path, '--output', output_path], check=True)
    # Exportar notebook a .py
    py_path = output_path + '.py'
    with open(py_path, 'r') as _f:
        lines = _f.readlines()
    with open(py_path, 'w') as _f:
        for line in lines[:-43]:
            if 'get_ipython' in line:
                continue
    # Eliminar las últimas 30 líneas y líneas mágicas
            _f.write(line)
    print(f'✓ Script exportado y limpiado en {py_path}')
    return


@app.cell
def _(subprocess):
    if False:

        result = subprocess.run('./project make',
        shell=True,
        cwd='/home/tomate/Documentos/tesis',
        capture_output=True,
        text=True
        )
        print(result.stdout)
        print(result.stderr)
    return


if __name__ == "__main__":
    app.run()
