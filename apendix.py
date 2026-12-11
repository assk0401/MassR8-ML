
df['vradinf']=np.sqrt(df['vtotinf']**2 - df['vperpinf']**2)

# for nombre, val in predictions.items():  # <-- .items() para iterar dict
#     print(nombre, val)

#     idx_min = df.groupby('treeidsat').apply(
#         lambda x, v=val: x[x['fdminf'] <= v].index.min()  # v=val evita closure bug
#     ).dropna().astype(int)

#     mask_half = idx_min.index

#     series = df.loc[idx_min.values].set_index(
#         df.loc[idx_min.values, 'treeidsat']
#     )['snaptkinfsnap'].copy()

#     # satelites que nunca pasan el umbral → None
#     all_sats = df['treeidsat'].unique()
#     missing  = set(all_sats) - set(mask_half)
#     for s in missing:
#         series[s] = None

#     df[nombre] = series.reindex(df['treeidsat']).values
#     print(f"{nombre} no-nulos: {df[nombre].notna().sum()}")
# for nombre, val, snap_col in [
#     ('dist_q25',  0.25, 'q25snap'),
#     ('dist_half', 0.5,  'halfsnap'),
#     ('dist_q75',  0.75, 'q75snap'),
# ]:
#     idx_min = df.groupby('treeidsat').apply(
#         lambda x, v=val: x[x['fdminf'] <= v].index.min()
#     ).dropna().astype(int)

#     dist_series = abs(df.loc[idx_min.values, 'fdminf'].values - val)
#     dist_series = pd.Series(
#         dist_series,
#         index=df.loc[idx_min.values, 'treeidsat']
#     )
#     df[nombre] = dist_series.reindex(df['treeidsat']).values
#     print(f"{nombre} — media: {df[nombre].mean():.4f}")


import graphviz
from sklearn.model_selection import LeaveOneOut

import pickle

# obj0, obj1, obj2 are created here...

# Saving the objects:
with open('resultSat.pkl', 'w') as f:  # Python 3: open(..., 'wb')
    pickle.dump(result, f)

with open('resultFirst.pkl', 'w') as f:  # Python 3: open(..., 'wb')
    pickle.dump(resultFirst, f)


from scipy.stats import gaussian_kde

discrim = ['mclinf', 'vperpinf', 'rperi', 'snapinf','tlookback_peri','conc','mratInf1']

qlow, qhigh = 0.1, 0.9  # solo Q10 vs Q90

for discri in discrim:
    fig, ax = plt.subplots(figsize=(12, 7))
    font_scale = 1.4

    q_low_val  = np.quantile(df[discri].dropna(), qlow)
    q_high_val = np.quantile(df[discri].dropna(), qhigh)

    maskHigh = df[discri] >= q_high_val
    maskLow  = df[discri] <  q_low_val
    maskMid  = ~maskHigh & ~maskLow

    # ── lineas evolutivas ─────────────────────────────────────────────────────
    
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

    # ── mediana por grupo ─────────────────────────────────────────────────────
    if False:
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


    mass_cols = {
        '75%mass': ('75%mass'),
        '50%mass': ('50%mass')
    }
    # desplazamientos base por columna (ajusta si quieres otros offsets)
    mass_vshift_base = {
        '75%mass': 0.67,
        '50%mass': 0.32
    }
    satelites_referencia_75 = {}
    # colores por grupo
    color_low  = 'steelblue'  # Q10
    color_high = 'tomato'     # Q90
    for col, label in mass_cols.items():
        if col not in df.columns:
            continue
        base_shift = mass_vshift_base.get(col, 0.0)
        for mask_group, ls in [(maskLow, '-'), (maskHigh, '--')]:
            #vals_m = df[mask_group][col].dropna().values
            # filas del grupo
            group_rows = df[mask_group]
            # satélites únicos que tienen un valor en la columna (no NaN)
            sats_with_value = group_rows.loc[group_rows[col].notna(), 'treeidsat'].unique()
            n_sats_with_value = len(sats_with_value)
            # extrae vals solo para esos satélites (una muestra por fila; puede haber múltiples entradas por sat)
            vals_m = group_rows.loc[group_rows['treeidsat'].isin(sats_with_value), col].dropna().values
            # además, vals_sat como array por sat (una muestra por sat si quieres)
            # toma la primera aparición por sat:
            vals_sat = group_rows.loc[group_rows['treeidsat'].isin(sats_with_value)].sort_values('treeidsat').groupby('treeidsat')[col].first().values
            # obtener sólo filas de este grupo y contar treeidsat únicos

            # filas del grupo
            group_rows = df[mask_group]
            # satélites únicos que tienen un valor en la columna (no NaN)
            sats_with_value = group_rows.loc[group_rows[col].notna(), 'treeidsat'].unique()
            n_sats_with_value = len(sats_with_value)

            # extrae vals solo para esos satélites (evita duplicados por sat)
            vals_sat = group_rows.loc[group_rows['treeidsat'].isin(sats_with_value), col].dropna().values
            if len(vals_m) < 5:
                continue
            kde_m  = gaussian_kde(vals_m, bw_method=0.2)
            xr     = np.linspace(vals_m.min(), vals_m.max(), 300)
            kv     = kde_m(xr)
            ks_raw = kv / kv.max()
            ks     = 0.18 * ks_raw   # escala la amplitud para que quepa en el eje y
            grp    = 'Low' if ls == '-' else 'High'
            grp_shift = base_shift
            plot_color = color_low if grp == 'Low' else color_high

            
            # traza la KDE desplazada verticalmente sumando grp_shift
            # ── Histograma con fondo transparente, bordes sólidos y etiquetas ──
                        # ── Histograma con fondo transparente y bordes sólidos (Original) ──
            # ── NUEVO: Extraer un único punto por satélite para esta predicción ──
            # 'label' corresponde al nombre de la predicción (ej. '75%mass')
            df_group = df[mask_group]
            
            # Obtenemos el valor de la predicción para cada satélite único en este grupo
            # Usamos .dropna() para ignorar los satélites que tienen None
            sats_puntos = df_group.groupby('treeidsat')[label].first().dropna()
            vals_m_pred = sats_puntos.values  # Estos son los tiempos reales de tus puntos

            # Usamos tus mismos 10 bins pero basados en estos puntos de satélites
            # ── 1. PRE-CÁLCULO GLOBAL PARA ESCALADO ABSOLUTO ──────────────────
            # Calculamos los rangos y conteos de todos los grupos primero para hallar el máximo absoluto
                        # ── 1. PRE-CÁLCULO GLOBAL PARA ESCALADO ABSOLUTO ──────────────────
            df_group = df[mask_group]
            
            # Obtenemos los puntos de satélites únicos para este grupo
            sats_puntos = df_group.groupby('treeidsat')[label].first()
            
            # NUEVO: Contamos cuántos satélites únicos tienen valor None en esta predicción
            n_nulos = sats_puntos.isna().sum()
            
            # Eliminamos los nulos para construir el histograma con los datos válidos
            sats_puntos_validos = sats_puntos.dropna()
            vals_m_pred = sats_puntos_validos.values

            # Generamos los contenedores basados en TODOS los datos limpios del discriminante
            _, bins = np.histogram(df[label].dropna(), bins=10)
            bin_widths = np.diff(bins)
            bin_centers = bins[:-1] + bin_widths / 2

            # Conteos para el grupo actual
            counts, _ = np.histogram(vals_m_pred, bins=bins)
            
            max_satelites_referencia = 1520  # Tu tope real de satélites para 75%mass
            hist_scaled = (counts / max_satelites_referencia) * 4
            
            # ── 2. DIBUJO DEL HISTOGRAMA ESCALADO ABSOLUTO ────────────────────
            if counts.max() > 0:
                # 1. Dibujamos las cajas rellenas (transparentes y sin borde)
                ax.bar(bins[:-1], hist_scaled, width=bin_widths, bottom=grp_shift,
                       align='edge', color=plot_color, alpha=0.15, edgecolor='none', 
                       zorder=4)
                
                # 2. Dibujamos el contorno superior tipo escalera (completamente opaco)
                hist_step = np.append(hist_scaled, hist_scaled[-1])
                ax.step(bins, hist_step + grp_shift, where='post',
                        color=plot_color, alpha=1.0, linewidth=1.5, 
                        zorder=4.5)
                
                # 3. Dibujamos las etiquetas de texto con el conteo real
                for i in range(len(counts)):
                    if counts[i] > 0:
                        x_pos = bin_centers[i]
                        y_pos = hist_scaled[i] + grp_shift + 0.005
                        
                        ax.text(x_pos, y_pos, f'n={counts[i]}', 
                                color=plot_color, fontsize=8, fontweight='bold',
                                ha='center', va='bottom', zorder=7)

            # ── 4. NUEVO: Mostrar la cantidad de valores None para este grupo ──
            if n_nulos > 0:
                # Colocamos el texto al inicio del eje X (izquierda) y un poco arriba de la base del grupo
                x_none_pos = bins.min() + (bins.max() - bins.min()) * 0.02
                y_none_pos = grp_shift + 0.1 + (0.0 if grp == 'Low' else 0.1) # Ubicado cerca del techo de la zona asignada al grupo
                
                ax.text(x_none_pos-0.8, y_none_pos, f'None: {n_nulos}', 
                        color=plot_color, fontsize=13,
                        bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1),
                        ha='left', va='top', zorder=8)






            # etiqueta de texto encima de la KDE: colocación en el máximo de la KDE
            # encuentra índice del máximo y posición (x_max, y_max)
            imax = np.argmax(kv)
            x_max = xr[imax] + (0.0 if grp == 'Low' else 2)
            y_max = ks[imax] + grp_shift 
            # ... tu código anterior donde calculas las máscaras y conteos ...

            # Contamos cuántos satélites únicos tienen un valor numérico real (no None)
            n_sats_with_value = len(vals_m_pred) 
            
            # Identificamos el grupo actual para guardar la referencia de forma independiente
            grp = 'Low' if ls == '-' else 'High'

            # 1. Guardamos de forma segura el valor cuando estemos en la etapa de 75%
            if label == '75%mass':
                satelites_referencia_75[grp] = n_sats_with_value

            # 2. Recuperamos el valor antiguo para calcular la pérdida
            # Si no existe la referencia aún (porque estamos en 75%), la pérdida es 0
            antiguo = satelites_referencia_75.get(grp, n_sats_with_value)
            
            # Calculamos los "muertos" restando el valor actual al antiguo
            muertos_absolutos = antiguo - n_sats_with_value
            
            # Calculamos el porcentaje de muertos respecto al total original (evitando dividir por cero)
            porcentaje_muertos = (muertos_absolutos / antiguo * 100) if antiguo > 0 else 0.0

            # 3. Armamos los textos de las etiquetas con el formato corregido
            if grp == 'High':
                txt = f'{label} (< Q90)\n total={n_sats_with_value}\n' + (f'muertos={porcentaje_muertos:.1f}%' if porcentaje_muertos != 0 else '')
            else:
                txt = f'(Q10 <)\n total={n_sats_with_value}\n' + (f'muertos={porcentaje_muertos:.1f}%' if porcentaje_muertos != 0 else '')

            # ajustar apariencia del texto
            ax.text(x_max, y_max + 0.07, txt,
                    color=plot_color, fontsize=9 * font_scale,
                    fontweight='bold', ha='center', va='bottom', zorder=7)



    # ── lineas horizontales de referencia ────────────────────────────────────
    for y_val, ls in [(0.75, ':'), (0.5, ':'), (0.25, ':')]:
        ax.axhline(y_val, color='black', linestyle=ls, linewidth=0.9)

    ax.set_ylabel('fdminf', fontsize=11 * font_scale)
    ax.set_xlabel('Time since infall [snaptkinfsnap (Gyr)]', fontsize=11 * font_scale)
    ax.set_title(f'Comparando low y high {discri.upper()} — Q{int(qlow*100)} vs Q{int(qhigh*100)}',
                 fontsize=14 * font_scale, fontweight='bold')
    ax.set_facecolor('#f0f0f0')
    ax.yaxis.grid(True, linestyle='-', color='white', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9 * font_scale)
    ax.set_yticks([0.5, 0.75, 1])
    ax.set_ylim(0.3,1.05)

    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.savefig(f'evolutionary_{discri}_Q{int(qlow*100)}Q{int(qhigh*100)}.pdf',dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
## GraphViz correlation cloud
def correlation_graph(df, threshold=0.5):
    """
    Creates a graphviz graph showing correlations between variables.
    threshold: minimum absolute correlation to draw an edge
    """
    corr = df.corr()
    
    dot = graphviz.Graph(comment='Correlations', engine='fdp') # o 'sfdp'   o neato
    dot.attr(overlap='scale', splines='true')   
    dot.attr('graph', sep='+20') # Ajusta el valor según sea necesario   
    # Add nodes
    
    nodo = ["rperi", "mratinf", "conc"]
    maybe=['ctoa','massinf','vtotinf']
    time = ['snap_1','mclinf','tsnaptktperi','fdminf','fdmpk','snaptkpeaksnap','snaptkinfsnap','snaptkperi','peritkpeaksnap','inftkpeaksnap','pkmsnap','snapinf','tlookback_peri','tlookback_snap','snapperi','snaptkperisnap']

    for col in corr.columns:
        if col in nodo:
            dot.node(col, col, shape='ellipse', style='filled', fillcolor='orange', color='red', penwidth='2.5')
        elif col in maybe:
            dot.node(col, col, shape='ellipse', style='filled', fillcolor='green', penwidth='2.5')
        elif col in time:
            dot.node(col, col, shape='ellipse', style='filled', fillcolor='red')
        else:
            dot.node(col, col, shape='ellipse', style='filled', fillcolor='lightblue')
    
    # Add edges for correlations above threshold
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            val = corr.iloc[i, j]
            if abs(val) >= threshold:
                # Color: green = positive, red = negative
                color = 'blue' if val > 0 else 'red'
                width = str(abs(val) * 5)      # thickness = strength
                label = f'{val:.2f}'
                dot.edge(cols[i], cols[j],
                         label=label,
                         color=color,
                         penwidth=width,
                         style='tapered')
    return dot

# Example

graph = correlation_graph(df, threshold=0.35)
graph.render('correlations', format='png', view=True)  # saves + opens
# or just display in notebook:
#graph

cols = ['fdminf', 'snaptkinfsnap', 'vtotinf','SpinBullock', 'scaleoflastMM' , 'btoa' , 'vperpinf', 'mratinf', 'halfsnap']

df_sel = df[cols].copy()

if len(df_sel) > 10000:
    df_sel = df_sel.sample(500, random_state=42)

df_sel = df_sel[(df_sel > 0).all(axis=1)]  # necesario para escala log

if len(df_sel) > 10000:
    df_sel = df_sel.sample(500, random_state=42)

g = sns.PairGrid(df_sel, diag_sharey=False)
g.map_upper(sns.scatterplot, alpha=0.5)
g.map_lower(sns.scatterplot, alpha=0.5)
g.map_diag(sns.histplot, kde=False)

for i in range(len(cols)):
    for j in range(len(cols)):
        if i != j:
            ax = g.axes[i, j]
            ax.set_xscale('log')
            ax.set_yscale('log')

g.figure.suptitle('Relaciones entre variables', y=1.02)
plt.tight_layout()
plt.show()

%matplotlib inline

# fdminf (evolves with time, starts as 1 at infall)
# massinf and mclinf (mass of satellite and cluster at time of infall)
# vperpinf (tangential velocity at infall, normalised by cluster dispersion)
# snap_1 (snapshot of the sim, reaches 168 at z=0)
# snap_inf (snap of the infall time)
# rperi (pericentre distance, normalised by R200 of the cluster)
# treeidsat/treeidhost (number of identification of satellite and host).
# There should be 44 clusters (so 44 treeidhost)

X = np.array([df['mratinf'], df['rperi'], df['conc']]).T
y = df['halfsnap']

loo = LeaveOneOut()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

model = DecisionTreeRegressor(max_depth=8, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
scores = cross_val_score(model, X, y, cv=loo, scoring='neg_mean_squared_error')
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
median_ae = median_absolute_error(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print("=== Indicadores de Error ===")
print(f"MSE (Error Cuadrático Medio): {mse:.4f}")
print(f"RMSE (Raíz del Error Cuadrático Medio): {rmse:.4f}")
print(f"MAE (Error Medio Absoluto): {mae:.4f}")
print(f"Median AE (Error Mediano Absoluto): {median_ae:.4f}")
print(f"MAPE (Error Porcentual Medio Absoluto): {mape:.4f}%")
print(f"R² (Coeficiente de Determinación): {r2:.4f}")
print(f'El Leave-One-Out crossval dio: {scores:.4f}')
plt.scatter(y_test, y_pred, edgecolor='k')
plt.plot([0, y_test.max()],
         [0, 0 ],
         'r--')
plt.xlabel("Valor real")
plt.ylabel("Predicción")
plt.xscale('log')
plt.yscale('log')   
plt.title("Real vs Predicción")
plt.show()
print(f'El Leave-One-Out crossval dio: {scores:.4f}')


%matplotlib inline

# fdminf (evolves with time, starts as 1 at infall)
# massinf and mclinf (mass of satellite and cluster at time of infall)
# vperpinf (tangential velocity at infall, normalised by cluster dispersion)
# snap_1 (snapshot of the sim, reaches 168 at z=0)
# snap_inf (snap of the infall time)
# rperi (pericentre distance, normalised by R200 of the cluster)
# treeidsat/treeidhost (number of identification of satellite and host).
# There should be 44 clusters (so 44 treeidhost)


X = np.array([df['mratinf'], df['rperi'], df['conc']]).T
y = np.array(df['HalfSnap'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

#scaler = preprocessing.StandardScaler().fit(X_train)
#X_train_scaled = scaler.transform(X_train)
#X_test_scaled = scaler.transform(X_test)

#pipe = make_pipeline(StandardScaler(), LogisticRegression())

#pipe.fit(X_train, y_train)

regr_1 = DecisionTreeRegressor(max_depth=8)

regr_2 = AdaBoostRegressor(
    DecisionTreeRegressor(max_depth=8), n_estimators=300, random_state=42
)
regr_1.fit(X_train, y_train)
regr_2.fit(X_train, y_train)

y_pred = regr_1.predict(X_test)
y_pred_boost = regr_2.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred))
plt.scatter(y_test, y_pred, edgecolor='k')
#plt.plot([y_test.min(), y_test.max()],[y_test.min(), y_test.max() ],'r--')
plt.scatter(y_test, y_pred_boost, edgecolor='k', color='orange')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max() ],
         'r--')
plt.xlabel("Valor real")
plt.ylabel("Predicción")
plt.xscale('log')
plt.yscale('log')   
plt.title("Real vs Predicción")
plt.show()
plt.figure(figsize=(54, 10))
plot_tree(
    regr_1,
    feature_names=['mratinf', 'rperi', 'conc'],
    filled=True,
    rounded=True,
    impurity=False,
    fontsize=10
)
plt.savefig('boost.png', dpi=300, bbox_inches='tight')
plt.show()


# Create a figure
plt.figure(figsize=(10, 8))
df_sel=df[df['fdminf']<4]
df_sel=df_sel[df_sel['vperpinf']<0.8]
# Generate the hexbin plot
hb = plt.hexbin(df_sel['snaptkinfsnap'], df_sel['fdminf'], C=df_sel['halfsnap'], gridsize=30, cmap='inferno', mincnt=6)

plt.colorbar(hb,label='vperpinf')
plt.ylabel('fdminf',fontsize=20)
plt.xlabel('snaptkinfsnap',fontsize=20)
# Display the plot

# Use the 'z' array for values and compute the mean for each bin
plt.text(1,3, 'vperpinf < 0.8',fontsize=20)

plt.show(),plt.close()


from mpl_toolkits.mplot3d import Axes3D

df_sel = df[df['fdminf'] < 4]
df_sel = df_sel[df_sel['vperpinf'] >= 0.8]

fig = plt.figure(figsize=(12, 9))
ax  = fig.add_subplot(111, projection='3d')

sc = ax.scatter(
    df_sel['snaptkinfsnap'],
    df_sel['fdminf'],
    df_sel['halfsnap'],          # nueva variable en z — cambia aquí
    c=df_sel['vperpinf'],
    cmap='inferno',
    s=20, alpha=0.7, edgecolor='none'
)

plt.colorbar(sc, ax=ax, label='vperpinf', pad=0.1)

ax.set_xlabel('snaptkinfsnap', fontsize=13)
ax.set_ylabel('fdminf',        fontsize=13)
ax.set_zlabel('rperi',         fontsize=13)  # cambia según z
ax.set_title('vperpinf >= 0.8', fontsize=14)

plt.tight_layout()
plt.savefig('hexbin_3d.png', dpi=300)
plt.show()

##################################################################################
#                                                                                #
#                     CALCULATE R200, V200, t_cross en m y s                     #
##################################################################################
cosmo = Planck15 

# Densidad crítica actual (z=0)
rho_crit_now = cosmo.critical_density(0)

if False:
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
    snap_cols = [col for col in df_sat.columns if col in feats]

    for col in snap_cols:
        df_sat[col] = df_sat[col] / df_sat['t_cross_Gyr']

    print(df_sat[[f'{col}' for col in snap_cols]].describe())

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

# ── q75snap: satelites que pasan fdminf < 0.75 ───────────────────────────────
idx_min = df.groupby('treeidsat')['fdminf'].apply(lambda x: (x - 0.75).abs().idxmin())
mask_q75 = df.groupby('treeidsat')['fdminf'].min() <= 0.75

Q75_series = df.loc[idx_min].set_index('treeidsat')['snaptkinfsnap'].copy()
Q75_series[~mask_q75] = None
df['q75snap'] = Q75_series.reindex(df['treeidsat']).values

# ── q25snap: satelites que pasan fdminf < 0.25 ───────────────────────────────
idx_min = df.groupby('treeidsat')['fdminf'].apply(lambda x: (x - 0.25).abs().idxmin())
mask_q25 = df.groupby('treeidsat')['fdminf'].min() <= 0.25

Q25_series = df.loc[idx_min].set_index('treeidsat')['snaptkinfsnap'].copy()
Q25_series[~mask_q25] = None
df['q25snap'] = Q25_series.reindex(df['treeidsat']).values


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

feats=['halfsnap','snaptkpeaksnap','snaptkinfsnap','pkmsnap','inftkpeaksnap','snaptkperisnap','peritkpeaksnap','snapperi']
t_cols = [col for col in df.columns if col in feats]
df[t_cols] = df[t_cols]*0.1 # Pasar todos los snap a Gyr
df['snapinf'] = df['snapinf']*0.1 # Pasar snapinf a Gyr

# ── halfsnap: satelites que pasan fdminf < 0.5 ────────────────────────────────
idx_min = df.groupby('treeidsat')['fdminf'].apply(lambda x: (x - 0.5).abs().idxmin())
closest = df.loc[idx_min].set_index('treeidsat')['fdminf']
mask_half = df.groupby('treeidsat')['fdminf'].min() < 0.5  # paso 0.5?

HalfSnap_series = df.loc[idx_min].set_index('treeidsat')['snaptkinfsnap'].copy()
HalfSnap_series[~mask_half] = None
df['halfsnap'] = HalfSnap_series.reindex(df['treeidsat']).values

# ── q75snap: satelites que pasan fdminf < 0.75 ───────────────────────────────
idx_min = df.groupby('treeidsat')['fdminf'].apply(lambda x: (x - 0.75).abs().idxmin())
mask_q75 = df.groupby('treeidsat')['fdminf'].min() < 0.75

Q75_series = df.loc[idx_min].set_index('treeidsat')['snaptkinfsnap'].copy()
Q75_series[~mask_q75] = None
df['q75snap'] = Q75_series.reindex(df['treeidsat']).values

# ── q25snap: satelites que pasan fdminf < 0.25 ───────────────────────────────
idx_min = df.groupby('treeidsat')['fdminf'].apply(lambda x: (x - 0.25).abs().idxmin())
mask_q25 = df.groupby('treeidsat')['fdminf'].min() < 0.25

Q25_series = df.loc[idx_min].set_index('treeidsat')['snaptkinfsnap'].copy()
Q25_series[~mask_q25] = None
df['q25snap'] = Q25_series.reindex(df['treeidsat']).values

# verificar
print(f"halfsnap no-nulos: {df['halfsnap'].notna().sum()}")
print(f"q75snap  no-nulos: {df['q75snap'].notna().sum()}")
print(f"q25snap  no-nulos: {df['q25snap'].notna().sum()}")

# finsnap: tiempo total desde 0.75 hasta 0.25 (solo donde ambos existen)
df['finsnap'] = df[['q25snap', 'q75snap', 'halfsnap']].sum(axis=1, min_count=1)
print(f"finsnap  no-nulos: {df['finsnap'].notna().sum()}")

df['mratInf1'] = df['massinf'] / df['mclinf'] #Division de logaritmos


df['vradinf']=np.sqrt(df['vtotinf']**2 - df['vperpinf']**2)

df['peakmmean']= np.log10(df['peakmmean']) # Apply log to masses
df['massinf']= np.log10(df['massinf'])
df['mclinf']= np.log10(df['mclinf'])
df['mratInf1'] =np.log10(df['mratInf1'])

df_sat = df.drop_duplicates(subset='treeidsat') #TODOS LOS SNAP ESTAN EN Gyr y tambien saque los satelites que no tienen 0.5 en fdminf


if True:
    mask = (df['fdminf'] <= 0.5)
    df_filtered = df[mask].copy()                      # DataFrame filtrado
    ids_cumplen = df_filtered['treeidsat'].unique()   # array de ids únicos que cumple
    df_ids = pd.DataFrame({'treeidsat': ids_cumplen})  # nuevo DataFrame con esos ids
    df['pass50'] = df['treeidsat'].isin(df_ids['treeidsat']) # nueva columna con True/False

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
    halfsnap_val = sat['halfsnap'].iloc[0]

    ax.plot(sat['snaptkinfsnap'], sat['fdminf'], label=label, **style)
    ax.scatter(halfsnap_val, 0.5, color=style['color'], s=120, zorder=4, marker='x', linewidths=2)

    fdminf_at_peri = sat.iloc[
        (sat['snaptkinfsnap'] - snapperiREAL).abs().argsort()[:1]
    ]['fdminf'].values[0]

    ax.scatter(snapperiREAL, fdminf_at_peri, color=style['color'], s=120, zorder=4, marker='|', linewidths=2)
    # punto final solo si cumple la mask
    last_point = sat.iloc[-1]
    if mask.loc[last_point.name]:
        ax.scatter(last_point['snaptkinfsnap'], last_point['fdminf'],
                   color=style['color'], s=100, zorder=5,
                   marker='o', edgecolor='black', linewidths=1)
    ax.annotate(
        f'rperi={rperi_val:.3f}',
        xy=(snapperiREAL, fdminf_at_peri),
        xytext=(snapperiREAL + offset[0], fdminf_at_peri + offset[1]),  # <-- offset
        fontsize=10,
        color=style['color'],
        arrowprops=dict(arrowstyle='->', color=style['color'], lw=1.2)
    )

ax.axhline(0.5, color='lightgray', linestyle=':', linewidth=0.8)
ax.set_xlabel('Time since infall [snaptkinfsnap (Gyr)]', fontsize=13)
ax.set_ylabel('Mass loss since infall [fdminf ]', fontsize=13)
ax.set_title('Líneas evolutivas', fontsize=13)
ax.legend(fontsize=9, framealpha=0.9, ncol=2)
ax.set_facecolor('#f0f0f0')   # fondo gris como el grafico de referencia
fig.patch.set_facecolor('white')

# grid estilo referencia
ax.yaxis.grid(True, linestyle='--', color='white', linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('evolutionary_styled.pdf', dpi=300)
plt.show()

#df['snapinf'] = df['snapinf'] - 4.7


import dtreeviz
from dtreeviz import model
tree = RFmodel.estimators_[0]

viz_model = dtreeviz.model(
    tree,
    X_train=X_train,
    y_train=y_train,
    feature_names=["mclinf","rperi","snapinf"],
    target_name="halfsnap",
)

viz_model.view()
viz_model.view().save("decision_tree.svg")

from supertree import SuperTree
plt.figure(figsize=(5, 5))
st = SuperTree(
    tree, 
    X_train, 
    y_train, 
    ["mclinf","rperi","snapinf"], 
    "halfsnap"
)


# Step 1: save as html first
st.save_html("mi_arbol")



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



def make_scatter(ax, x_var, y_var, y_label, df_s, size_col_name, color_col_name, palette, size_labels_dict):
    categories = df_s[color_col_name].cat.categories.tolist()
    colors_map = {cat: list(palette.values())[i] for i, cat in enumerate(categories)}
    
    size_cats = df_s[size_col_name].cat.categories.tolist()
    size_map = {cat: [20, 60, 150][i] for i, cat in enumerate(size_cats)}
    
    for cat in categories:
        mask = df_s[color_col_name] == cat
        sizes = df_s.loc[mask, size_col_name].map(size_map)
        ax.scatter(df_s.loc[mask, x_var], df_s.loc[mask, y_var],
                   c=colors_map[cat], s=sizes, label=str(cat),
                   alpha=0.7, edgecolors='k', linewidths=0.3)
    
    ax.set_xlabel(x_var, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.legend(title=color_col_name, fontsize=8)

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

x = df_sat['mclinf'].values
y = df_sat['mratInf1'].values
var = 'conc'
vmin = df_sat[var].quantile(0.05)
vmax = df_sat[var].quantile(0.95)

coeffs = np.polyfit(x, y, deg=2)
#coeffs = np.array([0.35,0.4,-0.0087])
poly   = np.poly1d(coeffs)

x_fit = np.linspace(x.min(), x.max(), 300)
y_fit = poly(x_fit)

from scipy.stats import pearsonr

r_pearson, p_value = pearsonr(x, y)

y_pred_at_x = poly(x)
ss_res = np.sum((y - y_pred_at_x) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - (ss_res / ss_tot)

a, b,c= coeffs
ecuacion = f'y = {a:.4f}$x^2$ + {b:.4f}$x$+{c:.4f}'

residuals = y - poly(x)
sigma     = np.std(residuals, ddof=1)

fig, ax = plt.subplots(figsize=(10, 7))

sc = ax.scatter(x, y, c=df_sat[var],vmin=vmin, vmax=vmax, cmap='viridis',
                s=5, alpha=0.7, zorder=3)
plt.colorbar(sc, label=var)


ax.plot(x_fit, y_fit, color='red', linewidth=2, label='Ajuste cuadrático', zorder=4,alpha=0.3)

ax.fill_between(x_fit, y_fit - sigma, y_fit + sigma,
                color='red', alpha=0.1, zorder=2,
                label=f'±1σ (σ={sigma:.3f})')

ax.text(0.05, 0.95,
        f'{ecuacion}\n' +
        f'Pearson r = {r_pearson:.3f} (p={p_value:.2e})\n$R^2$ = {r2:.3f}',
        transform=ax.transAxes, fontsize=11, va='top',
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray'))

ax.set_xlabel(r'Mass of the cluster at infall [mclinf]', fontsize=13)
ax.set_ylabel('Time it takes to reach 75% mass since infall to the cluster [75%mass]', fontsize=13)
ax.legend(fontsize=10)
#ax.set_ylim(-.1, 1.05)
#ax.set_xlim(13, 15)
plt.tight_layout()
plt.savefig('mclinf-75%mass_fit.pdf', dpi=300)
plt.show()

#print(f"Ajuste: y = {coeffs[0]:.4f}x^2 + {coeffs[1]:.4f}x + {coeffs[2]:.4f}")
print(f"Sigma (n-1): {sigma:.4f}")
print(f"Pearson r: {r_pearson:.4f} (p-value: {p_value:.2e})")
print(f"R²: {r2:.4f}")

from scipy.stats import pearsonr, spearmanr, kendalltau

y_raw = df_sat['50%mass'].values

group_names  = ['Low', 'Medium', 'High']
group_colors = {'Low': 'steelblue', 'Medium': '#B9B84E', 'High': 'tomato'}
n_boot = 1000

def bootstrap_group_means(y, cat):
    stats = {}
    for grp in group_names:
        mask = cat == grp
        yg = y[mask]
        if len(yg) < 5:
            continue
        boot_means = np.array([
            np.mean(np.random.choice(yg, size=len(yg), replace=True))
            for _ in range(n_boot)
        ])
        stats[grp] = {
            'mean': np.mean(yg),
            'ci_low': np.percentile(boot_means, 2.5),
            'ci_high': np.percentile(boot_means, 97.5),
            'n': mask.sum(),
        }
    return stats

def plot_bar_comparison(ax, stats, var_name):
    bar_x = np.arange(len(stats))
    bar_means    = [stats[g]['mean'] for g in stats]
    bar_err_low  = [stats[g]['mean'] - stats[g]['ci_low'] for g in stats]
    bar_err_high = [stats[g]['ci_high'] - stats[g]['mean'] for g in stats]
    bar_colors   = [group_colors[g] for g in stats]

    ax.bar(bar_x, bar_means, color=bar_colors, alpha=0.7,
           edgecolor='black', linewidth=1.2, width=0.6)
    ax.errorbar(bar_x, bar_means, yerr=[bar_err_low, bar_err_high],
                fmt='none', color='black', capsize=8, linewidth=2, zorder=5)

    for i, grp in enumerate(stats):
        ax.text(i, stats[grp]['mean'] + bar_err_high[i] + 0.02,
                f"{stats[grp]['mean']:.2f}",
                ha='center', fontsize=12, fontweight='bold', color=group_colors[grp])

    ax.set_xticks(bar_x)
    ax.set_xticklabels([f'{g}\n{var_name} (n={stats[g]["n"]})' for g in stats], fontsize=11)
    ax.set_ylabel('Mean time to 50% mass loss [Gyr]', fontsize=12)
    ax.set_title(f'Grouped by {var_name}', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA 2: agrupado por scaleoflastMM → correlación scaleoflastMM vs 75%mass
# ══════════════════════════════════════════════════════════════════════════════
var2 = 'rperi'
x2_raw = df_sat[var2].values

mask2 = ~np.isnan(x2_raw) & ~np.isnan(y_raw)
x2 = x2_raw[mask2]
y2 = y_raw[mask2]

q34_2, q67_2 = np.quantile(x2, 0.34), np.quantile(x2, 0.67)
cat2 = np.where(x2 < q34_2, 'Low',
        np.where(x2 > q67_2, 'High', 'Medium'))

r_p2, p_p2 = pearsonr(x2, y2)
r_s2, p_s2 = spearmanr(x2, y2)
r_k2, p_k2 = kendalltau(x2, y2)

stats2 = bootstrap_group_means(y2, cat2)

fig2, ax2 = plt.subplots(figsize=(8, 6))
plot_bar_comparison(ax2, stats2, var2)
fig2.text(0.5, 1.02,
          f'Pearson r={r_p2:.3f} | Spearman ρ={r_s2:.3f} | Kendall τ={r_k2:.3f}',
          ha='center', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'bars_{var2}_50%.pdf', dpi=300, bbox_inches='tight')
plt.show()

print(f"[{var2} vs 75%mass] Pearson r={r_p2:.4f} | Spearman ρ={r_s2:.4f} | Kendall τ={r_k2:.4f}")
for grp, s in stats2.items():
    print(f"  {grp}: mean={s['mean']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]")

from scipy.stats import binned_statistic_2d

x = df_sat['vperpinf'].values
y = df_sat['rperi'].values
var = 'snapperi'

vals_var = df_sat[var].values
q34 = np.quantile(vals_var, 0.34)
q67 = np.quantile(vals_var, 0.67)

cat = np.where(vals_var < q34, 'Low',
       np.where(vals_var > q67, 'High', 'Medium'))

r_pearson, p_pearson   = pearsonr(x, y)
r_spearman, p_spearman = spearmanr(x, y)
r_kendall, p_kendall   = kendalltau(x, y)

group_names = ['Low', 'Medium', 'High']
group_cmaps = {'Low': 'Blues', 'Medium': 'YlOrBr', 'High': 'Reds'}

fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharex=True, sharey=True)

n_bins_x = 20
n_bins_y = 20
x_edges = np.linspace(x.min(), x.max(), n_bins_x)
y_edges = np.linspace(y.min(), y.max(), n_bins_y)

for ax, grp in zip(axes, group_names):
    mask = cat == grp
    xg, yg = x[mask], y[mask]

    count, xe, ye, _ = binned_statistic_2d(
        xg, yg, yg, statistic='count', bins=[x_edges, y_edges]
    )

    im = ax.imshow(
        count.T, origin='lower',
        extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
        aspect='auto', cmap=group_cmaps[grp]
    )
    plt.colorbar(im, ax=ax, label='counts')

    ax.set_title(f'{grp} {var} (n={mask.sum()})', fontsize=12, fontweight='bold')
    ax.set_xlabel(r'$V_{\perp}$ at infall [vperpinf]', fontsize=11)

axes[0].set_ylabel('Radius at pericenter [rperi]', fontsize=13)

fig.text(0.5, 1.02,
         f'Pearson r = {r_pearson:.3f} | Spearman ρ = {r_spearman:.3f} | Kendall τ = {r_kendall:.3f}',
         ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('vperpinf_rperi_heatmap.pdf', dpi=300, bbox_inches='tight')
plt.show()

print(f"Pearson r:  {r_pearson:.4f} (p={p_pearson:.2e})")
print(f"Spearman ρ: {r_spearman:.4f} (p={p_spearman:.2e})")
print(f"Kendall τ:  {r_kendall:.4f} (p={p_kendall:.2e})")

styles = [
    {'color': 'steelblue',   'linestyle': '-',               'linewidth': 2},
    {'color': 'dodgerblue',  'linestyle': '--',              'linewidth': 1.5},
    {'color': 'royalblue',   'linestyle': '-.',              'linewidth': 1.5},
    {'color': 'darkblue',    'linestyle': ':',              'linewidth': 1.5},
    {'color': 'tomato',      'linestyle': '-',               'linewidth': 2},
    {'color': 'firebrick',   'linestyle': '--',              'linewidth': 1.5},
    {'color': 'salmon',      'linestyle': (0, (5, 2, 1, 2)), 'linewidth': 1.5},
    {'color': 'crimson',     'linestyle': ':', 'linewidth': 1.5},
]

arrow_offsets = [
    ( 0.3,  0.01), (-.8, -0.05), (-1,  0),(-1,  0),
    ( 0.3,  0.15), ( 0.3, 0),    (-0.5, -0.15), (-0.2, -0.55),
]
discrim= ['mratinf','vperpinf','peakmmean','fml_b4inf']
# ── figura principal ──────────────────────────────────────────────────────────
for dis in discrim:
    maskperiHigh = df[dis] > np.quantile(df[dis], 0.9)
    maskperiLow  = df[dis] < np.quantile(df[dis], 0.1)

    df_periLow  = df[maskperiLow].reset_index(drop=True)
    df_periHigh = df[maskperiHigh].reset_index(drop=True)
    satelitesLow = df_periLow['treeidsat'].unique()
    satelitesHigh = df_periHigh['treeidsat'].unique()
    import random

    # número disponibles
    sattt = len(satelitesLow)
    sathh = len(satelitesHigh)

    # cuántos quieres tomar de cada grupo (aquí 4 y 4)
    n_low = 4
    n_high = 4

    # función auxiliar: elige n índices únicos si es posible, si no, elige todos y luego rellena aleatoriamente sin repetir los ya usados
    def pick_unique_indices(total, n):
        if total == 0:
            return []
        if n <= total:
            return random.sample(range(total), n)
        # si n > total: tomar todos y luego añadir aleatorios que no repitan hasta completar
        picks = list(range(total))
        used = set(picks)
        while len(picks) < n:
            r = random.randrange(total)
            if r not in used:
                picks.append(r)
                used.add(r)
            else:
                # si todos ya usados (caso total==1 por ejemplo), permite repetir con probabilidad controlada
                picks.append(r)
        return picks

    low_idx = pick_unique_indices(sattt, n_low)
    high_idx = pick_unique_indices(sathh, n_high)

    # construir sat_ids protegiendo contra lista vacía
    sat_ids = []
    for i in low_idx:
        sat_ids.append(satelitesLow[i] if sattt > 0 else None)
    for i in high_idx:
        sat_ids.append(satelitesHigh[i] if sathh > 0 else None)

    # opcional: filtrar None en caso de grupos vacíos
    sat_ids = [s for s in sat_ids if s is not None]

    labels = [f'Low {dis} 1', f'Low {dis} 2', f'Low {dis} 3',f'Low {dis} 4',
          f'High {dis} 1', f'High {dis} 2', f'High {dis} 3',f'High {dis} 4']

    fig, ax = plt.subplots(figsize=(12, 6))

    snap_map = {
        '75%mass': 'q75snap_val',
        '50%mass': 'halfsnap_val',
        '25%mass': 'q25snap_val',
    }
    marker_map = {
        '75%mass': 'o',
        '50%mass': 'x',
        '25%mass': 'v',
    }

    # límites y umbral para flechas (coincide con ax.set_ylim)
    ax.set_yticks([0.25, 0.5, 0.75, 1])
    ax.set_ylim(0, 1.5)
    ymax_limit = 4

    for sat_id, style, label, offset in zip(sat_ids, styles, labels, arrow_offsets):
        sat = df[df['treeidsat'] == sat_id].sort_values('snaptkinfsnap')

        snapperiREAL = sat['snapperi'].iloc[0] - sat['snapinf'].iloc[0]
        snap_vals = {
            '75%mass': sat['75%mass'].iloc[0],
            '50%mass': sat['50%mass'].iloc[0],
            '25%mass': sat['25%mass'].iloc[0],
        }

        x = sat['snaptkinfsnap']
        y = sat['fdminf']

        # trazar la línea completa (aunque tenga valores > ylim)
        ax.plot(x, y, label=label, **style)

        # Si cualquier punto de la línea supera ymax_limit, dibujar flecha en el borde superior.
        above_mask = y > ymax_limit
        if above_mask.any():
            # tomar la primera x donde excede para colocar la flecha horizontalmente
            first_exceed_idx = np.where(above_mask)[0][0]
            x_exceed = x.iloc[first_exceed_idx]

            # convertir a coordenadas de ejes para anotar en el borde superior
            trans = ax.transData
            inv = ax.transAxes.inverted()
            ax_coord = inv.transform(trans.transform((x_exceed, ymax_limit)))
            ax_x = np.clip(ax_coord[0], 0.01, 0.99)

            ax.annotate('', xy=(ax_x, 0.995), xycoords='axes fraction',
                        xytext=(ax_x, 0.95), textcoords='axes fraction',
                        arrowprops=dict(arrowstyle='-|>', color=style['color'], linewidth=2),
                        zorder=6)

            # opcional: marcar el último punto dentro del límite

        # markers de percentiles: si el marcador supera el límite, dibujar flecha; si no, dibujar el marker
        for key, snap_val in snap_vals.items():
            if pd.isna(snap_val):
                continue
            fdminf_val = sat.iloc[(sat['snaptkinfsnap'] - snap_val).abs().argsort()[:1]]['fdminf'].values[0]
            if fdminf_val > ymax_limit:
                trans = ax.transData
                inv = ax.transAxes.inverted()
                ax_coord = inv.transform(trans.transform((snap_val, ymax_limit)))
                ax_x = np.clip(ax_coord[0], 0.01, 0.99)
                ax.annotate('', xy=(ax_x, 0.995), xycoords='axes fraction',
                            xytext=(ax_x, 0.95), textcoords='axes fraction',
                            arrowprops=dict(arrowstyle='-|>', color=style['color'], linewidth=2),
                            zorder=6)
            else:
                ax.scatter(snap_val, fdminf_val, color=style['color'], s=120, zorder=4,
                           marker=marker_map[key], linewidths=2)

        # peri marker (flecha si supera)
        fdminf_at_peri = sat.iloc[(sat['snaptkinfsnap'] - snapperiREAL).abs().argsort()[:1]]['fdminf'].values[0]
        if fdminf_at_peri > ymax_limit:
            trans = ax.transData
            inv = ax.transAxes.inverted()
            ax_coord = inv.transform(trans.transform((snapperiREAL, ymax_limit)))
            ax_x = np.clip(ax_coord[0], 0.01, 0.99)
            ax.annotate('', xy=(ax_x, 0.995), xycoords='axes fraction',
                        xytext=(ax_x, 0.95), textcoords='axes fraction',
                        arrowprops=dict(arrowstyle='-|>', color=style['color'], linewidth=2),
                        zorder=6)
        else:
            ax.scatter(snapperiREAL, fdminf_at_peri, color=style['color'], s=120, zorder=4,
                       marker='|', linewidths=2)

    ax.axhline(0.5,  color='black', linestyle=':', linewidth=0.9)
    ax.axhline(0.75, color='black', linestyle=':', linewidth=0.9)
    ax.axhline(0.25, color='black', linestyle=':', linewidth=0.9)
    ax.set_xlabel('Time since infall [snaptkinfsnap (Gyr)]', fontsize=13)
    ax.set_ylabel('Mass loss since infall [fdminf]', fontsize=13)
    ax.set_title(f'Líneas evolutivas (Discriminando {dis})', fontsize=13)
    ax.set_facecolor('#f0f0f0')
    ax.yaxis.grid(True, linestyle='--', color='white', linewidth=0.8)
    ax.set_axisbelow(True)

    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(f'evolutionary_styled_no_zoom2_{dis}_{low_idx}.pdf', dpi=300)
    plt.show()


x_raw = df_sat['rperi'].values
y_raw = df_sat['75%mass'].values
var   = 'fml_b4inf'

# ── filtrar filas donde x, y no sean NaN ──────────────────────────────────────
mask_valid = ~np.isnan(x_raw) & ~np.isnan(y_raw)
x = x_raw[mask_valid]
y = y_raw[mask_valid]

vals_var = df_sat[var].values[mask_valid]

print(f"Datos originales: {len(x_raw)} | Datos válidos: {len(x)} | Eliminados: {(~mask_valid).sum()}")

q34 = np.quantile(vals_var, 0.34)
q67 = np.quantile(vals_var, 0.67)

cat = np.where(vals_var < q34, 'Low',
       np.where(vals_var > q67, 'High', 'Medium'))

r_pearson, p_pearson   = pearsonr(x, y)
r_spearman, p_spearman = spearmanr(x, y)
r_kendall, p_kendall   = kendalltau(x, y)

group_names = ['Low', 'Medium', 'High']
group_cmaps = {'Low': 'Blues', 'Medium': 'YlOrBr', 'High': 'Reds'}

fig = plt.figure(figsize=(22, 6))

# Crear subplots con GridSpec para histogramas marginales
for idx, grp in enumerate(group_names):
    mask = cat == grp
    xg, yg = x[mask], y[mask]
    
    # GridSpec para cada grupo (KDE principal + histogramas)
    gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=fig.add_gridspec(1, 3)[idx],
                                          width_ratios=[4, 1], height_ratios=[1, 4],
                                          hspace=0.05, wspace=0.05)
    
    ax_main = fig.add_subplot(gs[1, 0])
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main)
    
    if len(xg) < 5:
        ax_main.text(0.5, 0.5, f'Insufficient data\nfor {grp}',
                    transform=ax_main.transAxes, ha='center', va='center', fontsize=14)
        ax_histx.axis('off')
        ax_histy.axis('off')
        continue
    
    # ── KDE 2D ────────────────────────────────────────────────────────────────
    x_grid = np.linspace(x.min(), x.max(), 200)
    y_grid = np.linspace(y.min(), y.max(), 200)
    XX, YY = np.meshgrid(x_grid, y_grid)
    positions = np.vstack([XX.ravel(), YY.ravel()])
    
    kde = gaussian_kde(np.vstack([xg, yg]), bw_method=0.25)
    density = kde(positions).reshape(XX.shape)
    
    cf = ax_main.contourf(XX, YY, density, levels=15, cmap=group_cmaps[grp], alpha=0.9)
    ax_main.contour(XX, YY, density, levels=15, colors='k', linewidths=0.3, alpha=0.4)
    
    plt.colorbar(cf, ax=ax_main, label='density', fraction=0.046, pad=0.04)
    
    ax_main.set_title(f'{grp} {var} (n={mask.sum()})', fontsize=16, fontweight='bold')
    ax_main.set_xlabel(r'Time to fall [snapinf]', fontsize=11)
    if idx == 0:
        ax_main.set_ylabel('Time to get to 75% mass', fontsize=11)
    
    # ── Bootstrap para obtener media y CI95% ──────────────────────────────────
    # X
    def mean_func_x(data, axis=0):
        return np.mean(data, axis=axis)
    
    rng_x = np.random.default_rng()
    res_x = bootstrap((xg,), mean_func_x, n_resamples=10000, random_state=rng_x, 
                      confidence_level=0.95, method='percentile')
    mean_x = np.mean(xg)
    ci_x_low, ci_x_high = res_x.confidence_interval
    
    # Y
    def mean_func_y(data, axis=0):
        return np.mean(data, axis=axis)
    
    rng_y = np.random.default_rng()
    res_y = bootstrap((yg,), mean_func_y, n_resamples=10000, random_state=rng_y,
                      confidence_level=0.95, method='percentile')
    mean_y = np.mean(yg)
    ci_y_low, ci_y_high = res_y.confidence_interval
    
    # ── Histograma X (superior) ───────────────────────────────────────────────
    ax_histx.hist(xg, bins=30, color=plt.cm.get_cmap(group_cmaps[grp])(0.7), 
                  alpha=0.7, edgecolor='k', linewidth=0.5)
    ax_histx.axvline(mean_x, color='red', linestyle='-', linewidth=3, label=f'Mean = {mean_x:.2f}')
    ax_histx.axvline(ci_x_low, color='darkred', linestyle='--', linewidth=2.5, alpha=0.8, 
                     label=f'CI95% = [{ci_x_low:.2f}, {ci_x_high:.2f}]')
    ax_histx.axvline(ci_x_high, color='darkred', linestyle='--', linewidth=2.5, alpha=0.8)
    ax_histx.legend(loc='upper right', fontsize=9)
    ax_histx.set_ylabel('Count', fontsize=10)
    ax_histx.tick_params(labelbottom=False)
    
    # ── Histograma Y (derecha) ────────────────────────────────────────────────
    ax_histy.hist(yg, bins=30, orientation='horizontal', 
                  color=plt.cm.get_cmap(group_cmaps[grp])(0.7),
                  alpha=0.7, edgecolor='k', linewidth=0.5)
    ax_histy.axhline(mean_y, color='red', linestyle='-', linewidth=3, label=f'Mean = {mean_y:.2f}')
    ax_histy.axhline(ci_y_low, color='darkred', linestyle='--', linewidth=2.5, alpha=0.8,
                     label=f'CI95% = [{ci_y_low:.2f}, {ci_y_high:.2f}]')
    ax_histy.axhline(ci_y_high, color='darkred', linestyle='--', linewidth=2.5, alpha=0.8)
    ax_histy.legend(loc='upper right', fontsize=9)
    ax_histy.set_xlabel('Count', fontsize=10)
    ax_histy.tick_params(labelleft=False)

plt.savefig('try-kde_topo.pdf', dpi=300, bbox_inches='tight')
plt.show()

from scipy.stats import gaussian_kde, pearsonr, spearmanr, kendalltau

x = df_sat['snapinf'].values
y = df_sat['mclinf'].values
var = 'mratinf'

vals_var = df_sat[var].values
q34 = np.quantile(vals_var, 0.34)
q67 = np.quantile(vals_var, 0.67)

cat = np.where(vals_var < q34, 'Low',
       np.where(vals_var > q67, 'High', 'Medium'))


group_names  = ['Low', 'Medium', 'High']
group_cmaps  = {'Low': 'Blues', 'Medium': 'YlOrBr', 'High': 'Reds'}
group_colors = {'Low': 'steelblue', 'Medium': '#B9B84E', 'High': 'tomato'}

fig = plt.figure(figsize=(20, 13))
gs  = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.25)

x_grid = np.linspace(x.min(), x.max(), 200)
y_grid = np.linspace(y.min(), y.max(), 200)
XX, YY = np.meshgrid(x_grid, y_grid)
positions = np.vstack([XX.ravel(), YY.ravel()])

ax_combined = fig.add_subplot(gs[1, :])
max_points = {}

for i, grp in enumerate(group_names):
    ax = fig.add_subplot(gs[0, i])
    mask = cat == grp
    xg, yg = x[mask], y[mask]

    kde = gaussian_kde(np.vstack([xg, yg]), bw_method=0.25)
    density = kde(positions).reshape(XX.shape)

    max_idx = np.unravel_index(np.argmax(density), density.shape)
    max_x, max_y = XX[max_idx], YY[max_idx]
    max_points[grp] = (max_x, max_y)

    ax.plot(max_x, max_y, marker='*', markersize=20,
            color='gold', markeredgecolor='black', markeredgewidth=1.5, zorder=6)
    ax.annotate('High density', xy=(max_x, max_y), xytext=(max_x + 7.5, max_y),
                textcoords='offset points', fontsize=9, color='black', fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    cf = ax.contourf(XX, YY, density, levels=15, cmap=group_cmaps[grp], alpha=0.9)
    ax.contour(XX, YY, density, levels=15, colors='k', linewidths=0.3, alpha=0.4)
    ax.scatter(xg, yg, s=4, color='white', edgecolor='black',
               linewidths=0.2, alpha=0.2, zorder=5)
    plt.colorbar(cf, ax=ax, label='density')

    ax.set_title(f'{grp} {var} (n={mask.sum()})', fontsize=16, fontweight='bold')
    ax.set_xlabel(r'Time to fall [snapinf]', fontsize=11)
    ax.set_ylim(13, y.max())
    if i == 0:
        ax.set_ylabel('Mass of the cluster [mclinf]', fontsize=12)

    ax_combined.contourf(XX, YY, density, levels=15, cmap=group_cmaps[grp], alpha=0.15)
    ax_combined.contour(XX, YY, density, levels=6, colors=group_colors[grp],
                         linewidths=1, alpha=0.5)

for grp, (mx, my) in max_points.items():
    ax_combined.plot(mx, my, marker='*', markersize=25,
                     color=group_colors[grp], markeredgecolor='black',
                     markeredgewidth=1.5, zorder=6,
                     label=f'{grp} center ({mx:.2f}, {my:.2f})')

ax_combined.set_xlabel(r'Time to fall [snapinf]', fontsize=13)
ax_combined.set_ylabel('Mass of the cluster [mclinf]', fontsize=13)
ax_combined.set_ylim(13, y.max())
ax_combined.set_title('Combined — density peak comparison', fontsize=16, fontweight='bold')
ax_combined.legend(fontsize=11, loc='best')

fig.text(0.5, 1.01,
         f'Pearson r = {r_pearson:.3f} | Spearman ρ = {r_spearman:.3f} | Kendall τ = {r_kendall:.3f}',
         ha='center', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig('snapinf_mclinf_kde_topo_combined.pdf', dpi=300, bbox_inches='tight')
plt.show()

for grp, (mx, my) in max_points.items():
    print(f"{grp} center: ({mx:.3f}, {my:.3f})")

import plotly.graph_objs as go
import numpy as np
from scipy.stats import gaussian_kde
import plotly.io as pio

pio.renderers.default = 'browser'
xname='rperi'
yname='75%mass'
zname='mratinf'

x_raw = df_sat[xname].values
y_raw = df_sat[yname].values

z_raw = df_sat[zname].values

mask_valid = ~np.isnan(x_raw) & ~np.isnan(y_raw) & ~np.isnan(z_raw)
x = x_raw[mask_valid]
y = y_raw[mask_valid]
z = z_raw[mask_valid]

print(f"Datos originales: {len(x_raw)} | Datos válidos: {len(x)} | Eliminados: {(~mask_valid).sum()}")
print()
# ── KDE 3D en una grilla ────────────────────────────────────────────────────
n_grid = 30  # resolución de la grilla (más alto = más lento)
x_grid = np.linspace(x.min(), x.max(), n_grid)
y_grid = np.linspace(y.min(), y.max(), n_grid)
z_grid = np.linspace(z.min(), z.max(), n_grid)

XX, YY, ZZ = np.meshgrid(x_grid, y_grid, z_grid, indexing='ij')
positions = np.vstack([XX.ravel(), YY.ravel(), ZZ.ravel()])

kde = gaussian_kde(np.vstack([x, y, z]), bw_method=0.3)
density = kde(positions).reshape(XX.shape)

# ── Isosurface: muestra "cascarones" de densidad constante ────────────────────
fig = go.Figure(data=go.Isosurface(
    x=XX.flatten(),
    y=YY.flatten(),
    z=ZZ.flatten(),
    value=density.flatten(),
    isomin=density.max() * 0.05,   # nivel mínimo del contorno
    isomax=density.max() * 0.9,    # nivel máximo del contorno
    surface_count=30,               # cuántas "capas" de contorno mostrar
    colorscale='Viridis',
    opacity=0.2,
    caps=dict(x_show=False, y_show=False, z_show=False)
))

# ── puntos originales superpuestos ─────────────────────────────────────────────
fig.add_trace(go.Scatter3d(
    x=x, y=y, z=z,
    mode='markers',
    marker=dict(size=2, color='white', opacity=0.4,
                line=dict(color='black', width=0.2)),
    name='data points'
))

fig.update_layout(
    margin=dict(l=0, r=0, b=0, t=30),
    title=f'{xname} vs {yname} vs {zname}',
    scene=dict(
        xaxis_title=xname,
        yaxis_title=yname,
        zaxis_title=zname,
        aspectmode='cube',
    )
)

fig.show()

x_raw = df_sat['scaleoflastMM'].values
y_raw = df_sat['btoa'].values
var   = 'conc'

mask_valid = ~np.isnan(x_raw) & ~np.isnan(y_raw)
x = x_raw[mask_valid]
y = y_raw[mask_valid]
vals_var = df_sat[var].values[mask_valid]

print(f"Datos originales: {len(x_raw)} | Datos válidos: {len(x)} | Eliminados: {(~mask_valid).sum()}")

n_unique_x = len(np.unique(x))
n_unique_y = len(np.unique(y))
is_cluster_var = (n_unique_x <= 44) or (n_unique_y <= 44)

n_bins = 10 if is_cluster_var else 30
contour_alpha = 0.35 if is_cluster_var else 0.85

q34 = np.quantile(vals_var, 0.34)
q67 = np.quantile(vals_var, 0.67)

cat = np.where(vals_var < q34, 'Low',
       np.where(vals_var > q67, 'High', 'Medium'))

group_names  = ['Low', 'High']
group_colors = {'Low': 'steelblue', 'High': 'tomato'}

fig = plt.figure(figsize=(11, 9))

x_grid = np.linspace(x.min(), x.max(), 200)
y_grid = np.linspace(y.min(), y.max(), 200)
XX, YY = np.meshgrid(x_grid, y_grid)
positions = np.vstack([XX.ravel(), YY.ravel()])

gs = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                        hspace=0.05, wspace=0.05)

ax_main  = fig.add_subplot(gs[1, 0])
ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_main)
ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main)

# ── scatter de TODOS los puntos, sin color por grupo ───────────────────────────
ax_main.scatter(x, y, s=14, color='gray', edgecolor='black',
                 linewidths=0.3, alpha=0.4, zorder=2)

for grp in group_names:
    mask = cat == grp
    xg, yg = x[mask], y[mask]
    color = group_colors[grp]

    if len(xg) < 5:
        continue

    kde = gaussian_kde(np.vstack([xg, yg]), bw_method=0.25)
    density = kde(positions).reshape(XX.shape)
    ax_main.contour(XX, YY, density, levels=4, colors=color,
                    linewidths=1.3, alpha=contour_alpha, zorder=3)

    rng = np.random.default_rng()

    res_x = bootstrap((xg,), np.mean, n_resamples=10000, random_state=rng,
                       confidence_level=0.95, method='percentile')
    mean_x = np.mean(xg)
    ci_x_low, ci_x_high = res_x.confidence_interval

    res_y = bootstrap((yg,), np.mean, n_resamples=10000, random_state=rng,
                       confidence_level=0.95, method='percentile')
    mean_y = np.mean(yg)
    ci_y_low, ci_y_high = res_y.confidence_interval

    ax_main.plot(mean_x, mean_y, marker='*', markersize=22,
                 color=color, markeredgecolor='black', markeredgewidth=1.3, zorder=6,
                 label=f'{grp} mean ({mean_x:.2f}, {mean_y:.2f})')
    # ── histograma X: relleno + step + KDE, con density ───────────────────────
    counts_x, bins_x = np.histogram(xg, bins=n_bins, density=True)
    bin_widths_x = np.diff(bins_x)

    ax_histx.bar(bins_x[:-1], counts_x, width=bin_widths_x, align='edge',
                 color=color, alpha=0.05, edgecolor='none', zorder=9)

    hist_step_x = np.append(counts_x, counts_x[-1])
    ax_histx.step(bins_x, hist_step_x, where='post', color=color,
                  alpha=0.4, linewidth=2, zorder=10)

    if len(xg) > 5:
        kde_x = gaussian_kde(xg, bw_method=0.3)
        x_kde_range = np.linspace(xg.min(), xg.max(), 300)
        ax_histx.plot(x_kde_range, kde_x(x_kde_range), color=color,
                      linewidth=2.5, linestyle='--', alpha=0.75, zorder=9)

    ax_histx.axvline(mean_x, color=color, linestyle='-', linewidth=2.5, zorder=5)
    ax_histx.axvspan(ci_x_low, ci_x_high, color=color, alpha=0.2, zorder=4)

    # ── histograma Y: relleno + step + KDE, con density ────────────────────────
    counts_y, bins_y = np.histogram(yg, bins=n_bins, density=True)
    bin_widths_y = np.diff(bins_y)

    ax_histy.barh(bins_y[:-1], counts_y, height=bin_widths_y, align='edge',
                  color=color, alpha=0.05, edgecolor='none', zorder=9)

    hist_step_y = np.append(counts_y, counts_y[-1])
    ax_histy.step(hist_step_y, bins_y, where='post', color=color,
                  alpha=0.4, linewidth=2, zorder=10)

    if len(yg) > 5:
        kde_y = gaussian_kde(yg, bw_method=0.3)
        y_kde_range = np.linspace(yg.min(), yg.max(), 300)
        ax_histy.plot(kde_y(y_kde_range), y_kde_range, color=color,
                      linewidth=2.5, linestyle='--', alpha=0.75, zorder=9)

    ax_histy.axhline(mean_y, color=color, linestyle='-', linewidth=2.5, zorder=5)
    ax_histy.axhspan(ci_y_low, ci_y_high, color=color, alpha=0.2, zorder=4)

ax_main.set_xlabel('Last merged [scaleoflastMM]', fontsize=12, labelpad=28)
ax_main.set_ylabel('Width [btoa]', fontsize=12, labelpad=38)
ax_main.legend(fontsize=10, loc='best')
ax_histx.set_title(f'{var}: Low vs High', fontsize=14, fontweight='bold')

ax_histx.set_ylabel('Count', fontsize=10)
ax_histx.tick_params(labelbottom=False)

ax_histy.set_xlabel('Count', fontsize=10)
ax_histy.tick_params(labelleft=False)

fig.canvas.draw()

pos = ax_main.get_position()
icon_x = pos.x0 - 0.085
icon_y_mid = pos.y0 + pos.height / 2
icon_gap = pos.height * 0.3

icon_w, icon_h_circle = 0.08, 0.08
icon_h_disk = 0.012

ax_circle = fig.add_axes([icon_x, icon_y_mid - icon_h_circle/2, icon_w, icon_h_circle])
ax_circle.add_patch(Ellipse((0.5, 0.5), 0.9, 0.9, facecolor='gray', edgecolor='black', linewidth=1))
ax_circle.set_xlim(0, 1); ax_circle.set_ylim(0, 1)
ax_circle.axis('off')

ax_disk_top = fig.add_axes([icon_x, icon_y_mid + icon_gap - icon_h_disk/2, icon_w, icon_h_disk])
ax_disk_top.add_patch(Ellipse((0.5, 0.5), 0.95, 0.95, facecolor='gray', edgecolor='black', linewidth=1))
ax_disk_top.set_xlim(0, 1); ax_disk_top.set_ylim(0, 1)
ax_disk_top.axis('off')

ax_disk_bot = fig.add_axes([icon_x+0.01, icon_y_mid - icon_gap - icon_h_disk/2-.04, icon_w-.015, icon_h_disk+.07])
ax_disk_bot.add_patch(Ellipse((0.5, 0.5), 0.2, 0.95, facecolor='gray', edgecolor='black', linewidth=1))
ax_disk_bot.set_xlim(0, 1); ax_disk_bot.set_ylim(0, 1)
ax_disk_bot.axis('off')

label_y = pos.y0 + 0.05
fig.text(pos.x0 + 0.02, label_y, 'merged early', fontsize=30,
          ha='left', va='top', style='italic', color='dimgray')
fig.text(pos.x0 + pos.width - 0.02, label_y, 'merged late', fontsize=30,
          ha='right', va='top', style='italic', color='dimgray')

plt.savefig('scaleoflastMM_btoa_combined_annotated.png', dpi=300, bbox_inches='tight')
plt.show()

from scipy.stats import gaussian_kde, bootstrap, ks_2samp
import matplotlib.gridspec as gridspec
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

os.makedirs('discriminant_plots', exist_ok=True)

xvar_labels = {
    'mratInf1'       : 'Mass Ratio (Satellite / Cluster) at Infall',
    'vperpinf'       : 'Perpendicular Velocity at Infall',
    'vradinf'        : 'Radial Velocity at Infall',
    'vtotinf'        : 'Total Velocity at Infall',
    'rperi'          : 'Pericenter Distance',
    'massinf'        : 'Satellite Mass at Infall [log$_{10}$]',
    'mclinf'         : 'Cluster Mass at Infall [log$_{10}$]',
    'conc'           : 'Halo Concentration',
    'btoa'           : 'Cluster Shape (b/a Ratio)',
    'SpinBullock'    : 'Cluster Spin (Bullock Parameter)',
    'scaleoflastMM'  : 'Scale Factor of Last Major Merger',
    'snapinf'        : 'Time of Infall [Gyr]',
    'pkmsnap'        : 'Peak Mass Snapshot',
    'peakmmean'      : 'Peak Mean Mass',
    'nsats'          : 'Number of Satellites in Cluster',
    'fdminf'         : 'DM Mass Fraction at Infall',
    'fml_b4inf'      : 'Mass Loss Fraction Before Infall',
    'tlookback_peri' : 'Lookback Time at Pericenter',
}

group_names  = ['Low', 'High']
group_colors = {'Low': 'steelblue', 'High': 'tomato'}

default_style_base = {
    'bg_color'    : 'white',
    'title_color' : 'black',
    'fig_facecolor': 'white',
    'text_color'  : 'black',
    'grid_color'  : '#cccccc',
}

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
    return gap  # <-- devolvemos el gap para usarlo como criterio de guardado


def format_ks(stat, pval):
    sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'n.s.'
    return f'D={stat:.3f} (p={pval:.1e}) {sig}'


def make_discriminant_plot(xvar, yvar, var, df_sat, var_styles=None, mass='75', peri='',
                            q_low=0.35, q_high=0.65, save_dir='discriminant_plots',
                            ks_threshold=0.15):
    """Genera el grafico de discriminacion Low/High para una variable `var`.
    Solo guarda si delta_y > 0 o si algun D del KS test supera ks_threshold."""

    var_styles = var_styles or {}
    xlabel_text = xvar_labels.get(xvar, xvar)

    if var not in df_sat.columns:
        print(f"[SKIP] {var}: no está en df_sat")
        return None

    x_raw = df_sat[xvar].values
    y_raw = df_sat[yvar].values
    mask_valid = ~np.isnan(x_raw) & ~np.isnan(y_raw)
    x = x_raw[mask_valid]
    y = y_raw[mask_valid]

    vals_var_raw = df_sat[var].values
    vals_var = vals_var_raw[mask_valid]

    valid_var_mask = ~np.isnan(vals_var)
    if valid_var_mask.sum() < 20:
        print(f"[SKIP] {var}: muy pocos datos válidos ({valid_var_mask.sum()})")
        return None
    if np.nanstd(vals_var) == 0:
        print(f"[SKIP] {var}: varianza cero")
        return None

    x_v, y_v, vals_var_v = x[valid_var_mask], y[valid_var_mask], vals_var[valid_var_mask]

    n_valid_total = len(x_v)
    low_data = n_valid_total < 400

    n_bins = 15 if low_data else 23
    contour_alpha = 0.1 if low_data else 0.85
    show_scatter = low_data

    q34 = np.quantile(vals_var_v, q_low)
    q67 = np.quantile(vals_var_v, q_high)

    cat = np.where(vals_var_v < q34, 'Low',
           np.where(vals_var_v > q67, 'High', 'Medium'))

    style_raw = var_styles.get(var, default_style_base)
    style = {**default_style_base, **style_raw}
    if 'title' not in style:
        style['title'] = f'{var}: Low vs High'

    fig = plt.figure(figsize=(11, 9), facecolor=style['fig_facecolor'])

    x_grid = np.linspace(x_v.min(), x_v.max(), 200)
    y_grid = np.linspace(y_v.min(), y_v.max(), 200)
    XX, YY = np.meshgrid(x_grid, y_grid)
    positions = np.vstack([XX.ravel(), YY.ravel()])

    gs = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
                            hspace=0.05, wspace=0.05)

    ax_main  = fig.add_subplot(gs[1, 0])
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main)

    for ax in [ax_main, ax_histx, ax_histy]:
        ax.set_facecolor(style['bg_color'])
        ax.tick_params(colors=style['text_color'])
        for spine in ax.spines.values():
            spine.set_color(style['text_color'])
        ax.grid(True, color=style['grid_color'], linewidth=0.5, alpha=0.6)

    stats = {}
    raw_vals = {}

    _, bins_x_shared = np.histogram(x_v, bins=n_bins)
    _, bins_y_shared = np.histogram(y_v, bins=n_bins)

    for grp in group_names:
        mask = cat == grp
        xg, yg = x_v[mask], y_v[mask]
        color = group_colors[grp]

        if len(xg) < 5:
            continue

        raw_vals[grp] = {'x': xg, 'y': yg}

        try:
            kde = gaussian_kde(np.vstack([xg, yg]), bw_method=0.25)
            density = kde(positions).reshape(XX.shape)
            ax_main.contour(XX, YY, density, levels=4, colors=color, linewidths=1.3, alpha=contour_alpha)
        except Exception as e:
            print(f"  [WARN] KDE fallo para {var}/{grp}: {e}")

        if show_scatter:
            ax_main.scatter(xg, yg, s=22, color=color, edgecolor=style['text_color'],
                             linewidths=0.4, alpha=0.75, zorder=5)

        rng = np.random.default_rng()

        res_x = bootstrap((xg,), np.median, n_resamples=10000, random_state=rng,
                           confidence_level=0.95, method='percentile')
        mean_x = np.median(xg)
        ci_x_low, ci_x_high = res_x.confidence_interval

        res_y = bootstrap((yg,), np.median, n_resamples=10000, random_state=rng,
                           confidence_level=0.95, method='percentile')
        mean_y = np.median(yg)
        ci_y_low, ci_y_high = res_y.confidence_interval

        stats[grp] = {
            'mean_x': mean_x, 'ci_x_low': ci_x_low, 'ci_x_high': ci_x_high,
            'mean_y': mean_y, 'ci_y_low': ci_y_low, 'ci_y_high': ci_y_high,
            'color': color,
        }

        ax_main.plot(mean_x, mean_y, marker='*', markersize=22,
                     color=color, markeredgecolor=style['text_color'], markeredgewidth=1.3, zorder=6,
                     label=f'{grp} median ({mean_x:.2f}, {mean_y:.2f})')

        ax_histx.hist(xg, bins=bins_x_shared, density=True,
                      histtype='step', color=color, linewidth=1.8)
        ax_histx.axvline(mean_x, color=color, linestyle='-', linewidth=2.5, zorder=5)
        ax_histx.axvspan(ci_x_low, ci_x_high, color=color, alpha=0.2, zorder=4)

        ax_histy.hist(yg, bins=bins_y_shared, density=True, orientation='horizontal',
                      histtype='step', color=color, linewidth=1.8)
        ax_histy.axhline(mean_y, color=color, linestyle='-', linewidth=2.5, zorder=5)
        ax_histy.axhspan(ci_y_low, ci_y_high, color=color, alpha=0.2, zorder=4)

    delta_y = None
    if 'Low' in stats and 'High' in stats:
        draw_delta_indicator(ax_histx, stats['Low'], stats['High'],
                              'mean_x', 'ci_x_low', 'ci_x_high', orientation='horizontal')
        delta_y = draw_delta_indicator(ax_histy, stats['Low'], stats['High'],
                                        'mean_y', 'ci_y_low', 'ci_y_high', orientation='vertical')

    ks_stat_x = ks_stat_y = 0.0
    if 'Low' in raw_vals and 'High' in raw_vals:
        ks_stat_x, ks_p_x = ks_2samp(raw_vals['Low']['x'], raw_vals['High']['x'])
        ks_stat_y, ks_p_y = ks_2samp(raw_vals['Low']['y'], raw_vals['High']['y'])

        print(f"[{var}] KS X: D={ks_stat_x:.4f} p={ks_p_x:.2e} | KS Y: D={ks_stat_y:.4f} p={ks_p_y:.2e} | delta_y={delta_y}")

        ks_text_x = f'KS: {format_ks(ks_stat_x, ks_p_x)}'
        ks_text_y = f'KS: {format_ks(ks_stat_y, ks_p_y)}'

        ax_histx.text(0.7, 0.92, ks_text_x, transform=ax_histx.transAxes,
                      fontsize=11, color=style['text_color'], fontweight='bold',
                      ha='left', va='top',
                      bbox=dict(facecolor=style['bg_color'], edgecolor=style['text_color'],
                                alpha=0.7, boxstyle='round,pad=0.3'))

        ax_histy.text(0.9, 0.6, ks_text_y, transform=ax_histy.transAxes,
                      fontsize=11, color=style['text_color'], fontweight='bold',
                      ha='center', va='bottom', rotation=90,
                      bbox=dict(facecolor=style['bg_color'], edgecolor=style['text_color'],
                                alpha=0.7, boxstyle='round,pad=0.3'))

        n_low  = len(raw_vals['Low']['x'])
        n_high = len(raw_vals['High']['x'])
        count_text = f'Low n = {n_low}\nHigh n = {n_high}'

        ax_main.text(0.98, 0.98, count_text,
                     transform=ax_main.transAxes,
                     fontsize=12, fontweight='bold', color=style['text_color'],
                     ha='right', va='top', zorder=12,
                     bbox=dict(facecolor=style['bg_color'], edgecolor=style['text_color'],
                               alpha=0.75, boxstyle='round,pad=0.4'))

    ax_main.set_xlabel(xlabel_text, fontsize=18, color=style['text_color'])
    ax_main.set_ylabel(f'Time to get to {mass}% mass', fontsize=18, color=style['text_color'])

    legend = ax_main.legend(fontsize=10, loc='best', facecolor=style['bg_color'],
                             edgecolor=style['text_color'])
    for text in legend.get_texts():
        text.set_color(style['text_color'])

    ax_histx.set_title(style['title'], fontsize=24, fontweight='bold', color=style['title_color'])
    ax_histx.set_ylabel('Density', fontsize=20, color=style['text_color'])
    ax_histx.tick_params(labelbottom=False)

    ax_histy.set_xlabel('Density', fontsize=20, color=style['text_color'])
    ax_histy.tick_params(labelleft=False)

    # ── criterio de guardado ────────────────────────────────────────────────────
    should_save = (delta_y is not None and delta_y > 0) or \
                   (ks_stat_x > ks_threshold) or (ks_stat_y > ks_threshold)

    if should_save:
        outpath = f'{save_dir}/{xvar}_{mass}{peri}mass_{var}_combined.png'
        plt.savefig(outpath, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"  [SAVED] {outpath}")
    else:
        print(f"  [DISCARDED] {var} — no cumple criterio (delta_y={delta_y}, ks_x={ks_stat_x:.3f}, ks_y={ks_stat_y:.3f})")

    plt.close(fig)
    return should_save


# ══════════════════════════════════════════════════════════════════════════════
# ── loop principal: iterar sobre todas las variables de df_sat ────────────────
# ══════════════════════════════════════════════════════════════════════════════
xvar = 'mclinf'
mass = '75'
peri = 'peri'
yvar = mass + '%mass' + peri

exclude_cols = {xvar, yvar, 'treeidsat', 'treeidhost'}

candidate_vars = [
    col for col in df_sat.columns
    if col not in exclude_cols
    and pd.api.types.is_numeric_dtype(df_sat[col])
]

print(f"Variables a procesar: {len(candidate_vars)}\n")

saved_count = 0
for var in candidate_vars:
    try:
        saved = make_discriminant_plot(xvar, yvar, var, df_sat,
                                       var_styles=var_styles, mass=mass, peri=peri)
        if saved:
            saved_count += 1
    except Exception as e:
        print(f"[ERROR] {var}: {e}")

print(f"\nTotal guardadas: {saved_count} / {len(candidate_vars)}")

import matplotlib.pyplot as plt


from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt
import matplotlib.cm as cm

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
ax_high = axes[0]
ax_low  = axes[1]

# ── satelites que SÍ tienen un valor valido en 75%mass ─────────────────────────
sats_with_75mass = dfFULL.loc[dfFULL['75%mass'].notna(), 'treeidsat'].unique()
print(f"Satelites con 75%mass valido: {len(sats_with_75mass)}")

# ══════════════════════════════════════════════════════════════════════════════
# ── PANEL IZQUIERDO: Top 5% (satelites con mayor peakmmean) ────────────────────
# ══════════════════════════════════════════════════════════════════════════════
outlier_sats = dfFULL.loc[dfFULL['fdminf'] > 1.5, 'treeidsat'].unique()
fml_sats     = dfFULL.loc[dfFULL['peakmmean'] > 13.1, 'treeidsat'].unique()

q_low, q_high = 0.9, 1.0
label_high = 'Top 5%'

sat_vals = dfFULL.groupby('treeidsat')['peakmmean'].first()

val_low  = sat_vals.quantile(q_low)
val_high = sat_vals.quantile(q_high)

mask_group_high = (sat_vals >= val_low) & (sat_vals <= val_high)
group_sat_ids_high = sat_vals[mask_group_high].index

# ── filtro combinado: outlier + fml + tiene 75%mass ────────────────────────────
group_sat_ids_high = [
    sid for sid in group_sat_ids_high
    if sid in outlier_sats and sid in fml_sats and sid in sats_with_75mass
]

n_sats_high = len(group_sat_ids_high)
print(f"Satelites HIGH (con 75%mass): {n_sats_high}")

cmap_high = cm.get_cmap('tab20', max(n_sats_high, 1))
colors_high = [cmap_high(i) for i in range(n_sats_high)]
linestyles = ['-', '--', '-.', ':'] * (max(n_sats_high, 4) // 4 + 1)

sat_color_map = {}

for i, sat_id in enumerate(group_sat_ids_high):
    sat = dfFULL[dfFULL['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
    color = colors_high[i]
    ls = linestyles[i]
    sat_color_map[sat_id] = {'color': color, 'group': 'high'}
    fml = sat.iloc[0, sat.columns.get_loc('fml_b4inf')]  
    ax_high.plot(sat['snaptkinfsnap'], sat['fdminf'],
                 color=color, alpha=0.8, linewidth=1.3, linestyle=ls,
                 rasterized=True, label=f'sat {i+1}, Fraction lost {fml*100:.1f}%')

    idx_max = sat['fdminf'].idxmax()
    x_max = sat.loc[idx_max, 'snaptkinfsnap']
    y_max = sat.loc[idx_max, 'fdminf']
    peakmmean_val = dfFULL.loc[dfFULL['treeidsat'] == sat_id, 'peakmmean'].iloc[0]

    ax_high.scatter(x_max, y_max, color=color, s=200, zorder=5,
                     edgecolor='black', linewidths=0.5, label=f'Highest mass {i+1}')
    ax_high.text(x_max, y_max+.1*i, f'  {peakmmean_val:.2f} $\\log[M\\odot]$',
                 color=color, fontsize=23, fontweight='bold',
                 ha='left', va='bottom', zorder=6)

ax_high.tick_params(labelsize=12)
ax_high.set_xlabel('Time since infall', fontsize=16)
ax_high.set_xlim(-8,3.6)
ax_high.set_title(f'Highest {n_sats_high} satellites\' peak mass', fontsize=20, fontweight='bold')
ax_high.set_ylabel('% of mass since infall', fontsize=16)
ax_high.legend(fontsize=20, loc='upper left', ncol=1, framealpha=0.8)

# ══════════════════════════════════════════════════════════════════════════════
# ── PANEL DERECHO: Lowest 4 satelites' peak mass ───────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
n_lowest = 4

# ── filtrar sat_vals para dejar solo los que tienen 75%mass antes de ordenar ──
sat_vals_filtered = sat_vals[sat_vals.index.isin(sats_with_75mass)]
sat_vals_sorted = sat_vals_filtered.sort_values(ascending=True)
group_sat_ids_low = list(sat_vals_sorted.index[:n_lowest])

n_sats_low = len(group_sat_ids_low)
print(f"Satelites LOW (con 75%mass): {n_sats_low} -> {group_sat_ids_low}")
cmap_low_name = 'plasma'  # <-- cambia aquí el colormap para el grupo LOW
cmap_low = cm.get_cmap(cmap_low_name, max(n_sats_low, 1))
colors_low = [cmap_low(i) for i in range(n_sats_low)]

for i, sat_id in enumerate(group_sat_ids_low):
    sat = dfFULL[dfFULL['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
    color = colors_low[i]
    ls = linestyles[i % len(linestyles)]
    sat_color_map[sat_id] = {'color': color, 'group': 'low'}
    fml = sat.iloc[0, sat.columns.get_loc('fml_b4inf')]

    ax_low.plot(sat['snaptkinfsnap'], sat['fdminf'],
                color=color, alpha=0.8, linewidth=1.3, linestyle=ls,
                rasterized=True, label=f'satellite {i+1}, Fraction lost {fml*100:.1f}%')
    idx_max = sat['fdminf'].idxmax()
    x_max = sat.loc[idx_max, 'snaptkinfsnap']
    y_max = sat.loc[idx_max, 'fdminf']
    peakmmean_val = dfFULL.loc[dfFULL['treeidsat'] == sat_id, 'peakmmean'].iloc[0]

    ax_low.scatter(x_max, y_max-0.016*i, color=color, s=420, zorder=5,alpha=0.8,
                    edgecolor='black', linewidths=0.5, label=f'Highest mass {i+1}')
    ax_low.text(x_max, y_max-0.021*i, f'  {peakmmean_val:.2f} $\\log[M\\odot]$',
                color=color, fontsize=23, fontweight='bold',
                ha='left', va='bottom', zorder=6)

ax_low.tick_params(labelsize=12)
ax_low.set_xlabel('Time since infall', fontsize=16)
ax_low.set_xlim(-2,2)
ax_low.set_ylim(.6,1.01)
ax_low.set_title(f'Lowest {n_sats_low} satellites\' peak mass', fontsize=20, fontweight='bold')
ax_low.set_ylabel('% of mass since infall', fontsize=16)
ax_low.legend(fontsize=20, loc='lower left', framealpha=0.8)

plt.tight_layout()
plt.savefig('data_high_low_peakmass_full.png', dpi=300)
plt.show()

print("\nsat_color_map guardado, listo para usar en el contour plot:")
for sid, info in sat_color_map.items():
    print(f"  {sid}: {info['group']} -> {info['color']}")

from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt
import matplotlib.cm as cm

plt.style.use('dark_background')

fig, ax = plt.subplots(figsize=(12, 8))

n_sats = len(group_sat_ids_high)
cmap_high_name = 'plasma'  # <-- cambia aquí el colormap para el grupo LOW
cmap_high = cm.get_cmap(cmap_high_name, max(n_sats, 1))
colors = [cmap_high(i) for i in range(n_sats)]

for i, sat_id in enumerate(group_sat_ids_high):
    sat = dfFULL[dfFULL['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
    color = colors[i]
    ls = linestyles[i]
    fml = sat.iloc[0, sat.columns.get_loc('fml_b4inf')]  

    ax.plot(sat['snaptkinfsnap'], sat['fdminf'],
            color=color, alpha=0.8, linewidth=1.3, linestyle=ls,
            rasterized=True, label=f'satellite {i+1}, Fraction lost {fml*100:.1f}%')

    idx_max = sat['fdminf'].idxmax()
    x_max = sat.loc[idx_max, 'snaptkinfsnap']
    y_max = sat.loc[idx_max, 'fdminf']

    peakmmean_val = dfFULL.loc[dfFULL['treeidsat'] == sat_id, 'peakmmean'].iloc[0]

    ax.scatter(x_max, y_max, color=color, s=240, zorder=5,
               edgecolor='black', linewidths=0.5)
    ax.text(x_max, y_max, f'  {peakmmean_val:.2f} $\log[M\\odot]$',
        color=color, fontsize=23, fontweight='bold',
        ha='left', va='bottom', zorder=6)

ax.tick_params(labelsize=14)
ax.set_yticks([0,5,10,90,100])
ax.set_xlim(-8,3.5)
ax.set_xlabel('Time since infall', fontsize=23)
ax.set_title(f'Highest {n_sats} satellites\' peak mass', fontsize=43, fontweight='bold')
ax.set_ylabel('% of mass since infall', fontsize=23)
ax.legend(fontsize=18, loc='upper left', ncol=2, framealpha=0.8)

# ── CREAR ZOOM (INSET) CON LOS ÚLTIMOS 2 SATÉLITES ───────────────────────────
last_two_sats = [50361911, 50258405,50286867]
axins = inset_axes(ax, width="65%", height="35%", loc='center left', borderpad=1.5)

x_min_zoom, x_max_zoom = float('inf'), float('-inf')
y_min_zoom, y_max_zoom = float('inf'), float('-inf')

for i, sat_id in enumerate(group_sat_ids_high):
    sat = dfFULL[dfFULL['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
    color = colors[group_sat_ids_high.index(sat_id)]   # <-- corregido: _high
    ls = linestyles[group_sat_ids_high.index(sat_id)]  # <-- corregido: _high

    fml = sat.iloc[0, sat.columns.get_loc('fml_b4inf')]  
    axins.plot(sat['snaptkinfsnap'], sat['fdminf'],
               color=color, alpha=0.8, linewidth=2, linestyle=ls,
               rasterized=True, label=f'satellite {i+1}, Fraction lost {fml*100:.1f}%')

    idx_max = sat['fdminf'].idxmax()
    x_max = sat.loc[idx_max, 'snaptkinfsnap']
    y_max = sat.loc[idx_max, 'fdminf']

    peakmmean_val = dfFULL.loc[dfFULL['treeidsat'] == sat_id, 'peakmmean'].iloc[0]

    axins.scatter(x_max, y_max, color=color, s=200, zorder=5,
                  edgecolor='black', linewidths=0.7)
    # axins.text(x_max, y_max, f'  {peakmmean_val:.2f} $\log[M\\odot]$',
    #            color=color, fontsize=13, fontweight='bold',
    #            ha='left', va='bottom', zorder=6)

    x_min_zoom = min(x_min_zoom, sat['snaptkinfsnap'].min())
    x_max_zoom = max(x_max_zoom, sat['snaptkinfsnap'].max())
    y_min_zoom = min(y_min_zoom, sat['fdminf'].min())
    y_max_zoom = max(y_max_zoom, sat['fdminf'].max())

margin_x = (x_max_zoom - x_min_zoom) * 0.1
margin_y = (y_max_zoom - y_min_zoom) * 0.1
# limites dinamicos que garantizan cubrir ambos satelites, pero nunca mas chicos que tu rango deseado
x_min_final = min(-2.5, x_min_zoom - margin_x)
x_max_final = max(1, x_max_zoom + margin_x)
y_min_final = min(0, y_min_zoom - margin_y)
y_max_final = max(2, y_max_zoom + margin_y)

axins.set_xlim(-3, 2)
axins.set_ylim(0.2, 3)
axins.tick_params(labelsize=10)
axins.set_xlabel('Time', fontsize=11)
axins.set_ylabel('% of mass', fontsize=11)
axins.grid(True, alpha=0.3)

from matplotlib.patches import ConnectionPatch
ax.indicate_inset_zoom(axins, edgecolor='red', linewidth=1.5)

last_sat_id = last_two_sats[1]
masslostP_val = dfFULL.loc[dfFULL['treeidsat'] == last_sat_id, 'masslostP'].iloc[0]

# axins.text(0.31, 0.5, f'{-masslostP_val*100:.1f}%',
#            transform=axins.transAxes, fontsize=30, fontweight='bold',
#            color='cyan', alpha=0.8, ha='center', va='center', zorder=0)

for sid, info in sat_color_map.items():
    n_sats_in_cluster = df_sat.loc[df_sat['treeidsat'] == sid, 'conc'].values[0]
    print(f"sat {sid} ({info['group']}): {n_sats_in_cluster} satelites en su cluster")

plt.tight_layout()
plt.savefig('data_top5_outliers_labeled.png', dpi=300)
plt.show()

from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from scipy.stats import bootstrap

plt.style.use('dark_background')

# ── controla aqui cuantos satelites usar en cada grupo ─────────────────────────
n_sats_per_group = 650  # <-- cambia este valor

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
ax_high = axes[0]
ax_low  = axes[1]

sats_with_75mass = dfFULL.loc[dfFULL['75%mass'].notna(), 'treeidsat'].unique()
outlier_sats = dfFULL.loc[dfFULL['fdminf'] > 1.1, 'treeidsat'].unique()
fml_sats     = dfFULL.loc[dfFULL['peakmmean'] > 0.1, 'treeidsat'].unique()

sat_vals = dfFULL.groupby('treeidsat')['peakmmean'].first()

# ── HIGH: top N con reemplazo si falta 75%mass ─────────────────────────────────
candidates_high = sat_vals.sort_values(ascending=False)
candidates_high = candidates_high[candidates_high.index.isin(
    set(outlier_sats) & set(fml_sats)
)]

group_sat_ids_high = []
for sid in candidates_high.index:
    if sid in sats_with_75mass:
        group_sat_ids_high.append(sid)
    if len(group_sat_ids_high) >= n_sats_per_group:
        break

# ── LOW: bottom N con reemplazo si falta 75%mass ────────────────────────────────
candidates_low = sat_vals.sort_values(ascending=True)

group_sat_ids_low = []
for sid in candidates_low.index:
    if sid in sats_with_75mass:
        group_sat_ids_low.append(sid)
    if len(group_sat_ids_low) >= n_sats_per_group:
        break

n_sats_high = len(group_sat_ids_high)
n_sats_low  = len(group_sat_ids_low)
print(f"HIGH: {n_sats_high} | LOW: {n_sats_low}")

sat_color_map = {}

def plot_evolution_group(ax, sat_ids, cmap_name, title_prefix, edge_color):
    n_sats = len(sat_ids)
    cmap = cm.get_cmap(cmap_name, max(n_sats, 1))
    colors = [cmap(i) for i in range(n_sats)]

    fml_vals = []
    peaktime_vals = []

    for i, sat_id in enumerate(sat_ids):
        sat = dfFULL[dfFULL['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
        if sat.empty:
            continue
        color = colors[i]
        sat_color_map[sat_id] = {'color': color, 'group': title_prefix.lower()}

        # ── linea de evolucion, tenue para no destacar individualmente ─────────
        ax.plot(sat['snaptkinfsnap'], sat['fdminf'],
                color=color, alpha=0.25, linewidth=1.0,
                rasterized=True)

        fml = sat.iloc[0]['fml_b4inf']
        idx_max = sat['fdminf'].idxmax()
        peak_time = sat.loc[idx_max, 'snaptkinfsnap']

        fml_vals.append(fml)
        peaktime_vals.append(peak_time)

    fml_vals = np.array(fml_vals)
    peaktime_vals = np.array(peaktime_vals)

    # ── bootstrap de la media del tiempo de peak ────────────────────────────────
    rng = np.random.default_rng()
    res = bootstrap((peaktime_vals,), np.mean, n_resamples=10000, random_state=rng,
                    confidence_level=0.95, method='percentile')
    peak_mean = np.mean(peaktime_vals)
    ci_low, ci_high = res.confidence_interval

    fml_mean = np.mean(fml_vals) * 100

    # ── marcar el promedio del peak time en el eje X ───────────────────────────
    ax.axvline(peak_mean, color=edge_color, linewidth=2.5, linestyle='--', zorder=8)
    ax.axvspan(ci_low, ci_high, color=edge_color, alpha=0.15, zorder=3)
    ax.text(peak_mean, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 5 else 0.98,
            f'⟨peak time⟩ = {peak_mean:.2f}\n(95% CI: [{ci_low:.2f}, {ci_high:.2f}])',
            color=edge_color, fontsize=13, fontweight='bold',
            ha='center', va='top', zorder=9,
            bbox=dict(facecolor='black', edgecolor=edge_color, alpha=0.7, boxstyle='round,pad=0.3'))

    ax.tick_params(labelsize=12)
    ax.set_xlabel('Time since infall', fontsize=16)
    ax.set_title(f'{title_prefix} {n_sats} satellites — ⟨fraction lost⟩ = {fml_mean:.1f}%',
                fontsize=18, fontweight='bold')
    ax.set_ylabel('% of mass since infall', fontsize=16)

    return peak_mean, fml_mean, colors  # ✅ RETORNA colors



peak_mean_high, fml_mean_high, colors_high = plot_evolution_group(
    ax_high, group_sat_ids_high, 'tab20', 'Highest', 'tomato'
)
ax_high.set_xlim(-8, 3.6)

peak_mean_low, fml_mean_low, colors_low = plot_evolution_group(
    ax_low, group_sat_ids_low, 'plasma', 'Lowest', 'steelblue'
)
ax_low.set_xlim(-3, 3)

# ── INSET ZOOM ─────────────────────────────────────────────────────────────────
axins = inset_axes(ax_high, width="65%", height="35%", loc='center left', borderpad=1.5)  # ✅ ax_high no ax

linestyles = ['-', '--', '-.', ':'] * (max(n_sats_high, 4) // 4 + 1)

x_min_zoom, x_max_zoom = float('inf'), float('-inf')
y_min_zoom, y_max_zoom = float('inf'), float('-inf')

for i, sat_id in enumerate(group_sat_ids_high):
    sat = dfFULL[dfFULL['treeidsat'] == sat_id].sort_values('snaptkinfsnap')
    color = colors_high[i]       # ✅ colors_high
    ls = linestyles[i]

    fml = sat.iloc[0]['fml_b4inf']  
    axins.plot(sat['snaptkinfsnap'], sat['fdminf'],
               color=color, alpha=0.8, linewidth=2, linestyle=ls,
               rasterized=True, label=f'satellite {i+1}, Fraction lost {fml*100:.1f}%')

    idx_max = sat['fdminf'].idxmax()
    x_max = sat.loc[idx_max, 'snaptkinfsnap']
    y_max = sat.loc[idx_max, 'fdminf']

    peakmmean_val = dfFULL.loc[dfFULL['treeidsat'] == sat_id, 'peakmmean'].iloc[0]

    axins.scatter(x_max, y_max, color=color, s=200, zorder=5,
                  edgecolor='black', linewidths=0.7)

    x_min_zoom = min(x_min_zoom, sat['snaptkinfsnap'].min())
    x_max_zoom = max(x_max_zoom, sat['snaptkinfsnap'].max())
    y_min_zoom = min(y_min_zoom, sat['fdminf'].min())
    y_max_zoom = max(y_max_zoom, sat['fdminf'].max())

margin_x = (x_max_zoom - x_min_zoom) * 0.1
margin_y = (y_max_zoom - y_min_zoom) * 0.1

axins.set_xlim(-6, 2)
axins.set_ylim(0.2, 5)
axins.tick_params(labelsize=10)
axins.set_xlabel('Time', fontsize=11)
axins.set_ylabel('% of mass', fontsize=11)
axins.grid(True, alpha=0.3)

ax_high.indicate_inset_zoom(axins, edgecolor='red', linewidth=1.5)  # ✅ ax_high

#plt.tight_layout()
plt.savefig('data_high_low_evolution_avg.png', dpi=300)
plt.show()


x_raw = df_sat['rperi'].values
y_raw = df_sat['75%mass'].values
var = 'massinf'

# ── filtrar filas donde x o y sean NaN/inf ─────────────────────────────────────
mask_valid = np.isfinite(x_raw) & np.isfinite(y_raw)
x = x_raw[mask_valid]
y = y_raw[mask_valid]
vals_var = df_sat[var].values[mask_valid]  # <-- aplicar el mismo filtro aquí

print(f"Datos originales: {len(x_raw)} | Datos válidos: {len(x)} | Eliminados: {(~mask_valid).sum()}")

q34 = np.quantile(vals_var, 0.34)
q67 = np.quantile(vals_var, 0.67)

cat = np.where(vals_var < q34, 'Low',
       np.where(vals_var > q67, 'High', 'Medium'))

group_names  = ['Low', 'Medium', 'High']
group_cmaps  = {'Low': 'Blues', 'Medium': 'YlOrBr', 'High': 'Reds'}
group_colors = {'Low': 'steelblue', 'Medium': '#B9B84E', 'High': 'tomato'}

fig = plt.figure(figsize=(20, 13))
gs  = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.25)

x_grid = np.linspace(x.min(), x.max(), 200)
y_grid = np.linspace(y.min(), y.max(), 200)
XX, YY = np.meshgrid(x_grid, y_grid)
positions = np.vstack([XX.ravel(), YY.ravel()])

ax_combined = fig.add_subplot(gs[1, :])
max_points = {}

for i, grp in enumerate(group_names):
    ax = fig.add_subplot(gs[0, i])
    mask = cat == grp
    xg, yg = x[mask], y[mask]

    if len(xg) < 5:
        print(f"[SKIP] {grp}: muy pocos datos ({len(xg)})")
        continue

    kde = gaussian_kde(np.vstack([xg, yg]), bw_method=0.25)
    density = kde(positions).reshape(XX.shape)

    max_idx = np.unravel_index(np.argmax(density), density.shape)
    max_x, max_y = XX[max_idx], YY[max_idx]
    max_points[grp] = (max_x, max_y)

    ax.plot(max_x, max_y, marker='*', markersize=20,
            color='gold', markeredgecolor='black', markeredgewidth=1.5, zorder=6)
    ax.annotate('High density', xy=(max_x, max_y), xytext=(max_x + 7.5, max_y),
                textcoords='offset points', fontsize=9, color='black', fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    cf = ax.contourf(XX, YY, density, levels=15, cmap=group_cmaps[grp], alpha=0.9)
    ax.contour(XX, YY, density, levels=15, colors='k', linewidths=0.3, alpha=0.4)
    plt.colorbar(cf, ax=ax, label='density')

    ax.set_title(f'{grp} {var} (n={mask.sum()})', fontsize=16, fontweight='bold')
    ax.set_xlabel(r'Radius at pericenter [rperi]', fontsize=11)
    if i == 0:
        ax.set_ylabel('Time to get to 75% mass', fontsize=12)

    ax_combined.contourf(XX, YY, density, levels=15, cmap=group_cmaps[grp], alpha=0.15)
    ax_combined.contour(XX, YY, density, levels=6, colors=group_colors[grp],
                        linewidths=1, alpha=0.5)

for grp, (mx, my) in max_points.items():
    ax_combined.plot(mx, my, marker='*', markersize=25,
                     color=group_colors[grp], markeredgecolor='black',
                     markeredgewidth=1.5, zorder=6,
                     label=f'{grp} center ({mx:.2f}, {my:.2f})')

ax_combined.set_xlabel(r'Radius at pericenter [rperi]', fontsize=13)
ax_combined.set_ylabel('Time to get to 75% mass', fontsize=13)
ax_combined.set_title('Combined — density peak comparison', fontsize=16, fontweight='bold')
ax_combined.legend(fontsize=11, loc='best')

plt.tight_layout()
plt.savefig('rperi_75mass_kde_topo_combined.pdf', dpi=300, bbox_inches='tight')
plt.show()

for grp, (mx, my) in max_points.items():
    print(f"{grp} center: ({mx:.3f}, {my:.3f})")


# var = 'massinf'

# val_min = df[var].min()
# val_max = df[var].max()
# n_steps = 1000

# thresholds = np.linspace(val_min, val_max, n_steps)

# n_original = len(df)
# results    = []
# prev_nulos = None

# for thresh in thresholds:
#     mask    = df[var] > thresh
#     n_filas = mask.sum()
#     if n_filas < 2:
#         continue

#     n_nulos = df[mask]['50%mass'].isna().sum()
#     delta   = (prev_nulos - n_nulos) if prev_nulos is not None else 0
#     pct_loss = (1 - n_filas / n_original) * 100

#     results.append({
#         'threshold': thresh,
#         'n_nulos'  : n_nulos,
#         'n_filas'  : n_filas,
#         'pct_loss' : pct_loss,
#         'delta'    : delta,   # cuantos nulos eliminó respecto al anterior
#     })

#     prev_nulos = n_nulos

# df_results = pd.DataFrame(results)

# # mejor = mayor delta (mayor reduccion de nulos en un solo paso)
# best = df_results.loc[df_results['delta'].idxmax()]

# print(df_results.sort_values('delta', ascending=False).head(10).to_string(index=False))
# print(f"\nMejor threshold: {best['threshold']:.4f}")
# print(f"Delta (nulos eliminados): {best['delta']:.0f}")
# print(f"n_nulos restantes: {best['n_nulos']:.0f}")
# print(f"n_filas restantes: {best['n_filas']:.0f} | loss: {best['pct_loss']:.1f}%")

# # aplicar filtro
# df_filtered = df[df[var] > 11.20821070951873].copy() #11.16821070951873 elimina el 24% de los datos
# print(f"\nOriginal: {n_original} | Filtrado: {len(df_filtered)}")

# plot del delta para ver la curva

#df=df_filtered
# fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
# axes[0].plot(df_results['threshold'], df_results['n_nulos'], color='steelblue')
# ax2 = axes[0].twinx()
# ax2.plot(df_results['threshold'], 100 - df_results['pct_loss'],
#          color='green', linewidth=1.5, linestyle='--', alpha=0.7)
# ax2.set_ylabel('% datos restantes', color='green')
# ax2.tick_params(axis='y', labelcolor='green')
# ax2.set_ylim(0, 105)
# axes[0].axvline(11.20821070951873, color='red', linestyle='--', label=f"best={best['threshold']:.3f}")
# axes[0].set_ylabel('n_nulos')
# axes[0].legend()

# axes[1].bar(df_results['threshold'], df_results['delta'].cumsum(),
#             width=(val_max - val_min) / n_steps,
#             color='tomato', alpha=0.7)
# axes[1].axvline(11.20821070951873, color='red', linestyle='--')
# axes[1].set_ylabel('delta acumulado (nulos eliminados)')
# axes[1].set_xlabel(var)

# plt.suptitle(f'Búsqueda de threshold — {var}', fontweight='bold')
# plt.tight_layout()
# plt.show()
#87754 datos originales en df
#70246 filtrado
#1915 datos originales en df_sat
#1427 filtrado

# excluir = ['mlr8_75-50','fdminf','snaptkinfsnap','treeidsat','treeidhost','ctoa','50%mass','75%mass','25%mass','50%massperi','75%massperi','25%massperi','passed_above_1','mratinf','fastML?','masslostinf']

# todas_vari = [col for col in df_sat.columns if col not in excluir]



# TUS DATOS
# excluir = ['fdminf','snaptkinfsnap','treeidsat','treeidhost','ctoa','50%mass',
#            '75%mass','25%mass','50%massperi','75%massperi','25%massperi',
#            'passed_above_1','mratinf','fastML?','masslostinf','finalmass']

#todas_vari = [col for col in df_sat.columns if col not in excluir]

# Decision Tree

## Todas las var. y predic model 

todas_vari = ['fml_b4inf','mratInf1','vperpinf','conc','SpinBullock','snapinf','nsats','peakmass','btoa','masslostP','rperi','snaptkperisnap','peaksnap']

predic_vari = ['fml_b4inf','mratInf1','vperpinf','conc','SpinBullock','snapinf','nsats','peakmass','btoa','masslostP','peaksnap']

feature = '75%mass'

X_ALL = df_sat.loc[:, todas_vari].values
X_PREDIC = df_satP.loc[:, predic_vari].values
y = df_sat[feature].values
groups = df_sat['treeidhost'].values

n_dept=6
trainSiz=0.7
# ============================================
# FILTRAR NaN EN y
# ============================================

# Identificar índices válidos (sin NaN en y)
mask_validos = ~np.isnan(y)

print(f"Datos originales: {len(y)}")
print(f"NaN en y: {np.isnan(y).sum()}")
print(f"Datos válidos: {mask_validos.sum()}")
print()

# Filtrar todos los arrays
X_ALL = X_ALL[mask_validos]
X_PREDIC = X_PREDIC[mask_validos]
y = y[mask_validos]
groups = groups[mask_validos]

#modelo all

modelo_ALL = DecisionTreeRegressor(
    max_depth=n_dept,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)


gss = GroupShuffleSplit(n_splits=4, train_size=trainSiz, random_state=42)

scoresALL = cross_validate(
    modelo_ALL,          # o cualquier estimador
    X_ALL, y,
    groups=groups,
    cv=gss,
    scoring=['r2', 'neg_mean_absolute_error'],
    return_train_score=True,
    n_jobs=-1
)

print("R²:   ", scoresALL['test_r2'].mean(), "±", scoresALL['test_r2'].std())
print("MAE:  ", -scoresALL['test_neg_mean_absolute_error'].mean())

# modelo pred.

modelo_PREDIC = DecisionTreeRegressor(
    max_depth=n_dept,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

gss = GroupShuffleSplit(n_splits=4, train_size=trainSiz, random_state=42)

scoresPRED = cross_validate(
    modelo_PREDIC,          # o cualquier estimador
    X_PREDIC, y,
    groups=groups,
    cv=gss,
    scoring=['r2', 'neg_mean_absolute_error'],
    return_train_score=True,
    n_jobs=-1
)

print("R²:   ", scoresPRED['test_r2'].mean(), "±", scoresPRED['test_r2'].std())
print("MAE:  ", -scoresPRED['test_neg_mean_absolute_error'].mean())

splitter = GroupShuffleSplit(n_splits=1, train_size=trainSiz, random_state=42)
train_idx, test_idx = next(splitter.split(X_ALL, y, groups))

X_trainALL, X_testALL = X_ALL[train_idx], X_ALL[test_idx]
y_trainALL, y_testALL = y[train_idx], y[test_idx]
groups_trainALL, groups_testALL = groups[train_idx], groups[test_idx]



modelo_ALL.fit(X_trainALL,y_trainALL)

y_predALL = modelo_ALL.predict(X_testALL)

resALL = y_testALL - y_predALL



splitter = GroupShuffleSplit(n_splits=1, train_size=trainSiz, random_state=44)
train_idx, test_idx = next(splitter.split(X_PREDIC, y, groups))

X_trainPRED, X_testPRED = X_PREDIC[train_idx], X_PREDIC[test_idx]
y_trainPRED, y_testPRED = y[train_idx], y[test_idx]
groups_trainALL, groups_testALL = groups[train_idx], groups[test_idx]

modelo_PREDIC.fit(X_trainPRED,y_trainPRED)

y_predPRED = modelo_PREDIC.predict(X_testPRED)

resPRED = y_testPRED - y_predPRED

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_predALL, resALL, color='steelblue', alpha=0.6, label='ALL')
axes[0].axhline(0, color='black', linestyle='--', linewidth=1.5)

axes[0].set_ylim(-2.5,5)
axes[0].set_xlabel('Predicted value')
axes[0].set_ylabel('Residuals')
axes[0].set_title('Modelo ALL',fontsize=17)
axes[0].grid(True, alpha=0.3)

text_ALL = (f"R² = {scoresALL['test_r2'].mean():.3f} ± {scoresALL['test_r2'].std():.3f}\n"
            f"MAE = {-scoresALL['test_neg_mean_absolute_error'].mean():.3f}")
axes[0].text(0.98, 0.02, text_ALL, transform=axes[0].transAxes,
             fontsize=18, fontweight='bold', color='black',
             ha='right', va='bottom',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.4'))

axes[1].scatter(y_predPRED, resPRED, color='green', alpha=0.6, label='PRED')
axes[1].axhline(0, color='black', linestyle='--', linewidth=1.5)

axes[1].set_ylim(-2.5,5)
axes[1].set_xlabel('Predicted value')
axes[1].set_ylabel('Residuals')
axes[1].set_title('Modelo PRED',fontsize=17)
axes[1].grid(True, alpha=0.3)

text_PRED = (f"R² = {scoresPRED['test_r2'].mean():.3f} ± {scoresPRED['test_r2'].std():.3f}\n"
             f"MAE = {-scoresPRED['test_neg_mean_absolute_error'].mean():.3f}")
axes[1].text(0.02, 0.02, text_PRED, transform=axes[1].transAxes,
             fontsize=18, fontweight='bold', color='black',
             ha='left', va='bottom',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.4'))

plt.tight_layout()
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(todas_vari) * 0.3)))

importancias_ALL = modelo_ALL.feature_importances_
orden_ALL = np.argsort(importancias_ALL)
labels_ALL = [var_labels.get(todas_vari[i], todas_vari[i]) for i in orden_ALL]
axes[0].barh(range(len(orden_ALL)), importancias_ALL[orden_ALL], color='darkblue')
axes[0].set_yticks(range(len(orden_ALL)))
axes[0].set_yticklabels(labels_ALL, fontsize=18)
axes[0].set_xlabel('Importance')
axes[0].set_title(f'ALL ({len(todas_vari)} vars)')
axes[0].grid(True, alpha=0.3, axis='x')

importancias_PREDIC = modelo_PREDIC.feature_importances_
orden_PREDIC = np.argsort(importancias_PREDIC)
labels_PREDIC = [var_labels.get(predic_vari[i], predic_vari[i]) for i in orden_PREDIC]
axes[1].barh(range(len(orden_PREDIC)), importancias_PREDIC[orden_PREDIC], color='darkgreen')
axes[1].set_yticks(range(len(orden_PREDIC)))
axes[1].set_yticklabels(labels_PREDIC, fontsize=18)
axes[1].set_xlabel('Importance')
axes[1].set_title(f'PREDIC ({len(predic_vari)} vars)')
axes[1].grid(True, alpha=0.3, axis='x')

plt.suptitle(f'Feature Importance — Target: {feature}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'feature_importance_{feature}.png', dpi=300, bbox_inches='tight')
plt.show()
# ============================================
# VALIDACIÓN CON GROUPSHUFFLESPLIT (antigua)
# ============================================


if False:
    gss = GroupShuffleSplit(n_splits=4, train_size=trainSiz, random_state=42)

    # Almacenar resultados de cada fold
    resultados_folds = []
    predicciones_todas = {
        'y_real': [],
        'y_pred_ALL': [],
        'y_pred_PREDIC': [],
        'residuos_ALL': [],
        'residuos_PREDIC': [],
        'fold': []
    }

    print("=" * 80)
    print(f"Prediciendo: {feature}")
    print(f"Total muestras: {len(y)}")
    print(f"Grupos únicos: {len(np.unique(groups))}")
    print("=" * 80)

    # Iterar sobre cada fold
    for i, (train_index, test_index) in enumerate(gss.split(X_ALL, y, groups)):
        print(f"\n{'─' * 80}")
        print(f"FOLD {i+1}")
        print(f"{'─' * 80}")
        
        # Dividir datos
        X_train_ALL = X_ALL[train_index]
        X_test_ALL = X_ALL[test_index]
        X_train_PREDIC = X_PREDIC[train_index]
        X_test_PREDIC = X_PREDIC[test_index]
        y_train = y[train_index]
        y_test = y[test_index]
        
        print(f"Train: {len(train_index)} muestras | Test: {len(test_index)} muestras")
        print(f"Grupos train: {np.unique(groups[train_index]).shape[0]} | "
            f"Grupos test: {np.unique(groups[test_index]).shape[0]}")
        
        # ──────────────────────────────────────
        # MODELO 1: CON TODAS LAS VARIABLES
        # ──────────────────────────────────────
        modelo_ALL = DecisionTreeRegressor(
            max_depth=n_dept,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        modelo_ALL.fit(X_train_ALL, y_train)
        y_pred_ALL = modelo_ALL.predict(X_test_ALL)
        
        residuos_ALL = y_test - y_pred_ALL
        r2_ALL = r2_score(y_test, y_pred_ALL)
        rmse_ALL = np.sqrt(mean_squared_error(y_test, y_pred_ALL))
        mae_ALL = mean_absolute_error(y_test, y_pred_ALL)
        
        # ──────────────────────────────────────
        # MODELO 2: SOLO VARIABLES PREDICTORAS
        # ──────────────────────────────────────
        modelo_PREDIC = DecisionTreeRegressor(
            max_depth=n_dept,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        modelo_PREDIC.fit(X_train_PREDIC, y_train)
        y_pred_PREDIC = modelo_PREDIC.predict(X_test_PREDIC)
        
        residuos_PREDIC = y_test - y_pred_PREDIC
        r2_PREDIC = r2_score(y_test, y_pred_PREDIC)
        rmse_PREDIC = np.sqrt(mean_squared_error(y_test, y_pred_PREDIC))
        mae_PREDIC = mean_absolute_error(y_test, y_pred_PREDIC)
        
        # ──────────────────────────────────────
        # RESULTADOS
        # ──────────────────────────────────────
        print(f"\n{'MODELO CON TODAS LAS VARIABLES':^40}")
        print(f"  R² Score:  {r2_ALL:>8.4f}")
        print(f"  RMSE:      {rmse_ALL:>8.2f}")
        print(f"  MAE:       {mae_ALL:>8.2f}")
        
        print(f"\n{'MODELO SOLO VARIABLES PREDICTORAS':^40}")
        print(f"  R² Score:  {r2_PREDIC:>8.4f}")
        print(f"  RMSE:      {rmse_PREDIC:>8.2f}")
        print(f"  MAE:       {mae_PREDIC:>8.2f}")
        
        # Guardar resultados
        resultados_folds.append({
            'fold': i+1,
            'r2_ALL': r2_ALL,
            'rmse_ALL': rmse_ALL,
            'mae_ALL': mae_ALL,
            'r2_PREDIC': r2_PREDIC,
            'rmse_PREDIC': rmse_PREDIC,
            'mae_PREDIC': mae_PREDIC
        })
        
        # Guardar predicciones
        predicciones_todas['y_real'].extend(y_test)
        predicciones_todas['y_pred_ALL'].extend(y_pred_ALL)
        predicciones_todas['y_pred_PREDIC'].extend(y_pred_PREDIC)
        predicciones_todas['residuos_ALL'].extend(residuos_ALL)
        predicciones_todas['residuos_PREDIC'].extend(residuos_PREDIC)
        predicciones_todas['fold'].extend([i+1] * len(y_test))

    # ============================================
    # RESUMEN DE TODOS LOS FOLDS
    # ============================================


    df_resultados = pd.DataFrame(resultados_folds)
    # print(f"\n\n{'=' * 80}")
    # print(f"{'RESUMEN DE FOLDS':^80}")
    # print(f"{'=' * 80}")
    # print(df_resultados.to_string(index=False))

    # print(f"\n{'PROMEDIOS':^80}")
    # print(f"R² ALL:        {df_resultados['r2_ALL'].mean():.4f} ± {df_resultados['r2_ALL'].std():.4f}")
    # print(f"RMSE ALL:      {df_resultados['rmse_ALL'].mean():.2f} ± {df_resultados['rmse_ALL'].std():.2f}")
    # print(f"R² PREDIC:     {df_resultados['r2_PREDIC'].mean():.4f} ± {df_resultados['r2_PREDIC'].std():.4f}")
    # print(f"RMSE PREDIC:   {df_resultados['rmse_PREDIC'].mean():.2f} ± {df_resultados['rmse_PREDIC'].std():.2f}")

    # ============================================
    # VISUALIZACIÓN: RESIDUOS vs PREDICCIONES
    # ============================================

    fig, axes = plt.subplots(1, 2, figsize=(21, 8))

    y_real = np.array(predicciones_todas['y_real'])
    y_pred_ALL = np.array(predicciones_todas['y_pred_ALL'])
    y_pred_PREDIC = np.array(predicciones_todas['y_pred_PREDIC'])
    residuos_ALL = np.array(predicciones_todas['residuos_ALL'])
    residuos_PREDIC = np.array(predicciones_todas['residuos_PREDIC'])
    folds_array = np.array(predicciones_todas['fold'])

    colores = ['red', 'blue', 'green', 'purple'][:gss.get_n_splits()]

    # ── Gráfico 1: Residuos vs Predicciones (TODAS VARIABLES) ──────────────────────
    for fold in range(1, gss.get_n_splits() + 1):
        mask = folds_array == fold
        axes[0].scatter(y_pred_ALL[mask], residuos_ALL[mask],
                        alpha=0.6, label=f'Fold {fold}', color=colores[fold-1])
    axes[0].axhline(y=0, color='black', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Predicciones')
    axes[0].set_ylabel('Residuos')
    axes[0].set_title('Residuos vs Predicciones (TODAS VARIABLES)')
    axes[0].legend(loc='upper left')
    axes[0].grid(True, alpha=0.3)

    r2_all_mean   = df_resultados['r2_ALL'].mean()
    r2_all_std    = df_resultados['r2_ALL'].std()
    rmse_all_mean = df_resultados['rmse_ALL'].mean()
    rmse_all_std  = df_resultados['rmse_ALL'].std()
    mae_all_mean = df_resultados['mae_ALL'].mean()
    mae_all_std  = df_resultados['mae_ALL'].std()
    n_total_all   = len(y_real)

    text_all = (f"R² = {r2_all_mean:.3f} ± {r2_all_std:.3f}\n"
                f"MAE = {mae_all_mean:.3f} ± {rmse_all_std:.3f}\n"
                f"{n_total_all} satélites ({gss.get_n_splits()} folds)\n {round(n_total_all/gss.get_n_splits())} por fold")

    axes[0].text(0.95, 0.03, text_all, transform=axes[0].transAxes,
                fontsize=20, fontweight='bold', color='black',
                ha='right', va='bottom',
                bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.5'))

    # ── Gráfico 2: Residuos vs Predicciones (SOLO PREDICTORAS) ─────────────────────
    for fold in range(1, gss.get_n_splits() + 1):
        mask = folds_array == fold
        axes[1].scatter(y_pred_PREDIC[mask], residuos_PREDIC[mask],
                        alpha=0.6, label=f'Fold {fold}', color=colores[fold-1])
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Predicciones')
    axes[1].set_ylabel('Residuos')
    axes[1].set_title('Residuos vs Predicciones (SOLO PREDICTORAS)')
    axes[1].legend(loc='upper left')
    axes[1].grid(True, alpha=0.3)

    r2_predic_mean   = df_resultados['r2_PREDIC'].mean()
    r2_predic_std    = df_resultados['r2_PREDIC'].std()
    rmse_predic_mean = df_resultados['rmse_PREDIC'].mean()
    rmse_predic_std  = df_resultados['rmse_PREDIC'].std()
    mae_predic_mean = df_resultados['mae_PREDIC'].mean()
    mae_predic_std  = df_resultados['mae_PREDIC'].std()
    n_total_predic   = len(y_real)

    text_predic = (f"R² = {r2_predic_mean:.3f} ± {r2_predic_std:.3f}\n"
                f"MAE = {mae_predic_mean:.3f} ± {mae_predic_std:.3f}\n"
                f"{n_total_predic} satélites ({gss.get_n_splits()} folds)\n {round(n_total_predic/gss.get_n_splits())} por fold")

    axes[1].text(0.35, 0.03, text_predic, transform=axes[1].transAxes,
                fontsize=20, fontweight='bold', color='black',
                ha='right', va='bottom',
                bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.5'))

    plt.tight_layout()
    plt.savefig(f'regrTree-{n_dept}_depth-{trainSiz}train_size.png')
    plt.show()

    
    # ============================================
    # IMPORTANCIA DE CARACTERÍSTICAS (último fold)
    # ============================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Función auxiliar para obtener el título de una variable
    def get_var_title(var_name):
        return var_styles.get(var_name, {}).get('title', var_name)

    # Importancia modelo ALL
    importancias_ALL = modelo_ALL.feature_importances_
    indices_ALL = np.argsort(importancias_ALL)[-10:]
    axes[0].barh(range(len(indices_ALL)), importancias_ALL[indices_ALL], color='purple')
    axes[0].set_yticks(range(len(indices_ALL)))
    axes[0].set_yticklabels([get_var_title(todas_vari[i]) for i in indices_ALL])
    axes[0].set_xlabel('Importancia')
    axes[0].set_title('Top 10 Variables Importantes (TODAS)', fontsize=18)
    axes[0].grid(True, alpha=0.3, axis='x')

    # Importancia modelo PREDIC
    importancias_PREDIC = modelo_PREDIC.feature_importances_
    indices_PREDIC = np.argsort(importancias_PREDIC)[-10:]
    axes[1].barh(range(len(indices_PREDIC)), importancias_PREDIC[indices_PREDIC], color='darkgreen')
    axes[1].set_yticks(range(len(indices_PREDIC)))
    axes[1].set_yticklabels([get_var_title(predic_vari[i]) for i in indices_PREDIC])
    axes[1].set_xlabel('Importancia')
    axes[1].set_title('Top 10 Variables Importantes (PREDICTORAS)', fontsize=18)
    axes[1].grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig('Feat_imp.png')
    plt.show()

 
 ## Learning curve

 from sklearn.model_selection import learning_curve

# ============================================
# CURVA DE APRENDIZAJE
# ============================================

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

train_sizes = np.linspace(0.1, 1.0, 10)

train_sizes_abs_ALL, train_scores_ALL, test_scores_ALL = learning_curve(
    modelo_ALL, X_ALL, y,
    groups=groups,
    cv=GroupShuffleSplit(n_splits=10, train_size=0.7, random_state=42),
    train_sizes=train_sizes,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)

train_mae_ALL = -train_scores_ALL.mean(axis=1)
test_mae_ALL  = -test_scores_ALL.mean(axis=1)
train_std_ALL =  train_scores_ALL.std(axis=1)
test_std_ALL  =  test_scores_ALL.std(axis=1)

axes[0].plot(train_sizes_abs_ALL, train_mae_ALL, 'o-', color='steelblue', label='Train MAE')
axes[0].plot(train_sizes_abs_ALL, test_mae_ALL,  'o-', color='tomato',    label='Test MAE')
axes[0].fill_between(train_sizes_abs_ALL, train_mae_ALL - train_std_ALL, train_mae_ALL + train_std_ALL,
                     alpha=0.2, color='steelblue')
axes[0].fill_between(train_sizes_abs_ALL, test_mae_ALL - test_std_ALL, test_mae_ALL + test_std_ALL,
                     alpha=0.2, color='tomato')
axes[0].set_xlabel('Número de muestras de entrenamiento',fontsize=17)
axes[0].set_ylim(.2,.85)
axes[0].set_ylabel('MAE',fontsize=17)
axes[0].set_title('TODAS LAS VARIABLES')
axes[0].legend(fontsize=15)
axes[0].grid(True, alpha=0.3)

# ── Curva de aprendizaje: SOLO PREDICTORAS ──────────────────────────────────────

train_sizes_abs_PREDIC, train_scores_PREDIC, test_scores_PREDIC = learning_curve(
    modelo_PREDIC, X_PREDIC, y,
    groups=groups,
    cv=GroupShuffleSplit(n_splits=10, train_size=0.7, random_state=42),
    train_sizes=train_sizes,
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)

train_mae_PREDIC = -train_scores_PREDIC.mean(axis=1)
test_mae_PREDIC  = -test_scores_PREDIC.mean(axis=1)
train_std_PREDIC =  train_scores_PREDIC.std(axis=1)
test_std_PREDIC  =  test_scores_PREDIC.std(axis=1)

axes[1].plot(train_sizes_abs_PREDIC, train_mae_PREDIC, 'o-', color='steelblue', label='Train MAE')
axes[1].plot(train_sizes_abs_PREDIC, test_mae_PREDIC,  'o-', color='tomato',    label='Test MAE')
axes[1].fill_between(train_sizes_abs_PREDIC, train_mae_PREDIC - train_std_PREDIC, train_mae_PREDIC + train_std_PREDIC,
                     alpha=0.2, color='steelblue')
axes[1].fill_between(train_sizes_abs_PREDIC, test_mae_PREDIC - test_std_PREDIC, test_mae_PREDIC + test_std_PREDIC,
                     alpha=0.2, color='tomato')
axes[1].set_xlabel('Número de muestras de entrenamiento',fontsize=17)
axes[1].set_ylim(.2,.85) 
axes[1].set_ylabel('MAE',fontsize=17)
axes[1].set_title('SOLO PREDICTORAS')
axes[1].legend(fontsize=15)
axes[1].grid(True, alpha=0.3)

plt.suptitle(f'Curvas de Aprendizaje — Target: {feature}', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'learning_curve_{feature}.png', dpi=300, bbox_inches='tight')
plt.show()


## MUltivariate model



todas_vari = ['fml_b4inf','mratInf1','vperpinf','conc','SpinBullock','snapinf','nsats','peakmass','btoa','masslostP','rperi','snaptkperisnap','peaksnap']

predic_vari = ['fml_b4inf','mratInf1','vperpinf','conc','SpinBullock','snapinf','nsats','peakmass','btoa','masslostP']

X_ALL = df_sat.loc[:, todas_vari].values
X_PREDIC = df_satP.loc[:, predic_vari].values
y_multi = df_sat[['50%mass', '75%mass']].values
groups = df_sat['treeidhost'].values

n_dept=8
trainSiz=0.7
# ============================================
# FILTRAR NaN EN y
# ============================================

# Identificar índices válidos (sin NaN en y)
mask_validos = ~np.isnan(y_multi[:,0])

print(f"Datos originales: {len(y_multi)}")
print(f"NaN en y: {np.isnan(y_multi).sum()}")
print(f"Datos válidos: {mask_validos.sum()}")
print()

# Filtrar todos los arrays
X_ALL_multi = X_ALL[mask_validos]
X_PREDIC_multi = X_PREDIC[mask_validos]
y_multi = y_multi[mask_validos]
groups_multi = groups[mask_validos]

modelo_ALL_multi = DecisionTreeRegressor(
    max_depth=n_dept,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)


gss = GroupShuffleSplit(n_splits=4, train_size=trainSiz, random_state=42)

scoresALL_multi = cross_validate(
    modelo_ALL_multi,          # o cualquier estimador
    X_ALL_multi, y_multi,
    groups=groups_multi,
    cv=gss,
    scoring=['r2', 'neg_mean_absolute_error'],
    return_train_score=True,
    n_jobs=-1
)

print("R²:   ", scoresALL_multi['test_r2'].mean(), "±", scoresALL_multi['test_r2'].std())
print("MAE:  ", -scoresALL_multi['test_neg_mean_absolute_error'].mean())

# modelo pred.

modelo_PREDIC_multi = DecisionTreeRegressor(
    max_depth=n_dept,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

scoresPRED_multi = cross_validate(
    modelo_PREDIC_multi,          # o cualquier estimador
    X_PREDIC_multi, y_multi,
    groups=groups_multi,
    cv=gss,
    scoring=['r2', 'neg_mean_absolute_error'],
    return_train_score=True,
    n_jobs=-1
)

print("R²:   ", scoresPRED_multi['test_r2'].mean(), "±", scoresPRED_multi['test_r2'].std())
print("MAE:  ", -scoresPRED_multi['test_neg_mean_absolute_error'].mean())

splitter = GroupShuffleSplit(n_splits=1, train_size=trainSiz, random_state=42)
train_idx, test_idx = next(splitter.split(X_ALL_multi, y_multi, groups_multi))

X_trainALL_multi, X_testALL_multi = X_ALL_multi[train_idx], X_ALL_multi[test_idx]
y_trainALL_multi, y_testALL_multi = y_multi[train_idx], y_multi[test_idx]
groups_trainALL_multi, groups_testALL_multi = groups_multi[train_idx], groups_multi[test_idx]



modelo_ALL_multi.fit(X_trainALL_multi,y_trainALL_multi)

y_predALL_multi = modelo_ALL_multi.predict(X_testALL_multi)

resALL_multi = y_testALL_multi - y_predALL_multi



splitter = GroupShuffleSplit(n_splits=1, train_size=trainSiz, random_state=44)
train_idx, test_idx = next(splitter.split(X_PREDIC_multi, y_multi, groups_multi))

X_trainPRED_multi, X_testPRED_multi = X_PREDIC_multi[train_idx], X_PREDIC_multi[test_idx]
y_trainPRED_multi, y_testPRED_multi = y_multi[train_idx], y_multi[test_idx]
groups_trainALL_multi, groups_testALL_multi = groups_multi[train_idx], groups_multi[test_idx]

modelo_PREDIC_multi.fit(X_trainPRED_multi,y_trainPRED_multi)

y_predPRED_multi = modelo_PREDIC_multi.predict(X_testPRED_multi)

resPRED_multi = y_testPRED_multi - y_predPRED_multi

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_predALL_multi, resALL_multi, color='steelblue', alpha=0.6, label='ALL')
axes[0].axhline(0, color='black', linestyle='--', linewidth=1.5)
axes[0].set_xlabel('Predicted value')
axes[0].set_ylabel('Residuals')
axes[0].set_title('Modelo ALL, multivariado')
axes[0].legend(loc='upper left')
axes[0].grid(True, alpha=0.3)

text_ALL_multi = (f"R² = {scoresALL_multi['test_r2'].mean():.3f} ± {scoresALL_multi['test_r2'].std():.3f}\n"
            f"MAE = {-scoresALL_multi['test_neg_mean_absolute_error'].mean():.3f}")
axes[0].text(0.98, 0.02, text_ALL_multi, transform=axes[0].transAxes,
             fontsize=18, fontweight='bold', color='black',
             ha='right', va='bottom',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.4'))

axes[1].scatter(y_predPRED_multi, resPRED_multi, color='green', alpha=0.6, label='PRED')
axes[1].axhline(0, color='black', linestyle='--', linewidth=1.5)
axes[1].set_xlabel('Predicted value')
axes[1].set_ylabel('Residuals')
axes[1].set_title('Modelo PRED, multivariado')
axes[1].legend(loc='upper right')
axes[1].grid(True, alpha=0.3)

text_PRED_multi = (f"R² = {scoresPRED_multi['test_r2'].mean():.3f} ± {scoresPRED_multi['test_r2'].std():.3f}\n"
             f"MAE = {-scoresPRED_multi['test_neg_mean_absolute_error'].mean():.3f}")
axes[1].text(0.02, 0.02, text_PRED_multi, transform=axes[1].transAxes,
             fontsize=18, fontweight='bold', color='black',
             ha='left', va='bottom',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.4'))
plt.suptitle('Modelo multivariado, 75%mass and 50%mass',fontsize=20,fontweight='bold')
plt.tight_layout()
plt.savefig('DT_multi_2.png',dpi=300)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(todas_vari) * 0.3)))

importancias_ALL = modelo_ALL_multi.feature_importances_
orden_ALL = np.argsort(importancias_ALL)
labels_ALL = [var_labels.get(todas_vari[i], todas_vari[i]) for i in orden_ALL]
axes[0].barh(range(len(orden_ALL)), importancias_ALL[orden_ALL], color='darkblue')
axes[0].set_yticks(range(len(orden_ALL)))
axes[0].set_yticklabels(labels_ALL, fontsize=9)
axes[0].set_xlabel('Importancia')
axes[0].set_title(f'Feature Importance — ALL ({len(todas_vari)} vars)')
axes[0].grid(True, alpha=0.3, axis='x')

importancias_PREDIC = modelo_PREDIC_multi.feature_importances_
orden_PREDIC = np.argsort(importancias_PREDIC)
labels_PREDIC = [var_labels.get(predic_vari[i], predic_vari[i]) for i in orden_PREDIC]
axes[1].barh(range(len(orden_PREDIC)), importancias_PREDIC[orden_PREDIC], color='darkgreen')
axes[1].set_yticks(range(len(orden_PREDIC)))
axes[1].set_yticklabels(labels_PREDIC, fontsize=9)
axes[1].set_xlabel('Importancia')
axes[1].set_title(f'Feature Importance — PREDIC ({len(predic_vari)} vars)')
axes[1].grid(True, alpha=0.3, axis='x')


plt.suptitle(f'Feature Importance — Target: {feature}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'feature_importance_{feature}_multi.png', dpi=300, bbox_inches='tight')
plt.show()

## Multivariate but 3 independent models

todas_vari = ['fml_b4inf','mratInf1','vperpinf','conc','SpinBullock','snapinf','nsats','peakmass','btoa','masslostP','rperi','snaptkperisnap','peaksnap']
predic_vari = ['fml_b4inf','mratInf1','vperpinf','conc','SpinBullock','snapinf','nsats','peakmass','btoa','masslostP']

X_ALL = df_sat.loc[:, todas_vari].values
X_PREDIC = df_satP.loc[:, predic_vari].values
groups = df_sat['treeidhost'].values

n_dept = 10
trainSiz = 0.7

var_labels = {
    'fml_b4inf'      : 'Mass Loss Fraction Before Infall',
    'mratInf1'       : 'Mass Ratio (Satellite / Cluster) at Infall',
    'vperpinf'       : 'Perpendicular Velocity at Infall',
    'conc'           : 'Halo Concentration',
    'SpinBullock'    : 'Cluster Spin (Bullock Parameter)',
    'snapinf'        : 'Time of Infall [Gyr]',
    'nsats'          : 'Number of Satellites in Cluster',
    'peakmass'       : 'Peak Mass',
    'btoa'           : 'Cluster Shape (b/a Ratio)',
    'masslostP'      : 'Mass Lost Before Infall [%]',
    'rperi'          : 'Pericenter Distance',
    'snaptkperisnap' : 'Peri. time to infall',
    'peaksnap'       : 'Time to Peak Mass since Infall',
}

targets = ['25%mass', '50%mass', '75%mass']

resultados = {}  # guarda todo por target, para usar despues si quieres

for feature in targets:
    print("=" * 70)
    print(f"TARGET: {feature}")
    print("=" * 70)

    y = df_sat[feature].values

    # ── filtrar NaN en y ────────────────────────────────────────────────────────
    mask_validos = ~np.isnan(y)
    print(f"Datos originales: {len(y)} | NaN: {np.isnan(y).sum()} | válidos: {mask_validos.sum()}")

    X_ALL_f     = X_ALL[mask_validos]
    X_PREDIC_f  = X_PREDIC[mask_validos]
    y_f         = y[mask_validos]
    groups_f    = groups[mask_validos]

    # ── cross-validation ────────────────────────────────────────────────────────
    gss = GroupShuffleSplit(n_splits=4, train_size=trainSiz, random_state=42)

    modelo_ALL = DecisionTreeRegressor(max_depth=n_dept, min_samples_split=5, min_samples_leaf=2, random_state=42)
    scoresALL = cross_validate(modelo_ALL, X_ALL_f, y_f, groups=groups_f, cv=gss,
                               scoring=['r2', 'neg_mean_absolute_error'],
                               return_train_score=True, n_jobs=-1)

    modelo_PREDIC = DecisionTreeRegressor(max_depth=n_dept, min_samples_split=5, min_samples_leaf=2, random_state=42)
    scoresPRED = cross_validate(modelo_PREDIC, X_PREDIC_f, y_f, groups=groups_f, cv=gss,
                                scoring=['r2', 'neg_mean_absolute_error'],
                                return_train_score=True, n_jobs=-1)

    print(f"ALL   — R² = {scoresALL['test_r2'].mean():.3f} ± {scoresALL['test_r2'].std():.3f} | "
          f"MAE = {-scoresALL['test_neg_mean_absolute_error'].mean():.3f}")
    print(f"PRED  — R² = {scoresPRED['test_r2'].mean():.3f} ± {scoresPRED['test_r2'].std():.3f} | "
          f"MAE = {-scoresPRED['test_neg_mean_absolute_error'].mean():.3f}")

    # ── split fijo para graficar residuos ───────────────────────────────────────
    splitter = GroupShuffleSplit(n_splits=1, train_size=trainSiz, random_state=42)
    train_idx, test_idx = next(splitter.split(X_ALL_f, y_f, groups_f))
    X_trainALL, X_testALL = X_ALL_f[train_idx], X_ALL_f[test_idx]
    y_trainALL, y_testALL = y_f[train_idx], y_f[test_idx]

    modelo_ALL.fit(X_trainALL, y_trainALL)
    y_predALL = modelo_ALL.predict(X_testALL)
    resALL = y_testALL - y_predALL

    splitter = GroupShuffleSplit(n_splits=1, train_size=trainSiz, random_state=44)
    train_idx, test_idx = next(splitter.split(X_PREDIC_f, y_f, groups_f))
    X_trainPRED, X_testPRED = X_PREDIC_f[train_idx], X_PREDIC_f[test_idx]
    y_trainPRED, y_testPRED = y_f[train_idx], y_f[test_idx]

    modelo_PREDIC.fit(X_trainPRED, y_trainPRED)
    y_predPRED = modelo_PREDIC.predict(X_testPRED)
    resPRED = y_testPRED - y_predPRED
    # ── calcular porcentaje de residuos cerca del 0 ─────────────────────────────────
    near = 0.1

    near0ALL = (resALL < near) & (resALL > -near)
    pct_near0ALL = (near0ALL.sum() / len(resALL)) * 100

    near0PRED = (resPRED < near) & (resPRED > -near)
    pct_near0PRED = (near0PRED.sum() / len(resPRED)) * 100
    
    # ── plot residuos ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].scatter(y_predALL, resALL, color='steelblue', alpha=0.6, label='ALL')
    axes[0].axhline(0, color='black', linestyle='--', linewidth=1.5)
    axes[0].set_xlabel('Predicted value',fontsize=15)
    axes[0].set_ylabel('Residuals',fontsize=15)
    axes[0].set_title(f'Modelo ALL — {feature}',fontsize=17)
    axes[0].grid(True, alpha=0.3)

    text_ALL = (f"R² = {scoresALL['test_r2'].mean():.3f} ± {scoresALL['test_r2'].std():.3f}\n"
                f"MAE = {-scoresALL['test_neg_mean_absolute_error'].mean():.3f}")
    axes[0].text(0.98, 0.02, text_ALL, transform=axes[0].transAxes,
                fontsize=14, fontweight='bold', color='black', ha='right', va='bottom',
                bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.4'))
    axes[0].text(0.95, 0.95, f'{pct_near0ALL:.1f}% Acertados\n de {mask_validos.sum()}', 
                transform=axes[0].transAxes, fontsize=16, 
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    axes[1].scatter(y_predPRED, resPRED, color='green', alpha=0.6, label='PRED')
    axes[1].axhline(0, color='black', linestyle='--', linewidth=1.5)
    axes[1].set_xlabel('Predicted value',fontsize=15)
    axes[1].set_ylabel('Residuals',fontsize=15)
    axes[1].set_title(f'Modelo PRED — {feature}',fontsize=17)
    axes[1].grid(True, alpha=0.3)

    text_PRED = (f"R² = {scoresPRED['test_r2'].mean():.3f} ± {scoresPRED['test_r2'].std():.3f}\n"
                f"MAE = {-scoresPRED['test_neg_mean_absolute_error'].mean():.3f}")
    axes[1].text(0.02, 0.02, text_PRED, transform=axes[1].transAxes,
                fontsize=14, fontweight='bold', color='black', ha='left', va='bottom',
                bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85, boxstyle='round,pad=0.4'))
    axes[1].text(0.95, 0.95, f'{pct_near0PRED:.1f}% Acertados \n de {mask_validos.sum()}', 
                transform=axes[1].transAxes, fontsize=16, 
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    plt.suptitle(f'Residuals — Target: {feature}', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'DT_residuals_{feature.replace("%","pct")}.png', dpi=300)
    plt.show()

    # ── feature importance ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(todas_vari) * 0.3)))

    importancias_ALL = modelo_ALL.feature_importances_
    orden_ALL = np.argsort(importancias_ALL)
    labels_ALL = [var_labels.get(todas_vari[i], todas_vari[i]) for i in orden_ALL]
    axes[0].barh(range(len(orden_ALL)), importancias_ALL[orden_ALL], color='darkblue')
    axes[0].set_yticks(range(len(orden_ALL)))
    axes[0].set_yticklabels(labels_ALL, fontsize=15)
    axes[0].set_xlabel('Importancia')
    axes[0].set_title(f'ALL ({len(todas_vari)} vars)',fontsize=16)
    axes[0].grid(True, alpha=0.3, axis='x')

    importancias_PREDIC = modelo_PREDIC.feature_importances_
    orden_PREDIC = np.argsort(importancias_PREDIC)
    labels_PREDIC = [var_labels.get(predic_vari[i], predic_vari[i]) for i in orden_PREDIC]
    axes[1].barh(range(len(orden_PREDIC)), importancias_PREDIC[orden_PREDIC], color='darkgreen')
    axes[1].set_yticks(range(len(orden_PREDIC)))
    axes[1].set_yticklabels(labels_PREDIC, fontsize=15)
    axes[1].set_xlabel('Importance')
    axes[1].set_title(f'PREDIC ({len(predic_vari)} vars)',fontsize=16)
    axes[1].grid(True, alpha=0.3, axis='x')

    plt.suptitle(f'Feature Importance — Target: {feature}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'feature_importance_{feature.replace("%","pct")}.png', dpi=300, bbox_inches='tight')
    plt.show()

    # ── guardar resultados por si los quieres comparar despues ────────────────
    resultados[feature] = {
        'modelo_ALL': modelo_ALL, 'modelo_PREDIC': modelo_PREDIC,
        'scoresALL': scoresALL, 'scoresPRED': scoresPRED,
    }

print("\n" + "=" * 70)
print("RESUMEN FINAL")
print("=" * 70)
for feature in targets:
    sA, sP = resultados[feature]['scoresALL'], resultados[feature]['scoresPRED']
    print(f"{feature:<10} ALL  R²={sA['test_r2'].mean():.3f}  MAE={-sA['test_neg_mean_absolute_error'].mean():.3f}")
    print(f"{feature:<10} PRED R²={sP['test_r2'].mean():.3f}  MAE={-sP['test_neg_mean_absolute_error'].mean():.3f}")

y_pred_out_ALL = modelo_final_ALL.predict(X_out_ALL)
df_outliers_ALL['y_pred'] = y_pred_out_ALL
df_outliers_ALL['resid']  = df_outliers_ALL['y_real'] - df_outliers_ALL['y_pred']

y_pred_out_PRED = modelo_final_PREDIC.predict(X_out_PRED)
df_outliers_PRED['y_pred'] = y_pred_out_PRED
df_outliers_PRED['resid']  = df_outliers_PRED['y_real'] - df_outliers_PRED['y_pred']

from pathlib import Path

MAX_PUNTOS_PLOT = 100
OUT_DIR = Path("outliers")
OUT_DIR.mkdir(exist_ok=True)

def guardar_y_graficar_outliers(X_out, y_out, nombre):
    # Mantiene los nombres de las variables si X_out es un DataFrame.
    if isinstance(X_out, pd.DataFrame):
        X_df = X_out.reset_index(drop=True).copy()
    else:
        X_df = pd.DataFrame(
            X_out,
            columns=[f"variable_{i}" for i in range(np.asarray(X_out).shape[1])]
        )

    out = X_df.copy()
    out["y_real"] = np.asarray(y_out)
    out.to_csv(OUT_DIR / f"outliers_{nombre}.csv", index=False)

    if out.empty:
        print(f"{nombre}: no hay outliers para graficar.")
        return

    # Limita solo los puntos del gráfico; el CSV conserva todos los outliers.
    n_plot = min(len(out), MAX_PUNTOS_PLOT)
    idx = np.linspace(0, len(out) - 1, n_plot, dtype=int)
    datos_plot = out.iloc[idx]

    variables = list(X_df.columns)
    ncols = 3
    nrows = math.ceil(len(variables) / ncols)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(5 * ncols, 4 * nrows),
        squeeze=False
    )
    axes = axes.ravel()

    for ax, variable in zip(axes, variables):
        ax.scatter(
            datos_plot[variable],
            datos_plot["y_real"],
            alpha=0.15,
            s=25
        )
        ax.set_xlabel(str(variable))
        ax.set_ylabel("Valor real del objetivo")
        ax.set_title(f"Outliers: y_real vs {variable}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", which="both", top=False, right=False)
        ax.minorticks_off()
        ax.margins(x=0.05, y=0.05)

    # Oculta los paneles sobrantes.
    for ax in axes[len(variables):]:
        ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / f"outliers_{nombre}.pdf", bbox_inches="tight")
    plt.close(fig)

guardar_y_graficar_outliers(X_out_ALL, y_out_ALL, "ALL")
guardar_y_graficar_outliers(X_out_PRED, y_out_PRED, "PRED")
