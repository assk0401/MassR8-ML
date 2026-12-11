# *Introducción*


Empezar con la pregunta cientifica

## Contexto de nuestros datos
Rory Smith creó y analizó este conjunto de datos, encontrando que algunas variables son importantes como Rperi o vperp; considerando que si tenemos estos datos de la evolucion de masa de cada satelite, podemos pensar igual que IllustrisTNG y crear un modelo para predecir la perdida de masa en un satelite. Por esto preguntamos:

¿Podemos predecir la perdida de masa de un satelite, luego de caer en un cluster?

¿Encontraremos la importancia de rperi? ¿Que nueva variable afecta la perdida de masa?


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



Explicar esto con una frase, o una figura, sacar el ejemplo

#### Random Forest

Un random forest, es, por consecuente, un conjunto de Regression Trees, pueden ser 100, 200 o 1000. Al crearse aleatoriamente, se suman los resultados de cada uno y promedian 
sus resultados. Esto es mucho más robusto que un solo Tree. 

Explicar permutation importance

#### Limitaciones

Sin embargo, los RF suelen promediar que no pueden predecir bien los datos más extremos o sesgados. Además, tambien son victimas del _overfitting_, que es cuando un modelo se ajusta demasiado a los datos de entrenamiento que no predice bien cualquier dato fuera de este set. Para evitarlo, debemos tener un buen conjunto de datos bien divididos en training y test, y tambien debemos definir bien los _hyperparametros_ del modelo.


Porque confiamos o no confiamos en estos modelos



#### Interpretabilidad (Metrica)

Todo perfecto, sin embargo, interpretar un modelo de RF es complicado, los arboles pueden ser muy profundos además de numerosos; no podemos analizar los resultados disecando un Random Forest. Y ya que en este paper analizaremos un problema que utiliza multiples variables, primero necesitamos entenderlas individualmente, y como afectan nuestro target. Cosa que exploraremos en la sección _EDA_. 

Para poder interpretar los resultados de RF, utilizaremos MAE y nMAD. _Mean Absolute Error_ (MAE), es el error absoluto de los datos promediado, es valor simple y tiene la misma unidad de medida que el target, a mayor error, más dificil es para el modelo predecir. _Normalized Median Absolute Deviance_ (nMAD), es la desviación absoluta según la mediana de los datos, normalizada; esta es mucho más complicada, pero en resumen, mide cuan lejos se encuentran los datos de la mediana, normalizado debido a la naturaleza de los datos, un valor más alto indica que los datos se alejan mucho y el modelo es malo.

Queremos que ambos MAE y NMAD sean bajos. Esto indicaría que el modelo es bueno.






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


# *Resultados*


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


### Primer intento con un fit lineal. (Baseline)

Para poder comparar los resultados, primero haremos un fit lineal usando la variable más importante _pericenter distance_ y nuestro target.  

### Primeros intentos con Regression Tree (Mostrar el mejor intento de regression tree)

Explicar como funciona esto a partir del caso simple de regression tree. Como explicamos antes, estos dividen las columnas de datos en dos y según como definamos nuestros parametros, podemos hacer que un arbol sea más profundo o no. Para poder interpretar los resultados, utilizaremos MAE y NMAD.


### RF


#### Dos modelos: Predictivo y no predictivo (ALL)

Además, aunque nos interesa solo predecir, crearemos un modelo extra usando todas las variables, incluyendo las que otorgan información luego de caer en el cluster, para analizar la potenciabilidad de RF en general y si logra ajustarse a los datos mejor o pero.

#### Hyperparameters

#### Cross validation

Utilizamos GroupKFold. Realizamos 3 en total, esto para tener el 67% de los datos en entrenamiento (~1000 sats.) y el 33% restante para la prueba (~500 sats.).

#### Feature permutation

Encontramos que las variables nivel cluster en realidad _EMPEORAN_ el modelo. Por lo que para los siguientes modelos eliminamos: N° satellites per cluster, Cluster flattening (b/a), Concentration,  Bullock Spin Parameter y Universe Scale at last Major Merger.


#### Cross validation

Para hacerlo, usaremos cross validation. Un metodo en el cual se dividen los datos en entrenamiento y prueba para comprobar que el modelo no tenga overfitting y que se mantiene robusto con nuevos datos. 

Para esto, utilizaremos GroupKFold, debido a la naturaleza satelite-cluster de nuestros datos. Queremos que los datos de distintos clusters no se mezclen. Sin embargo, vale notar que los clusters no tienen las mismas cantidad de satelites. Por lo que pueden haber clusters con muy pocos satelites (de 18 a 109 max.), o muchos satelites.


Finalmente presentamos el modelo final de RF, luego de optimizar los hyperparametros y eliminar variables. 

## Final RF model

## Cross validation

En efecto hay un sesgo en los valores más extremos de nuestro target. Para los valores bajos y altos el modelo falla. Esto se debe a la naturaleza de RF, que promedia la salida de todos los arboles.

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


No escribir como reducir al maximo el MAE, si no donde falla el modelo, y porque.

Poner que clusters y que patron tiene que cause el error



# *Discusión*



#Introduccion

Comenzar la introducion conla perdida de masa, lo que se conoce actualmente. 

#Metodo 

Los target, los feature,

los resultados, comparacion fisica, modelols, limitaciones.

#Discusion

Porque alguna variables son predictivas, interpretar el feature importance, que informacion hace que un satelite hace mas facil predecir y mas dificil predecir. La comparacion entre el modelo ALL y PRED, explicar porque es mejor que la otra, porque rperi es la mejor. Pero vperp para PRED es la mejor, porque está correlacionado. (Relacionarlo con la introduccion, la literatura.) 



# *Conclusiones*

El modelo falla debido a que