Acabo de arreglar en el error en la marcacion de los halfsnap. Ahora se marcan todos *DESPUES* de que pasen .75,.5 y .25. Así se asegura uno de que pasó. Además, que se marque solo el primero. Tenía la duda de porque no ocurría con halfsnap, pero supongo que es por la forma en que se asigna el valor con la menor distancia. De esa forma el más cercano a 0.5 o 0.75 era la segunda pasada. Habiendo hecho esto, ahora descubrí que hay lineas evolutivas que se pasan del punto y por mucho. Por lo que hice una nueva columna que recopile la distancia en y de los valores, ya que hay lineas que tienen marcas muy cerca de su objetivo y otras que no, supongo por el hecho de que algunas pierden masa mucho más rapidamente asi que la simulacion no alcanza a plotear esos puntos, y los marca más abajo. Plotee eso en funcion del valor de halfsnap y q25; encontre que hay un limite en el que para valores bajos de distancia, (es decir, cuando la simulacion si puede plotear puntos cerca de la marca, lo que se traduce a su vez en que la perdida de masa por step de la simulacion es baja), no hay preferencia, y los valores de halfsnap o el que sea pueden tomar valores altos o bajos. El promedio era alrededor de los bajos, ya que seguramente hay más valores, en general, la mayoría de los datos estaban cerca del 0,0. Supongo por que hay más datos, y a mayor datos, se pierden esos puntos(comparando con q25). Además, encontre que para valores bajos de halfsnap la distribucion se reparte mucho más, y aparecen valores altos de distancia, por lo que supongo que cuando la perdida de masa es muy repentina, es más probable que la perdida de masa en ese punto y el siguiente sea muy rapida y las distancias aumentan. Al final en el grafico se puede ver una distribucion inversa tipo 1/x, donde no hay ningun valor en el centro ni superior derecho del grafico. Habiendo hecho esto, tambien plotee los colores


Asi que primero, recordemos que vimos estos graficos de scatter relacionando dos variables. Sin embargo, era dificil detectar si los colores tenían un patron, por lo que pase el scatter y lo transforme a un  heatmap con bins.
Así, grafique exactamente lo mismo, pero ahora como heatmap que muestra cuan denso es cada bin, separados por categorias: azul es bajo, amarillo medio y rojo es alto. En este caso es snapperi, por lo que significa una caida lenta si es high snapperi, ya que demoró en caer al pericentro. No se nota mucho, pero me dí cuenta que hay un cuadrado muy negro (muy denso, con muchos puntos), el cual tiene cierta progresion, si el snapperi es bajo, es decir, si cayó rapidamente al pericentro, su vperp es baja y su radio al pericentro tambien, por lo que seguramente perdio bastante masa. Luego exactamente lo contrario se ve con el tiempo en que llego a pericentro alto, donde el punto negro está más arriba a la derecha, osea que demoró mas en perder mas y no pasó tan cerca del centro del cluster. Para verlo AUN mas claro, lo pasé a un kde gaussiano.

No se nota en los graficos. Pero si exageramos los puntos negros (los bins con mayor densidad), podemos ver que a low tlookback_peri (es decir, una caida muy lenta al pericentro, ya que lookback es cuando en la edad del universo, si tengo lookback bajo es que sucedio recientemente, osea que demoro mucho en caer al pericentro.), los puntos negros se concentran más arriba ala derecha de la curva. Lo contrario se encuentra en el high, donde la mayoria se concentra en la parte baja izquierda. Esto apunta a que si caen rapido, estos tienen un pericentro más pequeño, (donde pierden mas masa), y por lo mismo una vperp mas baja (osea, pueden caer mas directamente y más cerca del centro del cumulo), por lo que cuando ocurre el pericentro podria ser un buen indicador de perdida de masa. (indirecto)





In a simulation of clusters of Dark Matter halos, we have a lot of interactions. Exactly in our own, we have tidal stripping, which can depend on the density of the environment; more dense the space, more mass will be lost, faster, when a satelite falls in. We also have the perpendicular velocity, which influences the direction of the satelites, making them closer or farther from the center of such clusters, increasing or lowering the forces that be, and strip them of their DM. But, these are only a few example variables that are close to the effects on satelite mass loss inside DM clusters. (that we can get from \cite{RorySmith}) 

In this work we want to find these variables, reexplore them and more specifically, understand them physically and also numerically. We want to find direct and indirect relationships between the DM satellites in the simulation and the orbital and temporal parameters. Does the mass of the object falling in make it lose more or lose mass faster? Do the shape of the clusters matter? What if it recently merged with another object, and the disruption affects the current mass loss interactions?

These are a few of the questions we will explore. Regardless, we are open to searching for any -if any- new variables that affect or show the effects of rapid mass loss, that are sistematically engrained and physically explainable. Thus, to begin to search for such things. We first present the data.



The data that we have are the evolution lines from the beginning of the universe to present time. These lines are each unique to their own DM satellite, as well as each satellite gravitationally bound to their own cluster of DM. In total, for analysis we have 1915 satellites, which were filtered (present the filtering process, maybe explained before), and 44 clusters. Each cluster can have around 18 to 109 satellites orbiting them, so from this we know the interactions are gonna be chaotic. That is why we want to find sistematic relationships between variables and their physical explanations. *refer first figure, so we can see that each line has it's own path, and some lose mass faster than others. We want to know why this is. There is also quite an evident amount of special cases, where they lose mass and later even gain mass, we can also see the lines have an exact duration, some last longer than others (this is as also explained before, of the rules in the simulation, which eliminates the object instead of waiting for it to fall to 0% mass, it deletes it after a certain mass range; this was so the computation cost was lowered), which means that the data that we have is gonna be diverse. We will have short lines that might last 2 Gyr, or long lines that last 10 Gyr, and their effects will all be studied together, meaning, regardless of their situation we want to see if there is a variable that they both have an effect on the mass loss of both satellites. So, to study them in bulk, we first create a new plot.



We now create the same plot showing the evolution lines, but now we separate between a few known variables that affect mass loss. The most important feature of DM mass loss in clusters is Rperi (as shown by Rory Smith in \cite{RorySmith}), so we show 3 satellites which have the lowest size of rperi, meaning they have crossed really close to the center of the cluster at pericenter, and 3 satellites which have the highest size of rperi, meaning they haven't actually interacted heavily with the center of the cluster. Doing this, we can see that this paramater shows a direct relationship with how fast these objects lose mass, since the blue lines lose mass far more early than the red lines. But, as we have explained, we want to find a sistematic relation, meaning a way to know that every satellite will lose mass fast because of a certain variable. We have seen these 6 examples, but we have 1915 in total. We want to analyze them all together to actually confirm that, for example, rperi is a direct teller of fast mass loss. And as we can see in the figure, and in others we analyzed (which will be in the appendix), there can be two lines with the same low rperi, but they can be really distinct, and we cannot surely just predict how fast the satellite loses mass by just knowing the rperi. These are complicated and chaotic physical interactions, so they must be analyzed thoroughly and we cannot simply attribute everything to one variable. Since the evolution lines can be astoundingly different, but have the same rperis.



So now, to work with all of the satellites, we now use another plot to fit them all, a histogram. Nevertheless, this histogram must show all of them, and show a clear representation of the mass loss in each of them. So, to do this, we create a new variable, which will measure how much time it took each of the satellites to reach a certain DM mass percentage. For example, the amount of time that it took the satellite to reach 75% total mass (meaning it lost 25%), since infall. We will also  do this for 50% and 25%. So now, we can plot a histogram distribution with this new variable, which can be compared easily. To show how it works as well as the figures we have just shown, we compare the time it took to get to 75% mass for satellites with low rperi against high rperi. From before, we expect to find that most objects that have low rperi must have lost a lot of mass early. So the time variable for 75% mass reached must be really low. In the figure \ref{fig:discriHist75%} we can now see that there is an astounding difference between the mean of the high and low populations. We can also see this is true for 75% mass and 50% mass, meaning this parameter affects the whole evolution of the satellites, increasing the mass loss early and later in the simulation. We will see later that other features do not affect the late stages of evolution (maybe because they have dissapeared before getting to 50% or 25%, this is also important), but only early stages, on reaching 75% total mass.

With this new plot, we can now visually represent the effects of all of the variables in the simulation, and see if their high to low counterparts actually change how fast they lose mass. So we now find the following new interesting variables:

- fdmpk
- mclinf
- mratinf
- tlookback_peri
- conc
- nsats
- pkmsnap
- vperpinf
- rperi
- massinf
- peakmmean
- SpinBullock

These are different in their own ways. For example, conc, nsats and SpinBullock only have 44 different numbers. That is because they are a physical variable of the cluster, not of each satellite, so in this case, most different satellites will have the same conc, since they are both part of the same cluster. This is important, since later we will need to make the distinction between satellites from the same cluster and from different clusters. The rest variables are all different, but they may have some relationships with eachother, for example, mratinf, which is the ratio of mass sat/cluster at infall, takes into account massinf and mclinf, so if there is, for example, a faster mass loss because of high mclinf, this will likely be the same case in mratinf. If we do compare them though, with the next plots that we will look at, we will see that some variables in this histogram have little to no effect, but in the next plots they change the distributions greatly. This is because we now know there is more variables in play -other than rperi- so we must now explore the relationship of these new variables. To do so, we now create scatter plots with this new variables, to see if they are related to each other, and to see how the mass loss affect them.



These new contour plots now show us the effects of these different variables. We need to find relations, because if we don't, we won't know the nature of these satellites and their environment. This is also key, since we will later try to use machine learning, and we need to know these variables well if we want to do so. The first relationship that we show is the same shown in Rory's work, the rperi-vperp relation. This is one of the strongest relationships in the simulation, since the perpendicular velocity directly affects how close to the center of the cluster the satellite falls, a high vperp means a high rperi. When seen in the 75%mass histogram, we see if we compare the histograms of rperi and vperp, they both resemble really closely the same histogram, which means they both affect in the same amount the mass loss. But not because of just being a variable, but because vperp is the one that creates a higher rperi, so the effects of vperp on the mass loss are directly passed to the rperi, hence we see the almost exact same histogram distribution. So now, this is one of the few examples that we need to have in mind. Know the relationship between variables, as well as how they affect the mass loss -directly or indirectly-, and to find, like this one, that the mass loss is because of vperp and isn't -physically- because of rperi, they are both just an effect of vperp. Nevertheless, we create more plots like this and find another great relationship, the time since the last merger and the width of the cluster. This both, as seen before, are repeated variables, since multiple satellites can have the same host cluster, we only have 44 of both. But, before we didn't see much of a difference in mass loss, now if we see the relationship between them in the countour plot, we find that the width can be related to the time since a big merger merged with the cluster, showing that there is a niegative relation, closer to 0 width, means a cluster has recently been merged (scaleoflastMM = 1, now in the scale of the universe). This is fascinating when also adding another variable discriminating in groups, the concentration parameter -also of only 44 clusters- shows that a less concentrated cluster has problably been recently merged and have a width of 0.



Solo 60 de los 479 top 25% peakmmean satellites pasan el 200% fdminf. 458 pasan el 100%.



### 75%mass

- mass ratio mas negativo masa mas lenta y peri levemente mas chico.
- Spin mas bajo perdida mas rapida y peri mas pequeño
- Cuando ocurrio peri (Universe time,lookback), mas corto es masa mas lenta pero dist. pericentro mas pequeña
- Cuando ocurrio infall desde peri (Universe time), mas corto es masa mas lenta pero dist. peri mas pequeño.
- Snapperi = snapinf = infsnapU (invertido), mas corto masa mas lenta pero peri mas pequeño
- V total gran efecto en dist.peri, mas lento peri mas pequeño, ningun efecto en masa 
- mass ratio mas negativo masa mas lenta y peri mas chico.
- Cluster mass ningun efecto en masa pero gran correlacion en rperi
- Sat. mass mas masivo masa mas rapida y peri mas pequeño (efecto parecido pero mucho menos prominente en peak mass)
- Mayor conc, perdida mas rapida peri mas pequeño.
- tsnatptkperi a mayor mas rapida y peri mas grande
- Tlookback_peri = snapperi
- peritkpeaksnap (Tiempo al peak desde peri?)
- snaptkperisnap (Cuando cayó desde peri?)
- Cuando llegó a peak(?)

### 50%mass

- finalmass correlacionado con el feature
- cuando ocurrio el peak leve
- mayor spin, perdida de masa mas lenta
- mayor conc, perdida mas rapida
- Cuando ocurrio peri (Universe time), mas corto es masa mas lenta pero dist. pericentro mas pequeño
- Cuando ocurrio infall desde peri (Universe time), mas corto es masa mas lenta pero dist. peri mas pequeño.
- Snapperi = snapinf = infsnapU (invertido), mas corto masa mas lenta pero peri mas pequeño
- mass ratio mas negativo masa mas lenta y peri mas chico.
- Cluster mass ningun efecto en masa pero gran correlacion en rperi
- Sat. mass mas masivo masa mas rapida y peri mas pequeño (efecto parecido pero mucho menos prominente en peak mass)

### Ningun efecto

- Scale of last Major Merger
- Ctoa,btoa (width)
- inftkpeaksnap
- fml_b4inf (mass lost b4 infall)
- fdmpk (fraccion de masa al peak?)
- snaptkpeaksnap (Cuando cayo desde peak)


### Lista de variables que afectan el tiempo para llegar 75% de masa:

- snapinf (tambien levemente relacionada con rperi)
- vperpinf (uno a uno relacionado con rperi)
- tsnaptktperi (casi ninguna relacion con rperi)
- massinf
- snaptkperisnap
- tlookback_peri (leve efecto en rperi y 75%mass)
- snapperi (muy leve efecto, parecido a tlookback_peri)
- Obviamente *25%mass* apunta a que se pierde más 50%mass, si perdio 25%mass rapido, perdió 50%mass rapido igual. (Mediana relacion con rperi)
- peakmmean (mediano efecto)
- 75%massperi
- mratInf1

### Lista que no afectan en lo absoluto:

- vtotinf (mediana-alta relacion con rperi)
- SpinBullock
- snaptkpeaksnap
- nsats
- pkmsnap
- mratinf
- solMM
- peritkpeaksnap
- infsnapU (muy leve relacion con rperi)
- fml_b4inf (muy leve con rperi)
- btoa
- 25%massperi
- inftkpeaksnap (muy muy leve, imperceptible)
- ctoa
- mclinf (leve-mediana relacion con rperi)
- fdmpk
- fml_b4inf
- 25%massperi

### Lista de variables que afectan el tiempo para llegar 50% de masa:

- vperpinf (uno a uno relacionado con rperi)
- tsnaptktperi (casi ninguna relacion con rperi)
- massinf
- snaptkperisnap
- tlookback_peri (mediano efecto en rperi)
- snapperi (muy leve efecto, parecido a tlookback_peri)
- Obviamente *25%mass* apunta a que se pierde más 50%mass, si perdio 25%mass rapido, perdió 50%mass rapido igual. (Mediana relacion con rperi)
- snapperi (mediano, alta relacion con rperi) = snapinf
- snapinf (igual leve, mediana relacion con rperi)
- infsnapU (leve)
- 50%massperi
- 25%massperi
- tsnaptktperi (mediano con rperi tmb)
- 75%mass
- SpinBullock (leve efecto en rperi)

### Lista que no afectan:

- vtotinf (mediana-alta relacion con rperi)
- mratInf1 (log)
- snaptkpeaksnap
- nsats
- pkmsnap (leve efecto, pero casi nada. mediana relacion con rperi)
- mratinf
- solMM
- btoa
- peritkpeaksnap
- ctoa
- conc (leve relacion con rperi)
- mclinf (alta-mediana relacion con rperi)
- fdmpk
- massinf
- inftkpeaksnap
- peakmmean


Este grafico tiene en el eje X, logaritmo de la masa del cluster en infall. En el eje y tengo el logaritmo del ratio de masa.  Podemos ver que hay un limite claro, a medida que aumenta la masa del cluster, el ratio de masa tiene un limite. Este grafico muestra que a medida que la masa del cluster aumenta, hay mas variedad de satelites, de baja y alta masa. Mientras que para clusters de baja masa, solo tenemos satelites de baja masa. Esto tiene sentido, ya que un cluster mas masivo debe atraer mas objetos en general, pero especialmente atrae los objetos pesados. 





Como siempre rperi es el mejor feature de perdida de masa. Luego, tenemos uno casi importante mratinf, el cual no muestra mucha promesa para satelites muy pequeños, excepto para los que si se comparan con la masa del cluster, estos muestran una perdida más rapida de masa que los demas. Otra buena variable es massinf, a mayor masa, la perdida de masa es más rapida.

Por otro lado, tenemos un patron extraño. Al dividirlos en estos tres grupos, de bajo, medio y alto, hay ciertas variables que muestran que los bajo pierden masa rapido, luego los altos pierden un poco y los medianos no pierden masa más rapido. Uno de estos es pkmsnap. De todas maneras este no logra pasar el limite de CI 95%, asi que no es tan directo. Otro es scaleoflastMM, esta variable rara indica cuanto tiempo paso desde ultima la mayor fusión (usando la escala del universo). So, low solMM es que hace poco ocurrió su fusión (tarde en el universo), por lo que el sistema no está relajado, en la misma grafica, podemos ver que mas o menos se pierde masa más rapido. Sin embargo, nuevamente, para este grupo extraño, para los medium solMM, realmente no se puede decir lo mismo. Al ver el paso a la variable 50%mass, podemos ver que solMM ya no importa y todos son mas o menos el mismo, por lo que puede solo ser un indicador para objetos recientes y no tardios, ya que no afecta directamente a la evolución entera del satelite, solo la inicial (como es el ambiente, denso, masivo, etc). Otra variable extraña, la cual llamare variables indirectas influyentes (II), SpinBullock, nos dice como es el spin del cluster de los clusters, al igual que solMM, este tiene un numero más pequeño de datos, es decir, solo tenemos un dato por cluster, por lo que varios satelites se repiten con el mismo valor, ya que un cluster puede tener varios satelites orbitandolo y interactuando. Podriamos decir que el hecho de que estos numeros se repitan en varios satelites provoca el extraño comportamiento en las barras, sin embargo, no podemos decir lo mismo si halamos de pkmsnap, el cual es continuo y diferente para cada satelite. De todas maneras, SpinBullock muestra nuevamente el misterioso patron, Low SB pierde masa rapidamente, medium no pierde masa rapidamente y high está entre medio los dos. Esto puede ser más que una interaccion o directo causamiento en los efectos fisicos del satelite, en que estas variables (SpinBullock y solMM,etc) están correlacionadas entre ellas, ya que son dependientes. Si el cluster se combinó con un satelite masivo, el spin probablemente cambie severamente, por lo que al ver los por separado, vemos el mismo efecto en la perdida de masa. 

Finalmente, tenemos otra variable con el patron extraño, si no menos prominente: snapperi. Esta no tiene ninguna relación con solMM ni SB, ya que cada satelite tiene su valor de snapperi, todas cayeron en distintos momentos, y por lo tanto llegaron al pericentro en distintos momentos. Por lo mismo, esta variable se puede relacionar con la que hablamos al principio, pkmsnap, ya que ambas son variables dependientes del tiempo y que además, dependen del objeto y de cuando cayo. Al igual que las anteriores variables, a snapperi bajo, es decir, significa que el objeto llegó rapidamente al pericentro, por lo que pierde masa más rapidamente. 

Como extra, tenemos variables que realmente no tuvieron relacion alguna, como mclinf y nsats. SIn embargo, al cambiar al 50%mass, podemos ver un cambio drastico en mclinf. Ahora si pasa tiempo, mclinf causa rapida perdida de masa si la masa del cluster es grande. Esto es solo visible al ver 50%mass, el cual pasa mucho tiempo despues de 75%mass en algunos casos.