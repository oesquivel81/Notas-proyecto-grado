# Notas del proyecto de grado

Este repositorio reúne notas y avances del proyecto de grado. Esta página inicia la formalización de una estructura de teoría de grafos en la que cada nodo está asociado con un espacio euclidiano. El primer objetivo es definir el objeto matemático; todavía no se plantea una función objetivo ni se resuelve un problema de optimización.

## 1. Idea inicial

Cada nodo del grafo representa un espacio donde se describen entidades (por ejemplo, productos). Las entidades asociadas a un nodo se representan como puntos de ese espacio. Esto permite definir distancias **dentro de cada nodo**.

En esta primera etapa:

- el grafo describe los nodos y sus relaciones de adyacencia;
- cada nodo tiene asociado un espacio euclidiano;
- las entidades de un nodo se representan mediante puntos de su espacio;
- no se define todavía una distancia entre nodos;
- no se define todavía un algoritmo de agrupamiento ni un problema de optimización.

## 2. Grafo base

Sea

$$
G=(V,E),
$$

donde:

- $V$ es un conjunto finito o numerable de nodos;
- $E\subseteq V\times V$ es el conjunto de aristas que expresa qué pares de nodos están relacionados.

Por ahora, las aristas solo indican una relación de adyacencia. No se les asigna peso ni interpretación geométrica adicional. Si el dominio requiere relaciones no dirigidas, se puede imponer que $(u,v)\in E$ implique $(v,u)\in E$; esa elección queda pendiente.

## 3. Espacio asociado a cada nodo

A cada nodo $v\in V$ se le asocia un espacio vectorial real de dimensión finita con producto interno:

$$
\mathcal{X}_v=(X_v,\langle\cdot,\cdot\rangle_v),
\qquad
X_v\cong\mathbb{R}^{d_v},
$$

donde $d_v\in\mathbb{N}$ puede depender del nodo. El producto interno induce la norma

$$
\|x\|_v=\sqrt{\langle x,x\rangle_v},
\qquad x\in X_v.
$$

Así, el espacio euclidiano del nodo $v$ se entiende como el par formado por el espacio vectorial $X_v$ y su producto interno. No se supone que todos los nodos tengan la misma dimensión.

### Distancia local

Para dos puntos $x,y\in X_v$, se define la distancia euclidiana local:

$$
d_v(x,y)=\|x-y\|_v
=\sqrt{\langle x-y,x-y\rangle_v}.
$$

Esta distancia solo compara puntos que pertenecen al mismo espacio $X_v$. Una comparación entre puntos de nodos distintos requeriría definir primero una estructura adicional.

## 4. Entidades representadas en los nodos

Sea $P_v$ el conjunto de entidades asignadas al nodo $v$. Por ejemplo, $P_v$ podría contener productos, pero la definición no depende de un tipo particular de entidad.

Para representar las entidades como puntos del espacio asociado, se introduce una aplicación:

$$
\phi_v:P_v\longrightarrow X_v.
$$

La imagen $\phi_v(p)$ es la representación de la entidad $p\in P_v$ dentro del nodo $v$. La distancia entre las representaciones de dos entidades del mismo nodo queda definida por

$$
\delta_v(p,q)
=d_v\bigl(\phi_v(p),\phi_v(q)\bigr),
\qquad p,q\in P_v.
$$

Si dos entidades distintas reciben el mismo punto, entonces $\delta_v(p,q)=0$. Para que $\delta_v$ sea una métrica estricta sobre $P_v$, la aplicación $\phi_v$ tendría que ser inyectiva. No se impone todavía esa condición: se decidirá según cómo se construyan las representaciones.

## 5. Objeto matemático provisional

La estructura que se propone estudiar en esta etapa puede escribirse como

$$
\mathfrak{G}
=
\left(
V,E,
\{(X_v,\langle\cdot,\cdot\rangle_v)\}_{v\in V},
\{P_v\}_{v\in V},
\{\phi_v\}_{v\in V}
\right).
$$

Este objeto combina:

1. un grafo $G=(V,E)$;
2. un espacio euclidiano asociado a cada nodo;
3. un conjunto de entidades por nodo;
4. una representación de esas entidades como puntos del espacio correspondiente.

La expresión “nodo como espacio” se formaliza aquí asociando a cada vértice $v$ un espacio $\mathcal{X}_v$. En el grafo, $v$ sigue siendo el identificador del nodo; $\mathcal{X}_v$ especifica su estructura geométrica interna.

## 6. Clusters: notación inicial

Si se desea hablar de un cluster dentro del nodo $v$, inicialmente se puede representar como un subconjunto

$$
C\subseteq P_v.
$$

Su conjunto de representaciones es

$$
\phi_v(C)=\{\phi_v(p):p\in C\}\subseteq X_v.
$$

Esto solo define cómo escribir un cluster y ubicarlo en el espacio. Aún no determina qué significa que un cluster sea “bueno”, cómo se calcula, ni cómo se compara con otros clusters.

## 7. Alcance de esta formalización

En esta primera versión **no** se especifican:

- el significado de las aristas más allá de la adyacencia;
- las dimensiones $d_v$ ni las coordenadas de las entidades;
- una métrica o transformación para comparar espacios de nodos distintos;
- una función de similitud, un método de clustering o una función objetivo;
- restricciones, algoritmo o solución de optimización.

Estos elementos se agregarán después de acordar la estructura del objeto y el significado de sus componentes.

## 8. Siguientes decisiones matemáticas

Para continuar la formalización habrá que precisar, en este orden:

1. qué representa un nodo en el dominio y cómo se asignan entidades a nodos;
2. cómo se construye $\phi_v$ y qué características describen a cada entidad;
3. si las dimensiones $d_v$ son iguales o pueden variar;
4. qué significado tendrán las aristas y si llevarán atributos o pesos;
5. si se necesita comparar entidades de nodos distintos y qué estructura adicional permitiría hacerlo;
6. qué noción de cluster interesa antes de formular una posible optimización.

La optimización se formulará solo después de fijar estas definiciones.
