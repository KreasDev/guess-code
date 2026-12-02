# Pseudocódigo — EDA (Algoritmo de Estimación de Distribuciones)

Metaheurística para descubrir la combinación secreta de 5 posiciones.
La metaheurística **no accede a la secreta**; solo evalúa la función objetivo.

## Función objetivo (independiente de la metaheurística)

```
funcion f(x):                      # x = vector de 5 valores (0..8)
    aciertos = 0
    para i = 0 .. 4:
        si x[i] == secreta[i]:     # comparación que hace el "entorno", no la metaheurística
            aciertos += 1
    evaluaciones += 1              # se registra cada evaluación
    retornar aciertos             # valor entero 0..5 ; 5 = óptimo
```

## Algoritmo EDA

```
ALGORITMO EDA
Entradas: N (población), M (seleccionados), alpha (tasa de aprendizaje),
          eps (suavizado de Laplace), max_gen (límite de generaciones)

1.  Inicializar el modelo probabilístico P como matriz 5 x 9
        P[i][v] = 1/9   para toda posición i y valor v        # categórico univariado
2.  mejor_solucion = nulo ;  mejor_fitness = -1
3.  curva = [ ]                                               # para la gráfica de convergencia

4.  para gen = 1 .. max_gen:

        # (a) generar la población muestreando el modelo
        poblacion = [ ]
        repetir N veces:
            individuo = vector de 5
            para i = 0 .. 4:
                individuo[i] = muestrear_valor_segun( P[i] )  # ruleta sobre P[i][0..8]
            poblacion.añadir(individuo)

        # (b) evaluar la población con la función objetivo
        para cada individuo en poblacion:
            fit[individuo] = f(individuo)

        # (c) actualizar la mejor solución global y mostrarla
        g = individuo con mayor fit de esta generación
        si fit[g] > mejor_fitness:
            mejor_fitness = fit[g] ;  mejor_solucion = g
            imprimir "Generación", gen, mejor_solucion, "f =", mejor_fitness
        curva.añadir(mejor_fitness)

        # (d) criterio de paro: óptimo encontrado
        si mejor_fitness == 5:
            romper

        # (e) selección por truncamiento: los M mejores
        seleccionados = los M individuos con mayor fit

        # (f) estimar el nuevo modelo (con suavizado de Laplace)
        para i = 0 .. 4:
            para v = 0 .. 8:
                conteo = nº de seleccionados con valor v en la posición i
                P_est[i][v] = (conteo + eps) / (M + 9*eps)

        # (g) actualizar el modelo con tasa de aprendizaje (anti-colapso)
        para i, v:
            P[i][v] = (1 - alpha) * P[i][v] + alpha * P_est[i][v]

5.  retornar mejor_solucion, mejor_fitness, gen (iteraciones),
             evaluaciones, tiempo, curva
```

## Notas

- **Separabilidad:** como `f` suma aciertos por posición, el modelo univariado 5×9
  basta: la marginal de cada posición converge al valor correcto.
- **Suavizado de Laplace (`eps`)** y **tasa de aprendizaje (`alpha`)** evitan que una
  probabilidad caiga a 0 y que el modelo colapse antes de tiempo (mantienen diversidad).
- **Muestreo por ruleta:** se acumulan las probabilidades de la fila `P[i]` y se compara
  un número aleatorio en [0,1) contra la acumulada para elegir el valor.
