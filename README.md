# Guess Code — descubrimiento de canicas con una metaheurística (EDA)

Este repo tiene **dos partes**:

1. **El programa de la práctica** (`guesscode_eda.py`) — el entregable. Descubre una
   combinación secreta de 5 posiciones con un **EDA**, usando como función objetivo
   el **número de aciertos exactos** (0–5). El usuario introduce la secreta; la
   metaheurística solo consulta la función objetivo, nunca la secreta.
2. **El extra** (`solver.py` + `connector_adb.py`) — resuelve el **juego real**
   "Guess the Code" (variante de Mastermind, con pistas de *negros y blancos* y
   límite de 12 intentos) y hasta lo juega solo en un Android por ADB. Va más allá
   de lo que pide la práctica.

Valores (0–8): `0 Vacío · 1 Rojo · 2 Azul · 3 Verde · 4 Amarillo · 5 Naranja · 6 Morado · 7 Rosa · 8 Negro`.
Espacio de búsqueda: 9⁵ = 59 049 (repeticiones y varios vacíos permitidos).

## Requisitos

```
pip install numpy matplotlib       # programa de la práctica
pip install pillow                 # además, para el conector del extra
```

---

## 1) Programa de la práctica — `guesscode_eda.py`

**Función objetivo** (independiente de la metaheurística): `f(x)` = nº de posiciones
que coinciden exactamente con la secreta (0–5). Se maximiza hasta 5.

**Cómo correrlo:**

```
python guesscode_eda.py               # interactivo: pide la secreta
python guesscode_eda.py 1 2 0 4 1     # ejecuta con esa secreta (sin input)
python guesscode_eda.py exp           # experimento: 10 secretas x 5 semillas = 50 ejecuciones
```

Qué muestra: la mejor solución por generación, las **iteraciones**, las
**evaluaciones** de la función objetivo, el **tiempo**, y guarda la **gráfica de
convergencia** (`convergencia.png`). El modo `exp` imprime la tabla de las 50
ejecuciones, la guarda en `resultados_50.csv` y calcula promedios, desviación
estándar y % de éxito.

**El EDA (Alternativa C):** matriz de probabilidades **5×9** inicializada a 1/9.
Cada generación: muestrea una población → evalúa `f` → selecciona los mejores
(truncamiento) → reestima las probabilidades (con **suavizado de Laplace**) y las
mezcla con tasa de aprendizaje → repite hasta `f=5` o el límite de generaciones.

### Parámetros (`ParametrosEDA`)

| Parámetro | Valor | Justificación |
|---|---|---|
| Población `N` | 200 | Buena diversidad por generación; el coste de evaluar es mínimo. |
| Selección `M` | 100 (50 %) | Truncamiento equilibrado exploración/convergencia. |
| `alpha` (aprendizaje) | 0.3 | Actualización incremental para no colapsar el modelo (anti-convergencia prematura). |
| `eps` (Laplace) | 1.0 | Evita probabilidades 0 y mantiene diversidad. |
| `max_generaciones` | 200 | Límite de seguridad (en la práctica converge en ~7). |

> Son los parámetros que usamos en el proyecto. Con esta función objetivo
> (separable por posición) el EDA converge muy rápido; una población menor
> reduciría el nº de evaluaciones si se desea.

---

## 2) Extra — juego real (Mastermind): `solver.py` + `connector_adb.py`

Aquí la función objetivo es distinta: el juego devuelve **negros** (color y posición
correctos) y **blancos** (color correcto, posición incorrecta), y hay solo 12
intentos. El solver busca candidatos **consistentes** con todas las pistas.

```
python solver.py           # 300 partidas simuladas + métricas
python solver.py 50        # 50 partidas
python connector_adb.py 5  # juega 5 partidas reales en el teléfono (requiere ADB)
```

El conector usa coordenadas en **fracciones de pantalla**, lee los *pegs* por visión
(detección de blobs) y detecta la victoria por el diálogo "You Win!".
En *Settings* del juego: **Allow Repeats = ON** y **Allow Empty Spaces = ON**.
