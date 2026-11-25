# Guess the Code — Solver con EDA

Resuelve el juego **"Guess the Code / Crack the Code"** (variante de Mastermind)
con una metaheurística **EDA** (Estimation of Distribution Algorithm).

Config objetivo (dificultad difícil): **5 posiciones, 9 valores** (8 colores + VACÍO),
**repeticiones permitidas**, **12 intentos**.

## Archivos

| Archivo | Qué es |
|---|---|
| `solver.py` | **El solver EDA** (lo relevante para la clase). Autónomo: incluye el algoritmo, un simulador para probarlo y un banco de pruebas. No depende del teléfono. |
| `connector_adb.py` | **Extra**: conecta el solver al juego real en un Android por ADB (lo juega solo). |

## Requisitos

```
pip install numpy pillow
```

Para el conector (extra): `adb` instalado y un teléfono Android con depuración USB.

## Cómo correr el SOLVER (lo principal)

Una partida de ejemplo (paso a paso) + un banco de pruebas de N partidas:

```
python solver.py           # 300 partidas por defecto
python solver.py 50        # 50 partidas
```

Verás, por turno: el **intento**, la **retroalimentación** (negros/blancos),
los **candidatos consistentes** restantes y el **fitness** (0 = consistente),
y al final la solución y las métricas (% resueltas, intentos medios).

Usarlo desde tu propio código:

```python
from solver import EDASolver, GameConfig, EDAParams

solver = EDASolver(GameConfig(), EDAParams())
history = []                              # lista de (intento, negros, blancos)
guess = solver.propose_guess(history)     # pide el siguiente intento
# ... juegas 'guess', obtienes (negros, blancos) ...
history.append((guess, negros, blancos))
# repites hasta negros == 5
```

### Parámetros del EDA (`EDAParams`)
`population` (N), `selected` (M, truncamiento), `alpha` (tasa de aprendizaje),
`eps` (Laplace), `pool_target`, `max_gen`, `w_n`/`w_b` (pesos del fitness),
`selection` (`"random"` o `"minimax"`).

## Cómo correr el CONECTOR (extra, juega el teléfono real)

1. Conecta el teléfono por USB con **depuración USB** autorizada.
2. En el juego, activa en *Settings*: **Allow Repeats = ON** y **Allow Empty Spaces = ON**.
3. Abre una partida **difícil nueva** (5 posiciones).
4. Ejecuta:

```
python connector_adb.py        # 1 partida
python connector_adb.py 5      # 5 partidas seguidas
```

El conector usa coordenadas en **fracciones de pantalla** (detecta la resolución
con `wm size`), así que debería funcionar en otros dispositivos con el mismo layout.
Lee la retroalimentación detectando los *pegs* por visión (detección de blobs).

## Cómo funciona (resumen)

- El EDA mantiene una **matriz 5×9** de probabilidades `P[posición][color]`.
- Cada turno: muestrea candidatos → los evalúa con un **fitness de inconsistencia**
  contra el historial (0 = compatible con todas las pistas) → se queda con los
  mejores → reestima la matriz (con Laplace y tasa de aprendizaje) → repite.
- Juega un candidato **consistente**; cada pista recorta el espacio hasta dar con la secreta.
