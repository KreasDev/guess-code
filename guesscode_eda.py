"""
Guess Code - descubrimiento de una combinacion de canicas mediante una
METAHEURISTICA: Algoritmo de Estimacion de Distribuciones (EDA).

Cumple la practica: el programa pide una combinacion secreta de 5 posiciones,
y una metaheuristica la descubre usando SOLO la funcion objetivo (numero de
posiciones que coinciden exactamente, 0..5), sin consultar la secreta.

Valores (0..8):
  0 Vacio | 1 Rojo | 2 Azul | 3 Verde | 4 Amarillo | 5 Naranja | 6 Morado | 7 Rosa | 8 Negro
Espacio de busqueda: 9^5 = 59,049 (se permiten repeticiones y varios vacios).

Uso:
  python guesscode_eda.py                 -> modo interactivo (pide la secreta)
  python guesscode_eda.py 1 2 0 4 1       -> ejecuta con esa secreta (sin input)
  python guesscode_eda.py exp             -> experimento: 10 secretas x 5 semillas = 50 ejecuciones
"""

from __future__ import annotations

import statistics
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Problema
# --------------------------------------------------------------------------- #
N_POS = 5          # posiciones
N_VALUES = 9       # valores posibles por posicion (0..8)

COLORES = {0: "Vacio", 1: "Rojo", 2: "Azul", 3: "Verde", 4: "Amarillo",
           5: "Naranja", 6: "Morado", 7: "Rosa", 8: "Negro"}


# --------------------------------------------------------------------------- #
# Funcion objetivo (INDEPENDIENTE de la metaheuristica)
# --------------------------------------------------------------------------- #
class FuncionObjetivo:
    """f(x) = numero de posiciones que coinciden EXACTAMENTE con la secreta (0..5).

    La metaheuristica solo puede llamar a esta funcion; nunca ve la secreta.
    Cuenta cuantas veces se evalua (requisito: registrar evaluaciones).
    """

    def __init__(self, secreta: Sequence[int]):
        self._secreta = tuple(secreta)
        self.evaluaciones = 0

    def __call__(self, candidata: Sequence[int]) -> int:
        self.evaluaciones += 1
        return sum(1 for c, s in zip(candidata, self._secreta) if c == s)


# --------------------------------------------------------------------------- #
# Parametros del EDA (los que usamos en el proyecto)
# --------------------------------------------------------------------------- #
@dataclass
class ParametrosEDA:
    poblacion: int = 200      # N: individuos por generacion
    seleccionados: int = 100  # M: mejores para estimar el modelo (truncamiento 50%)
    alpha: float = 0.3        # tasa de aprendizaje (anti-colapso)
    eps: float = 1.0          # suavizado de Laplace
    max_generaciones: int = 200


# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
@dataclass
class ResultadoEDA:
    mejor_solucion: Tuple[int, ...]
    mejor_fitness: int
    generaciones: int
    evaluaciones: int
    tiempo: float
    exito: bool
    curva: List[int]          # mejor fitness acumulado por generacion (convergencia)


def _muestrear(modelo: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Genera n individuos (n x 5) muestreando cada posicion segun su marginal."""
    cum = np.cumsum(modelo, axis=1)
    r = rng.random((n, N_POS))
    pop = np.empty((n, N_POS), dtype=np.int64)
    for i in range(N_POS):
        pop[:, i] = np.searchsorted(cum[i], r[:, i], side="right")
    np.clip(pop, 0, N_VALUES - 1, out=pop)
    return pop


def _estimar_modelo(seleccionados: np.ndarray, eps: float) -> np.ndarray:
    """Reestima la matriz 5x9 desde los seleccionados, con suavizado de Laplace."""
    M = seleccionados.shape[0]
    est = np.empty((N_POS, N_VALUES))
    for i in range(N_POS):
        conteo = np.bincount(seleccionados[:, i], minlength=N_VALUES)
        est[i] = (conteo + eps) / (M + N_VALUES * eps)
    return est


def eda(objetivo: FuncionObjetivo, params: ParametrosEDA,
        rng: np.random.Generator, verbose: bool = False) -> ResultadoEDA:
    """Ejecuta el EDA maximizando la funcion objetivo hasta llegar a 5 o al limite."""
    t0 = time.perf_counter()

    # (1) modelo probabilistico categorico univariado, inicial 1/9
    modelo = np.full((N_POS, N_VALUES), 1.0 / N_VALUES)

    mejor_sol: Optional[Tuple[int, ...]] = None
    mejor_fit = -1
    curva: List[int] = []
    gen = 0

    for gen in range(1, params.max_generaciones + 1):
        # muestrear y evaluar la poblacion
        pop = _muestrear(modelo, params.poblacion, rng)
        fits = np.fromiter((objetivo(ind) for ind in pop), dtype=np.int64,
                           count=params.poblacion)

        # mejor de la generacion / mejor global
        gi = int(fits.argmax())
        if int(fits[gi]) > mejor_fit:
            mejor_fit = int(fits[gi])
            mejor_sol = tuple(int(x) for x in pop[gi])
            if verbose:
                print(f"Generacion {gen:3d}: {list(mejor_sol)} f={mejor_fit}")
        curva.append(mejor_fit)

        if mejor_fit == N_POS:            # optimo encontrado
            break

        # (2) seleccionar los mejores M (truncamiento)
        orden = np.argsort(-fits, kind="stable")
        seleccionados = pop[orden[:params.seleccionados]]

        # (3) estimar modelo (Laplace) y (4) actualizar con tasa de aprendizaje
        est = _estimar_modelo(seleccionados, params.eps)
        modelo = (1.0 - params.alpha) * modelo + params.alpha * est

    tiempo = time.perf_counter() - t0
    return ResultadoEDA(mejor_sol, mejor_fit, gen, objetivo.evaluaciones,
                        tiempo, mejor_fit == N_POS, curva)


# --------------------------------------------------------------------------- #
# Validacion de entrada
# --------------------------------------------------------------------------- #
def validar_secreta(valores: Sequence[int]) -> Tuple[int, ...]:
    if len(valores) != N_POS:
        raise ValueError(f"Se requieren exactamente {N_POS} valores.")
    for v in valores:
        if not (0 <= v <= 8):
            raise ValueError(f"Valor fuera de rango (0-8): {v}")
    return tuple(valores)


def _nombres(sol: Sequence[int]) -> str:
    return ", ".join(COLORES[v] for v in sol)


# --------------------------------------------------------------------------- #
# Grafica de convergencia
# --------------------------------------------------------------------------- #
def grafica_convergencia(curva: List[int], ruta: str, titulo: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gens = list(range(1, len(curva) + 1))
    plt.figure(figsize=(8, 4.5))
    plt.step(gens, curva, where="post", color="#2563eb", linewidth=2)
    plt.scatter([gens[-1]], [curva[-1]], color="#16a34a", zorder=5,
                label=f"mejor f={curva[-1]}")
    plt.title(titulo)
    plt.xlabel("Generacion")
    plt.ylabel("Mejor fitness (aciertos exactos)")
    plt.ylim(-0.2, N_POS + 0.3)
    plt.yticks(range(0, N_POS + 1))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ruta, dpi=120)
    plt.close()


# --------------------------------------------------------------------------- #
# Una ejecucion completa + reporte en consola
# --------------------------------------------------------------------------- #
def ejecutar(secreta: Sequence[int], params: ParametrosEDA,
             seed: Optional[int] = None, verbose: bool = True,
             grafica: Optional[str] = None) -> ResultadoEDA:
    secreta = validar_secreta(secreta)
    rng = np.random.default_rng(seed)
    objetivo = FuncionObjetivo(secreta)

    if verbose:
        print("=" * 56)
        print("DESCUBRIMIENTO DE CANICAS")
        print("Metaheuristica: Algoritmo de Estimacion de Distribuciones (EDA)")
        print("=" * 56)
        print(f"Combinacion secreta: {list(secreta)}  ({_nombres(secreta)})")
        print("\nIniciando busqueda...\n")

    res = eda(objetivo, params, rng, verbose=verbose)

    if verbose:
        print("\n" + "-" * 56)
        if res.exito:
            print("SOLUCION OPTIMA ENCONTRADA")
        else:
            print("NO se encontro la solucion dentro del limite")
        print(f"Combinacion encontrada: {list(res.mejor_solucion)}  ({_nombres(res.mejor_solucion)})")
        print(f"Coincidencias: {res.mejor_fitness} de {N_POS}")
        print(f"Generaciones (iteraciones): {res.generaciones}")
        print(f"Evaluaciones de f: {res.evaluaciones}")
        print(f"Tiempo: {res.tiempo:.4f} segundos")
        print("-" * 56)

    if grafica:
        grafica_convergencia(res.curva, grafica,
                             f"Convergencia EDA - secreta {list(secreta)}")
        if verbose:
            print(f"Grafica de convergencia guardada en: {grafica}")

    return res


# --------------------------------------------------------------------------- #
# Experimento: 10 secretas x 5 semillas = 50 ejecuciones
# --------------------------------------------------------------------------- #
PRUEBAS = [
    ([1, 2, 3, 4, 5], "Colores diferentes"),
    ([1, 1, 1, 1, 1], "Colores iguales"),
    ([0, 2, 0, 4, 0], "Espacios vacios"),
    ([8, 7, 6, 5, 4], "Diferentes colores"),
    ([0, 0, 0, 0, 0], "Todas vacias"),
    ([3, 3, 5, 5, 0], "Repetidos y vacio"),
    ([8, 8, 8, 8, 8], "Un solo color"),
    ([1, 0, 8, 0, 1], "Combinacion mixta"),
    ([4, 2, 7, 1, 6], "Combinacion arbitraria"),
    ([2, 5, 8, 0, 3], "Prueba libre"),
]
SEMILLAS = [1, 2, 3, 4, 5]


def experimento(params: ParametrosEDA, csv_path: str = "resultados_50.csv") -> None:
    print("=" * 78)
    print("EXPERIMENTO - EDA - 10 combinaciones x 5 semillas = 50 ejecuciones")
    print(f"Parametros: N={params.poblacion} M={params.seleccionados} "
          f"alpha={params.alpha} eps={params.eps} max_gen={params.max_generaciones}")
    print("=" * 78)
    cab = f"{'Prueba':<7}{'Ejec':<6}{'Secreta':<18}{'Iter':<7}{'Eval':<8}{'Fit':<5}{'Tiempo(s)':<11}{'Exito':<6}"
    print(cab)
    print("-" * 78)

    filas = []
    por_prueba = {}
    for pi, (secreta, carac) in enumerate(PRUEBAS, start=1):
        por_prueba[pi] = {"iter": [], "eval": [], "time": [], "exito": 0}
        for ej, seed in enumerate(SEMILLAS, start=1):
            objetivo = FuncionObjetivo(validar_secreta(secreta))
            rng = np.random.default_rng(seed)
            res = eda(objetivo, params, rng, verbose=False)
            filas.append((pi, ej, secreta, res.generaciones, res.evaluaciones,
                          res.mejor_fitness, res.tiempo, res.exito))
            por_prueba[pi]["iter"].append(res.generaciones)
            por_prueba[pi]["eval"].append(res.evaluaciones)
            por_prueba[pi]["time"].append(res.tiempo)
            por_prueba[pi]["exito"] += int(res.exito)
            print(f"{pi:<7}{ej:<6}{str(secreta):<18}{res.generaciones:<7}"
                  f"{res.evaluaciones:<8}{res.mejor_fitness:<5}{res.tiempo:<11.4f}"
                  f"{'Si' if res.exito else 'No':<6}")

    # Resumen global
    todas_iter = [f[3] for f in filas]
    todas_eval = [f[4] for f in filas]
    todas_time = [f[6] for f in filas]
    exitos = sum(1 for f in filas if f[7])

    print("-" * 78)
    print("RESUMEN GLOBAL (50 ejecuciones)")
    print(f"  Promedio iteraciones : {statistics.mean(todas_iter):.2f}  "
          f"(desv. est. {statistics.pstdev(todas_iter):.2f})")
    print(f"  Promedio evaluaciones: {statistics.mean(todas_eval):.1f}  "
          f"(desv. est. {statistics.pstdev(todas_eval):.1f})")
    print(f"  Tiempo promedio      : {statistics.mean(todas_time):.4f} s  "
          f"(desv. est. {statistics.pstdev(todas_time):.4f})")
    print(f"  Porcentaje de exito  : {100.0 * exitos / len(filas):.1f} %")
    print("=" * 78)

    # Guardar CSV
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("Prueba,Ejecucion,Secreta,Iteraciones,Evaluaciones,MejorFitness,Tiempo_s,Exito\n")
        for (pi, ej, sec, it, ev, fit, tm, ok) in filas:
            f.write(f"{pi},{ej},\"{sec}\",{it},{ev},{fit},{tm:.4f},{1 if ok else 0}\n")
    print(f"Tabla de las 50 ejecuciones guardada en: {csv_path}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _leer_secreta_interactiva() -> Tuple[int, ...]:
    while True:
        txt = input("Introduzca la combinacion secreta (5 valores 0-8, separados por espacio):\n> ")
        try:
            vals = [int(x) for x in txt.replace(",", " ").split()]
            return validar_secreta(vals)
        except ValueError as e:
            print(f"  Entrada invalida: {e}. Intente de nuevo.\n")


if __name__ == "__main__":
    params = ParametrosEDA()
    args = sys.argv[1:]

    if args and args[0].lower() in ("exp", "experimento", "--exp"):
        experimento(params)
    elif len(args) == N_POS and all(a.lstrip("-").isdigit() for a in args):
        secreta = [int(a) for a in args]
        ejecutar(secreta, params, seed=1, verbose=True,
                 grafica="convergencia.png")
    else:
        secreta = _leer_secreta_interactiva()
        print()
        ejecutar(secreta, params, seed=None, verbose=True,
                 grafica="convergencia.png")
