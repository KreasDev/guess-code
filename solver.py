"""
Solver de "Guess the Code" (variante de Mastermind) mediante un EDA
(Estimation of Distribution Algorithm / Algoritmo de Estimacion de Distribuciones).

Este archivo es AUTONOMO: no depende del juego real. Contiene:
  - la funcion de feedback (negros/blancos) identica a la del juego,
  - el solver EDA (clase EDASolver) que es el nucleo del proyecto,
  - un simulador/oraculo (RandomOracle) para probarlo,
  - un banco de pruebas (benchmark) que mide % resueltas y nº medio de intentos.

El conector con la app Android (ADB) va en un archivo APARTE e importa
EDASolver + feedback de aqui. Para la clase, lo unico relevante es el solver.

Config objetivo (dificil, con los ajustes del juego activados):
  5 posiciones, 9 valores (8 colores + VACIO), repeticiones permitidas, 12 intentos.

Reglas del feedback (no posicional; el orden de los pegs no se correlaciona):
  negro  = color correcto en posicion correcta
  blanco = color correcto en posicion incorrecta
  vacio  = color que no esta
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Una entrada del historial: (intento, negros, blancos)
Guess = Tuple[int, ...]
HistEntry = Tuple[Guess, int, int]
History = List[HistEntry]


# --------------------------------------------------------------------------- #
# Configuracion
# --------------------------------------------------------------------------- #
@dataclass
class GameConfig:
    positions: int = 5        # huecos a adivinar
    n_colors: int = 9         # valores posibles (0..n_colors-1); incluye VACIO
    allow_repeats: bool = True
    max_attempts: int = 12


@dataclass
class EDAParams:
    population: int = 200     # N: individuos por generacion
    selected: int = 100       # M: mejores que estiman el modelo (truncamiento)
    alpha: float = 0.3        # tasa de aprendizaje (anti-colapso)
    eps: float = 1.0          # suavizado de Laplace
    pool_target: int = 40     # candidatos consistentes a juntar antes de parar
    max_gen: int = 100        # tope de generaciones por turno
    w_n: float = 1.0          # peso de los negros en el fitness
    w_b: float = 1.0          # peso de los blancos en el fitness
    selection: str = "random" # como elegir del pool: "random" | "minimax"


# --------------------------------------------------------------------------- #
# Feedback (negros / blancos) -- identico al juego real
# --------------------------------------------------------------------------- #
def feedback(guess: Sequence[int], secret: Sequence[int]) -> Tuple[int, int]:
    """Devuelve (negros, blancos) comparando guess contra secret.

    negros = coincidencias exactas (color y posicion).
    blancos = emparejamiento 1 a 1 por multiconjunto sobre el resto - negros.
    Es simetrico: feedback(a, b) == feedback(b, a).
    """
    blacks = 0
    cg: Counter = Counter()
    cs: Counter = Counter()
    for g, s in zip(guess, secret):
        if g == s:
            blacks += 1
        else:
            cg[g] += 1
            cs[s] += 1
    whites = sum(min(cg[c], cs[c]) for c in cg)
    return blacks, whites


# --------------------------------------------------------------------------- #
# Solver EDA
# --------------------------------------------------------------------------- #
class EDASolver:
    """Decide el siguiente intento a partir del historial, usando un EDA.

    Uso tipico (lo mismo sirve para el simulador y para el conector real):
        solver = EDASolver(GameConfig(), EDAParams())
        history = []
        guess = solver.propose_guess(history)
        # ... jugar guess, obtener (negros, blancos) ...
        history.append((guess, negros, blancos))
        guess = solver.propose_guess(history)   # y asi hasta resolver

    El modelo probabilistico (matriz posicion x color) se REINICIA a uniforme
    en cada llamada: todo el historial vive dentro del fitness, asi que no se
    pierde informacion y se evita arrastrar convergencias de turnos anteriores.
    """

    def __init__(self, config: GameConfig = GameConfig(),
                 params: EDAParams = EDAParams(),
                 rng: Optional[np.random.Generator] = None,
                 pyrng: Optional[random.Random] = None):
        self.cfg = config
        self.p = params
        self.rng = rng if rng is not None else np.random.default_rng()
        self.pyrng = pyrng if pyrng is not None else random.Random()
        # Diagnostico de la ultima llamada a propose_guess (para la CLI):
        #   fitness  = inconsistencia del intento elegido con el historial (0 = consistente)
        #   pool     = nº de candidatos consistentes encontrados (ambiguedad restante)
        #   gens     = generaciones del EDA usadas este turno
        self.last_diag: dict = {"fitness": 0, "pool": None, "gens": 0}

    # ---- API publica ---- #
    def propose_guess(self, history: History) -> Guess:
        """Devuelve un intento (tupla de enteros 0..n_colors-1)."""
        if not history:
            self.last_diag = {"fitness": 0, "pool": None, "gens": 0, "first": True}
            return self._first_guess()

        played = {g for (g, _, _) in history}

        # (1) modelo uniforme + poblacion inicial
        model = self._uniform_model()
        pop = self._sample(model, self.p.population)

        pool: set = set()                 # consistentes (fitness 0) no jugados
        best_cand: Optional[Guess] = None # mejor no jugado por si no hay pool
        best_fit = np.inf

        gen = 0
        for gen in range(self.p.max_gen):
            fit = self._fitness(pop, history)

            # recolectar consistentes de esta generacion
            for idx in np.flatnonzero(fit == 0):
                t = tuple(int(x) for x in pop[idx])
                if t not in played:
                    pool.add(t)

            # seguir el mejor no jugado (red de seguridad)
            order = np.argsort(fit, kind="stable")
            for idx in order[:self.p.selected]:
                if fit[idx] >= best_fit:
                    break
                t = tuple(int(x) for x in pop[idx])
                if t not in played:
                    best_fit = float(fit[idx])
                    best_cand = t
                    break

            if len(pool) >= self.p.pool_target:
                break

            # (2)(3) seleccionar y estimar modelo; (4) nueva poblacion
            selected = pop[order[:self.p.selected]]
            model = self._update_model(model, selected)
            pop = self._sample(model, self.p.population)

        if pool:
            self.last_diag = {"fitness": 0, "pool": len(pool), "gens": gen + 1}
            return self._pick_from_pool(sorted(pool), history)
        if best_cand is not None:
            self.last_diag = {"fitness": best_fit, "pool": 0, "gens": gen + 1}
            return best_cand
        # ultimisimo recurso: algo no jugado al azar
        self.last_diag = {"fitness": None, "pool": 0, "gens": gen + 1}
        return self._random_unplayed(played)

    # ---- modelo probabilistico ---- #
    def _uniform_model(self) -> np.ndarray:
        P, C = self.cfg.positions, self.cfg.n_colors
        return np.full((P, C), 1.0 / C)

    def _sample(self, model: np.ndarray, n: int) -> np.ndarray:
        """Muestrea n individuos (n x P) segun las marginales del modelo."""
        P, C = self.cfg.positions, self.cfg.n_colors
        cum = np.cumsum(model, axis=1)
        r = self.rng.random((n, P))
        pop = np.empty((n, P), dtype=np.int64)
        for i in range(P):
            pop[:, i] = np.searchsorted(cum[i], r[:, i], side="right")
        np.clip(pop, 0, C - 1, out=pop)
        if not self.cfg.allow_repeats:
            pop = self._repair_no_repeats(pop)
        return pop

    def _repair_no_repeats(self, pop: np.ndarray) -> np.ndarray:
        """Si no se permiten repetidos, arregla individuos con duplicados."""
        P, C = self.cfg.positions, self.cfg.n_colors
        for row in range(pop.shape[0]):
            if len(set(pop[row])) != P:
                pop[row] = self.pyrng.sample(range(C), P)
        return pop

    def _update_model(self, model: np.ndarray, selected: np.ndarray) -> np.ndarray:
        """Estima marginales desde los seleccionados (con Laplace) y aplica alpha."""
        P, C = self.cfg.positions, self.cfg.n_colors
        M = selected.shape[0]
        est = np.empty((P, C))
        for i in range(P):
            counts = np.bincount(selected[:, i], minlength=C)
            est[i] = (counts + self.p.eps) / (M + C * self.p.eps)
        return (1.0 - self.p.alpha) * model + self.p.alpha * est

    # ---- fitness (vectorizado) ---- #
    def _fitness(self, pop: np.ndarray, history: History) -> np.ndarray:
        """Suma de inconsistencias contra todo el historial. 0 = consistente."""
        N = pop.shape[0]
        C = self.cfg.n_colors
        # conteos de color por individuo (N x C)
        counts = np.zeros((N, C), dtype=np.int64)
        for c in range(C):
            counts[:, c] = (pop == c).sum(axis=1)

        total = np.zeros(N, dtype=np.float64)
        for (g, nb, nw) in history:
            g_arr = np.asarray(g)
            blacks = (pop == g_arr).sum(axis=1)
            cg = np.bincount(g_arr, minlength=C)
            matches = np.minimum(counts, cg).sum(axis=1)
            whites = matches - blacks
            total += self.p.w_n * np.abs(blacks - nb) + self.p.w_b * np.abs(whites - nw)
        return total

    # ---- eleccion del intento ---- #
    def _first_guess(self) -> Guess:
        """Primer intento: patron con repeticiones (tipo AABBC) para dar info."""
        P = self.cfg.positions
        if self.cfg.allow_repeats:
            return tuple((i // 2) % self.cfg.n_colors for i in range(P))
        return tuple(i % self.cfg.n_colors for i in range(P))

    def _pick_from_pool(self, pool: List[Guess], history: History) -> Guess:
        if self.p.selection == "minimax" and len(pool) > 1:
            return self._minimax_pick(pool)
        return self.pyrng.choice(pool)

    def _minimax_pick(self, pool: List[Guess]) -> Guess:
        """Elige el candidato que en el peor caso deja el pool mas pequeño.

        Aproximacion: usa el propio pool como universo de posibles secretas.
        """
        best_g, best_worst = pool[0], np.inf
        for g in pool:
            buckets: Counter = Counter()
            for c in pool:
                buckets[feedback(g, c)] += 1
            worst = max(buckets.values())
            if worst < best_worst:
                best_worst, best_g = worst, g
        return best_g

    def _random_unplayed(self, played: set) -> Guess:
        P, C = self.cfg.positions, self.cfg.n_colors
        while True:
            t = tuple(self.pyrng.randrange(C) for _ in range(P))
            if t not in played:
                return t


# --------------------------------------------------------------------------- #
# Oraculo / simulador para pruebas
# --------------------------------------------------------------------------- #
class RandomOracle:
    """Genera una secreta aleatoria segun la config y responde (negros, blancos)."""

    def __init__(self, config: GameConfig, pyrng: Optional[random.Random] = None):
        self.cfg = config
        self.pyrng = pyrng if pyrng is not None else random.Random()
        self.secret = self._make_secret()

    def _make_secret(self) -> Guess:
        P, C = self.cfg.positions, self.cfg.n_colors
        if self.cfg.allow_repeats:
            return tuple(self.pyrng.randrange(C) for _ in range(P))
        return tuple(self.pyrng.sample(range(C), P))

    def ask(self, guess: Sequence[int]) -> Tuple[int, int]:
        return feedback(guess, self.secret)


# --------------------------------------------------------------------------- #
# Jugar una partida y banco de pruebas
# --------------------------------------------------------------------------- #
@dataclass
class GameResult:
    solved: bool
    attempts: int
    secret: Guess
    history: History = field(default_factory=list)


def format_turn(attempt: int, guess: Guess, nb: int, nw: int, diag: dict) -> str:
    """Linea CLI de un turno: intento, retroalimentacion y diagnostico del EDA."""
    base = f"intento {attempt:2d} | intento={guess} | negros={nb} blancos={nw}"
    if diag.get("first"):
        return base + " | (1a jugada, sin historial)"
    pool = diag.get("pool")
    fit = diag.get("fitness")
    pool_s = "0" if pool == 0 else (str(pool) if pool is not None else "?")
    fit_s = "0 (consistente)" if fit == 0 else str(fit)
    return base + f" | candidatos consistentes={pool_s} | fitness={fit_s} | generaciones={diag.get('gens', '?')}"


def play_game(config: GameConfig, params: EDAParams,
              oracle: Optional[RandomOracle] = None,
              seed: Optional[int] = None,
              verbose: bool = False) -> GameResult:
    rng = np.random.default_rng(seed)
    pyrng = random.Random(seed)
    if oracle is None:
        oracle = RandomOracle(config, random.Random(None if seed is None else seed + 1))
    solver = EDASolver(config, params, rng=rng, pyrng=pyrng)

    history: History = []
    for attempt in range(1, config.max_attempts + 1):
        guess = solver.propose_guess(history)
        nb, nw = oracle.ask(guess)
        if verbose:
            print(format_turn(attempt, guess, nb, nw, solver.last_diag))
        if nb == config.positions:
            if verbose:
                print(f"\n  >>> RESUELTO en {attempt} intentos. Solucion = {guess}")
            return GameResult(True, attempt, oracle.secret, history + [(guess, nb, nw)])
        history.append((guess, nb, nw))
    if verbose:
        print(f"\n  >>> No resuelto. La secreta era {oracle.secret}")
    return GameResult(False, config.max_attempts, oracle.secret, history)


def benchmark(n_games: int = 300, config: Optional[GameConfig] = None,
              params: Optional[EDAParams] = None, base_seed: int = 0) -> None:
    config = config or GameConfig()
    params = params or EDAParams()

    solved = 0
    attempts_solved: List[int] = []
    dist: Counter = Counter()

    import time
    t0 = time.perf_counter()
    for i in range(n_games):
        res = play_game(config, params, seed=base_seed + i)
        if res.solved:
            solved += 1
            attempts_solved.append(res.attempts)
            dist[res.attempts] += 1
    dt = time.perf_counter() - t0

    print("=" * 56)
    print(f"EDA  |  {config.positions} posiciones, {config.n_colors} colores, "
          f"repeticiones={config.allow_repeats}, max_intentos={config.max_attempts}")
    print(f"Params: N={params.population} M={params.selected} alpha={params.alpha} "
          f"eps={params.eps} pool={params.pool_target} sel={params.selection}")
    print("-" * 56)
    print(f"Partidas            : {n_games}")
    print(f"Resueltas (<= {config.max_attempts:2d})    : {solved}  "
          f"({100.0 * solved / n_games:.1f} %)")
    if attempts_solved:
        avg = sum(attempts_solved) / len(attempts_solved)
        print(f"Intentos medios     : {avg:.2f}  (solo resueltas)")
        print(f"Min / Max intentos  : {min(attempts_solved)} / {max(attempts_solved)}")
    print(f"Tiempo total        : {dt:.1f} s  ({1000 * dt / n_games:.1f} ms/partida)")
    print("-" * 56)
    print("Distribucion de intentos (resueltas):")
    for k in sorted(dist):
        bar = "#" * dist[k]
        print(f"  {k:2d}: {dist[k]:4d} {bar}")
    print("=" * 56)


if __name__ == "__main__":
    import sys

    cfg = GameConfig(positions=5, n_colors=9, allow_repeats=True, max_attempts=12)
    prm = EDAParams()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300

    # Muestra una partida de ejemplo (verbose) y luego el banco de pruebas.
    print("Partida de ejemplo:")
    play_game(cfg, prm, seed=42, verbose=True)
    print()
    benchmark(n_games=n, config=cfg, params=prm)
