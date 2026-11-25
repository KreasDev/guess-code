"""
Conector ADB (EXTRA, opcional) entre el solver EDA y el juego real
"Crack the Code" / "Guess the Code" en un telefono Android por USB.

Importa el solver (solver.py, mismo directorio) y lo deja jugar solo:
  propone intento  ->  lo teclea en la app  ->  pulsa OK  ->
  lee los pegs de feedback de la pantalla  ->  realimenta al solver  ->  repite.

NO forma parte del entregable de la clase: el algoritmo esta en solver.py.
Este archivo es puro "pegamento" (automatizacion de UI).

Coordenadas en FRACCIONES de pantalla (0..1): se detecta la resolucion real
con `wm size` y se multiplica, asi el conector funciona en otros dispositivos
con el mismo layout/relacion de aspecto. Calibrado sobre 1080x2340.

Detalle clave del juego: el SELECTOR de color aparece JUSTO ENCIMA de la fila
activa (no es fijo), por eso la y de cada color se calcula relativa a la fila.
El VACIO es un tile seleccionable (abajo-derecha) aunque se vea como hueco.

Requisitos:
  - adb en el PATH (o ajusta ADB_PATH).
  - Depuracion USB autorizada.
  - Partida DIFICIL nueva (5 posiciones, 12 intentos) con
    Allow Repeats = ON y Allow Empty Spaces = ON.
  - Dependencias: pillow, numpy.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import time
from collections import deque
from typing import List, Tuple

import numpy as np
from PIL import Image

from solver import EDASolver, GameConfig, EDAParams, History, format_turn

ADB_PATH = shutil.which("adb") or r"C:\Users\alexl\scoop\shims\adb.exe"
PACKAGE = "com.optimesoftware.crackthecode.free"

POSITIONS = 5
MAX_ATTEMPTS = 12

# --------------------------------------------------------------------------- #
# CONFIG en FRACCIONES de pantalla (calibrado sobre 1080 x 2340)
# --------------------------------------------------------------------------- #
# x de los 5 huecos de un intento
SLOT_FX = [246 / 1080, 369 / 1080, 491 / 1080, 614 / 1080, 735 / 1080]

# Selector de color: x (columna) por indice de color
COLOR_FX = {0: 306 / 1080, 1: 415 / 1080, 2: 527 / 1080, 3: 632 / 1080,
            4: 306 / 1080, 5: 415 / 1080, 6: 527 / 1080, 7: 632 / 1080, 8: 735 / 1080}
# Selector: offset vertical del tile respecto al centro de la fila activa
#   fila superior del selector (0..3): -232 px ; fila inferior (4..8): -123 px
COLOR_FOY = {0: -232 / 2340, 1: -232 / 2340, 2: -232 / 2340, 3: -232 / 2340,
             4: -123 / 2340, 5: -123 / 2340, 6: -123 / 2340, 7: -123 / 2340, 8: -123 / 2340}

OK_FX = 959 / 1080           # x del boton OK
ROW1_FY = 1831 / 2340        # y (centro) de la fila 1 (abajo)
ROW_DFY = 126 / 2340         # separacion vertical entre filas (calibrada: 126 px exactos)

# Feedback: se lee por DETECCION DE BLOBS dentro de la caja de la mini-rejilla,
# no por muestreo de puntos fijos (robusto a pequeñas desviaciones de posicion).
#   caja de feedback: x 0.83..0.945 ; y relativa al centro de la fila -52..+48 px
FB_X0, FB_X1 = 0.83, 0.945
FB_Y0_OFF, FB_Y1_OFF = -56 / 2340, 50 / 2340
PEG_MIN_AREA_REF = 300   # px (a 1080x2340) para que un blob cuente como peg
WHITE_MED = 160          # mediana de brillo del blob > WHITE_MED -> blanco; si no, gris (negro)
NEUTRAL_MAX_CHROMA = 45  # un peg (gris/blanco) es casi neutro: max(RGB)-min(RGB) < esto

# Deteccion de FIN DE PARTIDA (el dialogo atenua el tablero y puede falsear la
# lectura de pegs). Dos señales robustas:
#  - La fila secreta (arriba) pasa de "?" (gris) a colores al terminar la partida.
#  - El dialogo de victoria muestra una estrella amarilla ("You Win!").
SECRET_FX0, SECRET_FX1 = 0.15, 0.82      # caja de la fila secreta (arriba)
SECRET_FY0, SECRET_FY1 = 0.095, 0.145
SECRET_SAT_FRAC = 0.01                   # fraccion saturada > esto -> secreta revelada
WIN_FX0, WIN_FX1 = 0.33, 0.67            # caja central del dialogo
WIN_FY0, WIN_FY1 = 0.33, 0.52
WIN_STAR_FRAC = 0.01                      # fraccion de amarillo puro -> estrella de victoria

# Tamaño de pantalla detectado en runtime (lo rellena _init_screen)
_W = 1080
_H = 2340


# --------------------------------------------------------------------------- #
# Primitivas ADB
# --------------------------------------------------------------------------- #
def _adb(*args: str, binary: bool = False):
    out = subprocess.run([ADB_PATH, *args], capture_output=True)
    return out.stdout if binary else out.stdout.decode(errors="replace")


def _init_screen() -> Tuple[int, int]:
    """Detecta el tamaño real de pantalla con `wm size`."""
    global _W, _H
    txt = _adb("shell", "wm", "size")
    phys = None
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith("Override size:") or line.startswith("Physical size:"):
            try:
                w, h = line.split(":")[1].strip().split("x")
                dims = (int(w), int(h))
                if line.startswith("Override size:"):
                    _W, _H = dims
                    return _W, _H
                phys = dims
            except Exception:
                pass
    if phys:
        _W, _H = phys
    return _W, _H


def px(fx: float) -> int:
    return int(round(fx * _W))


def py(fy: float) -> int:
    return int(round(fy * _H))


def tap(x: int, y: int, pause: float = 0.35) -> None:
    _adb("shell", "input", "tap", str(int(x)), str(int(y)))
    time.sleep(pause)


def screenshot() -> np.ndarray:
    """Captura la pantalla como array RGB (sin pasar por disco)."""
    png = _adb("exec-out", "screencap", "-p", binary=True)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)


def current_focus() -> str:
    for line in _adb("shell", "dumpsys", "window").splitlines():
        if "mCurrentFocus" in line:
            return line.strip()
    return ""


def in_game() -> bool:
    return f"{PACKAGE}/{PACKAGE}.Game" in current_focus()


# --------------------------------------------------------------------------- #
# Geometria por fila (row = 1 abajo .. 12 arriba)
# --------------------------------------------------------------------------- #
def row_center_fy(row: int) -> float:
    return ROW1_FY - (row - 1) * ROW_DFY


# --------------------------------------------------------------------------- #
# Acciones de juego
# --------------------------------------------------------------------------- #
def enter_guess(guess: Tuple[int, ...], row: int) -> None:
    """Rellena los 5 huecos de la fila activa (el selector sale sobre la fila)."""
    fy = row_center_fy(row)
    y_slot = py(fy)
    for i, color in enumerate(guess):
        tap(px(SLOT_FX[i]), y_slot)                      # abre selector sobre hueco i
        tap(px(COLOR_FX[color]), py(fy + COLOR_FOY[color]))  # elige color


def press_ok(row: int) -> None:
    tap(px(OK_FX), py(row_center_fy(row)), pause=1.5)


def read_feedback(img: np.ndarray, row: int) -> Tuple[int, int]:
    """Lee la mini-rejilla de pegs de 'row' -> (negros, blancos).

    Dentro de la caja de feedback detecta los blobs (manchas brillantes casi
    neutras = pegs) y clasifica cada uno por su brillo mediano:
      mediana > WHITE_MED -> blanco ; si no -> gris (negro/acierto).
    Es independiente del centrado exacto de cada peg.
    """
    fy = row_center_fy(row)
    x0, x1 = px(FB_X0), px(FB_X1)
    y0, y1 = py(fy + FB_Y0_OFF), py(fy + FB_Y1_OFF)
    box = img[y0:y1, x0:x1]
    bri = box.mean(axis=2)
    neutral = (box.max(axis=2) - box.min(axis=2)) < NEUTRAL_MAX_CHROMA
    mask = (bri > 90) & neutral

    min_area = max(60, int(PEG_MIN_AREA_REF * (_W / 1080) * (_H / 2340)))
    visited = np.zeros_like(mask, dtype=bool)
    hh, ww = mask.shape
    blacks = whites = 0
    for i in range(hh):
        for j in range(ww):
            if not mask[i, j] or visited[i, j]:
                continue
            q = deque([(i, j)])
            visited[i, j] = True
            pix = []
            while q:
                y, x = q.popleft()
                pix.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < hh and 0 <= nx < ww and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if len(pix) >= min_area:
                med = float(np.median([bri[y, x] for y, x in pix]))
                if med > WHITE_MED:
                    whites += 1
                else:
                    blacks += 1
    return blacks, whites


def secret_revealed(img: np.ndarray) -> bool:
    """True si la fila secreta (arriba) muestra colores (la partida termino)."""
    h, w = img.shape[:2]
    reg = img[int(SECRET_FY0 * h):int(SECRET_FY1 * h),
              int(SECRET_FX0 * w):int(SECRET_FX1 * w)]
    chroma = reg.max(axis=2) - reg.min(axis=2)
    return float((chroma > 60).mean()) > SECRET_SAT_FRAC


def win_star(img: np.ndarray) -> bool:
    """True si hay una estrella amarilla ('You Win!') en el centro."""
    h, w = img.shape[:2]
    reg = img[int(WIN_FY0 * h):int(WIN_FY1 * h),
              int(WIN_FX0 * w):int(WIN_FX1 * w)]
    r, g, b = reg[:, :, 0], reg[:, :, 1], reg[:, :, 2]
    yellow = (r > 180) & (g > 170) & (b < 110) & ((r - g) < 45)
    return float(yellow.mean()) > WIN_STAR_FRAC


# Botones para encadenar partidas (fracciones de pantalla)
OKAY_FXY = (0.498, 0.575)   # boton OKAY del dialogo "You Win!/Try Again!"
NEW_FXY = (0.905, 0.067)    # boton NEW (arriba-derecha)


def start_next_game() -> None:
    """Cierra el dialogo de fin de partida y arranca una nueva (misma dificultad)."""
    tap(px(OKAY_FXY[0]), py(OKAY_FXY[1]), pause=0.8)   # OKAY
    tap(px(NEW_FXY[0]), py(NEW_FXY[1]), pause=2.0)      # NEW (partida ya terminada: sin confirmacion)


# --------------------------------------------------------------------------- #
# El solver juega UNA partida real (tablero ya listo y en pantalla)
# --------------------------------------------------------------------------- #
def play_one_game(verbose: bool = True) -> Tuple[bool, int, Tuple[int, ...]]:
    cfg = GameConfig(positions=POSITIONS, n_colors=9,
                     allow_repeats=True, max_attempts=MAX_ATTEMPTS)
    solver = EDASolver(cfg, EDAParams())
    history: History = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        guess = solver.propose_guess(history)
        enter_guess(guess, attempt)
        press_ok(attempt)

        img = screenshot()
        nb, nw = read_feedback(img, attempt)

        # Deteccion de victoria robusta: al ganar, el juego saca "You Win!" y
        # ATENUA el tablero, por lo que los pegs pueden leerse (0,0). Señales fiables:
        # la secreta se revela arriba (si pasa antes del intento 12 -> ganamos, porque
        # solo se pierde al agotar los 12); y en el 12, la estrella amarilla.
        revealed = secret_revealed(img)
        won = (nb == POSITIONS
               or (revealed and attempt < MAX_ATTEMPTS)
               or (revealed and attempt == MAX_ATTEMPTS and win_star(img)))
        if won:
            nb, nw = POSITIONS, 0
            if verbose:
                print(format_turn(attempt, guess, nb, nw, solver.last_diag), flush=True)
                print(f"  >>> RESUELTO en {attempt} intentos. Solucion = {guess}\n", flush=True)
            return True, attempt, guess

        if verbose:
            print(format_turn(attempt, guess, nb, nw, solver.last_diag), flush=True)
        history.append((guess, nb, nw))

    if verbose:
        print("  >>> No resuelto en 12 intentos.\n", flush=True)
    return False, MAX_ATTEMPTS, guess


def play_games(n: int = 1) -> None:
    """Juega n partidas reales seguidas y reporta el resumen."""
    _init_screen()
    print(f"Pantalla detectada: {_W}x{_H}")
    if not in_game():
        raise RuntimeError("El juego no esta en pantalla (.Game). Abre una partida DIFICIL nueva.")

    solved = 0
    attempts: List[int] = []
    for g in range(1, n + 1):
        if g > 1:
            start_next_game()
        print(f"----- Partida {g}/{n} -----")
        ok, att, _ = play_one_game()
        if ok:
            solved += 1
            attempts.append(att)

    print("=" * 48)
    print(f"Partidas jugadas : {n}")
    print(f"Ganadas (<= 12)  : {solved}  ({100.0 * solved / n:.0f} %)")
    if attempts:
        print(f"Intentos medios  : {sum(attempts) / len(attempts):.2f}")
        print(f"Min / Max        : {min(attempts)} / {max(attempts)}")
    print("=" * 48)


if __name__ == "__main__":
    import sys
    print("Dispositivos ADB:")
    print(_adb("devices"))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    play_games(n)
