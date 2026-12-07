"""WERYFIKATOR ELEMENTÓW PO VITERBIM — faza i amplituda stacji (06.12).

Fałszywe kropki z szumu (TESLA, DSLA) mają małą przewagę dopasowania
i fazę niezgodną z fazą stacji (HISTORIA 06.12: przewaga, dudnienie, różnica
widm). Element słaby (przewaga < T × mediana przewag kropek w tym samym
bloku 20 s) sprawdzany jest w dźwięku: średnia zespolona pasma podstawowego
w środku elementu kontra sąsiednie elementy stacji (±0,6 s, co najmniej 3).
Gdy fazy sąsiadów leżą na prostej (rms < 40°), element zostaje, jeśli jego
rzut na fazę przewidzianą ma co najmniej połowę amplitudy sąsiadów; gdy nie
leżą (QSB, przesuw), wystarcza sam moduł. Usunięte elementy: P = 0,02
i Viterbi jeszcze raz z tymi samymi kandydatkami jednostki.

Pomiar 06.12 (zboczy_5, okna 20 s): zgłoszenia SQ2MMX 2602 -> 2656 słów,
znaki z powtórzeń 379 -> 390, zbiór testowy 1289 -> 1288. Wariant samej
amplitudy słabszy (2626) — QSB zmienia moduł, faza stacji zostaje.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from dsp import config as C, viterbi as V, zbocza as Z

PROG = 0.5                      # T: 0,3 dało 2637 słów, 0,5 — 2656 (06.12)
SASIEDZI_S = 0.6
SPOJNOSC = np.radians(40)
P_USUNIETEGO = 0.02
BLOK = int(20 / V.DT)           # mediana przewag kropek liczona w blokach 20 s, jak okna pomiaru
_SOS = butter(4, 40, fs=C.SR, output="sos")


def ramki(z: np.ndarray) -> np.ndarray:
    """Zespolone pasmo próbek (od początku ramki) -> średnia na ramkę 5 ms
    (ramka k = próbki k*HOP..(k+1)*HOP, jak P sieci)."""
    h = Z.HOP_ZBOCZA
    n = -(-z.size // h)
    zz = np.zeros(n * h, complex)
    zz[:z.size] = z
    return zz.reshape(n, h).mean(1)


def zmieszaj(a: np.ndarray, n0: int = 0, ton: float = C.TONE_CENTER) -> np.ndarray:
    """Dźwięk po przygotowaniu (ton na 750 Hz) -> pasmo podstawowe bez filtra.
    Faza od próbki n0 — kawałki z odbioru na żywo sklejają się."""
    return np.asarray(a, np.float64) * np.exp(-2j * np.pi * ton * (n0 + np.arange(np.size(a))) / C.SR)


def pasmo(a: np.ndarray, ton: float = C.TONE_CENTER, filtr: bool = True) -> np.ndarray:
    """Całe nagranie -> pasmo podstawowe na ramkę 5 ms. filtr: dolnoprzepustowy
    40 Hz w obie strony (próba 06.12); bez niego tylko średnia w ramce —
    tak liczy odbiór na żywo, który całego nagrania nie ma."""
    z = zmieszaj(a, 0, ton)
    return ramki(sosfiltfilt(_SOS, z) if filtr else z)


def _srodek(zr: np.ndarray, a: int, b: int) -> complex:
    # bez 10 ms (2 ramek) z każdej strony: narastanie i opadanie zbocza psuje fazę
    i0, i1 = (a + 2, b - 2) if b - a > 4 else (a, b)
    i1 = min(i1, zr.size)
    return complex(zr[i0:i1].mean()) if i1 > i0 else 0j


def _przewaga(p: np.ndarray, a: int, b: int) -> float:
    x = np.clip(p[a:b], V.EPS, 1 - V.EPS)
    return V.WAGA_EMISJI * float(np.sum(np.log(x) - np.log(1 - x)))


def do_usuniecia(p: np.ndarray, odc: list, ub: np.ndarray, start: int = 0,
                 prog: float = PROG) -> list[tuple[int, int]]:
    """p, odc — przebieg i odcinki Viterbiego (ramki od początku p);
    ub — pasmo podstawowe na ramkę (pasmo()), start — ramka p[0] w ub.
    -> [(od, do)] elementów, które dźwięk odrzuca."""
    el = [(a, b, n) for n, a, b in odc if n in ("K1", "K3")]
    if len(el) < 4:
        return []
    m = np.array([_przewaga(p, a, b) for a, b, _ in el])
    sr = np.array([(a + b) / 2 for a, b, _ in el])
    blok = (sr // BLOK).astype(int)
    kropka = np.array([n == "K1" for _, _, n in el])
    slabe = np.zeros(len(el), bool)
    for k in np.unique(blok):
        w = blok == k
        if (w & kropka).any():
            slabe[w] = m[w] < prog * np.median(m[w & kropka])
    if not slabe.any():
        return []
    zz = np.array([_srodek(ub, start + a, start + b) for a, b, _ in el])
    pol = SASIEDZI_S / V.DT
    usun = []
    for i in np.flatnonzero(slabe):
        lo, hi = np.searchsorted(sr, sr[i] - pol, "right"), np.searchsorted(sr, sr[i] + pol, "left")
        sas = [j for j in range(lo, hi) if not slabe[j] and blok[j] == blok[i]]
        if len(sas) < 3:
            continue
        aref = float(np.median(np.abs(zz[sas])))
        zostaje = abs(zz[i]) >= aref / 2
        tc = (sr[sas] - sr[i]) * V.DT
        ph = np.unwrap(np.angle(zz[sas]))
        A = np.vstack([tc, np.ones_like(tc)]).T
        c, *_ = np.linalg.lstsq(A, ph, rcond=None)
        if np.sqrt(np.mean((ph - A @ c) ** 2)) < SPOJNOSC:
            zostaje = (zz[i] * np.exp(-1j * c[1])).real >= aref / 2
        if not zostaje:
            usun.append(el[i][:2])
    return usun


def wyczysc(p: np.ndarray, usun: list[tuple[int, int]]) -> np.ndarray:
    q = np.array(p, np.float64, copy=True)
    for a, b in usun:
        q[a:b] = P_USUNIETEGO
    return q
