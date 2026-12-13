"""WYRÓWNANIE — Viterbi ze znaną treścią (10.12).

Do biblioteki próbek z nagrań (docs/BIBLIOTEKA.md): treść wiemy z logu zawodów,
nie wiemy, gdzie dokładnie padła każda kropka. Tu przebieg P(klucz) co 5 ms
(sieć zboczy) dzieli się na odcinki narzucone przez tekst: elementy kodu,
przerwy w znaku, między literami, między słowami, a przed i po — cisza
dowolnej długości. Wynik: czasy wciśnięć klucza i znaków.

Granice długości SZERSZE niż w odczycie (dsp/viterbi.ODCINKI): tu nie
rozstrzygamy, CO nadano, tylko KIEDY — a właśnie rozrzut długości u prawdziwych
operatorów (bug, pompka, ręka) jest tym, co biblioteka ma zmierzyć. Wąskie
granice wcisnęłyby prawdziwych operatorów w rozkład, który już zakładamy.
Kara długości zostaje (słabsza), żeby przy szumie wybierać podział bliższy
wzorcowi, a nie dowolny.

Jakość: wynik na ramkę porównywany z odczytem bez narzuconej treści
(viterbi.dekoduj) na tym samym przebiegu — jeśli tekst wymuszony jest dużo
gorszy niż swobodny, to nie ta treść albo nie ten fragment.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from . import config as C
from . import viterbi as V

# (wzorzec [u], sigma log, min [u], max [u]) — szerzej niż ODCINKI odczytu
ELEMENTY = {
    "K1": (1.0, 0.45, 0.3, 2.5),
    "K3": (3.0, 0.40, 1.6, 7.0),
    "PZ": (1.0, 0.50, 0.3, 2.5),
    "PL": (3.0, 0.50, 1.6, 9.0),
    "PS": (7.0, 0.50, 4.0, 25.0),
}


def odcinki_tekstu(tekst: str) -> tuple[list[str], list[int]]:
    """Tekst -> nazwy odcinków (bez ciszy na brzegach) i dla każdego indeks
    znaku (bez spacji), do którego należy (-1 dla przerw między znakami)."""
    nazwy, znak = [], []
    k = -1
    slowa = tekst.split()
    for i, s in enumerate(slowa):
        if i:
            nazwy.append("PS"); znak.append(-1)
        for j, z in enumerate(s):
            kod = C.MORSE_DICT.get(z)
            if not kod:
                raise ValueError(f"znak {z!r} bez kodu Morse'a")
            k += 1
            if j:
                nazwy.append("PL"); znak.append(-1)
            for e, sym in enumerate(kod):
                if e:
                    nazwy.append("PZ"); znak.append(k)
                nazwy.append("K1" if sym == "." else "K3"); znak.append(k)
    return nazwy, znak


@njit(cache=True)
def _wyrownaj(cm, cg, czy_ton, dmin, dmax, wzor, sig, waga_kary):
    T = cm.size - 1
    N = czy_ton.size
    f = np.full((N, T + 1), -np.inf)
    skad = np.zeros((N, T + 1), np.int32)
    # cisza przed: początek pierwszego odcinka w dowolnej ramce a
    for i in range(N):
        for t in range(1, T + 1):
            naj, nd = -np.inf, 0
            for d in range(dmin[i], min(dmax[i], t) + 1):
                a = t - d
                if i == 0:
                    przed = cg[a] - cg[0]
                else:
                    przed = f[i - 1, a]
                if przed == -np.inf:
                    continue
                em = (cm[t] - cm[a]) if czy_ton[i] else (cg[t] - cg[a])
                lr = np.log(d / wzor[i])
                w = przed + em - waga_kary * lr * lr / (2.0 * sig[i] * sig[i])
                if w > naj:
                    naj, nd = w, d
            f[i, t] = naj
            skad[i, t] = nd
    return f, skad


def do_dzwieku(klucz: list, znaki: list) -> tuple[list, list]:
    """Czasy z wyrownaj (konwencja programu: ramka i = i*DT, czyli ŚRODEK ramki)
    -> czas w dźwięku: element z ramek a..b-1 trwa od (a-1/2)*DT do (b-1/2)*DT.

    13.12: biblioteka obiecuje prawdziwy czas w dźwięku. Bez tego klucz był
    spóźniony o pół ramki — 80 syntetyków ze znanym kluczem (zboczy_5, S/N >= 6):
    średni błąd zbocza +2,58 ms (mediana |b| 2,60, p95 5,60); po przesunięciu
    +0,08 ms (1,40 / 3,50). Ta sama „mediana 2,5 ms" z testu 10.12 była tym
    przesunięciem, nie rozrzutem. Wewnątrz (jakość, _em) zostaje konwencja
    programu — zamiana tylko przy zapisie próbki."""
    h = V.DT / 2
    k = [[max(0.0, a - h), max(0.0, b - h)] for a, b in klucz]
    z = [[c, max(0.0, a - h), max(0.0, b - h)] for c, a, b in znaki]
    return k, z


def wyrownaj(p: np.ndarray, u: float, tekst: str, waga_kary: float = 2.0):
    """P co 5 ms, jednostka [s], tekst -> (wynik na ramkę, klucz [[od, do]] s,
    znaki [[znak, od, do]] s) albo None, gdy tekst nie mieści się w przebiegu."""
    p = np.clip(np.asarray(p, np.float64), V.EPS, 1 - V.EPS)
    T = p.size
    cm = np.r_[0.0, np.cumsum(np.log(p))] * V.WAGA_EMISJI
    cg = np.r_[0.0, np.cumsum(np.log(1 - p))] * V.WAGA_EMISJI
    nazwy, nr = odcinki_tekstu(tekst)
    uf = u / V.DT
    par = np.array([ELEMENTY[n] for n in nazwy])
    dmin = np.maximum(1, np.round(par[:, 2] * uf)).astype(np.int64)
    dmax = np.maximum(dmin + 1, np.round(par[:, 3] * uf)).astype(np.int64)
    if dmin.sum() > T:
        return None
    f, skad = _wyrownaj(cm, cg, np.array([n in ("K1", "K3") for n in nazwy]),
                        dmin, dmax, par[:, 0] * uf, par[:, 1], waga_kary)
    koniec = f[-1] + (cg[T] - cg)                  # cisza po
    t = int(np.argmax(koniec))
    wynik = float(koniec[t])
    if not np.isfinite(wynik):
        return None
    granice = []
    for i in range(len(nazwy) - 1, -1, -1):
        d = int(skad[i, t]); granice.append((t - d, t)); t -= d
    granice.reverse()
    klucz = [[a * V.DT, b * V.DT] for (a, b), n in zip(granice, nazwy) if n in ("K1", "K3")]
    litery = [z for z in tekst if z != " "]
    znaki = []
    for k, z in enumerate(litery):
        g = [granice[i] for i in range(len(nazwy)) if nr[i] == k and nazwy[i] in ("K1", "K3")]
        znaki.append([z, g[0][0] * V.DT, g[-1][1] * V.DT])
    return wynik / max(1, T), klucz, znaki
