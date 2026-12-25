"""FILTR PUSTYCH PRZERW (24-25.12, pomysł operatora) — zamiast bramki taktu.

Stacja CW to tunel, który klucz otwiera i zamyka: elementy są pełne i w fazie,
a przerwy między nimi PUSTE. Nośna ma elementy pełne, ale ton gra też w przerwach;
szum i mowa nie trzymają fazy ani siły. Po Viterbim każdy znak dostaje ocenę
z otoczenia ±1,5 s; słabszy niż PROG nie jest pokazywany.

Bramka taktu zamyka cały odcinek, więc razem ze śmieciem zjada słabe stacje
i początki. Filtr ocenia znak po znaku. Pomiar: HISTORIA 25.12.

Wagi: regresja logistyczna, 9611 znaków stacji (zbiór testowy pod bramką) wobec
3552 znaków zmyślonych na nagraniach bez telegrafii. Nośną gasi głównie pustość
przerw (bez bramki 34 -> 0 zn/min), szum i mowę głównie pewność sieci; sama faza
prawie nic. PROG = najsłabsze 2 % znaków stacji; 1 % przepuszcza więcej śmiecia
niż bramka, 3 % kasuje 16 słów z 1353 zbioru testowego (próg 2 %: 3 słowa).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from dsp import viterbi as V, weryfikator as WE

OTOCZENIE = int(1.5 / V.DT)        # ramek w każdą stronę od środka znaku
PRZERWA_MAX_U = 8.0                # dłuższa to cisza po stacji, nie przerwa w tekście
TONY = np.arange(-6.0, 6.01, 0.5)  # Hz: pomyłka tonu, przy której szukana jest zgodna faza
# log10 moc przerw / elementów; spójność fazy; log10 siła znaku / otoczenia; pewność sieci; ln(elementów + 1)
WAGI = np.array([-1.791149, 5.875985, 0.449429, 3.789441, 4.921181])
STALA = -23.341828
PROG = -2.601329
_SOS = butter(4, 40, fs=1 / V.DT, output="sos")


def cechy(znaki: list, odc: list, p: np.ndarray, ub: np.ndarray, u: float, v0: int) -> list:
    """znaki [(znak, od s, do s)] ze ścieżki odc (ramki od v0); p, ub — P sieci i pasmo
    podstawowe na tych samych ramkach co odc. -> pięć liczb na znak, dla spacji None."""
    el = [(a, b) for n, a, b in odc if n in ("K1", "K3")]
    pr = [(a, b) for n, a, b in odc if n not in ("K1", "K3") and b - a < PRZERWA_MAX_U * u / V.DT]
    jest = len(el) > 1 and len(pr) > 1
    if jest:
        ub = sosfiltfilt(_SOS, ub) if ub.size > 40 else ub
        te = np.array([(a + b) / 2 for a, b in el])
        ze = np.array([WE._srodek(ub, a, b) for a, b in el])
        pw = np.array([WE._przewaga(p, a, b) / (b - a) for a, b in el])
        tp = np.array([(a + b) / 2 for a, b in pr])
        mp = np.array([np.mean(np.abs(ub[a + 1:b - 1]) ** 2) if b - a > 3 and b <= ub.size else np.nan
                       for a, b in pr])
    out = []
    for z, a0, b0 in znaki:
        if z == " ":
            out.append(None)
            continue
        c = [0.0] * 5
        if jest:
            a, b = a0 / V.DT - v0, b0 / V.DT - v0
            sr = (a + b) / 2
            e = np.abs(te - sr) < OTOCZENIE
            g = (np.abs(tp - sr) < OTOCZENIE) & np.isfinite(mp)
            w = (te >= a) & (te <= b)
            n = int(e.sum())
            c = [0.0, 0.0, 0.0, 0.0, float(np.log(n + 1))]
            if n >= 2 and g.any() and w.any():
                m = np.mean(np.abs(ze[e]) ** 2) + 1e-15
                kier = ze[e] / (np.abs(ze[e]) + 1e-12)
                obrot = np.exp(-2j * np.pi * TONY[:, None] * (te[e] - sr) * V.DT)
                c = [float(np.log10(np.median(mp[g]) / m + 1e-3)), float(np.abs(obrot @ kier).max() / n),
                     float(np.log10(np.mean(np.abs(ze[w]) ** 2) / m + 1e-3)), float(np.mean(pw[w])), c[4]]
        out.append(c)
    return out


def zostaje(c: list | None) -> bool:
    return c is None or float(WAGI @ np.array(c)) + STALA >= PROG
