"""ODTRZASKIWANIE ODPORNE NA ZBOCZA KLUCZA (22.12, pomysł operatora).

Metody od płyt winylowych szukają nagłego skoku — a w CW każda kropka ma dwa:
wszystkie fałszywe alarmy takich detektorów wypadały na zboczach naszego
klucza (HISTORIA 22.12). Różnica: po zboczu poziom po jednej stronie ZOSTAJE
(ton trwa albo trwał), trzask wystaje ponad OBIE strony. Stąd ogranicznik,
którego sufit w każdej chwili wyznacza głośniejsza ze stron (12 ms przed
i 12 ms po, z luką 5 ms na sam trzask rozmyty przez filtr radia):

- w przerwie trzask schodzi do szumu,
- na kresce do poziomu kreski, z fazą stacji (średnia obu stron) zamiast fazy
  trzasku — bez tego 15 trzasków/s +20 dB: 36 słów, z fazą 38 z 39,
- zbocze klucza ma z jednej strony pełny poziom, więc zostaje.

Wycinanie i zszywanie dziury (jak przy winylach) wykrywało 99 % trzasków, ale
samo psuło odczyt: 28 słów. Kropek nie rusza do 60 WPM, od 70 WPM kropka jest
krótsza niż okna i byłaby ścinana — dlatego działa tylko WOKOL_S wokół
krótkich szczytów wyraźnie głośniejszych od klucza (TRZASK). Bez nich dźwięk
wraca bit w bit.
"""

from __future__ import annotations

import numpy as np

from . import config as C

SIATKA = 4                # próbek na krok obwiedni (0,5 ms)
LUKA, OKNO = 10, 24       # kroków: 5 ms luki, 12 ms okna strony (4/8 ms: +30 dB co 10 ms 9 słów zamiast 14)
PERCENTYL = 40            # poziom strony: sąsiedni trzask w oknie go nie podnosi
SUFIT = 1.3               # razy głośniejsza ze stron
TRZASK = 3.0              # razy strony i razy poziom klucza: od tylu szczyt włącza odtrzaskiwanie. Bez trzasków
                          # włączone przez 99 % czasu przy 1,5 (szczyty szumu, S/N 10 dB), 25 / 22 / 0 % przy 2 / 2,5 / 3;
                          # z trzaskami +10 dB nad kluczem przy 3: 90-100 %
WOKOL_S = 2.0
PAMIEC_S = 30             # najgłośniejszy klucz z tylu ostatnich sekund. Sam poziom z ±2 s w przerwie był
                          # poziomem SZUMU i skoki szumu szły za trzaski: 24.12 (14 MHz, 25 min) tłumienie
                          # działało 19-39 % czasu, luźnych liter 31 -> 75. Z pamięcią 1-7 %, 31; 60 s tak samo
OBIEGI = 2                # drugi obieg: strony liczone już bez pierwszych trzasków (gęste serie)


def _strony(e: np.ndarray) -> np.ndarray:
    """Obwiednia -> głośniejsza ze stron: percentyl okna przed i okna po."""
    from scipy.ndimage import percentile_filter
    f = percentile_filter(e, PERCENTYL, size=OKNO, mode="nearest")
    s = LUKA + OKNO // 2
    return np.maximum(np.r_[np.full(s, f[0]), f[:-s]], np.r_[f[s:], np.full(s, f[-1])])


def _poziom_klucza(e: np.ndarray, sr: int) -> np.ndarray:
    """P90 z ±2 s obwiedni po medianie 15 ms (trzask jest krótszy, więc nie wchodzi),
    największy z ostatnich PAMIEC_S."""
    from scipy.ndimage import percentile_filter
    med = percentile_filter(e, 50, size=31)
    k = sr // SIATKA
    c = np.arange(0, e.size, k)
    p = np.array([np.percentile(med[max(0, i - 2 * k):i + 2 * k], 90) for i in c])
    p = np.array([p[max(0, i - PAMIEC_S):i + 1].max() for i in range(p.size)])
    return np.interp(np.arange(e.size), c, p)


def poziom_klucza(x: np.ndarray, sr: int = C.SR) -> float:
    """Największy poziom klucza w oknie — na żywo zapamiętywany z kolejnych analiz (klucz_min)."""
    from scipy.signal import hilbert
    n = len(x) // SIATKA * SIATKA
    if n < sr // 2:
        return 0.0
    return float(_poziom_klucza(np.abs(hilbert(np.asarray(x[:n], np.float64))).reshape(-1, SIATKA).max(1), sr).max())


def odtrzaskaj(x: np.ndarray, f_nasza: float, sr: int = C.SR, klucz_min: float = 0.0) -> tuple[np.ndarray, float]:
    """-> (dźwięk, udział czasu z odtrzaskiwaniem). f_nasza: ton naszej stacji [Hz];
    klucz_min: poziom klucza sprzed tego kawałka (na żywo x to tylko kilka sekund)."""
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import hilbert
    n = len(x) // SIATKA * SIATKA
    if not np.isfinite(f_nasza) or n < sr // 2:
        return x, 0.0
    faza = np.exp(2j * np.pi * f_nasza * np.arange(len(x)) / sr)
    z = hilbert(np.asarray(x, np.float64)) * np.conj(faza)
    m = None
    for _ in range(OBIEGI):
        e = np.abs(z[:n]).reshape(-1, SIATKA).max(1)
        klucz, bok = np.maximum(_poziom_klucza(e, sr), klucz_min), _strony(e)
        if m is None:
            szczyt = (e > TRZASK * bok) & (e > TRZASK * klucz)
            m = maximum_filter1d(szczyt.astype(np.uint8), int(2 * WOKOL_S * sr / SIATKA) + 1) > 0
            if not m.any():
                return x, 0.0
        w = np.where(m, np.minimum(1.0, SUFIT * bok / np.maximum(e, 1e-12)), 1.0)
        gl = np.convolve(z[:n].reshape(-1, SIATKA).mean(1) * w, np.ones(8) / 8, "same")
        lewa = np.r_[np.full(LUKA, gl[0]), gl[:-LUKA]]
        prawa = np.r_[gl[LUKA:], np.full(LUKA, gl[-1])]
        na_kresce = m & (np.abs(lewa) > 0.5 * klucz) & (np.abs(prawa) > 0.5 * klucz) & (e > 1.2 * SUFIT * bok)
        y = z[:n] * np.repeat(w, SIATKA)
        ink = np.repeat(na_kresce, SIATKA)
        y[ink] = np.repeat(0.5 * (lewa + prawa), SIATKA)[ink]
        z[:n] = y
    mm = np.zeros(len(x), bool)
    mm[:n] = np.repeat(m, SIATKA)
    return np.where(mm, np.real(z * faza), x).astype(np.float32), float(m.mean())
