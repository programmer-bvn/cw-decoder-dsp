"""OBCE STACJE w paśmie: kluczowane szczyty widma poza naszą — do diagnozy
zgłoszeń (tools/zgloszenia).

Do 22.12 plik nazywał się przeciwsygnal.py i te stacje także odejmował od
nagrania. Usunięte: z siecią uczoną na bliskich stacjach i tłoku odczyt jest
bez kasowania taki sam (HISTORIA 21.12), a kosztowało czas.
"""

from __future__ import annotations

import numpy as np

from . import config as C

ODSTEP_HZ = 25.0          # obca stacja: kluczowany szczyt dalej niż tyle od naszej
POZIOM_MIN_DB = -12.0     # względem naszej; słabsze to zwykle szum i prążki naszego kluczowania (20.10)


def pasmo_obcych(f_nasza: float) -> tuple[float, float]:
    """Gdzie szukać obcych: to, co po przestrojeniu naszej na TONE_CENTER wpada
    w obraz FMIN..FMAX. Dla naszej w FMIN..FMAX — samo FMIN..FMAX, jak przed
    29.10; dla tonu z szukania 300-3000 Hz (tune.SZUKAJ_*) — okolica naszej."""
    if not np.isfinite(f_nasza) or C.FMIN <= f_nasza <= C.FMAX:
        return C.FMIN, C.FMAX
    return f_nasza - (C.TONE_CENTER - C.FMIN), f_nasza + (C.FMAX - C.TONE_CENTER)


def obce_stacje(x: np.ndarray, f_nasza: float, sr: int = C.SR,
                pasmo: tuple[float, float] = (C.FMIN, C.FMAX)) -> list[tuple[float, float]]:
    """Kluczowane szczyty widma poza ±ODSTEP_HZ od naszej: [(Hz, poziom dB)], od najgłośniejszej.

    Kryterium jak tune.track_tone (kontrast P90-P10 >= 10 dB, poziom >= 8 dB nad
    medianą), ale z całego nagrania — obca stacja bez dryfu (do sprawdzenia na paśmie).
    """
    nb, ns, nfft = int(0.2 * sr), int(0.05 * sr), 4096
    f = np.fft.rfftfreq(nfft, 1 / sr)
    band = (f >= pasmo[0]) & (f <= pasmo[1])
    fb = f[band]
    w = np.hanning(nb)
    starty = range(0, max(1, x.size - nb), ns)
    S = np.array([(np.abs(np.fft.rfft(x[s:s + nb] * w, nfft)) ** 2)[band] for s in starty])
    k = int(round(5.0 / (f[1] - f[0])))
    S = np.apply_along_axis(lambda r: np.convolve(r, np.ones(2 * k + 1) / (2 * k + 1), "same"), 1, S)
    D = 10 * np.log10(np.maximum(S, 1e-30) / max(float(np.median(S)), 1e-30))
    g, d = np.percentile(D, 90, 0), np.percentile(D, 10, 0)
    ok = (g >= 8.0) & (g - d >= 10.0)
    poz = np.where(ok, g, -np.inf)
    lm = np.flatnonzero((poz[1:-1] >= poz[:-2]) & (poz[1:-1] > poz[2:]) & ok[1:-1]) + 1
    kand = sorted(((float(fb[i]), float(g[i])) for i in lm if abs(fb[i] - f_nasza) >= ODSTEP_HZ),
                  key=lambda t: -t[1])
    out: list[tuple[float, float]] = []
    for fi, gi in kand:                                   # jeden szczyt na stację
        if all(abs(fi - o) >= ODSTEP_HZ for o, _ in out):
            out.append((fi, gi))
    return out
