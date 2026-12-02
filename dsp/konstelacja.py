"""KONSTELACJA (gałąź `konstelacja`, 02.12) — odczyt z fazy i amplitudy nośnej.

Pomysł operatora (01-02.12): CW to kluczowanie wł./wył.; względem nośnej
stacji (częstotliwość, faza, amplituda odtworzone z sąsiednich elementów)
elementy tworzą „fasolkę” wokół (1, 0), przerwy chmurę wokół zera. Szpilka
szumu w przerwie (9A170TESLA u SQ2MMX, 01.12) ma przypadkową fazę i małą
amplitudę względem stacji — w konstelacji leży w chmurze przerw, a sieć zboczy
(sama energia, okno 34 ms) dała jej P 0,5-0,8.

Pomiary przed kodem (HISTORIA 02.12): faza ciągła w 68% elementów na antenie
(losowo 17%); rozdział element/przerwa rzutem na nośną kontra energia przy
S/N -3 dB: błąd 16,2% -> 2,5%, od +3 dB bez różnicy.

Ten moduł: zakresy generatora dla zbioru konstelacji (radio.kanal_fazy)
i front-end I/Q (`ramki_iq`): ramki co 5 ms jak sieć zboczy, każda jako punkt
konstelacji względem nośnej stacji odtworzonej z otoczenia ±1,5 s.
"""

from __future__ import annotations

import numpy as np

from . import config as C
from . import zbocza as Z

# Zakresy kanału fazy — HIPOTEZY skalibrowane jedną liczbą: spójność fazy
# zbioru jak na antenie (zgłoszenia MMX: 68% elementów < 30° od nośnej
# z sąsiadów; próbki IC-7300 73%; tor lokalny 98-100%). Pomiar 02.12 (klipy
# 12 s, S/N 15-25 dB, 80 klipów): bez kanału fazy i z pełnym dryfem 52,9%
# (dryf ±8 Hz na nadanie — sam on: 59,7%, bez dryfu i przydźwięku 100%);
# dryf x0,125 / x0,25 i reset 0,15 / 0,25: 69,8 / 62,5 / 68,0 / 60,3%.
FAZA = {"reset_prob": 0.15,                 # nadajniki bez ciągłej fazy
        "fd_hz": (0.02, 1.0),               # rozmycie Dopplera (zwykła trasa)
        "flutter_prob": 0.05, "flutter_hz": (2.0, 10.0),
        "k_db": (0.0, 20.0),                # Rice: składowa stała / rozproszona
        "zmiana_prob": 0.3,                 # druga strona QSO od przerwy słów
        "zmiana_hz": (-30.0, 30.0), "zmiana_db": (-10.0, 6.0)}

DRYF_SKALA = 0.25                   # dryf tonu x0,25 względem zbiorów zboczy

ZAKRESY_KONST = {**Z.ZAKRESY_ZBOCZY_6, "FAZA": FAZA, "DRYF_SKALA": DRYF_SKALA}


# --- front-end I/Q -----------------------------------------------------------

KANALY_IQ = ("I", "Q", "M", "C", "R")
FILTR_HZ = 80.0          # pasmo podstawowe ±80 Hz: element 40 WPM (30 ms) przechodzi
BLOK = 50                # nośna liczona co 50 ramek (0,25 s)
OKNO = 300               # ±300 ramek (±1,5 s) — jak odniesienie z kroku 1-2
ODCHYLKA_HZ = 8.0        # szukanie nośnej ±8 Hz od 750 (retune trzyma stację)
GORA, DOL = 0.30, 0.30   # stacja: RMS górnych 30% |u|, szum: dolnych 30%


def pasmo_podstawowe(audio: np.ndarray, sr: int = C.SR,
                     ton: float = C.TONE_CENTER) -> np.ndarray:
    """Sygnał analityczny przesunięty o -ton i odfiltrowany, próbkowany
    w środkach ramek sieci zboczy (ramka i = próbka i*HOP, jak stft center)."""
    from scipy.signal import firwin, hilbert, oaconvolve
    x = np.asarray(audio, dtype=np.float64)
    t = np.arange(x.size) / sr
    z = hilbert(x) * np.exp(-2j * np.pi * ton * t)
    h = firwin(201, FILTR_HZ, fs=sr)
    z = oaconvolve(z, h, mode="same")
    n = 1 + x.size // Z.HOP_ZBOCZA
    i = np.minimum(np.arange(n) * Z.HOP_ZBOCZA, x.size - 1)
    return z[i]


def ramki_iq(audio: np.ndarray, sr: int = C.SR, ton: float = C.TONE_CENTER
             ) -> np.ndarray:
    """[ramki, 5]: I, Q (obrót do nośnej stacji, skala amplitudą stacji),
    M = |u|/A, C = spójność fazy w oknie (0-1), R = S/N okna w dB / 30.

    Nośna w bloku: widmo g·|u|·u (g = okno Hanninga ±OKNO), szczyt w ±8 Hz
    daje częstotliwość i fazę w środku bloku; waga |u| przesuwa nośną ku
    elementom, przerwy z szumem ważą mało. Audio po odczyt.przygotuj (stacja
    na 750 Hz). Bez nośnej (sam szum) C jest małe, a I/Q przypadkowe — sieć
    ma C i R, żeby to wiedzieć."""
    u = pasmo_podstawowe(audio, sr, ton)
    fr = sr / Z.HOP_ZBOCZA
    n = u.size
    k = np.arange(-OKNO, OKNO + 1)
    g = np.hanning(k.size)
    df = fr / 4096
    f = np.arange(-ODCHYLKA_HZ, ODCHYLKA_HZ + df / 2, df)
    D = np.exp(-2j * np.pi * np.outer(k, f) / fr)            # [okno, f]
    up = np.pad(u, (OKNO, OKNO))
    srodki = np.arange(BLOK // 2, n + BLOK // 2, BLOK)
    srodki = np.minimum(srodki, n - 1)
    wyj = np.zeros((n, len(KANALY_IQ)), np.float32)
    for c0 in range(0, srodki.size, 256):
        sr_ = srodki[c0:c0 + 256]
        W = np.stack([up[c:c + k.size] for c in sr_])         # [b, okno]
        a = np.abs(W)
        X = (g * a * W) @ D                                   # [b, f]
        j = np.argmax(np.abs(X), axis=1)
        fs_ = f[j]
        fi = np.angle(X[np.arange(len(sr_)), j])
        moc = (g * a * a).sum(1)
        spoj = np.abs(X[np.arange(len(sr_)), j]) / np.maximum(moc, 1e-30)
        aw = np.sort(a, axis=1)
        m = a.shape[1]
        A = np.sqrt(np.mean(aw[:, -int(GORA * m):] ** 2, axis=1))
        N = np.sqrt(np.mean(aw[:, :int(DOL * m)] ** 2, axis=1))
        for b, c in enumerate(sr_):
            lo = max(0, c - BLOK // 2)
            hi = min(n, c + BLOK - BLOK // 2) if c0 + b < srodki.size - 1 else n
            r = np.arange(lo, hi)
            v = u[r] * np.exp(-1j * (fi[b] + 2 * np.pi * fs_[b] * (r - c) / fr))
            v = v / max(A[b], 1e-30)
            wyj[r, 0] = v.real
            wyj[r, 1] = v.imag
            wyj[r, 2] = np.abs(v)
            wyj[r, 3] = spoj[b]
            wyj[r, 4] = 20 * np.log10(max(A[b], 1e-30) / max(N[b], 1e-30)) / 30
    return wyj
