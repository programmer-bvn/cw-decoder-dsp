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

# Zbiór 8 (03.12): stała nośna NA tonie jako negatyw. Zboczy_7 bez bramki
# taktu: 50,6 zn/min na nośnej IC-7300 (zboczy_5: 17,4) — generator znał
# stałą nośną tylko OBOK tonu. Negatyw „nosna” (dsp/negatywy.nosna), waga
# 0,25 przy sumie 1,25 (bank 0,4 ... muzyka 0,15). RYZYKO zmierzone 03.12:
# od negatywów w treningu sieci słabną na czystych, stałych stacjach IC-7300
# USB (P pod kluczem w Nagrywanie (6) / OK1FPS 7028 / SN0FMT_c: zboczy_5 1,00
# we wszystkich, zboczy_6 0,81 / 0,69 / 0,39, 7b 0,86 / 0,24 / 0,14, 7 0,56 /
# 0,31 / 0,28) — nośna na tonie może to pogłębić; mierzyć na tych plikach.
ZAKRESY_KONST_8 = {**ZAKRESY_KONST,
                   "NEGATYW": {**Z.ZAKRESY_ZBOCZY_6["NEGATYW"],
                               "wagi": {**Z.ZAKRESY_ZBOCZY_6["NEGATYW"]["wagi"], "nosna": 0.25}}}

# Zbiór 9 (05.12): nośna bez stacji tam, gdzie stawia ją prawdziwy front —
# ±35 Hz od tonu i pływająca do 12 Hz (HISTORIA „Nośna przesunięta stałym
# retune”, krok 0-1) — oraz I/Q z drugim stopniem (NOSNA_SZEROKO_HZ).
# zboczy_8 nie czytała nośnej w oknie I/Q (3,7-6,3 zn/min bez bramki taktu),
# czytała ją obok (25-63) i pływającą (46 przy zwykłym froncie). Waga 0,25
# jak w 8 — jedna zmiana naraz.
ZAKRESY_KONST_9 = {**ZAKRESY_KONST_8,
                   "NEGATYW": {**ZAKRESY_KONST_8["NEGATYW"], "nosna_obok_hz": 35.0, "nosna_plyw_hz": 12.0}}

# Klip zbioru konstelacji: 6 s zamiast 4. Sieć bierze środkowe 512 ramek
# (2,56 s), front-end liczy nośną z ±1,5 s — przy 4 s brzegi okna sieci
# miałyby odniesienie tylko z jednej strony, a na długim nagraniu ma z obu.
# Treść: słowa 1-6 znaków ze spacjami, tyle, by nadanie było dłuższe od
# klipu (środek QSO, z przerwami słów) — klip 4 znaków tego nie daje.
KLIP_S = 6.0


# --- front-end I/Q -----------------------------------------------------------

KANALY_IQ = ("I", "Q", "M", "C", "R")
FILTR_HZ = 80.0          # pasmo podstawowe ±80 Hz: element 40 WPM (30 ms) przechodzi
BLOK = 50                # nośna liczona co 50 ramek (0,25 s)
OKNO = 300               # ±300 ramek (±1,5 s) — jak odniesienie z kroku 1-2
ODCHYLKA_HZ = 8.0        # szukanie nośnej ±8 Hz od 750 (retune trzyma stację)
GORA, DOL = 0.30, 0.30   # stacja: RMS górnych 30% |u|, szum: dolnych 30%

# NOŚNA OBOK TONU (05.12, HISTORIA „Nośna przesunięta stałym retune”). Zbiór 8
# uczył stałej nośnej DOKŁADNIE na tonie, czyli w oknie ±8 Hz (C ≈ 0,9);
# prawdziwy front stawia nośną IC-7300 na 721-786 Hz, I/Q wygląda wtedy jak
# szum (C 0,11-0,17) i zboczy_8 czyta ją 46 zn/min bez bramki taktu, a na
# 750-758 Hz tylko 3,7-6,3. Drugi stopień: gdy w ±8 Hz nic spójnego
# (C < NOSNA_C), szukanie w ±NOSNA_SZEROKO_HZ — ale tylko STAŁEJ składowej
# (R ≤ NOSNA_R_DB): kluczowana obca stacja obok przy milczącej naszej ma R
# wysokie i zostaje szumem, jak dotąd. Stacje po retune (C w oknie wysokie)
# bez zmian (1% bloków zbioru testowego zmienia drugi stopień przy C 0,5,
# R 12 dB; nośna 86%, AM/SSB ≤ 0,6%, pokój 70% — stały ton z pokoju).
# Na zboczy_8 bez treningu: nośna 45,9 -> 31,3 zn/min bez bramki taktu,
# pokój 3,8 -> 1,8; stała nośna 740/762 Hz 26 -> 2,5. Włączone od zbioru 9
# (trening i odczyt muszą liczyć I/Q tak samo). None = droga do 05.12.
NOSNA_SZEROKO_HZ = 60.0
NOSNA_C = 0.5           # C w oknie: stacje mediana 0,88; nośna poza oknem 0,11-0,17
NOSNA_R_DB = 12.0       # R nośnej 7,7-11,5 dB (p5-p95), sam szum ~11 (Rayleigh), stacje p25 13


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
    D2 = f2 = None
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
        if NOSNA_SZEROKO_HZ is not None:
            obok = (spoj < NOSNA_C) & (20 * np.log10(np.maximum(A, 1e-30) / np.maximum(N, 1e-30)) <= NOSNA_R_DB)
            if obok.any():
                if D2 is None:
                    f2 = np.arange(-NOSNA_SZEROKO_HZ, NOSNA_SZEROKO_HZ + df / 2, df)
                    D2 = np.exp(-2j * np.pi * np.outer(k, f2) / fr)
                i2 = np.flatnonzero(obok)
                X2 = (g * a[i2] * W[i2]) @ D2
                j2 = np.argmax(np.abs(X2), axis=1)
                s2 = np.abs(X2[np.arange(i2.size), j2]) / np.maximum(moc[i2], 1e-30)
                ok = s2 >= NOSNA_C
                i2, j2 = i2[ok], j2[ok]
                fs_[i2] = f2[j2]
                fi[i2] = np.angle(X2[ok][np.arange(i2.size), j2])
                spoj[i2] = s2[ok]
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


KANAL_IQ_MAKS = 4.0      # I, Q, M obcięte: w przerwach przy słabej stacji |u|/A bywa duże


def tekst_klipu(rng: np.random.Generator, wpm: float, sekund: float = KLIP_S) -> str:
    """Słowa 1-6 znaków, łącznie ~1,3 x tyle znaków, ile mieści się w klipie
    (znak ze spacją ~10 u = 12/wpm s)."""
    potrzeba = int(np.ceil(1.3 * sekund * wpm / 12.0)) + 2
    slowa, n = [], 0
    while n < potrzeba:
        d = int(rng.integers(1, 7))
        slowa.append("".join(rng.choice(list(C.ALPHABET[1:]), d)))
        n += d + 1
    return " ".join(slowa)


def klip_konst(rng: np.random.Generator, realism: bool = True,
               zakresy: dict | None = None):
    """(mel [512, N_MELS], drobny [512, 32], iq [512, 5], klucz [512], opis).
    Audio 6 s, sieć widzi środkowe 512 ramek; front-end I/Q na całym klipie."""
    from . import radio
    zakresy = ZAKRESY_KONST if zakresy is None else zakresy
    wpm = float(rng.uniform(*C.TEMPO_ZAKRES))
    tekst = tekst_klipu(rng, wpm) if rng.random() > zakresy.get("PUSTE", C.SILENCE_FRACTION) else ""
    n = int(KLIP_S * C.SR)
    audio, meta = radio.receive(tekst, rng, n_samples=n, wpm=wpm, realism=realism,
                                tempo_staly=True, z_kluczem=bool(tekst), zakresy=zakresy)
    mel, _ = Z.wytnij(Z.obraz_zboczy(audio))
    drobny, _ = Z.wytnij(Z.obraz_drobny(audio))
    iq, _ = Z.wytnij(ramki_iq(audio))
    k = meta.get("klucz")
    if k is None:
        kl = np.zeros(Z.RAMKI_ZBOCZA, dtype=np.float32)
    else:
        kl, _ = Z.wytnij(Z.klucz_ramek(k, 1 + audio.size // Z.HOP_ZBOCZA)[:, None])
        kl = kl[:, 0]
    meta["wpm"] = wpm
    return mel, drobny, iq, kl, meta


def wejscie_iq(iq: np.ndarray) -> np.ndarray:
    """Ramki I/Q -> wejście sieci (obcięte, float32)."""
    return np.clip(np.asarray(iq, np.float32), -KANAL_IQ_MAKS, KANAL_IQ_MAKS)
