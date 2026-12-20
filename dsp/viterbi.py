"""GRZEBIEŃ Z CEPSTRUM + VITERBI (19.10) — odczyt bez bramki, z budżetu prawdopodobieństw.

Pomysł operatora: jednostka z cepstrum („fizyka", HISTORIA „Cepstrum
przebiegu kluczowania"), do przebiegu przykładany grzebień, w każdej komórce
prawdopodobieństwo zepsutego elementu, a odczytem jest NAJBARDZIEJ
PRAWDOPODOBNY ciąg zgodny z gramatyką Morse'a („najkorzystniejsza tabela
prawdopodobieństw"; jak maska przesuwana po zapisie F2F w kasowniku).

Wejście: P(klucz wciśnięty) co 5 ms z sieci zboczy (dsp/zbocza.py).
Model: ciąg odcinków (semi-Markow):

    KROPKA ~1 u, KRESKA ~3 u                      (elementy)
    PRZERWA_Z ~1 u   — w znaku
    PRZERWA_L ~3 u   — między literami (ręka: 2,5-10 u, HISTORIA 18.10)
    PRZERWA_S ~7 u   — między słowami
    CISZA     >= 10 u — między nadaniami (sama się powtarza)

Wynik odcinka = WAGA_EMISJI * suma log-prawdopodobieństw ramek (filtr
dopasowany do długości: przy 17 WPM 14 ramek na jednostkę) + kara za
długość (log-normalna wokół wzorca x u). Siatka „sprężysta": każdy odcinek
może mieć własną długość, więc tempo ręki może pływać. Viterbi wybiera
najlepszy podział całego przebiegu — bez bramki S/N: szum daje po prostu
ciszę, bo żaden podział na elementy nie wygrywa z nią budżetem.
"""

from __future__ import annotations

import sys

import numpy as np
from numba import njit

from . import config as C
from . import zbocza as Z
from .grzebien import _ODWROTNY, NIEZNANY

DT = Z.HOP_ZBOCZA / C.SR                 # 5 ms
EPS = 1e-3                               # P obcięte do [EPS, 1-EPS]
WAGA_EMISJI = 0.3                        # ramki sąsiednie są skorelowane
KARA_DLUGOSCI = 4.0                      # waga kary log-normalnej

# (nazwa, czy_znak, wzorzec [u], sigma log, min [u], max [u])
ODCINKI = [
    ("K1", True, 1.0, 0.30, 0.4, 2.0),
    ("K3", True, 3.0, 0.25, 2.0, 5.0),
    ("PZ", False, 1.0, 0.35, 0.4, 2.0),
    # 11.12: PL 3,5 -> 3,0 (max 6 -> 5), PS 7,0/0,30/5 -> 6,0/0,35/4. Biblioteka próbek
    # (wyrównanie do logu SN2B i do odczytu zgłoszeń, HISTORIA 10.12): przerwa liter
    # mediana 3,0 u, przerwa słów 6,1-6,7 u, u prawdziwych rąk od 4 u — przy PS od 5 u
    # i wzorcu 7 sklejało „SQ2MMXGM”, „5NNTU”. Sama granica 4 u nic nie zmienia (decyduje
    # kara długości). Zgłoszenia SQ2MMX 3497 -> 3692 znanych słów (43 nagrania lepiej,
    # 7 gorzej), w tym 11.12 spoza pomiaru 236 -> 245; zbiór testowy 1384/1289 ->
    # 1387/1295; negatywy z bramką bez zmian (kiwi_am 4,75 -> 4,88 zn/min).
    ("PL", False, 3.0, 0.35, 2.0, 5.0),
    ("PS", False, 6.0, 0.35, 4.0, 12.0),
    ("CI", False, 15.0, 0.80, 10.0, 40.0),
]
NAZWY = [o[0] for o in ODCINKI]
# Ciężkie kluczowanie (F4GOU u SQ2MMX, 27.11): kropki 75 ms, przerwy w literze
# 40 ms, kreski w literze 150-205 ms, kreski na końcu litery 290-405 ms. Przy
# jednostce ~58 ms (pół okresu kropka+przerwa) kreska na końcu ma do 7 u, a K3
# kończy się na 5 — Viterbi tnie ją na dwie (U -> ..--, D -> Z, K -> Q).
# Tylko z kandydatką z tools.odczyt.jednostka_okresu: sama zmiana K3 dla
# wszystkich — 1384 słów jak bez niej, ale raporty MMX po 1-2 słowa w dół (27.11).
ODCINKI_CIEZKIE = [(n, z, w, (0.30 if n == "K3" else s), a, (7.0 if n == "K3" else b))
                   for n, z, w, s, a, b in ODCINKI]
# kto może być przed kim (gramatyka)
POPRZEDNICY = {
    "K1": ["PZ", "PL", "PS", "CI"], "K3": ["PZ", "PL", "PS", "CI"],
    "PZ": ["K1", "K3"], "PL": ["K1", "K3"], "PS": ["K1", "K3"],
    "CI": ["K1", "K3", "CI"],
}

# Szybkie słowa (20.12): keyer zawodniczy RG6G (film z kamery 19.12, sesja
# 234440) nadaje „5NN” i „TU” (część „CQ” też) ok. 2x szybciej niż resztę:
# kropka 29-32 ms, przerwa w znaku 10-15 ms (reszta: 41-47 i 19-27 ms).
# PZ zaczyna się od 0,4 u (3 ramki przy u = 35 ms) — kropki się zlewały:
# 5NN -> ATE/ATT/NET, TU -> TT (dekoder IC-7300 czytał dobrze). Drugi komplet
# stanów: elementy z jednostką SZYBKIE x u, przerwy jeszcze x SZYBKIE_PRZERWY
# (keyer dokłada kropkom stałe ms, przy szybkim tempie przerwy są względnie
# krótsze); przejście między tempami tylko na granicy słów (PS/CI). Na
# wyjściu te same nazwy odcinków co wolne — reszta łańcucha bez zmian.
# KARA_SZYBKICH: koszt każdego szybkiego elementu — szum nie wybiera szybkiego
# tempa za darmo. Pomiar standardowy (zbocza_5, p_z5_stary), bez -> z:
# zbiór testowy 1387/1295 -> 1387/1294, SQ2MMX 4244 -> 4283 (ocena 1350 ->
# 1352), negatywy z bramką nośna 0,71 -> 0,79, AM 4,88 -> 5,16, SSB i pokój
# bez zmian; wzorzec RG6G 31 -> 36 z 44 (TU 0 -> 5 z 7; 5NN 0 z 6 — piątki
# „.....” sieć nie rozdziela: dwie z pięciu przerw schodzą tylko do P 0,3-0,5
# na 2 ramki, wychodzi F/L/K). Bez kary (0,6/1,0/0): SQ2MMX 4306, ale pokój
# 0,91 -> 1,32, nośna 0,71 -> 1,11. None = wyłączone (stary odczyt).
SZYBKIE: float | None = 0.7
KARA_SZYBKICH = 1.0
SZYBKIE_PRZERWY = 0.6       # przerwy szybkiego słowa względem jego jednostki
_SZYBKIE_STANY = ("K1", "K3", "PZ", "PL")


def _gramatyka(szybkie: bool):
    """-> (nazwy stanów, poprzednicy) — z szybkimi stanami (nazwa + 's') albo bez."""
    nazwy = list(NAZWY)
    poprz = {k: list(v) for k, v in POPRZEDNICY.items()}
    if szybkie:
        nazwy += [n + "s" for n in _SZYBKIE_STANY]
        poprz.update({"K1s": ["PZs", "PLs", "PS", "CI"], "K3s": ["PZs", "PLs", "PS", "CI"],
                      "PZs": ["K1s", "K3s"], "PLs": ["K1s", "K3s"]})
        for n in ("PS", "CI"):
            poprz[n] = poprz[n] + ["K1s", "K3s"]
    return nazwy, poprz



# --------------------------------------------------------------------------
# Jednostka z cepstrum
# --------------------------------------------------------------------------
def jednostka_cepstrum(p: np.ndarray, okno_s: float = 8.0, krok_s: float = 4.0
                       ) -> tuple[float, np.ndarray]:
    """u [s] z cepstrum przebiegu: minimum sumy c(u) + c(3u) + 0,5 c(7u)
    (ujemne szpilki przy długościach odcinków), mediana po oknach.
    Zwraca (u, u w kolejnych oknach)."""
    n, k = int(okno_s / DT), int(krok_s / DT)
    q = np.arange(n) * DT
    uu = np.arange(0.025, 0.200, 0.001)
    wyn = []
    for s in range(0, max(1, p.size - n + 1), k):
        x = np.asarray(p[s:s + n], np.float64)
        if x.size < n // 2 or x.std() < 0.2:
            continue
        x = (x - x.mean()) * np.hanning(x.size)
        S = np.abs(np.fft.rfft(x, 4 * x.size)) ** 2
        c = np.fft.irfft(np.log(S + 1e-9 * S.max()))[:x.size]
        qx = q[:x.size]
        suma = np.interp(uu, qx, c) + np.interp(3 * uu, qx, c) + 0.5 * np.interp(7 * uu, qx, c)
        wyn.append(uu[np.argmin(suma)])
    wyn = np.array(wyn)
    return (float(np.median(wyn)) if wyn.size else float("nan")), wyn


# --------------------------------------------------------------------------
# Viterbi po odcinkach
# --------------------------------------------------------------------------
def dekoduj_najlepiej(p: np.ndarray, kandydaci: list[float]) -> tuple[str, float, float]:
    """Jednostka też jest parametrem: odczyt dla każdej kandydatki (cepstrum,
    grzebień, ...), wygrywa najlepszy wynik Viterbiego na ramkę.
    19.10: cepstrum przy S/N 20 dB dało raz 110 ms zamiast 67 ms (qso2, qso5
    z zestawu zaszumionego: 0 słów) — zgodne pomiary niczego nie zmieniają,
    niezgodne rozstrzyga dopasowanie do całego przebiegu. -> (tekst, u, wynik)."""
    naj = ("", float("nan"), -np.inf)
    for u in {round(float(x), 4) for x in kandydaci if np.isfinite(x) and x > 0}:
        tekst, _, wynik = dekoduj(p, u, z_wynikiem=True)
        if wynik > naj[2]:
            naj = (tekst, u, wynik)
    return naj


# w exe (PyInstaller) nie ma plików .py — pamięć podręczna numba nie ma gdzie
# się zaczepić; kompilacja przy starcie (1-2 s, w rozgrzewce)
@njit(cache=not getattr(sys, "frozen", False))
def _naprzod(cm, cg, znak, d, kara, granice, poprz, start):
    """Przebieg w przód Viterbiego po odcinkach. 22.10 (szybszy odczyt na
    żywo): w Pythonie/numpy 0,44 s na 12 s przebiegu (pętla po ramkach x
    stanach), tu ~100x mniej — te same działania w tej samej kolejności,
    remisy jak np.argmax (pierwszy). Odcinki stanu s: d[granice[s]:granice[s+1]]
    rosnąco; poprz[s] — poprzednicy, -1 = koniec listy."""
    T = cm.size - 1
    S = znak.size
    delta = np.full((T + 1, S), -np.inf)
    skad_d = np.zeros((T + 1, S), np.int32)
    skad_s = np.full((T + 1, S), -1, np.int8)
    for t in range(1, T + 1):
        for s in range(S):
            naj, naj_d, naj_s = -np.inf, 0, -1
            jest = False
            for j in range(granice[s], granice[s + 1]):
                dd = d[j]
                if dd > t:
                    break
                a = t - dd
                em = (cm[t] - cm[a]) if znak[s] else (cg[t] - cg[a])
                bp, jp = -np.inf, -1
                for q in range(S):
                    p = poprz[s, q]
                    if p < 0:
                        break
                    if jp < 0 or delta[a, p] > bp:
                        bp, jp = delta[a, p], p
                od_startu = False
                if a == 0 and start[s] >= bp:
                    bp = start[s]
                    od_startu = True
                w = bp + em + kara[j]
                if not jest or w > naj:
                    naj, naj_d, naj_s = w, dd, (-1 if od_startu else jp)
                    jest = True
            if jest:
                delta[t, s] = naj
                skad_d[t, s] = naj_d
                skad_s[t, s] = naj_s
    return delta, skad_d, skad_s


def dekoduj(p: np.ndarray, u: float, z_wynikiem: bool = False, odcinki: list | None = None):
    """P co 5 ms + jednostka -> (tekst ze spacjami, odcinki [(nazwa, od, do)])
    [, wynik na ramkę]. odcinki: tabela zamiast ODCINKI (te same nazwy i kolejność)."""
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    T = p.size
    cm = np.r_[0.0, np.cumsum(np.log(p))] * WAGA_EMISJI
    cg = np.r_[0.0, np.cumsum(np.log(1 - p))] * WAGA_EMISJI
    uf = u / DT                                   # ramek na jednostkę
    tab = list(odcinki or ODCINKI)
    szybkie = SZYBKIE is not None and SZYBKIE * uf >= 2.0     # szybka kropka >= 2 ramki
    if szybkie:
        tab += [(n + "s", z, wz * SZYBKIE * (1.0 if z else SZYBKIE_PRZERWY), sg,
                 mn * SZYBKIE * (1.0 if z else SZYBKIE_PRZERWY), mx * SZYBKIE)
                for n, z, wz, sg, mn, mx in tab if n in _SZYBKIE_STANY]
    nazwy, poprzednicy = _gramatyka(szybkie)
    par = []
    for nazwa, znak, wz, sig, mn, mx in tab:
        d = np.arange(max(1, int(round(mn * uf))), max(2, int(round(mx * uf))) + 1)
        kara = -KARA_DLUGOSCI * (np.log(d / (wz * uf))) ** 2 / (2 * sig ** 2)
        if nazwa in ("K1s", "K3s"):
            kara = kara - KARA_SZYBKICH
        par.append((znak, d, kara))
    S = len(nazwy)
    idx = {n: i for i, n in enumerate(nazwy)}
    poprz = np.full((S, S), -1, np.int64)
    for s, n in enumerate(nazwy):
        poprz[s, :len(poprzednicy[n])] = [idx[x] for x in poprzednicy[n]]
    start = np.zeros(S); start[[idx[n] for n in nazwy if n[:2] in ("K1", "K3")]] = -2.0   # można zacząć od czegokolwiek
    granice = np.r_[0, np.cumsum([d.size for _, d, _ in par])].astype(np.int64)
    delta, skad_d, skad_s = _naprzod(
        cm, cg, np.array([z for z, _, _ in par]), np.concatenate([d for _, d, _ in par]).astype(np.int64),
        np.concatenate([k for _, _, k in par]), granice, poprz, start)
    # powrót
    s = int(np.argmax(delta[T])); t = T
    odc = []
    while t > 0 and s >= 0:
        d = int(skad_d[t, s]); odc.append((nazwy[s][:2], t - d, t))
        s_prev = int(skad_s[t, s]); t -= d; s = s_prev
    odc.reverse()
    # odcinki -> tekst
    tekst, kod = [], ""
    for nazwa, a, b in odc:
        if nazwa in ("K1", "K3"):
            kod += "." if nazwa == "K1" else "-"
        elif nazwa in ("PL", "PS", "CI"):
            if kod:
                tekst.append(_ODWROTNY.get(kod, NIEZNANY)); kod = ""
            if nazwa in ("PS", "CI") and tekst and tekst[-1] != " ":
                tekst.append(" ")
    if kod:
        tekst.append(_ODWROTNY.get(kod, NIEZNANY))
    if z_wynikiem:
        return "".join(tekst).strip(), odc, float(np.max(delta[T])) / max(1, T)
    return "".join(tekst).strip(), odc
