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

# Szybkie słowa (20.12): keyery w zawodach nadają „5NN”, „TU”, „TEST” (część
# „CQ”) szybciej niż resztę — RG6G (film z kamery 19.12) ok. 2x, LZ1ZF (20.12)
# ok. 0,75x. Przy jednej jednostce na okno szybkie kropki giną albo się zlewają:
# 5NN -> ATE/EE T TE, TU -> TT, TEST -> T E T (dekoder IC-7300 czytał dobrze).
# Drugi komplet stanów z jednostką SZYBKIE x u; przejście między tempami tylko
# na granicy słów (PS/CI). Na wyjściu te same nazwy odcinków co wolne.
# KARA_SZYBKICH: koszt każdego szybkiego elementu — szum nie wybiera szybkiego
# tempa za darmo. Pierwsza wersja (19.12) miała osobny współczynnik przerw 0,6
# dostrojony pod RG6G; na LZ1ZF szkodził — zastąpiła go poprawka DELTA (niżej).
# Pomiar 20.12 (pomiar standardowy zbocza_5 p_z5_stary; wzorce RG6G /44, LZ1ZF /65):
#   bez szybkich, bez DELTA      RG6G 31 LZ1ZF 49  test 1387/1295  SQ2MMX 4244 (ocena 1350)
#                                negatywy nośna 0,71 AM 4,88 SSB 1,90 pokój 0,91
#   0,7 przerwy 0,6 kara 1       RG6G 36 LZ1ZF 49  1387/1294  4283 (1352)  0,79 5,16 1,90 0,91
#   0,7 kara 0, bez DELTA        RG6G 34 LZ1ZF 62  1387/1295  4321 (1367)  1,11 5,18 1,90 1,09
#   0,7 kara 0, z DELTA          RG6G 34 LZ1ZF 63  1387/1293  4332 (1371)  1,27 5,26 1,90 1,15
#   0,7 kara 0,5, z DELTA (to)   RG6G 33 LZ1ZF 63  1387/1293  4331 (1375)  1,03 5,16 1,90 1,00
# 5NN u RG6G dalej 0 z 6 (piątki 65-80 WPM sieć nie rozdziela). None = wyłączone.
SZYBKIE: float | None = 0.7
KARA_SZYBKICH = 0.5
# Zmiana tempa także na przerwie między znakami (20.12, film R5DC 12:29): keyer
# dokleja szybsze „TEST” do znaku przerwą 108 ms (nie słowną) — ICOM „R5DCTEST”,
# program „R5DCT ST”: by przejść na szybkie tempo, Viterbi wstawiał przerwę
# słowną w miejscu „E” (w P wyraźne, 40 ms). Bez kary: SQ2MMX 4331 -> 4269,
# więcej śmieci; z karą 4 (i 8) pomiar standardowy jak bez zmiany (ocena 1376),
# wzorzec R5DC 19 -> 27/27 (wynik ten sam dla kar 0-8).
ZMIANA_NA_PL = True
KARA_ZMIANY_PL = 4.0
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
        if ZMIANA_NA_PL:
            poprz["K1s"] = poprz["K1s"] + ["PL"]
            poprz["K3s"] = poprz["K3s"] + ["PL"]
            for n in ("K1", "K3"):
                poprz[n] = poprz[n] + ["PLs"]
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
def _naprzod(cm, cg, znak, d, kara, granice, poprz, pkara, start):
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
                    w0 = delta[a, p] + pkara[s, q]
                    if jp < 0 or w0 > bp:
                        bp, jp = w0, p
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


# Zniekształcenie nadajnika (20.12, pomysł operatora): tor formujący nadajnika
# (narastanie i wygasanie obwiedni), keyer („weight”), filtr odbiornika i sama
# sieć przedłużają każdy element o stałe DELTA ms, a przerwy o tyle skracają —
# niezależnie od tempa. Kropka - przerwa w znaku = 2 DELTA. Zmierzone na
# obwiedni tonu: RG6G +10 ms przy 30 WPM i +9 ms w szybkim 5NN, LZ1ZF -1 / -2 ms.
# Względnie DELTA/u: niewidoczne przy wolnym tempie, przy 70 WPM połowa przerwy
# (u -> DELTA: przerwa znika — granica czytelności). Jak Doppler: systematyczne
# zniekształcenie mierzone z samego sygnału i odejmowane we wzorcach.
# Mierzone z P sieci, nie z dźwięku: sieć sama częściowo odkręca wagę (RG6G
# w P: kropka 35, przerwa 35 ms — DELTA 0), a u LZ1ZF poprawia za mocno
# (kropka 25, przerwa 45 ms — DELTA -10 ms). DELTA z P obejmuje wszystko naraz:
# nadajnik, keyer, filtr odbiornika i sieć.
DELTA = True                 # False = bez poprawki (stary odczyt)
DELTA_MAKS = 0.4             # |DELTA| najwyżej tyle u ...
DELTA_MAKS_S = 0.015         # ... i tyle sekund
DELTA_MIN_ELEM = 8           # tyle kropek i tyle przerw w znaku, inaczej DELTA = 0


def delta_stacji(p: np.ndarray, u: float) -> float:
    """P co 5 ms + jednostka -> DELTA [s]: (mediana kropek - mediana przerw w znaku) / 2.
    Kropki i przerwy w znaku: odcinki P > 0,5 / <= 0,5 krótsze niż 2 u. Jednostka
    z grzebienia/cepstrum to pół okresu kropka+przerwa — DELTA jej nie zmienia."""
    b = np.asarray(p) > 0.5
    if b.size < 3 or not np.isfinite(u) or u <= 0:
        return 0.0
    zm = np.r_[0, np.flatnonzero(np.diff(b.astype(np.int8))) + 1, b.size]
    dl = (zm[1:] - zm[:-1]) * DT
    stan = b[zm[:-1]]
    wn = (dl > 0.2 * u) & (dl < 2.0 * u)
    wn[0] = wn[-1] = False                        # odcinki ucięte brzegiem okna
    kr, pr = dl[wn & stan], dl[wn & ~stan]
    if kr.size < DELTA_MIN_ELEM or pr.size < DELTA_MIN_ELEM:
        return 0.0
    d = (float(np.median(kr)) - float(np.median(pr))) / 2
    m = min(DELTA_MAKS * u, DELTA_MAKS_S)
    return float(np.clip(d, -m, m))


def dekoduj(p: np.ndarray, u: float, z_wynikiem: bool = False, odcinki: list | None = None):
    """P co 5 ms + jednostka -> (tekst ze spacjami, odcinki [(nazwa, od, do)])
    [, wynik na ramkę]. odcinki: tabela zamiast ODCINKI (te same nazwy i kolejność)."""
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    T = p.size
    cm = np.r_[0.0, np.cumsum(np.log(p))] * WAGA_EMISJI
    cg = np.r_[0.0, np.cumsum(np.log(1 - p))] * WAGA_EMISJI
    uf = u / DT                                   # ramek na jednostkę
    df = delta_stacji(p, u) / DT if DELTA else 0.0  # ramek: + do elementów, - z przerw
    tab = [(n, z, wz, sg, mn, mx, uf) for n, z, wz, sg, mn, mx in (odcinki or ODCINKI)]
    szybkie = SZYBKIE is not None and SZYBKIE * uf >= 2.0     # szybka kropka >= 2 ramki
    if szybkie:
        tab += [(n + "s", z, wz, sg, mn, mx, uf * SZYBKIE)
                for n, z, wz, sg, mn, mx, _ in tab if n in _SZYBKIE_STANY]
    nazwy, poprzednicy = _gramatyka(szybkie)
    par = []
    for nazwa, znak, wz, sig, mn, mx, ju in tab:
        dd = df if znak else -df
        cel = max(1.0, wz * ju + dd)
        d = np.arange(max(1, int(round(mn * ju + dd))), max(2, int(round(mx * ju + dd))) + 1)
        kara = -KARA_DLUGOSCI * (np.log(d / cel)) ** 2 / (2 * sig ** 2)
        if nazwa in ("K1s", "K3s"):
            kara = kara - KARA_SZYBKICH
        par.append((znak, d, kara))
    S = len(nazwy)
    idx = {n: i for i, n in enumerate(nazwy)}
    poprz = np.full((S, S), -1, np.int64)
    for s, n in enumerate(nazwy):
        poprz[s, :len(poprzednicy[n])] = [idx[x] for x in poprzednicy[n]]
    pkara = np.zeros((S, S))                      # kara za przejście (zmiana tempa na PL)
    for s, n in enumerate(nazwy):
        for q, x in enumerate(poprzednicy[n]):
            if x[:2] == "PL" and (x[-1] == "s") != (n[-1] == "s"):
                pkara[s, q] = -KARA_ZMIANY_PL
    start = np.zeros(S); start[[idx[n] for n in nazwy if n[:2] in ("K1", "K3")]] = -2.0   # można zacząć od czegokolwiek
    granice = np.r_[0, np.cumsum([d.size for _, d, _ in par])].astype(np.int64)
    delta, skad_d, skad_s = _naprzod(
        cm, cg, np.array([z for z, _, _ in par]), np.concatenate([d for _, d, _ in par]).astype(np.int64),
        np.concatenate([k for _, _, k in par]), granice, poprz, pkara, start)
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
