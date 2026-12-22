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
from functools import lru_cache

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
# Ciężkie kluczowanie (F4GOU u SQ2MMX, 27.11): kropki 75 ms, przerwy w literze
# 40 ms, kreski w literze 150-205 ms, kreski na końcu litery 290-405 ms. Przy
# jednostce ~58 ms (pół okresu kropka+przerwa) kreska na końcu ma do 7 u, a K3
# kończy się na 5 — Viterbi tnie ją na dwie (U -> ..--, D -> Z, K -> Q).
# Tylko z kandydatką z tools.odczyt.jednostka_okresu: sama zmiana K3 dla
# wszystkich — 1384 słów jak bez niej, ale raporty MMX po 1-2 słowa w dół (27.11).
ODCINKI_CIEZKIE = [(n, z, w, (0.30 if n == "K3" else s), a, (7.0 if n == "K3" else b))
                   for n, z, w, s, a, b in ODCINKI]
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

# Drzewo kodów (20.12, w programie od 22.12): stan elementu pamięta początek
# litery (prefiks kodu), więc powstają tylko kody z tabeli; „*” zostaje najwyżej
# dla litery uciętej brzegiem okna. Do 22.12
# każdy ciąg elementów był dozwolony, a kod spoza tabeli rozbijał słowo:
# „9* CB M” -> „9A1CBM”, „DEF*SZF*SZPSE” -> „DE F4FS ZF4FSZ PSE”. Pomiar
# standardowy: SQ2MMX 4331 (ocena 1376) -> 4645 (1444), zbiór testowy
# 1387/1293 -> 1388/1295. Częstość liter dołożona do drzewa szkodzi (HISTORIA 20.12).
KODY = frozenset(k for k in _ODWROTNY if k)
PREFIKSY = sorted({k[:i] for k in KODY for i in range(1, len(k))})   # początki z dalszym ciągiem


def _gramatyka(szybkie: bool):
    """-> (nazwy stanów, [(odcinek z ODCINKI, szybki)], poprzednicy {stan: [(stan, kara)]}).

    K1|.- : kropka/kreska, po której kod liter to „.-” i ma dalszy ciąg;
    K1|E, K3|E : element kończący literę — wspólny dla wszystkich, więc przerwy
    liter i słów mają po dwóch poprzedników, a nie po jednym na literę."""
    nazwy, opis, poprz = [], [], {}

    def dodaj(n, odc, szybki):
        nazwy.append(n); opis.append((odc, szybki)); poprz[n] = []

    pasma = ("", "s") if szybkie else ("",)
    for b in pasma:
        for pf in PREFIKSY:
            dodaj(f"K{'1' if pf[-1] == '.' else '3'}{b}|{pf}", "K1" if pf[-1] == "." else "K3", b == "s")
            dodaj(f"PZ{b}|{pf}", "PZ", b == "s")
        dodaj(f"K1{b}|E", "K1", b == "s"); dodaj(f"K3{b}|E", "K3", b == "s")
        dodaj(f"PL{b}", "PL", b == "s")
        # okno urywa się w przerwie po pełnej literze (ślepy zaułek, tylko na końcu);
        # bez tego „5” na brzegu okna 20 s -> „EH” (9 z 10 strat pierwszej wersji, 20.12)
        dodaj(f"PZ{b}|KONIEC", "PZ", b == "s")
    dodaj("PS", "PS", False); dodaj("CI", "CI", False)
    for b in pasma:
        granica = [("PS", 0.0), ("CI", 0.0), (f"PL{b}", 0.0)]
        if ZMIANA_NA_PL:
            granica += [(f"PL{c}", -KARA_ZMIANY_PL) for c in pasma if c != b]
        for pf in PREFIKSY:
            k = f"K{'1' if pf[-1] == '.' else '3'}{b}|{pf}"
            poprz[k] = list(granica) if len(pf) == 1 else [(f"PZ{b}|{pf[:-1]}", 0.0)]
            poprz[f"PZ{b}|{pf}"] = [(k, 0.0)]
        konce = [(f"K1{b}|E", 0.0), (f"K3{b}|E", 0.0)]
        for e, (ke, _) in zip(".-", konce):
            if e in KODY:
                poprz[ke] += granica
            poprz[ke] += [(f"PZ{b}|{pf}", 0.0) for pf in PREFIKSY if pf + e in KODY]
        for n in (f"PL{b}", f"PZ{b}|KONIEC"):
            poprz[n] = list(konce)
        for n in ("PS", "CI"):
            poprz[n] += konce
    poprz["CI"].append(("CI", 0.0))
    return nazwy, opis, poprz


@lru_cache(maxsize=4)
def _siec(szybkie: bool, zmiana: bool, kara_zmiany: float):
    """Gramatyka w tablicach dla _naprzod (stała między oknami; klucz = ustawienia modułu)."""
    nazwy, opis, poprzednicy = _gramatyka(szybkie)
    idx = {n: i for i, n in enumerate(nazwy)}
    S, Q = len(nazwy), max(len(v) for v in poprzednicy.values())
    poprz, pkara = np.full((S, Q), -1, np.int64), np.zeros((S, Q))
    for s, n in enumerate(nazwy):
        for q, (x, kara) in enumerate(poprzednicy[n]):
            poprz[s, q], pkara[s, q] = idx[x], kara
    # zacząć można od każdego elementu, także w środku litery
    start = np.array([-2.0 if n[0] == "K" else 0.0 for n in nazwy])
    return nazwy, opis, poprz, pkara, start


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
    """Przebieg w przód Viterbiego po odcinkach (numba od 22.10). Odcinki stanu s:
    d[granice[s]:granice[s+1]] rosnąco; poprz[s] — poprzednicy, -1 = koniec listy.
    22.12: drzewo kodów to ~130 stanów zamiast 10. Najlepszy poprzednik stanu s
    w chwili a nie zależy od długości odcinka, więc liczony raz (wej, wej_s), a nie
    dla każdej długości; wynik i remisy (pierwszy) te same co w wersji wprost."""
    T = cm.size - 1
    S = znak.size
    Q = poprz.shape[1]
    delta = np.full((S, T + 1), -np.inf)
    wej = np.full((S, T + 1), -np.inf)
    wej_s = np.full((S, T + 1), -1, np.int16)
    skad_d = np.zeros((S, T + 1), np.int32)
    skad_s = np.full((S, T + 1), -1, np.int16)
    for s in range(S):                              # chwila 0: przed nią nic nie ma, tylko start
        wej[s, 0] = start[s]
    for t in range(1, T + 1):
        for s in range(S):
            ce = cm if znak[s] else cg
            naj, naj_d = -np.inf, 0
            for j in range(granice[s], granice[s + 1]):
                a = t - d[j]
                if a < 0:
                    break
                w = wej[s, a] + (ce[t] - ce[a]) + kara[j]
                if naj_d == 0 or w > naj:
                    naj, naj_d = w, d[j]
            if naj_d:
                delta[s, t] = naj
                skad_d[s, t] = naj_d
                skad_s[s, t] = wej_s[s, t - naj_d]
        for s in range(S):
            bp, jp = -np.inf, -1
            for q in range(Q):
                p = poprz[s, q]
                if p < 0:
                    break
                w0 = delta[p, t] + pkara[s, q]
                if jp < 0 or w0 > bp:
                    bp, jp = w0, p
            wej[s, t] = bp
            wej_s[s, t] = jp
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
    tab = {n: (z, wz, sg, mn, mx) for n, z, wz, sg, mn, mx in (odcinki or ODCINKI)}
    szybkie = SZYBKIE is not None and SZYBKIE * uf >= 2.0     # szybka kropka >= 2 ramki
    nazwy, opis, poprz, pkara, start = _siec(szybkie, ZMIANA_NA_PL, KARA_ZMIANY_PL)
    dlug = {}                                     # (odcinek, szybki) -> (znak, długości, kary)
    for nazwa, sz in set(opis):
        znak, wz, sig, mn, mx = tab[nazwa]
        ju = uf * SZYBKIE if sz else uf
        dd = df if znak else -df
        cel = max(1.0, wz * ju + dd)
        d = np.arange(max(1, int(round(mn * ju + dd))), max(2, int(round(mx * ju + dd))) + 1)
        kara = -KARA_DLUGOSCI * (np.log(d / cel)) ** 2 / (2 * sig ** 2)
        if sz and znak:
            kara = kara - KARA_SZYBKICH
        dlug[nazwa, sz] = (znak, d, kara)
    par = [dlug[o] for o in opis]
    granice = np.r_[0, np.cumsum([d.size for _, d, _ in par])].astype(np.int64)
    delta, skad_d, skad_s = _naprzod(
        cm, cg, np.array([z for z, _, _ in par]), np.concatenate([d for _, d, _ in par]).astype(np.int64),
        np.concatenate([k for _, _, k in par]), granice, poprz, pkara, start)
    # powrót
    s = int(np.argmax(delta[:, T])); t = T
    odc = []
    while t > 0 and s >= 0:
        d = int(skad_d[s, t]); odc.append((nazwy[s][:2], t - d, t))
        s_prev = int(skad_s[s, t]); t -= d; s = s_prev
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
        return "".join(tekst).strip(), odc, float(np.max(delta[:, T])) / max(1, T)
    return "".join(tekst).strip(), odc
