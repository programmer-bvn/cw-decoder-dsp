"""PACZKA Z ZAWODÓW — próbki do biblioteki z nagrania i logu Cabrillo (10.12).

Paczki rzeczywiste (docs/BIBLIOTEKA.md) z WAE DX CW 08–09.08.2026 (SN2B):
--kto stacja: nadania stacji nagrywającej — znak korespondenta i numer wysłany
(„K1LZ 5NN 115”); SN2B kluczuje komputer, równo 30 WPM.
--kto korespondent: odpowiedzi korespondentów — numer odebrany z logu
(„5NN 0050”); tu są prawdziwe ręce, bugi, różne tempa i siły sygnału.
Czasy klucza z wyrównania (dsp/wyrownanie.py).

Dla każdego QSO, które tools/log_zawodow znalazł w nagraniu (kotwica: numer
wysłany w stenogramie):
  1. okno nagrania od początku wiersza stenogramu, przygotowanie jak w programie
     (ton, obce stacje, przestrojenie, wzmocnienie), P(klucz) z sieci zboczy;
  2. odczyt swobodny okna (Viterbi z kandydatkami jednostki) — gdzie jest numer
     i całe nadanie, w którym leży (przerwy krótsze niż PRZERWA_NADANIA u);
  3. wyrównanie wariantów treści z logu: numer pełny, z zerami z przodu,
     skrócony (T=0, N=9), raport 5NN/599/bez, ze znakiem i bez, numer raz
     albo dwa razy. Wygrywa najlepszy wynik;
  4. próbka wchodzi, gdy wyrównana treść tłumaczy przebieg prawie tak dobrze
     jak odczyt swobodny (PROG_JAKOSCI). Na syntetykach (40 próbek, 10.12):
     dobra treść -0,06..+0,05, treść odwrócona -0,06..-0,80; błąd czasu klucza
     mediana 2,5 ms, p95 5,6 ms.

    python -m tools.paczka_zawodow LOG.cbr STENOGRAM_KAT MP3_KAT --wyjscie PACZKA [--czesc k/n] [--ile N]

--czesc k/n: co n-te QSO od k-tego, kilka procesów naraz; każdy pisze własną
paczkę (PACZKA_k), `--scal` skleja je w jedną.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dsp import biblioteka as B, frontend, viterbi as V, wyrownanie as W, zbocza as Z  # noqa: E402
from tools import log_zawodow as L, odczyt, pomiar_standardowy as PS  # noqa: E402

MODEL = REPO / "runs" / "zbocza_5" / "siec.npz"
PRZED_S, PO_S = 3.0, 30.0       # okno wokół początku wiersza stenogramu
PRZERWA_NADANIA = 12.0          # u — dłuższa przerwa kończy nadanie (przerwa słów ~7 u)
MARGINES_S = 0.4                # cisza dookoła nadania w próbce
PROG_JAKOSCI = -0.05            # em(wyrównane) - em(swobodne) na ramkę
KOR_PO_STACJI_S = 0.15          # okno korespondenta: od końca numeru stacji
KOR_OKNO_S = 8.0                # „5NN 0050” przy 20 WPM ~3 s + zwłoka odpowiedzi


def warianty(przed: list[str], nr: int) -> list[str]:
    """Treści do wyrównania: [słowo przed] [5NN|599] numer [numer]. Numer
    pełny, z zerami z przodu (3 i 4 cyfry — korespondenci dają „0012”),
    skrócony (T=0, N=9, zera z przodu jako T)."""
    nry = set()
    for s in {str(nr), f"{nr:03d}", f"{nr:04d}"}:
        nry |= {s, s.replace("0", "T"), s.replace("9", "N"), s.replace("0", "T").replace("9", "N"),
                "T" * (len(s) - len(s.lstrip("0"))) + s.lstrip("0")}
    wyn = []
    for n, r, z, dwa in itertools.product(sorted(nry), ("5NN", "599", ""), przed, (False, True)):
        wyn.append(" ".join(x for x in (z, r, n, n if dwa else "") if x))
        # SN2B 10.12: 211 z 1068 nadań odrzuconych, bo odczyt swobodny widział
        # „5NN1189” — między raportem a numerem przerwa liter, nie słów
        if r:
            wyn.append(" ".join(x for x in (z, r + n, n if dwa else "") if x))
    return sorted(set(wyn))


def _em(p: np.ndarray, klucz: list, t0: float = 0.0) -> float:
    k = np.zeros(p.size)
    for a, b in klucz:
        k[int(round((a - t0) / V.DT)):int(round((b - t0) / V.DT))] = 1
    q = np.clip(p, V.EPS, 1 - V.EPS)
    return float(np.mean(k * np.log(q) + (1 - k) * np.log(1 - q)))


def slowa_nadania(znaki: list, nr: int, u: float):
    """Znaki odczytu swobodnego [(z, od, do)] -> (słowa [(słowo, od, do)] nadania,
    w którym jest numer nr; indeks ostatniego słowa z numerem) albo None.
    Nadanie: litery z przerwami < PRZERWA_NADANIA u."""
    lit = [x for x in znaki if x[0] != " "]
    if not lit:
        return None
    nad, cur = [], [lit[0]]
    for x in lit[1:]:
        if x[1] - cur[-1][2] > PRZERWA_NADANIA * u:
            nad.append(cur); cur = []
        cur.append(x)
    nad.append(cur)
    for n in nad:
        od, do = n[0][1], n[-1][2]
        slowa = []
        nowe = True
        for z, a, b in znaki:
            if a < od - 1e-6 or a > do + 1e-6:
                continue
            if z == " ":
                nowe = True
            elif nowe:
                slowa.append([z, a, b]); nowe = False
            else:
                slowa[-1][0] += z; slowa[-1][2] = b
        j = None
        for i in range(len(slowa)):
            for d in range(3):                       # numer rozbity na 1-3 słowa
                if i - d >= 0 and L.liczba("".join(w[0] for w in slowa[i - d:i + 1])) == nr:
                    j = i
        if j is None and nr in L.numery([w[0] for w in slowa]):
            j = max(i for i in range(len(slowa)) if nr in L.numery([slowa[i][0]]) or i == len(slowa) - 1)
        if j is not None:
            return slowa, j
    return None


def _odczyt(okno: np.ndarray, model):
    """Okno dźwięku -> (przygotowany dźwięk, ton, P, u, odcinki swobodne) albo None."""
    przyg, ton = odczyt.przygotuj(okno)
    p = Z.przebieg_sieci(przyg, model)
    kand = [V.jednostka_cepstrum(p)[0], odczyt.jednostka_grzebienia(p)]
    r = PS._najlepszy(p, kand, odczyt.jednostka_okresu(p))
    if r is None:
        return None
    return przyg, ton, p, r[0], r[1]


def _dopasuj(p: np.ndarray, u: float, slowa: list, j: int, nr: int, przed: list[str]):
    """Słowa nadania z numerem na pozycji j -> najlepsze wyrównanie treści
    (od, do, tekst, klucz, znaki, jakość, odczyt swobodny) albo powód odrzucenia."""
    koniec_p = p.size * V.DT
    # SN2B 10.12: w nadaniu bywa więcej niż treść z logu („KC1XX E E KC1XX 5NN 013”,
    # „E” z szumu na brzegu) — próby od każdego z 4 słów przed numerem, koniec na
    # numerze albo na jego powtórzeniu; margines do połowy przerwy do sąsiada
    konce = [j] + ([j + 1] if j + 1 < len(slowa) and L.liczba(slowa[j + 1][0]) == nr else [])
    naj = None
    for i0, i1 in itertools.product(range(max(0, j - 3), j + 1), konce):
        przerwa_przed = slowa[i0 - 1][2] if i0 else 0.0
        po = slowa[i1 + 1][1] if i1 + 1 < len(slowa) else koniec_p
        od = max(0.0, slowa[i0][1] - min(MARGINES_S, (slowa[i0][1] - przerwa_przed) / 2))
        do = min(koniec_p, slowa[i1][2] + min(MARGINES_S, (po - slowa[i1][2]) / 2))
        # 13.12: od/do na siatce ramek — dźwięk tnie się od od*SR, a klucz liczy
        # od ramki round(od/DT); pół przerwy poza siatką dawało do ±2,5 ms
        od, do = round(od / V.DT) * V.DT, round(do / V.DT) * V.DT
        pp = p[int(round(od / V.DT)):int(round(do / V.DT))]
        _, odc_sw = V.dekoduj(pp, u)
        em_sw = _em(pp, [(a0 * V.DT, b0 * V.DT) for n, a0, b0 in odc_sw if n in ("K1", "K3")])
        swob = "".join(z for z, *_ in PS._znaki(odc_sw)).strip()
        lepszy = None
        for t in warianty(przed, nr):
            w = W.wyrownaj(pp, u, t)
            if w is not None and (lepszy is None or w[0] > lepszy[1][0]):
                lepszy = (t, w)
        if lepszy is None:
            continue
        tekst, (_, klucz, znaki) = lepszy
        jak = _em(pp, klucz) - em_sw
        # najdłuższa treść, która przechodzi próg; przy równej — lepsza jakość
        klucz_wyb = (jak >= PROG_JAKOSCI, len(tekst.replace(" ", "")), jak)
        if naj is None or klucz_wyb > naj[0]:
            naj = (klucz_wyb, od, do, tekst, klucz, znaki, jak, swob)
    if naj is None:
        return "żaden wariant się nie mieści"
    _, od, do, tekst, klucz, znaki, jakosc, swob = naj
    if jakosc < PROG_JAKOSCI:
        return f"słabe dopasowanie {jakosc:+.3f} ({tekst} / {swob})"
    return od, do, tekst, klucz, znaki, jakosc, swob


def _wynik(przyg, ton, u, s0, sr, d):
    od, do, tekst, klucz, znaki, jakosc, swob = d
    klucz, znaki = W.do_dzwieku(klucz, znaki)
    return dict(audio=przyg[int(round(od * sr)):int(round(do * sr))], klucz=klucz, znaki=znaki,
                tekst=tekst, u=u, wpm=1.2 / u, ton=ton, jakosc=round(jakosc, 4), swobodny=swob,
                od_s=round(s0 / sr + od, 3))


def probka(a: np.ndarray, sr: int, t_wiersza: float, q, model, kto: str = "stacja"):
    """Okno nagrania (od t_wiersza - PRZED_S) -> (słownik próbki | None, powód).
    kto="stacja": nadanie stacji nagrywającej („K1LZ 5NN 115”, numer wysłany);
    kto="korespondent": odpowiedź korespondenta po numerze stacji („5NN 0050”,
    numer odebrany)."""
    s0 = max(0, int((t_wiersza - PRZED_S) * sr))
    okno = a[s0:s0 + int((PRZED_S + PO_S) * sr)]
    if okno.size < sr * 5:
        return None, "okno poza plikiem"
    r = _odczyt(okno, model)
    if r is None:
        return None, "brak jednostki"
    przyg, ton, p, u, odc = r
    g = slowa_nadania(PS._znaki(odc), int(q.nr_w), u)
    if g is None:
        return None, "numeru stacji nie ma w odczycie okna"
    slowa, j = g
    if kto == "stacja":
        d = _dopasuj(p, u, slowa, j, int(q.nr_w), [q.znak, ""])
        return (None, d) if isinstance(d, str) else (_wynik(przyg, ton, u, s0, sr, d), "ok")
    # Korespondent: osobne okno od końca numeru stacji, przygotowanie od nowa —
    # w oknie stacji ton i kasowanie obcych ustawiają się na stację nagrywającą
    # (głośną), a korespondent jest dla nich „obcy”
    s1 = s0 + int((slowa[j][2] + KOR_PO_STACJI_S) * sr)
    okno = a[s1:s1 + int(KOR_OKNO_S * sr)]
    if okno.size < sr * 3:
        return None, "okno korespondenta poza plikiem"
    r = _odczyt(okno, model)
    if r is None:
        return None, "brak jednostki korespondenta"
    przyg, ton, p, u, odc = r
    try:
        nr_o = int(q.nr_o)
    except ValueError:
        return None, f"numer odebrany nie jest liczbą ({q.nr_o})"
    g = slowa_nadania(PS._znaki(odc), nr_o, u)
    if g is None:
        return None, "numeru korespondenta nie ma w odczycie"
    slowa, j = g
    d = _dopasuj(p, u, slowa, j, nr_o, ["", "TU", "R"])
    return (None, d) if isinstance(d, str) else (_wynik(przyg, ton, u, s1, sr, d), "ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("stenogram", type=Path)
    ap.add_argument("mp3", type=Path)
    ap.add_argument("--wyjscie", type=Path, required=True)
    ap.add_argument("--czesc", default="1/1")
    ap.add_argument("--ile", type=int, default=0, help="tylko tyle QSO (próba)")
    ap.add_argument("--scal", action="store_true", help="sklej paczki części w --wyjscie")
    ap.add_argument("--kto", choices=("stacja", "korespondent"), default="stacja",
                    help="nadania stacji nagrywającej albo odpowiedzi korespondentów")
    arg = ap.parse_args()
    if arg.scal:
        return scal(arg.wyjscie)
    k, n = (int(x) for x in arg.czesc.split("/"))
    nagl, qso, _ = L.czytaj_cabrillo(arg.log)
    st = L.czytaj_stenogram(arg.stenogram)
    przes, _, wyn = L.porownaj(qso, st)
    L.pasmo_nagrania(wyn)
    znal = [(q, kw) for q, kw, *_ in wyn if kw is not None]
    znal = znal[k - 1::n]
    if arg.ile:
        znal = znal[:arg.ile]
    cel = arg.wyjscie if n == 1 else arg.wyjscie.with_name(f"{arg.wyjscie.name}_{k}")
    from dsp.siec_numpy import SiecNumpy
    model = SiecNumpy(MODEL)
    znak_st = nagl.get("CALLSIGN", "?")
    kogo = znak_st if arg.kto == "stacja" else f"korespondentów {znak_st} (odpowiedź po numerze stacji)"
    opis = (f"rzeczywiste: nadania {kogo}, {nagl.get('CONTEST', '?')}, log {arg.log.name}, "
            f"nagranie {arg.mp3}; treść z logu (pewnosc=log), czasy klucza z wyrównania "
            f"(dsp/wyrownanie.py, klucz_z=wyrownanie); dźwięk po odczyt.przygotuj (ton -> "
            f"{V.C.TONE_CENTER:.0f} Hz, obce skasowane, wzmocnienie) — jak go widzi sieć; "
            f"część {arg.czesc}. Nagrania cudze: tylko do użytku wewnętrznego.")
    powody: dict[str, int] = {}
    t_start = time.time()
    ostatni_plik, a = None, None
    with B.Paczka(cel, opis) as pacz, open(cel / "przebieg.log", "w", encoding="utf-8") as log:
        for i, (q, kw) in enumerate(sorted(znal, key=lambda x: x[1].czas)):
            plik, miejsce = L.plik_i_miejsce(kw.czas).split()
            if plik != ostatni_plik:
                sciezka = arg.mp3 / plik
                a = frontend.load_audio(sciezka) if sciezka.exists() else None
                if a is not None:
                    a = a - a.mean()                  # SN0HQ: stała składowa ~0,03
                ostatni_plik = plik
            if a is None:
                powod, w = "brak pliku", None
            else:
                t = kw.czas.minute * 60 + kw.czas.second
                try:
                    w, powod = probka(a, 8000, t, q, model, arg.kto)
                except Exception as e:            # jedno QSO nie zatrzymuje całości
                    w, powod = None, f"BŁĄD {type(e).__name__}: {e}"
            klucz_powodu = powod.split(" (")[0].split(" +")[0].split(" -")[0]
            powody[klucz_powodu] = powody.get(klucz_powodu, 0) + 1
            log.write(f"{q.nr_wiersza}\t{q.czas:%Y-%m-%d %H:%M}\t{q.znak}\t{q.nr_w}\t{plik} {miejsce}\t{powod}"
                      + (f"\t{w['tekst']}\t{w['jakosc']:+.3f}\t{w['swobodny']}" if w else "") + "\n")
            log.flush()
            if w:
                czas = kw.czas.replace(minute=0, second=0, microsecond=0) + timedelta(seconds=w["od_s"])
                pacz.dodaj(w["audio"], w["klucz"], w["znaki"], w["tekst"], "log", "wyrownanie",
                           u=w["u"], wpm=round(w["wpm"], 2), ton=w["ton"], snr_db=None,
                           zrodlo=f"{plik} {w['od_s'] // 60:02.0f}:{w['od_s'] % 60:04.1f}",
                           czas_utc=czas.strftime("%Y-%m-%dT%H:%M:%S"), stacja=znak_st if arg.kto == "stacja" else q.znak,
                           qso_log=q.nr_wiersza, jakosc=w["jakosc"], swobodny=w["swobodny"])
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(znal)}  próbek {pacz.ile}  {time.time() - t_start:.0f} s", flush=True)
        ile = pacz.ile
    pods = [f"{cel}: {ile} próbek z {len(znal)} QSO, {time.time() - t_start:.0f} s"] + \
        [f"  {v:5d}  {k_}" for k_, v in sorted(powody.items(), key=lambda x: -x[1])]
    (cel / "WYNIK.txt").write_text("\n".join(pods) + "\n", encoding="utf-8")
    print("\n".join(pods))


def scal(cel: Path) -> None:
    # tylko <nazwa>_<liczba>: „sn2b_wae_2026_*” łapało też „sn2b_wae_2026_korespondenci_1”
    czesci = sorted(p for p in cel.parent.glob(f"{cel.name}_*")
                    if p.name[len(cel.name) + 1:].isdigit() and (p / "probki.jsonl").exists())
    opis = (czesci[0] / "OPIS.txt").read_text(encoding="utf-8").split("\n", 1)[1].replace(
        ", część ", ", scalone z części; było: część ") if czesci else ""
    wsz = []
    for c in czesci:
        wsz += list(B.czytaj(c))
    wsz.sort(key=lambda p: p.opis.get("czas_utc") or "")
    with B.Paczka(cel, opis.strip()) as pacz:
        for p in wsz:
            o = {k: v for k, v in p.opis.items() if k not in ("format", "od", "n", "sr", "klucz_z", "skala")}
            pacz.dodaj(p.audio, p.klucz, p.znaki, p.tekst, p.pewnosc, p.opis["klucz_z"], **o)
    print(f"{cel}: {len(wsz)} próbek z {len(czesci)} części")


if __name__ == "__main__":
    main()
