"""PACZKA ZE ZGŁOSZEŃ — nadania z nagrań użytkowników do biblioteki (10.12).

Zgłoszenia (zgloszenia/*/nagranie.flac, ok. 9 h, prawie wszystko SQ2MMX,
FTDX10) to prawdziwe ręce, bugi, pile-upy i słabe stacje — tego, czego nie
ma w zawodach (SN2B i korespondenci to klucze komputerowe). Ale treści nikt
nie spisał: raport ma najwyżej opis („em35uarl pileup”).

Dlatego treść jest z odczytu dekodera (pewnosc="odczyt"), jak w programie:
przygotowanie, sieć zboczy, bramka taktu, okna 20 s, słownik z echem. Na
próbkę idzie jedno nadanie (słowa z przerwami < NOWA_LINIA_S, najwyżej
MAKS_S), czasy klucza z wyrównania na surowym P sieci (bramka taktu psuje
wyrównanie — HISTORIA 10.12). Pole "znane": ile słów potwierdza słownik;
"wszystkie_znane" = każde słowo znane — treść z takich nadań jest pewniejsza
(znak z echem, RST, kody Q), reszta tylko do statystyki rytmu.

Od 11.12 tylko część treningowa zgłoszeń (tools/podzial_zgloszen); część do
oceny zostaje poza biblioteką. Pole "w_ocenie" (False) mówi, że próbki
pochodzą spoza zbioru oceny.

    python -m tools.paczka_zgloszen --wyjscie PACZKA [--czesc k/n] [--scal]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dsp import biblioteka as B, config as C, frontend, slownik as SL, viterbi as V, wyrownanie as W, zbocza as Z  # noqa: E402
from tools import odczyt, pomiar_standardowy as PS  # noqa: E402
from tools.gui import analiza as A  # noqa: E402
from tools.paczka_zawodow import PROG_JAKOSCI, _em, scal  # noqa: E402

MODEL = REPO / "runs" / "zbocza_5" / "siec.npz"
KATALOG = REPO / "zgloszenia"
KAWALEK_S = 600          # przygotowanie co 10 min (jak stenogram)
NOWA_LINIA_S = 2.0       # przerwa dłuższa = nowe nadanie
MAKS_S = 15.0            # dłuższe nadanie dzielone na przerwach słów
MARGINES_S = 0.4


def _slowa(wsz: list, u: float, echo: dict, stale: frozenset) -> list:
    """Znaki [(z, od, do)] -> [(słowo, od, do, znane)] ze spacjami ze słownika."""
    litery = [(a0, b0) for z, a0, b0 in wsz if z != " "]
    wyn, i = [], 0
    for w, zn in SL.koloruj(wsz, u, echo, stale):
        n = len(w)
        wyn.append((w, litery[i][0], litery[i + n - 1][1], bool(zn)))
        i += n
    return wyn


def nadania(slowa: list) -> list[list]:
    """Słowa -> nadania (listy słów): przerwa > NOWA_LINIA_S albo długość > MAKS_S."""
    wyn, cur = [], []
    for s in slowa:
        if cur and (s[1] - cur[-1][2] > NOWA_LINIA_S or s[2] - cur[0][1] > MAKS_S):
            wyn.append(cur); cur = []
        cur.append(s)
    if cur:
        wyn.append(cur)
    return wyn


def kawalek(a: np.ndarray, model, echo: dict, stale: frozenset):
    """Dźwięk (do 10 min) -> (przygotowany, ton, surowe P, [(nadanie, u)])."""
    przyg, ton = odczyt.przygotuj(a)
    p_sur = Z.przebieg_sieci(przyg, model)
    p = A.bramka_taktu(p_sur.astype(np.float32))
    wyn = []
    for s in range(0, p.size, PS.OKNO):
        q = p[s:s + PS.OKNO]
        kand, ko = [V.jednostka_cepstrum(q)[0], odczyt.jednostka_grzebienia(q)], odczyt.jednostka_okresu(q)
        r = PS._najlepszy(q, kand, ko)
        if r is None:
            continue
        u = r[0]
        wsz = [(z, a0 + s * V.DT, b0 + s * V.DT) for z, a0, b0 in PS._znaki(r[1])]
        if not any(z != " " for z, *_ in wsz):
            continue
        for n in nadania(_slowa(wsz, u, echo, stale)):
            wyn.append((n, u))
    return przyg, ton, p_sur, wyn


def probka(przyg, p_sur, slowa: list, u: float, poprz_do: float, nast_od: float):
    """Nadanie -> słownik próbki albo powód odrzucenia."""
    # 10.12, próba na EM35UARL: na brzegach nadań szum czytany jako „N9 O T”,
    # „T G ( I” — nieznane słowa z brzegów odcinane, w środku zostają
    while slowa and not slowa[0][3]:
        poprz_do = max(poprz_do, slowa[0][2]); slowa = slowa[1:]
    while slowa and not slowa[-1][3]:
        nast_od = min(nast_od, slowa[-1][1]); slowa = slowa[:-1]
    if not slowa:
        return "brak znanego słowa (szum E/T)"
    tekst = " ".join(s[0] for s in slowa)
    if any(z not in C.MORSE_DICT for z in tekst.replace(" ", "")):
        return "znaki nieznane (*, ?)"
    if not any(len(s[0]) >= 2 and s[3] for s in slowa):
        return "brak znanego słowa (szum E/T)"
    koniec = p_sur.size * V.DT
    od = max(0.0, slowa[0][1] - min(MARGINES_S, (slowa[0][1] - poprz_do) / 2))
    do = min(koniec, slowa[-1][2] + min(MARGINES_S, (nast_od - slowa[-1][2]) / 2))
    od, do = round(od / V.DT) * V.DT, round(do / V.DT) * V.DT   # 13.12: siatka ramek (paczka_zawodow)
    pp = p_sur[int(round(od / V.DT)):int(round(do / V.DT))]
    w = W.wyrownaj(pp, u, tekst)
    if w is None:
        return "treść nie mieści się w przebiegu"
    _, klucz, znaki = w
    _, odc_sw = V.dekoduj(pp, u)
    jak = _em(pp, klucz) - _em(pp, [(a0 * V.DT, b0 * V.DT) for n, a0, b0 in odc_sw if n in ("K1", "K3")])
    if jak < PROG_JAKOSCI:
        return f"słabe dopasowanie {jak:+.3f}"
    znane = sum(s[3] for s in slowa)
    klucz, znaki = W.do_dzwieku(klucz, znaki)    # 13.12: czas w dźwięku, nie środek ramki
    return dict(audio=przyg[int(round(od * C.SR)):int(round(do * C.SR))], klucz=klucz, znaki=znaki,
                tekst=tekst, u=u, jakosc=round(jak, 4), od=od, znane=f"{znane}/{len(slowa)}",
                wszystkie_znane=znane == len(slowa))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wyjscie", type=Path, required=True)
    ap.add_argument("--czesc", default="1/1")
    ap.add_argument("--ile", type=int, default=0, help="tylko tyle zgłoszeń (próba)")
    ap.add_argument("--scal", action="store_true")
    arg = ap.parse_args()
    if arg.scal:
        return scal(arg.wyjscie)
    k, n = (int(x) for x in arg.czesc.split("/"))
    from tools.podzial_zgloszen import do_oceny
    # 11.12: zgłoszenia do oceny nie wchodzą do biblioteki (tools/podzial_zgloszen)
    zgl = sorted(p.parent for p in KATALOG.glob("*/nagranie.*") if not do_oceny(p.parent.name))[k - 1::n]
    if arg.ile:
        zgl = zgl[:arg.ile]
    cel = arg.wyjscie if n == 1 else arg.wyjscie.with_name(f"{arg.wyjscie.name}_{k}")
    from dsp.siec_numpy import SiecNumpy
    model = SiecNumpy(MODEL)
    opis = ("rzeczywiste: zgłoszenia użytkowników (zgloszenia/*/nagranie), treść z odczytu "
            "dekodera ze słownikiem (pewnosc=odczyt; znane / wszystkie_znane), czasy klucza "
            "z wyrównania na surowym P (klucz_z=wyrownanie); dźwięk po odczyt.przygotuj. "
            f"Tylko zgłoszenia treningowe (tools/podzial_zgloszen). Część {arg.czesc}.")
    powody: dict[str, int] = {}
    t0 = time.time()
    with B.Paczka(cel, opis) as pacz, open(cel / "przebieg.log", "w", encoding="utf-8") as log:
        for kat in zgl:
            meta = json.loads((kat / "raport.json").read_text(encoding="utf-8"))
            znak = (meta.get("znak") or "").upper()
            stale = frozenset({znak}) if znak else frozenset()
            plik = next(kat.glob("nagranie.*"))
            try:
                a = frontend.load_audio(plik)
            except Exception as e:
                log.write(f"{kat.name}\tBŁĄD odczytu {e}\n")
                continue
            a = a - a.mean()
            echo: dict = {}
            ile_przed = pacz.ile
            for s0 in range(0, a.size, KAWALEK_S * C.SR):
                try:
                    przyg, ton, p_sur, nad = kawalek(a[s0:s0 + KAWALEK_S * C.SR], model, echo, stale)
                except Exception as e:            # jeden zły kawałek nie zatrzymuje całości
                    log.write(f"{kat.name}\t{s0 // C.SR}s\tBŁĄD {type(e).__name__}: {e}\n")
                    continue
                for i, (slowa, u) in enumerate(nad):
                    poprz = nad[i - 1][0][-1][2] if i else 0.0
                    nast = nad[i + 1][0][0][1] if i + 1 < len(nad) else p_sur.size * V.DT
                    poprz, nast = min(poprz, slowa[0][1]), max(nast, slowa[-1][2])
                    w = probka(przyg, p_sur, slowa, u, poprz, nast)
                    t_s = s0 / C.SR + slowa[0][1]
                    if isinstance(w, str):
                        kl = w.split(" +")[0].split(" -")[0]
                        powody[kl] = powody.get(kl, 0) + 1
                        log.write(f"{kat.name}\t{t_s:7.1f}\t{w}\t{' '.join(s[0] for s in slowa)}\n")
                        continue
                    powody["ok"] = powody.get("ok", 0) + 1
                    log.write(f"{kat.name}\t{t_s:7.1f}\tok\t{w['tekst']}\t{w['znane']}\t{w['jakosc']:+.3f}\n")
                    od_s = s0 / C.SR + w["od"]
                    pacz.dodaj(w["audio"], w["klucz"], w["znaki"], w["tekst"], "odczyt", "wyrownanie",
                               u=w["u"], wpm=round(1.2 / w["u"], 2), ton=ton, snr_db=None,
                               zrodlo=f"zgloszenia/{kat.name}/{plik.name} {od_s // 60:02.0f}:{od_s % 60:04.1f}",
                               czas_utc=None, zgloszenie=kat.name, zglaszajacy=znak,
                               radio=meta.get("radio"), nadane=meta.get("nadane") or "",
                               znane=w["znane"], wszystkie_znane=w["wszystkie_znane"],
                               jakosc=w["jakosc"], w_ocenie=False)
            log.flush()
            print(f"{kat.name}: +{pacz.ile - ile_przed} próbek ({time.time() - t0:.0f} s)", flush=True)
        ile = pacz.ile
    pods = [f"{cel}: {ile} próbek z {len(zgl)} zgłoszeń, {time.time() - t0:.0f} s"] + \
        [f"  {v:6d}  {k_}" for k_, v in sorted(powody.items(), key=lambda x: -x[1])]
    (cel / "WYNIK.txt").write_text("\n".join(pods) + "\n", encoding="utf-8")
    print("\n".join(pods))


if __name__ == "__main__":
    main()
