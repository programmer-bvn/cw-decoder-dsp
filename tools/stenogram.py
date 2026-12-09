"""STENOGRAM — długie nagrania (zawody) -> plik „czas UTC  treść” (09.12).

Pierwsze użycie: nagrania SN0HQ z zawodów 08–09.08.2026 (stacja SN2B, 48 plików
godzinnych MP3 8 kHz). Odczyt jak w programie: przygotowanie, sieć zboczy
(numpy), bramka taktu, okna 20 s z kandydatkami jednostki, słownik z echem.
Czas pliku z nazwy (`..._YYYYMMDD_HHMM_UTC...`); bez niego czas od początku pliku.

    python -m tools.stenogram KATALOG_LUB_PLIKI... --wyjscie KATALOG [--znak SN2B] [--czesc 1/4]

--czesc k/n: co n-ty plik od k-tego — kilka procesów naraz bez wchodzenia sobie
w drogę (godzina nagrania SN0HQ: 6 min liczenia na jednym procesie).

Każdy plik -> <wyjscie>/<nazwa>.txt; gotowe pliki są pomijane (noc można
przerwać i puścić jeszcze raz). Całość sklejona w <wyjscie>/STENOGRAM.txt.
Postęp i czasy w <wyjscie>/postep.log.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dsp import viterbi as V, slownik as SL, frontend, zbocza as Z  # noqa: E402
from tools import odczyt, pomiar_standardowy as PS  # noqa: E402
from tools.gui import analiza as A  # noqa: E402

MODEL = REPO / "runs" / "zbocza_5" / "siec.npz"
KAWALEK_S = 600        # przygotowanie (szukanie tonu) co 10 min: ton stacji zmienia się między godzinami (602/581/651 Hz)
NOWA_LINIA_S = 2.0     # przerwa w nadawaniu dłuższa niż tyle -> nowy wiersz stenogramu
CZAS = re.compile(r"(\d{8})_(\d{4})_UTC")


def poczatek(p: Path) -> datetime | None:
    m = CZAS.search(p.name)
    if not m:
        return None
    return datetime.strptime(m[1] + m[2], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)


def znaki_kawalka(a: np.ndarray, model) -> list:
    """Dźwięk 8 kHz -> [(znak, od_s, do_s)] w oknach 20 s jak czytaj_okna; z jednostkami."""
    a, _ = odczyt.przygotuj(a)
    p = A.bramka_taktu(Z.przebieg_sieci(a, model).astype(np.float32))
    wsz, us = [], []
    for s in range(0, p.size, PS.OKNO):
        q = p[s:s + PS.OKNO]
        kand, ko = [V.jednostka_cepstrum(q)[0], odczyt.jednostka_grzebienia(q)], odczyt.jednostka_okresu(q)
        r = PS._najlepszy(q, kand, ko)
        if r is None:
            continue
        us.append(r[0])
        wsz += [(z, a0 + s * V.DT, b0 + s * V.DT) for z, a0, b0 in PS._znaki(r[1])] + [(" ", 0, 0)]
    return wsz, us


def slowa_z_czasem(wsz: list, u: float, echo: dict, stale: frozenset) -> list[tuple[float, float, str]]:
    """Znaki -> [(od, do, słowo)] ze spacjami ze słownika (koloruj)."""
    litery = [(a0, b0) for z, a0, b0 in wsz if z != " "]
    wyn, i = [], 0
    for w, _ in SL.koloruj(wsz, u, echo, stale):
        n = len(w)
        wyn.append((litery[i][0], litery[i + n - 1][1], w))
        i += n
    return wyn


def plik(p: Path, model, stale: frozenset) -> list[tuple[float, str]]:
    a = frontend.load_audio(p)
    a = a - a.mean()                          # SN0HQ: stała składowa ~0,03
    n = KAWALEK_S * 8000
    wiersze, echo = [], {}
    for k0 in range(0, a.size, n):
        wsz, us = znaki_kawalka(a[k0:k0 + n], model)
        if not us:
            continue
        t0 = k0 / 8000
        cur, od, do = [], None, None
        for a0, b0, w in slowa_z_czasem(wsz, float(np.median(us)), echo, stale):
            if cur and a0 - do > NOWA_LINIA_S:
                wiersze.append((t0 + od, " ".join(cur)))
                cur = []
            if not cur:
                od = a0
            cur.append(w)
            do = b0
        if cur:
            wiersze.append((t0 + od, " ".join(cur)))
    return wiersze


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wejscie", type=Path, nargs="+")
    ap.add_argument("--wyjscie", type=Path, required=True)
    ap.add_argument("--znak", default="", help="znak stacji nagrywającej (echo słownika)")
    ap.add_argument("--czesc", default="1/1", help="k/n: tylko co n-ty plik od k-tego")
    arg = ap.parse_args()
    k, n = (int(x) for x in arg.czesc.split("/"))
    pliki = []
    for w in arg.wejscie:
        pliki += sorted(x for x in w.iterdir() if x.suffix.lower() in (".mp3", ".wav", ".flac")) if w.is_dir() else [w]
    pliki = pliki[k - 1::n]
    arg.wyjscie.mkdir(parents=True, exist_ok=True)
    log = open(arg.wyjscie / "postep.log", "a", encoding="utf-8")

    def pisz(s: str) -> None:
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    from dsp.siec_numpy import SiecNumpy
    model = SiecNumpy(MODEL)
    stale = frozenset({arg.znak.upper()}) if arg.znak else frozenset()
    pisz(f"{datetime.now():%Y-%m-%d %H:%M} start {arg.czesc}: {len(pliki)} plików, model {MODEL.relative_to(REPO)}")
    for p in pliki:
        cel = arg.wyjscie / (p.stem + ".txt")
        if cel.exists():
            continue
        t = time.time()
        try:
            wiersze = plik(p, model, stale)
        except Exception as e:                # jeden zły plik nie zatrzymuje nocy
            pisz(f"{p.name}: BŁĄD {type(e).__name__}: {e}")
            continue
        t0 = poczatek(p)
        tmp = cel.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for s, txt in wiersze:
                kiedy = (t0 + timedelta(seconds=s)).strftime("%Y-%m-%d %H:%M:%S") if t0 else f"{s:9.1f}"
                f.write(f"{kiedy}  {txt}\n")
        tmp.replace(cel)
        pisz(f"{p.name}: {len(wiersze)} wierszy, {time.time() - t:.0f} s")
    with open(arg.wyjscie / "STENOGRAM.txt", "w", encoding="utf-8", newline="\n") as f:
        for c in sorted(arg.wyjscie.glob("*.txt")):
            if c.name != "STENOGRAM.txt":
                f.write(c.read_text(encoding="utf-8"))
    pisz(f"{datetime.now():%Y-%m-%d %H:%M} koniec {arg.czesc}, STENOGRAM.txt")


if __name__ == "__main__":
    main()
