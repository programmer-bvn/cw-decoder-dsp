"""BIBLIOTEKA PRÓBEK — zapis paczek i ich opis (10.12). Format: dsp/biblioteka.py.

    python -m tools.biblioteka syntetyczne KATALOG_PACZKI --ile 1000 [--seed 1] [--zakresy 5]
    python -m tools.biblioteka opis KATALOG      # paczka albo cała biblioteka

Syntetyki: całe nadanie w jednej próbce (nie ucięte do 4 s jak klip treningu),
kanał z tymi samymi zakresami co trening zboczy_5 — żeby porównanie
syntetyków z nagraniami pokazało, czego generator NIE robi.
Domyślny korzeń biblioteki: W:\\cw_probki (poza repozytorium).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dsp import biblioteka as B, config as C, morse, radio, zbocza as Z  # noqa: E402

ZAKRESY = {"5": Z.ZAKRESY_ZBOCZY_5, "zb": Z.ZAKRESY_ZBOCZY}


def tekst_losowy(rng: np.random.Generator) -> str:
    """Litery i cyfry losowo, słowa po 1-6 znaków — jak etap2, bez słownika:
    sieć zboczy nie powinna uczyć się częstości słów, tylko kształtu klucza."""
    slowa = ["".join(rng.choice(list(C.ALPHABET[1:]), int(rng.integers(1, 7))))
             for _ in range(int(rng.integers(1, 5)))]
    return " ".join(slowa)


def syntetyczne(katalog: Path, ile: int, seed: int, zakresy: str, rytm: float = 0.0) -> None:
    rng = np.random.default_rng(seed)
    zak = ZAKRESY[zakresy]
    if rytm > 0:                         # 11.12: udział próbek z rytmem przerw z pasma
        zak = {**zak, "RYTM_PASMA": rytm}
    with B.Paczka(katalog, f"syntetyczne: generator radio.receive, zakresy {zakresy}, rytm {rytm}, "
                           f"seed {seed}, {ile} próbek") as p:
        for _ in range(ile):
            tekst = tekst_losowy(rng)
            wpm = float(rng.uniform(*C.TEMPO_ZAKRES))
            u = C.dot_seconds(wpm)
            # rozjazd i waga do ~30% dłużej niż wzorzec; 1 s marginesu na początek i koniec
            n = int(np.ceil((morse.total_units(tekst) * u * 1.3 + 1.0) * C.SR))
            audio, meta = radio.receive(tekst, rng, n_samples=n, wpm=wpm, realism=True,
                                        tempo_staly=True, z_kluczem=True, zakresy=zak)
            k = meta.pop("klucz")
            on = np.flatnonzero(np.diff(np.r_[0, (k >= 0.5).astype(np.int8), 0]))
            klucz = [(a / C.SR, b / C.SR) for a, b in zip(on[::2], on[1::2])]
            bez = tekst.replace(" ", "")
            znaki = [(bez[t], a / C.SR, b / C.SR) for t, a, b in meta.pop("znaki", [])]
            kanal = {x: y for x, y in meta.items()
                     if not isinstance(y, (np.ndarray, list, tuple)) and x not in ("spans",)}
            p.dodaj(audio, klucz, znaki, tekst, "generator", "generator", u=u, wpm=meta.get("wpm", wpm),
                    ton=meta.get("tone"), snr_db=meta.get("snr_db"), zrodlo="generator",
                    czas_utc=None, kanal=kanal)
    print(f"{katalog}: {ile} próbek")


def opis(katalog: Path) -> None:
    from collections import Counter
    ile, sek, pew = 0, 0.0, Counter()
    dl = {k: [] for k in ("kropka", "kreska", "przerwa_el", "przerwa_lit", "przerwa_sl")}
    for p in B.czytaj(katalog):
        ile += 1
        sek += p.audio.size / C.SR
        pew[p.pewnosc] += 1
        for k, v in B.dlugosci(p).items():
            dl[k] += v
    print(f"{katalog}: {ile} próbek, {sek / 60:.1f} min, pewność {dict(pew)}")
    print("długości [u]       n      P5    P25    P50    P75    P95")
    for k, v in dl.items():
        if v:
            q = np.percentile(v, [5, 25, 50, 75, 95])
            print(f"  {k:12s} {len(v):7d} " + " ".join(f"{x:6.2f}" for x in q))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="co", required=True)
    s = sp.add_parser("syntetyczne")
    s.add_argument("katalog", type=Path)
    s.add_argument("--ile", type=int, default=1000)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--zakresy", default="5", choices=sorted(ZAKRESY))
    s.add_argument("--rytm", type=float, default=0.0, help="udział próbek z rytmem przerw z pasma")
    o = sp.add_parser("opis")
    o.add_argument("katalog", type=Path)
    a = ap.parse_args()
    if a.co == "syntetyczne":
        syntetyczne(a.katalog, a.ile, a.seed, a.zakresy, a.rytm)
    else:
        opis(a.katalog)


if __name__ == "__main__":
    main()
