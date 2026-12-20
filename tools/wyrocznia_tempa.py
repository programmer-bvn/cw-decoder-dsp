"""WYROCZNIA TEMPA (20.12) — górna granica zysku z lepszego śledzenia jednostki.

Zbiór testowy pomiaru standardowego, P z pamięci out/pomiar/p_<tag> (bez
liczenia sieci). Okna składa TA SAMA funkcja co program
(pomiar_standardowy.czytaj_okna); podmieniony jest tylko wybór jednostki
w oknie (PS._najlepszy): kandydaci programu + siatka 25-150 ms, obie tabele;
wygrywa najwięcej słów prawdy w oknie, remis — wynik Viterbiego. Wyrocznia
zna prawdę: żaden estymator tempa (CLL, sieć na cepstrum, pochodna jednostki)
jej nie przebije. Pierwsza próba składała okna po swojemu i nawet z idealnym
u dawała mniej niż program (1270 < 1293) — stąd podmiana tylko wyboru u.

    python -m tools.wyrocznia_tempa [tag P, domyślnie z5_stary]
"""
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
SIATKA = np.geomspace(0.025, 0.15, 46)
P_KAT = REPO / "out" / "pomiar" / ("p_" + (sys.argv[1] if len(sys.argv) > 1 else "z5_stary"))


def _wynik(tok, chce):
    jest = Counter(tok)
    return sum(min(n, jest[t]) for t, n in chce.items())


def _plik(arg):
    kl, txt, okno_s = arg
    from dsp import viterbi as V, slownik as SL
    from tools import nagrania, pomiar_standardowy as PS
    from tools.gui import analiza as A
    chce = Counter(nagrania.oczekiwane(Path(txt)))
    p = A.bramka_taktu(np.load(P_KAT / f"{kl}.npy"))
    PS.OKNO = int(okno_s / V.DT)
    oryg = PS._najlepszy

    def wyr(q, kand, ko):
        naj = None
        kand_all = [(k, PS.ORYG) for k in kand if np.isfinite(k) and k > 0] + \
                   ([(ko, PS.CIEZ)] if np.isfinite(ko) else []) + \
                   [(u, t) for u in SIATKA for t in (PS.ORYG, PS.CIEZ)]
        for k, tab in kand_all:
            V.ODCINKI[:] = tab
            _, odc, w = V.dekoduj(q, k, z_wynikiem=True)
            tok = [x for x, _ in SL.koloruj(PS._znaki(odc), k)]
            ocena = (_wynik(tok, chce), w)
            if naj is None or ocena > naj[0]:
                naj = (ocena, (k, odc, w))
        V.ODCINKI[:] = PS.ORYG
        return naj[1] if naj else None
    prog = _wynik([x for x, _ in PS.czytaj_okna(p)], chce)
    PS._najlepszy = wyr
    w = _wynik([x for x, _ in PS.czytaj_okna(p)], chce)
    PS._najlepszy = oryg
    return kl, okno_s, prog, w


def main():
    import glob, os
    os.chdir(REPO)
    pliki = {Path(f).parent.name + "__" + Path(f).stem: Path(f).with_suffix(".txt")
             for w in ("probki/*.wav", "probki/*/*.wav") for f in glob.glob(w)}
    klucze = [k[:-4] for k in np.load("out/p_cache/cw.npz").files]
    zad = [(k, str(pliki[k]), o) for o in (20.0, 8.0) for k in klucze]
    suma = Counter()
    with Pool(10) as pool:
        for kl, o, pr, w in pool.imap_unordered(_plik, zad):
            suma[(o, "prog")] += pr; suma[(o, "wyr")] += w
            if w - pr >= 2:
                print(f"  {o:.0f} s {kl[:60]:60s} program {pr} -> wyrocznia {w}", flush=True)
    for o in (20.0, 8.0):
        print(f"okna {o:.0f} s: program {suma[(o, 'prog')]}, wyrocznia {suma[(o, 'wyr')]}", flush=True)


if __name__ == "__main__":
    main()
