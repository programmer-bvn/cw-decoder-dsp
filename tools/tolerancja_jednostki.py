"""TOLERANCJA JEDNOSTKI (20.12): ile słów zostaje, gdy u = u_wyroczni * f.

Okna 20 s składa program (PS.czytaj_okna) bez zmian; przy każdym wyborze
jednostki dodatkowo liczymy wynik słów na siatce u (krok 4 %), obie tabele,
max. Odniesienie okna: środek plateau maksimum. Suma po oknach dla przesunięć.
Uwaga: okno liczone wobec prawdy CAŁEGO pliku, więc sumy są zawyżone
(1530 przy u wyroczni); liczy się kształt krzywej, nie poziom.

    python -m tools.tolerancja_jednostki
"""
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
KROK = 1.0406
SIATKA = 0.06 * KROK ** np.arange(-45, 46)   # ok. 10-380 ms
PRZES = np.arange(-14, 15)                   # f = 0,57 ... 1,74
P_KAT = REPO / "out" / "pomiar" / "p_z5_stary"


def _wynik(tok, chce):
    jest = Counter(tok)
    return sum(min(n, jest[t]) for t, n in chce.items())


def _plik(arg):
    kl, txt = arg
    import os
    os.chdir(REPO)
    from dsp import viterbi as V, slownik as SL
    from tools import nagrania, pomiar_standardowy as PS
    from tools.gui import analiza as A
    chce = Counter(nagrania.oczekiwane(Path(txt)))
    p = A.bramka_taktu(np.load(P_KAT / f"{kl}.npy"))
    oryg = PS._najlepszy
    krzywa = np.zeros(PRZES.size); n_ok = 0

    def podgl(q, kand, ko):
        nonlocal krzywa, n_ok
        w = np.zeros(SIATKA.size)
        for i, u in enumerate(SIATKA):
            for tab in (PS.ORYG, PS.CIEZ):
                V.ODCINKI[:] = tab
                _, odc, _ = V.dekoduj(q, u, z_wynikiem=True)
                w[i] = max(w[i], _wynik([x for x, _ in SL.koloruj(PS._znaki(odc), u)], chce))
        V.ODCINKI[:] = PS.ORYG
        if w.max() > 0:
            i0 = int(np.median(np.flatnonzero(w == w.max())))
            if 14 <= i0 < SIATKA.size - 14:
                krzywa += w[i0 + PRZES]; n_ok += 1
        return oryg(q, kand, ko)
    PS._najlepszy = podgl
    PS.czytaj_okna(p)
    PS._najlepszy = oryg
    return kl, krzywa, n_ok


def main():
    import glob, os
    os.chdir(REPO)
    pliki = {Path(f).parent.name + "__" + Path(f).stem: Path(f).with_suffix(".txt")
             for w in ("probki/*.wav", "probki/*/*.wav") for f in glob.glob(w)}
    klucze = [k[:-4] for k in np.load("out/p_cache/cw.npz").files]
    suma = np.zeros(PRZES.size); n = 0
    with Pool(10) as pool:
        for kl, k, ok in pool.imap_unordered(_plik, [(k, str(pliki[k])) for k in klucze]):
            suma += k; n += ok
    s0 = suma[PRZES == 0][0]
    print(f"okna z odniesieniem: {n}, słowa przy u_wyroczni: {s0:.0f}")
    for j, s in zip(PRZES, suma):
        print(f"f={KROK ** j:5.3f}  słowa {s:6.0f}  {100 * s / s0:5.1f} %")


if __name__ == "__main__":
    main()
