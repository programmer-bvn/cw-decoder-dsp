"""POMIAR WERYFIKATORA NA ŻYWO (07.12, HISTORIA „Weryfikator fazowy w odbiorze na żywo”).

Odbiór na żywo (symulacja bez tempa, analiza w tym samym procesie) na
zgłoszeniach SQ2MMX: znane słowa bez weryfikatora i z nim. Sieć zboczy_5 (npz),
bramka taktu jak w aplikacji."""
import sys, glob, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = r"W:\PyCharmMiscProject\cw-decoder-dsp"
sys.path.insert(0, REPO)

def jeden(f):
    import os; os.chdir(REPO)
    from dsp.siec_numpy import SiecNumpy
    from dsp import frontend, config as C, slownik as SL
    from tools import na_zywo as NZ
    # krok co KROK_S dźwięku, niezależnie od czasu liczenia — w aplikacji krok
    # czeka tyle, ile liczył się poprzedni; przy 6 procesach naraz to losuje wynik
    def dodaj(self, x):
        x = np.asarray(x, np.float32)
        self.raw = np.concatenate([self.raw, x]); self.n += x.size; self.od_kroku += x.size
        return self._krok(koniec=False) if self.od_kroku >= self.krok * self.sr else ""
    NZ.OdczytNaZywo.dodaj = dodaj
    m = SiecNumpy(Path("runs/zbocza_5/siec.npz"))
    a = frontend.load_audio(Path(f))
    wyn = []
    for wer in (False, True):
        t = time.time()
        d = NZ.OdczytNaZywo(m, watek=False, takt=True, weryfikator=wer)
        n = int(0.1 * C.SR)
        for i in range(0, a.size, n):
            d.dodaj(a[i:i + n])
        d.koniec()
        r = SL.koloruj([(z, x, y) for z, x, y, _ in d.zatwierdzone], d.u if np.isfinite(d.u) else 0.06, {})
        wyn.append((sum(1 for x, k in r if k and len(x) >= 2), d.usuniete, time.time() - t, d.tekst()[:200]))
    return Path(f).parent.name, a.size / 8000, wyn

if __name__ == "__main__":
    pl = sorted(glob.glob(REPO + r"\zgloszenia\*_SQ2MMX\nagranie.flac"))
    if len(sys.argv) > 1: pl = [p for p in pl if any(s in p for s in sys.argv[1:])]
    s = [0, 0]; t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[0:1] and 6)) as ex:
        for nz, dl, w in ex.map(jeden, pl):
            s[0] += w[0][0]; s[1] += w[1][0]
            print(f"{nz} {dl:5.0f} s: bez {w[0][0]:4d}  z weryf. {w[1][0]:4d} (odrzuceń {w[1][1]}, {w[0][2]:.0f}/{w[1][2]:.0f} s)  razem {s[0]} / {s[1]}", flush=True)
            if len(pl) <= 3: print("   bez:", w[0][3], "\n   z  :", w[1][3])
    print(f"WYNIK na żywo: bez {s[0]}, z weryfikatorem {s[1]}  [{time.time()-t0:.0f} s]")
