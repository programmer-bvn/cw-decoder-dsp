"""Macierz prymitywów QRM (20.12, kolejka pkt 14, pomysł operatora).

Jak tools/test_qrm (nagrania kluczownika IC-7300 bez anteny, szum z banku,
S/N docelowej 10 dB), ale systematycznie: konfiguracja L / P / LP (sąsiad
po obu stronach) / LP bez naszej x df 10-150 Hz x poziom sąsiada -10..+12 dB.
Każdy przypadek ma swoją „tylko naszą" (ta sama stacja, szum, odcinek) —
wynik to procent słów względem niej. Bez naszej: znaki/min (halucynacje).
Wynik 12 nagrań: HISTORIA 21.12. Łańcuch jak program: przygotuj(ton_cw = ton docelowej) -> sieć zbocza_5 ->
bramka -> okna 20 s.

    python -m tools.macierz_qrm
"""
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
DF = (10.0, 20.0, 30.0, 50.0, 80.0, 150.0)
POZ = (-10.0, 0.0, 6.0, 12.0)
KONF = ("L", "P", "LP", "LP-")
SEEDY = tuple(range(1, 13))
DLUG_S = 40


def _przypadek(arg):
    seed, df_lista = arg
    import os
    os.chdir(REPO)
    from dsp import config as C, frontend, sn, zbocza as Z
    from dsp.siec_numpy import SiecNumpy
    from tools import nagrania, odczyt, pomiar_standardowy as PS
    from tools.gui import analiza as A
    from tools.test_tonu import amplituda, pasmo, przesun, szumy, ton_nagrania
    m = SiecNumpy(REPO / "runs/zbocza_5/siec.npz")
    rng = np.random.default_rng(seed)
    pl = sorted(Path("probki/kluczownik").glob("*_14[01][0-9].wav"))
    i = int(rng.integers(len(pl)))
    inne = [j for j in range(len(pl)) if j != i]
    j1, j2 = rng.choice(inne, 2, replace=False)
    st = frontend.load_audio(pl[i]).astype(np.float64)[:DLUG_S * C.SR]
    chce = Counter(nagrania.oczekiwane(pl[i].with_suffix(".txt")))
    bank = [b for b in szumy() if (pasmo(b)[1] - pasmo(b)[0]) > 400]
    sz = bank[int(rng.integers(len(bank)))]
    lo, hi = pasmo(sz)
    f_cel = 0.5 * (lo + hi)
    st = przesun(st, f_cel - ton_nagrania(st))
    while sz.size < st.size:
        sz = np.concatenate([sz, sz[::-1]])
    sz = sz[:st.size] / (np.std(sz[:st.size]) + 1e-12) * 0.05
    amp = sn.amp_dla_sn(10.0, sz, f_cel) / max(amplituda(st, f_cel), 1e-9)
    a_cel = amp * amplituda(st, f_cel)
    sasiad = []
    for j in (j1, j2):
        s = frontend.load_audio(pl[j]).astype(np.float64)
        s = np.resize(s, st.size)
        sasiad.append((s, ton_nagrania(s)))

    def dekoduj(x):
        x = np.clip(x, -1, 1).astype(np.float32)
        a, _ = odczyt.przygotuj(x, ton_cw=f_cel)
        p = A.bramka_taktu(Z.przebieg_sieci(a, m).astype(np.float32))
        return PS.czytaj_okna(p)

    def slowa(r):
        jest = Counter(w for w, _ in r)
        return sum(min(c, jest[t]) for t, c in chce.items())
    baza = slowa(dekoduj(sz + amp * st)) if DF[0] in df_lista else 0
    wyn = {}
    for df in df_lista:
        for poz in POZ:
            obce = {}
            for strona, (s, f0) in zip((-1, 1), sasiad):
                f2 = f_cel + strona * df
                s2 = przesun(s, f2 - f0)
                obce[strona] = s2 * a_cel * 10 ** (poz / 20) / max(amplituda(s2, f2), 1e-9)
            for k in KONF:
                x = sz.copy()
                if k != "LP-":
                    x = x + amp * st
                if "L" in k:
                    x = x + obce[-1]
                if "P" in k:
                    x = x + obce[1]
                r = dekoduj(x)
                wyn[(k, df, poz)] = slowa(r) if k != "LP-" else sum(len(w) for w, _ in r)
    return seed, baza, wyn


def main():
    suma = Counter(); baza = 0
    with Pool(10) as pool:
        for seed, b, wyn in pool.imap_unordered(_przypadek, [(s, (d,)) for s in SEEDY for d in DF]):
            baza += b
            for k, v in wyn.items():
                suma[k] += v
    print(f"\ntylko nasza razem: {baza} słów (= 100 %)")
    for k in KONF:
        print(f"\n{k}: " + ("procent słów naszej" if k != "LP-" else "znaki/min bez naszej (halucynacje)"))
        print("   df\\poz " + "".join(f"{p:+6.0f} dB" for p in POZ))
        for df in DF:
            w = [suma[(k, df, p)] for p in POZ]
            if k == "LP-":
                print(f"  {df:5.0f} Hz " + "".join(f"{v / (len(SEEDY) * DLUG_S / 60):9.1f}" for v in w))
            else:
                print(f"  {df:5.0f} Hz " + "".join(f"{100 * v / max(baza, 1):8.0f}%" for v in w))


if __name__ == "__main__":
    main()
