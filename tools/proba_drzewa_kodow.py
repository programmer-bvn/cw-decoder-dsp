"""Próba (20.12): częstość liter jako rozkład a priori w Viterbim.

Stany znają pozycję w drzewie kodu (prefiks). Ostatni element litery to
wspólny stan KE1/KE3 (kropka/kreska kończąca); przy wejściu do niego z
przerwy PZ(prefiks) wiadomo, jaka to litera — tam dochodzi lam*log(P*K).
Przerwy liter/słów mają więc tylko 2 poprzedników na pasmo, jak dotąd.
Skutek uboczny: powstają tylko kody z tabeli (bez '*').
Częstości: prawda zbioru testowego BEZ bieżącego pliku (leave-one-out),
dla negatywów i zgłoszeń — cały zbiór testowy.

Wynik (HISTORIA 20.12): LAM 0 -- zgłoszenia SQ2MMX +5 %, zbiór testowy
-10 słów w oknach; LAM > 0 szkodzi (5NN -> SENN, więcej halucynacji).

    python -m tools.proba_drzewa_kodow LAM [tnr|k]
"""
import sys, time, glob
from collections import Counter
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import os
os.chdir(REPO)
from dsp import viterbi as V          # noqa: E402
from tools import nagrania           # noqa: E402

# procesy potomne (Windows: spawn) wczytują moduł jeszcze raz z sys.argv pomiaru
try:
    LAM = float(sys.argv[1])
    CO = sys.argv[2] if len(sys.argv) > 2 else "tnr"
except (IndexError, ValueError):
    LAM, CO = 0.0, "tnr"
KODY = {k: v for k, v in V._ODWROTNY.items() if k}
PREF = sorted({k[:i] for k in KODY for i in range(1, len(k))})   # prefiksy z dalszym ciągiem


def _txt_testu():
    pliki = {Path(f).parent.name + "__" + Path(f).stem: Path(f).with_suffix(".txt")
             for w in ("probki/*.wav", "probki/*/*.wav") for f in glob.glob(w)}
    kl = [k[:-4] for k in np.load("out/p_cache/cw.npz").files]
    return {str(pliki[k].resolve()): Counter(c for w in nagrania.oczekiwane(pliki[k]) for c in w) for k in kl}


ZLICZ = _txt_testu()
CALE = sum(ZLICZ.values(), Counter())
LP = {}


def ustaw_prior(bez=None):
    c = CALE - ZLICZ[bez] if bez in ZLICZ else CALE
    zn = list(KODY.values())
    n = np.array([c.get(z, 0) + 1.0 for z in zn])
    p = n / n.sum()
    LP.clear()
    LP.update({z: float(np.log(pi * len(zn))) for z, pi in zip(zn, p)})


ustaw_prior()
_oryg_ocz = nagrania.oczekiwane


def _ocz(f):
    ustaw_prior(str(Path(f).resolve()))
    return _oryg_ocz(f)


nagrania.oczekiwane = _ocz


def _siec(pasma):
    """-> nazwy, rodzaj [(znak, wzór-z-tabeli, pasmo)], poprzednicy {s: [(q, kara)]}"""
    nazwy, opis, poprz = [], [], {}

    def dodaj(n, wz, b, znak):
        nazwy.append(n); opis.append((znak, wz, b)); poprz[n] = []
    for b in pasma:
        for pf in PREF:
            dodaj(f"K{'1' if pf[-1] == '.' else '3'}{b}|{pf}", "K1" if pf[-1] == "." else "K3", b, True)
            dodaj(f"PZ{b}|{pf}", "PZ", b, False)
        dodaj(f"K1{b}|E", "K1", b, True); dodaj(f"K3{b}|E", "K3", b, True)
        dodaj(f"PL{b}", "PL", b, False)
        # okno 20 s urywa się w przerwie po pełnej literze (ślepy zaułek, tylko na końcu);
        # bez tego „5” na brzegu okna -> „EH” (pierwsza wersja, 20.12)
        dodaj(f"PZ{b}|KONIEC", "PZ", b, False)
    dodaj("PS", "PS", "", False); dodaj("CI", "CI", "", False)
    zm = -V.KARA_ZMIANY_PL
    for b in pasma:
        granica = [("PS", 0.0), ("CI", 0.0), (f"PL{b}", 0.0)] + \
                  ([(f"PL{c}", zm) for c in pasma if c != b] if V.ZMIANA_NA_PL else [])
        for pf in PREF:
            k = f"K{'1' if pf[-1] == '.' else '3'}{b}|{pf}"
            poprz[k] = list(granica) if len(pf) == 1 else [(f"PZ{b}|{pf[:-1]}", 0.0)]
            poprz[f"PZ{b}|{pf}"] = [(k, 0.0)]
        for e, ke in ((".", f"K1{b}|E"), ("-", f"K3{b}|E")):
            if e in KODY:
                poprz[ke] += [(q, kr + LAM * LP[KODY[e]]) for q, kr in granica]
            for pf in PREF:
                if pf + e in KODY:
                    poprz[ke].append((f"PZ{b}|{pf}", LAM * LP[KODY[pf + e]]))
        poprz[f"PL{b}"] = [(f"K1{b}|E", 0.0), (f"K3{b}|E", 0.0)]
        poprz[f"PZ{b}|KONIEC"] = [(f"K1{b}|E", 0.0), (f"K3{b}|E", 0.0)]
        poprz["PS"] += [(f"K1{b}|E", 0.0), (f"K3{b}|E", 0.0)]
        poprz["CI"] += [(f"K1{b}|E", 0.0), (f"K3{b}|E", 0.0)]
    poprz["CI"].append(("CI", 0.0))
    return nazwy, opis, poprz


_SIEC = {}


from numba import njit


@njit(cache=False)   # cache numby wczytuje moduł jeszcze raz (pod nazwą tools.*)
def _naprzod(cm, cg, znak, d, kara, granice, poprz, pkara, start):
    """Kopia V._naprzod: skad_s int16 (stanów > 127), poprzednicy po kolumnach poprz."""
    T = cm.size - 1
    S = znak.size
    Q = poprz.shape[1]
    delta = np.full((T + 1, S), -np.inf)
    skad_d = np.zeros((T + 1, S), np.int32)
    skad_s = np.full((T + 1, S), -1, np.int16)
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
                for q in range(Q):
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


def dekoduj(p, u, z_wynikiem=False, odcinki=None):
    p = np.clip(np.asarray(p, np.float64), V.EPS, 1 - V.EPS)
    T = p.size
    cm = np.r_[0.0, np.cumsum(np.log(p))] * V.WAGA_EMISJI
    cg = np.r_[0.0, np.cumsum(np.log(1 - p))] * V.WAGA_EMISJI
    uf = u / V.DT
    df = V.delta_stacji(p, u) / V.DT if V.DELTA else 0.0
    tab = {n: (wz, sg, mn, mx) for n, z, wz, sg, mn, mx in (odcinki or V.ODCINKI)}
    pasma = ("", "s") if (V.SZYBKIE is not None and V.SZYBKIE * uf >= 2.0) else ("",)
    klucz = (pasma, LAM, tuple(sorted(LP.items())))
    if klucz not in _SIEC:
        nazwy, opis, poprzednicy = _siec(pasma)
        S = len(nazwy); idx = {n: i for i, n in enumerate(nazwy)}
        mx_p = max(len(v) for v in poprzednicy.values())
        poprz = np.full((S, mx_p), -1, np.int64); pk = np.zeros((S, mx_p))
        for s, n in enumerate(nazwy):
            for j, (q, kr) in enumerate(poprzednicy[n]):
                poprz[s, j] = idx[q]; pk[s, j] = kr
        start = np.zeros(S); start[[i for i, n in enumerate(nazwy) if n[0] == "K"]] = -2.0
        _SIEC.clear(); _SIEC[klucz] = (nazwy, opis, poprz, pk, start)
    nazwy, opis, poprz, pk, start = _SIEC[klucz]
    par = []
    for znak, wzn, b in opis:
        wz, sig, mn, mx = tab[wzn]
        ju = uf * (V.SZYBKIE if b == "s" else 1.0)
        dd = df if znak else -df
        cel = max(1.0, wz * ju + dd)
        d = np.arange(max(1, int(round(mn * ju + dd))), max(2, int(round(mx * ju + dd))) + 1)
        kara = -V.KARA_DLUGOSCI * (np.log(d / cel)) ** 2 / (2 * sig ** 2)
        if b == "s" and znak:
            kara = kara - V.KARA_SZYBKICH
        par.append((znak, d, kara))
    granice = np.r_[0, np.cumsum([d.size for _, d, _ in par])].astype(np.int64)
    delta, skad_d, skad_s = _naprzod(
        cm, cg, np.array([z for z, _, _ in par]), np.concatenate([d for _, d, _ in par]).astype(np.int64),
        np.concatenate([k for _, _, k in par]), granice, poprz, pk, start)
    s = int(np.argmax(delta[T])); t = T
    odc = []
    while t > 0 and s >= 0:
        d = int(skad_d[t, s]); odc.append((nazwy[s][:2], t - d, t))
        s_prev = int(skad_s[t, s]); t -= d; s = s_prev
    odc.reverse()
    tekst, kod = [], ""
    for nazwa, a, b in odc:
        if nazwa in ("K1", "K3"):
            kod += "." if nazwa == "K1" else "-"
        elif nazwa in ("PL", "PS", "CI"):
            if kod:
                tekst.append(V._ODWROTNY.get(kod, V.NIEZNANY)); kod = ""
            if nazwa in ("PS", "CI") and tekst and tekst[-1] != " ":
                tekst.append(" ")
    if kod:
        tekst.append(V._ODWROTNY.get(kod, V.NIEZNANY))
    if z_wynikiem:
        return "".join(tekst).strip(), odc, float(np.max(delta[T])) / max(1, T)
    return "".join(tekst).strip(), odc


V.dekoduj = dekoduj
if __name__ == "__main__":
    t0 = time.time()
    print(f"LAM {LAM}  prefiksów {len(PREF)}  kodów {len(KODY)}", flush=True)
    print("log(P*K):", " ".join(f"{z}{LP[z]:+.1f}" for z in sorted(LP, key=LP.get, reverse=True)), flush=True)
    if CO == "k":
        from dsp import frontend, zbocza as Z
        from dsp.siec_numpy import SiecNumpy
        from tools import odczyt, pomiar_standardowy as PS
        from tools.gui import analiza as A
        from tools.radio import civ
        m = SiecNumpy(REPO / "runs/zbocza_5/siec.npz")
        for f in sorted(glob.glob("probki/ic7300_usb_*_20261219_*.wav") + glob.glob("probki/ic7300_usb_*_20261220_*.wav")):
            f = Path(f)
            ustaw_prior()
            chce = Counter(_oryg_ocz(f.with_suffix(".txt")))
            a, _ = odczyt.przygotuj(frontend.load_audio(f), ton_cw=civ.ton_z_opisu(f.with_suffix(".txt")))
            p = A.bramka_taktu(Z.przebieg_sieci(a, m).astype(np.float32))
            r = PS.czytaj_okna(p)
            jest = Counter(x for x, _ in r)
            txt = " ".join(x for x, _ in r)
            print(f"{f.stem[18:40]:24s} {sum(min(k, jest[t]) for t, k in chce.items())}/{sum(chce.values())}"
                  f"  5NN {txt.split().count('5NN')}  TU {txt.split().count('TU')} | {txt[:120]}", flush=True)
    else:
        sys.argv = ["pomiar", "runs/zbocza_5/siec.npz", "z5_stary", CO]
        from tools import pomiar_standardowy as PS
        PS.main()
    print(f"czas {time.time() - t0:.0f} s", flush=True)
