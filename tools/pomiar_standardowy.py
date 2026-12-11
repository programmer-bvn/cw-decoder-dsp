"""POMIAR STANDARDOWY sieci zboczy — liczby z tabel w HISTORIA (od krok 3c, 02.12).

Do 04.12 żył w scratchpadzie sesji (ocena_modelu.py + okres_*.py); przeniesiony,
żeby noc mogła go puścić sama (noc 04/05.12, tor tonu). Liczy jak program:
odczyt.przygotuj -> sieć -> bramka taktu (analiza.bramka_taktu) -> Viterbi.

  t  zbiór testowy (out/p_cache/cw.npz: 106 plików, ton z opisu jak
     tester_viterbi): znane słowa z pola `nadane:` — całe pliki (cepstrum,
     grzebień) i okna 20 s (z kandydatką okresu, jak gamma_zbior);
  n  negatywy spoza treningu (bank W:\\nagrania_cw\\negatywy, bez TRENING.txt,
     pokój co 5. plik): znaki/min w oknach 20 s — z bramką i BEZ niej;
  r  zgłoszenia SQ2MMX: znane słowa (≥ 2 znaki) w oknach 20 s; osobno część
     do oceny (tools/podzial_zgloszen, od 11.12) i treningowa.

    python -m tools.pomiar_standardowy MODEL TAG [tnr] [--weryfikator]
--weryfikator: elementy po Viterbim sprawdzone fazą stacji (dsp/weryfikator,
06.12); potrzebuje dźwięku, więc przygotowanie liczy się jeszcze raz.
MODEL: runs/x/best.keras albo runs/zbocza_5/siec.npz. Surowe P (przed bramką)
w out/pomiar/p_<TAG>/ — drugi przebieg z tym samym TAG liczy tylko Viterbiego.
TAG musi się zmienić, gdy zmienia się front-end (inny tor tonu, inny retune).
"""

from __future__ import annotations

import glob
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from dsp import viterbi as V, slownik as SL, frontend, zbocza as Z, weryfikator as WE  # noqa: E402
from dsp.grzebien import _ODWROTNY, NIEZNANY  # noqa: E402
from tools import nagrania, odczyt  # noqa: E402
from tools.gui import analiza as A  # noqa: E402
from tools.halucynacje import BANK as BANK_WIN  # noqa: E402

BANK = Path("/mnt/w/nagrania_cw/negatywy") if os.name != "nt" else BANK_WIN
ORYG = list(V.ODCINKI)
# Kandydatka okresu (ciężkie kluczowanie, 27.11): dłuższa kreska K3
CIEZ = [(n, z, w, (0.30 if n == "K3" else s), a, (7.0 if n == "K3" else b)) for n, z, w, s, a, b in ORYG]
OKNO = int(20 / V.DT)


def _znaki(odc) -> list:
    zn, kod, a0, b0 = [], "", None, None
    for n, a, b in odc:
        if n in ("K1", "K3"):
            if not kod:
                a0 = a * V.DT
            kod += "." if n == "K1" else "-"
            b0 = b * V.DT
        else:
            if n in ("PL", "PS", "CI") and kod:
                zn.append((_ODWROTNY.get(kod, NIEZNANY), a0, b0)); kod = ""
            if n in ("PS", "CI"):
                zn.append((" ", a * V.DT, b * V.DT))
    if kod:
        zn.append((_ODWROTNY.get(kod, NIEZNANY), a0, b0))
    return zn


def znaki_cale(p: np.ndarray, kand: list[float], ub: np.ndarray | None = None):
    _, u, _ = V.dekoduj_najlepiej(p, kand)
    _, odc = V.dekoduj(p, u)
    if ub is not None:
        usun = WE.do_usuniecia(p, odc, ub)
        if usun:
            p = WE.wyczysc(p, usun)
            _, u, _ = V.dekoduj_najlepiej(p, kand)
            _, odc = V.dekoduj(p, u)
    return _znaki(odc), u


def _najlepszy(p, kand, ko):
    naj = None
    for k, tab in [(k, ORYG) for k in kand if np.isfinite(k) and k > 0] + ([(ko, CIEZ)] if np.isfinite(ko) else []):
        V.ODCINKI[:] = tab
        _, odc, w = V.dekoduj(p, k, z_wynikiem=True)
        if naj is None or w > naj[2]:
            naj = (k, odc, w)
    V.ODCINKI[:] = ORYG
    return naj


def czytaj_okna(p: np.ndarray, ub: np.ndarray | None = None) -> list:
    """Okna 20 s jak w programie: cepstrum, grzebień i kandydatka okresu.
    ub — pasmo podstawowe nagrania: włącza weryfikator elementów."""
    wsz, us = [], []
    for s in range(0, p.size, OKNO):
        q = p[s:s + OKNO]
        kand, ko = [V.jednostka_cepstrum(q)[0], odczyt.jednostka_grzebienia(q)], odczyt.jednostka_okresu(q)
        r = _najlepszy(q, kand, ko)
        if r is None:
            continue
        if ub is not None:
            usun = WE.do_usuniecia(q, r[1], ub, s)
            if usun:
                r = _najlepszy(WE.wyczysc(q, usun), kand, ko) or r
        us.append(r[0])
        wsz += [(z, a + s * V.DT, b + s * V.DT) for z, a, b in _znaki(r[1])] + [(" ", 0, 0)]
    return SL.koloruj(wsz, float(np.median(us)) if us else 0.06, {})


def main() -> None:
    arg = [x for x in sys.argv[1:] if x != "--weryfikator"]
    wer = "--weryfikator" in sys.argv
    model_p, tag = arg[0], arg[1]
    co = arg[2] if len(arg) > 2 else "tnr"
    if model_p.endswith(".npz"):
        from dsp.siec_numpy import SiecNumpy
        model = SiecNumpy(Path(model_p))
    else:
        from tensorflow import keras
        model = keras.models.load_model(model_p)
    K = REPO / "out" / "pomiar" / f"p_{tag}"
    K.mkdir(parents=True, exist_ok=True)

    def surowe(f: Path, klucz: str, z_tonem: bool = False) -> np.ndarray:
        c = K / (klucz.replace("/", "__") + ".npy")
        if c.exists():
            return np.load(c)
        ton = None
        if z_tonem:     # bez tonu z opisu tor w plikach QRM łapie obcą stację (HISTORIA krok 3c)
            from tools.radio import civ
            ton = civ.ton_z_opisu(f.with_suffix(".txt"))
        a, _ = odczyt.przygotuj(frontend.load_audio(f), ton_cw=ton)
        p = Z.przebieg_sieci(a, model).astype(np.float32)
        np.save(c, p)
        return p

    def pasmo(f: Path, z_tonem: bool = False):
        if not wer:
            return None
        ton = None
        if z_tonem:
            from tools.radio import civ
            ton = civ.ton_z_opisu(f.with_suffix(".txt"))
        return WE.pasmo(odczyt.przygotuj(frontend.load_audio(f), ton_cw=ton)[0])

    print(f"MODEL {model_p}  ({tag}){'  + weryfikator' if wer else ''}", flush=True)
    if "t" in co:
        pliki = {Path(f).parent.name + "__" + Path(f).stem: Path(f)
                 for w in ("probki/*.wav", "probki/*/*.wav") for f in glob.glob(w)}
        cale = okna = odrzucone = 0
        klucze = np.load("out/p_cache/cw.npz").files
        for k in klucze:
            kl = k[:-4]
            chce = Counter(nagrania.oczekiwane(pliki[kl].with_suffix(".txt")))
            p = A.bramka_taktu(surowe(pliki[kl], kl, z_tonem=True))
            kand = [u for u in (V.jednostka_cepstrum(p)[0], odczyt.jednostka_grzebienia(p)) if np.isfinite(u)]
            ub = pasmo(pliki[kl], z_tonem=True)
            if kand:
                zn, u = znaki_cale(p, kand, ub)
                jest = Counter(x for x, _ in SL.koloruj(zn, u))
                cale += sum(min(n, jest[t]) for t, n in chce.items())
            else:       # bramka odrzuciła cały plik: P zerowe, jednostki brak, 0 słów
                odrzucone += 1
            jest2 = Counter(x for x, _ in czytaj_okna(p, ub))
            okna += sum(min(n, jest2[t]) for t, n in chce.items())
        print(f"zbiór testowy ({len(klucze)} plików): całe pliki {cale}, okna 20 s {okna}; "
              f"plików bez taktu {odrzucone}", flush=True)
    if "n" in co:
        tr = set((BANK / "TRENING.txt").read_text(encoding="utf-8").split())
        for kat in sorted(x for x in BANK.iterdir() if x.is_dir()):
            pl = [x for x in sorted(kat.glob("*.wav")) if f"{kat.name}/{x.name}" not in tr]
            pl = pl[::5 if kat.name == "pokoj_mikrofon" else 1]
            if not pl:
                continue
            s = s0 = 0
            mi = 0.0
            for f in pl:
                p = surowe(f, f"neg_{kat.name}__{f.stem}")
                mi += p.size * V.DT / 60
                s += sum(len(x) for x, _ in czytaj_okna(A.bramka_taktu(p), pasmo(f)))
                s0 += sum(len(x) for x, _ in czytaj_okna(p))
            print(f"negatywy {kat.name:16s} {mi:5.1f} min: {s / mi:.2f} zn/min (bez bramki {s0 / mi:.1f})", flush=True)
    if "r" in co:
        from tools.podzial_zgloszen import do_oceny
        suma = {True: 0, False: 0}
        for f in sorted(glob.glob("zgloszenia/*_SQ2MMX/nagranie.flac")):
            r = czytaj_okna(A.bramka_taktu(surowe(Path(f), "zgl_" + Path(f).parent.name)), pasmo(Path(f)))
            zn = sum(1 for x, k in r if k and len(x) >= 2)
            oc = do_oceny(Path(f).parent.name)
            suma[oc] += zn
            print(f"  {Path(f).parent.name}{' [ocena]' if oc else ''}: znane {zn}  | {' '.join(x for x, _ in r)[:160]}", flush=True)
        # 11.12: osobno ocena (tools/podzial_zgloszen) — tylko ta liczba jest niezależna
        # od strojenia; „razem” zostaje dla porównania z liczbami sprzed podziału
        print(f"zgłoszenia SQ2MMX: znane słowa razem {suma[True] + suma[False]} "
              f"(ocena {suma[True]}, trening {suma[False]})", flush=True)


if __name__ == "__main__":
    main()
