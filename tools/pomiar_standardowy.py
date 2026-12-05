"""POMIAR STANDARDOWY sieci zboczy — liczby z tabel w HISTORIA (od krok 3c, 02.12).

Do 04.12 żył w scratchpadzie sesji (ocena_modelu.py + okres_*.py); przeniesiony,
żeby noc mogła go puścić sama (noc 04/05.12, tor tonu). Liczy jak program:
odczyt.przygotuj -> sieć -> bramka taktu (analiza.bramka_taktu) -> Viterbi.

  t  zbiór testowy (out/p_cache/cw.npz: 106 plików, ton z opisu jak
     tester_viterbi): znane słowa z pola `nadane:` — całe pliki (cepstrum,
     grzebień) i okna 20 s (z kandydatką okresu, jak gamma_zbior);
  n  negatywy spoza treningu (bank W:\\nagrania_cw\\negatywy, bez TRENING.txt,
     pokój co 5. plik): znaki/min w oknach 20 s — z bramką i BEZ niej;
  r  zgłoszenia SQ2MMX: znane słowa (≥ 2 znaki) w oknach 20 s.

    python -m tools.pomiar_standardowy MODEL TAG [tnr]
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

from dsp import viterbi as V, slownik as SL, frontend, zbocza as Z  # noqa: E402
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


def znaki_cale(p: np.ndarray, kand: list[float]):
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


def czytaj_okna(p: np.ndarray) -> list:
    """Okna 20 s jak w programie: cepstrum, grzebień i kandydatka okresu."""
    wsz, us = [], []
    for s in range(0, p.size, OKNO):
        q = p[s:s + OKNO]
        r = _najlepszy(q, [V.jednostka_cepstrum(q)[0], odczyt.jednostka_grzebienia(q)], odczyt.jednostka_okresu(q))
        if r is None:
            continue
        us.append(r[0])
        wsz += [(z, a + s * V.DT, b + s * V.DT) for z, a, b in _znaki(r[1])] + [(" ", 0, 0)]
    return SL.koloruj(wsz, float(np.median(us)) if us else 0.06, {})


def main() -> None:
    model_p, tag = sys.argv[1], sys.argv[2]
    co = sys.argv[3] if len(sys.argv) > 3 else "tnr"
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

    print(f"MODEL {model_p}  ({tag})", flush=True)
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
            if kand:
                zn, u = znaki_cale(p, kand)
                jest = Counter(x for x, _ in SL.koloruj(zn, u))
                cale += sum(min(n, jest[t]) for t, n in chce.items())
            else:       # bramka odrzuciła cały plik: P zerowe, jednostki brak, 0 słów
                odrzucone += 1
            jest2 = Counter(x for x, _ in czytaj_okna(p))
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
                s += sum(len(x) for x, _ in czytaj_okna(A.bramka_taktu(p)))
                s0 += sum(len(x) for x, _ in czytaj_okna(p))
            print(f"negatywy {kat.name:16s} {mi:5.1f} min: {s / mi:.2f} zn/min (bez bramki {s0 / mi:.1f})", flush=True)
    if "r" in co:
        suma = 0
        for f in sorted(glob.glob("zgloszenia/*_SQ2MMX/nagranie.flac")):
            r = czytaj_okna(A.bramka_taktu(surowe(Path(f), "zgl_" + Path(f).parent.name)))
            zn = sum(1 for x, k in r if k and len(x) >= 2)
            suma += zn
            print(f"  {Path(f).parent.name}: znane {zn}  | {' '.join(x for x, _ in r)[:160]}", flush=True)
        print(f"zgłoszenia SQ2MMX: znane słowa razem {suma}", flush=True)


if __name__ == "__main__":
    main()
