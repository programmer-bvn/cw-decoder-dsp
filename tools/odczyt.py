"""ODCZYT: plik audio -> tekst, całą drogą dwuetapową (19.10).

    python -m tools.odczyt nagranie.wav
    python -m tools.odczyt nagranie.wav --odcinki      # też podział na odcinki
    python -m tools.odczyt nagranie.wav --ton-cw 600   # ton CW radia (środek filtra)
    python -m tools.odczyt nagranie.wav --civ          # ton CW odczytany z IC-7300 teraz
Bez opcji ton CW brany z pola „ton CW:" opisu nagrania (.txt), jeśli jest.

Droga (każdy krok zmierzony, HISTORIA 17-19.10):
  1. tune.track_tone (ton kluczowany); odtrzaskiwanie (dsp/trzaski, 22.12);
     retune na 750 Hz
  2. sieć zboczy (runs/zbocza_5, 21.10: mel + obraz drobny wokół 750 Hz):
     P(klucz wciśnięty) co 5 ms
  3. jednostka: cepstrum przebiegu (u + 3u + 7u) i grzebień (mediana okien)
  4. viterbi.dekoduj_najlepiej: odcinki zgodne z gramatyką Morse'a, bez
     bramki; jednostkę wybiera wynik Viterbiego.
Na nagraniach z treścią (19.10): 821/828 słów, tabela z bramką 685.
Kasowanie obcych stacji (przeciwsygnał, 19.10-22.12) usunięte: starsza sieć
zyskiwała (QRM 75 -> 104 słowa), obecna nic (1387/1293 -> 1388/1294, HISTORIA 21.12).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dsp import config as C, frontend, grzebien, trzaski as TR, tune, viterbi as V, zbocza as Z

# zboczy_5 od 21.10 (zboczy_3: 1409/1570 słów, tłok 40 m 86 błędów / 105 znaków;
# zboczy_5: 1491/1628, tłok 20 — HISTORIA)
MODEL_ZBOCZY = Path("runs/zbocza_5/best.keras")


def przygotuj(a: np.ndarray, ton_cw: float | None = None, trzaski: bool = True) -> tuple[np.ndarray, float]:
    from tools import wav2net
    t, f = tune.track_tone(a, ton_cw=ton_cw)
    ton = float(np.nanmedian(f)) if np.isfinite(f).any() else float("nan")
    if trzaski:
        # Tor tonu zostaje z dźwięku surowego, jak na żywo. Szukany drugi raz po
        # odtrzaskaniu 5 s z 900 zmieniał się w tłoku przez 23 % czasu całego
        # pliku: zgłoszenie SQ2MMX 01.12 131 -> 119 słów (22.12).
        a, _ = TR.odtrzaskaj(a, ton)
    a = tune.retune(a, t, f)
    g = wav2net.auto_gain_db(a)
    return np.clip(a * 10 ** (g / 20), -1, 1).astype(np.float32), ton


def jednostka_grzebienia(pz: np.ndarray) -> float:
    """Mediana jednostki grzebienia z okien 8 s (P z histerezą)."""
    n8, k4 = int(8 / V.DT), int(4 / V.DT)
    us = []
    for s in range(0, max(1, pz.size - n8 + 1), k4):
        oo = Z.odcinki_z_przebiegu(pz[s:s + n8], histereza=(Z.PROG_WL, Z.PROG_WYL))
        r = grzebien.dopasuj_grzebien(oo)
        if np.isfinite(r["u_s"]) and r["pewnosc"] >= 0.85:
            us.append(r["u_s"])
    return float(np.median(us)) if us else float("nan")


# F4GOU u SQ2MMX (27.11): kropka 75 ms, przerwa w literze 40 ms. Cepstrum dało
# 76 ms (grzebień nic), przy 76 ms przerwa między literami (145 ms) ma < 2 u
# i litery się zlewały. Pół okresu kropka+przerwa = 57 ms. Bez progu kandydatka
# podwajała halucynacje (nośna IC-7300 0,71 -> 1,51 zn/min, pokój 0,94 -> 1,47):
# w oknach z szumem kropka/przerwa wychodzi 0,2-1,4, u F4GOU 1,6-1,9.
OKRES_CIEZAR = 1.5          # kropka/przerwa (dolne kwartyle) od tylu — ciężkie kluczowanie
OKRES_TONOW = 18            # tonów na 8 s co najmniej (mediana okien)


def jednostka_okresu(pz: np.ndarray) -> float:
    """Pół okresu kropka+przerwa (dolne kwartyle tonów i przerw z okien 8 s),
    tylko przy ciężkim kluczowaniu; inaczej NaN. Do Viterbiego z ODCINKI_CIEZKIE."""
    n8, k4 = int(8 / V.DT), int(4 / V.DT)
    us, ile, ciezar = [], [], []
    for s in range(0, max(1, pz.size - n8 + 1), k4):
        oo = Z.odcinki_z_przebiegu(pz[s:s + n8], histereza=(Z.PROG_WL, Z.PROG_WYL))[1:-1]
        t = [d for z, d in oo if z]
        g = [d for z, d in oo if not z]
        if len(t) < 8 or len(g) < 8:
            continue
        kt, kg = np.percentile(t, 25), np.percentile(g, 25)
        us.append(0.5 * (kt + kg)); ile.append(len(t)); ciezar.append(kt / kg)
    if not us or np.median(ciezar) < OKRES_CIEZAR or np.median(ile) < OKRES_TONOW:
        return float("nan")
    return float(np.median(us))


def przebieg_elementow(a: np.ndarray, model, iteracji: int = 3) -> np.ndarray:
    """P(klucz) co 5 ms z ETAPU A (dsp/elementy, sieć przegródek) zamiast sieci
    zboczy — próba 07.11: ta sama gramatyka (Viterbi), inne oczy.
    Etap A potrzebuje u (trening: u z błędem +/-10%), a u bierze się
    z przebiegu: start na siatce 25 WPM, cepstrum z P przegródek, powtórka
    na nowym u, aż się ustali (hipoteza: 2-3 obroty wystarczą — do pomiaru)."""
    from tools.porownaj_przegrodki import p_elementow, przebieg_przegrodek
    n = a.size // Z.HOP_ZBOCZA
    u = 1.2 / 25
    p = np.zeros(n, np.float32)
    for _ in range(iteracji):
        P, start = p_elementow(model, a, u, C.TONE_CENTER)
        p, _ = przebieg_przegrodek(P, start, u, n)
        u_c, _ = V.jednostka_cepstrum(p)
        if not np.isfinite(u_c) or abs(u_c - u) < 0.1 * u:
            break
        u = float(np.clip(u_c, 1.2 / 60, 1.2 / 8))
    return p


def przebieg_laczony(a: np.ndarray, mz, me, sposob: str = "kaskada") -> np.ndarray:
    """Zbocza + przegródki (dsp/elementy.polacz_*). Jednostka dla etapu A
    z przebiegu sieci zboczy — jedno przejście A zamiast obrotów
    przebieg_elementow (próba 07.11: kilka obrotów na długich nagraniach liczy
    się minutami). u = to, które wybiera dekoder (cepstrum albo grzebień):
    pierwszy pomiar 07.11 brał samo cepstrum i na zaszumione/*_sn+20 dostał
    195 ms zamiast 66 (długość kreski) — grzebień 3x za szeroki, słowa 28 -> 2."""
    from dsp import elementy as E
    from tools.porownaj_przegrodki import p_elementow, przebieg_przegrodek
    pz = Z.przebieg_sieci(a, mz)
    u_c, _ = V.jednostka_cepstrum(pz)
    _, u, _ = V.dekoduj_najlepiej(pz, [u_c, jednostka_grzebienia(pz)])
    if not np.isfinite(u):
        return pz
    P, start = p_elementow(me, a, float(np.clip(u, 1.2 / 60, 1.2 / 8)), C.TONE_CENTER)
    pe, _ = przebieg_przegrodek(P, start, u, pz.size)
    return E.polacz_iloczyn(pz, pe) if sposob == "iloczyn" else E.polacz_kaskada(pz, pe)


def odczytaj(sciezka: Path, model=None, ton_cw: float | None = None, model_elementow=None,
             laczenie: str | None = None, weryfikator: bool = False) -> dict:
    # TensorFlow tylko, gdy model trzeba wczytać z pliku — z gotową siecią
    # (dsp.siec_numpy) odczyt działa bez niego (KV260, 07.11: brak TF na ARM)
    if (model_elementow is None or laczenie) and model is None:
        from tensorflow import keras
        model = keras.models.load_model(MODEL_ZBOCZY)
    if ton_cw is None:
        from tools.radio import civ
        ton_cw = civ.ton_z_opisu(Path(sciezka).with_suffix(".txt"))
    a, ton = przygotuj(frontend.load_audio(sciezka), ton_cw=ton_cw)
    if model_elementow is not None and laczenie:
        pz = przebieg_laczony(a, model, model_elementow, laczenie)
    elif model_elementow is not None:
        pz = przebieg_elementow(a, model_elementow)
    else:
        pz = Z.przebieg_sieci(a, model)
    u_c, _ = V.jednostka_cepstrum(pz)
    u_g = jednostka_grzebienia(pz)
    tekst, u, wynik = V.dekoduj_najlepiej(pz, [u_c, u_g])
    usuniete = 0
    if weryfikator and np.isfinite(u):
        from dsp import weryfikator as WE
        usun = WE.do_usuniecia(pz, V.dekoduj(pz, u)[1], WE.pasmo(a))
        if usun:
            usuniete = len(usun)
            pz = WE.wyczysc(pz, usun)
            tekst, u, wynik = V.dekoduj_najlepiej(pz, [u_c, u_g])
    return dict(usuniete=usuniete, tekst=tekst, u=u, wpm=1.2 / u if np.isfinite(u) else float("nan"),
                ton=ton, u_cepstrum=u_c, u_grzebien=u_g, wynik=wynik, p=pz)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pliki", type=Path, nargs="+")
    ap.add_argument("--odcinki", action="store_true")
    ap.add_argument("--ton-cw", type=float, default=None, help="ton CW radia [Hz]")
    ap.add_argument("--civ", action="store_true", help="ton CW odczytany z IC-7300 (CI-V, tylko odczyt)")
    ap.add_argument("--weryfikator", action="store_true", help="słabe elementy sprawdzone fazą stacji (dsp/weryfikator)")
    a = ap.parse_args()
    from tensorflow import keras
    model = keras.models.load_model(MODEL_ZBOCZY)
    ton_cw = a.ton_cw
    if a.civ:
        from tools.radio import civ
        ton_cw = civ.stan()["ton_cw"]
        print(f"ton CW z radia: {ton_cw} Hz")
    for p in a.pliki:
        r = odczytaj(p, model, ton_cw, weryfikator=a.weryfikator)
        print(f"{p.name}: ton {r['ton']:.0f} Hz, tempo {r['wpm']:.1f} WPM "
              f"(u: cepstrum {r['u_cepstrum'] * 1000:.0f} ms, grzebień {r['u_grzebien'] * 1000:.0f} ms, "
              f"wybrane {r['u'] * 1000:.0f} ms), wynik {r['wynik']:.3f}"
              + (f", weryfikator usunął {r['usuniete']} el." if a.weryfikator else ""))
        print(f"  {r['tekst']}")
        if a.odcinki:
            _, odc = V.dekoduj(r["p"], r["u"])
            print("  " + " ".join(f"{n}:{(b - a_) * V.DT * 1000:.0f}" for n, a_, b in odc[:80]))


if __name__ == "__main__":
    main()
