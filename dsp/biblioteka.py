"""BIBLIOTEKA PRÓBEK — jeden format dla syntetyków i nagrań prawdziwych (10.12).

Ustalenie z operatorem 10.12: odczyt to sieć zboczy + Viterbi (nie sieć liter),
więc wspólną prawdą próbki jest PRZEBIEG KLUCZA — z niego uczy się sieć zboczy
(dźwięk -> klucz co 5 ms) i z niego bierze się statystyka długości dla Viterbiego
(kropka, kreska, przerwy w jednostkach stacji). Na dysku leży dźwięk i klucz
w sekundach, NIE tensory sieci: front-end zmieniał się już kilka razy (tor tonu,
retune, ramki weryfikatora) i biblioteka tensorów szłaby za każdym razem do
kosza. Tensor liczy się z próbki w locie (tensory_sieci), tak samo dla obu
rodzajów.

Układ:
    <korzeń>/syntetyczne/<paczka>/   generator (tools/biblioteka.py syntetyczne)
    <korzeń>/rzeczywiste/<paczka>/   nagrania z dopasowaną treścią
Paczka:
    dzwiek.npy    int16, wszystkie próbki paczki jedna za drugą, 8 kHz mono
    probki.jsonl  wiersz na próbkę (pola niżej)
    OPIS.txt      skąd paczka, czym zrobiona, kiedy

Pola próbki: id, od, n (próbki w dzwiek.npy), sr; klucz [[wciśnięcie, puszczenie]]
i znaki [[znak, od, do]] w sekundach od początku próbki; tekst; u (jednostka, s),
wpm, ton, snr_db; zrodlo, czas_utc; pewnosc — skąd wiadomo, że treść jest
prawdziwa: "generator", "log" (log zawodów), "ciag" (ciąg numerów / stała
formuła stacji), "reka" (przejrzane ręcznie); klucz_z — skąd CZASY klucza
(generator / wyrownanie / reka); format — numer formatu; kanal — parametry
generatora. Opis dla ludzi: docs/BIBLIOTEKA.md.
Próbka ma dowolną długość (jedno nadanie, kilka sekund); okna sieci tnie
tensory_sieci.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from dsp import config as C, zbocza as Z

SR = C.SR
# "odczyt" (10.12): treść z odczytu dekodera, nieprzesłuchana — do statystyki
# rytmu, gdy słowa potwierdza słownik (pole "znane"); nie jako prawda o treści
PEWNOSC = ("generator", "log", "ciag", "reka", "odczyt")
# Skąd czasy klucza — osobno od pewności TREŚCI: w nagraniu treść może być pewna
# (log), a czasy tylko dopasowane Viterbim do tej treści. Do statystyki długości
# liczy się to inaczej niż klucz z generatora.
KLUCZ_Z = ("generator", "wyrownanie", "reka")
# Numer formatu w każdym wierszu (opis: docs/BIBLIOTEKA.md). Zmiana znaczenia pola =
# nowy numer i czytanie obu; brak pola = 1 (paczki z 10.12, sprzed numeru).
FORMAT = 1
_SKALA = 32767.0


@dataclass
class Probka:
    id: str
    audio: np.ndarray                  # float32, 8 kHz
    klucz: list                        # [[wciśnięcie_s, puszczenie_s], ...]
    znaki: list                        # [[znak, od_s, do_s], ...]
    tekst: str
    pewnosc: str
    opis: dict = field(default_factory=dict)

    @property
    def u(self) -> float:
        return float(self.opis.get("u") or 1.2 / float(self.opis.get("wpm") or 20))


# --------------------------------------------------------------------------
# Zapis i odczyt
# --------------------------------------------------------------------------
class Paczka:
    """Zapis jednej paczki: with Paczka(katalog, opis) as p: p.dodaj(...)."""

    def __init__(self, katalog: Path, opis: str):
        self.k = Path(katalog)
        self.k.mkdir(parents=True, exist_ok=True)
        if (self.k / "probki.jsonl").exists():
            raise FileExistsError(f"{self.k}: paczka już jest — nowa nazwa albo usuń starą")
        self._audio: list[np.ndarray] = []
        self._od = 0
        self._ind = open(self.k / "probki.jsonl", "w", encoding="utf-8", newline="\n")
        (self.k / "OPIS.txt").write_text(f"{datetime.now():%Y-%m-%d %H:%M}\n{opis}\n",
                                        encoding="utf-8", newline="\n")
        self.ile = 0

    def dodaj(self, audio: np.ndarray, klucz, znaki, tekst: str, pewnosc: str,
              klucz_z: str, **opis) -> None:
        if pewnosc not in PEWNOSC:
            raise ValueError(f"pewnosc {pewnosc!r} spoza {PEWNOSC}")
        if klucz_z not in KLUCZ_Z:
            raise ValueError(f"klucz_z {klucz_z!r} spoza {KLUCZ_Z}")
        a = np.asarray(audio, np.float32)
        szczyt = float(np.max(np.abs(a))) if a.size else 0.0
        if szczyt > 1.0:                   # int16 obcina; skala w opisie, żeby nic nie zginęło
            opis["skala"] = szczyt
            a = a / szczyt
        self._audio.append(np.round(a * _SKALA).astype(np.int16))
        w = {"format": FORMAT, "id": f"{self.k.name}/{self.ile:06d}", "od": self._od,
             "n": int(a.size), "sr": SR, "klucz_z": klucz_z,
             "klucz": [[round(float(x), 4), round(float(y), 4)] for x, y in klucz],
             "znaki": [[z, round(float(x), 4), round(float(y), 4)] for z, x, y in znaki],
             "tekst": tekst, "pewnosc": pewnosc, **opis}
        self._ind.write(json.dumps(w, ensure_ascii=False, default=_json) + "\n")
        self._od += a.size
        self.ile += 1

    def zamknij(self) -> None:
        self._ind.close()
        np.save(self.k / "dzwiek.npy", np.concatenate(self._audio) if self._audio
                else np.zeros(0, np.int16))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.zamknij()


def _json(x):
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def czytaj(katalog: Path):
    """Próbki z paczki (albo ze wszystkich paczek pod katalogiem), po kolei."""
    katalog = Path(katalog)
    paczki = [katalog] if (katalog / "probki.jsonl").exists() else \
        sorted(p.parent for p in katalog.rglob("probki.jsonl"))
    for k in paczki:
        d = np.load(k / "dzwiek.npy", mmap_mode="r")
        for linia in open(k / "probki.jsonl", encoding="utf-8"):
            w = json.loads(linia)
            if w.get("format", 1) > FORMAT:
                raise ValueError(f"{k}: format {w['format']} nowszy niż ten kod ({FORMAT})")
            a = d[w["od"]:w["od"] + w["n"]].astype(np.float32) / _SKALA * float(w.get("skala", 1.0))
            yield Probka(w.pop("id"), a, w.pop("klucz"), w.pop("znaki"), w.pop("tekst"),
                         w.pop("pewnosc"), w)


# --------------------------------------------------------------------------
# Widoki: tensor sieci zboczy i długości dla Viterbiego
# --------------------------------------------------------------------------
def klucz_probek(p: Probka) -> np.ndarray:
    """Klucz 0/1 w każdej próbce dźwięku. Generator daje klucz miękki (zbocze
    5 ms); tu wciśnięcie = przejście przez 0,5 — średnia w ramce 5 ms różni się
    tylko na samym zboczu."""
    k = np.zeros(p.audio.size, np.float32)
    for a, b in p.klucz:
        k[max(0, int(round(a * SR))):max(0, int(round(b * SR)))] = 1.0
    return k


def tensory_sieci(p: Probka, krok: int = Z.RAMKI_ZBOCZA // 2):
    """Próbka -> okna sieci zboczy_5: [(obraz [512, N_MELS], drobny [512, P],
    klucz [512])]. Okna co `krok` ramek; krótsza próbka — jedno okno wycięte
    (dopełnione) jak w treningu (zbocza.wytnij)."""
    obraz, drobny = Z.obraz_zboczy(p.audio), Z.obraz_drobny(p.audio)
    kl = Z.klucz_ramek(klucz_probek(p), obraz.shape[0])
    n = Z.RAMKI_ZBOCZA
    if obraz.shape[0] <= n:
        o, s0 = Z.wytnij(obraz, n)
        d, _ = Z.wytnij(drobny, n)
        k, _ = Z.wytnij(kl[:, None], n)
        return [(o, d, k[:, 0])]
    wyn = []
    for s in range(0, obraz.shape[0] - n + 1, krok):
        wyn.append((obraz[s:s + n], drobny[s:s + n], kl[s:s + n]))
    return wyn


def dlugosci(p: Probka) -> dict[str, list[float]]:
    """Długości w jednostkach próbki (p.u): kropka, kreska, przerwa_el (w znaku),
    przerwa_lit (między znakami słowa), przerwa_sl (między słowami). znaki[k] to
    k-ty znak tekstu bez spacji; spacja w tekście po nim = przerwa słów. Wciśnięcia
    przypisane do znaków po czasie; znak, którego liczba wciśnięć nie zgadza się
    z kodem, jest pomijany (błąd dopasowania, nie statystyka)."""
    u = p.u
    wyn = {"kropka": [], "kreska": [], "przerwa_el": [], "przerwa_lit": [], "przerwa_sl": []}
    po_spacji = [i + 1 < len(p.tekst) and p.tekst[i + 1] == " "
                 for i, c in enumerate(p.tekst) if c != " "]
    kl = sorted(p.klucz)
    poprz = None                      # (koniec ostatniego wciśnięcia, czy potem spacja)
    for k, (z, a, b) in enumerate(p.znaki):
        kod = C.MORSE_DICT.get(z, "")
        nasze = [x for x in kl if a - 0.002 <= x[0] and x[1] <= b + 0.002]
        if not kod or len(nasze) != len(kod):
            poprz = None
            continue
        if poprz is not None:
            wyn["przerwa_sl" if poprz[1] else "przerwa_lit"].append((nasze[0][0] - poprz[0]) / u)
        for i, (sym, (x, y)) in enumerate(zip(kod, nasze)):
            wyn["kropka" if sym == "." else "kreska"].append((y - x) / u)
            if i:
                wyn["przerwa_el"].append((x - nasze[i - 1][1]) / u)
        poprz = (nasze[-1][1], k < len(po_spacji) and po_spacji[k])
    return wyn
