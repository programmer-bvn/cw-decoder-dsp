"""LOG ZAWODÓW kontra NAGRANIE — Cabrillo + stenogram (tools/stenogram) (10.12).

Dla SN0HQ (stacja SN2B, WAE DX CW 08–09.08.2026, 48 h nagrań): każde QSO
z logu dostaje miejsce w nagraniu (plik, minuta:sekunda) i ocenę, czy w eterze
było to, co wpisano. Dekoder nie musi czytać idealnie — log mówi, CZEGO szukać:
  1. kotwica: numer wysłany przez stację (unikalny) w stenogramie blisko czasu
     z logu; z kotwic — przesunięcie zegara nagrania względem logu (mediana);
  2. przy kotwicy: znak korespondenta (podobieństwo — dekoder przekłamuje
     i rwie znaki, „OM3Y C Y”) i numer odebrany; skrócone cyfry (T=0, N=9, A=1,
     O=0) zamieniane;
  3. wymiany „5NN numer” z nagrania, których nie ma w logu.

    python -m tools.log_zawodow LOG.cbr STENOGRAM_KATALOG --wyjscie KATALOG
        [--nagrania KATALOG_MP3]

Wynik: <wyjscie>/porownanie.csv (wiersz na QSO, Excel), <wyjscie>/RAPORT.txt
(podsumowanie, rozbieżności), <wyjscie>/poza_logiem.csv.
Pierwsza wersja przed otrzymaniem logu — sprawdzona na logu sztucznym; na
prawdziwym pliku mogą wyjść szczegóły formatu (programy różnie piszą Cabrillo).
"""

from __future__ import annotations

import argparse
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

SKROCONE = str.maketrans({"T": "0", "O": "0", "N": "9", "A": "1"})
ZNAK = re.compile(r"^(?=.*\d)(?=.*[A-Z])[A-Z0-9/]{3,12}$")
WIERSZ = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+(.*)$")
OKNO_ZEGARA_S = 600          # pierwsze szukanie kotwicy: +/-10 min od czasu z logu
OKNO_S = 90                  # po wyznaczeniu przesunięcia
ZNAK_PRZED_S, ZNAK_PO_S = 30, 20
PODOBNY = 0.6
RAPORT = re.compile(r"^5(?:N{1,3}|99?)$")   # 5NN, 599, urwane 5N/59 — raport, nie numer (numer 599 przepada)


# --------------------------------------------------------------------------
# Cabrillo
# --------------------------------------------------------------------------
@dataclass
class QSO:
    nr_wiersza: int
    czas: datetime
    freq: str
    tryb: str
    moj: str
    rst_w: str
    nr_w: str
    znak: str
    rst_o: str
    nr_o: str
    reszta: list = field(default_factory=list)


def czytaj_cabrillo(p: Path) -> tuple[dict, list[QSO], list[str]]:
    """-> (nagłówek {POLE: wartość}, QSO, wiersze QTC bez zmian).
    Wiersz QSO: freq tryb data czas mój_znak RST nr znak RST nr [nadajnik]
    — WAE i większość zawodów z RST + numerem; inną wymianę widać w `reszta`."""
    nagl, qso, qtc = {}, [], []
    for i, linia in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if ":" not in linia:
            continue
        klucz, _, w = linia.partition(":")
        klucz, w = klucz.strip().upper(), w.split()
        if klucz == "QSO" and len(w) >= 10:
            czas = datetime.strptime(w[2] + w[3].zfill(4), "%Y-%m-%d%H%M").replace(tzinfo=timezone.utc)
            qso.append(QSO(i, czas, w[0], w[1], w[4].upper(), w[5], w[6], w[7].upper(), w[8], w[9], w[10:]))
        elif klucz == "QTC":
            qtc.append(linia.strip())
        elif klucz not in ("X-QSO",):
            nagl[klucz] = (nagl.get(klucz, "") + " " + " ".join(w)).strip()
    return nagl, qso, qtc


# --------------------------------------------------------------------------
# Stenogram
# --------------------------------------------------------------------------
@dataclass
class Wiersz:
    czas: datetime
    slowa: list[str]


def czytaj_stenogram(k: Path) -> list[Wiersz]:
    pliki = [k] if k.is_file() else sorted(k.glob("record_*_UTC.txt")) or [k / "STENOGRAM.txt"]
    wyn = []
    for p in pliki:
        for linia in p.read_text(encoding="utf-8").splitlines():
            m = WIERSZ.match(linia)
            if m:
                wyn.append(Wiersz(datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc),
                                  m[2].split()))
    wyn.sort(key=lambda w: w.czas)
    return wyn


def liczba(s: str) -> int | None:
    """Numer z odczytu: cyfry, także skrócone (50T = 500). Musi mieć choć jedną
    prawdziwą cyfrę — inaczej „TTT” albo „ANT” byłyby liczbami (po odcięciu
    sklejonego raportu „5NNTT2” = 2 wolno)."""
    if RAPORT.match(s):                        # sam raport; numer 599 stacja nadałaby i tak po „5NN”
        return None
    po_raporcie = False
    for r in ("5NN", "599"):                   # raport sklejony z numerem: „5NN1179”
        if s.startswith(r) and len(s) > len(r):
            s, po_raporcie = s[len(r):], True
            break
    if not po_raporcie and not any(c.isdigit() for c in s):
        return None
    t = s.translate(SKROCONE)
    return int(t) if t.isdigit() else None


def numery(slowa: list[str]) -> set[int]:
    """Numery w wierszu odczytu, także rozbite i sklejone przez dekoder
    (SN2B 10.12: „K2LNS 5NN 7 42”, „HNN210”): słowo, 2–3 sąsiednie razem
    i ciąg cyfr na końcu słowa."""
    wyn = set()
    for i in range(len(slowa)):
        for j in range(i + 1, min(i + 3, len(slowa)) + 1):
            n = liczba("".join(slowa[i:j]))
            if n is not None:
                wyn.add(n)
        m = re.search(r"\d+$", slowa[i])
        if m and m.start() > 0:
            wyn.add(int(m.group()))
    return wyn


def podobienstwo(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return 1.0 - d[len(b)] / max(len(a), len(b))


# --------------------------------------------------------------------------
# Dopasowanie
# --------------------------------------------------------------------------
def _w_oknie(st: list[Wiersz], od: datetime, do: datetime) -> list[Wiersz]:
    return [w for w in st if od <= w.czas <= do]


def _kotwica(st, q: QSO, srodek: datetime, okno: float) -> Wiersz | None:
    """Wiersz stenogramu z numerem wysłanym (po „5NN” albo sam), najbliższy środka."""
    nr = int(q.nr_w) if q.nr_w.isdigit() else None
    if nr is None:
        return None
    kand = [w for w in _w_oknie(st, srodek - timedelta(seconds=okno), srodek + timedelta(seconds=okno))
            if nr in numery(w.slowa)]
    return min(kand, key=lambda w: abs((w.czas - srodek).total_seconds()), default=None)


def _znak(st, q: QSO, t: datetime) -> tuple[str, float]:
    """Najbardziej podobny znak (także sklejony z 2–3 sąsiednich słów) przy kotwicy."""
    naj, ps = "", 0.0
    for w in _w_oknie(st, t - timedelta(seconds=ZNAK_PRZED_S), t + timedelta(seconds=ZNAK_PO_S)):
        s = w.slowa
        for i in range(len(s)):
            for j in range(i + 1, min(i + 3, len(s)) + 1):
                kand = "".join(s[i:j])
                if len(kand) > len(q.znak) + 3:
                    break
                p = podobienstwo(q.znak, kand)
                if p > ps:
                    naj, ps = kand, p
    return naj, ps


def _odebrany(st, q: QSO, t: datetime) -> str:
    nr_o = int(q.nr_o) if q.nr_o.isdigit() else None
    nr_w = int(q.nr_w) if q.nr_w.isdigit() else None
    inne = []
    for w in _w_oknie(st, t - timedelta(seconds=ZNAK_PRZED_S), t + timedelta(seconds=ZNAK_PO_S)):
        for s in w.slowa:
            n = liczba(s)
            if n is None or n == nr_w or RAPORT.match(s):
                continue
            if n == nr_o:
                return "zgodny"
            inne.append(s)
    return f"inny: {inne[0]}" if inne else "nie słychać"


def porownaj(qso: list[QSO], st: list[Wiersz]):
    # 1. przesunięcie zegara: kotwice w szerokim oknie
    roznice = []
    for q in qso:
        sr = q.czas + timedelta(seconds=30)               # czas w logu to pełna minuta
        k = _kotwica(st, q, sr, OKNO_ZEGARA_S)
        if k:
            roznice.append((k.czas - sr).total_seconds())
    przes = statistics.median(roznice) if roznice else 0.0
    # 2. każde QSO w wąskim oknie po korekcie
    wyn = []
    for q in qso:
        sr = q.czas + timedelta(seconds=30 + przes)
        k = _kotwica(st, q, sr, OKNO_S)
        if k is None:
            wyn.append((q, None, "", 0.0, "", "numeru wysłanego nie odczytano"))
            continue
        z, pz = _znak(st, q, k.czas)
        o = _odebrany(st, q, k.czas)
        if pz == 1.0:
            stan = "zgodne" if o == "zgodny" else f"znak zgodny, numer {o}"
        elif pz >= PODOBNY:
            stan = f"znak podobny ({z})" + ("" if o == "zgodny" else f", numer {o}")
        else:
            # 10.12 na logu SN2B: prawie zawsze stacja dała samo „5NN 565” bez znaku albo
            # korespondent był za słaby — to nie „inny znak”, tylko nieodczytany
            stan = f"znaku nie odczytano (najbliżej: {z or '-'})" + ("" if o == "zgodny" else f", numer {o}")
        wyn.append((q, k, z, pz, o, stan))
    return przes, roznice, wyn


def pasmo(freq: str) -> str:
    try:
        f = int(float(freq))
    except ValueError:
        return "?"
    for od, do, nazwa in ((1800, 2000, "160 m"), (3500, 4000, "80 m"), (7000, 7300, "40 m"),
                          (14000, 14350, "20 m"), (21000, 21450, "15 m"), (28000, 29700, "10 m")):
        if od <= f <= do:
            return nazwa
    return freq


def pasmo_nagrania(wyn) -> None:
    """SN0HQ 10.12: nagranie to jeden odbiornik za stanowiskiem na jednym paśmie,
    log ma też QSO z innych pasm (PY5IQ 14012 w minucie, gdy nagranie słyszy 7016).
    Brak kotwicy na innym paśmie niż sąsiednie dopasowane QSO (+/-10 min) to nie
    „brak w nagraniu”, tylko QSO spoza tego nagrania."""
    trafione = [(q.czas, pasmo(q.freq)) for q, k, *_ in wyn if k is not None]
    for i, (q, k, z, pz, o, stan) in enumerate(wyn):
        if k is not None:
            continue
        blisko = [p for t, p in trafione if abs((t - q.czas).total_seconds()) <= 600]
        if blisko:
            nagr = max(set(blisko), key=blisko.count)
            if nagr != pasmo(q.freq):
                wyn[i] = (q, k, z, pz, o, f"inne pasmo ({pasmo(q.freq)}; nagranie: {nagr})")


def poza_logiem(qso: list[QSO], st: list[Wiersz]) -> list[tuple[Wiersz, int]]:
    """„5NN numer” w nagraniu, gdy numeru nie ma wśród wysłanych w logu
    (ani sąsiednich +/-0: numer wysłany jest unikalny)."""
    wyslane = {int(q.nr_w) for q in qso if q.nr_w.isdigit()}
    wyn, widziane = [], set()
    for w in st:
        s = w.slowa
        for i in range(len(s) - 1):
            if s[i] == "5NN":
                n = liczba(s[i + 1])
                if n is not None and n not in wyslane and n not in widziane and 0 < n < 10000:
                    widziane.add(n)
                    wyn.append((w, n))
    return wyn


def plik_i_miejsce(t: datetime) -> str:
    return f"record_{t:%Y%m%d_%H}00_UTC.mp3 {t:%M:%S}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("stenogram", type=Path)
    ap.add_argument("--wyjscie", type=Path, required=True)
    a = ap.parse_args()
    nagl, qso, qtc = czytaj_cabrillo(a.log)
    st = czytaj_stenogram(a.stenogram)
    przes, roz, wyn = porownaj(qso, st)
    pasmo_nagrania(wyn)
    poza = poza_logiem(qso, st)
    a.wyjscie.mkdir(parents=True, exist_ok=True)
    # CSV ze średnikiem i BOM: polski Excel otwiera dwuklikiem, w kolumnach i z ogonkami
    import csv
    with open(a.wyjscie / "porownanie.csv", "w", encoding="utf-8-sig", newline="") as f:
        c = csv.writer(f, delimiter=";")
        c.writerow(["wiersz logu", "czas logu (UTC)", "pasmo", "znak", "wysłany", "odebrany",
                    "w nagraniu (UTC)", "plik", "minuta:sekunda w pliku", "znak z odczytu",
                    "podobieństwo", "stan", "odczyt przy kotwicy"])
        for q, k, z, pz, o, stan in wyn:
            c.writerow([q.nr_wiersza, f"{q.czas:%Y-%m-%d %H:%M}", pasmo(q.freq), q.znak,
                        f"{q.rst_w} {q.nr_w}", f"{q.rst_o} {q.nr_o}"]
                       + ([f"{k.czas:%H:%M:%S}", *plik_i_miejsce(k.czas).split(), z,
                           f"{pz:.2f}".replace(".", ","), stan, " ".join(k.slowa)]
                          if k else ["", "", "", "", "", stan, ""]))
    with open(a.wyjscie / "poza_logiem.csv", "w", encoding="utf-8-sig", newline="") as f:
        c = csv.writer(f, delimiter=";")
        c.writerow(["czas (UTC)", "plik", "minuta:sekunda w pliku", "numer", "odczyt"])
        for w, n in poza:
            c.writerow([f"{w.czas:%Y-%m-%d %H:%M:%S}", *plik_i_miejsce(w.czas).split(), n, " ".join(w.slowa)])
    from collections import Counter
    ile = Counter(s.split(" (")[0].split(",")[0].split(":")[0].split("?")[0] for *_, s in wyn)
    raport = [
        f"LOG: {a.log.name}  ({nagl.get('CALLSIGN', '?')}, {nagl.get('CONTEST', '?')}): {len(qso)} QSO, {len(qtc)} wierszy QTC",
        f"STENOGRAM: {len(st)} wierszy, {st[0].czas:%Y-%m-%d %H:%M} – {st[-1].czas:%Y-%m-%d %H:%M} UTC" if st else "STENOGRAM: pusty",
        f"zegar nagrania względem logu: {przes:+.0f} s (mediana z {len(roz)} kotwic"
        + (f", rozrzut IQR {statistics.quantiles(roz, n=4)[2] - statistics.quantiles(roz, n=4)[0]:.0f} s)" if len(roz) >= 4 else ")"),
        "",
        "QSO z logu:",
    ] + [f"  {n:6d}  {s}" for s, n in ile.most_common()] + [
        "",
        f"wymiany „5NN numer” w nagraniu bez numeru w logu: {len(poza)} (poza_logiem.csv — także przekłamane numery)",
        "",
        "Szczegóły: porownanie.csv (Excel: dwuklik).",
    ]
    (a.wyjscie / "RAPORT.txt").write_text("\n".join(raport) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(raport))


if __name__ == "__main__":
    main()
