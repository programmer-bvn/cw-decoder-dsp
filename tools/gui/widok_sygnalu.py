"""WIDOK SYGNAŁU — wodospady i P(klucz) na jednej osi czasu (08.11).

POMYSŁ OPERATORA (08.11): trzy osobne wodospady to „partyzantka". Jeden
komponent: pasy jeden nad drugim (wejście, po obróbce, oczami sieci,
P(klucz)), wspólny czas, lupa w czasie (ile kropek i kresek mieści się na
ekranie), a na wierzchu analiza: białe cienkie linie — zęby grzebienia
tam, gdzie się zakotwiczył; żółte pionowe przez wszystkie pasy — zbocza
sygnału po regeneracji (z nut); u dołu skala w milisekundach. Dla
użytkownika bajer, dla nas ocena na oko, czy detektory trafiają w zbocza —
operator weryfikuje działanie pomiarem, nie czytaniem kodu.

Obsługa myszą:
    kółko            lupa (oś czasu krótsza / dłuższa)
    lewy, ciągnij    przesuwanie w czasie (zatrzymuje „na żywo")
    prawy, ciągnij   pomiar odcinka: Δt w ms (np. długość kropki)
    dwuklik          z powrotem „na żywo" (prawy brzeg = najnowsze dane)

KURSORY (operator 08.11, „jak na oscyloskopie"). Każdy pas ma swoją grupę:
dwa pionowe kursory czasu A i B (Δt), na każdym dwie kropki do przesuwania
góra-dół. Kropka odczytuje poziom i częstotliwość swojego wiersza; dwie
kropki na jednym kursorze — szerokość pasma (Δf) i stosunek poziomów
(sygnał do tła), te same kropki na A i B — dryf częstotliwości. Kursor
przyciąga się (gdy włączone) do najbliższej widocznej linii: zęba
grzebienia albo zbocza — wtedy kropki i kreski mierzy się co do jednostki.
Ciągnie się je lewym przyciskiem; poza kursorami lewy dalej przesuwa czas.

POZIOM W PROCENTACH, nie w dB (operator 08.11): dB bezwzględne trzeba by
kalibrować na każdej karcie dźwiękowej. Kolor wodospadu jest w skali dB
(DB_MIN...DB_MAX, jak wejście sieci), więc kropka przelicza go z powrotem
na AMPLITUDĘ LINIOWĄ w % góry skali — procent z samego koloru (80% sygnał,
75% tło) wyglądałby na małą różnicę, a to 0,05 x 54 dB = 2,7 dB, 1,4x
amplitudy. Odczyt to średnia 3 x 3 komórek: jedna komórka szumu skacze.

Wszystkie pasy mają kolumnę co KOLUMNA_S (5 ms, jak sieć zboczy) — wtedy
zbocze z P(klucz) leży dokładnie nad tą samą kolumną wodospadu. Pas, który
przychodzi później (sieć liczy oknami po 2,56 s), po prostu ma krótszy
koniec — nie przesuwa reszty.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from tools.gui.jezyk import tr

KOLUMNA_S = 0.005
SKALA_PX = 18                 # wysokość paska skali czasu u dołu
# Płynny przesuw na żywo (08.11, operator przy IC-7300: „wodospady nie są
# płynne"). Dane przychodzą porcjami co krok dekodera (~0,3 s, przy lupie
# 4 s to skok ~80 px). Prawy brzeg ma własny zegar: jedzie co klatkę,
# prędkość dociągana pętlą PI do napływu danych (sama się ustawia przy
# tempie 2× z pliku), ZA_DANYMI_S za końcem danych, żeby nie dojeżdżać
# do pustej kolumny między porcjami.
KLATKA_MS = 33
ZA_DANYMI_S = 0.4
WZM_P, WZM_I = 0.4, 0.15       # PI: P = 2 przenosiło piłę porcji (0,3 s) na prędkość ±60 %
GESTO_PX = 8                  # najmniejszy średni odstęp linii nakładki (4 px: przy 30 s wciąż sama żółć)


def _lut_jet() -> np.ndarray:
    x = np.linspace(0, 1, 256)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


LUT = _lut_jet()


class _Pierscien:
    """Bufor kołowy kolumn zapisany dwa razy (i oraz i+N): każdy wycinek
    o długości ≤ N jest ciągły w pamięci — bez kopiowania przy rysowaniu."""

    def __init__(self, n: int, wiersze: int, typ):
        self.n, self.licz = n, 0
        self.d = np.zeros((2 * n, wiersze) if wiersze else (2 * n,), typ)

    def dodaj(self, blok: np.ndarray) -> None:
        k = len(blok)
        if k > self.n:
            blok, self.licz = blok[-self.n:], self.licz + k - self.n
            k = self.n
        i = (self.licz + np.arange(k)) % self.n
        self.d[i] = blok
        self.d[i + self.n] = blok
        self.licz += k

    def ustaw(self, j0: int, blok: np.ndarray) -> None:
        """Kolumny od j0 na ICH miejsce (na żywo: P przeliczane wstecz, pasy
        startują w różnych chwilach). Luka przed j0 — zera; starsze niż
        pamięć — pominięte."""
        if j0 > self.licz:
            self.dodaj(np.zeros((j0 - self.licz, *self.d.shape[1:]), self.d.dtype))
        pocz = max(j0, self.licz - self.n)
        blok = blok[pocz - j0:]
        nadpis = min(len(blok), self.licz - pocz)
        if nadpis > 0:
            i = (pocz + np.arange(nadpis)) % self.n
            self.d[i] = blok[:nadpis]
            self.d[i + self.n] = blok[:nadpis]
        if len(blok) > nadpis:
            self.dodaj(blok[nadpis:])

    def wycinek(self, j0: int, j1: int) -> tuple[int, np.ndarray]:
        """Kolumny [j0, j1) przycięte do tego, co jest w pamięci: (j0', dane)."""
        j0, j1 = max(j0, self.licz - self.n, 0), min(j1, self.licz)
        if j1 <= j0:
            return j0, self.d[:0]
        i0 = j0 % self.n
        return j0, self.d[i0:i0 + (j1 - j0)]


class Pasmo:
    """opcje: hz — środki wierszy w Hz od dołu (mel: nierówne odstępy),
    db — (min, max) skali koloru; bez db procent = wartość wprost;
    etykieta — napis na pasie w języku okna (13.12: nazwa zostaje kluczem
    w kodzie i w ustawienia.ini, więc zmiana języka nie gubi wyboru pasów)."""

    def __init__(self, nazwa: str, rodzaj: str, wiersze: int, waga: float,
                 opcje: dict | None, n: int):
        self.nazwa, self.rodzaj, self.waga, self.wiersze = nazwa, rodzaj, waga, wiersze
        o = opcje or {}
        self.hz = None if o.get("hz") is None else np.asarray(o["hz"], float)
        self.db = o.get("db")
        self.kolor = QColor(o.get("kolor", "#e0b050"))
        self.etykieta = o.get("etykieta", nazwa)
        self.pokaz_odchylki = bool(o.get("odchylki", False))
        self.widoczne = True
        self.opis = ""                         # dopisek przy nazwie (np. rozrzut zboczy)
        self.buf = (_Pierscien(n, wiersze, np.uint8) if rodzaj == "obraz"
                    else _Pierscien(n, 0, np.float32))
        self.kursory: list[dict] = []          # A, B: {"t": s, "y": [kropka1, kropka2] 0..1 od dołu}

    def procent(self, v: float) -> float:
        """Wartość 0..1 z bufora -> amplituda liniowa w % góry skali."""
        if self.db is None:
            return 100.0 * v
        return 100.0 * 10 ** ((v - 1.0) * (self.db[1] - self.db[0]) / 20.0)

    def wiersz(self, y: float) -> int:
        return int(np.clip(y * self.wiersze, 0, self.wiersze - 1))

    def odczyt(self, t: float, y: float = 0.0) -> float:
        """Poziom (%) w czasie t i wysokości y: średnia 3 kolumny x 3 wiersze."""
        j = int(t / KOLUMNA_S)
        _, d = self.buf.wycinek(j - 1, j + 2)
        if len(d) == 0:
            return float("nan")
        if self.rodzaj != "obraz":
            return 100.0 * float(d.mean())
        w = self.wiersz(y)
        return self.procent(float(d[:, max(0, w - 1):w + 2].mean()) / 255.0)

    def czestotliwosc(self, y: float) -> float:
        return float("nan") if self.hz is None else float(self.hz[self.wiersz(y)])


def _ladny_krok(s: float) -> float:
    """Krok podziałki 1-2-5 x 10^n nie mniejszy niż s."""
    e = 10 ** np.floor(np.log10(s))
    return float(next(m * e for m in (1, 2, 5, 10) if m * e >= s))


class WidokSygnalu(QWidget):
    lupa_zmieniona = Signal(float)          # widoczny odcinek w s
    na_zywo_zmienione = Signal(bool)
    ruch_zmieniony = Signal(bool)           # przebieg płynie (na żywo i odbiór trwa)

    def __init__(self, pasma: list[tuple[str, str, int, float]], pamiec_s: float = 120.0,
                 parent=None):
        """pasma: [(nazwa, 'obraz'|'przebieg', wierszy, waga wysokości[, opcje]), ...]
        — opcje jak w Pasmo (hz, db)."""
        super().__init__(parent)
        n = int(pamiec_s / KOLUMNA_S)
        self.pasma = [Pasmo(*p[:4], p[4] if len(p) > 4 else None, n) for p in pasma]
        self._po_nazwie = {p.nazwa: p for p in self.pasma}
        self.widok_s, self.pamiec_s = 4.0, pamiec_s
        self.prawy_s = 0.0                  # czas prawego brzegu (gdy nie na żywo)
        self.na_zywo = True
        self.plynnie = False                # zegar prawego brzegu (odbiór na żywo)
        self._t_ekr = 0.0
        self._pr, self._calka, self._ost = 1.0, 1.0, None
        self._zegar = QTimer(self)
        self._zegar.setTimerType(Qt.PreciseTimer)     # domyślny zgrubny: co 47 ms zamiast 33
        self._zegar.timeout.connect(self._klatka)
        self.pokaz_zbocza = self.pokaz_grzebien = True
        self.zbocza = np.zeros(0)           # czasy w s od początku
        self.zeby = np.zeros(0)
        self.opis = ""                      # np. „u 60 ms · 20 WPM"
        self._ciag = None                   # (x startu, prawy_s na starcie)
        self._pomiar = None                 # (t0, t1)
        self.kursory_wl = False
        self.plik = False                   # plik na ekranie (dekoder.py): obraz stoi sam
        self.przyciaganie = True
        self._chwyt = None                  # (pasmo, nr kursora, nr kropki | None)
        self._prostokaty: list[tuple[Pasmo, QRectF]] = []      # tylko widoczne
        self.odchylki = np.zeros((0, 2))    # [(t zbocza regeneratu, t przecięcia P 0,5)]
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(120)
        self.setMouseTracking(False)

    # ---- dane ----
    def dodaj(self, nazwa: str, blok: np.ndarray) -> None:
        """Kolumny do pasa: obraz (k, wierszy) wartości 0..1, przebieg (k,) 0..1."""
        p = self._po_nazwie[nazwa]
        b = np.asarray(blok, np.float32)
        if p.rodzaj == "obraz":
            b = (np.clip(np.atleast_2d(b), 0, 1) * 255).astype(np.uint8)
        else:
            b = np.atleast_1d(b)
        p.buf.dodaj(b)

    def ustaw(self, nazwa: str, j0: int, blok: np.ndarray) -> None:
        """Jak dodaj, ale od kolumny j0 (nadpisuje, co już jest)."""
        p = self._po_nazwie[nazwa]
        b = np.asarray(blok)
        if p.rodzaj == "obraz" and b.dtype != np.uint8:
            b = (np.clip(np.atleast_2d(b), 0, 1) * 255).astype(np.uint8)
        elif p.rodzaj != "obraz":
            b = np.atleast_1d(b).astype(np.float32)
        p.buf.ustaw(int(j0), b)

    def zastap_znaczniki(self, t_od: float, zeby, zbocza, pary) -> None:
        """Na żywo grzebień liczony co ~1 s na ogonie P: od t_od nowe linie
        zastępują stare (przeliczenie), starsze zostają."""
        def z(stare, nowe):
            nowe = np.asarray(nowe, float)
            return self._przytnij(np.r_[stare[stare < t_od], nowe[nowe >= t_od]])
        self.zeby, self.zbocza = z(self.zeby, zeby), z(self.zbocza, zbocza)
        pary = np.asarray(pary, float).reshape(-1, 2)
        st = self.odchylki
        self.odchylki = np.r_[st[st[:, 0] < t_od], pary[pary[:, 0] >= t_od]]

    def dodaj_zbocza(self, t: np.ndarray) -> None:
        self.zbocza = self._przytnij(np.r_[self.zbocza, np.asarray(t, float)])

    def dodaj_zeby(self, t: np.ndarray) -> None:
        self.zeby = self._przytnij(np.r_[self.zeby, np.asarray(t, float)])

    def pokaz_pasmo(self, nazwa: str, tak: bool) -> None:
        """Wybór pasów (operator 08.11, jak w IC-7300: komu za dużo na ekranie,
        wyłącza; reszta pasów dzieli wysokość między siebie)."""
        self._po_nazwie[nazwa].widoczne = tak
        self.update()

    def ustaw_odchylki(self, o: np.ndarray) -> None:
        self.odchylki = np.asarray(o, float).reshape(-1, 2)
        self.update()

    def ustaw_pamiec(self, pamiec_s: float) -> None:
        """Plik dłuższy niż pamięć na żywo (120 s): bufory od nowa, na cały plik."""
        self.pamiec_s = pamiec_s
        n = int(np.ceil(pamiec_s / KOLUMNA_S))
        for p in self.pasma:
            p.buf = (_Pierscien(n, p.wiersze, np.uint8) if p.rodzaj == "obraz"
                     else _Pierscien(n, 0, np.float32))
        self.zbocza = self.zeby = np.zeros(0)
        self.lupa_zmieniona.emit(self.widok_s)

    def zamien_dane(self, inny: "WidokSygnalu") -> None:
        """Wymiana obrazu z drugim widokiem o tych samych pasach (18.12): plik
        na ekranie, a odbiór na żywo dalej zbiera obraz w widoku ukrytym —
        po powrocie wodospad bez dziury. Wybór pasów (widoczne) zostaje."""
        for a, b in zip(self.pasma, inny.pasma):
            a.buf, b.buf = b.buf, a.buf
            a.opis, b.opis = b.opis, a.opis
            a.kursory, b.kursory = b.kursory, a.kursory
        for pole in ("zbocza", "zeby", "odchylki", "pamiec_s", "opis"):
            x, y = getattr(self, pole), getattr(inny, pole)
            setattr(self, pole, y)
            setattr(inny, pole, x)
        self.lupa_zmieniona.emit(self.widok_s)
        self.update()

    def wyczysc(self) -> None:
        for p in self.pasma:
            p.buf.licz = 0
        self.zbocza = self.zeby = np.zeros(0)
        self.ustaw_na_zywo(True)

    def _przytnij(self, t: np.ndarray) -> np.ndarray:
        return t[t >= self.koniec_s() - self.pamiec_s]

    def koniec_s(self) -> float:
        return max(p.buf.licz for p in self.pasma) * KOLUMNA_S

    # ---- widok ----
    def ustaw_plynny(self, tak: bool) -> None:
        """Odbiór na żywo: prawy brzeg na własnym zegarze; po końcu — koniec danych."""
        self.plynnie = tak
        self._t_ekr = max(0.0, self.koniec_s() - ZA_DANYMI_S)
        self._calka, self._ost = 1.0, None
        if tak:
            self._zegar.start(KLATKA_MS)
        else:
            self._zegar.stop()
        self._ruch()
        self.update()

    def w_ruchu(self) -> bool:
        return self.na_zywo and self.plynnie

    def _ruch(self) -> None:
        """Kursory tylko na stojącym przebiegu (operator 17.12: włączone przy
        płynącym wodospadzie odjeżdżają z obrazem, pomiar nie ma sensu).
        Przebieg rusza -> kursory znikają, przycisk nieaktywny."""
        if self.w_ruchu() and self.kursory_wl:
            self.ustaw_kursory(False)
        self.ruch_zmieniony.emit(self.w_ruchu())

    def _klatka(self) -> None:
        teraz = time.monotonic()
        dt = 0.0 if self._ost is None else min(0.2, teraz - self._ost)
        self._ost = teraz
        cel = self.koniec_s() - ZA_DANYMI_S
        if cel - self._t_ekr > 3.0 or cel < self._t_ekr - 3.0:   # start, przerwa, czyszczenie
            self._t_ekr, self._calka = cel, 1.0
        blad = cel - self._t_ekr
        self._calka = float(np.clip(self._calka + WZM_I * blad * dt, 0.0, 8.0))
        self._pr = float(np.clip(self._calka + WZM_P * blad, 0.0, 10.0))
        self._t_ekr = min(self._t_ekr + self._pr * dt, self.koniec_s())
        if self.na_zywo:
            self.update()

    def ustaw_lupe(self, s: float) -> None:
        s = float(np.clip(s, 0.25, self.pamiec_s))
        if s != self.widok_s:
            self.widok_s = s
            self.lupa_zmieniona.emit(s)
            self.update()

    def ustaw_na_zywo(self, tak: bool) -> None:
        if not tak:
            self.prawy_s = self._prawy()
        if tak != self.na_zywo:
            self.na_zywo = tak
            self.na_zywo_zmienione.emit(tak)
            self._ruch()
        self.update()

    def ustaw_kursory(self, tak: bool) -> None:
        """Włączenie stawia A i B na 1/3 i 2/3 widoku (tam, gdzie się patrzy),
        kropki na połowie i na 1/5 wysokości pasa."""
        tak = tak and not self.w_ruchu()
        self.kursory_wl = tak
        self._chwyt = None
        for p in self.pasma:
            p.kursory = []
        if tak:
            lewy = self._prawy() - self.widok_s
            for p in self.pasma:
                p.kursory = [{"t": lewy + self.widok_s * f, "y": [0.5, 0.2]} for f in (1 / 3, 2 / 3)]
        self.update()

    def ustaw_przyciaganie(self, tak: bool) -> None:
        self.przyciaganie = tak

    def _przyciagnij(self, t: float) -> float:
        if not self.przyciaganie:
            return t
        linie = [x for pokaz, x in ((self.pokaz_grzebien, self.zeby), (self.pokaz_zbocza, self.zbocza))
                 if pokaz and x.size]
        if not linie:
            return t
        x = np.concatenate(linie)
        i = int(np.argmin(np.abs(x - t)))
        return float(x[i]) if abs(x[i] - t) / self.widok_s * self.width() < 12 else t

    def _trafienie(self, pos: QPointF):
        """Kursor / kropka pod myszą: (pasmo, nr kursora, nr kropki | None)."""
        if not self.kursory_wl:
            return None
        lewy = self._prawy() - self.widok_s
        for p, r in self._prostokaty:
            if not r.contains(pos):
                continue
            for k, ku in enumerate(p.kursory):
                x = self._x(ku["t"], lewy)
                if p.rodzaj == "obraz":
                    for i, y in enumerate(ku["y"]):
                        if abs(pos.x() - x) < 8 and abs(pos.y() - (r.bottom() - y * r.height())) < 8:
                            return p, k, i
                if abs(pos.x() - x) < 5:
                    return p, k, None
        return None

    def _prawy(self) -> float:
        if not self.na_zywo:
            return self.prawy_s
        return self._t_ekr if self.plynnie else self.koniec_s()

    def _obszar(self) -> QRectF:
        return QRectF(0, 0, self.width(), self.height() - SKALA_PX)

    def _x(self, t: float, lewy: float) -> float:
        return (t - lewy) / self.widok_s * self.width()

    def _t(self, x: float) -> float:
        return self._prawy() - self.widok_s + x / max(1, self.width()) * self.widok_s

    # ---- mysz ----
    def wheelEvent(self, e):
        self.ustaw_lupe(self.widok_s * (0.8 if e.angleDelta().y() > 0 else 1.25))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._chwyt = self._trafienie(e.position())
            if self._chwyt is not None:
                return
            self.ustaw_na_zywo(False)
            self._ciag = (e.position().x(), self.prawy_s)
        elif e.button() == Qt.RightButton:
            t = self._t(e.position().x())
            self._pomiar = (t, t)
            self.update()

    def mouseMoveEvent(self, e):
        if self._chwyt is not None:
            p, k, i = self._chwyt
            ku = p.kursory[k]
            if i is None:
                ku["t"] = self._przyciagnij(self._t(e.position().x()))
            else:
                r = dict((id(a), b) for a, b in self._prostokaty)[id(p)]
                ku["y"][i] = float(np.clip((r.bottom() - e.position().y()) / r.height(), 0, 1))
            self.update()
        elif self._ciag is not None:
            x0, p0 = self._ciag
            dt = (e.position().x() - x0) / max(1, self.width()) * self.widok_s
            self.prawy_s = float(np.clip(p0 - dt, min(self.widok_s, self.koniec_s()),
                                         self.koniec_s()))
            self.update()
        elif self._pomiar is not None and e.buttons() & Qt.RightButton:
            self._pomiar = (self._pomiar[0], self._t(e.position().x()))
            self.update()

    def mouseReleaseEvent(self, e):
        self._ciag = self._chwyt = None

    def mouseDoubleClickEvent(self, e):
        self._pomiar = None
        self.ustaw_na_zywo(True)

    # ---- rysowanie ----
    def paintEvent(self, _):
        q = QPainter(self)
        q.fillRect(self.rect(), QColor("#0d0f12"))
        ob = self._obszar()
        prawy = self._prawy()
        lewy = prawy - self.widok_s
        j0, j1 = int(np.floor(lewy / KOLUMNA_S)), int(np.ceil(prawy / KOLUMNA_S))
        widoczne = [p for p in self.pasma if p.widoczne]
        suma = sum(p.waga for p in widoczne) or 1.0
        y = ob.top()
        self._prostokaty = []
        for p in widoczne:
            h = ob.height() * p.waga / suma
            r = QRectF(0, y, ob.width(), h - 2)
            self._prostokaty.append((p, r))
            self._rysuj_pasmo(q, p, r, j0, j1, lewy)
            y += h
        self._rysuj_znaczniki(q, ob, lewy, prawy)
        if self.kursory_wl:
            for p, r in self._prostokaty:
                self._rysuj_kursory(q, p, r, lewy)
        for p, r in self._prostokaty:
            self._etykieta(q, r.topLeft() + QPointF(4, 2), p.etykieta + (f"  {p.opis}" if p.opis else ""))
        if self.opis:
            q.setFont(QFont(self.font().family(), 9))
            w = q.fontMetrics().horizontalAdvance(self.opis) + 10
            self._etykieta(q, QPointF(ob.right() - w, 2), self.opis)
        self._rysuj_skale(q, ob, lewy, prawy)
        self._rysuj_pomiar(q, ob, lewy)

    def _rysuj_pasmo(self, q: QPainter, p: Pasmo, r: QRectF, j0: int, j1: int, lewy: float):
        q.fillRect(r, QColor("#111417"))
        a, d = p.buf.wycinek(j0, j1)
        if len(d) == 0:
            return
        # Więcej kolumn niż pikseli: ŚREDNIA w grupie. Maksimum (pierwsza
        # wersja 08.11) zawyżało szum — przy widoku 30 s tło wodospadu robiło
        # się jasnoniebieskie, ton ginął. Kropka to ≥ 8 kolumn (30 WPM), więc
        # średnia rozmywa ją dopiero przy widoku liczonym w minutach.
        krok = max(1, int(len(d) / max(1, r.width())))
        if krok > 1:
            m = len(d) // krok * krok
            d = d[:m].reshape(m // krok, krok, *d.shape[1:]).mean(axis=1)
            if p.rodzaj == "obraz":
                d = d.astype(np.uint8)
        x0 = r.left() + self._x(a * KOLUMNA_S, lewy)
        szer = len(d) * krok * KOLUMNA_S / self.widok_s * r.width()
        if p.rodzaj == "obraz":
            rgb = np.ascontiguousarray(LUT[d.T[::-1]])         # niskie pasma na dole
            h, w = rgb.shape[:2]
            img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            q.drawImage(QRectF(x0, r.top(), szer, r.height()), img)
        else:
            q.setPen(QPen(QColor("#3a4048"), 1, Qt.DashLine))
            q.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
            xs = x0 + (np.arange(len(d)) + 0.5) * szer / len(d)
            ys = r.bottom() - 1 - np.clip(d, 0, 1) * (r.height() - 3)
            q.setPen(QPen(p.kolor, 1.5))
            q.drawPolyline([QPointF(float(a_), float(b_)) for a_, b_ in zip(xs, ys)])
        if p.pokaz_odchylki and len(self.odchylki):
            self._rysuj_odchylki(q, r, lewy)

    def _rysuj_odchylki(self, q: QPainter, r: QRectF, lewy: float):
        """Odcinek od zbocza regeneratu do miejsca, gdzie P przecina 0,5:
        czerwony = P spóźnione, niebieski = P przed regeneratem. Na
        wysokości połowy pasa, z kropką po stronie P."""
        o = self.odchylki
        o = o[(o[:, 0] >= lewy) & (o[:, 0] <= lewy + self.widok_s)]
        if len(o) > self.width() / GESTO_PX:
            return
        y = r.center().y()
        for t_r, t_p in o:
            x0, x1 = self._x(t_r, lewy), self._x(t_p, lewy)
            kol = QColor("#ff5050") if t_p > t_r else QColor("#50a0ff")
            q.setPen(QPen(kol, 3))
            q.drawLine(QPointF(x0, y), QPointF(x1, y))
            q.setBrush(kol)
            q.drawEllipse(QPointF(x1, y), 3, 3)
            q.setBrush(Qt.NoBrush)

    def _rysuj_znaczniki(self, q: QPainter, ob: QRectF, lewy: float, prawy: float):
        """Linie gęściej niż co GESTO_PX zalewają obraz (widok 30 s: sama żółć
        — zrzut 08.11) — wtedy pas ich nie rysuje i mówi, żeby przybliżyć."""
        ukryte = []
        for pokaz, t, pioro, nazwa in (
                (self.pokaz_grzebien, self.zeby, QPen(QColor(255, 255, 255, 150), 1), tr("grzebień")),
                (self.pokaz_zbocza, self.zbocza, QPen(QColor("#ffd400"), 1.2), tr("zbocza"))):
            if not pokaz or not t.size:
                continue
            t = t[(t >= lewy) & (t <= prawy)]
            if t.size > self.width() / GESTO_PX:
                ukryte.append(nazwa)
                continue
            q.setPen(pioro)
            for ti in t:
                x = self._x(ti, lewy)
                q.drawLine(QPointF(x, ob.top()), QPointF(x, ob.bottom()))
        if ukryte:
            napis = tr("{co}: za gęsto — przybliż lupą").format(co=tr(" i ").join(ukryte))
            q.setFont(QFont(self.font().family(), 9))
            self._etykieta(q, QPointF(ob.center().x() - q.fontMetrics().horizontalAdvance(napis) / 2,
                                      ob.top() + 2), napis)

    def _rysuj_kursory(self, q: QPainter, p: Pasmo, r: QRectF, lewy: float):
        kolory = (QColor("#40e0ff"), QColor("#ff60d0"))
        q.save()
        q.setClipRect(r)
        opisy = []
        for k, (ku, kol) in enumerate(zip(p.kursory, kolory)):
            x = self._x(ku["t"], lewy)
            # Ciągła 4 px z ciemnym obrysem: przerywana 1 px ginęła w szumie
            # wodospadu, operator 08.11: „2 razy grubsze, żeby było widać"
            q.setPen(QPen(QColor(0, 0, 0, 170), 6))
            q.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            q.setPen(QPen(kol, 4))
            q.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            lit = "AB"[k]
            if p.rodzaj != "obraz":
                opisy.append(f"{lit}: P {p.odczyt(ku['t']):.0f}%")
                continue
            vals = []
            for i, y in enumerate(ku["y"]):
                yy = r.bottom() - y * r.height()
                q.setPen(QPen(QColor("black"), 1))
                q.setBrush(kol)
                q.drawEllipse(QPointF(x, yy), 4.5, 4.5)
                v, f = p.odczyt(ku["t"], y), p.czestotliwosc(y)
                vals.append((v, f))
                napis = f"{lit}{i + 1} {v:.1f}%" + ("" if np.isnan(f) else f" · {f:.0f} Hz")
                self._etykieta(q, QPointF(x + 7, yy - 9), napis)
            q.setBrush(Qt.NoBrush)
            (v1, f1), (v2, f2) = vals
            stos = f"{v1 / v2:.1f}×" if v2 > 0 else "∞"
            opisy.append(f"{lit}1/{lit}2 {stos}" + ("" if np.isnan(f1) else f" Δf {abs(f1 - f2):.0f} Hz"))
        a, b = p.kursory
        linia = f"A→B Δt {1000 * abs(b['t'] - a['t']):.0f} ms   " + "   ".join(opisy)
        if p.rodzaj == "obraz" and p.hz is not None:
            linia += f"   dryf A1→B1 {p.czestotliwosc(b['y'][0]) - p.czestotliwosc(a['y'][0]):+.0f} Hz"
        q.setFont(QFont(self.font().family(), 9))
        w = q.fontMetrics().horizontalAdvance(linia) + 10
        self._etykieta(q, QPointF(r.right() - w, r.bottom() - q.fontMetrics().height() - 4), linia)
        q.restore()

    def _rysuj_skale(self, q: QPainter, ob: QRectF, lewy: float, prawy: float):
        """Podziałka liczona od prawego brzegu (−200 ms, −400 ms...): tak
        czyta się długość kropki/kreski. Na prawym brzegu czas bezwzględny."""
        y = ob.bottom() + 1
        q.fillRect(QRectF(0, y, ob.width(), SKALA_PX), QColor("#0d0f12"))
        q.setFont(QFont(self.font().family(), 8))
        q.setPen(QColor("#9aa4ad"))
        m, s = divmod(prawy, 60)
        napis = f"{int(m)}:{s:06.3f}" + ("" if self.na_zywo else "  stop")
        wn = q.fontMetrics().horizontalAdvance(napis)
        q.drawText(QPointF(ob.width() - wn - 4, y + 13), napis)
        krok = _ladny_krok(self.widok_s / max(2, self.width() / 90))
        k = 1
        while k * krok < self.widok_s:
            x = self._x(prawy - k * krok, lewy)
            ms = k * krok * 1000
            opis = f"−{ms:.0f} ms" if krok < 1 else f"−{ms / 1000:g} s"
            if x + 2 + q.fontMetrics().horizontalAdvance(opis) < ob.width() - wn - 10:
                q.drawLine(QPointF(x, y), QPointF(x, y + 4))
                q.drawText(QPointF(x + 2, y + 13), opis)
            k += 1

    def _rysuj_pomiar(self, q: QPainter, ob: QRectF, lewy: float):
        if self._pomiar is None:
            return
        t0, t1 = sorted(self._pomiar)
        x0, x1 = self._x(t0, lewy), self._x(t1, lewy)
        q.fillRect(QRectF(x0, ob.top(), max(1.0, x1 - x0), ob.height()), QColor(80, 200, 255, 50))
        q.setPen(QPen(QColor("#50c8ff"), 1))
        q.drawLine(QPointF(x0, ob.top()), QPointF(x0, ob.bottom()))
        q.drawLine(QPointF(x1, ob.top()), QPointF(x1, ob.bottom()))
        self._etykieta(q, QPointF(x1 + 4, ob.center().y()), f"Δt {1000 * (t1 - t0):.0f} ms")

    def _etykieta(self, q: QPainter, gdzie: QPointF, tekst: str):
        q.setFont(QFont(self.font().family(), 9))
        fm = q.fontMetrics()
        r = QRectF(gdzie.x(), gdzie.y(), fm.horizontalAdvance(tekst) + 8, fm.height() + 2)
        q.fillRect(r, QColor(0, 0, 0, 150))
        q.setPen(QColor("#d8dee4"))
        q.drawText(r, Qt.AlignCenter, tekst)
