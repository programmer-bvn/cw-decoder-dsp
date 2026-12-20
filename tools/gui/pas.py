"""PAS POD OKNEM (0.10.2): próg na mini-widmie, S-metr zegar, sugerowany RST.

Wizja operatora 20.12 (pomysly/front_pas/POMYSL.md): trzy panele równej
szerokości. Zmian w silniku nikt nie widzi — wygląd pokazuje, że projekt żyje
(12 pobrań, 71 uruchomień wg latest.json).

Próg: dekoder blokuje się po „tonie nad szumem" [dB] (na_zywo: prog_db
porównywany z nad_szumem_db z obwiedni), NIE po poziomie prążka FFT.
Dlatego widmo rysujemy względem podłogi szumu: dół panelu = podłoga, góra =
podłoga + ZAKRES_DB. Operator przesuwa kreskę liniowo w procentach wysokości;
dopiero po puszczeniu myszy procent zamienia się na dB i idzie do dekodera
(decyzja operatora 20.12: „on ustawia liniowo, do systemu idzie w takiej
postaci, jak trzeba").

Uruchomienie samej makiety (dane z demo, zrzut do oceny):
    python -m tools.gui.pas --zrzut out/pas_makieta.png
    python -m tools.gui.pas            (okno do pociągania kreski)
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen,
                           QRadialGradient)
from PySide6.QtWidgets import QHBoxLayout, QWidget

from tools.gui.jezyk import tr

KULKA_R = 6.0                        # promień kulki progu [px]
ZAKRES_DB = 40.0                     # jak MiernikTonu (odbior.ZAKRES_TONU_DB)
TLO = QColor("#14181d")
RAMKA = QColor("#2b3138")
NAPIS = QColor("#c9ced6")
NAPIS_SZARY = QColor("#6c737c")
CZERWONY = QColor("#e8413a")
POMARANCZ = QColor("#f0962a")


def proc_na_db(proc: float) -> float:
    return float(np.clip(proc, 0.0, 100.0)) / 100.0 * ZAKRES_DB


def db_na_proc(db: float) -> float:
    return float(np.clip(db / ZAKRES_DB * 100.0, 0.0, 100.0))


def _panel(q: QPainter, r: QRectF, tytul: str) -> QRectF:
    """Ciemny panel z tytułem u góry; zwraca prostokąt na zawartość."""
    q.setPen(QPen(RAMKA, 1))
    q.setBrush(TLO)
    q.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
    q.setPen(NAPIS_SZARY)
    f = QFont(q.font().family(), 8)
    f.setCapitalization(QFont.AllUppercase)
    f.setLetterSpacing(QFont.PercentageSpacing, 108)
    q.setFont(f)
    q.drawText(r.adjusted(10, 5, -10, 0), Qt.AlignLeft | Qt.AlignTop, tytul)
    return r.adjusted(10, 22, -10, -8)


# --------------------------------------------------------------------- próg
class ProgNaWidmie(QWidget):
    """Mini-widmo pasa nad podłogą szumu z kreską progu do przeciągania.

    progZmieniony(dB) wysyłany dopiero po puszczeniu myszy — w czasie
    ciągnięcia kreska rusza się tylko na ekranie."""

    progZmieniony = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(220, 110)
        self.widmo: np.ndarray | None = None    # dB nad podłogą, kolejne prążki pasa
        self.szczyt: np.ndarray | None = None   # peak hold, opada powoli
        self.ton_idx: int | None = None         # prążek naszego tonu (pionowa kreska)
        self.proc = 0.0                          # próg w % wysokości
        self.auto = False                        # autopróg: kreska pomarańczowa, nie do ciągnięcia
        self.nad_db = 0.0                        # ton nad szumem (z dekodera) — zapas progu
        self._ciagnie = False
        self.setMouseTracking(True)

    # dane ------------------------------------------------------------
    def ustaw_widmo(self, nad_podloga_db: np.ndarray, ton_idx: int | None = None) -> None:
        """nad_podloga_db: dB nad szumem w pasie, kolejne prążki; ton_idx: prążek tonu."""
        w = np.asarray(nad_podloga_db, float)
        # lekkie wygładzenie w czasie (żeby nie migało) i peak hold opadający 0,5 dB/klatkę
        self.widmo = w if self.widmo is None or len(self.widmo) != len(w) else 0.6 * self.widmo + 0.4 * w
        self.szczyt = (self.widmo.copy() if self.szczyt is None or len(self.szczyt) != len(w)
                       else np.maximum(self.szczyt - 0.5, self.widmo))
        self.ton_idx = ton_idx
        self.update()

    def ustaw_prog_db(self, db: float) -> None:
        self.proc = db_na_proc(db)
        self.update()

    # geometria -------------------------------------------------------
    def _wykres(self) -> QRectF:
        r = _panel_rect(self)
        return r.adjusted(30, 0, -20, 0)          # skala % po lewej; kulka i trójkąt tonu po prawej

    def _y(self, proc: float, w: QRectF) -> float:
        return w.bottom() - proc / 100.0 * w.height()

    # rysowanie -------------------------------------------------------
    def paintEvent(self, _):
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        _panel(q, QRectF(self.rect()), tr("Próg blokady"))
        w = self._wykres()

        q.setFont(QFont(self.font().family(), 7))
        for p in (0, 25, 50, 75, 100):
            y = self._y(p, w)
            q.setPen(QPen(QColor("#232a31"), 1))
            q.drawLine(QPointF(w.left(), y), QPointF(w.right(), y))
            q.setPen(NAPIS_SZARY)
            q.drawText(QRectF(w.left() - 32, y - 7, 28, 14), Qt.AlignRight | Qt.AlignVCenter, f"{p}%")

        if self.widmo is not None and len(self.widmo) > 1:
            n = len(self.widmo)
            xs = [w.left() + i / (n - 1) * w.width() for i in range(n)]
            pr = [db_na_proc(v) for v in self.widmo]
            sciezka = QPainterPath(QPointF(w.left(), w.bottom()))
            for x, p in zip(xs, pr):
                sciezka.lineTo(x, self._y(p, w))
            sciezka.lineTo(w.right(), w.bottom())
            g = QLinearGradient(0, w.top(), 0, w.bottom())
            g.setColorAt(0, QColor(70, 170, 210, 150))
            g.setColorAt(1, QColor(70, 170, 210, 15))
            q.setPen(Qt.NoPen)
            q.setBrush(QBrush(g))
            q.drawPath(sciezka)
            linia = QPainterPath(QPointF(xs[0], self._y(pr[0], w)))
            for x, p in zip(xs[1:], pr[1:]):
                linia.lineTo(x, self._y(p, w))
            q.setBrush(Qt.NoBrush)
            q.setPen(QPen(QColor("#5ec4ea"), 1.4))
            q.drawPath(linia)
            if self.szczyt is not None:
                q.setPen(QPen(QColor(94, 196, 234, 90), 1, Qt.DotLine))
                sz = QPainterPath(QPointF(xs[0], self._y(db_na_proc(self.szczyt[0]), w)))
                for x, v in zip(xs[1:], self.szczyt[1:]):
                    sz.lineTo(x, self._y(db_na_proc(v), w))
                q.drawPath(sz)
            if self.ton_idx is not None and 0 <= self.ton_idx < n:
                q.setPen(QPen(QColor(220, 180, 90, 140), 1))
                q.drawLine(QPointF(xs[self.ton_idx], w.top()), QPointF(xs[self.ton_idx], w.bottom()))

        # ton nad szumem wg dekodera (nad_szumem_db z obwiedni) — TA wielkość idzie
        # do porównania z progiem; widmo to tylko tło (prążek FFT ≠ obwiednia)
        yt = self._y(db_na_proc(self.nad_db), w)
        q.setPen(Qt.NoPen)
        q.setBrush(QColor("#e8c25a"))
        # trójkąt po prawej, grot na pionie stycznym do prawej krawędzi kulki progu
        # (operator 20.12: po lewej zasłaniał napisy skali %)
        xg = w.right() + 4 + KULKA_R
        q.drawPolygon([QPointF(xg, yt), QPointF(xg + 7, yt - 4), QPointF(xg + 7, yt + 4)])
        if self.ton_idx is not None and self.widmo is not None and 0 <= self.ton_idx < len(self.widmo):
            xt = w.left() + self.ton_idx / max(1, len(self.widmo) - 1) * w.width()
            q.drawEllipse(QPointF(xt, yt), 3, 3)

        kol = POMARANCZ if self.auto else CZERWONY
        y = self._y(self.proc, w)
        q.setPen(QPen(kol, 2.2))
        q.drawLine(QPointF(w.left(), y), QPointF(w.right(), y))
        kula = QRadialGradient(QPointF(w.right() + 2, y - 2), 8)
        kula.setColorAt(0, kol.lighter(160))
        kula.setColorAt(1, kol.darker(115))
        q.setBrush(QBrush(kula))
        q.setPen(QPen(kol.darker(160), 1))
        q.drawEllipse(QPointF(w.right() + 4, y), KULKA_R, KULKA_R)

        # wartość i zapas nad szumem (prawy górny róg)
        q.setFont(QFont(self.font().family(), 8))
        zapas = self.nad_db - proc_na_db(self.proc)
        tekst = f"{self.proc:.0f}%" + (" · " + tr("auto") if self.auto else "")
        q.setPen(kol)
        # wartość progu tą samą czcionką co odczyt S-metra (operator 20.12)
        q.setFont(QFont(self.font().family(), 16, QFont.Bold))
        q.drawText(QRectF(self.rect()).adjusted(10, 1, -10, 0), Qt.AlignRight | Qt.AlignTop, tekst)
        q.setFont(QFont(self.font().family(), 8))
        # próg 0 = blokada wyłączona (na_zywo: prog_db 0) — „zapas” nic wtedy nie znaczy
        wyl = self.proc <= 0.0
        q.setPen(NAPIS_SZARY if wyl or zapas < 0 else QColor("#5fbf7a"))
        q.drawText(QRectF(w.left() + 4, w.top(), w.width() - 8, 14), Qt.AlignLeft | Qt.AlignTop,
                   tr("blokada wyłączona") if wyl else tr("zapas {z:+.0f} dB").format(z=zapas))

    # mysz ------------------------------------------------------------
    def _przy_kresce(self, y: float) -> bool:
        return abs(y - self._y(self.proc, self._wykres())) <= 10

    def mousePressEvent(self, e):
        # tylko chwycona kreska albo kulka — 20.12 zrzut operatora: próg 85 %
        # (34 dB, wszystko zablokowane); kliknięcie gdziekolwiek w widmo
        # przestawiało próg bez ostrzeżenia (hipoteza, skąd te 34 dB)
        if self.auto or e.button() != Qt.LeftButton or not self._przy_kresce(e.position().y()):
            return
        self._ciagnie = True
        self._przesun(e.position().y())

    def mouseMoveEvent(self, e):
        if self._ciagnie:
            self._przesun(e.position().y())
        elif not self.auto:
            self.setCursor(Qt.SizeVerCursor if self._przy_kresce(e.position().y()) else Qt.ArrowCursor)

    def mouseReleaseEvent(self, e):
        if self._ciagnie and e.button() == Qt.LeftButton:
            self._ciagnie = False
            self.progZmieniony.emit(proc_na_db(self.proc))

    def _przesun(self, y: float) -> None:
        w = self._wykres()
        self.proc = float(np.clip((w.bottom() - y) / w.height() * 100.0, 0.0, 100.0))
        self.update()


def _panel_rect(widget: QWidget) -> QRectF:
    return QRectF(widget.rect()).adjusted(10, 22, -10, -8)


# ------------------------------------------------------------------- S-metr
S9_DBM_HF = -73.0                    # S9 na KF; powyżej 30 MHz −93 (jak SMetrWidok)
DZIAL_S9 = 0.5                       # S1–S9 na połowie łuku, +60 dB na reszcie (20.12: przy 0,6 i czcionce 16 pt „+20+40+60” sklejone)


class SMetrZegar(QWidget):
    """S-metr wskazówkowy. Pokazuje to, co podaje radio przez CAT; bez
    radia szary, wskazówka na S1. Balistyka jak w radiu: w górę szybko,
    w dół wolno — żeby nie skakała w rytm kropek (hipoteza: część radiów
    sama tak wygładza; wtedy i tak nie zaszkodzi)."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(220, 110)
        self.sm: dict | None = None
        self.opis = ""                          # bez odczytu: czego brakuje (odbior.opis_smetra)
        self._ulamek = 0.0                     # położenie wskazówki 0..1 na łuku
        self._t = QTimer(self)
        self._t.timeout.connect(self._krok)
        self._t.start(40)

    def _cel(self) -> float:
        if not self.sm:
            return 0.0
        if self.sm.get("s_radia"):                 # skala radia (smetr.s_radia), nie dBm
            sr = self.sm["s_radia"][0]
            if sr <= 9:
                return float(np.clip((sr - 1) / 8, 0.0, 1.0) * DZIAL_S9)
            return float(np.clip(DZIAL_S9 + (sr - 9) * 6 / 60 * (1 - DZIAL_S9), DZIAL_S9, 1.0))
        s9 = -93.0 if (self.sm.get("mhz") or 0) > 30 else S9_DBM_HF
        p = float(self.sm["dbm"])
        if p <= s9:
            return float(np.clip((p - (s9 - 48)) / 48 * DZIAL_S9, 0.0, DZIAL_S9))   # S1..S9 co 6 dB
        return float(np.clip(DZIAL_S9 + (p - s9) / 60 * (1 - DZIAL_S9), DZIAL_S9, 1.0))

    def _krok(self):
        c = self._cel()
        a = 0.6 if c > self._ulamek else 0.08
        nowy = self._ulamek + a * (c - self._ulamek)
        if abs(nowy - self._ulamek) > 1e-4:
            self._ulamek = nowy
            self.update()

    def paintEvent(self, _):
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        jest = bool(self.sm)
        r = _panel(q, QRectF(self.rect()), tr("S-metr"))
        # 20.12 operator po pierwszej wersji: łuk płaski (duży promień), napisy
        # i linie 2× grubsze — odczyt bez koncentracji. Promień 2,2 szerokości,
        # łuk na całą szerokość panelu; środek daleko pod panelem.
        f_skala = QFont(self.font().family(), 16, QFont.DemiBold)
        fm = QFontMetricsF(f_skala)
        pol = r.width() / 2 - fm.horizontalAdvance("+60") / 2 - 2
        R = 2.2 * r.width()
        kat = math.degrees(math.asin(min(0.99, pol / R)))
        od_k, do_k = 90.0 + kat, 90.0 - kat
        # podziałka NAD łukiem, jak w radiu (operator 20.12): łuk zsunięty w dół
        # o pas liczb i długość kresek
        KRESKA, KRESKA_M = 12.0, 7.0
        gora = r.top() + fm.height() + KRESKA + 2
        c = QPointF(r.center().x(), gora + R)

        def pkt(ul: float, rr: float) -> QPointF:
            a = math.radians(od_k + (do_k - od_k) * ul)
            return QPointF(c.x() + rr * math.cos(a), c.y() - rr * math.sin(a))

        bialy = QColor("#e6e8ea") if jest else NAPIS_SZARY
        czerw = QColor("#e0524a") if jest else QColor("#5d6168")
        for od, do, kol in ((0.0, DZIAL_S9, bialy), (DZIAL_S9, 1.0, czerw)):
            sc = QPainterPath(pkt(od, R))
            for i in range(1, 41):
                sc.lineTo(pkt(od + (do - od) * i / 40, R))
            q.setPen(QPen(kol, 4.8, Qt.SolidLine, Qt.FlatCap))
            q.drawPath(sc)
        q.setFont(f_skala)
        wys = fm.height()
        pod = R + KRESKA + 1 + wys / 2                     # środek liczby nad kreskami

        def liczba(ul: float, t: str) -> None:
            p0 = pkt(ul, pod)
            sz = fm.horizontalAdvance(t) + 4
            q.drawText(QRectF(p0.x() - sz / 2, p0.y() - wys / 2, sz, wys), Qt.AlignCenter, t)
        for s in range(1, 10):
            ul = (s - 1) / 8 * DZIAL_S9
            q.setPen(QPen(bialy, 2.8))
            q.drawLine(pkt(ul, R), pkt(ul, R + (KRESKA if s % 2 else KRESKA_M)))
            if s % 2:
                liczba(ul, "S1" if s == 1 else str(s))
        for d in (20, 40, 60):
            ul = DZIAL_S9 + d / 60 * (1 - DZIAL_S9)
            q.setPen(QPen(czerw, 2.8))
            q.drawLine(pkt(ul, R), pkt(ul, R + KRESKA))
            liczba(ul, f"+{d}")

        # wskazówka (od dołu panelu w stronę środka łuku — środek jest daleko pod panelem)
        ul = self._ulamek if jest else 0.0
        a = math.radians(od_k + (do_k - od_k) * ul)
        kon = pkt(ul, R + KRESKA)
        t = (r.bottom() + 4 - c.y()) / -math.sin(a)
        pocz = QPointF(c.x() + t * math.cos(a), c.y() - t * math.sin(a))
        q.setPen(QPen(QColor("#ff3b30") if jest else QColor("#4d5157"), 4.4, Qt.SolidLine, Qt.RoundCap))
        q.drawLine(pocz, kon)

        # odczyt: z radiem duży (to jest dana dla operatora), bez radia mała podpowiedź
        if jest:
            opis = self.sm["s_radia"][1] if self.sm.get("s_radia") else self.sm.get("s", "")
            q.setFont(QFont(self.font().family(), 16, QFont.Bold))
            q.setPen(NAPIS)
            q.drawText(QRectF(self.rect()).adjusted(10, 1, -10, 0), Qt.AlignRight | Qt.AlignTop, opis)
        else:
            q.setFont(QFont(self.font().family(), 8))
            q.setPen(NAPIS_SZARY)
            opis = q.fontMetrics().elidedText(self.opis or tr("brak radia"), Qt.ElideRight, int(r.width() * 0.7))
            q.drawText(QRectF(self.rect()).adjusted(10, 5, -10, 0), Qt.AlignRight | Qt.AlignTop, opis)


# --------------------------------------------------------------------- RST
KLOCKI = {   # kolory pól: tło, cyfra — „jak w układzie okresowym", każda litera swoja grupa
    "R": (QColor("#2d5f8a"), QColor("#f2f6fa")),
    "S": (QColor("#2f7a4f"), QColor("#f2faf5")),
    "T": (QColor("#8a5a2b"), QColor("#fbf5ee")),
}


class RstKlocki(QWidget):
    """Sugerowany RST: trzy pola z dużą cyfrą i literą w rogu. Aktywny tylko,
    gdy S przychodzi z radia — bez radia szary, jak S-metr."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(220, 110)
        self.rst: dict | None = None             # {"R": 5, "S": 9, "T": 9}

    def paintEvent(self, _):
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = _panel(q, QRectF(self.rect()), tr("Sugerowany RST"))
        jest = bool(self.rst) and self.rst.get("S") is not None    # bez S z radia — szary
        bok = min(r.height(), (r.width() - 2 * 10) / 3)
        x0 = r.center().x() - (3 * bok + 2 * 10) / 2
        for i, lit in enumerate("RST"):
            pole = QRectF(x0 + i * (bok + 10), r.top() + (r.height() - bok) / 2, bok, bok)
            tlo, cyfra = KLOCKI[lit] if jest else (QColor("#2a2f35"), QColor("#5c636b"))
            g = QLinearGradient(pole.topLeft(), pole.bottomLeft())
            g.setColorAt(0, tlo.lighter(118))
            g.setColorAt(1, tlo.darker(112))
            q.setPen(QPen(tlo.lighter(150) if jest else RAMKA, 1))
            q.setBrush(QBrush(g))
            q.drawRoundedRect(pole, 5, 5)
            q.setPen(cyfra)
            f = QFont(self.font().family(), 8, QFont.Bold)
            q.setFont(f)
            q.drawText(pole.adjusted(5, 3, -5, -3), Qt.AlignLeft | Qt.AlignTop, lit)
            f = QFont(self.font().family())
            f.setPixelSize(int(bok * 0.62))
            f.setWeight(QFont.Bold)
            q.setFont(f)
            v = self.rst.get(lit) if jest else None
            v = "–" if v is None else str(v)
            q.drawText(pole.adjusted(0, bok * 0.08, 0, 0), Qt.AlignCenter, v)


# --------------------------------------------------------------------- pas
class Pas(QWidget):
    """Trzy panele 1:1:1, ta sama wysokość."""

    def __init__(self):
        super().__init__()
        u = QHBoxLayout(self)
        u.setContentsMargins(0, 0, 0, 0)
        u.setSpacing(8)
        self.prog, self.smetr, self.rst = ProgNaWidmie(), SMetrZegar(), RstKlocki()
        for w in (self.prog, self.smetr, self.rst):
            u.addWidget(w, 1)


# ------------------------------------------------------------------ makieta
def _widmo_demo(rng: np.random.Generator, ton_db: float = 24.0, n: int = 96) -> np.ndarray:
    """Pas jak za filtrem radia: szum ~0–4 dB nad podłogą, zbocza filtru, ton w 1/2 pasa."""
    x = np.linspace(-1, 1, n)
    filtr = np.clip(1.6 - 1.6 * np.abs(x) ** 6, 0, 1)
    szum = 2.0 + 1.5 * rng.standard_normal(n)
    ton = ton_db * np.exp(-0.5 * ((x - 0.05) / 0.035) ** 2)
    return np.maximum(0.0, filtr * szum + ton)


def _makieta(zrzut: str | None) -> None:
    import sys
    from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout

    app = QApplication.instance() or QApplication(sys.argv)
    rng = np.random.default_rng(1)
    okno = QWidget()
    okno.setStyleSheet("background:#0e1114; color:#c9ced6;")
    uk = QVBoxLayout(okno)
    pasy = []
    for opis, radio in (("z radiem (CAT): S9+10, ton 24 dB nad szumem, próg 35 %", True),
                        ("bez radia; autopróg", False)):
        l = QLabel(opis)
        l.setStyleSheet("color:#7d858f; font-size:9pt;")
        uk.addWidget(l)
        p = Pas()
        p.setFixedHeight(130)
        for _ in range(12):
            p.prog.ustaw_widmo(_widmo_demo(rng, 24.0 if radio else 14.0), ton_idx=50)
        p.prog.nad_db = 24.0 if radio else 14.0
        p.prog.ustaw_prog_db(14.0 if radio else 8.0)
        p.prog.auto = not radio
        p.prog.progZmieniony.connect(lambda db: print(f"do dekodera: próg {db:.1f} dB"))
        if radio:
            p.smetr.sm = {"dbm": -63.0, "s": "S9+10", "mhz": 7.03}
            p.smetr._ulamek = p.smetr._cel()
            p.rst.rst = {"R": 5, "S": 9, "T": 9}
        uk.addWidget(p)
        pasy.append(p)
    okno.resize(900, 330)
    if zrzut:
        okno.show()
        app.processEvents()
        okno.grab().save(zrzut)
        print("zapisano", zrzut)
        return
    t = QTimer()
    t.timeout.connect(lambda: [p.prog.ustaw_widmo(_widmo_demo(rng, 24.0), 50) for p in pasy[:1]])
    t.start(80)
    okno.show()
    app.exec()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--zrzut", default=None)
    _makieta(ap.parse_args().zrzut)
