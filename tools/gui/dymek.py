"""DYMEK NAD ZNAKIEM w odczycie: kraj, Ctrl + klik — strona na qrz.com (24.12, pomysł operatora).

Filtr zdarzeń na polu tekstu, a nie odnośniki w tekście: odczyt przerysowuje
się co krok, a odnośnik zmieniłby kolory i zaznaczanie. Program sam niczego do
qrz.com nie wysyła — adres otwiera przeglądarka dopiero po kliknięciu.
"""

from __future__ import annotations

from html import escape

from PySide6.QtCore import QEvent, QObject, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import QToolTip

from dsp import kraje, slownik as SL
from tools.gui.jezyk import jezyk_okna, tr


class DymekZnaku(QObject):
    def __init__(self, tekst):
        super().__init__(tekst)
        self.tekst = tekst
        tekst.viewport().setMouseTracking(True)
        tekst.viewport().installEventFilter(self)

    def znak_pod(self, poz) -> str | None:
        """Znak wywoławczy pod myszą. Własny podział na odstępach: WordUnderCursor
        tnie na „/”, a cursorForPosition z pustego miejsca wraca na koniec wiersza."""
        c = self.tekst.cursorForPosition(poz)
        s, i = c.block().text(), c.positionInBlock()
        a = s.rfind(" ", 0, i) + 1
        b = s.find(" ", i)
        b = len(s) if b < 0 else b
        w = s[a:b]
        if not SL.jest_znakiem(w):
            return None
        for k in range(a, b):                    # wyraz może się łamać między wierszami
            c1, c2 = QTextCursor(c.block()), QTextCursor(c.block())
            c1.setPosition(c.block().position() + k)
            c2.setPosition(c.block().position() + k + 1)
            r1, r2 = self.tekst.cursorRect(c1), self.tekst.cursorRect(c2)
            if r1.top() <= poz.y() <= r1.bottom() and r1.left() <= poz.x() and (
                    poz.x() <= r2.left() or r2.top() != r1.top()):
                return w
        return None

    def opis(self, znak: str) -> str:
        k = kraje.kraj(znak, jezyk_okna())
        if k is None:
            k = tr("na morzu albo w powietrzu") if znak.endswith(("/MM", "/AM")) else tr("nieznany prefiks")
        jak = tr("Ctrl + klik: strona na qrz.com")        # osobno: w f-stringu lupdate tego nie widzi
        return (f"<p style='white-space:pre'><b>{escape(znak)}</b><br>{escape(k)}<br>"
                f"<small>{escape(jak)}</small></p>")

    def eventFilter(self, obj, ev) -> bool:
        t = ev.type()
        if t == QEvent.ToolTip:
            z = self.znak_pod(ev.pos())
            if z:
                QToolTip.showText(ev.globalPos(), self.opis(z), self.tekst.viewport())
            else:
                QToolTip.hideText()
            return True
        if t == QEvent.MouseMove:
            nad = bool(ev.modifiers() & Qt.ControlModifier) and self.znak_pod(ev.position().toPoint()) is not None
            self.tekst.viewport().setCursor(Qt.PointingHandCursor if nad else Qt.IBeamCursor)
        elif t == QEvent.MouseButtonRelease and ev.button() == Qt.LeftButton and ev.modifiers() & Qt.ControlModifier:
            z = self.znak_pod(ev.position().toPoint())
            if z:
                QDesktopServices.openUrl(QUrl(kraje.adres_qrz(z)))
                return True
        return False
