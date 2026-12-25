"""„ZGŁOŚ PROBLEM” W OKNIE Qt (13.12) — raport jak w 0.9.x, okienko z raport.ui.

Zawartość raportu bez zmian (tools/aplikacja._zbuduj_raport): ZIP z raport.json,
nagraniem FLAC (ostatnie RAPORT_MIN min sesji), sesją i dziennikiem — ten sam
układ czyta tools/zgloszenia.py. Temat stały, bez polskich znaków
(„[CW-DECODER] RAPORT znak wersja”): filtr w Thunderbirdzie i skrypt zgłoszeń.

Dwie drogi wysyłki, jak 0.9.x (operator 24.10, Firefox: „mail się nie
otwiera, powstaje tylko zip”): program pocztowy przez Simple MAPI, a dla poczty
w przeglądarce adres, temat i plik do skopiowania. Jeden raport = jedna
wiadomość: przycisk „Wyślij pocztą” gaśnie po kliknięciu (25.10: kilka
kliknięć = kilka okien z tą samą treścią).
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QFile, QObject, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QDialog, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QStackedWidget)

from tools.gui.jezyk import tr
from tools.gui.ustawienia import katalog, ustawienia

UI = Path(__file__).with_name("raport.ui")


class _Most(QObject):
    gotowe = Signal(object)


def zglos(dek) -> None:
    """Przycisk „Zgłoś problem” w oknie dekodera."""
    sesja = dek.odbior.sesja
    if not sesja:
        u = ustawienia()
        tekst = (tr("Raport bierze nagranie z bieżącej sesji odbioru z wejścia (radio, mikrofon) — demo "
                    "i nagrania z pliku nie są zapisywane. Wybierz wejście na zakładce Źródło, poczekaj, "
                    "aż problem się pokaże, i wtedy zgłoś.") if u.value("aplikacja/zapis", True, type=bool) else
                 tr("Zapis sesji jest wyłączony — włącz go w Ustawieniach i nagraj problem jeszcze raz."))
        QMessageBox.information(dek.okno, tr("Zgłoś problem z dekodowaniem"), tekst)
        return
    # Odwołanie musi zostać (22.12, 0.10.2: „Utwórz raport” nie działał): sygnały Qt
    # trzymają metody obiektu słabo, więc bez niego Python kasował OknoRaportu zaraz
    # po show() — samo okno żyło dalej, „Anuluj” działał, a „Utwórz raport” nic.
    dek.okno_raportu = OknoRaportu(dek, Path(sesja))
    dek.okno_raportu.okno.finished.connect(lambda _=0: setattr(dek, "okno_raportu", None))
    dek.okno_raportu.okno.show()


class OknoRaportu:
    def __init__(self, dek, sesja: Path):
        from tools import radia
        from tools.aplikacja import RAPORT_MIN
        self.dek, self.sesja = dek, sesja
        f = QFile(str(UI)); f.open(QFile.ReadOnly)
        self.okno: QDialog = QUiLoader().load(f, dek.okno); f.close()
        o, u = self.okno, ustawienia()
        self.w = lambda typ, n: o.findChild(typ, n)          # noqa: E731
        lbl = self.w(QLabel, "lblWstep")
        lbl.setText(lbl.text().replace("{m}", str(RAPORT_MIN)))
        self.w(QLineEdit, "edtZnakR").setText(str(u.value("aplikacja/znak", "") or ""))
        # radio z listy (tools/radia.py, operator 03.11): wybór nie ma literówek;
        # zapamiętany — kolejny raport z tego samego radia bez klikania
        cp, cm = self.w(QComboBox, "cmbProducent"), self.w(QComboBox, "cmbModel")
        cp.addItems([""] + radia.producenci())
        cp.setCurrentText(str(u.value("aplikacja/radio_producent", "") or ""))

        def modele(_=None):
            stary = cm.currentText()
            cm.clear()
            cm.addItems([""] + radia.modele(cp.currentText()))
            # model spoza listy nowego producenta znika (został po poprzednim)
            cm.setCurrentText(stary if not stary or radia.na_liscie(cp.currentText(), stary) else "")
        modele()
        cm.setCurrentText(str(u.value("aplikacja/radio_model", "") or ""))
        cp.currentTextChanged.connect(modele)
        self.w(QAbstractButton, "btnAnuluj").clicked.connect(o.reject)
        self.w(QAbstractButton, "btnZamknij").clicked.connect(o.accept)
        self.w(QAbstractButton, "btnUtworz").clicked.connect(self.utworz)
        self.most = _Most()
        self.most.gotowe.connect(self._gotowe)

    def utworz(self):
        from tools.aplikacja import _zbuduj_raport
        from tools.gui import jezyk
        u = ustawienia()
        znak = self.w(QLineEdit, "edtZnakR").text().strip().upper()
        radio = {"producent": self.w(QComboBox, "cmbProducent").currentText().strip(),
                 "model": self.w(QComboBox, "cmbModel").currentText().strip()}
        nadane = self.w(QLineEdit, "edtNadane").text().strip()
        self.uwagi = self.w(QPlainTextEdit, "txtUwagi").toPlainText().strip()
        u.setValue("aplikacja/znak", znak)
        u.setValue("aplikacja/radio_producent", radio["producent"])
        u.setValue("aplikacja/radio_model", radio["model"])
        self.znak = znak
        # wartości z domyślnymi jak cfg_karty (odbior.py) — puste pole w raporcie
        # znaczyłoby „nie wiadomo”, a dekoder pracował na domyślnej
        ust = {"okno": "Qt", "karta": u.value("aplikacja/karta", ""),
               "civ": u.value("aplikacja/civ", False, type=bool), "port": u.value("aplikacja/port", ""),
               "baud": int(u.value("aplikacja/baud", 115200) or 115200), "ton": u.value("aplikacja/ton", ""),
               "zapis": u.value("aplikacja/zapis", True, type=bool), "takt": u.value("aplikacja/takt", True, type=bool),
               "trzaski": u.value("aplikacja/trzaski", True, type=bool),
               "filtr": u.value("aplikacja/filtr", True, type=bool),
               "imie": u.value("aplikacja/imie", "")}
        stan = {**self.dek.odbior.stan_okna, "prog_blokady_db": float(self.dek.odbior.prog.value)}
        jez = u.value("aplikacja/jezyk", "") or jezyk.systemowy()
        b = self.w(QAbstractButton, "btnUtworz")
        b.setEnabled(False)
        b.setText(tr("Tworzę raport…"))

        def licz():
            try:      # FLAC z 15 min to kilka sekund — w tle, okno nie staje
                wyn = _zbuduj_raport(self.sesja, znak, nadane, self.uwagi, ust, stan, radio,
                                     katalog=katalog(), jezyk=jez)
            except Exception as e:                      # awaria ma sama mówić, co się stało
                wyn = e
            self.most.gotowe.emit(wyn)
        threading.Thread(target=licz, daemon=True).start()

    def _gotowe(self, wyn):
        from tools.aplikacja import KONTAKT_EMAIL, WERSJA_APLIKACJI
        if isinstance(wyn, Exception):
            print(f"raport: {wyn!r}", flush=True)
            QMessageBox.critical(self.okno, tr("Zgłoś problem z dekodowaniem"),
                                 tr("Raportu nie udało się utworzyć: {b}").format(b=repr(wyn)))
            b = self.w(QAbstractButton, "btnUtworz")
            b.setEnabled(True); b.setText(tr("Utwórz raport"))
            return
        plik: Path = wyn
        print(f"raport: {plik}", flush=True)
        temat = f"[CW-DECODER] RAPORT {self.znak or '-'} {WERSJA_APLIKACJI}"
        tresc = tr("Raport z Dekodera CW w załączniku ({plik}).").format(plik=plik.name) + "\n\n" + self.uwagi + "\n"
        for n, v in (("edtAdres", KONTAKT_EMAIL), ("edtTemat", temat), ("edtPlik", str(plik))):
            self.w(QLineEdit, n).setText(v)
        for n, pole in (("btnKopiujAdres", "edtAdres"), ("btnKopiujTemat", "edtTemat"), ("btnKopiujPlik", "edtPlik")):
            self.w(QAbstractButton, n).clicked.connect(
                lambda _=False, p=pole: QApplication.clipboard().setText(self.w(QLineEdit, p).text()))
        self.w(QAbstractButton, "btnPokazPlik").clicked.connect(lambda: _pokaz_plik(plik))
        wy = self.w(QAbstractButton, "btnWyslij")
        if not KONTAKT_EMAIL:
            wy.setEnabled(False)
        wy.clicked.connect(lambda: self._wyslij(KONTAKT_EMAIL, temat, tresc, plik))
        st = self.w(QStackedWidget, "strony")
        st.setCurrentIndex(1)
        # stos liczy wysokość z NAJWYŻSZEJ strony (sprawdzone 13.12: polityka
        # rozmiaru nie pomaga) — formularz już niepotrzebny, wychodzi ze stosu
        from PySide6.QtWidgets import QWidget
        st.removeWidget(self.okno.findChild(QWidget, "stronaFormularz"))
        from PySide6.QtCore import QTimer       # po przeliczeniu układu, nie przed
        QTimer.singleShot(0, lambda: self.okno.resize(self.okno.width(), self.okno.sizeHint().height()))

    def _wyslij(self, adres: str, temat: str, tresc: str, plik: Path):
        from tools.aplikacja import _mapi_wyslij
        self.w(QAbstractButton, "btnWyslij").setEnabled(False)

        def w_tle():
            ok = sys.platform == "win32" and _mapi_wyslij(adres, temat, tresc, plik)
            if not ok:          # bez programu pocztowego: mailto (bez załącznika — plik ręcznie)
                import urllib.parse
                QDesktopServices.openUrl(QUrl(f"mailto:{adres}?subject={urllib.parse.quote(temat)}"
                                              f"&body={urllib.parse.quote(tresc)}"))
        threading.Thread(target=w_tle, daemon=True).start()


def _pokaz_plik(plik: Path) -> None:
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(plik)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(plik.parent)))
