"""DEKODER CW — okno Qt (08.11): odbiór na żywo i odczyt plików.

Zakładki: „Odbiór" (widok sygnału, tekst), „Źródło" (skąd dekodować — jedno
naraz: wejście dźwiękowe albo nagranie odtwarzane jak z radia), „Ustawienia"
(CI-V, ton, zapis sesji). Dekoder na żywo (tools/gui/odbior.py, ten sam co
w aplikacji 0.9.x, w osobnym procesie) działa od startu bez przerwy — demo
albo wejście z ustawienia.ini (operator 18.12). „Otwórz plik…" — cały plik
naraz (tools/gui/analiza.py), odbiór w tle trwa; tekst do skopiowania
(dla SN2HQ: WAV z zawodów -> tekst).

    python -m tools.gui.dekoder [PLIK.wav]
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QFile, QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QFileDialog, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMenu,
                               QStatusBar, QTabWidget, QTextEdit, QToolButton, QWidget)

from dsp import config as C
from tools.gui.analiza import WEJ_ZAKRES_DB, _prazki, hz_mel
from tools.gui import jezyk
from tools.gui.jezyk import tr
from tools.gui.dymek import DymekZnaku
from tools.gui.odbior import Odbior, cfg_karty
from tools.gui.pas import Pas
from tools.gui.podglad import UI, polacz_lupe, wstaw
from tools.gui.ustawienia import katalog, karty, porty_com, ustawienia
from tools.gui.widok_sygnalu import WidokSygnalu


class _Most(QObject):
    """Wynik z wątku liczącego do wątku okna (Qt rysuje tylko w swoim)."""
    gotowe = Signal(object, object, float)
    nowa_wersja = Signal(str, str)


class Dekoder:
    def __init__(self, auto: bool = True):
        """auto: od razu odbiór ze źródła z ustawienia.ini i powrót do niego po
        nagraniu „jak z radia”; --proba wyłącza (czyta tylko swoje nagranie)."""
        self.auto = auto
        self.gotowy = False                      # źródło łączy się dopiero po zbudowaniu okna
        self.karta_odbioru = None                # źródło, z którym dekoder połączony
        self.poprzednie = None                   # źródło sprzed nagrania „jak z radia”
        f = QFile(str(UI)); f.open(QFile.ReadOnly)
        self.okno = QUiLoader().load(f); f.close()
        db = (C.DB_MIN, C.DB_MAX)
        hz = _prazki()[2]
        # nazwy pasów to klucze (kod, ustawienia.ini), etykiety w języku okna
        pasy = ([
            # skala od tła (analiza.skala_wejscia): góra = WEJ_ZAKRES_DB ponad dół skali
            ("wejście", "obraz", hz.size, 3, {"hz": hz, "db": (0.0, WEJ_ZAKRES_DB),
                                                "etykieta": tr("wejście")}),
            ("po obróbce", "obraz", hz.size, 3, {"hz": hz, "db": db, "etykieta": tr("po obróbce")}),
            ("oczami sieci", "obraz", C.N_MELS, 2, {"hz": hz_mel(), "db": db, "etykieta": tr("oczami sieci")}),
            ("P(klucz)", "przebieg", 0, 1, {"etykieta": tr("P(klucz)")}),
            ("regenerat", "przebieg", 0, 1, {"kolor": "#7cf0a0", "odchylki": True, "etykieta": tr("regenerat")})])
        self.widok = wstaw(self.okno, "ramkaWidokSygnalu", WidokSygnalu(pasy))
        # niewidoczny bliźniak: plik na ekranie, a tu dalej zbiera się obraz
        # odbioru (operator 18.12: dekodujemy zawsze; po pliku powrót bez dziury)
        self.cien = WidokSygnalu(pasy)
        self.widok._po_nazwie["po obróbce"].opis = tr("(ton przestrojony na 750 Hz)")
        polacz_lupe(self.okno, self.widok)
        self._menu_pasow()
        self.tekst = self.okno.findChild(QTextEdit, "txtOdczyt")
        self.stan = self.okno.findChild(QLabel, "lblStan")
        self.pasek = self.okno.findChild(QStatusBar, "pasekStanu")
        # czego dekoder słucha, stale na pasku stanu (operator 24.12: S-metr szedł
        # z radia przez CI-V, a dźwięk z mikrofonu komputera i nic tego nie mówiło).
        # Stały widżet: opis pliku (showMessage) go nie zasłania.
        self.lbl_wejscie = QLabel()
        self.pasek.addPermanentWidget(self.lbl_wejscie)
        self.btn = self.okno.findChild(QAbstractButton, "btnOtworz")
        self.btn.clicked.connect(self.wybierz)
        # pas pod oknem (0.10.2, wizja operatora 20.12): próg na widmie, S-metr zegar, RST
        self.pas = wstaw(self.okno, "ramkaPas", Pas())
        self.smetr = self.pas.smetr
        self.odbior = Odbior(self)
        self._pasek_tekstu()
        self.dymek = DymekZnaku(self.tekst)
        self._zakladka_ustawien()
        self._zakladka_zrodla()
        self._prog_blokady()
        self._pamiec_okna()
        from tools.gui import raport
        self.okno.findChild(QAbstractButton, "btnZglos").clicked.connect(lambda: raport.zglos(self))
        self.most = _Most()
        self.most.gotowe.connect(self.pokaz)
        self._wersja()
        self._zegar()
        self.siec = None
        self.zrodlo = None                       # ostatni plik: podpowiedź nazwy przy zapisie
        self.stan.setText("")
        self._pokaz_wejscie()
        self.gotowy = True
        if auto:
            self._wypelnij()                     # zaznacza źródło z ini i od razu je słucha

    def _zegar(self):
        """Zegar komputera na formularzu (operator 19.12): nagranie kamerą ekranu
        i radia obok — godzina w kadrze zgrywa film z plikiem sesji
        (sesja_RRRRMMDD_GGMMSS.wav) bez szukania zegara Windows w rogu ekranu."""
        from PySide6.QtCore import QTimer
        lbl = self.okno.findChild(QLabel, "lblZegar")
        lbl.setStyleSheet("QLabel#lblZegar { font-family: Consolas, monospace; font-size: 12pt; "
                          "font-weight: bold; color: #303438; border: 1px solid #b8bcc2; "
                          "border-radius: 4px; padding: 2px 8px; background: #f2f3f5; }")
        t = QTimer(self.okno)

        def tik():
            lbl.setText(time.strftime("%H:%M:%S"))
            t.start(1000 - int(time.time() * 1000) % 1000 + 5)   # równo z sekundą, bez dryfu
        t.setSingleShot(True)
        t.timeout.connect(tik)
        tik()

    def _wersja(self):
        """Pole z numerem wersji przy zakładkach (link do wydań) i — gdy włączone
        w Ustawieniach — pytanie GitHuba o nowszą w tle. Nowsza: to samo pole
        czerwonymi grubymi literami „Dostępna nowa wersja” (operator 18.12,
        zamiast czerwonego paska nad zakładkami z 13.12 — mniej krzykliwie,
        a wciąż widać). Sprawdzanie jak w 0.9.x (aplikacja.sprawdz_wersje:
        latest.json z wydania — licznik pobrań mówi, ile razy program ruszał)."""
        import os
        from tools.aplikacja import REPO, WERSJA_APLIKACJI, sprawdz_wersje
        lbl = self.okno.findChild(QLabel, "lblWersja")
        lbl.setOpenExternalLinks(True)
        pole = ("QLabel#lblWersja {{ border: 1px solid {r}; border-radius: 4px; padding: 3px 10px; "
                "background: {t}; }}")

        def ustaw(tekst: str, adres: str, kolor: str, ramka: str, tlo: str, gruby: bool):
            lbl.setStyleSheet(pole.format(r=ramka, t=tlo))
            lbl.setText(f'<a href="{adres}" style="color:{kolor}; text-decoration:none; '
                        f'font-weight:{"bold" if gruby else "normal"}">{tekst}</a>')
        ustaw(tr("wersja {w}").format(w=WERSJA_APLIKACJI), f"https://github.com/{REPO}/releases",
              "#5a6068", "#b8bcc2", "#f2f3f5", False)

        def pokaz(nowa: str, adres: str):
            ustaw(tr("Dostępna nowa wersja {nowa}").format(nowa=nowa),
                  adres or f"https://github.com/{REPO}/releases", "#c62828", "#c62828", "#fff1f1", True)
            lbl.setToolTip(tr("Masz wersję {stara}. Kliknij — strona pobierania.").format(stara=WERSJA_APLIKACJI))
        self.most.nowa_wersja.connect(pokaz)
        test = os.environ.get("DEKODER_TEST_NOWA_WERSJA")      # zrzuty i testy bez GitHuba
        if test:
            self.most.nowa_wersja.emit(test, "")
            return
        if not ustawienia().value("aplikacja/aktualizacje", True, type=bool):
            return

        def pytaj():
            try:
                w = sprawdz_wersje()
            except Exception:              # bez sieci: cicho, jak 0.9.x
                return
            if w:
                self.most.nowa_wersja.emit(w[0], w[1])
        threading.Thread(target=pytaj, daemon=True).start()

    def _pasek_tekstu(self):
        """Pasek obok tekstu (operator 08.11): czcionka +/-, wyczyść, kopiuj,
        zapisz. Wielkość czcionki zapamiętana jak wybór pasów."""
        ust = ustawienia()
        t = self.tekst

        def czcionka(pt: float):
            f = t.font()
            f.setPointSizeF(float(np.clip(pt, 6, 72)))
            t.setFont(f)
            ust.setValue("tekst/punkty", f.pointSizeF())

        czcionka(ust.value("tekst/punkty", 12.0, type=float))
        b = lambda n: self.okno.findChild(QAbstractButton, n)    # noqa: E731
        b("btnCzcionkaWieksza").clicked.connect(lambda: czcionka(t.font().pointSizeF() * 1.15))
        b("btnCzcionkaMniejsza").clicked.connect(lambda: czcionka(t.font().pointSizeF() / 1.15))
        b("btnWyczysc").clicked.connect(lambda: self.odbior.wyczysc_tekst())
        b("btnKopiuj").clicked.connect(self.kopiuj)
        b("btnZapisz").clicked.connect(self.zapisz)

    def kopiuj(self):
        """Zaznaczenie, a bez zaznaczenia cały tekst; do schowka idzie też
        wersja z kolorami (wklejona do Worda czy Thunderbirda zostaje kolorowa)."""
        from PySide6.QtCore import QMimeData
        c = self.tekst.textCursor()
        m = QMimeData()
        if c.hasSelection():
            m.setText(c.selectedText().replace(" ", "\n"))
            m.setHtml(c.selection().toHtml())
        else:
            m.setText(self.tekst.toPlainText())
            m.setHtml(self.tekst.toHtml())
        QApplication.clipboard().setMimeData(m)
        self.pasek.showMessage(tr("Skopiowane do schowka"), 3000)

    def zapisz(self):
        """HTML zamiast RTF: Qt zapisuje go sam, z kolorami, a otwiera go każda
        przeglądarka, Word i LibreOffice — bez żadnych dodatkowych narzędzi."""
        domyslna = str(Path(self.zrodlo).with_suffix(".html")) if self.zrodlo else tr("odczyt") + ".html"
        p, filtr = QFileDialog.getSaveFileName(self.okno, tr("Zapisz odczyt"), domyslna,
                                               tr("HTML z kolorami") + " (*.html);;" + tr("Zwykły tekst") + " (*.txt)")
        if not p:
            return
        p = Path(p)
        if "*.txt" in filtr:
            p.with_suffix(".txt").write_text(self.tekst.toPlainText(), encoding="utf-8")
        else:
            p.with_suffix(".html").write_text(self.tekst.toHtml(), encoding="utf-8")
        self.pasek.showMessage(tr("Zapisane: {p}").format(p=p), 5000)

    def _zakladka_ustawien(self):
        """Zakładka „Ustawienia" zamiast okienka startowego aplikacji 0.9.x
        (operator 08.11). Te same pola pod tymi samymi nazwami (aplikacja/...),
        zapis od razu po zmianie. Karta zapamiętana NAZWĄ z API, nie numerem:
        Windows przenumerowuje karty po przepięciu USB (23.10: 15 -> 18 -> 20).
        Radio na żywo jeszcze w starej aplikacji — tu pola już czekają."""
        u = ustawienia()
        o = self.okno
        k = katalog()
        o.findChild(QLineEdit, "edtKatalog").setText(str(k))
        o.findChild(QAbstractButton, "btnKatalogOtworz").clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(k))))
        zap = lambda klucz: (lambda v: u.setValue(f"aplikacja/{klucz}", v))   # noqa: E731
        for nazwa, klucz, dom in (("chkCiv", "civ", False), ("chkZapis", "zapis", True),
                                  ("chkAktualizacje", "aktualizacje", True),
                                  ("chkTakt", "takt", True), ("chkFiltr", "filtr", True),
                                  ("chkTrzaski", "trzaski", True)):
            c = o.findChild(QAbstractButton, nazwa)
            c.setChecked(u.value(f"aplikacja/{klucz}", dom, type=bool))
            c.toggled.connect(zap(klucz))
        o.findChild(QAbstractButton, "chkFiltr").toggled.connect(
            lambda v: setattr(self.odbior.filtr, "value", int(v)))
        from tools.gui.odbior import opis_smetra
        o.findChild(QAbstractButton, "chkCiv").toggled.connect(
            lambda _v: None if self.odbior.smetr is not None else opis_smetra(self.smetr))
        opis_smetra(self.smetr)
        cp = o.findChild(QComboBox, "cmbPort")
        porty = porty_com()
        cp.addItems(porty)
        cp.setCurrentText(u.value("aplikacja/port", porty[0] if porty else ""))
        cp.currentTextChanged.connect(zap("port"))
        cb = o.findChild(QComboBox, "cmbBaud")
        cb.setCurrentText(str(u.value("aplikacja/baud", 115200)))
        cb.currentTextChanged.connect(lambda v: u.setValue("aplikacja/baud", int(v or 115200)))
        et = o.findChild(QLineEdit, "edtTon")
        ton = u.value("aplikacja/ton", None)
        et.setText("" if ton in (None, "", "None") else f"{float(ton):g}")

        def ton_zmiana():
            try:
                v = float(et.text().replace(",", ".")) if et.text().strip() else None
            except ValueError:
                v = None
            u.setValue("aplikacja/ton", v if v else "")
        et.editingFinished.connect(ton_zmiana)

        # 13.12: znak operatora (echo słownika, zgłoszenia), język, słownik osobisty
        ez = o.findChild(QLineEdit, "edtZnak")
        ez.setText(str(u.value("aplikacja/znak", "") or ""))
        ez.editingFinished.connect(lambda: (ez.setText(ez.text().strip().upper()),
                                            u.setValue("aplikacja/znak", ez.text())))
        from tools.gui.odbior import imie_operatora
        ei = o.findChild(QLineEdit, "edtImie")
        ei.setText(str(u.value("aplikacja/imie", "") or ""))
        ei.editingFinished.connect(lambda: (ei.setText(ei.text().strip().upper()),
                                            u.setValue("aplikacja/imie", ei.text()), imie_operatora()))
        imie_operatora()
        cj = o.findChild(QComboBox, "cmbJezyk")
        for kod in jezyk.dostepne():
            cj.addItem(jezyk.NAZWY.get(kod, kod), kod)
        cj.setCurrentIndex(max(0, cj.findData(u.value("aplikacja/jezyk", "") or jezyk.systemowy())))

        def jezyk_zmiana(_i):
            u.setValue("aplikacja/jezyk", cj.currentData())
            self.pasek.showMessage(tr("Język zmieni się po ponownym uruchomieniu programu"), 8000)
        cj.currentIndexChanged.connect(jezyk_zmiana)
        o.findChild(QAbstractButton, "btnSlownik").clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(slownik_osobisty()))))

    PLIK_JAK_RADIO = "__plik__"
    DEMO = "__demo__"

    def _zakladka_zrodla(self):
        """Źródło do wyboru z listy (operator 08.11) — jedno naraz. Karta
        zapamiętana NAZWĄ z API, nie numerem: Windows przenumerowuje karty
        po przepięciu USB (23.10: 15 -> 18 -> 20).

        18.12 (operator): dekodujemy ZAWSZE — od uruchomienia programu ze
        źródła z ustawienia.ini, pierwsze uruchomienie: demo (syntetyczne CW
        w kółko, tools/gui/demo.py). Kliknięcie innej pozycji = od razu odbiór
        z niej. Bez przycisków Słuchaj / Rozłącz."""
        u, o = ustawienia(), self.okno
        self.lista = o.findChild(QListWidget, "lstZrodla")
        opis = o.findChild(QLabel, "lblZrodloOpis")
        self._wypelniam = False
        self._znane = None                       # nazwy wejść przy ostatnim odświeżeniu

        def wypelnij(od_nowa: bool = True):
            # Tylko WASAPI (operator 16.12): ta sama lista co w ustawieniach
            # dźwięku Windows. Pełna lista PortAudio u operatora: 11 pozycji dla
            # 2 wejść — każde przez MME, DirectSound, WASAPI i WDM-KS, do tego
            # gniazda WDM-KS, których Windows nie pokazuje jako wejść.
            self._wypelniam = True
            self.lista.clear()
            nazwy = [n for _, n in karty(od_nowa) if n.endswith("WASAPI")]
            nowe = [n for n in nazwy if self._znane is not None and n not in self._znane]
            znikly = [n for n in (self._znane or []) if n not in nazwy]
            self._znane = nazwy
            if nowe or znikly:                   # użytkownik ma zobaczyć, że program zauważył
                self.pasek.showMessage("   ".join(
                    [tr("Nowe wejście dźwięku: {n}").format(n=n.rsplit(" — ", 1)[0]) for n in nowe] +
                    [tr("Odłączone wejście dźwięku: {n}").format(n=n.rsplit(" — ", 1)[0]) for n in znikly]), 15000)
            it = QListWidgetItem("🎛  " + tr("Demo — syntetyczne CW w kółko, bez radia"))
            it.setData(Qt.UserRole, self.DEMO)
            self.lista.addItem(it)
            for n in nazwy:
                # na liście sama nazwa jak w Windows (operator 17.12: użytkownik
                # nie zna podsystemów dźwięku); pełna „nazwa — API” w ustawieniach
                it = QListWidgetItem(("📻  " if "USB Audio" in n else "🎤  ") + n.rsplit(" — ", 1)[0])
                it.setData(Qt.UserRole, n)
                self.lista.addItem(it)
            it = QListWidgetItem("📼  " + tr("Nagranie odtwarzane jak z radia (tempo na zakładce Odbiór)…"))
            it.setData(Qt.UserRole, self.PLIK_JAK_RADIO)
            self.lista.addItem(it)
            pam = u.value("aplikacja/karta", "") or self.DEMO
            # wybór z 0.9.x / 0.10.0 przez MME itp. -> to samo wejście przez WASAPI;
            # MME obcina nazwy do 31 znaków, stąd porównanie początku
            rdzen = pam.rsplit(" — ", 1)[0]
            pam = next((n for n in nazwy if rdzen and n.rsplit(" — ", 1)[0].startswith(rdzen)), pam)
            # zapamiętanego wejścia nie ma (radio wyłączone): radio USB, jeśli jest,
            # inaczej demo — nie mikrofon komputera (18.12: operator „odbierał”
            # mikrofonem Realtek, myśląc, że to radio). ini się nie zmienia —
            # po włączeniu radia i „Odśwież listę” wraca zapamiętane.
            cel = pam if pam in nazwy + [self.DEMO] else next((n for n in nazwy if "USB Audio" in n), self.DEMO)
            for i in range(self.lista.count()):
                if self.lista.item(i).data(Qt.UserRole) == cel:
                    self.lista.setCurrentRow(i)
            self._wypelniam = False
            zmiana(samo=True)

        def zmiana(samo: bool = False):
            """samo: lista odświeżona (start, przycisk, podłączenie USB) — przełączać
            tylko, gdy źródło się zmieniło, i nie zdejmować pliku z ekranu."""
            it = self.lista.currentItem()
            if it is None or self._wypelniam:
                return
            n = it.data(Qt.UserRole)
            if n == self.PLIK_JAK_RADIO:
                opis.setText(tr("Program zapyta o plik; nagranie idzie przez dekoder na żywo jak dźwięk "
                                "z radia, po końcu nagrania odbiór wraca do poprzedniego źródła."))
            elif n == self.DEMO:
                opis.setText(tr("Demo: nagranie wygenerowane w programie (CW 20 WPM w szumie, S/N 3 dB) "
                                "leci w kółko — tak wygląda odbiór, zanim podłączysz radio."))
            else:
                opis.setText(tr("Wejście: {n}. Radio przez USB to zwykle „USB Audio …”. "
                                "Program tylko słucha — nic do radia nie wysyła.").format(n=n.rsplit(" — ", 1)[0]))
            if n != self.PLIK_JAK_RADIO and self.lista.hasFocus():
                u.setValue("aplikacja/karta", n)        # tylko wybór użytkownika, nie zastępstwo
            if samo:
                if self.gotowy and n != self.PLIK_JAK_RADIO and (n != self.karta_odbioru or not self.odbior.dziala) \
                        and self.karta_odbioru != self.PLIK_JAK_RADIO:
                    self.polacz(n)
            elif self.gotowy and (n != self.karta_odbioru or self.widok.plik or not self.odbior.dziala):
                self.polacz(n)

        self.lista.currentItemChanged.connect(lambda *_: zmiana())
        self._wypelnij = wypelnij
        o.findChild(QAbstractButton, "btnOdswiezZrodla").clicked.connect(lambda *_: wypelnij())
        self._sluchaj_urzadzen(wypelnij)
        # przycisk u góry zakładki Odbiór: tylko przy pliku na ekranie — powrót do odbioru
        self.btn_powrot = o.findChild(QAbstractButton, "btnRadio")
        self.btn_powrot.clicked.connect(lambda *_: self.powrot())
        self.btn_powrot.hide()

    def _sluchaj_urzadzen(self, wypelnij) -> None:
        """Podłączenie / odłączenie urządzenia -> lista źródeł sama się odświeża
        (operator 19.12: użytkownik wpina radio USB i nie wie, że trzeba kliknąć
        „Odśwież listę”). Windows rozsyła do okien WM_DEVICECHANGE; wejście
        dźwięku (endpoint) powstaje chwilę po samym urządzeniu USB, a jedno
        wpięcie daje serię komunikatów — stąd odczekanie 1,5 s od ostatniego
        i drugie sprawdzenie po 5 s. Zapamiętane wejście, które się pojawiło
        (radio włączone po starcie programu), od razu przejmuje odbiór."""
        if sys.platform != "win32":
            return
        import ctypes.wintypes
        from PySide6.QtCore import QAbstractNativeEventFilter, QTimer
        WM_DEVICECHANGE, DBT_ZMIANY = 0x0219, (0x0007, 0x8000, 0x8004)   # DEVNODES_CHANGED, ARRIVAL, REMOVECOMPLETE
        raz, dwa = QTimer(), QTimer()
        for t, ms in ((raz, 1500), (dwa, 5000)):
            t.setSingleShot(True)
            t.setInterval(ms)
            t.timeout.connect(lambda: wypelnij())

        class Filtr(QAbstractNativeEventFilter):
            def nativeEventFilter(s, typ, wiad):
                if typ == b"windows_generic_MSG":
                    m = ctypes.wintypes.MSG.from_address(int(wiad))
                    if m.message == WM_DEVICECHANGE and m.wParam in DBT_ZMIANY:
                        raz.start(); dwa.start()
                return False, 0
        self._filtr_urzadzen = (Filtr(), raz, dwa)            # żyją razem z oknem
        QApplication.instance().installNativeEventFilter(self._filtr_urzadzen[0])

    def _prog_blokady(self):
        """Kreska progu na widmie -> wspólna wartość z procesem dekodera; zapamiętana.
        Operator ciągnie liniowo w %, do dekodera idą dB dopiero po puszczeniu
        myszy (decyzja 20.12) — pas.ProgNaWidmie.progZmieniony."""
        u = ustawienia()

        def zmiana(db: float):
            self.odbior.prog.value = float(db)
            # Zapis w całych dB: 0.10.1 i starsze czytają to pole przez int() i na
            # ułamku nie wstają (operator 22.12, 0.10.1 po 0.10.2: „invalid literal
            # for int() … 16.5957”). Wszystkie wersje mają jeden plik ustawień.
            u.setValue("okno/prog_blokady", int(round(db)))
        self.pas.prog.progZmieniony.connect(zmiana)
        db = float(u.value("okno/prog_blokady", 0.0))
        self.pas.prog.ustaw_prog_db(db)
        zmiana(db)

    def polacz(self, n: str | None = None, plik: str | None = None):
        """Dekoder na źródło n (pozycja listy). Poprzedni odbiór się kończy,
        plik na ekranie znika. plik — nagranie bez pytania (testy, --proba)."""
        u = ustawienia()
        if n is None:
            it = self.lista.currentItem()
            n = it.data(Qt.UserRole) if it is not None else self.DEMO
        if isinstance(plik, str):
            n = self.PLIK_JAK_RADIO
        if n == self.PLIK_JAK_RADIO:
            p = plik if isinstance(plik, str) else QFileDialog.getOpenFileName(
                self.okno, tr("Nagranie odtwarzane jak z radia"),
                u.value("okno/folder_plikow", str(katalog() / "sesje")),
                tr("Dźwięk") + " (*.wav *.flac);;" + tr("Wszystkie") + " (*)")[0]
            if not p:                            # rezygnacja: z powrotem poprzednie źródło
                self._zaznacz(self.karta_odbioru or self.DEMO)
                return
            u.setValue("okno/folder_plikow", str(Path(p).parent))
            from tools.radio import civ
            tempo = {"1×": 1.0, "2×": 2.0, "4×": 4.0, "max": 0.0}.get(
                self.okno.findChild(QComboBox, "cmbTempo").currentText(), 1.0)
            baza = cfg_karty("plik", u)
            cfg = {**baza, "wav": p, "tempo": tempo, "zapis": False, "z_civ": False,
                   "ton_reczny": civ.ton_z_opisu(Path(p).with_suffix(".txt")) or baza["ton_reczny"]}
            if self.karta_odbioru not in (None, self.PLIK_JAK_RADIO):
                self.poprzednie = self.karta_odbioru
            self.zrodlo = Path(p)
        elif n == self.DEMO:
            from tools.gui import demo
            cfg = {**cfg_karty("plik", u), "wav": str(demo.plik()), "tempo": 1.0, "petla": True,
                   "zapis": False, "z_civ": False, "ton_reczny": None}
            self.zrodlo = None
        else:
            cfg = cfg_karty(n, u)
            self.zrodlo = None
        self.odbior.stop()
        self._bez_pliku()
        self.karta_odbioru = n
        w = self.widok
        w.ustaw_pamiec(120.0)
        w.opis = ""
        for p_ in w.pasma:
            p_.opis = tr("(ton przestrojony na 750 Hz)") if p_.nazwa == "po obróbce" else ""
        w.ustaw_odchylki(np.zeros((0, 2)))
        w.ustaw_na_zywo(True)
        self.odbior.start(cfg)
        if n == self.DEMO:
            pam = u.value("aplikacja/karta", "") or self.DEMO    # zapamiętane wejście, którego nie ma = radio wyłączone
            self._pokaz_wejscie(tr("DEMO – sygnał z programu, nie z radia") if pam == self.DEMO
                                else tr("DEMO – radio niepodłączone"), demo=True)
        else:
            self._pokaz_wejscie(self.zrodlo.name if self.zrodlo else n.rsplit(" — ", 1)[0])
        self.okno.findChild(QTabWidget, "zakladki").setCurrentIndex(0)

    def _pokaz_wejscie(self, nazwa: str = "—", demo: bool = False) -> None:
        """Demo wyróżnione: 25.12 operator przez 20 minut oceniał filtr na demo —
        radio było odłączone, a „Wejście dźwięku: demo” zwykłym drukiem ginęło."""
        self.lbl_wejscie.setText(nazwa if demo else tr("Wejście dźwięku: {n}").format(n=nazwa))
        self.lbl_wejscie.setStyleSheet("font-weight: bold; color: #c62828;" if demo else "")

    def sluchaj(self, plik: str | None = None):
        """Zgodność: --proba i testy (nagranie jak z radia bez pytania)."""
        self.polacz(plik=plik)

    def _zaznacz(self, n: str) -> None:
        for i in range(self.lista.count()):
            if self.lista.item(i).data(Qt.UserRole) == n:
                self.lista.setCurrentRow(i)
                return

    def koniec_odbioru(self):
        """Dekoder skończył sam: koniec nagrania „jak z radia” — odbiór wraca
        do poprzedniego źródła (operator 18.12); błąd karty — zostaje napis."""
        self.widok.ustaw_plynny(False)
        if self.auto and self.karta_odbioru == self.PLIK_JAK_RADIO and not self.odbior.blad:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(1500, lambda: self._zaznacz(self.poprzednie or self.DEMO))
        self.karta_odbioru = None
        self._pokaz_wejscie()                    # nikt nie słucha: kreska, nie stara nazwa

    def _bez_pliku(self) -> None:
        """Plik schodzi z ekranu bez oddawania obrazu (nowy odbiór i tak od zera)."""
        if self.widok.plik:
            self.widok.plik = False
            self.odbior.cel = None
            self.btn_powrot.hide()
            self.pasek.clearMessage()           # opis grzebienia pliku

    def powrot(self):
        """Z pliku do odbioru: obraz zebrany w tym czasie wraca na ekran,
        tekst też — dekodowanie trwało (operator 18.12)."""
        if not self.widok.plik:
            return
        w = self.widok
        w.zamien_dane(self.cien)
        self._bez_pliku()
        w.ustaw_lupe(getattr(self, "_lupa_odbioru", 4.0))
        w.ustaw_na_zywo(True)
        self.odbior.przerysuj_tekst()
        if not self.odbior.dziala:
            self.polacz()

    def _pamiec_okna(self):
        """Położenie i rozmiar okna, lupa, przełączniki nakładek, zakładka —
        przy zamknięciu do ustawienia.ini, przy starcie z powrotem."""
        u, o = ustawienia(), self.okno
        if u.contains("okno/geometria"):
            o.restoreGeometry(u.value("okno/geometria"))
        for n in ("chkZbocza", "chkGrzebien", "chkPrzyciagaj"):
            if u.contains(f"okno/{n}"):
                o.findChild(QAbstractButton, n).setChecked(u.value(f"okno/{n}", True, type=bool))
        if u.contains("okno/lupa_s"):
            self.widok.ustaw_lupe(u.value("okno/lupa_s", 4.0, type=float))

        class _Zamkniecie(QObject):
            def eventFilter(s, obj, ev):
                if ev.type() == QEvent.Close:
                    self.odbior.stop()
                    u.setValue("okno/geometria", o.saveGeometry())
                    for n in ("chkZbocza", "chkGrzebien", "chkPrzyciagaj"):
                        u.setValue(f"okno/{n}", o.findChild(QAbstractButton, n).isChecked())
                    u.setValue("okno/lupa_s", self.widok.widok_s)
                    u.sync()
                return False
        self._filtr = _Zamkniecie()
        o.installEventFilter(self._filtr)

    def _menu_pasow(self):
        """Pasy do wyboru jak w IC-7300 (operator 08.11); wybór w ustawienia.ini,
        więc okno otwiera się tak, jak je zostawiono."""
        ust = ustawienia()
        menu = QMenu(self.okno)
        for p in self.widok.pasma:
            a = menu.addAction(p.etykieta)
            a.setCheckable(True)
            tak = ust.value(f"pasy/{p.nazwa}", True, type=bool)
            a.setChecked(tak)
            self.widok.pokaz_pasmo(p.nazwa, tak)
            a.toggled.connect(lambda v, n=p.nazwa: (self.widok.pokaz_pasmo(n, v),
                                                    ust.setValue(f"pasy/{n}", v)))
        btn = self.okno.findChild(QToolButton, "btnPasy")
        btn.setMenu(menu)
        self._menu = menu                        # Python trzyma menu przy życiu

    def wybierz(self):
        ust = ustawienia()
        start = ust.value("okno/folder_plikow", str(katalog() / "sesje"))
        p, _ = QFileDialog.getOpenFileName(self.okno, tr("Plik do odczytu"), start,
                                           tr("Dźwięk") + " (*.wav *.flac *.ogg);;" + tr("Wszystkie") + " (*)")
        if p:
            ust.setValue("okno/folder_plikow", str(Path(p).parent))
            # przycisk jest na zakładce Źródło (operator 17.12), wynik na Odbiorze
            self.okno.findChild(QTabWidget, "zakladki").setCurrentIndex(0)
            self.otworz(Path(p))

    def otworz(self, sciezka: Path):
        """Cały plik naraz. Odbiór NIE staje (operator 18.12: dekodujemy zawsze):
        jego obraz idzie do self.cien, tekst zbiera się w pamięci; „Wróć do
        odbioru” oddaje jedno i drugie."""
        if not self.widok.plik:
            self._lupa_odbioru = self.widok.widok_s
            self.widok.plik = True
            self.widok.ustaw_na_zywo(False)
            self.widok.zamien_dane(self.cien)
            self.odbior.cel = self.cien
            self.btn_powrot.show()
        self.widok.ustaw_kursory(False)
        self.btn.setEnabled(False)
        self.stan.setText(tr("Liczę: {p}…").format(p=sciezka.name))
        self.tekst.clear()

        def licz():
            t = time.perf_counter()
            try:
                from dsp.siec_numpy import SiecNumpy
                from tools.gui import analiza
                if self.siec is None:
                    self.siec = SiecNumpy(analiza.SIEC)
                r = analiza.analizuj(sciezka, self.siec,
                                     takt=ustawienia().value("aplikacja/takt", True, type=bool),
                                     trzaski=ustawienia().value("aplikacja/trzaski", True, type=bool))
            except Exception as e:                      # awaria ma sama mówić, co się stało
                r = e
            self.most.gotowe.emit(sciezka, r, time.perf_counter() - t)

        threading.Thread(target=licz, daemon=True).start()

    def _tekst_pliku(self, r) -> None:
        """Plik jak odbiór na żywo (15.12): słownik ustawia spacje i zieleni
        znane słowa, echo znaków i własny znak operatora — jak w Odbior._wstaw."""
        from dsp import slownik as SL
        from tools.gui.odbior import wlasny_znak
        if r.get("znaki") and np.isfinite(r["u"]) and r["u"] > 0:
            _wstaw_slowa(self.tekst, SL.koloruj(r["znaki"], r["u"], {}, wlasny_znak()))
        else:
            self.tekst.setPlainText(r["tekst"])

    def pokaz(self, sciezka: Path, r, czas: float):
        self.btn.setEnabled(True)
        if not self.widok.plik:
            # „Wróć do odbioru” w trakcie liczenia (18.12, próba w oknie): wynik
            # nadpisywał obraz odbioru, a odbiór dopisywał się do obrazu pliku
            return
        if isinstance(r, Exception):
            self.stan.setText(tr("Błąd: {b}").format(b=f"{type(r).__name__}: {r}"))
            return
        w = self.widok
        w.ustaw_pamiec(r["dl_s"] + 1)
        w.dodaj("wejście", r["wej"])
        w.dodaj("po obróbce", r["dos"])
        w.dodaj("oczami sieci", r["siec"])
        w.dodaj("P(klucz)", r["p"])
        w.dodaj("regenerat", r["regen"])
        w.dodaj_zeby(r["zeby"]); w.dodaj_zbocza(r["zbocza"])
        o = r["odchylki"]
        w.ustaw_odchylki(o["pary"])
        reg = w._po_nazwie["regenerat"]
        reg.opis = (tr("— zbocza P od regeneratu: rozrzut {r} ms = {ru} u, waga {w} ms ({n} zboczy)").format(
            r=f"{o['rozrzut_ms']:.1f}", ru=f"{o['rozrzut_u']:.2f}", w=f"{o['waga_ms']:+.0f}", n=o["n"])
            if "rozrzut_ms" in o else "")
        wpm = 1.2 / r["u"] if np.isfinite(r["u"]) else float("nan")
        w.opis = f"u {r['u'] * 1000:.0f} ms · {wpm:.0f} WPM · ton {r['ton']:.0f} Hz"
        w.ustaw_lupe(4.0)
        w.ustaw_na_zywo(False)
        w.prawy_s = min(4.0, r["dl_s"])                 # plik czyta się od początku
        w.update()
        self.zrodlo = sciezka
        self._tekst_pliku(r)
        self.stan.setText(tr("{p} — {d} s nagrania, odczyt {c} s").format(
            p=sciezka.name, d=f"{r['dl_s']:.0f}", c=f"{czas:.0f}"))
        okna = r["okna"]
        if okna:
            pew = np.mean([o[3] for o in okna])
            self.pasek.showMessage(tr("grzebień: {n} okien po ~8 s, średnia pewność {p}; "
                                      "lewy: przesuwanie, kółko: lupa, dwuklik: koniec pliku").format(
                n=len(okna), p=f"{pew:.2f}"))


def _wstaw_slowa(tekst, slowa) -> None:
    from PySide6.QtGui import QTextCharFormat, QTextCursor
    from tools.gui.odbior import ZIELONY
    tekst.clear()
    c = QTextCursor(tekst.document())
    zwykly, zielony = QTextCharFormat(), QTextCharFormat()
    zielony.setForeground(ZIELONY)
    for s, znane in slowa:
        c.insertText(s + " ", zielony if znane else zwykly)


def slownik_osobisty() -> Path:
    """slownik_osobisty.txt w folderze nagrań — założony ze wzorem przy
    pierwszym starcie (jak 0.9.x), podpięty do słownika dekodera."""
    from dsp import slownik as SL
    from tools.aplikacja import WZOR_SLOWNIKA
    p = katalog() / "slownik_osobisty.txt"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(WZOR_SLOWNIKA, encoding="utf-8")
    if SL.OSOBISTY != p:
        SL.OSOBISTY = p
        SL.SLOWA = SL._slowa()
    return p


def main() -> None:
    import multiprocessing as mp
    mp.freeze_support()          # exe: procesy dekodera (spawn) uruchamiają ten sam plik
    if getattr(sys, "frozen", False) or "--dziennik" in sys.argv:
        # exe bez konsoli: wyjście i błędy do dziennik.txt w folderze nagrań
        # (24.10: „exe nie działa” i żadnego śladu — awaria ma sama mówić)
        from tools.aplikacja import _dziennik
        _dziennik(katalog())
    if sys.platform == "win32":
        # bez własnego AppUserModelID Windows grupuje okno pod python.exe
        # i na pasku zadań pokazuje ikonę Pythona zamiast naszej
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SQ2BVN.DekoderCW.Qt")
    app = QApplication(sys.argv)
    # język przed wczytaniem okno.ui — QUiLoader tłumaczy przy ładowaniu
    jezyk.zaladuj(app, ustawienia().value("aplikacja/jezyk", "") or jezyk.systemowy())
    slownik_osobisty()
    from tools.aplikacja import _ikona          # ta sama ikona co 0.9.x i instalator
    if (ik := _ikona()) is not None:
        app.setWindowIcon(QIcon(ik))
    arg = [a for a in sys.argv[1:] if a != "--dziennik"]
    d = Dekoder(auto="--proba" not in arg)
    d.okno.show()
    if "--proba" in arg:
        # sprawdzenie exe (13.12, jak --proba w 0.9.x): nagranie przez dekoder
        # na żywo przez N sekund, tekst do dziennika, koniec
        i = arg.index("--proba")
        plik, sek = arg[i + 1], float(arg[i + 2]); del arg[i:i + 3]
        from PySide6.QtCore import QTimer
        QTimer.singleShot(1000, lambda: d.sluchaj(plik))

        def koniec():
            print(f"proba: stan „{d.stan.text()}”; tekst: {d.tekst.toPlainText()!r}", flush=True)
            from dsp import kraje                 # lista prefiksów jest w exe? (dymek bez niej milczy)
            print(f"proba-kraj: {kraje.kraj('LA3WAA', 'en')}", flush=True)
            d.okno.close()
        QTimer.singleShot(int(sek * 1000), koniec)
    if "--zrzut" in arg:
        # test bez patrzenia (13.12): obraz każdej zakładki do PNG i koniec —
        # do oceny wyglądu przez operatora i do sprawdzenia exe
        i = arg.index("--zrzut")
        cel = Path(arg[i + 1]); del arg[i:i + 2]
        cel.mkdir(parents=True, exist_ok=True)
        from PySide6.QtCore import QTimer

        def zrzuty():
            z = d.okno.findChild(QTabWidget, "zakladki")
            for k in range(z.count()):
                z.setCurrentIndex(k)
                app.processEvents()
                d.okno.grab().save(str(cel / f"zakladka_{k}.png"))
            d.okno.close()
        QTimer.singleShot(2500, zrzuty)
    if arg:
        d.otworz(Path(arg[0]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
