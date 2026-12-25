"""ODBIÓR NA ŻYWO W OKNIE Qt — przeniesiony z okienka tkinter (08.11).

Dekoder ten sam co w aplikacji 0.9.x: tools/na_zywo._praca_okna w OSOBNYM
PROCESIE (24.10: w wątku przeliczenia co 2 s zatrzymywały okno), wyniki
przez kolejkę. Z cfg["widok"] proces dokłada kolumny 5 ms dla widoku sygnału
(tools/gui/strumien.py). Tu: start/stop procesu, odbiór kolejki co 50 ms,
tekst (zatwierdzony, słownik na zielono, wstępny szary), pas pod oknem
(tools/gui/pas.py: próg na widmie, S-metr przez CI-V — tylko odczyt, RST).

Logika tekstu jak w na_zywo.okno: końcówka (ostatnie OTWARTE znaków) co krok
rysowana od nowa — słownik może jeszcze przestawić spacje; starsza część
zamrożona na spacji.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import re
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor

from dsp import config as C, zbocza as Z
from tools.gui import analiza as A
from tools.gui.jezyk import komunikat

OTWARTE = 120
ZIELONY, SZARY = QColor("#2f9e4f"), QColor("#8a9099")


class Odbior(QObject):
    def __init__(self, dek):
        super().__init__()
        self.dek = dek
        self.ctx = mp.get_context("spawn")
        self.q = self.ctx.Queue()
        self.prog = self.ctx.Value("d", 0.0)
        self.filtr = self.ctx.Value("b", 1)   # filtr pustych przerw: działa od razu, bez ponownego startu (25.12)
        self.proc = self.stop_ev = None
        self.smetr = None
        self.zn: list = []                    # zatwierdzone znaki (z, od, do)
        self.od = 0                           # od tego znaku końcówka rysowana od nowa
        self.poz_otwarte = 0                  # pozycja w tekście, od której końcówka
        self.u = float("nan")
        self.echo: dict = {}                  # echo znaków dla słownika (dsp/slownik.py)
        self.sesja = None
        self.stan_okna: dict = {}             # do raportu „Zgłoś problem” (jak stan_okna w 0.9.x)
        self.blad = False
        self.cisza = False
        self.cel = None                       # widok, do którego idzie obraz (None: okno)
        self._ost = None                      # ostatni stan kroku — do przerysowania tekstu
        self._hz = A._prazki()[2]                # Hz prążków pasa „wejście” (mini-widmo)
        self.timer = QTimer()
        self.timer.timeout.connect(self._odbierz)
        self.timer.start(50)

    # ------------------------------------------------------------ proces
    @property
    def dziala(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    def start(self, cfg: dict) -> None:
        from tools.na_zywo import _praca_okna
        self.stop()
        self.wyczysc_tekst()
        self.blad = False
        self.cisza = False
        self.stop_ev = self.ctx.Event()
        # nie daemon: dekoder sam ma proces analizy (ProcessPoolExecutor)
        self.filtr.value = int(bool(cfg.get("filtr")))
        self.proc = self.ctx.Process(target=_praca_okna, args=(self.q, self.stop_ev, self.prog,
                                                               {**cfg, "widok": True, "t0": time.time(), "filtr_zywo": self.filtr,
                                                                **_wersja_exe()}))
        self.proc.start()
        self.dek.widok.ustaw_plynny(True)
        if cfg.get("z_civ") and not cfg.get("wav"):
            # port jest jeden: start dekodera czyta przez niego ton i pasmo,
            # więc S-metr rusza z opóźnieniem (jak w okienku tkinter)
            from tools.radio.smetr import SMetr
            self.smetr = SMetr(cfg.get("civ_port") or "COM5", cfg.get("civ_baud") or 115200,
                               opoznienie=10.0).start()

    def stop(self) -> None:
        if self.smetr is not None:
            self.smetr.stop()
            self.smetr = None
        opis_smetra(self.dek.smetr)
        p = self.proc
        if p is None:
            return
        self.stop_ev.set()
        # odbierać dalej: dekoder z pełną kolejką nie skończyłby (sesja niezamknięta)
        koniec = time.monotonic() + 8
        while p.is_alive() and time.monotonic() < koniec:
            self._oproznij()
            p.join(timeout=0.1)
        if p.is_alive():
            print(f"{time.strftime('%H:%M:%S')} dekoder nie skończył w 8 s — zabity", flush=True)
            p.terminate()
        elif p.exitcode:
            print(f"{time.strftime('%H:%M:%S')} dekoder skończył z kodem {p.exitcode}", flush=True)
        self._oproznij()                         # „koniec" też przepada — zegar widoku stop tutaj
        self.proc = None
        self.dek.widok.ustaw_plynny(False)

    def _oproznij(self) -> None:
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    # ------------------------------------------------------------ kolejka
    def _odbierz(self) -> None:
        T = komunikat            # 13.12: teksty przez Qt (tools/gui/jezyk), nie tools/teksty
        ost, koniec = None, None
        try:
            for _ in range(200):                  # nie zawłaszczać okna przy zaległościach
                m = self.q.get_nowait()
                if m[0] == "koniec":
                    # ostatni krok przychodzi w tej samej porcji — napis o końcu
                    # (albo błędzie) ustawiany PO nim, inaczej znikał pod stanem kroku
                    koniec = self.dek.stan.text() if self.blad else T("koniec_pracy")
                    self.dek.koniec_odbioru()
                elif m[0] == "cisza":
                    self.cisza = m[1]
                elif m[0] == "sesja":
                    self.sesja = m[1]
                elif m[0] == "info":
                    self.dek.stan.setText(T(m[1], **m[2]))
                elif m[0] == "blad":
                    self.blad = True
                    self.dek.stan.setText(m[1].strip().splitlines()[-1][:160])
                    self.dek.tekst.append(m[1])
                elif m[0] == "widok":
                    self._widok(m[1])
                elif m[0] == "krok":
                    _, nowe, wst, st, nad, u, _w1, _w2, rst = m
                    self.zn += nowe
                    if np.isfinite(u):
                        self.u = u
                    ost = (wst, st, nad, u, rst)
        except queue.Empty:
            pass
        if ost is not None:
            self._ost = ost
            if self.cel is None:                 # plik na ekranie: tekst zbiera się w zn
                self._pokaz(*ost)
        if self.cisza and self.cel is None:       # po kroku: stan dekodera by go nadpisał
            self.dek.stan.setText(T("brak_dzwieku"))
        if koniec is not None:
            self.dek.stan.setText(koniec)
        if self.smetr is not None:
            self.dek.smetr.sm = self.smetr.stan
            self.dek.smetr.opis = T("smetr_cisza") if self.smetr.blad else T("smetr_czeka")
            self.dek.smetr.update()

    def _widok(self, o: dict) -> None:
        # 17.12–18.12 (operator: „silnik na postoju pracuje dalej”): obraz
        # zawsze do pamięci; „Pomiar” zatrzymuje tylko rysowanie, a przy pliku
        # na ekranie obraz odbioru idzie do widoku ukrytego (dekoder.cien)
        w = self.cel or self.dek.widok
        j0 = o["j0"]
        if o.get("wej") is not None and o["wej"].size and self.cel is None:
            # mini-widmo pasa (pas.py): szczyt kolumn kroku, z u8 skali wejścia na dB
            # nad szumem w filtrze (analiza.skala_wejscia: szum = WEJ_TLO, 40 dB = całość)
            nad = (o["wej"].max(axis=0) / 255.0 - A.WEJ_TLO) * A.WEJ_ZAKRES_DB
            ton = o.get("ton_hz")
            i = int(np.argmin(np.abs(self._hz - ton))) if ton is not None else None
            self.dek.pas.prog.ustaw_widmo(np.maximum(nad, 0.0), i)
        for klucz, nazwa in (("wej", "wejście"), ("dos", "po obróbce"), ("siec", "oczami sieci")):
            if o.get(klucz) is not None:
                w.ustaw(nazwa, j0, o[klucz])
        if "p" in o:
            w.ustaw("P(klucz)", *o["p"])
        n = o.get("nakladki")
        if n:
            w.zastap_znaczniki(n["t_od"], n["zeby"], n["zbocza"], n["pary"])
            h, r = n["regen"]
            od = max(h, int(round(n["t_od"] / (Z.HOP_ZBOCZA / C.SR))))
            w.ustaw("regenerat", od, r[od - h:])
            if "opis" in n:
                w._po_nazwie["regenerat"].opis = komunikat("opis_regeneratu", **n["opis"])
        if np.isfinite(self.u):
            w.opis = f"u {self.u * 1000:.0f} ms · {1.2 / self.u:.0f} WPM"
        if self.cel is None and w.na_zywo and not w.plynnie:   # płynnie: odświeża zegar widoku
            w.update()

    # ------------------------------------------------------------ tekst
    def przerysuj_tekst(self) -> None:
        """Powrót z pliku do odbioru: tekst zebrany w tym czasie na ekran."""
        self.dek.tekst.clear()
        self.od, self.poz_otwarte = 0, 0
        self.echo.clear()
        if self._ost is not None:
            self._pokaz(*self._ost)

    def wyczysc_tekst(self) -> None:
        """Tylko ekran: zapis sesji zostaje pełny."""
        self.dek.tekst.clear()
        self.zn, self.od, self.poz_otwarte = [], 0, 0
        self.echo.clear()

    def _wstaw(self, c: QTextCursor, znaki: list) -> None:
        from dsp import slownik as SL
        if np.isfinite(self.u) and self.u > 0:
            slowa = SL.koloruj(znaki, self.u, self.echo, wlasny_znak())
        else:
            slowa = [(w, False) for w in "".join(z[0] for z in znaki).split()]
        zwykly, zielony = QTextCharFormat(), QTextCharFormat()
        zielony.setForeground(ZIELONY)
        for s, znane in slowa:
            c.insertText(s + " ", zielony if znane else zwykly)

    def _pokaz(self, wst: str, st: str, nad: float, u: float, rst: dict | None) -> None:
        T = komunikat
        t = self.dek.tekst
        sb = t.verticalScrollBar()
        na_dole = sb.value() >= sb.maximum() - 2 and not t.textCursor().hasSelection()
        c = QTextCursor(t.document())
        c.setPosition(self.poz_otwarte)
        c.movePosition(QTextCursor.End, QTextCursor.KeepAnchor)
        c.removeSelectedText()
        if len(self.zn) - self.od > OTWARTE:               # zamrożenie starszej części
            k = len(self.zn) - OTWARTE // 2
            while k < len(self.zn) and self.zn[k][0] != " ":
                k += 1
            self._wstaw(c, self.zn[self.od:k])
            self.od = k
            self.poz_otwarte = c.position()
        self._wstaw(c, self.zn[self.od:])
        szary = QTextCharFormat()
        szary.setForeground(SZARY)
        c.insertText(wst, szary)
        if na_dole:
            sb.setValue(sb.maximum())
        # stan przychodzi z procesu dekodera po polsku
        self.dek.stan.setText(st.replace("(brak taktu)", T("brak_taktu")).replace("| krok ", f"| {T('krok')} "))
        self.stan_okna = {"stan_dekodera": st, "ton_nad_szumem_db": round(float(nad), 1)}
        m = self.dek.pas.prog
        m.nad_db = float(nad)
        m.update()
        self._raport(rst or {}, T)

    def _raport(self, rst: dict, T) -> None:
        d = self.dek
        sm = self.smetr.stan if self.smetr is not None else None
        s = None
        if sm:
            # S jak na ekranie radia (smetr.s_radia), nie z dBm po kalibracji —
            # 20.12: radio S1, raport dawał S7 (granica kalibracji bez P.AMP)
            g = re.search(r"S(\d)", sm["s_radia"][1] if sm.get("s_radia") else sm["s"])
            s = max(1, int(g.group(1))) if g else None
        d.pas.rst.rst = {"R": rst.get("r"), "S": s, "T": rst.get("t")}
        czesci = []
        if rst.get("pewnosc") is not None:
            czesci.append(T("raport_r", p=f"{100 * rst['pewnosc']:.0f}"))
        if rst.get("tetnienie_proc") is not None:
            czesci.append(T("raport_t", t=f"{rst['tetnienie_proc']:.0f}", s=f"{rst['tlo_proc']:.0f}"))
        d.pas.rst.setToolTip(", ".join(czesci) if czesci else T("raport_czeka"))
        d.pas.rst.update()


def opis_smetra(w) -> None:
    """Pole S-metra poza odbiorem (15.12): w 0.9.x podpowiadało, czego brakuje,
    w oknie Qt było ciemne bez słowa — użytkownik nie wiedział, czemu pusto."""
    from tools.gui.ustawienia import ustawienia
    civ = ustawienia().value("aplikacja/civ", False, type=bool)
    w.sm, w.opis = None, komunikat("smetr_odbior" if civ else "smetr_brak")
    w.update()


def wlasny_znak() -> frozenset:
    """Znak operatora z Ustawień -> słownik skleja go też z rozciągniętych
    przerw (echo, dsp/slownik.py; w 0.9.x okno tkinter dostawało znak=)."""
    from dsp import slownik as SL
    from tools.gui.ustawienia import ustawienia
    z = str(ustawienia().value("aplikacja/znak", "") or "").strip().upper()
    return frozenset([z]) if z and SL.jest_znakiem(z) else frozenset()


def imie_operatora() -> None:
    """Imię operatora z Ustawień -> zawsze znane słowo słownika (kilka wariantów
    po spacji lub przecinku: „MARIUSZ MARIUS”)."""
    import re
    from dsp import slownik as SL
    from tools.gui.ustawienia import ustawienia
    t = str(ustawienia().value("aplikacja/imie", "") or "").upper()
    SL.WLASNE = {w for w in re.split(r"[\s,;]+", t) if len(w) >= 2 and re.fullmatch(r"[A-Z0-9]+", w)}


def _wersja_exe() -> dict:
    """exe: wersja z budowy do procesu dekodera (plik sesji, raport). Bez tego
    dekoder (proces spawn — nie dziedziczy na_zywo.WERSJA ustawionego w oknie)
    pytał gita: w exe dwa czarne okienka przy każdym starcie odbioru i
    „dekoder: nieznana” w sesji (19.12). Ze źródeł: git, jak dotąd."""
    if not getattr(sys, "frozen", False):
        return {}
    from tools.aplikacja import _wersja_pelna
    from tools.gui.ustawienia import katalog
    # dziennik też: od 0.10 do 24.12 dekoder w exe pisał w próżnię — w dzienniku
    # i w raportach użytkowników był sam wiersz startu, bez karty, sesji i błędów
    return {"wersja": _wersja_pelna(), "dziennik": str(katalog() / "dziennik.txt")}


def cfg_karty(nazwa: str, u) -> dict:
    """Ustawienia z zakładek -> cfg procesu dekodera (jak aplikacja 0.9.x)."""
    from tools.gui.ustawienia import karty, katalog
    ton =u.value("aplikacja/ton", "")
    try:
        ton = float(ton) if ton not in ("", None, "None") else None
    except (TypeError, ValueError):
        ton = None
    # dekoder szuka karty po KAWAŁKU nazwy urządzenia, a lista ma opis
    # „nazwa — API": 08.11 pierwsza próba z IC-7300 — „Nie ma karty… — MME"
    # i odbiór stał. Numer z bieżącej listy (jak 0.9.x przy starcie); gdy
    # karty nie ma, sama nazwa — dekoder powie, czego brakuje.
    numer = next((i for i, n in karty() if n == nazwa), None)
    return dict(device=numer if numer is not None else nazwa.rsplit(" — ", 1)[0], z_civ=u.value("aplikacja/civ", False, type=bool),
                zapis=u.value("aplikacja/zapis", True, type=bool),
                model_npz=str(Path(A.SIEC).resolve()), takt=u.value("aplikacja/takt", True, type=bool),
                trzaski=u.value("aplikacja/trzaski", True, type=bool),
                filtr=u.value("aplikacja/filtr", True, type=bool),      # zamiast bramki taktu (25.12)
                civ_port=u.value("aplikacja/port", "") or None,
                civ_baud=int(u.value("aplikacja/baud", 115200)), ton_reczny=ton,
                sesje=str(katalog() / "sesje"), zrodlo=f"karta {nazwa} (okno Qt)")
