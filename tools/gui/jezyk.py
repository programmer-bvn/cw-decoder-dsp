"""JĘZYKI OKNA Qt — mechanizm Qt: tr / translate, pliki .ts -> .qm (13.12).

Decyzja operatora 13.12: tłumaczenia narzędziami Qt (Qt Linguist), nie
słownikiem w kodzie — nowy język to nowy plik jezyki/dekoder_<kod>.ts,
przetłumaczony w Linguist (tools/gui/linguist.bat) i skompilowany
(python -m tools.gui.tlumaczenia). Źródłem jest polski: napisy w okno.ui
i w kodzie zostają po polsku, plik .qm podmienia je przy starcie.

Sprawdzone 13.12: okno wczytane przez QUiLoader tłumaczy się samo
(kontekst „OknoDekodera”, nazwa klasy z okno.ui), lupdate wyciąga napisy
z okno.ui i z QCoreApplication.translate / QT_TRANSLATE_NOOP w .py.
"""

from __future__ import annotations

import locale
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QLibraryInfo, QLocale, QT_TRANSLATE_NOOP, QTranslator

KATALOG = Path(__file__).with_name("jezyki")
NAZWY = {"pl": "Polski", "en": "English"}        # nazwa języka w nim samym (lista w Ustawieniach)


def tr(s: str) -> str:
    """Napis w języku okna. Kontekst pusty — taki nadaje lupdate gołym
    wywołaniom tr("…") (sprawdzone 13.12); inny tu = napis nieprzetłumaczony."""
    return QCoreApplication.translate("", s)


# Komunikaty z procesu dekodera przychodzą jako KLUCZE z polami (tools/na_zywo:
# ("info", "nasluch", {"ton": 760})) — tekst do tłumaczenia oznaczony tutaj,
# żeby lupdate go widział. Klucze jak w tools/teksty.py (okno tkinter 0.9.x).
KOMUNIKATY = {
    "laduje": QT_TRANSLATE_NOOP("Komunikaty", "ton CW: {ton} Hz; ładuję... (pierwsze uruchomienie po "
                                              "włączeniu komputera: do kilkunastu s)"),
    "nasluch": QT_TRANSLATE_NOOP("Komunikaty", "ton CW: {ton} Hz; nasłuch"),
    "brak_dzwieku": QT_TRANSLATE_NOOP("Komunikaty", "brak dźwięku z wejścia — sprawdź radio i kabel, "
                                                    "potem wybierz wejście jeszcze raz"),
    "koniec_pracy": QT_TRANSLATE_NOOP("Komunikaty", "dekoder zakończył pracę"),
    "brak_taktu": QT_TRANSLATE_NOOP("Komunikaty", "(brak taktu)"),
    "krok": QT_TRANSLATE_NOOP("Komunikaty", "krok"),
    "opis_regeneratu": QT_TRANSLATE_NOOP("Komunikaty", "— zbocza P od regeneratu (ostatnie {t} s): "
                                                       "rozrzut {r} ms = {ru} u, waga {w} ms"),
    "odtwarzam": QT_TRANSLATE_NOOP("Komunikaty", "odtwarzam nagranie: {p}"),
    "smetr_czeka": QT_TRANSLATE_NOOP("Komunikaty", "łączę z radiem (CI-V)…"),
    "smetr_cisza": QT_TRANSLATE_NOOP("Komunikaty", "radio nie odpowiada (CI-V)"),
    "smetr_brak": QT_TRANSLATE_NOOP("Komunikaty", "bez CI-V — włącz w Ustawieniach"),
    "smetr_odbior": QT_TRANSLATE_NOOP("Komunikaty", "CI-V: w czasie odbioru"),
    "raport_czeka": QT_TRANSLATE_NOOP("Komunikaty", "sugerowany — liczę po ~10 s odbioru"),
    "raport_r": QT_TRANSLATE_NOOP("Komunikaty", "pewność {p} %"),
    "raport_t": QT_TRANSLATE_NOOP("Komunikaty", "tętnienie {t} % (tło {s} %)"),
}


def komunikat(klucz: str, **pola) -> str:
    """Klucz z procesu dekodera -> tekst w języku okna. Nieznany klucz: sam
    klucz z polami — widać, czego brakuje, program się nie wywraca."""
    wzor = KOMUNIKATY.get(klucz)
    if wzor is None:
        return f"{klucz} {pola}" if pola else klucz
    try:
        return QCoreApplication.translate("Komunikaty", wzor).format(**pola)
    except (KeyError, IndexError):
        return wzor


def systemowy() -> str:
    """Język systemu: polski dla polskiego, angielski dla pozostałych
    (jak aplikacja 0.9.x, _jezyk_systemu)."""
    try:
        kod = QLocale.system().name() or locale.getlocale()[0] or ""
    except Exception:
        kod = ""
    return "pl" if kod.lower().startswith("pl") else "en"


def dostepne() -> list[str]:
    """pl (źródło) + każdy skompilowany dekoder_<kod>.qm."""
    return ["pl"] + sorted(p.stem.split("_", 1)[1] for p in KATALOG.glob("dekoder_*.qm"))


_KOD = "pl"                              # język wczytany do okna


def jezyk_okna() -> str:
    """Do napisów spoza .ts (nazwy krajów, dsp/kraje)."""
    return _KOD


_TLUMACZE: list[QTranslator] = []        # Python musi je trzymać — inaczej GC i napisy wracają


def zaladuj(app, kod: str) -> bool:
    """Tłumaczenie okna + standardowych okien Qt (przyciski w oknie plików itp.)
    w języku `kod`. Przed wczytaniem okno.ui — QUiLoader tłumaczy przy ładowaniu."""
    global _KOD
    _KOD = kod
    for t in _TLUMACZE:
        app.removeTranslator(t)
    _TLUMACZE.clear()
    ok = True
    if kod != "pl":
        t = QTranslator()
        ok = t.load(str(KATALOG / f"dekoder_{kod}.qm"))
        if ok:
            app.installTranslator(t)
            _TLUMACZE.append(t)
    q = QTranslator()                    # qtbase_pl / qtbase_en: OK, Anuluj, Otwórz w oknach Qt
    if q.load(f"qtbase_{kod}", QLibraryInfo.path(QLibraryInfo.TranslationsPath)):
        app.installTranslator(q)
        _TLUMACZE.append(q)
    return ok
