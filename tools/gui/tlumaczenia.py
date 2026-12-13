"""TŁUMACZENIA OKNA Qt — lupdate i lrelease w jednym (13.12).

    python -m tools.gui.tlumaczenia            # wszystkie języki z jezyki/*.ts
    python -m tools.gui.tlumaczenia de         # nowy język: zakłada jezyki/dekoder_de.ts

1. lupdate: napisy z tools/gui/*.ui i *.py (QCoreApplication.translate,
   QT_TRANSLATE_NOOP) do jezyki/dekoder_<kod>.ts — nowe dochodzą jako
   nieprzetłumaczone, przetłumaczone zostają, usunięte z kodu oznaczone jako
   przestarzałe.
2. Tłumacz otwiera .ts w Qt Linguist (tools/gui/linguist.bat) i tłumaczy.
3. lrelease: .ts -> .qm, które wczytuje program (tools/gui/jezyk.zaladuj).
Na końcu: ile napisów bez tłumaczenia — takie zostają po polsku.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

GUI = Path(__file__).resolve().parent
JEZYKI = GUI / "jezyki"


def _narzedzie(nazwa: str) -> str:
    """pyside6-lupdate / pyside6-lrelease (pakiet PySide6, także w WSL i na Linuksie)."""
    n = shutil.which(f"pyside6-{nazwa}")
    if n is None:
        raise SystemExit(f"BŁĄD: brak pyside6-{nazwa} — zainstaluj PySide6 (pip install PySide6)")
    return n


def main() -> None:
    JEZYKI.mkdir(exist_ok=True)
    nowe = sys.argv[1:]
    pliki_ts = sorted(set(JEZYKI.glob("dekoder_*.ts")) | {JEZYKI / f"dekoder_{k}.ts" for k in nowe})
    if not pliki_ts:
        raise SystemExit("brak plików jezyki/dekoder_*.ts — podaj kod języka, np.: python -m tools.gui.tlumaczenia en")
    zrodla = sorted(str(p) for p in GUI.glob("*.ui")) + sorted(str(p) for p in GUI.glob("*.py"))
    for ts in pliki_ts:
        kod = ts.stem.split("_", 1)[1]
        r = subprocess.run([_narzedzie("lupdate"), *zrodla, "-source-language", "pl",
                            "-target-language", kod, "-no-obsolete", "-ts", str(ts)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"BŁĄD lupdate {ts.name}:\n{r.stdout}{r.stderr}")
        r = subprocess.run([_narzedzie("lrelease"), str(ts), "-qm", str(ts.with_suffix(".qm"))],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"BŁĄD lrelease {ts.name}:\n{r.stdout}{r.stderr}")
        s = ts.read_text(encoding="utf-8")
        wszystkie = len(re.findall(r"<message", s))
        brak = len(re.findall(r'<translation type="unfinished">', s))
        print(f"{ts.name}: {wszystkie} napisów, bez tłumaczenia {brak} (zostaną po polsku) -> {ts.with_suffix('.qm').name}")


if __name__ == "__main__":
    main()
