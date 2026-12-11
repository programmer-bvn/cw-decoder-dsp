"""PODZIAŁ ZGŁOSZEŃ: ocena kontra strojenie i trening (11.12).

11.12: tablicę przerw Viterbiego ustawiono z rozkładów policzonych na
zgłoszeniach i sprawdzono na tych samych zgłoszeniach — niezależne było
tylko 6 nagrań z 11.12. Od teraz część zgłoszeń jest TYLKO do oceny:
nie wchodzi do biblioteki próbek, do treningu ani do strojenia.

Reguła, nie lista: katalogi zgłoszeń są poza repozytorium (prywatne),
a noc w WSL i narzędzia na Windows muszą liczyć ten sam podział.
  - wszystkie z dni OCENA_DNI (10–11.12: na nich sprawdzana zmiana Viterbiego),
  - co piąte pozostałe według crc32 nazwy katalogu — także przyszłe;
    stała suma, więc zgłoszenie nie przeskakuje między zbiorami.

    python -m tools.podzial_zgloszen    # wypisuje podział
"""

from __future__ import annotations

import zlib
from pathlib import Path

OCENA_DNI = ("20261210", "20261211")


def do_oceny(nazwa: str) -> bool:
    """nazwa katalogu zgłoszenia (np. 20261126_194600_SQ2MMX) -> czy tylko do oceny."""
    return nazwa[:8] in OCENA_DNI or zlib.crc32(nazwa.encode("utf-8")) % 5 == 0


def main() -> None:
    kat = Path(__file__).resolve().parent.parent / "zgloszenia"
    wsz = sorted(p.parent.name for p in kat.glob("*/raport.json"))
    oc = [n for n in wsz if do_oceny(n)]
    print(f"zgłoszeń {len(wsz)}: ocena {len(oc)}, trening {len(wsz) - len(oc)}")
    for n in oc:
        print("  ocena ", n)


if __name__ == "__main__":
    main()
