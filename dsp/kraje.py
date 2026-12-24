"""KRAJ ZE ZNAKU WYWOŁAWCZEGO (24.12, pomysł operatora: dymek nad znakiem).

Lista prefiksów: prefiksy/cty.dat (AD1C, country-files.com, warunki w
LICENCJA.txt) — ta sama, której używają programy do zawodów. Polskie nazwy:
prefiksy/polskie.txt. Bez internetu. Stref nie pokazujemy (operator): kraj
jest pewny, a strefa w USA czy Rosji z samego prefiksu nie zawsze.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

KATALOG = Path(__file__).with_name("prefiksy")
BEZ_WPLYWU = {"P", "M", "QRP", "A", "LH", "LGT"}
NIE_NA_LADZIE = {"MM", "AM"}               # statek, samolot: kraj znaku to nie miejsce stacji


@lru_cache(maxsize=1)
def _lista() -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    """-> (prefiks -> główny, cały znak -> główny, główny -> nazwa ang., główny -> nazwa pol.)"""
    pref, cale, ang = {}, {}, {}
    for wpis in (KATALOG / "cty.dat").read_text(encoding="ascii").split(";"):
        pola = wpis.split(":", 8)
        if len(pola) < 9:
            continue
        glowny = pola[7].strip()
        ang[glowny] = pola[0].strip()
        for p in pola[8].split(","):
            p = re.sub(r"[(\[<{~].*", "", p.strip())      # (strefa CQ) [strefa ITU] i inne nadpisania
            if p.startswith("="):
                cale[p[1:]] = glowny
            elif p:
                pref[p] = glowny
    pol = dict(w.split("=", 1) for w in (KATALOG / "polskie.txt").read_text(encoding="utf-8").splitlines()
               if "=" in w and not w.startswith("#"))
    return pref, cale, ang, pol


def _glowny(znak: str) -> str | None:
    pref, cale, _, _ = _lista()
    if znak in cale:
        return cale[znak]
    czesci = znak.split("/")
    if NIE_NA_LADZIE & set(czesci[1:]):
        return None
    czesci = [c for i, c in enumerate(czesci) if i == 0 or c not in BEZ_WPLYWU]
    z = czesci[0]
    if len(czesci) > 1:
        if czesci[1].isdigit() and len(czesci[1]) == 1:       # UA1ABC/9: nadaje z okręgu 9
            z = re.sub(r"[0-9](?=[A-Z]*$)", czesci[1], z)      # ostatnia cyfra: S51AB/3 to S53AB, nie S31AB
        else:                                                 # EA8/SQ2BVN, SQ2BVN/EA8: krótsza część to miejsce
            z = min(czesci[:2], key=len)
    elif z in cale:
        return cale[z]
    if z.startswith("KG4") and len(z) != 5 and z[3:].isalpha():   # Guantanamo tylko KG4 + dwie litery
        return "K"
    return next((pref[z[:i]] for i in range(len(z), 0, -1) if z[:i] in pref), None)


def kraj(znak: str, jezyk: str = "pl") -> str | None:
    """„SV4RTG” -> „Grecja”; None: prefiksu nie ma na liście albo stacja na morzu / w powietrzu."""
    g = _glowny(znak.strip().upper())
    if g is None:
        return None
    _, _, ang, pol = _lista()
    return pol.get(g, ang[g]) if jezyk == "pl" else ang[g]


def adres_qrz(znak: str) -> str:
    """Strona stacji na qrz.com; bez /P i podobnych, przy EA8/SQ2BVN — sam znak."""
    return "https://www.qrz.com/db/" + max(znak.strip().upper().split("/"), key=len)
