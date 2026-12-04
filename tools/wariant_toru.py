"""Uruchamia narzędzie z wybranym wariantem toru tonu (dsp/tune, „tor bez stacji”, 04.12).

    python -m tools.wariant_toru WARIANT MODUŁ [argumenty...]
    python -m tools.wariant_toru stary tools.tester_viterbi --model runs/zbocza_7/best.keras

Warianty: stary — bez bramki wybitności (droga do 04.12, bit w bit);
a0 — bramka, chwila z wybitnym obejmuje tylko siebie (domyślny w kodzie);
a6 — chwila z wybitnym obejmuje ±6 s toru (porównanie w nocy 04/05.12).
Stałe ustawiane w dsp.tune PRZED uruchomieniem modułu — moduły czytają je
przy każdym wywołaniu track_tone, nie przy imporcie.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dsp import tune  # noqa: E402

WARIANTY = {
    "stary": {"KL_WYBITNY_DB": None},
    "a0": {"KL_WYBITNY_DB": 8.0, "KL_WYBITNY_OKNO_S": 0.0},
    "a6": {"KL_WYBITNY_DB": 8.0, "KL_WYBITNY_OKNO_S": 6.0},
}

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in WARIANTY:
        sys.exit(f"użycie: python -m tools.wariant_toru {{{'|'.join(WARIANTY)}}} MODUŁ [argumenty...]")
    for k, v in WARIANTY[sys.argv[1]].items():
        setattr(tune, k, v)
    modul = sys.argv[2]
    sys.argv = [modul] + sys.argv[3:]
    print(f"[wariant toru {', '.join(f'{k}={getattr(tune, k)}' for k in WARIANTY['a6'])}]", flush=True)
    runpy.run_module(modul, run_name="__main__", alter_sys=True)
