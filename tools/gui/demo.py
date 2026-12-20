"""DEMO — syntetyczne CW w kółko jako pierwsze źródło (operator 18.12).

Pierwsze uruchomienie bez radia: wodospad ma od razu płynąć, a tekst
pokazać, co program umie. Nagranie liczone raz z generatora treningowego
(dsp.morse, dsp.radio), zapisane w katalogu tymczasowym; silnik puszcza je
jak plik „jak z radia”, w pętli (na_zywo._strumien_wav, petla=True).
Ziarno stałe — każdy start to samo demo.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from dsp import config as C, morse, radio, sn

TEKST = "VVV = CQ CQ CQ DE CW DECODER DEMO K = UR RST 579 579 = NAME DEMO = QTH POLAND = 73 ES GL SK"
WPM = 20.0
TON_HZ = 700.0
SN_DB = 3.0                     # 18.12: 6 i 3 dB czytane bez błędu, 0 dB już NQ, DECODEL
CISZA_S = 2.0                   # przerwa przed i po tekście (szew pętli)
WERSJA = 1                      # zmiana parametrów -> nowy plik


def plik() -> Path:
    """Ścieżka nagrania demo; liczy je przy pierwszym użyciu."""
    p = Path(tempfile.gettempdir()) / f"dekoder_cw_demo_{WERSJA}.wav"
    if not p.exists():
        import soundfile as sf
        sf.write(str(p), nagranie(), C.SR, subtype="PCM_16")
    return p


def nagranie() -> np.ndarray:
    rng = np.random.default_rng(1812)
    cw = morse.synth_cw(TEKST, wpm=WPM, tone=TON_HZ, amp=1.0, rng=rng, fist=0.03)
    cisza = np.zeros(int(CISZA_S * C.SR), np.float32)
    cw = np.concatenate([cisza, cw, cisza])
    szum = radio.band_noise(cw.size, rng, tilt=-0.5)
    x = sn.amp_dla_sn(SN_DB, szum, TON_HZ) * cw + szum
    return (0.5 * x / np.max(np.abs(x))).astype(np.float32)
