"""KONSTELACJA (gałąź `konstelacja`, 02.12) — odczyt z fazy i amplitudy nośnej.

Pomysł operatora (01-02.12): CW to kluczowanie wł./wył.; względem nośnej
stacji (częstotliwość, faza, amplituda odtworzone z sąsiednich elementów)
elementy tworzą „fasolkę” wokół (1, 0), przerwy chmurę wokół zera. Szpilka
szumu w przerwie (9A170TESLA u SQ2MMX, 01.12) ma przypadkową fazę i małą
amplitudę względem stacji — w konstelacji leży w chmurze przerw, a sieć zboczy
(sama energia, okno 34 ms) dała jej P 0,5-0,8.

Pomiary przed kodem (HISTORIA 02.12): faza ciągła w 68% elementów na antenie
(losowo 17%); rozdział element/przerwa rzutem na nośną kontra energia przy
S/N -3 dB: błąd 16,2% -> 2,5%, od +3 dB bez różnicy.

Ten moduł: zakresy generatora dla zbioru konstelacji (radio.kanal_fazy).
"""

from __future__ import annotations

from . import zbocza as Z

# Zakresy kanału fazy — HIPOTEZY skalibrowane jedną liczbą: spójność fazy
# zbioru jak na antenie (zgłoszenia MMX: 68% elementów < 30° od nośnej
# z sąsiadów; próbki IC-7300 73%; tor lokalny 98-100%). Pomiar 02.12 (klipy
# 12 s, S/N 15-25 dB, 80 klipów): bez kanału fazy i z pełnym dryfem 52,9%
# (dryf ±8 Hz na nadanie — sam on: 59,7%, bez dryfu i przydźwięku 100%);
# dryf x0,125 / x0,25 i reset 0,15 / 0,25: 69,8 / 62,5 / 68,0 / 60,3%.
FAZA = {"reset_prob": 0.15,                 # nadajniki bez ciągłej fazy
        "fd_hz": (0.02, 1.0),               # rozmycie Dopplera (zwykła trasa)
        "flutter_prob": 0.05, "flutter_hz": (2.0, 10.0),
        "k_db": (0.0, 20.0),                # Rice: składowa stała / rozproszona
        "zmiana_prob": 0.3,                 # druga strona QSO od przerwy słów
        "zmiana_hz": (-30.0, 30.0), "zmiana_db": (-10.0, 6.0)}

DRYF_SKALA = 0.25                   # dryf tonu x0,25 względem zbiorów zboczy

ZAKRESY_KONST = {**Z.ZAKRESY_ZBOCZY_6, "FAZA": FAZA, "DRYF_SKALA": DRYF_SKALA}
