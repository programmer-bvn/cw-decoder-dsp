# Biblioteka próbek — format

Jeden format dla próbek syntetycznych (generator) i prawdziwych (nagrania z
dopasowaną treścią). Kod: `dsp/biblioteka.py`, narzędzia: `tools/biblioteka.py`
(generator, opis), `tools/przegladarka.py` (oglądanie i odsłuch).

## Najważniejsze: na dysku NIE leży tensor

Pytanie operatora z 10.12: czy ten format przetrwa lata, czy skończy jak pamięć
pod 640 kB w PC — granica, która w 1981 wyglądała na wielką, a potem przez
dziesięć lat obchodzono ją sztuczkami.

Odpowiedź leży w tym, CO zapisujemy. Tensor sieci (obraz mel 512 × 32, obraz
„drobny” 512 × 32, klucz 512) jest wynikiem decyzji, które zmieniały się już
kilka razy: front-end, liczba pasm, tor tonu, długość okna. Gdyby biblioteka
trzymała tensory, każda taka zmiana wyrzucałaby ją do kosza — to byłby nasz
„640 kB”.

Dlatego biblioteka trzyma to, co się nie zmieni:

| co | jak | dlaczego przetrwa |
|---|---|---|
| dźwięk | 8000 próbek/s, 16 bit, mono | sygnał CW z odbiornika mieści się w paśmie do 4 kHz; to jest po prostu nagranie |
| klucz | lista `[wciśnięcie, puszczenie]` w sekundach | fizyczny fakt: kiedy nadajnik nadawał; niezależny od sieci |
| znaki | lista `[znak, od, do]` w sekundach | co nadano i kiedy |
| tekst | napis, spacje = przerwy słów | treść |
| pewność | skąd wiadomo, że treść jest prawdziwa | żeby nie mieszać pewnego z niepewnym |

Tensor dla sieci liczy się z tego **w locie**, przy treningu
(`tensory_sieci`). Zmiana front-endu = zmiana jednej funkcji, biblioteka zostaje.

```
 próbka na dysku                     w locie, przy treningu
 ┌────────────────────┐
 │ dźwięk 8 kHz int16 │──► obraz_zboczy ──► [512 ramek × 32 pasma mel]   ┐
 │                    │──► obraz_drobny ──► [512 ramek × 32 prążki]      ├► sieć zboczy
 │ klucz [s]          │──► klucz_ramek  ──► [512] 0/1 co 5 ms            ┘
 │ znaki [s], tekst   │──► dlugosci     ──► kropka, kreska, przerwy [u] ──► statystyka Viterbiego
 └────────────────────┘
```

## Paczka na dysku

```
W:\cw_probki\
  syntetyczne\<paczka>\
  rzeczywiste\<paczka>\
     dzwiek.npy     wszystkie próbki paczki jedna za drugą (int16, 8 kHz)
     probki.jsonl   jeden wiersz tekstu na próbkę
     OPIS.txt       skąd paczka, czym zrobiona, kiedy
```

`dzwiek.npy` to zwykła tablica numpy: czyta się ją bez naszego kodu, także za
20 lat (`numpy.load`). `probki.jsonl` to zwykły tekst — da się go przeczytać
w Notatniku. Godzina dźwięku zajmuje 57 MB.

## Wiersz próbki (`probki.jsonl`)

```json
{"format": 1, "id": "sn2b_0808/000123", "od": 9830400, "n": 41200, "sr": 8000,
 "klucz_z": "wyrownanie",
 "klucz": [[0.512, 0.578], [0.644, 0.842], ...],
 "znaki": [["K", 0.512, 1.106], ["1", 1.304, 2.390], ...],
 "tekst": "K1LZ 5NN 115",
 "pewnosc": "log",
 "u": 0.066, "wpm": 18.2, "ton": 610, "snr_db": 12,
 "zrodlo": "SN0HQ record_20260808_0100_UTC.mp3", "czas_utc": "2026-08-08T01:23:08"}
```

| pole | znaczenie |
|---|---|
| `format` | numer formatu (teraz 1) — patrz „Jak format ma się zmieniać” |
| `id` | `paczka/numer` |
| `od`, `n`, `sr` | gdzie w `dzwiek.npy` (w próbkach) i częstotliwość próbkowania |
| `klucz` | wciśnięcia klucza, sekundy od początku próbki |
| `klucz_z` | skąd czasy klucza: `generator` (dokładne), `wyrownanie` (Viterbi dopasował do znanej treści), `reka` |
| `znaki` | k-ty znak tekstu bez spacji z czasem od–do |
| `tekst` | treść; spacja = przerwa słów |
| `pewnosc` | skąd wiadomo, że treść jest prawdziwa: `generator`, `log` (log zawodów), `ciag` (ciąg numerów, stała formuła stacji), `reka` (przesłuchane) |
| `u`, `wpm` | jednostka (długość kropki) w sekundach, tempo |
| `ton`, `snr_db` | ton w Hz, stosunek sygnału do szumu |
| `zrodlo`, `czas_utc` | plik źródłowy i czas — żeby wrócić do oryginału |
| `kanal` | (syntetyczne) parametry generatora: zaniki, QRM, trzaski… |

Pola nieznane kodowi są przenoszone bez zmian (trafiają do `opis`). Dzięki temu
nowe pole (np. `operator`, `klucz_typ: bug/pompka/keyer`) nie psuje starszego
kodu.

## Dwie osobne pewności

W nagraniu treść i czasy mają różne źródło:

- **treść** z logu Cabrillo jest pewna („K1LZ 5NN 115” — jest w logu SN2B),
- **czasy klucza** są tylko dopasowane: Viterbi dostaje znaną treść i szuka,
  gdzie dokładnie padła każda kropka.

Dlatego `pewnosc` (treść) i `klucz_z` (czasy) to dwa pola. Statystyka długości
dla Viterbiego może brać tylko `klucz_z = generator` albo tylko `wyrownanie`
i porównać obie — to właśnie jest pytanie „czym syntetyk różni się od
prawdziwego operatora”.

## Jedna próbka = jedna stacja

Na nagraniu z zawodów słychać kilka stacji naraz. Próbka opisuje JEDNĄ —
tę, której klucz znamy (pole `ton`). Pozostałe sygnały to tło, tak jak QRM
w generatorze: sieć ma się nauczyć, że ich nie czyta. Jeśli kiedyś będzie
potrzebna druga stacja z tego samego fragmentu, to jest druga próbka z tym
samym dźwiękiem i innym `ton`.

## Czego ten format świadomie NIE obejmuje

Uczciwie — tu są granice, które mogłyby kiedyś zrobić się ciasne:

1. **8 kHz mono.** Wystarcza na sygnał z wyjścia audio odbiornika (CW w paśmie
   300–1200 Hz). Nie wystarczy na nagrania szerokopasmowe z SDR (cały podzakres
   CW naraz, jak skimmer) ani na I/Q. Gdyby to było potrzebne, będzie to inny
   rodzaj paczki (`sr` w każdym wierszu już na to pozwala), nie przeróbka tej.
2. **Klucz binarny.** Wciśnięty / puszczony. Kształt zbocza (klik, miękkie
   narastanie) jest w dźwięku, nie w kluczu — i tak powinno zostać.
3. **Czas z dokładnością 0,1 ms** (4 miejsca po przecinku). Kropka przy 40 WPM
   trwa 30 ms — zapas jest ponad stukrotny.

## Jak format ma się zmieniać

Lekcja z 640 kB: granica nie była problemem, problemem był brak sposobu, żeby
ją przesunąć. U nas:

- każdy wiersz ma `format`; brak pola znaczy 1,
- dodanie pola **nie** zmienia numeru (stary kod je przeniesie),
- zmiana **znaczenia** pola = nowy numer; kod czyta wszystkie stare numery,
- kod, który dostanie numer nowszy od siebie, zatrzymuje się z komunikatem,
  zamiast czytać źle.

## Skąd będą próbki

| rodzaj | skąd | pewność treści | czasy klucza |
|---|---|---|---|
| syntetyczne | `tools/biblioteka.py syntetyczne` (radio.receive) | generator | generator |
| zawody SN2B | nagrania SN0HQ + log Cabrillo; nadania SN2B (numer wysłany) i korespondentów | log | wyrownanie |
| beacony NCDXF | KiwiSDR, znak z rozkładu nadawania | ciag | wyrownanie |
| zgłoszenia | nagrania od użytkowników; odczyt ze słownikiem, po przesłuchaniu `reka` | odczyt / reka | wyrownanie |
| własne (`probki/`) | IC-7300, IC-746, TS-520 | reka | wyrownanie |

Nagrania cudze (SN0HQ, KiwiSDR) zostają w `W:\cw_probki`, poza repozytorium —
tylko do użytku wewnętrznego.

## Stan (13.12)

| paczka | próbek | czas | skąd |
|---|---|---|---|
| `syntetyczne/nazwa` | 1000 | 166 min | generator, seed 1 |
| `rzeczywiste/sn2b_wae_2026` | 968 | 92 min | nadania SN2B, treść z logu, 90% QSO |
| `rzeczywiste/sn2b_wae_2026_korespondenci` | 319 | 20 min | odpowiedzi korespondentów, 29% QSO (reszta niesłyszalna) |
| `rzeczywiste/zgloszenia_2026` | 857 | 78 min | zgłoszenia treningowe (36 z 62; ocena poza biblioteką — `tools/podzial_zgloszen`), treść z odczytu (`pewnosc = odczyt`); 698 z wszystkimi słowami znanymi |

Wyrównanie (`dsp/wyrownanie.py`) sprawdzone na syntetykach (13.12, 80 próbek,
S/N >= 6 dB): średni błąd zbocza +0,08 ms, mediana |błędu| 1,4 ms, p95 3,5 ms.
Do 13.12 klucz był spóźniony o pół ramki (średnio +2,6 ms) — paczki przeliczone,
stare w `W:\cw_probki\stare_przed_1312`.

Do treningu sieci zboczy: `python -m tools.zbocza_trening z_biblioteki` (okna
2,56 s co 0,32 s; próbki krótsze od okna i odczyty ze słowami spoza słownika
pominięte) — 13.12: 16 550 okien.

Pierwsze porównanie długości (HISTORIA, 10.12; `out/biblioteka/rozklady_sn2b.txt`):
syntetyki mają przerwy między literami i słowami dużo dłuższe niż operatorzy
z zawodów (litery 4,25 u wobec 3,0; słowa 10 u wobec 6–7), a u korespondentów
przerwa słów schodzi do 5 u — na dolną granicę Viterbiego.

## Co dalej

1. Strojenie tablicy Viterbiego i generatora do bazy — sprawdzane na zbiorze
   testowym i zgłoszeniach, nie na tych samych próbkach.
2. Przesłuch próbek ze zgłoszeń (przeglądarka) — `odczyt` -> `reka`;
   odłożenie części zgłoszeń do oceny, zanim cokolwiek się na nich uczy.
3. Trening sieci zboczy na mieszance syntetyków i paczek rzeczywistych
   (`tensory_sieci`).
