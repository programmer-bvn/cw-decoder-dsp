# Historia problemów i rozwiązań

Ten plik istnieje, bo **rozwiązanie zostało raz znalezione i zgubione**.
17.09.2026 dekoder dawał odczyty w rodzaju `CCQQQCCCCQQQQBBBVVV` i
zabraliśmy się za wymyślanie progu czasowego — a ten sam problem był już
rozwiązany w lutym, lepiej, i leżał na tym samym pendraku.

Zasada jest więc jedna: **każdy rozwiązany problem dostaje tu wpis.**
Nie opis kodu — kod opisuje się sam. Wpis ma mówić: jaki był objaw, co
było przyczyną, co pomogło i gdzie to teraz mieszka.

Co się tu NIE nadaje: historia zmian w plikach (od tego jest `git log`),
opis działania (od tego są komentarze w kodzie), plany (od tego README).

---

## Dlaczego lutowy kod niczego nie wyjaśnia

W `CW_decoder_luty_2026` leży 88 plików z 21–23 lutego 2026: modele od
`morse_brain_v2` do `v5_6_ULTRA`, zbiory do 1,3 GB, kilkanaście wersji
generatora, trenera, dekodera na żywo i X-Raya.

Próbowałem odtworzyć z nich historię i **się nie da**. Nagłówki plików
zawierają tylko `# --- KONFIGURACJA ---`, a porównanie stałych między
wersjami generatora daje jedną różnicę (`DRIFT_MAX`), bo reszta siedzi
wewnątrz funkcji. Numer wersji mówi, że coś się zmieniło, ale nie mówi
**co ani po co**.

To nie jest zarzut wobec tamtej pracy — osiem dni intensywnego szukania
wygląda dokładnie tak. To jest powód, dla którego ten plik powstał.

---

## Rozwiązane

### Powtórzenia tego samego znaku w odczycie

**Objaw.** Odczyt wygląda jak `CCQQQCCCCQQQQBBBVVV` albo
`QCQQCQZZDZDDEEEQ2B`. Informacja jest w środku — miary z
`tools/nagrania.py` pokazują 6/9 „w kolejności" przy 4/9 „w całości" —
ale dla człowieka to nieczytelne.

**Przyczyna.** Okno sieci przesuwa się co 20 ms, a znak przy 20 WPM trwa
około pół sekundy. Ten sam znak widzi więc kilkanaście kolejnych okien
i każde z nich zgłasza go osobno.

**Rozwiązanie, luty 2026** — `LiveDecoder_V5_3_FINAL.py`:

```python
last_char = ""
if amp > 0.02:                                  # jest sygnał
    if pewnosc > 0.85:
        curr = id_to_char.get(char_id, " ")
        if curr != " " and curr != last_char:   # nie powtarzaj
            print(curr)
            last_char = curr
else:
    last_char = ""                              # CISZA resetuje blokadę
```

Dopracowane w `LiveDecoderav5.5.py` — reset nie następuje przy pierwszym
cichym bloku, tylko po ośmiu:

```python
silence_counter += 1
if silence_counter > 8:
    last_char = ""
```

**Dlaczego to jest dobre.** Separatorem jest **cisza w sygnale**, a nie
zgadnięta stała czasowa. Dzięki temu dwie takie same litery obok siebie
(`LL` w `HELLO`) wychodzą poprawnie — dzieli je przerwa międzyznakowa,
więc blokada sama się zwalnia. Licznik ośmiu bloków jest odszumieniem:
chwilowy spadek amplitudy wewnątrz znaku nie kasuje blokady.

**Czego NIE da się przenieść wprost.** Tamten dekoder decydował o każdym
krótkim bloku audio i miał próg amplitudy pod ręką. Tutaj decyzja zapada
dla okna 2,56 s, które **zawsze** zawiera kilka znaków — przerwy
międzyznakowej na tym poziomie nie widać. Klasa 0 („puste radio") też nie
zadziała jako zamiennik: model uczył się jej na klipach bez stacji
w ogóle, a nie na trzyjednostkowych przerwach wewnątrz nadania.

**Co z tym zrobiono.** 17.09.2026 w `tools/nagrania.py` wszedł próg
czasowy 0,35 s — obejście, nie naprawa, i celowo tylko w narzędziu
POMIAROWYM. Próg jest zmierzony: od góry ogranicza go odstęp dwóch
takich samych liter (480 ms przy 30 WPM), od dołu długość powtórzeń
(0,25 s nie sklejało, 0,35 s sklejało).

**ZMIERZONY SKUTEK, 17.09.2026.** Scalanie działa i to wyraźnie:

| | w całości | w kolejności |
|---|---|---|
| odczyt surowy | 5/9 | 8/9 |
| po scaleniu 0,35 s | **7/9** | 8/9 |

Na `mic3` (nadane `CQ CQ CQ DE SQ2BVN SQ2BVN`) odczyt po scaleniu to:

```
REQCQZCQZQZDDE I Q2BVVN SQ2BVVN I SQ2BVN PSE
                        ^^^^^^^   ^^^^^^^
```

**Znak wywoławczy wychodzi w całości, dwa razy.** Dla porównania model
sprzed poprawek dawał `CCLQ2BVQ2BVQ2BVS` — bez `S` i bez `N`. To jest
pierwszy raz, kiedy ten projekt przeczytał znak z prawdziwego radia.

**Właściwa naprawa** to nadal odtworzenie lutowej logiki na obwiedni
kluczowania liczonej z audio przy tej samej rozdzielczości co ramki
(20 ms) — wtedy „cisza" znowu staje się dostępna. Albo dekoder CTC,
który znosi całą tę klasę problemu, bo etykietuje ciąg zamiast wybierać
znak z okna. Scalanie po czasie zostaje obejściem — ale obejściem
o zmierzonej wartości, więc jest czym uzasadnić przeniesienie go do
`wav2net`.

---

### Sieć sypie losowymi odpowiedziami przy odczycie z mikrofonu

**Objaw.** Model wytrenowany poprawnie daje na żywo ciągi typu `YYYYY`.

**Przyczyna.** Format tensora wejściowego przy inferencji różnił się od
treningowego: zakres wartości (0–255 kontra 0,0–1,0), orientacja osi,
kształt obwiedni.

**Zapisane w** `CW/Mapa Projektu CW-AI (Architektura Systemu).md`,
luty 2026. Cytat, który okazał się najtrwalszą myślą tamtego etapu:
jakość i format danych przy inferencji muszą być tożsame z treningowymi.

**Gdzie to mieszka teraz.** To jest powód istnienia `dsp/config.py`
i odcisku front-endu (`fingerprint_str`, `check_fingerprint`). Wszystkie
cztery wejścia — generator, X-Ray, wav2net, mikrofon — przechodzą przez
tę samą funkcję `frontend.to_net_image()`, a zbiór zapisuje odcisk
parametrów, więc rozjazd jest wykrywany, a nie przemilczany.

---

### Skalowanie względem klipu — tu stanął etap lutowy

**Skąd się wziął obecny front-end.** Punktem wyjścia był wodospad:
mel-spektrogram rysowany jako wąski pasek 128×32 z czasem na osi X.
Operator opisuje te obrazy jako „wyglądające jak laska niewidomego" —
długi pasek z segmentami, czytany wzrokiem. Cała interpretacja szła
graficznie i to była dobra intuicja, bo telegrafista rozpoznaje wzór,
a nie liczby.

Etap stanął na **skalowaniu danych i sygnałów**. Przyczyna jest w dwóch
linijkach `CW_decoder_luty_2026/Audio2Waterfall.py`:

```python
spec_db   = librosa.power_to_db(spec, ref=np.max)
spec_norm = (spec_db - np.min(spec_db)) / (np.max(spec_db) - np.min(spec_db))
```

**Obie normalizacje są WZGLĘDEM SAMEGO KLIPU.** `ref=np.max` odnosi
decybele do najgłośniejszego punktu w tym klipie, a min-max rozciąga
kontrast do pełnej skali — również w obrębie klipu.

Skutki, wszystkie zabójcze dla uczenia:

- sygnał mocny i ledwo słyszalny dają **identyczny obrazek**, więc sieć
  nie ma jak nauczyć się, co jest sygnałem, a co szumem tła;
- ten sam sygnał fizyczny wygląda inaczej zależnie od tego, co jeszcze
  jest w klipie — wystarczy jeden trzask, żeby przeskalować całą resztę;
- „cisza" po rozciągnięciu kontrastu przestaje być cicha, bo sam szum
  zostaje rozciągnięty na pełny zakres.

**Gdzie to mieszka teraz.** Obecny front-end jest bezpośrednim potomkiem
tamtego wodospadu — `n_mels=32`, `hop_length=160`, obraz 128×32, czas na
osi X, wszystko to samo. Naprawiona jest wyłącznie skala:

| | luty 2026 | teraz |
|---|---|---|
| odniesienie dB | `ref=np.max` (klip) | `DB_REF = 1.0` (bezwzględne) |
| zakres | `min..max` klipu | `DB_MIN=-30`, `DB_MAX=24` (zmierzone) |
| obcinanie | `top_db` domyślny | `top_db` nie istnieje |

Dlatego w `dsp/config.py` przy `DB_MIN`/`DB_MAX` stoi adnotacja, że są
ZMIERZONE, nie dobrane. I dlatego `diag.py` ma osobny TEST 4 na skalę
bezwzględną — bo to jest ta jedna rzecz, której zepsucie nie daje błędu,
tylko cicho psuje uczenie.

**Wniosek ogólny.** Normalizacja „na obrazek" jest odruchem z widzenia
komputerowego, gdzie jasność sceny naprawdę nie ma znaczenia. W radiu
poziom sygnału JEST informacją. To samo nieporozumienie wróciło później
w innej postaci: nagrania mikrofonowe przesterowane o 12 dB nasycały
obraz przy `DB_MAX` — stąd `auto_gain_db()` w `wav2net`, które ustawia
poziom PRZED front-endem, zamiast pozwolić front-endowi się dopasować.

---

### Model czytał tylko 18–22 WPM

**Objaw.** 98,68% na walidacji, a na paśmie fragmenty albo nic.
Nagranie z pamięci IC-7300 przy 15 WPM: **ani jednego znaku**.

**Przyczyna.** `WPM_JITTER = 0` w konfiguracji generatora. Zbiór miał
dokładnie jedno tempo, więc wysoka dokładność walidacyjna mierzyła
zdolność do czytania tego jednego tempa.

**Rozwiązanie.** `WPM_JITTER = 7.0` (13–27 WPM) i trening od nowa.
Zmierzony skutek: koperta tempa 10–30 WPM, przy 750 Hz od 98 do 100%.

**Wniosek ogólny**, wart więcej niż sama poprawka: dokładność walidacyjna
mierzy tylko to, co jest w rozkładzie zbioru. Stąd `tools/koperta.py` —
przemiata tempo i ton po siatce i pokazuje, GDZIE model milknie.

---

### Odjazd nośnej kończył dekodowanie — i nadal by kończył

**Objaw, zaobserwowany na modelu AG1LE.** Dekodowanie idzie 1:1, po czym
ton odjeżdża odrobinę w bok i odczyt się urywa. Nie pogarsza się — ustaje.

**Dlaczego tak się dzieje.** Sieć uczona na wąskim rozkładzie tonu widzi
przestrojony sygnał jako coś, czego nigdy nie widziała. Nie ma powodu
zgadywać „to pewnie to samo, tylko wyżej" — dla niej to inny obraz.

**To NIE jest wada, którą naprawia się treningiem.** Poszerzenie rozkładu
tonu na całe 400–1200 Hz dałoby odporność, ale kosztem SELEKTYWNOŚCI:
model przestałby ignorować obcą stację kilkadziesiąt herców obok, a na
paśmie to jest częstszy przypadek niż rozstrojenie. Wybór jest świadomy.

**Zabezpieczenie: `dsp/tune.py`.** Pętla śledząca ton przestraja sygnał
PRZED front-endem, więc do sieci zawsze trafia ton nominalny. Zakresy:

| | |
|---|---|
| zaczep | całe pasmo `FMIN`–`FMAX`, czyli 400–1200 Hz |
| nadążanie | `CAPTURE_HZ = 12` Hz na krok 50 ms, czyli do **240 Hz/s** |
| wybieg bez sygnału | `HOLD_S = 3` s |

**Zmierzone na prawdziwych nagraniach** (16.09.2026, `tools/nagrania.py`):
zaczep w **100% czasu na wszystkich czterech**, mediany tonu 700, 750,
750 i 839 Hz. Czyli pętla robi dokładnie to, do czego jest.

**DWIE RÓŻNE KOPERTY — i łatwo je pomylić.** `tools/koperta.py` podaje
obraz sieci WPROST, bez przestrajania, więc jego 670–830 Hz to koperta
**samej sieci**. Tolerancja CAŁEGO UKŁADU to 400–1200 Hz i wyznacza ją
`tune.py`, nie model. Mieszanie tych dwóch liczb prowadzi albo do paniki
(„model czyta tylko 160 Hz pasma"), albo do złudzenia („mamy 800 Hz
zapasu"), zależnie od tego, którą się weźmie.

**Pułapka, która właśnie się zacieśniła.** Zwiększenie zbioru z 200 tys.
do 1 mln ZWĘZIŁO kopertę sieci: przy 650 Hz trafienia spadły z 40–82% do
0–20%. Lepszy model to ostrzejsze milczenie poza rozkładem. Znaczy to,
że **udział `tune.py` w działaniu układu rośnie z każdą poprawą modelu**.
Gdy pętla zgubi zaczep, odczyt nie pogorszy się — zniknie, dokładnie tak
jak w AG1LE. Stąd `lock_report()` podaje procent czasu z zaczepem i stąd
ta liczba jest w raporcie z nagrań: to jest wskaźnik, który trzeba
obserwować, a nie założyć.

---

### PLL na nośną uciekał na szum poniżej pasma

**Objaw, luty 2026.** Operator: „miałem coś w rodzaju PLL na nośną, ale
nie zawsze okno ustawiało się na sygnale — szczególnie jak szum na
f{0..300} był silny, to przeskakiwało na szum zamiast być w oknie
f{500–1200}".

**Dlaczego to jest gorsze, niż wygląda.** Fałszywy zaczep nie daje gorszego
odczytu, tylko przestraja cały front-end w bok — czyli działa jak celowe
rozstrojenie odbiornika. Sieć dostaje wtedy pasmo, w którym nadania nie
ma wcale. Objawem jest cisza, a przyczyna siedzi dwa moduły wcześniej.

**Dlaczego nasza pętla tego nie robi.** `dsp/tune.py`, wybór prążka:

```python
band = (f >= fmin) & (f <= fmax)                    # 400-1200 Hz
k = int(np.flatnonzero(band)[np.argmax(sp[band])])  # argmax TYLKO w paśmie
```

Szum poniżej 400 Hz **nie bierze udziału w wyborze**. Do tego trzy
rzeczy, które się składają:

- tło to **mediana mocy w paśmie**, więc silny szum podnosi także próg
  i zamiast fałszywego zaczepu daje BRAK zaczepu — a milczenie jest tu
  poprawnym zachowaniem, bo zmyślona częstotliwość przesunęłaby front-end;
- okno analizy to Hann (listki boczne −31 dB, opadające 18 dB/oktawę),
  więc przeciek z 50–100 Hz w okolice 400 Hz jest pomijalny;
- po zaczepieniu wybór zawęża się do `CAPTURE_HZ = 12` Hz wokół bieżącej
  estymaty, więc pojedynczy trzask nie porywa pętli.

**To było twierdzenie o kodzie, nie pomiar** — a takie twierdzenia
przestają być prawdziwe po refaktoryzacji, cicho. Dlatego 17.09 doszedł
`diag.py` **TEST 16**: nadanie 750 Hz plus dudnienie i przydźwięk
50/100/150/250 Hz o 20 dB silniejsze od niego. Sprawdza, że zaczep
zostaje w paśmie, że nadal wskazuje ton nadania, i że sam szum bez
sygnału nie produkuje zaczepu byle gdzie.

**Czego to NIE chroni.** Silne zakłócenie WEWNĄTRZ 400–1200 Hz — obca
stacja, nośna — może przejąć pętlę. To nie jest błąd, tylko ta sama
sytuacja, w której jest człowiek. Widać to na `radio1`: dwie stacje
55 Hz od siebie (790 i 845 Hz), mediana zaczepu 839 Hz — pętla wybrała
mocniejszą, nie tę, której chcemy.

**Odpowiedzią NIE jest zawężanie filtra.** Napisałem tak najpierw i było
to błędne: przy odstępie 55 Hz filtr 250 Hz przepuszcza obie stacje,
a zawężenie na tyle, żeby odciąć jedną, ucięłoby też drugą razem z jej
wstęgami kluczowania. Operator w tej sytuacji używa **filtra notch** —
wycina jedną konkretną częstotliwość i zostawia resztę pasma.

To są dwa różne narzędzia do dwóch różnych przypadków:

| | wąski filtr (250 Hz) | notch |
|---|---|---|
| co robi | przepuszcza okno wokół tonu | wycina jedną częstotliwość |
| kiedy | zakłócenie DALEKO w paśmie | zakłócenie BLISKO sygnału |
| na `radio1` | nie pomoże | to jest to |

---

### Zbiór trafiał do pamięci karty zamiast do RAM

**Objaw.** Trening padał po minucie na zbiorach większych niż 200 tys.
próbek. `FailedPreconditionError: Failed to allocate scratch buffer for
device 0`. Kosztowało dwie noce, bo szukałem w dwóch złych miejscach:
w OOM killerze systemu i w limicie 2 GB na protobuf.

**Przyczyna.** `tf.data.Dataset.from_tensor_slices` tworzy stałą na
urządzeniu DOMYŚLNYM, a gdy widziana jest karta, domyślnym jest GPU.
RTX 3050 ma 6144 MiB; 200 tys. próbek to 790 MB i mieściło się,
400 tys. to 1,6 GB i już nie.

**Rozwiązanie.** `with tf.device("/cpu:0")` wokół tworzenia zbioru.

**Zabezpieczenie na przyszłość.** `diag.py` TEST 15 uruchamia całą ścieżkę
danych treningowych na 64 próbkach, jako etap 2 nocy — czyli PRZED
godzinnym generowaniem zbioru. Wszystkie trzy błędy, które zabrały noce
10, 11 i 14 września, zostałyby przez niego złapane w kilka sekund.

---

### „Znaki krótkie są gubione" — OBALONE pomiarem

**Obserwacja, od której się zaczęło.** Na `mic3` odczyt zawierał `Q2B`,
`Q2BB`, `Q2BNN` — brakowało `S` (`...`) i `N` (`-.`), a czytane były
`Q` (`--.-`), `2` (`..---`), `B` (`-...`). Wniosek narzucał się sam:
sieć gubi znaki krótkie.

**Dlaczego to była słaba przesłanka.** Obserwacja pochodziła z zupy
znaków na czterech nagraniach, z których tylko jedno ma pełną treść.
Nie było wiadomo, ile razy krótki znak w ogóle wystąpił.

**Pomiar, 17.09.2026** — `tools/koperta.py`, 3000 próbek Z ETYKIETĄ,
pogrupowane po długości kodu:

| elementów | próbek | trafień | znaki |
|---|---|---|---|
| 1 | 154 | 98,1% | E T |
| 2 | 321 | **99,7%** | A I M N |
| 3 | 678 | 99,1% | D G K O R S U W |
| 4 | 1028 | 98,6% | B C F H J L P Q V X Y Z |
| 5 | 819 | 98,5% | cyfry |

Krótkie (1–2 elementy) **99,2%**, długie (4–5) **98,6%**. Różnica
0,6 punktu procentowego — i to na korzyść KRÓTKICH.

**Hipoteza jest obalona.** Sieć nie ma z krótkimi znakami żadnego
problemu; jeśli już, czyta je odrobinę lepiej.

**Gdzie więc naprawdę giną.** Nie w sieci, tylko DALEJ — w dekodowaniu
przesuwanym oknem. Długi znak trwa dłużej, więc widzi go więcej okien,
zbiera więcej zdarzeń i wygrywa przy scalaniu. Krótki znak, otoczony
dłuższymi sąsiadami w oknie 2,56 s, przegrywa konkurencję o zdarzenie —
choć sam w sobie jest rozpoznawany bez trudu.

**Dlaczego to ważne.** Przekierowuje pracę. Gdyby hipoteza była prawdziwa,
trzeba by zmieniać architekturę albo rozkład treningowy. Skoro jest
fałszywa, cała poprawa leży w ETAPIE DEKODOWANIA — tam gdzie działa
scalanie powtórzeń i gdzie działałby CTC.

---

### Więcej danych: prawo potęgowe i jego koniec

**Zmierzone na trzech punktach:**

| zbiór | dokładność | błąd | `val_loss` min |
|---|---|---|---|
| 200 tys. | 97,51% | 2,49% | 0,1224 |
| 1 mln | 98,73% | 1,27% | 0,0637 |
| 1,6 mln | 98,95% | **1,05%** | 0,0512 |
| 4 mln (rotacja) | 99,34% | **0,66%** | 0,0288 |
| 10 mln (rotacja, 20 epok) | 99,46% | **0,54%** | 0,0211 |

Błąd spada jak `n^-0,41`, i wykładnik jest zgodny na obu krokach
(0,418 przy pięciokrotnym zwiększeniu, 0,405 przy 1,6-krotnym). Trzy
punkty to mało na prawo, ale zgodność jest uderzająca.

**Czwarty punkt, noc 06.10** (`out/RANO.txt`, `runs/dpu_4000000`, pierwszy
trening na raty). Prawo przewidywało 0,72%, wyszło **0,66%**. Wykładnik
między 1,6 a 4 mln to ≈ −0,51, więc krzywa nie wypłaszcza się, a nawet
lekko przyspiesza. Walidacja przy rotacji pochodzi z jednej części
(80 tys. próbek), stąd niepewność ±0,03 pkt. Na nagraniach: w kolejności
8/9 (było 6/9 przy 1 mln), w całości 5/9 (było 4/9).

**Piąty punkt, noc 08/09.10** (`runs/dpu_10000000`, 20 epok zamiast 40,
402 min treningu). Prawo przewidywało 0,41–0,45%, wyszło **0,54%**.
Wykładnik między 4 a 10 mln to ≈ −0,22 — krzywa się WYPŁASZCZA, po raz
pierwszy wyraźnie. Uczciwie porównując tę samą liczbę epok (20): 4 mln
99,32%, 10 mln 99,44%, czyli wykładnik ≈ −0,25 — wniosek ten sam.
Na nagraniach bez poprawy: w całości 5/9 (bez zmian), w kolejności 6/9
(było 8/9 — różnica to jedno nagranie, `mic3`, gdzie zgubione zostały S
w SQ2BVN; przy 9 słowach to w granicach szumu, ale poprawy na pewno nie
ma). Po scaleniu 0,35 s: w całości 6/9.

**Wniosek.** Dźwignia „więcej danych" słabnie na syntetyku i nie dała nic
na antenie. To potwierdza wpis o krótkich znakach: straty są w etapie
dekodowania, nie w sieci. Kolejne 15 mln próbek (~1 doba liczenia) za
przewidywane ~0,1 pkt na syntetyku nie jest teraz warte nocy.

**Co z tego wynika dla kolejnych kroków:**

| cel | potrzeba danych | w pamięci (szczyt 2,5x) |
|---|---|---|
| błąd 0,75% | 3,6 mln | 37 GB |
| błąd 0,50% | 9,8 mln | 100 GB |
| błąd 0,25% | 53 mln | 543 GB |

~~**Dźwignia jest wyczerpana na tej maszynie.**~~ Było tak do 23.09:
przy limicie WSL 28 GB mieściło się najwyżej 2,1 mln próbek, czyli
około 0,94%. **Sufit pamięci został zdjęty** — patrz wpis niżej.
Zostaje drugi, nieusuwalny koszt: generowanie 9,8 mln próbek to
jedenaście godzin, a trening kolejnych siedem.

**I nie o to chodzi.** Błąd na syntetyku nie jest wąskim gardłem pracy
na antenie — dowodzi tego wpis wyżej o znakach krótkich. Tam, gdzie
projekt naprawdę traci, nie pomoże ani jedna próbka więcej.


---

### Sufit wielkości zbioru siedział w RAM-ie, nie w dysku

**Objaw.** Przy zbiorze powyżej ~2,1 mln próbek trening nie ruszał:
strażnik w `load_dataset` przerywał z rachunkiem pamięci, a bez strażnika
proces ginął od OOM killera bez żadnego komunikatu. Prawo potęgowe
(wpis wyżej) mówiło jednocześnie, że właśnie tam trzeba iść.

**Przyczyna.** Cały zbiór szedł do pamięci naraz, a w drodze do
`model.fit()` obrazy istnieją w około 2,5 kopiach. Nie było w tym błędu —
było założenie, że zbiór musi leżeć w całości. Założenie z czasów, gdy
dane mieściły się bez trudu.

**Dlaczego nie naprawiono tego wcześniej.** Bo nie było wiadomo, czy to
się opłaca. Wymiana części w trakcie epoki ma sens tylko wtedy, gdy
czytanie z dysku jest tanie wobec liczenia na karcie, a tego nie da się
zgadnąć — trzeba zmierzyć. Pomiar (22.09, `out/hdd.log`):

    dd if=czesci/morse_200000_00.npz of=/dev/null bs=1M
    862 MB w 2,99 s  =  289 MB/s

Część 818 MB wczytuje się w 2,8 s. Przy dziesięciu częściach to 28 s na
epokę wobec kilku minut samego liczenia — narzut rzędu procenta. **Gdyby
dane leżały na pendraku (~40 MB/s), ta sama rotacja kosztowałaby 3,5
minuty na epokę i nie byłaby warta zachodu.** Pomiar był warunkiem
decyzji, a nie ciekawostką — i to jest tu rzecz do zapamiętania.

**Co pomogło.** `ZbiorNaRaty` w `train_rtx.py`: części wczytywane po
kolei, w pamięci leży jedna (~820 MB) plus zbiór walidacyjny. Sufit
przenosi się z RAM-u na pojemność dysku, czyli z 2,1 mln na rząd
wielkości więcej.

Dwie decyzje w środku, obie nieoczywiste:

- **Walidacja pochodzi z jednej części i zostaje w pamięci na stałe.**
  Części różnią się ziarnem, nie rozkładem, więc jedna jest
  reprezentatywna. Gdyby walidacja zmieniała się razem z częścią, skoki
  krzywej `val_*` mówiłyby o podmianie danych, a nie o uczeniu —
  i `ReduceLROnPlateau` reagowałby na szum.
- **`.repeat()` w potoku jest konieczne**, choć epoka to dokładnie jeden
  przebieg. Keras przy podanym `steps_per_epoch` nie odtwarza iteratora
  na początku kolejnej epoki. Bez `.repeat()` pierwsza epoka policzyłaby
  się normalnie, a druga wywróciła na `ran out of data` — po kilkunastu
  minutach, w nocy, bez nikogo przy maszynie.

**Gdzie mieszka.** `ZbiorNaRaty` w `train_rtx.py`, flaga `--rotacja`.
W `noc.sh` dziewiąta pozycja `ROTACJA` (`auto` domyślnie: włącz, gdy
zbiór się nie mieści — zamiast przerywać noc). Sprawdza to TEST 15f
w `diag.py`, w tym najważniejsze: że próbki walidacyjne nie przeciekają
do treningu przez dwie epoki. Gdyby przeciekały, `val_accuracy` byłaby
zawyżona i cała seria pomiarów prowadziłaby na manowce, nie zgłaszając
niczego.

---

### Skrypt `hdd_repo.sh` nie umiał dokończyć własnej przerwanej roboty

**Objaw.** Na maszynie treningowej `git pull --ff-only` odpowiadał
`There is no tracking information for the current branch`, a `hdd_repo.sh`
uruchomiony po to, żeby to naprawić, mówił `To już jest repozytorium`
i wychodził. Druga droga powrotu wyników — ta niezależna od pendraka —
nie istniała, a komunikat brzmiał uspokajająco.

**Przyczyna.** Pierwsze uruchomienie (22.09) doszło do `git fetch`
i wywróciło się na `Could not resolve host: github.com` — maszyna nie
miała w tym momencie sieci. Zostawiło repozytorium z `origin`, ale bez
historii i bez śledzenia. Skrypt sprawdzał jedną rzecz: czy istnieje
katalog `.git`. Istniał, więc od tej chwili każde uruchomienie wychodziło
bez zrobienia czegokolwiek.

**Co pomogło.** Zamiast pytać „czy jest `.git`", skrypt bada trzy
warunki: jest `origin`, jest choć jeden commit, gałąź kogoś śledzi.
Przy braku któregokolwiek kontynuuje zamiast wychodzić. Przy okazji:
`git rev-parse --abbrev-ref HEAD` na gałęzi bez commitów wypisuje słowo
`HEAD` **i jednocześnie zwraca błąd**, przez co w logu pod `gałąź: HEAD`
stało osierocone `<brak>` z gałęzi awaryjnej.

Doszedł też warunek STOP: gdyby na HDD leżały własne commity spoza
`origin` (np. nocne z etapu 7), `reset --mixed` wypchnąłby je poza
historię — pliki zostałyby, ale zapis o tym, co i kiedy zmierzono,
przepadłby. Teraz skrypt się wtedy zatrzymuje i pokazuje, co to jest.

**Ogólniejsza nauka.** Skrypt, który wywraca się w połowie, musi umieć
rozpoznać własną niedokończoną robotę. Sprawdzanie „czy zrobione"
po jednym śladzie (istnieje katalog) zamiast po **skutku** (działa to,
o co chodziło) daje właśnie taki układ: cicho zepsuty i odporny na
powtórzenie.

**Gdzie mieszka.** Nigdzie: `hdd_repo.sh` usunięty 08.10 razem z całym
przenoszeniem pendrakiem (wpis niżej o nocy 28.09). Nauka zostaje.

### Start środowiska kosztował 70 s, bo venv leżał za drvfs

**Objaw.** Maszyna na 100% procesora, karta bezczynna, wiatraki milczą —
i tak przez minuty, zanim cokolwiek się policzy. Wyglądało to jak trening,
który nie umie użyć karty. 22.09 noc została przerwana Ctrl+C w trakcie
`import wrapt` **wewnątrz** importu TensorFlow.

**Zła droga, w którą poszedłem pierwszy.** Uznałem, że potok wejściowy
głodzi kartę, i zacząłem szukać w `tf.data`. Nie miało to poparcia
w danych: ostatni prawdziwy trening był 17.09, a przez kolejne dni
chodziło wyłącznie generowanie (z założenia procesorowe) i importy.

**Druga zła droga: zmierzyłem nie to.** `dd` dał 115 MB/s dla kopii
i 1,7 GB/s dla odczytu z ext4. Ta druga liczba jest **powyżej fizycznego
sufitu SATA3** (~550 MB/s) — `drop_caches` czyści pamięć podręczną
Linuksa w środku, ale plik ext4 WSL-a to VHDX na dysku Windows i to host
go buforuje. A przede wszystkim: import biblioteki nie jest ograniczony
przepustowością, tylko **latencją na plik**, której sekwencyjny `dd`
w ogóle nie dotyka.

**Pomiar, który rozstrzygnął** (`srodowisko/pomiar_dysku.sh`, 24.09):

| | drvfs (`v9fs`) | ext4 (WSL) | stosunek |
|---|---|---|---|
| zapis drobnych plików | 270 plik/s | 3075 plik/s | 11,4× |
| odczyt drobnych plików | 174 plik/s | 2190 plik/s | **12,6×** |
| jeden duży plik | 257 MB/s | 4,6 GB/s (zawyżone) | — |
| **import TensorFlow** | **69,6 s** | — | — |

Różnica siedzi w latencji na plik, nie w przepustowości. TensorFlow to
kilkanaście tysięcy drobnych plików, a `/mnt/...` płaci narzut na każdym
otwarciu osobno.

**Co z tego wynika.** Przenosi się to, co składa się z tysięcy małych
plików (`venv_gpu`), a **nie** to, co jest kilkoma wielkimi (zbiór
treningowy — 257 MB/s w zupełności wystarcza rotacji części, która
potrzebuje ~3 s na część). Koszt ponosi się przy KAŻDYM etapie nocy,
bo każdy woła pythona od nowa.

**Gdzie mieszka.** `srodowisko/pomiar_dysku.sh`; etap środowiska
w `noc.sh` mierzy czas importu przy każdym uruchomieniu i ostrzega, gdy
venv jest pod `/mnt/` i start przekracza 20 s. Przeniesienie:
`export CW_VENV=$HOME/venv_gpu` i `./srodowisko/setup_gpu_env.sh`.

---

### Noc przepadła na kontroli drogi, której ta noc nie używała

**Objaw.** 24.09 `diag.py` dał 82/83 i noc się zatrzymała przed
treningiem. Jedyna nieudana kontrola dotyczyła zbioru **na raty**, przy
zbiorze 1,6 mln próbek — który mieści się w pamięci, więc rotacja i tak
nie miała być włączona.

**Przyczyna, podwójna.** Sama awaria siedziała w **teście**, nie
w mierzonym kodzie: po `_do_float` obraz ma dodatkowy wymiar kanału, więc
`img[:, 0, 0]` daje kształt `(partia, 1)` zamiast `(partia,)`, numery
próbek robią się listami jednoelementowymi i `set()` wywala
`TypeError: unhashable type: 'list'`. Rzeczy istotne przeszły: walidacja
nie przeciekała, a potok wydawał dane także w drugiej epoce.

Druga połowa przyczyny jest w `noc.sh`: każda nieudana kontrola
przerywała noc, niezależnie od tego, czy dotyczy drogi, którą ta noc
w ogóle pojedzie.

**Co pomogło.** Test poprawiony (`np.squeeze` przed indeksowaniem).
W `noc.sh` decyzja o rotacji przeniesiona PRZED `diag.py`, żeby noc
wiedziała, czego użyje, a nieudana kontrola zbioru na raty przy
wyłączonej rotacji daje ostrzeżenie zamiast przerwania.

**Czego NIE zmieniono i dlaczego.** Zasada „trening na niespójnym
łańcuchu to zmarnowana noc" zostaje twarda. Wyjątek jest wąski,
dopasowany po nazwie kontroli — gdy nazwa się zmieni, dopasowanie
przestanie działać i noc się zatrzyma. Pomyłka idzie więc w tę stronę,
w którą jest bezpieczniej.

**Gdzie mieszka.** TEST 15f w `diag.py`, obsługa awarii diagu w `noc.sh`.

---

### Pomiar przepustowości mierzył inny kod niż noc

**Objaw.** Noc 06.10, `out/noc_20261006_0004_przepustowosc.log`: „sam
model na karcie" 2593 próbek/s (98,7 ms/krok), „trening" 1275 próbek/s
(200,7 ms/krok). Ten sam trening tej samej nocy szedł 31 ms/krok, czyli
~8258 próbek/s. Narzędzie, które miało rozstrzygnąć, co wyznacza tempo,
pokazywało liczby 3–6 razy za niskie. Werdykt („karta") wyszedł dobry
przypadkiem, a ostrzeżenie „traci się na styku" było fałszywe.

**Przyczyna, podwójna.**
- Pomiar B liczyła własna pętla (`tf.function` + `GradientTape`). Keras 3
  w `model.fit()` kompiluje krok przez XLA (`jit_compile="auto"`), a ta
  pętla nie. Czyli pomiar INNEGO kodu niż ten, który trenuje.
- Pomiar C liczył całe `fit()` od pierwszego kroku, razem z budową grafu
  i kompilacją XLA (kilka sekund rozłożone na 120 kroków).

**Co pomogło.** B i C idą teraz przez to samo `model.fit()` co noc,
z rozgrzewką 10 kroków. Czas mierzy callback od końca ostatniego kroku
rozgrzewki do końca ostatniego kroku — w JEDNYM `fit()`, bo każde nowe
`fit()` od nowa napełnia bufor shuffle (50 tys. próbek). Callback czyta
`loss`, więc czeka na wykonanie kroku, a nie tylko na jego wysłanie.

**Zmierzone 08.10, RTX 3050, partia 256, dwa przebiegi:**

| | było (06.10) | jest | jest, powtórka |
|---|---|---|---|
| A. potok | 363 874/s | 340 717/s | 364 932/s |
| B. model | 2 593/s | **8 954/s** (28,6 ms) | 8 904/s (28,8 ms) |
| C. trening | 1 275/s | **8 741/s** (29,3 ms) | 8 669/s (29,5 ms) |

C zgadza się z nocą (31 ms/krok — reszta to pasek postępu i walidacja).
C ≈ B, a potok jest 40 razy szybszy: **wąskim gardłem jest karta**, teraz
już z pomiaru, nie przypadkiem.

**Ogólniejsza nauka.** Pomiar składnika ma używać tej samej ścieżki
wykonania co całość. „Mniej więcej to samo" (własna pętla zamiast
`fit()`) potrafi różnić się kompilatorem, a wtedy porównanie A–B–C nie
ma sensu.

**Gdzie mieszka.** `tools/przepustowosc.py` (`zmierz_fit`), etap
PRZEPUSTOWOSC w `noc.sh`.

---

### Noc 28.09 liczyła starym kodem i nic tego nie pokazało

**Objaw.** Noc 28.09 (`out/noc_20260928_2349.log`) stanęła na `diag.py`
82/83: `zbiór na raty`, `TypeError: unhashable type: 'list'`. To był
dokładnie błąd z nocy 24.09, poprawiony już wtedy (wpis wyżej: „Noc
przepadła na kontroli drogi, której ta noc nie używała"). Noc wykonała
kod sprzed poprawki, a żaden log nie mówił, jaki kod się wykonał.

**Przyczyna.** Kod żył w dwóch miejscach: powstawał na komputerze
w pracy, a na maszynę treningową jechał pendrakiem przez `na_hdd.bat`.
Na HDD powstał w międzyczasie katalog `.git` (`hdd_repo.sh`), a
`na_hdd.bat` na jego widok przestawał kopiować kod, żeby nie nadpisać
repozytorium. `git pull` tam też nie działał (wpis wyżej o `hdd_repo.sh`).
Kod na HDD zamarzł, a skrypt kopiujący kończył się bez błędu.

**Co pomogło, w dwóch krokach.**
1. 05–08.10, gałąź `przebudowa-wersji`: paszport na starcie nocy.
   Najpierw był to spis odcisków plików (`wersja.sh`, `WERSJA.txt`)
   sprawdzany twardo, bo na HDD nie było działającego gita.
2. 08.10 komputer w pracy odpadł i wszystko przeszło na maszynę
   treningową: jedno repozytorium git tam, gdzie liczy noc. Przyczyna
   zniknęła, bo nie ma już drugiej kopii kodu, która mogłaby się
   rozjechać. Spis odcisków zastąpił commit. `na_hdd.bat`, `z_hdd.bat`,
   `bvn*.bat`, `hdd_repo.sh`, `mount_pendrak.sh`, `porzadki.sh`,
   `wersja.sh` i `git bundle` zostały usunięte.

**Decyzja operatora, 08.10.** Kod niezgodny z commitem NIE zatrzymuje
nocy. Zapomniany commit nie może kosztować nocy. Zamiast tego pełna
różnica idzie do `out/noc_<stempel>_kod.diff`, więc wynik nadal da się
przypisać do dokładnego kodu.

**Ogólniejsza nauka.** Wynik, o którym nie wiadomo, jaki kod go policzył,
nie jest pomiarem. Wersja musi stać przy wyniku, nie tylko w logu: logi
giną, a model i zbiór są używane przez kolejne noce.

**Gdzie mieszka.** Paszport w `noc.sh` (commit, gałąź, `*_kod.diff`).
`train_rtx.py` `kod_wersja()` zapisuje wersję w każdej części zbioru
(pole `kod`) i w `state.json` (lista `kod`: od której epoki jaka wersja).
`noc.bat` robi `git push` z Windows, bo tylko tam są poświadczenia.

---

### Noc brała stary venv, choć nowy był gotowy

**Objaw.** Ta sama noc 28.09: `już aktywne — nie ruszam`, venv spod
`/mnt/c/...` i `import tensorflow: 61 s` przy każdym etapie. Szybki
`~/venv_gpu` (2–3 s, wpis wyżej o drvfs) był już założony.

**Przyczyna, podwójna.**
- `noc.sh` miał skrót: jeśli w powłoce działa już Python z TensorFlow,
  środowiska nie ruszał. W powłoce akurat był aktywny stary venv, więc
  wygrał bez śladu w logu.
- Rada „wpisz `export CW_VENV=...` do `.bashrc`" nie mogła zadziałać
  z `noc.bat`. Ten uruchamia `wsl.exe -- ./noc.sh` bez interaktywnej
  powłoki, a wtedy `~/.bashrc` w ogóle nie jest czytany. Przy ręcznym
  `./noc.sh` działało, więc wyglądało na poprawne.

**Co pomogło.** Środowisko wybiera ZAWSZE `srodowisko/rtx3050_setenv.sh`,
bez skrótu, a ścieżka nie zależy od zmiennej. Kolejność: `$CW_VENV`, potem
`~/venv_gpu`, potem venv projektu. Wygrywa pierwszy KOMPLETNY (ma
`bin/activate` i zainstalowany tensorflow), sprawdzany po katalogu, nie
importem. Poprzedni venv jest czyszczony z `PATH` i `LD_LIBRARY_PATH`.
Paszport wypisuje wszystkich kandydatów i powód wyboru.

**Ogólniejsza nauka.** Skrót „już działa, nie ruszam" zamienia jawny wybór
w przypadkowy stan powłoki. Skrypt bezobsługowy ma za każdym razem ustalać
środowisko tą samą regułą i mówić w logu, co wybrał.

**Gdzie mieszka.** `srodowisko/rtx3050_setenv.sh`, etap 0 i paszport
w `noc.sh`.

---

### Dekoder fcn: powtórzenia znikły u źródła — ale syntetyk i radio się rozjechały

**Objaw, który to otworzyło.** Odczyty typu `CCQQQCCCC` (wpis „Powtórzenia
tego samego znaku") i gubienie krótkich znaków przy dekodowaniu
przesuwanym oknem (wpis „Znaki krótkie są gubione" — OBALONE). Oba
wskazywały na etap dekodowania, nie na sieć.

**Co zrobiono, 09.10.** Architektura `fcn`: sam splot, wyjście = znak na
każdy krok 40 ms (64 kroki na okno), uczona na etykietach na ramkę (`yf`,
z konstrukcji generatora — bez CTC). Odczyt: cisza dzieli odcinki, znak
odcinka to głos całego odcinka (`dekoduj_kroki`), nagranie zszywane ze
środków okien. Miara porównywalna z `dpu`: „środkowy znak".

**Zmierzone:**

| | dpu 10 mln | fcn próba (0,4 mln, 5 ep.) | fcn 10 mln (12 ep.) |
|---|---|---|---|
| środkowy znak (syntetyk) | 99,46% | 98,19% | **99,69%** |
| mic2 + mic3 (9 słów) | 5/9 | **9/9** | 7/9 |
| nagrania z USB IC-7300 (15 słów) | — | 1/15 | 1/15 |
| koperta tonu (≥ 50%) | 650–850 Hz | 650–750 Hz | **750 Hz** |
| krok treningu | 31 ms | 66 ms | 62 ms |

Powtórzenia zniknęły: scalanie 0,35 s nie zmienia już odczytu (różnica
0 słów). Na syntetyku fcn 10 mln ma błąd 0,31% wobec 0,54% dpu.

**Ale.** Dłuższy trening na większym syntetyku POGORSZYŁ odczyt
prawdziwych nagrań z mikrofonu (9/9 → 7/9: zgubione oba SQ2BVN na mic3)
i ZWĘZIŁ kopertę tonu do jednej kolumny 750 Hz. To ten sam wzór co we
wpisie „Więcej danych zwęża kopertę tonu": lepsze dopasowanie do
rozkładu generatora = ostrzejsze milczenie poza nim. 9 słów to mało
(różnica 2 słów), więc to obserwacja, nie prawo — ale kierunek jest
zgodny z wcześniejszym.

**Nagrania z pasma przez USB (IC-7300, 09.10) czytają oba modele fcn
źle**: z 15 słów tylko LA3WAA w całości. Przyczyna zmierzona na
wodospadzie: jasny pas szumu filtra p.cz., AGC w przerwach, trzaski
kluczowania — czego generator nie robi (NOTATKI, 09.10 wieczór).

**Wniosek.** Wąskim gardłem przestał być dekoder, a stał się GENERATOR:
dalsze trenowanie na tym samym syntetyku poprawia syntetyk i nic albo
gorzej na antenie. Następny krok to prawdziwe tło w danych (bank szumu
`probki/szum/`), a test to nagrania z pasma, nie walidacja.

**Gdzie mieszka.** `--arch fcn` w `train_rtx.py`, `dsp/sekwencja.py`,
`tools/nagrania.py` (sam rozpoznaje fcn), `diag.py` TEST 18,
`noc.sh` 10. pozycja = arch.

---

### Prawdziwe tło w generatorze — pierwsza noc (10.10)

**Co zrobiono.** Połowa klipów dostaje tło z `probki/szum` (pusty kanał
IC-7300 przez USB, 80 i 40 m, filtry 200–1250 Hz): pas szumu filtra przy
tonie stacji, ARW zawsze, jasność pasa 0–17 dB, stacja przez SNR −3…20 dB
(TEST 19). Noc: 4 mln próbek w `czesci_rt/`, fcn, 12 epok
(`runs/fcn_4000000_czesci_rt`).

**Zmierzone** — ten sam komplet nagrań dla trzech modeli fcn (w całości /
w kolejności):

| | fcn próba | fcn 10 mln | **fcn 4 mln + prawdziwe tło** |
|---|---|---|---|
| mic2 + mic3 (9 słów) | 9/9 · 9/9 | 7/9 · 7/9 | 7/9 · 8/9 |
| SN0FMT ×3 (12 słów) | 0 · 4 | 0 · 4 | **6 · 8** |
| F5OHS, DP75HSC, LA3WAA, LA4CIR, OK1FPS (5) | 2 · 2 | 2 · 2 | 0 · **4** |
| **radio razem (17 słów)** | 2 · 6 | 2 · 6 | **6 · 12** |

Na odczytach widać różnicę jakościową: znacznie mniej ciągów `0` (pas
szumu przestał być kreską), SN0FMT czytany jako
`…QSTDEEN0FMQ…SN000FMT…TEST`, w LA4CIR pojawiają się kawałki tekstu QSO
(`NAME`, `CALL`).

**Uczciwie o tym, czego to NIE dowodzi.**
- Prawie cały zysk „w całości" jest na SN0FMT — a bank szumu nagrano tego
  samego wieczoru, na tej samej częstotliwości (3565 kHz). To przeciek
  warunków (nie samych próbek) i wynik jest tam optymistyczny.
- Na pozostałych pięciu stacjach „w całości" spadło z 2/5 do 0/5
  (DP75HSC i LA3WAA, czytane wcześniej w całości, teraz tylko we
  fragmentach), a „w kolejności" wzrosło z 2/5 do 4/5. Wynik mieszany.
- Nowy błąd: podwojone litery (`1FFPSS1FFP` przy OK1FPS) — odczyt dzieli
  jeden znak na dwa odcinki. Hipoteza: ARW i pas szumu robią krótkie
  „dziury" w środku elementu, a `dekoduj_kroki` dzieli odcinki ciszą.
- Walidacja na syntetyku (97,77% środkowego znaku) nie jest porównywalna
  z wcześniejszymi — połowa zbioru ma teraz trudne, prawdziwe tło.

**Wniosek.** Kierunek jest dobry (radio „w kolejności" 6 → 12 z 17,
koniec ciągów `0`), ale bank szumu jest za mały i za jednorodny (jeden
wieczór, dwa pasma), a test częściowo z tych samych warunków. Następne:
nagrania szumu i stacji z innych pasm i pór (20 m), i test tylko na
stacjach spoza warunków banku.

**Gdzie mieszka.** `dsp/radio.py` i `train_rtx.py` (`bank_szumu`,
`szum_prawdziwy`, `receive`), stałe `REAL_NOISE_*` w `dsp/config.py`,
TEST 19 w `diag.py`, bank `probki/szum/`.

---

### Czy prosta baza szumów pomaga — doświadczenie kontrolne (11.10)

**Pytanie operatora:** czy prosta baza szumów „lewaruje" dekodowanie —
jeśli słabo, szkoda na nią czasu na tym etapie.

**Układ.** Dwa modele różniące się TYLKO tłem: fcn, 4 mln próbek, 12 epok,
ten sam kod odczytu (ze sklejaniem liter).
- `runs/fcn_4000000_czesci_4m` — stare części, szum syntetyczny
  (`czesci_4m/` = dowiązania twarde do `czesci/..._00-19`)
- `runs/fcn_4000000_czesci_rt` — połowa klipów z bankiem `probki/szum`

**Zmierzone** (w całości / w kolejności):

| grupa nagrań | bez banku | z bankiem |
|---|---|---|
| stacje spoza warunków banku: F5OHS, DP75HSC, LA4CIR, OK1FPS (4 słowa) | 1 / 2 | 0 / 2 |
| warunki jak w banku: SN0FMT ×3 (3565 kHz, ten sam wieczór), LA3WAA (7007, 10 min po szumie 7025) — 13 słów | 1 / 3 | **6 / 10** |
| mikrofon: mic2 + mic3 (9) | 7 / 8 | 7 / 8 |

**Wniosek.** Zysk z banku jest TYLKO tam, gdzie warunki nagrania pokrywają
się z warunkami nagrania szumu (to samo pasmo i wieczór). Na stacjach
niezależnych efektu nie widać — przy 4 słowach nie da się go ani
potwierdzić, ani wykluczyć. Bank z jednego wieczoru uczy sieć TAMTEGO
tła, nie tła w ogóle. Czy bank z wielu pasm i pór przeniósłby się na
inne warunki — hipoteza, niesprawdzona.

**Decyzja (11.10):** priorytet przechodzi na projekt Grawana_od_rana
(zasilanie domu). Dekoder wstrzymany w stanie: generator z bankiem
działa i jest przetestowany (diag 106/106), modele i dane zostają. Wrócić
z niezależnym zestawem testowym (nagrania z 20 m i innych pór).

---

### Poziom zamiast normalizacji, jedna miara S/N (12.10)

**Teza operatora.** Telegrafista nie podkręca szumu do poziomu sygnału.
Za mocno — tłumik; średnio — nic; słabo — filtr. Amplituda i S/N mają
być parametrem treningu, a nie czymś, co „normalizacja wyrówna".

**Pomiar 1 — `auto_gain` przy odczycie** (fcn_4000000_czesci_rt /
fcn_proba, 26 słów, w całości / w kolejności):

| | jak dziś | tylko tłumik | bez korekty |
|---|---|---|---|
| model z bankiem | 13/19 | 13/19 | **3/9** |
| model bez banku | 11/15 | 11/15 | 11/11 |

Na wszystkich 16 nagraniach korekta była ujemna (−2,8…−12,7 dB) —
`auto_gain` działał wyłącznie jako tłumik, „podciągania" przy odczycie
nie ma. Tłumik jest potrzebny; bez niego model z bankiem się sypie.

**Pomiar 2 — X-Ray w jednej skali** (`out/xray_sn.png`). Klipy z bankiem
mają tło jasne, często prawie jak znaki — to generator „podkręca" szum
(jasność pasa 0–17 dB). Nagrania: tło ciemne, znaki jasne. 28% klipów
ze stacją ma szczyt na granicy skali (24 dB), w klipach z bankiem ponad
połowa. S/N syntetyku i banku liczono różnie (0–4 kHz vs filtr p.cz.) —
nieporównywalne.

**Co zrobione.** Jedna miara jak w katalogu odbiornika dla CW: moc nośnej
do mocy szumu w 500 Hz wokół tonu (`C.SN_REF_BW_HZ`, `dsp/sn.py`).
Dwie drogi: ze składowych (generator) i z gotowego audio (nagranie:
ramki znak/przerwa progiem Otsu w wąskim paśmie). Walidacja: od 0 dB
w górę błąd ±0,6 dB (szum biały, różowy, bank; 12–30 WPM); poniżej 0 dB
zawyża do +5 dB. Skoki ARW w banku udawały stację (do +12 dB) — odcina
je warunek koncentracji przyrostu mocy w wąskim paśmie (≥ 0,8).
`tools/sn.py` mierzy nagrania, TEST 20 w `diag.py` pilnuje miary.

**Zmierzone S/N (mediana okien 5 s, 500 Hz):**

| | S/N |
|---|---|
| radio USB: LA4CIR / LA3WAA / DP75HSC / f200 | 4,8 / 7,2 / 10,8 / 10,0 dB |
| radio USB: SN0FMT ×3 / OK1FPS | 14,4–15,5 / 15,6 dB |
| Nagrywanie (7)–(9) (IC-7300, F5OHS…) | 2,8–7,0 dB |
| mikrofon mic1–3 | 26–29 dB |
| trening, syntetyk (po kanale) | mediana 20, 25–75%: 13–26 dB |
| trening, bank (po kanale) | mediana 6,8, 95%: 13,8 dB; 38% klipów < 0 dB lub bez pomiaru |

Klipy z bankiem kończą się na ~14 dB — stacje mocniejsze (SN0FMT,
OK1FPS) przy prawdziwym tle sieć widziała tylko na brzegu. Syntetyk
pokrywa je, ale z innym tłem.

**Przy okazji.** `probki/szum/szum_ic7300_usb_7025kHz_20261009_2135_230Hz_013-047s.wav`
ma ton o S/N 7–12 dB w 7 z 12 okien (koncentracja 0,99). Dekoder czyta
głównie „9"/„0" — nośna albo stacja, nie rozstrzygnięte. Do odsłuchu.

**Generator po zmianie (12.10, ten sam dzień).** `receive()` w
`dsp/radio.py` i `train_rtx.py` (zgodne bit w bit, TEST 12):

1. Stacja powstaje z amplitudą 1; amplitudę dostaje z S/N losowanego
   w jednej mierze, `SN_DB = (-3, 30)`, dla obu rodzajów tła. Usunięte:
   `NOISE_RMS_SPREAD`, `REAL_NOISE_SNR_DB`, `REAL_NOISE_TLO_DB`,
   `REAL_NOISE_RMS_MAX` (poziom szumu wynika teraz z S/N i gałki).
2. Gałka AF osobno: poziom tonu stacji w obrazie `POZIOM_DB = (2, 20)`,
   z `TON_DB_AMP1 = 28,2` (zmierzone). Szeroki szum przy małym S/N —
   ściszenie do `POZIOM_RMS_MAX`.
3. Tłumik jak przy odczycie: szczyt klipu nie wyżej niż `TLUMIK_DB = 17`
   — ta sama stała w `wav2net` i `mic2wav`. Bez niego silna druga stacja
   albo trzask przesterowywały 11,6% klipów.

diag 110/110 (TEST 19 przepisany: S/N z audio = wylosowane, 0% nasycenia,
szczyt ≤ 17 dB). Arkusz `out/xray_sn_po.png`: tło z banku ciemne, S/N
widać jako stopniowanie od „ledwo widać" do „czysto"; klipy z bankiem
przy 10–30 dB wyglądają jak nagrania. Syntetyk przy małym S/N ma szum na
całej szerokości obrazu (odbiornik bez wąskiego filtra) — nagrania tak
nie wyglądają, ale to możliwy przypadek. Poziom stacji w treningu:
mediana ~9 dB, nagrania po tłumiku ~17 dB — pokryte, nie wyśrodkowane.

**Ocena okiem operatora (12.10, wieczór)** — `tools/xray_ocena.py`,
przeglądarka pygame z polem „zły", partia 320 klipów + 32 okna PRAWDZIWYCH
nagrań wymieszane bez oznaczeń (kontrola oka). Wynik `out/ocena/partia1`:

| | złych |
|---|---|
| bank, wąski filtr p.cz. (200–500 Hz) | 84% |
| bank, szeroki filtr (1250 Hz) | 8% |
| syntetyk | 5% |
| **prawdziwe nagrania** | **31/32** |

Kryterium operatora: „czego nie widać na wodospadzie IC-7300". Wodospad
pokazuje widmo PRZED filtrem p.cz., gniazdo USB — ZA filtrem; czarne pola
nad i pod pasem filtra są więc prawdziwe (dowód: `out/ocena/zle_a_prawdziwe.png`).
Ocena trafiła za to w trzy realne błędy, które pod tym kryterium było widać:

1. **Gałka AF zaczepiona o stację** — przy słabej stacji szum szedł „po
   sam dach", jaśniejszy niż jakakolwiek stacja. Prawdziwe radio trzyma
   w ryzach SZUM. Teraz losowany jest poziom szumu w obrazie (`TLO_DB`,
   miara `dsp/sn.tlo_db`: pasma przy tonie, ramki przerw), stacja = szum
   + S/N, potem tłumik 17 dB. Nagrania radiowe tą miarą: 5% −15,0 | 50%
   −5,7 | 95% +3,7 dB; generator (bank, S/N < 16) po zmianie: −14,5 |
   −5,3 | +1,3 dB.
2. **QRM i trzaski dokładane za filtrem p.cz.** — świeciły w czarnym polu
   poza pasem („widma z innego świata"). Teraz przy tle z banku idą przez
   filtr odczytany z widma tego szumu (`radio.filtr_jak_szum`, −38 dB poza
   pasem). QRM ma S/N z `SN_DB` jak nasza stacja (było zawsze 16–33 dB,
   tłumik wtedy chował naszą stację).
3. **Rozbieg ARW** — detektor startował od zera, lewa krawędź świeciła;
   **karta** — szczyt w czasie 4–8× pełnej skali, ogranicznik robił szum
   na całym obrazie. Teraz detektor startuje z poziomu sygnału, a szczyt
   ≤ `KARTA_MAX` (operator ścisza).

Usunięte: `POZIOM_DB`, `TON_DB_AMP1`, `POZIOM_RMS_MAX`, `QRM_AMP`.
diag 113/113. Nowa partia do oceny: `out/ocena/partia2.npz`.

**Partia 2 po poprawkach** (`out/ocena/partia2`): operator przejrzał
22/22 strony — **0 złych na 352** (generator 0/320, nagrania 0/32).

### Znak ucięty krawędzią okna dostaje pełną etykietę (12.10)

**Objaw (operator).** Okno zaczyna się w połowie kreski albo kropki —
„niejednoznaczność i wprowadzanie sieci w błąd".

**Przyczyna.** `frontend.frame_labels` daje każdej widocznej ramce znaku
jego PEŁNĄ klasę, także gdy połowa znaku jest poza oknem. Pół kreski na
lewej krawędzi to równie dobrze końcówka „T", „M", „O" czy „0" — a sieć
fcn uczy się nazywać ją jedną z nich.

**Zmierzone** (`python -m tools.xray_ocena ucinki`): `czesci_rt` część 00,
pierwsze 20 000 okien — znak ucięty lewą krawędzią w 28%, prawą w 29%;
ucięty cel (znak etykiety) 21 razy. Partia 2 (nowy generator): 26% / 27%.

**Stan:** nierozwiązane. Do decyzji: ucięte ramki jako „nie licz"
(maska w funkcji straty) zamiast pełnej klasy. Przy odczycie nagrań
i tak liczą się środki okien (`kroki_nagrania`), ale trening wymusza
zgadywanie na krawędziach. Hipoteza: to szkodzi — niesprawdzona.

**Narzędzie.** `tools/xray_ocena.py przegladaj` otwiera partię, część
zbioru treningowego (pierwsze N bez rozpakowywania całości) i nagranie
WAV tą samą drogą co odczyt (przestrojenie + tłumik), w jednej skali.
Pod obrazkiem pasek etykiety (cel żółty, ucięty czerwony); powiększenie
z kursorem, suwakami, odczytem dB i profilami. Dwie kopie obok siebie:
`--kol 2 --pozycja x,y`. Barwy z `tools/xray_magma.npy` — bez matplotlib.

**Dalej:** decyzja o etykietach uciętych znaków, potem noc porównawcza
na warunkach kontroli z 10.10 (4 mln, 12 epok, fcn), zbiór `czesci_sn`.

### Sklejone znaki: przerwa międzyznakowa za krótka (13.10)

**Objaw (operator, partia 2, #6 „JVD").** J i V sklejone — „przerwa
między znakami była krótka, powinna być jak 3 t".

**Zmierzone.** Z zapisanych granic znaków: J–V 7,8 ramki = **1,8 t**
(13,8 WPM, kropka 4,35 ramki), V–D 2,6 t. Na 4000 klipach losowanych jak
w `receive()`: przerwa międzyznakowa min 1,56 t, 1,7% < 2 t, 10% < 2,4 t.
Rozjazdy się MNOŻĄ: 3 t × (1 − fist 0,25) × (1 − gap_jitter 0,4) ×
(1 − drift) ≈ 1,15 t w najgorszym razie. W czasie przerwa wewnątrz znaku
(max 1,39 t) jeszcze ich nie myliła, ale okno FFT 64 ms rozmywa krawędzie
— przy 14 WPM przerwa w obrazie jest krótsza o ~0,7 t i 1,8 t wygląda
jak 1 t.

**Co pomogło.** `GAP_MIN_T = 2,5` — przerwa międzyznakowa nie krótsza niż
2,5 t w lokalnym tempie operatora (`morse.keying_envelope` i kopia
w `train_rtx.py`); rozrzut w górę zostaje. Po zmianie: min 2,06 t
w jednostkach nominalnych (wolne błądzenie tempa), 0% < 2 t. Nie zmienia
kolejności losowań. TEST 21 w `diag.py`.

**Decyzja operatora (13.10, tego samego dnia): timing KEYERA.** „Na
kluczu sztorcowym mało kto nadaje, większość ma manipulator dwudźwigniowy
i keyer, znaki wychodzą równo; odległości powinny być nawet dłuższe, a jak
ktoś klei, to źle nadaje — QLF." Cel: „jeśli zacznie odbierać prawidłowo
dobrze nadane znaki, to będzie sukces i punkt wyjścia do następnych
kroków". Zmiany: `FIST = FIST_DRIFT = (0, 0)` (klucz ręczny zostaje
w kodzie, wyłączony), przerwa międzyznakowa tylko DŁUŻSZA — 3 t ×
(1 + U(0, 0,5)), `GAP_MIN_T = 3`. Zmierzone na 4000 klipach: przerwa
w znaku 1,00 t; między znakami min 3,00, mediana 3,28 t. Kontrola
widoczności w TEST 9 przy S/N < 3 dB wymaga > 5 dB kontrastu (było 10 —
próg z czasów samych czystych stacji). diag 114/114. Partia do oceny:
`out/ocena/partia4.npz`.

### Noc 14.10 (nowy generator) gorsza — sieć rozpoznaje stację po CHIRPIE

**Wynik nocy** (`runs/fcn_4000000_czesci_sn`, warunki kontroli z 10.10):
walidacja 92,29%, środkowy znak 97,24%, CER 14,08%; nagrania w całości /
w kolejności **6/26 / 14/26** (stary generator z bankiem: 13/26 / 19/26).
mic2 3/3 → 1/3, mic3 6/6 → 2/6. Odczyty pełne błędnych znaków.

**Odrzucone (pomiar, bez treningu):** „znaki w ciszy" — na pustym szumie
nowy model daje znak w 0–0,2% kroków przy tle od −28 do +4 dB, jak stary.
Na klipach z generatora (pełny realizm) nowy model 87,3%, stary 87,2% —
miara poprawna. Przy pełnym realizmie wysokie S/N nie szkodzi (25–30 dB:
92,4%).

**Znalezione (test „po jednym", S/N 15–30 dB, zjawiska wyłączone):**

| | nowy | stary (bank) |
|---|---|---|
| wszystko wyłączone | 41,8% | 59,1% |
| + chirp (0–25 Hz) | **86,4%** | 88,1% |
| + zapadanie amplitudy | 63,3% | 73,0% |
| + zanik / ARW / bank / przerwy / dryf | 41–69% | 59–67% |
| chirp stały 0 / 0,5 / 2 / 5 / 25 Hz | 42 / 50 / 70 / 88 / 90% | 59 / 66 / 81 / 90 / 91% |

Przy chirpie 0 model NIE WIDZI silnej, czystej stacji — odpowiada „cisza"
przez całe okno. **Przyczyna w kodzie:** `add_qrm` (druga stacja, klasa 0)
syntetyzuje BEZ chirpu i zapadania, a z rozrzutem ręki (`fist` 0–0,2);
stacja docelowa ma chirp U(0, 25 Hz) prawie zawsze, od 13.10 do tego timing
keyera. Sieć nauczyła się skrótu: „czysty ton bez chirpu (i z ręcznym
timingiem) = obca stacja = ignoruj". Nagrania z mikrofonu (keyer, bez
chirpu) i dobre nadajniki na paśmie wyglądają jak QRM. Stary generator
miał ten sam skrót słabiej (stacja też miała rozrzut ręki), stąd mniejsza
szkoda.

**Co zrobione (14.10).** `radio.losuj_nadajnik` (i kopia w `train_rtx.py`)
— JEDEN rozkład operatora i nadajnika dla stacji docelowej i QRM; QRM ma
też to samo tempo (`wpm_klipu`) i zanik. Zapadanie zasilacza (chirp + spadek
amplitudy, jedna przyczyna) tylko w `ZAPADANIE_PROB = 0,2` nadań. TEST 22
w `diag.py`; diag 116/116.

**Strażnik w nocy.** `tools/skroty.py` — test „po jednym" po każdym treningu
fcn, etap SKROTY w `noc.sh`, tabela w `RANO.txt`, ostrzeżenie, gdy czysta
stacja wypada o > 10 pkt gorzej niż pełny realizm. Na modelu z 14.10:
czysta 39,1%, zapadanie zawsze 89,7%, dłuższe przerwy 74,0% (drugi, słabszy
skrót: QRM z ręką miał krótsze przerwy), pełny realizm 87,4% — UWAGA.

**Wynik po poprawce — noc 14/15.10** (`runs/fcn_4000000_czesci_nad`,
warunki kontroli z 10.10: 4 mln, 12 epok, fcn; wznowiona po zaniku prądu):
walidacja 91,80%, środkowy znak 96,81%, CER 14,86%. SKRÓTY: czysta stacja
91,3%, pełny realizm 89,7% — skrótu nie widać (dzień wcześniej 39,1 / 87,4).

| nagrania (słowa w całości / w kolejności) | czesci_rt (10.10) | czesci_sn (14.10) | **czesci_nad** |
|---|---|---|---|
| RAZEM (26) | 13 / 19 | 6 / 14 | **16 / 24** |
| stacje spoza warunków banku: F5OHS, DP75HSC, LA4CIR, OK1FPS (4) | 0 / 2 | 0 / 1 | 1 / 3 |
| warunki banku: SN0FMT ×3, LA3WAA (13) | 6 / 9 | 2 / 9 | **8 / 13** |
| mikrofon: mic2, mic3 (9) | 7 / 8 | 3 / 4 | 7 / 8 |

Pierwszy raz OK1FPS w całości i DP75HSC w kolejności; SN0FMT w kolejności
12/12. Mikrofon wrócił do poziomu sprzed zmian. Zastrzeżenie bez zmian:
stacji niezależnych są 4 słowa — to wskazówka, nie dowód.

**Koperta tonu — sprostowanie (15.10).** Uwaga „750–750 Hz (dzień wcześniej
750–850), zawężenie do sprawdzenia" była błędna: siatka koperty ma kroki
co 100 Hz, a trening losuje ton 750 ± 80 Hz, więc 650 i 850 Hz leżą POZA
treningiem w obu nocach. „750–850" brało się z jednej komórki (13 WPM,
850 Hz: 50%) modelu ze skrótem chirpowym, który przy 750 Hz czytał tylko
35–88%. Pomiar co 25 Hz (`tools.koperta`, sygnał idealny, % trafień):

| | 675–825 Hz, 13–27 WPM | 10 WPM | 30 WPM |
|---|---|---|---|
| czesci_nad | **100 w każdej komórce** | 2–10 | 58–80 |
| czesci_rt (10.10) | 12–100, z dziurami | 68–92 | 25–68 |

Ton: nowy model czyta cały zakres treningu, równo. Słaby punkt to TEMPO
poza treningiem (20 ± 7 = 13–27 WPM): stary czytał 10 WPM, bo rozrzut ręki
i błądzenie tempa poszerzały mu zakres; po przejściu na timing keyera
(13.10) tego nie ma.

**Poszerzenie tempa (15.10).** `WPM = 22, WPM_JITTER = 10` → 12–32 WPM.
Dolna granica z okna: „0" z przerwami to 25 jednostek, okno 2,56 s → poniżej
11,7 WPM znak się nie mieści (TEST 9 w `diag.py`). Górna: przy 35 WPM kropka
(34 ms) jest krótsza niż krok wyjścia fcn (40 ms). Wolniejsze stacje — do
rozważenia ściśnięcie obrazu w czasie przy odczycie, bez zmiany treningu.
Koperta ma od 15.10 siatkę tempa 10-35 WPM i tonu gęsto przy granicach
treningu. Punkt odniesienia — model czesci_nad (trenowany 13-27 WPM) na
nowej siatce: 12-28 WPM i 675-825 Hz 95-100%, 32 WPM 0-5%, 10 WPM 0-15%.
diag 116/116 (12 WPM: „0" z przerwami 2,50 s w oknie 2,56 s).

### Noc tempa 12-32 WPM (15/16.10)

`runs/fcn_4000000_czesci_tempo` (warunki jak `czesci_nad`, zmienione tylko
tempo): walidacja 92,56%, środkowy znak 96,61%, CER 13,91%; SKRÓTY OK
(czysta 90,5 / pełny 90,2). Koperta (sygnał idealny): 12-32 WPM przy
675-825 Hz **100% w każdej komórce**, 10 i 35 WPM 32-60% (wcześniej 32 WPM
0-5%, 10 WPM 0-15%).

Nagrania 12/26 w całości, 21/26 w kolejności (czesci_nad: 16 / 24). Różnice
po jednym słowie: LA3WAA, OK1FPS, SN0FMT_b, mic2 (20 WPM — w zakresie obu
treningów). **Na syntetyku w 12-28 WPM oba modele identyczne** (pełny
realizm, 3000 tych samych klipów, trafne kroki):

| WPM | 12-15 | 15-18 | 18-22 | 22-25 | 25-28 | 28-32 | razem |
|---|---|---|---|---|---|---|---|
| czesci_nad | 66,8 | 82,2 | 91,0 | 96,0 | 94,6 | 62,0 | 81,8 |
| czesci_tempo | 67,3 | 81,1 | 90,6 | 95,7 | 94,8 | 95,1 | 86,7 |

Wniosek (hipoteza): 4 słowa różnicy na nagraniach to rozrzut między
treningami, nie skutek tempa — ROZRZUTU MIARY NAGRAŃ NIE ZNAMY; bez niego
każde porównanie nocy o kilka słów jest niepewne. Nowe: wolne tempo przy
pełnym realizmie słabe w obu modelach (12-15 WPM 67%, 15-18 WPM 82%), choć
na sygnale idealnym 100%. mic1 (12 WPM) i mic3 (15 WPM) są w tym zakresie.

### Pomiar tempa z bufora — pod normalizację tempa (16.10)

**Pomysł operatora.** Zamiast łatać skutki stałego okna (maska, podwajanie
okien — „cerowanie"): okno w JEDNOSTKACH, nie w sekundach. „Do bufora
nabierać ileś elementów, z tego szacować tempo i normalizować do tempa
standardowego, tak jak się normalizuje amplitudę." Krok 1 — sam pomiar
(`dsp/tempo.py`), bez zmiany treningu.

**Metoda.** Obwiednia ±50 Hz przy tonie, bloki 5 ms, Otsu → odcinki;
dopasowanie jednostki u i wagi b: znak = k·u + b (k 1,3), przerwa = k·u − b
(k 1,3,7), błąd względny. Pierwszy przebieg przy wygładzeniu 10/20/30/45 ms,
drugi z wygładzeniem u/2, wygrywa najmniejszy błąd poza granicą siatki.

**Walidacja na syntetyku** (bufor 8 s, 10-35 WPM, 6 buforów na komórkę):
w ±15% — czysto i ARW 100%, bank 95-100%, QRM 93-98%, pogrubione znaki
(waga +0,3 u) 100%, przy S/N 5, 10 i 20 dB. Po drodze: jeden przebieg
zawyżał wolne tempo przy S/N 5 dB o 40-60% (szum tnie długie znaki); stała
wygładzenia 10 ms dobijała na nagraniach z radia do granicy siatki (40 WPM).

**Nagrania** (bufor 8 s co 4 s): stabilnie — mic1 14,6, mic2 19,5, mic3
20,0 WPM (nazwa „15wpm" zawyżona; niezależny pomiar z 14.10: jednostka
60 ms = 20 WPM), SN0FMT ×3 15-17, radio1 20,9, f200 18,7. Szeroki rozrzut
(~20-38 WPM) w nagraniach z kilkoma stacjami (DP75HSC, LA3WAA, LA4CIR,
OK1FPS, Nagrywanie 6-9) — mediana ~27 WPM typowa dla zawodów; czy to
prawda nagrania, czy błąd pomiaru — nie rozstrzygnięte (brak znanego
tempa tych stacji). TEST 23 w `diag.py`; diag 117/117.

### Dwuetapowy dekoder: najpierw zbocza, potem znaki — punkt 1 (17.10)

**Pomysł operatora.** Rozdzielić odzyskiwanie zboczy kluczowania od
rozpoznawania znaków, jak przy kolorowaniu czarno-białych zdjęć. Pierwsza
sieć patrzy na widmo i odtwarza, gdzie BYŁO zbocze, zanim tor nadawczy,
filtr p.cz., ARW i szum je przesunęły i rozmyły („kość" na końcach znaków).
Druga sieć albo tabela Morse'a czyta już przebieg wyprostowany, przez
grzebień i normalizację tempa.

**Generator — rytm bliższy nagraniom** (hipoteza z nocy czesci_norm):
- WAGA kluczowania `WAGA_ZAKRES = (-0,1, 0,5)` u: znak dłuższy, przerwa
  po nim krótsza o tyle samo, takt bez zmian (`morse.keying_envelope`,
  losowana w `losuj_nadajnik` — ta sama dla stacji i QRM);
- przerwa między literami 3-10 t (`GAP_JITTER = (0, 2,33)`; było do 4,5 t)
  — nadawanie z klawiatury; klejenia nadal nie ma (QLF);
- zapas błędu tempa `TEMPO_BLAD` 0,15 → 0,25.
diag: kontrola wagi w TEST 21 (kropka 1,30 u, przerwa 0,70 u przy wadze 0,3);
120/120, TEST 12 bit w bit (46 stałych).

**Etykieta zboczy.** `radio.receive(..., z_kluczem=True)` oddaje prawdziwy
przebieg klucza (`synth_cw(return_env=True)`), wyrównany do klipu, oraz wagę
nadajnika. Bez wpływu na losowania, więc kopia w `train_rtx` go nie potrzebuje.
`dsp/zbocza.py`: widmo co 5 ms z oknem 32 ms (N_FFT 256), 512 ramek
(2,56 s), tempo PRAWDZIWE; klucz uśredniony ±2,5 ms wokół środka ramki.
Arkusz kontrolny (8 klipów, klucz na obrazie) — etykiety leżą na znakach.

**Odniesienie — próg klasyczny** (przekrój ±60 Hz przy tonie, Otsu, jak
grzebień; 400 klipów na przedział, tolerancja pół jednostki):

| S/N | błąd mediana / 90% | pominięte | fałszywe | narastające / opadające |
|---|---|---|---|---|
| -3..3 dB | 5,0 / 13,9 ms | 10% | 126% | -2,5 / +1,7 ms |
| 3..10 dB | 4,9 / 9,0 ms | 5% | 19% | -4,7 / +4,4 ms |
| 10..20 dB | 6,7 / 10,1 ms | 3,5% | 4,7% | -7,5 / +6,5 ms |
| 20..31 dB | 9,9 / 12,5 ms | 4,3% | 2,7% | -10,1 / +9,5 ms |

**„Kość" zmierzona.** Próg poszerza znak SYMETRYCZNIE, a o ile — zależy od
poziomu: silniejszy sygnał rozlany przez okno wcześniej przekracza próg.
Przy dobrym S/N błąd jest prawie czysto systematyczny (IQR 2 ms przy
przesunięciu ±10 ms), więc da się go oddać — zgodnie z intuicją operatora
o „wyprzedzaniu". Przy słabym sygnale błąd jest przypadkowy (fałszywe
zbocza z szumu), tam pomóc może tylko wiedza o kształcie zbocza.

**Narzędzie:** `tools/zbocza_trening.py` (generuj / trenuj / ocen).
Sieć DPU-bezpieczna: pasma zwijane pulowaniem (1,2), sploty po czasie
z dylatacją 1-32 (zasięg ±0,65 s), wyjście logit na ramkę.

**Pierwszy trening (17.10, `runs/zbocza_1`):** 200 tys. klipów (2 × 100 tys.,
~2 min generowania na część), 20 epok po ~9 min, val_loss 0,083. Ocena na
150 nowych klipach na przedział, te same klipy dla obu metod:

| S/N | klasyczna: mediana / 90% | **sieć: mediana / 90%** | fałszywe kl. / sieć | przesunięcie sieci |
|---|---|---|---|---|
| -3..3 dB | 4,8 / 13,9 ms | **2,6 / 9,9 ms** | 115% / 22% | -0,3 / +0,2 ms |
| 3..10 dB | 4,8 / 8,9 ms | **0,9 / 3,1 ms** | 21% / 5,0% | -0,1 / +0,1 ms |
| 10..20 dB | 6,9 / 10,1 ms | **0,4 / 1,3 ms** | 2,5% / 1,7% | -0,1 / +0,1 ms |
| 20..31 dB | 9,9 / 12,3 ms | **0,2 / 0,8 ms** | 3,1% / 5,9% | -0,1 / +0,1 ms |

Przesunięcie „kości" znikło całkowicie, błąd przy dobrym S/N spadł ~40×,
fałszywe zbocza przy słabym — 5×. Uwaga: to SYNTETYK z tego samego
generatora, co trening; na nagraniach prawdy nie znamy — sprawdzian to
grzebień na wyjściu sieci (pewność, odczyt tabelą) i ucho operatora.
Przy 20-31 dB fałszywych więcej niż przy 10-20 (5,9 vs 1,7%) — do zbadania
(QRM silniejsza od stacji? przesterowanie?).

**Na nagraniach — `tools/tester_zbocza`** (grzebień na wyjściu sieci kontra
grzebień na progu klasycznym, te same okna 8 s, ta sama bramka, tabela Morse'a
z nut; `out/zbocza/tester_1*.txt`). Sieć zboczy_1 na surowych nagraniach:
słowa 2/26 (klasyczna 13/26) — przegrana. Składanie okien sprawdzone
(pojedyncze okno = przebieg z zakładek, `out/zbocza/nagrania_p.png`).
**Przyczyna: obrazy czystsze niż w treningu.** LA3WAA (szum w tle) — zbocza
prawie idealne; mic1-3 i SN0FMT po wyrównaniu poziomu mają tło czarne
(mikrofon: tło -30...-20 dB, zmierzone 12.10; trening: od -12 dB, S/N do
30 dB). Sprawdzian: szum dosypany do S/N 25 dB → słowa sieć 11/26 (klasyczna
16/26), **mic3 6/6 (klasyczna 1/6), mic2 3/3, mic1 prawie bez błędu**
(„CQCQCQDESQ2BVNPSEK…", klasyczna „…CQOTO?0BVN…").
**SN0FMT nadal 0/4** — w KRÓTKICH przerwach zostaje energia przy tonie,
szersza od tonu (pasma 7-19 przy tonie 12-16), w długiej przerwie tło
czarne (`out/zbocza/sn0fmt_p.png`); sieć daje tam 0,5-0,75. Hipotezy (bez
pomiaru): twarde kluczowanie nadajnika (kliksy — generator miał zawsze
narastanie 5 ms), ARW, pogłos/wielodrogowość. Do oceny przez operatora.
**Poprawka (zboczy_2):** dla sieci zboczy szersze zakresy
(`zbocza.ZAKRESY_ZBOCZY`: S/N do 45 dB, tło od -32 dB, narastanie 2-8 ms —
IC-7300 ma 2/4/6/8 ms), przez `radio.receive(zakresy=...)`; bez nich
losowania jak wcześniej (TEST 12).

**Zboczy_2 (17.10, `runs/zbocza_2`, 200 tys., 20 epok, val_loss 0,079).**
Syntetyk — jak zboczy_1, plus nowy przedział 31-46 dB: sieć 0,1 / 0,5 ms
(klasyczna 10,7 / 13,9 ms, przesunięcie -11 / +10 ms). Nagrania SUROWE, bez
dosypywania szumu (`out/zbocza/tester_2.txt`):

| | próg klasyczny + grzebień | **sieć zboczy + grzebień** |
|---|---|---|
| słowa w całości / w kolejności | 13/26 / 16/26 | **21/26 / 21/26** |
| SN0FMT (trzy nagrania) | 10/12 | **11/12** |
| mic3 / mic2 / DP75HSC | 1/6 / 1/3 / 0/1 | **6/6 / 2/3 / 1/1** |
| pewność grzebienia (mediana) | 0,85-0,98 | 0,92-0,99 |

To SAMA TABELA Morse'a z nut — bez drugiej sieci. Dla porównania najlepszy
odczyt główną siecią: czesci_tempo z normalizacją przy odczycie 19/26 / 22/26.
mic1 (bez pliku .txt): „QCQCQBVNSQ2BVDS?2BVNPSEKCQCQCQDESQ2BVNPSEK…".
**Słabo:** radio1 (dwie stacje) — 0 okien przez bramkę (klasyczna 17,
ale czyta śmieci); OK1FPS 1 okno z 10; Nagrywanie (7), (9) — 0 okien.
Hipoteza SN0FMT (kliksy/narastanie) — po rozszerzeniu zakresów sieć czyta
SN0FMT poprawnie; które z trzech rozszerzeń zadziałało, nie rozdzielone.

**Regenerat „źle się słucha" (operator, 17.10).** `grzebien.regeneruj`
stawiał znaki na siatce, ale początki znaków zostawiał jak w nagraniu
i brał jedno tempo (medianę) na całość: przerwy między literami 4-10 u,
cisza tam, gdzie okno nie przeszło bramki (mic1: pierwsze 11 s). Znaki
same były dobre (zmierzone z obwiedni pliku). Nowy
`grzebien.regeneruj_wzorcowo`: każdy znak w jednostce swojego okna,
między literami 3 u, między słowami 7 u (przerwa >= 5 u), bez luk —
pliki `*_wzorcowo.wav`. mic1 zmierzony z pliku: 1/3/1/3/7 u ±0,1.

**Ton w ciszy po przestrojeniu (operator, 17.10, mic1 26,0-26,3 s).**
W nagraniu w tym miejscu jest tylko wolne falowanie podłogi (kilka Hz,
-39 dB względem znaku); `tune.retune` przesuwał CAŁE widmo o +53 Hz i robił
z niego ton ~53 Hz narastający i opadający. Przy dużym przesunięciu
(ton 400 -> 750 Hz) przydźwięk 50/100 Hz wszedłby w pasmo CW. Poprawka:
sygnał analityczny bez składowych < `RETUNE_FMIN_HZ` = 200 Hz
(`out/zbocza/mic1_26s_zrodlo.png`). Odczyt nagrań bez zmian (21/26
i 13/26 — ton był poza pasmem obrazu 400-1200 Hz), diag 120/120.

**Histereza i odrzucanie krótkich impulsów (pomysły operatora, 17.10).**
Deformacja w regeneracie mic1 ~16 s (nagranie 27-31 s, „BVN SQ" czytane
„BVD S?"): wyjście sieci po kropce N wisiało na 0,5-0,9 (doklejony element),
w kresce Q spadło do 0,35 (kreska rozcięta). `zbocza.odcinki_z_przebiegu`:
histereza (włącz 0,6 / wyłącz 0,3) i opcjonalnie sklejanie odcinków
krótszych niż 0,5 u (u z pomiaru tempa okna). `out/zbocza/tester_4.txt`:

| | jeden próg 0,5 | histereza | histereza + krótkie |
|---|---|---|---|
| słowa (w całości / w kolejności) | 21/26 21/26 | 21/26 21/26 | 21/26 21/26 |
| mic1 ~16 s | „BVDS?2BVN" | **„BVNSQ2BVN"** | „BVTSQ2BVN" + „2BKN" |
| okna SN0FMT (bramka) | 23 / 17 / 28 | 33 / 18 / 30 | 34 / 19 / 30 |
| radio1, Nagrywanie (8): bez stacji do czytania | cisza | prawie cisza | **śmieci** („EMRITITEEM…") |

Histereza: naprawia wskazane miejsce, więcej okien przechodzi bramkę,
pewność grzebienia w górę, regresji w słowach brak. Odrzucanie krótkich
impulsów w tej postaci szkodzi: wygładza szum w „znaki" (więcej okien
przechodzi bramkę tam, gdzie stacji nie ma) i zjada prawdziwe kropki
(N -> T). Słowa ze znanych plików nie rozróżniają wariantów — za mało
słów; różnice widać w tekście.

**Odrzucanie krótkich impulsów, wersja 2** (decyzja operatora: przerobić,
nie usuwać). Jednostka z GRZEBIENIA okna, czyszczenie tylko w oknach po
bramce (bramka decyduje na przebiegu z samą histerezą), potem grzebień
jeszcze raz (`zbocza.sklej_krotkie`, `tester_zbocza.droga(czysc=...)`;
`out/zbocza/tester_5.txt`). Śmieci na nagraniach bez stacji znikły
(Nagrywanie (8): cisza; radio1: 1 okno, jak sama histereza). mic1: „2BKN"
naprawione, ale „BVN SQ" nadal „BVT SQ" — tam, gdzie histereza sama dawała
dobrze. Hipoteza (bez pomiaru): histereza skraca przerwę między kreską
a kropką N poniżej 0,5 u i sklejanie łączy je w jeden element. Słowa 21/26
jak bez czyszczenia; pewność grzebienia o 0,01-0,04 wyżej. Zysku nie ma.

**Hipoteza sprawdzona — i odrzucanie USUNIĘTE** (operator: „zmierz najpierw
tę przerwę w N"). mic1, N od 27,34 s, u grzebienia 79 ms: próg 0,5 — kreska
250 ms, przerwa 25 ms + okruchy; histereza — kreska 285 ms (3,6 u), przerwa
35 ms (0,44 u), kropka 105 ms; sklejanie (< 40 ms) — jeden element 425 ms
= T. Przerwę skraca już SIEĆ: po kresce P schodzi powoli (0,54 0,54 0,31
0,32 0,60), do zera tylko na ~20 ms. Sama histereza czyta dobrze, bo
grzebień dociąga 3,6/0,44/1,3 u do 3/1/1. Sklejanie niszczy to, co grzebień
umie naprawić — usunięte (`zbocza.sklej_krotkie`, droga `siec_hk`).

**Ogon po elemencie — pomiar** (`tools/ogon.py`, `out/zbocza/ogon.txt`,
wykres `ogon.png`). Obwiednia przy tonie po zboczu opadającym, dB względem
znaku, mediana po zboczach; syntetyk tym samym torem schodzi do -79 dB
po 20 ms (dowolne narastanie 2-8 ms):

| ms po zboczu | 10 | 20 | 30 | 40 | 60 | 120 | podłoga |
|---|---|---|---|---|---|---|---|
| mic1 | -26 | -28 | -28 | -31 | -36 | -37 | -37 |
| mic1 PRZED narastającym (lustro) | -35 | -37 | -37 | -38 | -38 | -37 | |
| mic2 | -29 | -29 | -24 | -30 | -31 | -33 | -32 |
| SN0FMT | -24 | -25 | -28 | -28 | -31 | -25 | -20 |

Mikrofon: po zboczu ~8-10 dB nad podłogą przez ~40 ms, z garbem przy
15-30 ms; przed zboczem narastającym tego nie ma — ogon jest niesymetryczny,
czyli pogłos albo wybrzmiewanie (hipoteza: pomieszczenie, ~10 dB na 50 ms,
RT60 ~0,3 s). Radio (SN0FMT): po ~80 ms poziom ROŚNIE do -18 dB przy 200 ms
— hipoteza: ARW odzyskuje wzmocnienie i podciąga szum. Generator sieci zboczy
nie ma pogłosu; ARW ma (`apply_agc`), ale nie wiadomo, czy z takim czasem.

**Zboczy_3 — pogłos w generatorze** (`radio.dodaj_poglos`: sygnał + splot
z szumem gasnącym wykładniczo; `ZAKRESY_ZBOCZY["POGLOS"]`: 40% klipów,
poziom -35...-18 dB, stała 20-80 ms, opóźnienie 0-15 ms — zakres obejmuje
ogon mic1 z obu stron; domyślna droga bit w bit). 200 tys., 20 epok,
val_loss 0,080. Syntetyk jak zboczy_2 (0,1-3,0 ms mediana).
**mic1, N od 27,34 s:** kreska 240 ms (3,03 u), przerwa 75-80 ms (1,0 u),
kropka 80 ms (1,01 u); P sieci czyste 0/1 (zboczy_2: przerwa 25-35 ms,
ogon 0,3-0,6). Przyczyna usunięta u źródła — mic1 czytany dobrze już
z jednym progiem, bez histerezy. Nagrania (`out/zbocza/tester_6.txt`):
słowa 21/26 jak zboczy_2; więcej okien przez bramkę (SN0FMT jeden próg
28 / 18 / 29, było 23 / 17 / 28), pewność mic1 0,99. **Gorzej:** na nagraniach
bez czytelnej stacji histereza przepuszcza śmieci — radio1 3 okna
(„R?GTEEEEEEMNMRKE?", zboczy_2: 1 okno), Nagrywanie (7) 5 okien.

### Znaki spoza alfabetu: „=" i „?" w każdej łączności (18.10)

**Objaw.** Operator odsłuchał regenerat mic1 (zboczy_3) w całości: typowa
pierwsza relacja („SP2MSA DE SQ2BVN = GA DR OM = TKS FER UR CALL = UR RST IS
559 559 … HW? …"). Odczyt tabelą miał w miejscach „=" znak „?" (kod nieznany).
**Przyczyna.** `C.ALPHABET` — i 37 klas głównej sieci — to spacja, A-Z, 0-9.
Żadnych znaków przestankowych ani skrótów proceduralnych. **Zmierzone w nutach
mic1:** 11 x -...- („="), 2 x ..--.. („?" po HW, wg ITU). Odczyt teraz:
„SP2 MSA DE SQ2 BVN = = = GA DR OM = = TKS FER C ALL = … HW ?? SP2MSA DESQ2BVN K".
**Zrobione:** `grzebien.ZNAKI_DODATKOWE` (= ? / , . + KN SK, kody ITU-R
M.1677-1), błąd HH = 7+ kropek („więcej niż 6" — operator), kod nieznany
teraz „*". Opis `probki/mic1_manipulator_12wpm.txt` dostał treść (`nadane:`) —
mianownik słów w testerze rośnie, sumy sprzed 18.10 niewprost porównywalne.
**Otwarte:** główna sieć tych znaków nie zna (decyzja operatora: zmiana klas,
zbiór, trening, model pod KV260). Operator podał „? = --..--, ! = ..--.." —
w ITU --..-- to przecinek, ..--.. to „?", i ..--.. jest w nagraniu po HW.
Operator zapisał „+" po QRN i po QTH; w nagraniu w obu miejscach jest -...-.
**Decyzja operatora (18.10): dodać znaki do głównej sieci, kody wg ITU**
(„mam jakieś nawyki z wojska"). `C.ALPHABET` + `= ? / + ( ~` (KN = „(",
SK = „~"), dopisane na końcu — stare modele czytają się dalej. Pierwsza
wersja bez przecinka i kropki; operator: „mogą się pojawiać w tekstach" —
noc przerwana w generowaniu (przed pierwszą częścią), dodane: 45 klas.
Najdłuższe znaki „0" i „," (19 jedn.), okno bez zmian. Noc `czesci_znaki`.

### Ile znaków poprawnie — nasz dekoder vs klasyczny (19.10)

Pytanie operatora: „w ilu procentach udaje się zdekodować wszystkie znaki" —
miara ZNAKOWA na pełnym tekście (odległość edycyjna), nagrania o treści
znanej co do znaku. Dekoder klasyczny (`tools/klasyczny.py`, jak na
mikrokontrolerze): filtr ±100 Hz, prostowanie, wygładzenie 10 ms, komparator
z progiem adaptacyjnym (szczyt/tło) i histerezą 10%, jednostka adaptacyjna,
kropka < 2 u, przerwy 2 / 5 u, drzewko. `out/klasyczny_1.txt`.
Błędy na 100 nadanych znaków:

| nagranie | S/N | klasyczny | **nasz** |
|---|---|---|---|
| kluczownik IC-7300 (USB) | czyste | 8,0 | **0,4** |
| syntetyk + szum pasma | 20 / 10 / 6 dB | 0 / 0 / 9,7 | **0 / 0 / 0** |
| syntetyk + szum pasma | 3 / 0 dB | 79 / 349 | **0 / 0,7** |
| kluczownik + szum pasma | 6 / 3 dB | 55 / 250 | **0 / 0** |
| kluczownik + szum pasma | 0 / -3 dB | 464 / 685 | **2,1 / 13,4** |

(> 100 = więcej fałszywych znaków niż nadanych.) Nasz: 11/15 czystych nagrań
kluczownika całkiem bez błędu; część z 0,4% to wada nagrania (12:24 —
pierwsza kreska ucięta przed poprawką startu rejestratora: oba czytają „AN").
Klasyczny na prawdziwym podsłuchu IC-7300 gubi się już bez szumu (twarde
zbocza, wahania amplitudy). Ręka: treść nieznana co do znaku — nie liczone.

### Druga stacja obok (QRM) — najsłabszy punkt drogi (19.10)

**Test** (`tools/test_qrm.py`, `probki/qrm`): stacja docelowa z kluczownika
(bez anteny, tekst znany) na środku filtra szumu, druga stacja = inne
nagranie kluczownika (to samo tempo 17 WPM!) 30/60/120/200 Hz obok,
-6/0/+6/+12 dB względem docelowej, S/N docelowej 10 dB. Cała droga
(`tester_viterbi`): **65/257 słów** (tabela 38). Nawet -6 dB 60 Hz obok: 0/27.
**Dwie przyczyny** (`out/viterbi_qrm_1.txt`):
1. pętla tonu na obcej stacji w 9/16 — środek filtra liczony względem
   SZCZYTU 5. percentyla, a stacje nadające bez przerwy go podnosiły: błąd
   środka mediana 27,6 Hz. Odniesienie = 60. percentyl wzdłuż pasma
   („płaskowyż" szumu): 5,6 Hz; test_tonu 90,3 -> **92,2%**, druga stacja
   73 -> 77%; QRM: pętla na celu 9/16. Okno kandydatów 15 dB zamiast 10:
   QRM 12/16, ale test_tonu 80% (słabe przypadkowe blisko środka) — odrzucone.
2. sieć zboczy miesza obie stacje, nawet gdy pętla jest na celu (60 Hz,
   -6 dB, pętla 100%: 0/27). **Wąski filtr przed siecią** (±100 / ±60 Hz,
   `tester_viterbi --filtr`): 0/257 i 6/257 — sieć nie widziała takich
   obrazów; obejście DSP odrzucone. **Do treningu:** `ZAKRESY_ZBOCZY["QRM"]`
   (60% klipów, połowa 30-200 Hz obok, -10...+12 dB względem naszej;
   `radio.receive` + `add_qrm(ton=)`; domyślna droga bit w bit) -> zboczy_4.

**Zboczy_4** (`runs/zbocza_4`, 200 tys., 20 epok, val_loss 0,100 — zboczy_3:
0,080; `out/zbocza/bieg_4.log`, `out/viterbi_3_zb3.txt` vs `out/viterbi_4_zb4.txt`):

| zestaw (Viterbi) | zboczy_3 | zboczy_4 |
|---|---|---|
| QRM | 75/257 | 81/257 |
| pasmo + mikrofon | 56/62 | 54/62 |
| kluczownik | 282/282 | 281/282 |
| zaszumione syntetyczne | 469/470 | 459/470 |
| zaszumione prawdziwe | 425/456 | 414/456 |
| RAZEM | **1321/1541** | 1303/1541 |

Syntetyk: błąd zbocza nieco większy (np. 10-20 dB: 0,5 / 1,9 ms vs 0,4 / 1,5).
**Odrzucone** — domyślna zostaje zboczy_3; zakres QRM w `ZAKRESY_ZBOCZY`
zostawiony do następnych prób. Test QRM ma najtrudniejszy przypadek (obie
stacje: ten sam kluczownik, to samo tempo). Hipoteza (bez pomiaru): samych
danych za mało — potrzebna drobniejsza skala częstotliwości wokół stacji
(pasma mel ~48 Hz przy 750 Hz) albo jawny kanał „to jest nasza stacja".
**Diagnoza (zboczy_3, pętla na celu w 9/16 przypadkach)** — słowa tam, gdzie
pętla jest DOBRZE: 30 Hz +6 dB 6/17; 60 Hz +6 dB 3/17; **60 Hz -6 dB 0/27**;
120 Hz 0 / +6 / -6 dB 7/7, 11/27, 7/7; 200 Hz 0 / +6 / -6 dB 12/17, 7/7,
14/28. Nawet słabsza i odległa obca stacja zabiera słowa — głównym
ograniczeniem jest SIEĆ ZBOCZY (miesza obce elementy w przebieg), nie pętla.
Następny krok (do omówienia z operatorem): porównać P sieci z obcą stacją
i bez niej na tym samym nagraniu (gdzie wchodzą fałszywe elementy), potem
drobna skala częstotliwości wokół stacji / kanał „nasza stacja" w wejściu.

### Przeciwsygnał: obca stacja odtworzona i odjęta — QRM 75 -> 104 (19.10)

**Pomysł operatora** („generowanie przeciwsygnału"), obok maskowania ze
śledzeniem i notcha. Operator: najpierw przeciwsygnał, notch jako porównanie.

**Najpierw sufit.** Zestaw QRM odtworzony tym samym ziarnem ze SKŁADOWYMI
osobno (nasza + szum, obca). Bez obcej stacji: **145/257**, nie 257 —
`test_qrm` ucina naszą stację do 40 s, a „nadane:" ma cały tekst. 75/257
to więc 75 ze 145.

**Druga obserwacja: sieć zboczy myli się od obcej stacji wszędzie w swoim
wejściu**, nie tylko tuż obok: przy 120 i 200 Hz w paśmie ±50 Hz naszej
stacji SIR 15-45 dB, a słowa giną (120 Hz +12 dB: 4/27 przy suficie 11).
Obcą trzeba usunąć z całego pasma, łącznie z wstęgami jej zboczy.

**Porównanie** (częstotliwości z opisu nagrania, cała droga;
`out/viterbi_qrm_przeciwsygnal.txt`, przypadek po przypadku):

| sposób | słowa (sufit 145) |
|---|---|
| nic | 75 |
| notch ±10 / ±20 / ±30 Hz na obcej | 115 / 131 / 138 |
| przeciwsygnał, kształt z maski kluczowania | 111 |
| przeciwsygnał, rzut ±40 Hz na fazę obcej | 138 |
| **przeciwsygnał, rzut ±80 Hz, pasmo naszej wycięte z estymaty** | **142** |
| + wyuczony wzorzec zbocza obcej (kliknięcia) | bez zysku (SIR), odrzucone |

Notch ±30 Hz i przeciwsygnał różnią się tam, gdzie najtrudniej — obca
blisko i mocna: 30 Hz +6 / +12 dB: 10 i 4 vs 12 i 6; 60 Hz +12 dB: 5 vs 6.
Szerszy notch zjada naszą stację, przeciwsygnał odejmuje TYLKO obcą (jej
amplituda i faza uśredniane 0,4 s w chwilach wciśnięcia; nasza, odległa
o >= 25 Hz, wiruje w tym układzie i uśrednia się do zera).

**Wersja automatyczna** (obce z widma kontrastu kluczowania, nasza z pętli
tonu): 104. Straty TYLKO w 7/16 przypadkach, w których pętla wybrała obcą
stację (wtedy kasujemy naszą); w pozostałych 9 — tyle co z opisu.

**Pierwsza regresja** (bez progów): 1336/1541, QRM +29, ale reszta −14
słów — kasowała „stacje", których nie ma: stałe garby banku szumów (521,
607, 689 Hz) i szum pasma 20 m; w nagraniach ręcznych parę 420/1100 Hz
wokół 760 (nasz produkt). Dwa progi (`out/viterbi_kasuj_v1.txt` ->
`out/viterbi_kasuj.txt`):
- **spójność nośnej** (|Σz·e^{-j2πδt}| / Σ|z| w chwilach wciśnięcia,
  najlepsze δ w ±3 Hz) >= 0,5: prawdziwe obce w teście QRM 0,58-0,96,
  fałszywe 0,05-0,37;
- **korelacja obwiedni z naszą** <= 0,5: ręka 420/1100 Hz +0,68,
  prawdziwe obce -0,02...+0,33.

**Wynik: 1350/1541 (było 1321)** — QRM 75 -> 104, a poza QRM ŻADNE
nagranie nie zmieniło liczby słów (porównanie plik po pliku z
`out/viterbi_3_zb3.txt`). `radio1` (dwie stacje 55 Hz, mikrofon,
przesterowane, treść nieznana): stacja 845 Hz po odjęciu 789 Hz daje
pierwsze strzępy treści („UR 5NN", „RZAQSO"), bez — sam szum liter.

**Gdzie mieszka:** `dsp/przeciwsygnal.py` (`kasuj_obce`), wołane
w `tools/odczyt.przygotuj` między pętlą tonu a przestrojeniem;
`tester_viterbi` domyślnie z nim, `--bez-kasowania` — droga sprzed.

**Sprawdzone przy okazji i odrzucone: środek filtra z szerszego pasma**
(150-2500 Hz zamiast 400-1200; w QRM środek 800 zamiast 826-834 przy
filtrze szerszym niż pasmo analizy). QRM: pętla na celu 9 -> 11/16, ale
test_tonu 92,2 -> 91,0% — przy szerokich filtrach środek jest słabo
określony (zbocze szumu przesuwa go o 25-30 Hz; błąd > 20 Hz: 7 -> 33%
przypadków). Pewny środek da radio: ton CW (CW pitch) przez CI-V.

**Co zostaje:** wybór, KTÓRA stacja jest nasza (7/16 przypadków: obca
+12 dB wypycha naszą z okna `KL_REMIS_DB`, albo obie po równo od środka
filtra). Rozdzielanie już działa — to decyzja reguły, nie sygnału.
Obca stacja z dryfem > 3 Hz w nagraniu nie przejdzie progu spójności
(nie kasujemy — kierunek bezpieczny); śledzenie dryfu obcej — do zrobienia,
gdy zobaczymy to na paśmie. **Wybór stacji rozwiązany 20.10 tonem CW z radia
(niżej).**

### Ton CW z radia (CI-V) wybiera naszą stację — QRM 104 -> 142 ze 145 (20.10)

**Problem** (wpis wyżej): po przeciwsygnale rozdzielanie działało, ale pętla
tonu w 7/16 przypadkach testu QRM wybierała OBCĄ stację — i kasowaliśmy
naszą. Dwie przyczyny: (1) obca +12 dB wypycha naszą z okna `KL_REMIS_DB`;
(2) środek filtra z szumu bywa zły — przy filtrze szerszym niż pasmo analizy
400-1200 Hz wychodzi 800 Hz (próba z szerszym pasmem odrzucona, wpis wyżej).

**Pomysł** (zgoda operatora 20.10): środek filtra wie radio. Operator dostraja
swoją stację tak, żeby słyszeć ją na swoim tonie CW (CW pitch) — CI-V
0x14 0x09, wartość BCD 0000-0255 = 300-900 Hz (krok 5 Hz). Tylko odczyt.

**Pomiar reguły** (pętla na celu >= 90% czasu, 16 przypadków QRM):

| wariant | ton = środek filtra (nasza do 20 Hz obok) | ton = nasza stacja |
|---|---|---|
| bez radia | 9/16 | 9/16 |
| A: ton z radia tylko jako środek | 12/16 | 12/16 |
| **B: + kluczowana stacja w ±25 Hz od tonu wygrywa bez względu na poziom** | 14/16 | **16/16** |

**Cała droga** (z przeciwsygnałem, ton = nasza stacja w krokach 5 Hz, jak
z CI-V): **142 ze 145** (bez radia 104; `out/viterbi_qrm_toncw.txt`).
Brakujące 3 słowa: obca 30 Hz obok po równo i +12 dB, 60 Hz obok +12 dB.

**Bez tonu z radia droga bit w bit jak przedtem** (`test_tonu` 92,2%,
żaden opis poza `probki/qrm` nie ma pola „ton CW:").

**Gdzie mieszka:**
- `dsp/tune.track_tone(..., ton_cw=)`, `KL_RADIO_HZ = 25`;
- `tools/radio/civ_odczyt.ps1` — dodane 14 09 (nadal tylko odczyt);
  `tools/radio/civ.py` (`stan()`, `ton_z_opisu()`), parser sprawdzony na
  odpowiedziach z tabeli radia (0000/0128/0255 -> 300/600/900 Hz);
  **na żywym radiu jeszcze nie** (20.10 radio odłączone, brak COM5);
- pole „ton CW:" w opisie nagrania: `nagraj_kluczownik.py` (zawsze),
  `mic2wav.py --civ` (nagranie z pasma — opis z pasmem i tonem, istniejącego
  nie nadpisuje); `odczyt.py` bierze ton z opisu, z `--ton-cw HZ` albo
  `--civ` (odczyt teraz z radia); `tester_viterbi --bez-tonu-cw` — bez;
- `probki/qrm/*.txt` i `tools/test_qrm.py` — pole „ton CW:" (symulacja
  operatora dostrojonego na swoją stację).

### Pierwsza próba na paśmie: przeciwsygnał w oknach 10 s (20.10)

**Nagranie** `probki/kluczownik/qso6_nowy_kluczownik12wpm_20261020_2107`:
kluczownik IC-7300MK2 (podsłuch, break-in wyłączony, nic w eterze) na tle
prawdziwego 40 m, 7,015 MHz CW-R FIL3, nowy tekst (`probki/teksty/qso6_nowy.txt`),
12 WPM. **Ton CW z żywego radia: 0195 -> 760 Hz** — odczyt CI-V potwierdzony.
Nasza stacja S/N ~26 dB, ale na paśmie dwie prawdziwe obce:
684 Hz (76 Hz obok, 6-10 dB słabsza, prawie całe nagranie) i 742 Hz
(18 Hz obok, -5 dB, pierwsze ~15 s).

**Pierwszy odczyt: 32 błędy / 105 znaków** (klasyczny komparator: 463).
Przeciwsygnał nic nie zrobił — 684 Hz miała spójność nośnej z CAŁEGO
nagrania 0,18 (dryf, przerwy), w oknach 10 s 0,14-0,86. Przewidziane w
poprzednim wpisie („stacja dryfująca nie przejdzie"), teraz zmierzone.

**Co pomogło — spójność i odejmowanie w OKNACH 10 s** (zakładka 50%, okno
Hanna; `odejmij_oknami`): **21 błędów**. Wymuszone odjęcie z całości: 28.
Po drodze dwa błędy, oba złapane regresją:
1. w krótkim oknie szum łatwiej przechodzi spójność 0,5 — skasowane szczyty
   470-1004 Hz w „Nagrywanie (6)". Drugi próg w oknie: **poziom obcej względem
   naszej >= -12 dB** (zmierzone na oknach ze spójnością >= 0,5: prawdziwe
   obce -6,5...+12 dB; szum mediana -22, P90 -15,8);
2. „nasza" = mediana pętli z całości, a F5OHS w „Nagrywanie (6)" nadawał na
   712 Hz przez 10 s, potem szum i pętla na 757 — skasowaliśmy NASZĄ stację
   (1/1 -> 0/1). Teraz nasza = **tor pętli w oknie** (`kasuj_obce(..., tor=)`).

Uwaga o własnym narzędziu: porównanie plik po pliku przez `awk '{print $1, $3}'`
gubiło nazwy ze spacją („Nagrywanie (6).wav") — brało złą kolumnę. Wcześniejsze
„bez zmian" sprawdzone ponownie sumami zestawów (56 = 56), zgadzało się; teraz
kolumna liczona od końca wiersza (`$(NF-2)`).

**Regresja** (`out/viterbi_kasuj_okna.txt`): **1409/1570** — poza nowym
nagraniem (21/29 słów) żaden plik bez zmian względem `out/viterbi_kasuj_v2.txt`,
QRM 142.

**Odrzucone:** odstęp 15 / 12 Hz i wycięcie naszej ±10 / ±8 Hz (na stację
742 Hz, 18 Hz obok): 26 i 28 błędów zamiast 22 — stacji obecnej 15 s nie ma
nawet wśród kandydatów (widmo z całości), a węższe wycięcie psuje naszą.
**Zostaje:** stacja < 25 Hz obok to rozdzielanie w CZASIE (tempo, rytm,
siatka Viterbiego), nie w częstotliwości. Kandydaci z widma całego nagrania
— stacja obecna krótko może przepaść (do sprawdzenia na kolejnych nagraniach).

**Dwa kolejne nagrania tego samego tekstu (20/21.10, ton CW 760 Hz z radia):**

| nagranie | S/N | obce w filtrze | nasz | klasyczny |
|---|---|---|---|---|
| 6 m spokój, 50,0096 MHz CW FIL3 (`_2339`) | ~36 dB | brak | **1** / 105 (wstawione „T" przed tekstem) | 10 |
| 40 m, 7,015 MHz (`_2107`, wyżej) | ~26 dB | 684 Hz, 742 Hz | 21 | 463 |
| **40 m tłok**, 7,0358 MHz CW-R FIL3 (`_2354`) | 12-38 dB | kłąb 680-740 Hz, 2-4 dB słabszy od naszej | **86** | 453 |

Czyste pasmo — praktycznie bezbłędnie. **Tłok — klęska**: przeciwsygnał
nic nie skasował (kandydat 703 Hz, ale w żadnym oknie spójność >= 0,5 —
kilka stacji co kilka Hz, nie ma jednej nośnej do odtworzenia). Sieć zboczy
P > 0,5 przez 70% czasu (spokojne 6 m: 49%) — zlewa stacje w jedną.
Filtr programowy przed siecią (±100 / ±60 / ±40 Hz) jeszcze gorzej, także
na spokojnych 6 m (1 -> 102 / 289 / 338 błędów) — sieć nie zna takich obrazów
(jak 19.10, `tester_viterbi --filtr`).

**Wniosek:** wąskim gardłem w tłoku jest SIEĆ ZBOCZY, nie DSP przed nią.
Pasma mel ~48 Hz przy 750 Hz — stacje 20-60 Hz obok wpadają w te same pasma.
Potrzebne (hipoteza, do treningu): drobna skala częstotliwości wokół naszej
stacji / kanał „nasza stacja" w wejściu + w danych tłok (kilka stacji
±20-200 Hz, poziom -6...+3 dB) i różne szerokości filtra odbiornika.
Zboczy_4 (jedna obca stacja w danych, ta sama architektura) był gorszy —
same dane bez zmiany wejścia nie wystarczyły.

### Zboczy_5: drugie wejście z drobną skalą częstotliwości — tłok 86 -> 20 (21.10)

**Zmiana wejścia** (`dsp/zbocza.py`, commit 8eaa836): obok obrazu mel
(32 pasma, okno 32 ms — zbocza) obraz DROBNY: okno 128 ms, 32 prążki co
7,8 Hz, 625-867 Hz (po `tune.retune` nasza stacja zawsze przy 750 Hz).
Poziom tonu zrównany z mel (-26,4 dB, zmierzone; tło w drobnym 5,8 dB
ciemniejsze — węższy prążek). Model: dwie gałęzie splotów zwijane po
częstotliwości osobno, Concatenate, te same sploty po czasie (1,06 mln
parametrów; DPU-bezpieczne). **Dane** (`ZAKRESY_ZBOCZY_5`): nasza ±10 Hz
od 750 (było ±80 — sieć może się nauczyć „środek = nasza"), pojedyncza obca
35% (15-200 Hz, -10...+6 dB), **tłok** 30% (2-4 stacje 15-200 Hz,
-8...+4 dB). 160 tys. klipów, 20 epok (`out/zbocza/bieg_5.log`).
Stara droga generatora bit w bit (80 klipów vs HEAD).

**Pasmo** (ten sam tekst, 105 znaków; ton CW z radia):

| nagranie | zboczy_3 | **zboczy_5** |
|---|---|---|
| 6 m spokój | 1 | **0** |
| 40 m, dwie obce obok | 22 | **8** |
| 40 m tłok | 86 | **20** |

**Wszystkie zestawy** (słowa; `out/viterbi_zb5.txt` vs `out/viterbi_kasuj_okna.txt`
i `out/viterbi_zb3_kluczownik.txt` — kluczownik z dwoma nowymi nagraniami):
pasmo + mikrofon 56 / 56, kluczownik 333 -> **364**/369, ręka 14 / 14,
syntetyk + szum 469 -> **470**/470, kluczownik + szum 425 -> **442**/456,
QRM 142 -> **145**/257 (= sufit 145). Razem +82 słowa.
Plik po pliku (po kolejności wierszy — nazwy ucięte do 58 znaków się
powtarzają, porównanie po nazwie dawało fałszywe „gorzej"): 12 lepszych,
**1 gorszy o słowo**: kluczownik + szum przy S/N 0 dB, „SP2MSA" -> „MP2MSA",
„QSB" -> „*B" — rozrzut na poziomie szumu; przyjęte.
Syntetyk (`zbocza_trening ocen`): S/N -3..3 dB mediana błędu zbocza 2,2 ms
(zboczy_4: 2,8), fałszywe 10,9% (28,9%).

**Gdzie mieszka:** domyślny model `runs/zbocza_5` w `tools/odczyt.py`,
`tools/tester_viterbi.py`, `tools/viterbi_strojenie.py`. `etap2_trening`
zostaje przy zboczy_3 (drugi etap jest poza drogą). Wagi (`*.keras`) poza
gitem, jak dotąd — na `W:`.

**Co zostaje:** tłok 20 błędów — koniec nagrania (dalej do zbadania);
stacja < 25 Hz obok; live mode.

### Odczyt na żywo (21.10)

**Zasada** (`tools/na_zywo.py`): bufor ostatnich 20 s, co 2,5 s cała
sprawdzona droga na buforze od nowa (pętla tonu, przeciwsygnał, sieć zboczy,
jednostka, Viterbi); znak zatwierdzany, gdy skończył się >= 4 s przed końcem
bufora. Nic nie przepisane na wersję strumieniową — każdy krok był mierzony
na całych nagraniach, a okno 20 s ma skalę pętli tonu (6 s), przeciwsygnału
(10 s) i cepstrum (8 s). Sprawdzian: `symuluj` — nagranie podawane po 0,1 s.

**Szybkość — pierwsza wersja 5-6,5 s na krok co 2 s.** Zmierzone po kolei:
1. **grzebień 1,55 s** (cepstrum ~0) — na żywo cepstrum co 5 kroków, grzebień
   co 15, między nimi poprzednia jednostka; Viterbi oddaje odcinki zwycięzcy
   (bez trzeciego przebiegu) i liczy tylko ostatnie 12 s bufora;
2. **przeciwsygnał ~1 s bez niczego do skasowania** — nie pętle po siatce
   częstotliwości (zamienione na FFT: wynik co do bitu ten sam, zysk mały),
   tylko `filtfilt` (splot 801 współczynników w czasie, 38 wywołań na bufor:
   1,24 s). `_lp` przez FFT z tym samym dopełnieniem brzegów i stanem
   początkowym: różnica <= 3e-15, bufor wyjściowy identyczny, 3x szybciej
   (np. 40 m 14,0 -> 5,7 s na całe nagranie);
3. **`model.predict` kompilował sieć od nowa** dla każdego nowego rozmiaru
   ostatniego wsadu — kroki 15-27 s, dopóki bufor rósł, i na końcu nagrania.
   `zbocza._logit`: jedna `tf.function` z dowolnym wsadem. Logity różnią się
   od `predict` o <= 0,02 (zakres ~20; inne algorytmy splotu na karcie) —
   pełny test słów **1491/1628, każdy ze 104 plików bez zmian**
   (`out/viterbi_zb5_tf.txt` vs `out/viterbi_zb5.txt`).

**Wynik** (`out/na_zywo_symulacja.txt`, krok 2,5 s; błędy / 105 znaków):

| nagranie | na żywo | całość | liczenie / 147 s dźwięku |
|---|---|---|---|
| 6 m spokój | 0 | 0 | 79 s |
| 40 m dwie obok | 16 | 8 | 105 s |
| 40 m tłok | 22 | 20 | 91 s |

QRM 60 Hz +6 dB: na żywo = całość. Opóźnienie znaku (koniec znaku ->
zatwierdzenie) mediana ~5 s, maks. 6,5 s (raz 11 s w tłoku). Krok średnio
1,3-1,9 s na 2,5 s — szybciej niż czas rzeczywisty (bez przeciwsygnału do
roboty; z obcą do skasowania ~2,0 s — stąd krok 2,5, nie 2). Przy kroku 2 s
40 m dwie obok miało na żywo 8 = całość: różnica to tylko początek
(„UG I TEVT MMM MTM2PVF" zamiast „OK2PVF") — pierwsze sekundy z krótkim
buforem przy stacji 18 Hz obok.

**Karta dźwiękowa** (`na_zywo karta --device 15 --civ`): **21.10 sprawdzone
przez operatora na IC-7300 — nadawanie z RĘKI, odczyt na żywo, także
z przerwami w nadawaniu.** Słowa operatora: „kamień milowy, nigdy wcześniej
nie było wersji, co dekoduje z ręki". Bez nagrania i bez miary znakowej —
następnym razem nagrać sesję (`mic2wav --civ`) z zapisanym tekstem.
Z wydruku sesji (operator wkleił): uruchomione w Windows — TensorFlow BEZ
karty, sam procesor — i nadążało. Litery w większości dobre („SP2MSA DE
SQ2BVN", „QSB QSB", „HW??", „73"); błędy prawie wyłącznie w PRZERWACH:
„SP2 MSA", „S Q2BVN", „TKSF ER", „55 N" (5NN) — przerwa międzyliterowa
wzięta za międzywyrazową; „CQCQCQ", „DESQ2BVNPSEK" — odwrotnie. Viterbi
zakłada PL 3,5u / PS 7u (`viterbi.ODCINKI`); ręka ma własne proporcje.
Hipoteza do sprawdzenia na nagraniu ręki ze znanym tekstem: proporcje
przerw nadawcy uczone w trakcie odbioru (jak jednostka).

**Sprawdzone 22.10 — ODRZUCONE.** Nagranie `probki/reka/qso6_reka` (manipulator:
kropka 1,0 u, kreska 3,0 u, rozrzut < 5% — elementy maszynowe; przerwy
ręczne: międzyliterowa mediana 3,4 u, P10-P90 2,6-4,3; międzywyrazowa
6,9 u, 5,4-8,8 — rozkłady zachodzą na siebie w 4,5-5,5 u). Drugi przebieg
Viterbiego ze środkami PL/PS z pierwszego (B): +1 słowo (qso6_reka 11 -> 12),
reszta bez zmian; z rozrzutem z nagrania (C): 2 pliki lepsze, 2 gorsze.
Mediany tej ręki ≈ założenia Viterbiego (3,5 / 7) — błąd nie w środkach,
tylko w rozrzucie: przerwy ~5 u z samego czasu nie da się rozstrzygnąć.
**Nowa miara — całe słowa** (słowo nadane stoi w odczycie osobno; odczyt
cięty jak pole „nadane:", interpunkcja nie skleja): kluczownik 362/369,
syntetyk 470/470, **ręka 25/45** (qso6_reka 12/31 — przy „bez spacji" ~31).
Pierwsza wersja tej miary ciągnęła interpunkcję („QSO," ≠ „QSO") — syntetyk
wychodził 380/470, fałszywie. **Następny krok (propozycja):** przerwy
niejednoznaczne (~4-6 u) rozstrzyga słownik krótkofalarski + wzór znaku
wywoławczego („MYNAME" -> „MY NAME", „SP2 MSA" -> „SP2MSA").

### Odczyt na żywo, wersja 2 — znak na ekranie po ~1-2 s (22.10, gałąź `na_zywo_szybciej`)

**Objaw.** Operator, po sesjach z `start_na_zywo.bat`: „dekoduje, ale od
nadania znaku do pojawienia się na ekranie 6-7 s — upierdliwe". Wersja 1
zostaje odniesieniem: tag **`na_zywo_v1`** (jak Python przed przyspieszeniem
3D na COBRĘ).

**Przyczyna — zmierzona** (Windows, procesor, ta sama miara dla obu wersji:
koniec znaku -> chwila pokazania = koniec dźwięku w kroku + czas liczenia):
v1 = zwłoka zatwierdzenia ~5,1 s + liczenie kroku 1,4-2,3 s = **6,5-7,4 s**.
Koszt kroku na buforze 20 s (40 m tłok, 8 obcych): pętla tonu 0,22 s,
przeciwsygnał 1,12 s, sieć 0,23 s, **Viterbi 0,71 s** (pętla Pythona po
ramkach x stanach).

**Co zrobione:**
1. **Viterbi w numba** (`viterbi._naprzod`): te same działania w tej samej
   kolejności — 151 przebiegów ze 114 nagrań (`p_zb5`) **co do bitu ten sam
   tekst, odcinki i wynik**; 512 s -> 13 s (z kompilacją).
2. **Tekst wstępny**: znaki młodsze niż zwłoka zatwierdzenia pokazywane od
   razu (szare, przerysowywane co krok — `na_zywo.Ekran`); zatwierdzanie bez
   zmian. Litera bez >= 2 u ciszy za sobą nie jest pokazywana (`DOKONCZONA_U`)
   — bez tego „T -> N -> K" w trakcie nadawania: zmian wstępnego 174 -> 75
   na 105 znaków (6 m), opóźnienie +0,4 s.
3. **Krok co >= 0,5 s, a gdy liczy się dłużej — zaraz po poprzednim**;
   bufor 12 s zamiast 20 (Viterbi i tak liczył ostatnie 12 s); jednostka
   z P sklejonego z kroków (20 s).
4. **Jednostka w każdym kroku, póki przebieg < 8 s** — bez tego pierwsza
   jednostka (z 2 s) trzymała się 12,5 s: „UG I TEVT MMM MTM TTMNM..." na
   początku 40 m (30 błędów zamiast 9).
5. **Rozgrzewka** przed odbiorem (`rozgrzej`): pierwszy krok w WSL trwał
   14,4 s (TensorFlow + kompilacja numba).

**Wynik** (symulacja, Windows procesor; błędy / znaków nadanych):

| nagranie | błędy v1 | **błędy v2** | v1: znak na ekranie | **v2: wstępny (mediana / P90)** | v2: zatwierdzony |
|---|---|---|---|---|---|
| 6 m spokój | 0/105 | **0** | 5,1 + 1,8 s | **1,4 / 1,7 s** | 5,1 s |
| 40 m dwie obok | 16/105 | **9** | 5,0 + 2,3 s | **1,8 / 3,4 s** | 5,5 s |
| 40 m tłok | 22/105 | **22** | 5,1 + 2,1 s | **1,7 / 2,9 s** | 5,5 s |
| ręka qso6_reka | 12/118 | **12** (tekst = całość) | 5,3 + 1,4 s | **1,0 / 1,4 s** | 4,9 s |

Krok średnio 0,56-0,99 s, całość 134-166 s na 147-180 s dźwięku — procesor
zajęty w ~90%; w WSL z kartą graficzną 0,47 s (sieć to mała część kroku,
reszta to procesor). Most Windows -> WSL sprawdzony z nagraniem: tekst
wstępny narasta litera po literze, czas rzeczywisty. **Nie sprawdzone na
radiu** — następny krok: operator na IC-7300.

**Na radiu (23.10, operator):** „chyba szybciej, ale jeszcze nie wicher —
do prowadzenia łączności trochę za wolno; animacja z podmieniającymi się
literkami fajna". Pomysł operatora: przejście na .exe. **Nie da** — exe to
ten sam interpreter w paczce, a czas idzie w numpy/scipy/TensorFlow
(skompilowane C) — interpretacja kosztowała tylko w Viterbim (zrobione:
numba). Prawdziwa strata: v2 liczyła każdą próbkę ~24 razy (bufor 12 s co 0,5 s).

### Odczyt na żywo, wersja 3 — strumieniowo, znak po ~0,4 s (23.10, gałąź `na_zywo_strumien`)

**Zasada** (`tools/na_zywo.py`; v2 = tag `na_zywo_v2`): każda próbka
liczona raz-dwa, nie od nowa co krok.
- **Analiza** co 2 s na ostatnich 10 s w **osobnym procesie**: pętla tonu
  -> ton naszej (mediana z ostatnich 3 s); obce do skasowania
  (`przeciwsygnal.obce_w_oknie` — te same progi co w odczycie całości);
  wzmocnienie; kandydatki jednostki (cepstrum, grzebień).
- **Krok co 0,25 s**: tylko ostatnie 4 s — odejmowanie obcych, przestrojenie
  ze stałą fazą (kawałki się sklejają), obraz, JEDNO okno sieci kończące się
  teraz. Ramka P zamarza, gdy wyjdzie za środek okna (1,28 s kontekstu
  z obu stron — jak środkowa połowa okien w odczycie całości).
- **Po każdej nowej analizie** niezatwierdzone 7 s przeliczane od nowa.
- Viterbi (numba) na 12 s jak w v2.

**Po drodze (zmierzone, symulacja w tempie nagrania):**
1. Wątek zamiast procesu: grzebień i pętle przeciwsygnału to w dużej
   części Python — wątek trzymał blokadę interpretera, krok 0,6-1,8 s
   zamiast 0,05 s. Proces („spawn", też w WSL — fork z działającym
   TensorFlow grozi zawieszeniem): najdłuższy krok 0,1-0,6 s.
2. Ramki zamrożone z decyzjami sprzed 2 s: na początku nagrania analiza
   z 2 s szumu dała wzmocnienie +12,6 dB zamiast -4,8 — szum czytany jako
   „E I", „TFE E S E D". **Szybkie przyciszenie (jak ARW) sprawdzone
   i USUNIĘTE** — nic nie dało. Przeliczanie niezatwierdzonego po analizie —
   pomogło (40 m tłok 25 -> 23 błędy, P90 2,4 -> 0,5 s).

**Wynik** (Windows procesor; błędy / znaków nadanych; opóźnienie = koniec
znaku -> ekran, zegarem):

| nagranie | błędy v2 | **błędy v3** | v2 wstępny (mediana / P90) | **v3 wstępny** | krok v3 śr. / maks. |
|---|---|---|---|---|---|
| 6 m spokój | 0/105 | 1 | 1,4 / 1,7 s | **0,4 / 0,5 s** | 0,05 / 0,60 s |
| 40 m dwie obok | 9/105 | 10 | 1,8 / 3,4 s | **0,5 / 0,7 s** | 0,10 / 0,53 s |
| 40 m tłok | 22/105 | 23 | 1,7 / 2,9 s | **0,4 / 0,5 s** | 0,05 / 0,37 s |
| ręka qso6_reka | 12/118 | **12** (= całość) | 1,0 / 1,4 s | **0,4 / 0,5 s** | 0,05 / 0,12 s |

Zatwierdzony: mediana 4,2 s (v2 ~5 s). Procesor: ~0,05 s na krok 0,25 s
(v2: 0,6-1 s na 0,5 s). Różnica v3 - v2 to po jednym znaku na początku
nagrania (pierwsza litera przy wzmocnieniu z samego szumu) — na żywo
dekoder chodzi ciągle, start sesji to pierwsze sekundy. 0,4 s to blisko
granicy: literę widać dopiero po 2 u ciszy (`DOKONCZONA_U`, przy 12 WPM
0,2 s), reszta to krok 0,25 s. Most Windows -> WSL (GPU) sprawdzony
z nagraniem 40 m tłok.

**Na radiu (23.10 wieczór, IC-7300, ręka, Windows procesor).** Sesje
nagrywa sam dekoder (`probki/sesje/`: WAV, opis z CI-V, dziennik kroków)
— nagrywarka ekranu Windows nie zapisuje wejścia USB. Pomiar z nagrania
ekranu Z DŹWIĘKIEM (operator włączył „Słuchaj tego urządzenia”), sesja
215850, 59 s: litery na ekranie liczone klatka po klatce (30 kl./s), końce
liter z obwiedni tonu; 45 pojawień, 44 końce liter, k-te do k-tego:
**opóźnienie mediana 0,25 s, P10 0,09, P90 0,39 s** — względem dźwięku
z głośników komputera (ścieżka „słuchaj” sama coś opóźnia, więc względem
radia nieco więcej; symulacja tej sesji z pliku: 0,4 s). Krok w 8 sesjach
(do 22 min): średnio 0,045-0,053 s. Po drodze: Windows dwa razy
przenumerował kartę USB (15 -> 18 -> 20) i skrypt nie otwierał karty —
karta wybierana teraz po nazwie („USB Audio”, WASAPI).

### Szum w ciszy czytany jako „E EI EE” — wzmocnienie trzymane w ciszy, blokada szumów (23.10)

**Objaw** (operator: „jak jest cisza przez dłuższy czas, nabiera artefaktów”;
pomysł: suwak minimalnego poziomu). Sesja 214326: na żywo 621 znaków,
w przerwach ciągi „E EI EE I ESIE IUE EETE”.
**Przyczyna — zmierzona:** odczyt CAŁOŚCI tego samego nagrania daje 83 znaki
i czysty tekst — to wada trybu na żywo. Analiza co 2 s liczy wzmocnienie
z okna 10 s; w ciszy okno ma sam szum i wzmocnienie podnosi go do poziomu
elementów. W tej sesji w przerwach prawie cyfrowa cisza (-59 dB, stacja +38).
**Co pomogło:** wzmocnienie STOI, gdy w oknie analizy nie ma kluczowanej
stacji albo szczyt obrazu jest > 30 dB (`SPADEK_CISZY_DB`) niżej niż przy
ostatniej stacji (ARW w radiu). Samo „brak kluczowanej stacji” dało 322
znaki — w cyfrowej ciszy pętla tonu i tak coś łapie. Z oboma: różnica na
żywo / całość 242 -> **17 znaków** (zostaje tylko pierwsza przerwa, zanim
jest odniesienie). Nagrania testowe 1/10/25/12 błędów (przed: 1/10/23/12;
40 m tłok skacze 23-25 między przebiegami od początku v3).

**Blokada szumów** (`dsp/blokada.py`, suwak w okienku `na_zywo okno`):
poziom tonu naszej (±8 Hz, ramki 128 ms) nad podłogą (P20 z 10 s); gdzie
przez 0,6 s w obie strony nic nie wystaje ponad próg — P = cisza. Odczyt
całości ~120 nagrań: próg do 10 dB bez zmian (2252 -> 2258 błędów / 3833),
12 dB 2495, 15 dB 2845 — zjada słabe (zaszumione -3 dB). W sesjach z radia
sygnał 30-47 dB nad podłogą, szum w przerwach maks. 12-17 dB — tam próg
~20 dB oddziela czysto. **Domyślnie wyłączona (0 dB)**, operator ustawia
suwakiem do sytuacji; zmiany progu zapisywane w dzienniku sesji. Okienko
(tkinter): tekst jasny/szary, wskaźnik tonu nad szumem z kreską progu,
zamknięcie okna zamyka sesję porządnie. `start_na_zywo.bat` -> okno.
Na radiu 23.10 (operator, zrzut okna, 14 min, blokada 5 dB): bez śmieci
w przerwach, krok śr. 0,055 s; operator: „bardzo ładnie to działa”.

### Słownik — spacje rozstrzygane słownikiem, znane słowa na zielono (24.10)

**Objaw:** ręka — litery dobre, przerwy nie: „CQCQCQDESQ2BVN”, „MYNAME”,
„TKSF ER”, „SP2 MSA”; całe słowa ręka 25/45 przy literach prawie bez błędu.
Przerwy ~5 u z samego czasu nie do rozstrzygnięcia (rozkłady zachodzą,
wpis wyżej). **Decyzja operatora:** słowa znane ZIELONE, spacje wokół nich
poprawione, LITER NIE POPRAWIAĆ („nie będziemy wiedzieli, czy dekoder pracuje”).
**`dsp/slownik.py`:** słownik ogólny (Q-kody, skróty, słowa QSO — z praktyki,
NIE z tekstów nagrań testowych), osobisty (`dsp/slownik_osobisty.txt`: imię,
QTH), wzór znaku wywoławczego i RST. Programowanie dynamiczne po literach:
znane słowo zyskuje tyle, ile ma liter; spacja przestawiana tylko przy
przerwie niejednoznacznej (rozdzielić >= 3,0 u, skleić <= 6,0 u), kara 0,3.
**Bezpiecznik:** pierwsza wersja zrobiła z „MAR IUS” „M AR IUS” (AR w
słowniku) — rozdzielić ciąg z odczytu wolno tylko między dwoma znanymi,
obok znanego długiego (>= 4 litery: znak) albo obok „=”, „?”.
**Wynik** (114 nagrań, całe słowa; `p_zb5`):

| | bez | ze słownikiem |
|---|---|---|
| ręka | 25/45 | **38/45** |
| pasmo + mikrofon | 45/62 | **51/62** |
| kluczownik | 362/369 | 363/369 |
| zaszumione syntetyk / prawdziwe | 470/470, 434/456 | bez zmian |
| QRM | 141/257 | bez zmian |

Bez bezpiecznika rozdzielanie od 3,0 u traciło 15-25 słów na kluczowniku
i zaszumionych; sklejanie do 7 u: kluczownik -4. W okienku: tekst
zatwierdzony przez słownik (końcówka 120 znaków przerysowywana co krok,
starsze zamrażane), znane słowa zielone, „M+IUS” zostaje jak jest.
Rzadkie dwuliterowe (EL, OB, OT, GG, AA, AB, BN, NO) usunięte — „EL”
zielone w śmieciach przed pierwszą stacją; wynik bez zmian (1497).

**Wodospady w okienku** (prośba operatora 24.10): dwa, przesuwane razem
od prawej do lewej, kolumna co 20 ms (FFT 512) na TYCH SAMYCH chwilach —
wejście z radia 300-1300 Hz i sygnał do sieci (obce skasowane, nasza na
750 Hz) 500-1000 Hz. Wygląd jak Live-Specgram operatora
(`W:\PyCharmMiscProject\Live-Specgram-master3`: jet, 60 dB pod maksimum).
Obraz przez Tk PhotoImage z PPM (2,7 ms na obraz 980x90, bez Pillow).
Zakres barw 40 dB zamiast 60 (operator 24.10: przy 60 szum na 40 m jasny
jak sygnał). Słownik uzupełniony slangiem krótkofalarskim (tabela
z Wikipedii) i pełną listą kodów Q — oba wkleił operator; 459 słów,
całe słowa bez zmian (1497: ręka 38/45, nigdzie strat).

**Po pierwszym oknie na radiu (24.10)** — trzy poprawki, operator: „zrób
wszystkie trzy”:
1. Fałszywe zielone ze slangu: „T MA YNAMIS”, „MO O M” — dwuliterowe tylko
   z listy najczęstszych (`DWULITEROWE`: DE UR OM GM ES HR FB TU 73 ...);
   rzadkie (MA, MO, EL, OB...) pomijane. Wynik bez zmian (1497).
2. „QS B”, „QR Z”, „QS L” — przerwa > 6 u. Kod Q (z listy operatora) wolno
   skleić do 9 u (`SKLEJ_Q_U`); 8-14 u: +1 słowo (pasmo 52/62), nigdzie
   strat. Sesja 004621: „QR Z” -> QRZ, „QS B QSL QSB QSL QS L” -> „QSB QSL
   QSB QSL QSL”; dwa „QS B” z przerwą > 9 u zostają.
3. Wodospad: skala barw (maksimum) opadała 1 dB/s — w ciszy szum świecił
   jak sygnał; teraz 0,1 dB/s.

### Aplikacja (exe) dla innych operatorów — bez TensorFlow (24.10)

Operator: „exe dla SP2MSA” — ma laptopa przy radiu, bez naszego środowiska.
**Problem:** TensorFlow = 1,5 GB na dysku; exe z nim ogromne i wolne.
**Rozwiązanie:** sieć zboczy_5 przepisana na numpy (`dsp/siec_numpy.py`):
sploty z wliczoną normalizacją (wagi `runs/zbocza_5/siec.npz`, 4,2 MB),
ReLU, max-pooling, dodawanie. Logity numpy - TensorFlow: maks. 1,3e-5
przy zakresie 25; odczyt całości **identyczny na 12/12 nagraniach**
(kluczownik, ręka, zaszumione -3 dB, QRM). Okno sieci 52 ms (TF szybszy:
krok na żywo śr. 0,13 s zamiast 0,05 — nadąża, krok sam się wydłuża).
**`tools/aplikacja.py`:** okno startowe (karta dźwiękowa — WASAPI najpierw;
CI-V Icom z wyborem portu i prędkości albo ton CW ręcznie; zapis sesji),
sesje i słownik osobisty w Dokumentach\DekoderCW, ustawienia w %APPDATA%.
numba w exe bez pamięci podręcznej (brak plików .py) — kompilacja przy
starcie. CI-V bez czarnego okna PowerShella (CREATE_NO_WINDOW).
**`budowa_exe.bat`:** wagi z aktualnego modelu, PyInstaller (bez TF,
Keras, matplotlib...), `dist\DekoderCW.zip` z instrukcją CZYTAJ.txt.
Katalog 178 MB, ZIP 119 MB (llvmlite 64 MB, scipy 46 MB). **Sprawdzone:**
exe rozpakowane poza projektem, PATH bez Pythona, nagranie zamiast karty
(`--proba plik.wav sekund katalog`): odczyt, sesja zapisana, start ~20 s.
**Nie sprawdzone:** na innym komputerze i z prawdziwą kartą w exe.

**Exe na IC-7300 „nie działa” (operator, 24.10).** Okno bez konsoli — zero
śladu; dopisany dziennik `Dokumenty\DekoderCW\dziennik.txt` (wyjście, błędy,
podsumowanie sesji). Przyczyna: `PortAudioError: Unanticipated host error
... GLE 0x490` przy otwarciu karty WASAPI. Zmierzone: ta sama karta otwiera
się z głównego wątku, z wątku — nie, gdy PortAudio wystartował w innym
wątku. Aplikacja: lista kart w oknie startowym (główny wątek), karta
w wątku dekodera; `start_na_zywo.bat` miał wszystko w jednym wątku, dlatego
działał. Co pomogło: `sd._terminate(); sd._initialize()` w wątku, który
otwiera kartę (`_strumien_karty`). Po drodze: PowerShell (CI-V) po pełnej
ścieżce, nieudany CI-V nie zatrzymuje odbioru. Exe na karcie IC-7300 z CI-V:
58 s, krok śr. 0,12 s, odczyt „... SP2BVN PSEK ... 73 DE SQ2BVN SQ2BVN”.

**Wodospad przycinał się co ~2 s** (operator). Zmierzone: 28-31 przerw
> 200 ms na 64 s, każda ~0,35 s — także po przeniesieniu dekodera do
osobnego procesu (dobre samo w sobie: okno ma interpreter dla siebie). Prawdziwa
przyczyna: po przeliczeniu (co 2 s) nowych kolumn nie ma ~0,6 s, a kolejka
animacji miała zapas 0,3 s i pustoszała. Zapas 0,7 s + tempo z długości
kolejki: 0 przerw > 100 ms, najdłuższa 63 ms. Obraz ~0,7 s za dźwiękiem.

### Instalator dla ludzi bez Pythona i bez IC-7300 (24.10)

Operator: program ma trafić do innych krótkofalowców (nie-informatyków);
sygnały, których dekoder nie czyta, mają spływać same — „samograj”, bo
u niego (linia 110 kV obok) nie da się nagrać wszystkich rodzajów sygnałów.
- **Ustawienia w rejestrze** (`HKCU\Software\SQ2BVN\DekoderCW`, prośba
  operatora): język, karta (po NAZWIE z API — numery się zmieniają), CI-V,
  ton, zapis, sprawdzanie wersji, położenie okna, próg blokady, znak.
- **Język PL/EN** (`tools/teksty.py`), domyślnie z języka Windows.
- **„Zgłoś problem z dekodowaniem”**: ZIP w stałym układzie do przetworzenia
  automatem — `raport.json` (format `cw-raport-1`: wersja, czas, język, znak,
  nadane, opis, ustawienia), `nagranie.flac` (ostatnie 15 min sesji),
  `sesja.txt/.log`, koniec dziennika; zapis w Dokumenty\DekoderCW\raporty.
  Poczta: Simple MAPI (Outlook/Thunderbird dołącza plik sam), inaczej mailto
  + Eksplorator z zaznaczonym plikiem. Adres skrzynki (`KONTAKT_EMAIL`)
  pusty — skrzynkę projektu zakłada operator; obsługa automatem do ustalenia.
- **Aktualizacje**: bez łatek (instalator 79 MB) — przy starcie (wyłączalne)
  publiczne API GitHuba, napis „Dostępna nowa wersja” z linkiem; nowa wersja
  instaluje się na starą, ustawienia i dane zostają.
- **Logo** (`tools/instalator/logo.py`, numpy bez Pillow): „CW” kropkami
  i kreskami nad kluczowanym tonem; PNG, ICO 16-256, obrazki kreatora.
- **Inno Setup 7** (`tools/instalator/DekoderCW.iss`): bez administratora,
  PL/EN, licencja GPL, menu Start (+ pulpit do wyboru), deinstalator.
  `budowa_exe.bat`: wagi -> PyInstaller -> ZIP -> `DekoderCW_setup_<wersja>.exe`.
**Sprawdzone:** raport z sesji (ZIP: json, FLAC 21 s = 100 kB, txt, log,
dziennik); instalacja cicha, zainstalowany program odczytał nagranie
(„OK2PVF DE SQ2BVN = GM OM TN”), deinstalacja bez śladów. **Nie sprawdzone:**
wysyłka MAPI (brak adresu), instalacja na innym komputerze. ~~Start programu
~30 s~~ — błąd pomiaru, wpis niżej (25.10).

**0.9.1 (24.10, operator):** wersje OBOK SIEBIE — „żeby gościu mógł porównać
nową wersję ze starą i stwierdzić, czy jego zgłoszenie zostało uwzględnione”:
AppId, katalog (`DekoderCW\<wersja>`), skróty i wpis w „Dodaj/usuń programy”
z numerem wersji; ustawienia i dane wspólne. Sprawdzone: 0.9.0 i 0.9.1
zainstalowane naraz (dwa wpisy), 0.9.1 czyta, obie odinstalowane bez śladu.
Raport bez męczenia użytkownika („niech nie wpisuje częstotliwości”): pola
nieobowiązkowe, program dopisuje sam stan okna (ostatni pasek stanu, ton nad
szumem, jednostka, próg blokady), z sesji (pasmo i ton z CI-V, tor, wersja,
statystyka kroków, zmiany blokady) i komputer (system, procesor, rdzenie, RAM).
Operator sprawdził zwykły mikrofon Windows (bez radia z USB) — działa.
Poczta w przeglądarce (operator, Firefox: „mail się nie otwiera, powstaje
tylko zip”): mailto nie przenosi załącznika, bez Outlooka/Thunderbirda nie ma
MAPI — okienko wysyłki: adres i temat do skopiowania, „Pokaż plik raportu”
(Eksplorator, plik do przeciągnięcia), „Otwórz program pocztowy” dla
mających. **„Otwórz nagranie…”**: dekoder od nowa na pliku (WAV/FLAC) zamiast
karty, tempo 1×/2×/4×/max, ton z opisu sesji, bez zapisu nowej sesji,
„Zgłoś problem” dołącza to nagranie, „Wróć do radia”. Sprawdzone: przełączenie
w trakcie (pierwszy dekoder zamknięty po 9 s), max: 52 s nagrania w ~25 s.

### Obieg zgłoszeń — Thunderbird zamiast konektora (25.10)

Operator: skrzynka Gmail projektu (zakłada sam, weryfikacja dwuetapowa)
w Thunderbirdzie na maszynie treningowej — „i tak trzeba mieć na maszynie
treningowej, żeby przeanalizować audio”; mniej tokenów, żadnych haseł poza
Thunderbirdem. Jedna skrzynka na kilka projektów: temat `[CW-DECODER] RAPORT
ZNAK wersja` (stały, bez polskich znaków; raport.json: `projekt`), reguła
w Thunderbirdzie -> folder CW-DECODER.
**`tools/zgloszenia.py`:** czyta mbox folderu z profilu Thunderbirda (albo
katalog / ZIP), tylko tematy z `[CW-DECODER]`; każde nowe -> `zgloszenia/`
(poza gitem: audio, adresy): rozpakowany raport, odczyt bieżącą wersją,
miary (ton nad szumem, dryf, tempo, rozrzut przerw, poziom, obce stacje
WZGLĘDEM naszej), diagnoza, szkic odpowiedzi w języku zgłaszającego;
zbiorczo PODSUMOWANIE.md (bez adresów), ODPOWIEDZI.html (mailto: klik ->
okno wiadomości), przetworzone.json (drugi przebieg nic nie powtarza).
**0.9.2 na komputerze operatora (25.10):** instalacja „gładko”, mikrofon Windows
— wodospad i odczyt działają; raport utworzony, wysłany Thunderbirdem, doszedł
do Gmaila z załącznikiem. Poprawki z tej próby: przycisk „Wyślij pocztą”
(zamiast „Otwórz program pocztowy”) i tylko raz na raport — kilka kliknięć
otwierało kilka takich samych wiadomości. Filtr najlepiej w Gmailu (etykieta
CW-DECODER, „nigdy do spamu”), IMAP — w Thunderbirdzie etykieta = folder.
**Pierwsze prawdziwe zgłoszenie (25.10, operator, mikrofon, konto POP3):**
skrypt przeczytał Mail\pop.gmail.com\Inbox (bez folderu — gdy go nie ma,
skrzynki odbiorcze kont Gmail; raporty wybiera temat). Diagnoza pierwszej
wersji: „ton pływa o 126 Hz” — fałsz: pętla tonu szła za mową operatora
w przerwach. Dryf liczony w chwilach klucza: 37 Hz (pojedyncze „E” z mowy też
są „kluczem”), tylko w kreskach: brak dryfu. Dodana reguła: udział pojedynczych
E/T/I w odczycie > 30% -> „szum lub mowa w przerwach, pomoże blokada” (tu 59%).
`--ponow`: analiza od nowa wszystkich zgłoszeń, PODSUMOWANIE.md od zera.

**Start programu — zmierzony (25.10).** Szacowane „~30 s” było błędem
trybu próbnego: odtwarzanie nagrania spało 0,1 s PO każdym kawałku, czas
liczenia doliczał się do snu i nagranie szło ~0,7x (31 s dźwięku w 43 s okna
— wyglądało na długi start). Ten sam błąd miało „Otwórz nagranie” 1x; teraz
równanie do zegara (42 s w 45 s). Znaczniki czasu w dzienniku (exe):
na zimno (pierwsze uruchomienie po zbudowaniu / włączeniu komputera) okno
2,2 s, pierwszy odczyt +7,8 s (rozgrzewka 6,4 s: biblioteki z dysku,
kompilacja numba); na ciepło okno 0,2 s, pierwszy odczyt +2,0 s. Do skracania
nie było czego — komunikat przy ładowaniu mówi, że na zimno do kilkunastu s.
**Pierwsza reguła QRM była zła:** „obce stacje blisko” przy nagraniach
ręki i 6 m — to prążki własnego kluczowania, -24...-32 dB względem naszej;
prawdziwa obca w 40 m tłok: -3 dB. Teraz liczy się obca >= -12 dB
(jak `przeciwsygnal.POZIOM_MIN_DB`). Sprawdzone na testowym mboxie (2 raporty
+ mail innego projektu) i raporcie z 40 m tłok: „703 Hz -3 dB, 871 Hz -11 dB”.

### Instrukcja z obrazkami dla laików (25.10)

Operator: „zrób instrukcję z obrazkami dla laików”. `docs/instrukcja/instrukcja_pl.html`
(A4) → PDF przez Edge w `budowa_exe.bat`; w instalatorze jako `Instrukcja.pdf`,
w menu Start „Instrukcja <wersja>”. 5 stron: pobranie z GitHuba, instalacja
krok po kroku (5 zrzutów kreatora), ustawienia, okno, zgłoszenie problemu.
**Zrzuty kreatora Inno — pułapka:** instalator uruchomiony z terminala
Claude Code albo dotknięty przez UI Automation sam zamykał okna dialogowe.
Działa: start przez `explorer.exe` + plik .bat, klikanie `BM_CLICK`
(`PostMessage`), zrzut `PrintWindow` (bez wyciągania okna na wierzch).
Przy pierwszej próbie „Uruchom” na ostatniej stronie nie odznaczyło się
i program wystartował na mikrofonie — sesję skasowano, wersję testową
(na bieżącego użytkownika) odinstalowano; 0.9.2 operatora nietknięta.

### Okno tekstu: przewijanie, kopiowanie, „Wyczyść” (25.10)

**Objaw (operator):** przy dużej ilości tekstu brak paska przewijania, nie
da się wrócić do starszego odczytu, skopiować go ani wyczyścić okna.
**Przyczyna:** `tk.Text` bez paska, a co krok dekodera (0,25 s) `see("end")`
ściągało widok na koniec; pole przyjmowało też pisanie z klawiatury, które
psułoby znacznik „otwarte” (końcówka rysowana co krok od nowa).
**Teraz** (`tools/na_zywo.py`, `okno`): pasek z prawej; za tekstem idzie
tylko, gdy widok jest na dole i nic nie jest zaznaczone; tylko do odczytu
(klawisze poza Ctrl+C / Ctrl+A i strzałkami zablokowane, wklejanie też);
menu pod prawym przyciskiem (Kopiuj, Kopiuj wszystko, Wyczyść okno);
przycisk „Wyczyść” — tylko ekran, zapis sesji i raport bez zmian.
**Sprawdzone** (próba w scratchpadzie, okno z nagraniem `sesja_20261023_204213`):
przewinięty w górę widok po 6 s dekodowania nadal na górze (yview 0,0);
na dole idzie za tekstem; Ctrl+A + Ctrl+C dało w schowku cały tekst; pisanie
i wklejanie nie zmieniły treści; po „Wyczyść” 0 znaków, po 15 s nowy odczyt.
Wchodzi do 0.9.3 (wydanie jeszcze nieopublikowane). Zrzut okna w instrukcji
(`okno_pl.png`) sprzed zmiany — bez przycisku „Wyczyść”.

### Brak pamięci zatrzymywał odbiór (26.10, zgłoszenie SQ2MMX)

Pierwsze zgłoszenie z zewnątrz — dziękujemy SQ2MMX (0.9.2, laptop Windows 11,
7,7 GB RAM, karta USB 44,1 kHz).
**Objaw:** dwie sesje padły zaraz po starcie, w dzienniku
`_ArrayMemoryError: Unable to allocate 90.0 MiB` i w drugiej `… 2.00 MiB`
(splot w `dsp/siec_numpy.py`); odbiór stał do ponownego uruchomienia
programu. Trzecia sesja przeszła 20 min bez błędu.
**Wersja:** 0.9.3
**Przyczyna:** brakło pamięci całemu systemowi — skoro nie dało się przydzielić
nawet 2 MiB, to nie dekoder ją zjadł. Zmierzone na jego nagraniu (300 s,
SiecNumpy jak w exe): szczyt 380 MiB dekoder, 510 MiB z procesem analizy;
wsad sieci 4 zamiast 64 oszczędza tylko 60 MiB — nie zmieniane. Każdy wyjątek
w kroku kończył proces dekodera. Do tego wynik z procesu analizy był zdejmowany
dopiero PO `.result()`, więc błąd analizy wypadałby w każdym następnym kroku,
a proces analizy zabity przez system (`BrokenProcessPool`) psuł wszystkie
następne zlecenia.
**Teraz** (`tools/na_zywo.py`): `MemoryError` / `BrokenProcessPool` w kroku —
krok przepada (wpis „krok pominięty” w dzienniku), odbiór idzie dalej;
dopiero `BRAKI_PAMIECI` = 40 kroków z rzędu (~10 s) kończy dekoder błędem
w oknie. Proces analizy odnawiany, gdy padł w trakcie zlecenia i gdy padł
między zleceniami. `koniec()` w `finally` złapany — bez tego przy braku
pamięci sesja nie była zamykana, a okno nie dostawało „koniec”.
**Sprawdzone** (próba w scratchpadzie, `_praca_okna` na 120 s nagrania
SQ2MMX, sztuczny `MemoryError` w sieci): co 10. wywołanie — 38 kroków
pominiętych, odbiór do końca, tekst jak bez błędów w częściach bez braków;
proces analizy zabity w 25. s (3 biegi: dwa razy między zleceniami, raz
w trakcie — jeden krok pominięty) — dalej normalnie; brak pamięci stały —
po 40 krokach błąd do okna, sesja zamknięta, „koniec” wysłany.
**Z tego samego nagrania, otwarte:** zlane litery w wywołaniu
(„CQPOTADEF*SZF*SZPSE” — aktywator POTA, znak nieczytelny) i „E E T”
w przerwach — to nie szum (jak podała automatyczna diagnoza
`tools.zgloszenia`), tylko słabsze stacje ~10 dB nad szumem między
nadawaniami aktywatora; blokada 6 dB nie pomaga i gubi część tekstu,
10 dB obcina początek CQ.

### Wolny laptop i fałszywy „dryf” w diagnozie (27.10, zgłoszenie SQ2MMX)

Drugie zgłoszenie SQ2MMX (0.9.2): 13 min nasłuchu SX37VER i SV1ENG,
22–28 WPM, wiele łączności pod rząd. Silne stacje czytane dobrze także na
żywo na jego laptopie; „SM2MMX 5NN” sprawdzone w kluczowaniu — w eterze
naprawdę SM (`... -- ..--- -- -- -..-`), nie błąd dekodera.
**Wersja:** —
**Wolny krok — objaw:** w sesji krok średnio 0,44 s przy założonych 0,25 s
(58% kroków dłuższych). Zwykły krok na starcie 0,17 s, krok z przeliczeniem
(co 2 s nowa analiza -> sieć od nowa na 7 s) 0,9 s; po ~150 s oba dwa razy
wolniejsze (0,3 i 1,5–1,7 s) — hipoteza: procesor się grzeje albo oszczędza
energię (Intel rodziny 6 model 186, 12 wątków — mobilny, część rdzeni
energooszczędnych). U nas (Ryzen 5 3600) to samo nagranie: 0,074 i 0,35 s.
**Czy to szkodzi — zmierzone:** odcinek 150–450 s na żywo, krok sztucznie
spowolniony (sen po kroku, bez obciążania procesora), porównanie z odczytem
całości (353 znaki): 1x — 74 różnice, 29/31 słów ≥ 4 litery; 2,5x (jak jego
laptop na starcie) — 71, 29/31; 5x (krok 0,86 s) — 67, 28/31; jego laptop —
93, 28/31. Wolny krok tylko opóźnia tekst, odczytu nie psuje (`dodaj()`
łączy kroki, okno sieci 2,56 s pokrywa przerwę).
**Gdzie idzie czas:** prawie cały w sieci (Viterbi 5 ms). Wątki OpenBLAS
nic nie dają — 1 wątek 0,073 s na okno, 12 wątków 0,054 s; drugi proces
liczący naraz dokłada ~0,015 s przy każdej liczbie wątków (sieć w numpy
ograniczona pamięcią, nie rdzeniami). Przeliczenie 7 s liczy 6 okien po 512
ramek (3072 ramki na 1400) i bierze środkowe połowy; sieć jest splotowa po
czasie, zasięg 136 ramek. Jeden długi przebieg (zera 128 + obraz + 256):
−41% czasu przeliczenia, decyzje P>0,5 różne w 7 ramkach na ~280 tys.
(5 nagrań; różnica z 8 ramek zasięgu ponad połówkę okna). Do aplikacji
NIE wprowadzone — zysk to krótsze opóźnienie, nie lepszy odczyt.
**Diagnoza `tools.zgloszenia` — dwa błędy:** „ton pływa o 106,7 Hz” — dryfu
nie ma: SX37VER równo 719 Hz, SV1ENG 695–697 Hz, rozrzut z całego nagrania
łapał dwie stacje i sąsiadów. Teraz dryf to rozrzut tonu kresek w obrębie
jednego nadawania (kreski z przerwą < 2 s), mediana po nadawaniach (≥ 5 kresek):
to zgłoszenie 2,5 Hz; syntetyczne: równa 0, dryf 60 Hz w nadawaniu -> 38 Hz
(wykryty), dwie równe stacje 700/760 Hz -> 0. Drugi: w polu „nadane” opis
(„Dane do uczenia algorytmów”; 26.10 „Dane do trenowania modelu”) -> 743
i 971 „błędów”. Teraz „nadane” liczone tylko, gdy da się je nadać Morse'em,
nie jest kopią opisu i (przy błędach > 2x znaków) choć jedno słowo jest
w odczycie; prawdziwa treść, nawet źle odczytana, nadal liczona.

### Odpowiedzi na zgłoszenia: `--odpisz` (27.10)

Operator: zgłaszający ma coś dostać, żeby nie czuł, że wysłał pocztę
w kosmos — najlepiej wpis z historii o tym, co się zmieniło po jego zgłoszeniu.
**Teraz:** wpis w HISTORIA.md z „zgłoszenie ZNAK” w tytule należy do zgłoszeń
tego znaku. `python -m tools.zgloszenia --odpisz [ZNAK]` otwiera w Thunderbirdzie
okno nowej wiadomości (adres, „Re: temat”, treść) — operator czyta i klika
„Wyślij”; nic nie wychodzi samo. Treść: szkic `odpowiedz.txt` (przy pierwszej
odpowiedzi), wpisy z historii jeszcze temu znakowi niewysłane (jeden znak —
jedna wiadomość, przy najnowszym zgłoszeniu), podpis operatora. (Do 28.10
był dopisek, że odpowiedź przygotowało AI; operator go zdjął — ludzie
przestają przysyłać, gdy uznają, że rozmawiają z maszyną; narzędzie pomaga,
odpowiada człowiek.) Gdy po czasie przybędzie wpis, następne
`--odpisz` otwiera „dalszy ciąg” z samym nowym wpisem. Co poszło —
`zgloszenia/wyslane.json` (zapisywane przy otwarciu okna; czy kliknięto
„Wyślij”, skrypt nie widzi). `--pokaz`: tylko wypisuje treść.
Treść idzie do Thunderbirda plikiem (`-compose "…,message='plik'"`), nie
`body=` — przecinki i apostrofy w treści psułyby wiersz poleceń; mailto
z ODPOWIEDZI.html ma limit długości. Nadawca: tożsamość Thunderbirda ze
skrzynką projektu (`preselectid` z prefs.js, adres = `KONTAKT_EMAIL`) —
w pierwszej próbie okno wzięło domyślne, prywatne konto operatora.
**Sprawdzone** (27.10, okno testowe na skrzynkę projektu): polskie znaki,
„cudzysłowy”, przecinki i apostrof w treści i temacie dochodzą bez zmian,
format tekstowy, nadawca — skrzynka projektu. Szkice `odpowiedz.txt` poprawione ręcznie
nie są już nadpisywane przez `--ponow` (27.10 oba szkice SQ2MMX trzeba było
przepisać, bo automatyczna diagnoza się myliła).

### Licznik uruchomień: nowa wersja sprawdzana po pliku `latest.json` (31.10)

**Wersja:** 0.9.4

**Objaw.** Tydzień po ogłoszeniu: 68 pobrań instalatora (0.9.2: 50, 0.9.3: 18
w 3 dni), zgłoszenia od dwóch osób (SQ2MMX, maciej_333). Nie wiadomo, czy
pozostali używają programu i nie mają uwag, czy zainstalowali i porzucili.
Pobrania instalatora tego nie rozstrzygają.

**Przyczyna.** Program przy starcie (opcja „Sprawdzaj nowe wersje przy starcie
(GitHub)”, domyślnie włączona) pytał API GitHuba o najnowsze wydanie — tych
zapytań GitHub właścicielowi nie liczy.

**Co zrobione.** Do każdego wydania dołączany jest plik `latest.json`
(numer wersji i adres wydania; robi go `budowa_exe.bat` w `dist\`). Program
sprawdza nową wersję, pobierając ten plik; GitHub liczy pobrania plików
wydania, więc licznik `latest.json` przy wydaniu = ile razy uruchamiano program
od jego publikacji (uruchomienia, nie osoby). Żadnych nowych danych: program
łączył się z GitHubem już wcześniej, wysyła tyle, co każde pobranie pliku.
Bez pliku w wydaniu — dawne zapytanie do API. Wyłączenie opcji w oknie
startowym wyłącza też licznik.

Sprawdzone: bez pliku (0.9.3) — odpowiedź z API jak dotąd; z plikiem
(podstawiony) — wersja z pliku, API niewołane. Czy GitHub podbija licznik
przy pobraniu przez `releases/latest/download/` — do sprawdzenia po wydaniu
0.9.4 (jedno uruchomienie, licznik +1).

**Gdzie mieszka.** `tools/aplikacja.py` (`sprawdz_wersje`), `budowa_exe.bat`.

### Tempo przy „ważonym” kluczowaniu: grzebień sprawdza długości znaków (28.10, zgłoszenie SQ2MMX)

**Wersja:** 0.9.4
**Objaw.** Trzecie zgłoszenie SQ2MMX (0.9.2, 30 min sesji, ON4TOR/P,
F5MQU, IT9IFI–OZ8CW). Silna, równo kluczowana stacja woła „CQ CQ DX DE F5LOL
F5LOL K”, a dekoder na żywo pisze „*0* O* *0* O*”. Obwiednia w samym
nagraniu (bez sieci): kropka 100 ms, kreska 242 ms, przerwa w znaku 42 ms —
jednostka u = 71 ms, waga b = 0,4 u (w zakresie treningu −0,1…0,5).
Sieć zboczy widzi to dobrze: z u = 71 ms Viterbi czyta czysto.
**Przyczyna — jednostka.** Cepstrum 98 ms, grzebień 48 ms. Grzebień
dopasowywał tylko POŁOŻENIA zboczy do siatki u. Gdy wszystkie zbocza leżą
na wielokrotnościach 2u = 142 ms, siatka 142/3 = 47 ms trafia w nie tak samo
dobrze jak 71 ms — tylko „kropka” ma wtedy 2 u, a kreska 5 u, czego w morsie
nie ma. Na żywo grzebień liczony co 37,5 s, poprzednia jednostka zostaje
kandydatką — przy wolnym kroku (0,45 s, laptop SQ2MMX) zła jednostka
trzymała się przez całe CQ. Symulacja w tempie rzeczywistym ze
spowolnieniem 2,5× odtwarza „0 M E 0 * * * * * * T 0 0 0”.
**Zmiana** (`dsp/grzebien.py`, `_bledy`): do błędu doszły dwa składniki —
długość znaku 1 albo 3 u, przerwa w znaku 1 u (inaczej stała kara jak
krawędź spoza siatki). Przy okazji wszystkie wagi b liczone naraz w numpy:
na 20 s historii 0,036 s zamiast 1,52 s (stara pętla) i 2,63 s (nowa
pętla); jednostki z wersji numpy i pętli identyczne na 105 nagraniach.
**Pomiary:**
- syntetyk (10–35 WPM, waga −0,1…0,5, 4 teksty, rozrzut krawędzi 0/8/15% u):
  jednostka w ±10% — stary **179/360**, nowy **358/360**; stary przy wadze
  0,4–0,5 trafiał 1–6/12, także przy wadze 0 i 10 WPM 3/12;
- na żywo (`na_zywo symuluj --szybko`, błędy wobec nadanego): qso6 kluczownik
  12 WPM 45 → **12** i 65 → **28** /105, qso1 CQ 17 WPM 42 → **0** /24,
  qrm_df060 31 → **25** /71, CQ ręką 91 → 80; zniknął zły początek sesji
  („MMM MTM TTMMM” zamiast „…SQ2BVN = GM OM”);
- SQ2MMX, 6 min z F5LOL, wolny krok 2,5×: oba CQ F5LOL czytane („CQ CQ DX
  DE F5L*F5LOL K”, „CQ CQ CQ DE F5L*F5L*K”), reszta bez zmian;
- pełny test słów (odczyt całego pliku, `viterbi_strojenie` na zboczy_5):
  1469 → 1467 /1659. Grzebień zgadza się teraz z cepstrum (kluczownik i ręka
  35 → 70 ms), więc słowa bez zmian; +1 OK1FPS, −3 SN0FMT_c — to nagranie to
  głównie powtarzany niezidentyfikowany sygnał („S S S”), jedna jednostka na
  cały plik wybiera się pod niego (37 ms); w oknach z samą stacją stary
  i nowy grzebień dają to samo (78–80 ms).
**Jednostka przy każdej analizie** (decyzja operatora, ten sam dzień):
grzebień kosztuje teraz tyle co nic, więc cepstrum i grzebień idą przy
każdej analizie (co 2 s dźwięku); `JEDNOSTKA_CO_S` 12,5 s i `GRZEBIEN_CO_S`
37,5 s usunięte z `tools/na_zywo.py`. Na żywo, błędy wobec nadanego (co
37,5 s -> każda analiza): qso6 2107 12 -> **6**, qso6 2354 28 -> 27 /105,
qrm_df060, OK1FPS, qso1, CQ ręką bez zmian; SN0FMT_c na żywo teraz z treścią
„*T FMT TEST DE SN0FMT” (wcześniej jej brak; licznik błędów rośnie z długością
odczytu, bo nadane to 15 znaków). Maks. krok w symulacji 0,36-1,34 s ->
0,11-0,61 s (grzebień nie dławi już procesora w trakcie kroku). SQ2MMX, wolny
krok 2,5×: oba CQ czyste — „CQ CQ DX DE F5LOL F5LOL K”, „CQ CQ CQ DE F5LOL
F5LOL K”; krok średnio 0,456 -> 0,384 s.

### Ton poza 400–1200 Hz: szukanie w 300–3000 Hz, gdy w paśmie nic nie ma (29.10, nagranie maciej_333)

**Wersja:** 0.9.5
**Objaw.** maciej_333 (elektroda) przysłał nagranie z własnego SDR na STM32:
krok strojenia tunera MxL5007 ok. 7 kHz, NCO bez przestrajania, więc ton CW
wychodzi przypadkowo — u niego 1492 Hz. Odczyt całego pliku: pusty tekst
(jednostka NaN). Przesunięty ręcznie na 750 Hz: „E R G HR YAESU FT 2OOO D ESAMP *
P WR 7 00W ES ANTANT DIPOLE E”.
**Przyczyna.** Pętla tonu patrzy tylko w FMIN..FMAX (400–1200 Hz) i łapała tam
szum ledwie nad progiem (kluczowany prążek 10 dB nad tłem, stacja 30 dB).
Szersze pasmo dla wszystkich było już próbowane i odrzucone (20.10: test_tonu
92,2 → 91,0%, środek filtra z szumu słabo określony).
**Zmiana** (`dsp/tune.py`): `track_tone` najpierw porównuje kluczowane prążki
w 300–3000 Hz z całego wejścia (`poza_pasmem`, odniesienie mocy jedno dla
zakresu). Gdy stacja spoza 400–1200 jest o `PRZEWAGA_DB` = 10 dB głośniejsza od
najgłośniejszej w paśmie (albo w paśmie nic, a ona >= 18 dB), pętla idzie
w 300–3000 Hz z tą stacją jako kotwicą (jak ton z radia: kluczowana w ±25 Hz
wygrywa). Ton z radia (CI-V, ręczny) poza 400–1200 — od razu tam. Do tego:
- `tune.analityczny`: przy zejściu w dół o więcej niż 450 Hz odcięcie pod
  zejście − 300 Hz (inaczej składowe poniżej zejścia wracają lustrem w obraz);
  dla tonów z pasma odcięcie zostaje 200 Hz;
- `przeciwsygnal.pasmo_obcych`: obcych szuka tam, co po przestrojeniu wpada
  w obraz (dla naszej w paśmie — 400–1200 jak dotąd);
- na żywo (`tools/na_zywo.py`): szukanie tylko do pierwszej prawdziwej stacji
  w paśmie (`tune.stacja_w_pasmie`, >= 18 dB nad tłem) — potem przerwa
  korespondenta przerzucałaby dekoder na obcą spoza pasma. Pierwsza wersja
  brała sam ton pętli: w pierwszych 2 s maciej_333 pętla złapała szum 575 Hz
  i szukanie zgasło na całą sesję (na żywo pusty tekst).
**Pomiary:**
- próg przewagi z 196 plików (probki/, zgłoszenia, maciej_333), całe pliki:
  maciej_333 (1) +20,2 dB; dalej najwyżej +4,4 dB (pile-up maciej_333 —
  prawdziwa stacja w paśmie), pozostałe <= +0,1 dB. Szukanie włącza się
  tylko na maciej_333 (1); koszt 1,2 s na 15 min nagrania;
- maciej_333 (1) odczyt całości: tekst taki sam jak z ręcznego przesunięcia
  na 750 Hz (było: pusty); na żywo w tempie nagrania: 6 znaków różnicy
  z całością, wszystkie w pierwszych sekundach („T *N *INHR YAESU…”);
- droga dla stacji w paśmie bit w bit: test_tonu 92,2% (bez zmian), okna jak
  na żywo (10 s co 2 s do pierwszej stacji) — 0 różnic na 194 plikach;
- diag 121/121 (nowy przypadek 16d: nadanie 1490 Hz, w paśmie szum).
**Czego nie zmienia:** górny wodospad w okienku pokazuje 300–1300 Hz — stacji
na 1492 Hz tam nie widać (widać ją na dolnym, „do sieci”, na 750 Hz).

### S-metr na pasku: CI-V → dBm → S z kalibracji generatorem (03.11)

**Wersja:** 0.9.5

**Objaw.** Do raportu RST brakowało S. CI-V był czytany tylko raz, przy starcie
(ton, pasmo), a wzór z opisu Icoma (0 = S0, 120 = S9, 241 = S9+60) nie mówi,
czy to prawda w tym radiu i jak wpływa przedwzmacniacz.

**Pomiar.** IC-7300MK2 operatora, 14,0147 MHz, generator National VP-8177A
(dBµV; dBm = dBµV − 107, zakładane 50 Ω — za tym: bez P.AMP S9 wypada dokładnie
przy −73 dBm). Bez P.AMP od S9 w górę zgodnie z normą (±2 dB), poniżej S9 radio
zaniża (−85 dBm = S5 na ekranie, norma S7). AMP1 podnosi wskazanie o ~7 dB,
AMP2 o ~12 dB (z punktów −59 i −43 dBm). Najsłabsze punkty (−121, −109 dBm)
zawyżone szumem toru generatora (bez kabla CI-V = 0) — pominięte; −33 dBm przy
AMP1 odstaje (przyrost 0,7 na dB zamiast ~2), podejrzany tłumik generatora.
Pierwsza seria była pomieszana: generator przestawiany, zanim odczyt CI-V
(3 s) się skończył — powtórzona z zasadą „nie ruszaj do »zapisane«”.

**Co zrobione.** `tools/radio/smetr.py`: tabele z kalibracji dla OFF/AMP1/AMP2,
przeliczenie na dBm i S wg normy (S9 = −73 dBm, powyżej 30 MHz −93 dBm, 6 dB na
jednostkę); poniżej najniższego zmierzonego punktu „≤”, Icom inny niż IC-7300MK2
(adres CI-V ≠ 0xB6) — wzór z opisu, „≈”. Odczyt w wątku okna co 0,5 s (pyserial,
DTR/RTS wyłączone przed otwarciem; tylko polecenia bez danych: 15 02, 16 02, 11,
03). Start z opóźnieniem 10 s i stop przed przełączeniem źródła — ten sam port
czyta przy starcie ton i pasmo. Wynik na pasku stanu („S8 (−81 dBm)”) i w
raporcie (`stan_okna.s_metr`). ATT dodany nominalnie — niekalibrowany (hipoteza).

Sprawdzone: przeliczenie na punktach kalibracji i na brzegach; okno z udawanym
radiem (podstawiony port) — pasek „S8 (−81 dBm)” dla 111 przy AMP1. Na
prawdziwym radiu (antena, 14,0147 MHz, AMP2): CI-V 133–144, program S8–S9
(−77…−72 dBm), ekran S9+10 — zgodnie z ~12 dB od AMP2. (Wcześniej radio
wyłączone odpowiadało „NG” na każde polecenie — program pokazuje wtedy brak S.)

Poprawka tego samego wieczoru (operator, po instalacji 0.9.5 z mikrofonem):
S tylko na pasku tekstu, i tylko z radiem — bez radia funkcji w ogóle nie widać.
„Nie robi się takich rzeczy… zrób go na szaro, że jest nieaktywny… muszą wtedy
marzyć o kablu”. Teraz rysowany S-metr obok suwaka blokady, widoczny zawsze:
skala 1-9 na 55 % szerokości, +20/+40/+60 na reszcie, zielony do S9, czerwony
powyżej, wartość z dBm na pasku. Bez CI-V szary z podpisem „podłącz radio kablem
USB (CI-V)”, w pierwszych 10 s „łączę z radiem”, po błędzie portu „radio nie
odpowiada”. Sprawdzone z kodu: okno z mikrofonem (szary) i z udawanym S-metrem
(S6, S9+13 — zielony i czerwony we właściwych miejscach). Z prawdziwym radiem
w oknie — jeszcze nie.

**Gdzie mieszka.** `tools/radio/smetr.py`, `tools/radio/kalibracja_smetra_ic7300mk2.csv`,
`tools/na_zywo.py` (`okno`: `smetr_start`/`smetr_stop`, `rysuj_smetr`).

### Transceiver w raporcie: producent i model z listy (03.11)

**Wersja:** 0.9.5

**Objaw.** Z raportów nie wiadomo, na jakim radiu dekoder pracował: karta
zgłasza się jako „USB AUDIO CODEC” (SQ2MMX), CI-V jest tylko u Icoma. Tego
samego dnia zadzwonił użytkownik Yaesu (FT-710?) — nie wiadomo, jakie radia
program już widział, więc nie ma czego wpisać w instrukcji.

**Co zrobione.** W formularzu „Zgłoś problem” dwa pola: producent i model
(`tools/radia.py`, jak w CHIRP-ie — wybór z listy zamiast wpisu, bo wpis
bywa z błędem). Gdy radia nie ma na liście, oba pola przyjmują wpis ręczny.
Wybór zapamiętany w rejestrze, idzie do `raport.json` jako `radio`.
`tools.zgloszenia` dopisuje radio do `analiza.md`, a w `PODSUMOWANIE.md`
liczy radia z raportów i oznacza te spoza listy — do dopisania w
`tools/radia.py`, w następnej wersji są już do wybrania. `SPRAWDZONE`
w tym samym pliku: tylko radia, na których dekoder naprawdę pracował.
Z niej `budowa_exe.bat` wstawia tabelę do rozdziału 7 instrukcji (między
znacznikami `<!-- RADIA -->`) przed drukiem PDF-a — lista w instrukcji nie
rozjedzie się z listą w programie. Zrzut formularza (`zglos_pl.png`) nowy.

Sprawdzone: formularz z podstawionym rejestrem i katalogiem (zmiana
producenta czyści model spoza jego listy, producent spoza listy zostawia
wpis ręczny, `raport.json` ma `{"producent": "Yaesu", "model": "FT-710"}`);
podsumowanie na trzech sztucznych analizach (radio z listy, spoza listy,
raport bez pola).

**Gdzie mieszka.** `tools/radia.py`, `tools/aplikacja.py` (`okno_raportu`,
`_zbuduj_raport`), `tools/zgloszenia.py` (`podsumowanie`, `_radio`).

### Grzebień z cepstrum + Viterbi — odczyt bez bramki (19.10) — PRZEŁOM

**Pomysł operatora:** jednostka z cepstrum („fizyka"), grzebień przykładany
do przebiegu, w komórkach prawdopodobieństwa zepsutego elementu, odczyt =
najbardziej prawdopodobny ciąg zgodny z gramatyką Morse'a („najkorzystniejsza
tabela prawdopodobieństw"; jak maska przesuwana po zapisie F2F w kasowniku);
bez bramki. `dsp/viterbi.py`: semi-Markow po odcinkach (kropka 1 u, kreska
3 u, przerwy 1 / ~3,5 / 7 u, cisza >= 10 u), wynik odcinka = 0,3 x suma
log P ramek (filtr dopasowany do długości) + kara log-normalna za długość;
siatka „sprężysta" (każdy odcinek własna długość). `tools/tester_viterbi.py`.
Wejście: P z sieci zboczy_3, pętla tonu = ton kluczowany.
**Pierwsza wersja (u tylko z cepstrum)** `out/viterbi_1.txt`: 777/828
(tabela 685); dwa nagrania przy 20 dB po 0 słów — cepstrum dało 110 ms
zamiast 67 ms. **Jednostka też jest parametrem** (`dekoduj_najlepiej`:
kandydatki z cepstrum i z grzebienia, wygrywa lepszy wynik Viterbiego na
ramkę), `out/viterbi_2.txt`:

| | tabela + bramka | **Viterbi** |
|---|---|---|
| pasmo + mikrofon (probki) | 53/62 | **56/62** |
| kluczownik | 281/282 | **282/282** |
| ręka | 14/14 | 14/14 |
| zaszumione 0-20 dB | 337/470 | **469/470** |
| w tym 0 dB / 3 dB | 0/94 / 55/94 | **93/94 / 94/94** |
| **RAZEM** | 685/828 | **821/828** |

Nowe na paśmie: F5OHS w Nagrywanie (6) (pierwszy raz kiedykolwiek), OK1FPS,
mic2. Spacje między słowami z odcinków PS/CI wychodzą same („CQ CQ CQ DE
SQ2BVN SQ2BVN PSE K"). Do zrobienia: gramatyka liter (tylko istniejące
kody, bez „*"), strojenie wag na osobnym zestawie, odczyt pliku -> tekst
całą nową drogą, praca na żywo.

**Zaszumione PRAWDZIWE nagrania** (`probki/zaszumione_real`: ręka CQ
i SP2KKB, kluczownik qso2 i qso5, szum banku 7025 i 3566 kHz FIL 500 Hz;
`tools/zaszum.py --katalog`, treść z pola „nadane:" opisu; zmierzone S/N
~1 dB niższe od zadanego), `out/viterbi_real_1.txt`:

| S/N | tabela + bramka | **Viterbi** | ręka | kluczownik |
|---|---|---|---|---|
| +6 dB | 114/114 | **114/114** | 28/28 | 86/86 |
| +3 dB | 2/114 | **114/114** | 28/28 | 86/86 |
| 0 dB | 0/114 | **109/114** | 28/28 | 81/86 |
| -3 dB | 0/114 | **88/114** | 28/28 | 60/86 |

**Viterbi po LITERACH** (litera = sztywny wzór 1/3/1 u, skala 0,9-1,1,
tylko istniejące kody) — sprawdzony 19.10 i USUNIĘTY: tekst prawie ten sam,
na kluczowniku gorszy początek („ANQ" zamiast „CQ"), wynik dopasowania na
ramkę gorszy (-0,020 vs -0,007) — sztywny wzór gorzej pasuje do zboczy niż
elastyczne odcinki; wybór po wyniku i tak brałby odcinki. Szybszy (2-3x).

**Strojenie** (`tools/viterbi_strojenie.py`, przebiegi raz -> siatka na
procesorze; `out/viterbi_strojenie.txt`): WAGA_EMISJI 0,15/0,3/0,6 x
KARA_DLUGOSCI 2/4/8 — od 1313 do 1321/1541, płasko; obecne (0,3; 4)
w czołówce. Wagi nie są wąskim gardłem — zostają.

Ręka liczona łagodnie (słowo raz, powtórzeń wiele). `tools/odczyt.py`:
plik -> tekst całą nową drogą (ton kluczowany, sieć zboczy, cepstrum +
grzebień, Viterbi).

### Cepstrum przebiegu kluczowania — drugi, niezależny pomiar jednostki (19.10)

**Pomysł operatora** (prędkościomierz mikrofalowy, 2008): cepstrum (widmo
z logarytmu widma) pokazuje rytm powtarzających się odstępów — „prążek na
jeden i na trzy". Liczone na P(klucz) z sieci zboczy_3, okna 8 s co 4 s
(okno Hanninga, FFT x4, log mocy, odwrotna FFT), wykres
`out/cepstrum_obwiedni.png`.
**Zmierzone:** ostre UJEMNE szpilki dokładnie przy 1 u, 3 u i 7 u (prostokąt
długości T ma zera widma co 1/T -> okresowe dołki w log widma -> ujemny
szczyt cepstrum przy T), słaby dodatni przy 4 u — na kluczowniku, ręce
i mikrofonie (mic1: 80/240 ms). Autokorelacja daje to samo słabiej.
Najgłębszy punkt sam: mediana dobra w 4 z 5 nagrań, okna często 2u/3u.
**Suma cepstrum przy u + 3u + 0,5·7u** (proporcje Morse'a), siatka 1 ms:

| nagranie | grzebień u | cepstrum u | okna zgodne ±5% |
|---|---|---|---|
| kluczownik qso1 / qso2 | 70 / 70 ms | 70 / 70 ms | 4/4, 24/24 |
| ręka SP2KKB / CQ (różne odstępy) | 70 / 70 ms | 70 / 70 ms | 34/34, 27/28 |
| mic1 (mikrofon, pogłos) | 80 ms | 80 ms | 63/63 |

Zastosowania (do zrobienia): fuzja z grzebieniem (zgodne -> pewność,
niezgodne -> okno podejrzane; zamiast części bramki S/N), punkt startowy
grzebienia, cepstrum AUDIO do echa/wielodrogowości (pogłos mic, ogon DX).

### Pętla tonu: „ton kluczowany" — zestaw z prawdą i nowa metoda (18/19.10)

**Zestaw** (`tools/test_tonu.py`, decyzja operatora: zamiast sumatora
rezystorowego — dodawanie nagrań programowo): stacja = nagranie kluczownika
IC-7300MK2 przesunięte na ton w środku filtra (±30 Hz, tak dostraja
operator), szum naturalny (bank + szum własny odbiornika; pas -6 dB zmierzony;
stacja w pasie), 0-5 s szumu przed nadaniem, obok: nic / druga stacja /
stała nośna 60-200 Hz dalej, -10 / 0 / +6 dB. 150 przypadków; plik banku
z wąskim prążkiem (7025 kHz FIL 230 Hz: 18,5 dB przy 770 Hz) wykluczony.
Miara: udział czasu nadania z pętlą w ±10 Hz od tonu stacji.

**Metoda** (`tune.track_tone_kluczowany`): w oknie 6 s dla każdej
częstotliwości kontrast kluczowania (90. - 10. percentyl mocy) — stacja CW
kluczowana, szum skacze, nośna/przydźwięk stałe. Kontrast >= 10 dB tylko
ODSIEWA; spośród kluczowanych (nie słabszych niż 10 dB od najgłośniejszego)
wygrywa bliższy środka filtra; bez przeskoku, gdy poprzedni wciąż kandyduje.
Po drodze (każde zmierzone na zestawie):

| wersja | na tonie | bez obok | stacja obok | nośna obok |
|---|---|---|---|---|
| obecna `track_tone` | 31,7% | 65,7% | 12,6% | 6,6% |
| kontrast wybiera | 48,8% | 59,2% | 42,7% | 41,4% |
| kontrast odsiewa, poziom wybiera | 62,5% | 99,7% | 33,0% | 44,0% |
| odniesienie mocy jedno, nie mediana bloku | 79,5% | 100% | 33,1% | 100% |
| bliższy środka filtra wygrywa | 78,4% | 100% | 31,8% | 97,8% |
| środek filtra z cichego percentyla (20.) | 83,9% | 98,4% | 51,7% | 97,8% |
| **środek z 5. percentyla** | **90,3%** | **98,5%** | **72,5%** | **97,8%** |

Kluczowe błędy po drodze: (1) kliknięcia twardych zboczy podsłuchu są
„kluczowane" na całym paśmie — kontrast nie może wybierać, tylko odsiewać;
(2) mediana pasma w bloku skacze 36 dB przy kluczowaniu — stała nośna
względem niej wyglądała na kluczowaną (kontrast 30 dB); (3) środek filtra
ze średniego widma = najsilniejsza stacja; z 20. percentyla przy szybkim
kluczowaniu nadal obca stacja (blok 200 ms prawie zawsze łapie element).
Docelowo przy pracy z radiem środek = ton podsłuchu (CW pitch) z CI-V.
**Na prawdziwych nagraniach:** kluczownik i ręka — ten sam ton co obecna
(760 Hz), EEEE 19:09: obecna 794 Hz (źle), nowa 760; różne tony na DP75HSC,
LA3WAA, LA4CIR, Nagrywanie (6), (7), radio1 — rozstrzyga odczyt (tester
z obiema pętlami). **Tester na prawdziwych nagraniach:** słowa sieci
zboczy identyczne w KAŻDYM nagraniu (pasmo + mikrofon 53/62, ręka 14/14),
więcej okien przez bramkę (mic1 62 -> 64, mic2 43 -> 45, CQ ręka 24 -> 26,
EEEE 3 -> 11). **Od 19.10 `tune.track_tone` = ton kluczowany**; pętla fazowa
usunięta (opis w nagłówku tune.py i tutaj). diag 120/120. Na nieprzyciętych
oryginałach kluczownika (3-4 s szumu przed nadaniem, 6 m: wcześniej 0 okien)
poza tonem 0-1% czasu -> **obejście `nagraj_kluczownik.przytnij` usunięte**
(nagrania już przycięte zostają, pole „przycięte" w ich opisach).

### Drugi etap — sieć na wyjściu sieci zboczy, pierwszy trening (18/19.10)

`dsp/etap2.py`, `tools/etap2_trening.py`. Wejście: P(klucz) z sieci zboczy_3
przeskalowane do 4 próbek na jednostkę (u z grzebienia; w treningu prawdziwe
u x (1 ± 10%)), okno 64 u; wyjście co 1 u: klasa znaku (45) albo przerwa.
Zbiór: klipy generatora sieci zboczy przepuszczone przez PRAWDZIWĄ sieć zboczy
(2 okna na klip), 400 tys., ~23 min na 200 tys.; 20 epok po ~71 s;
dokładność kroków: walidacja 89,2% (na 20 tys. próbek: 87% — zbiór x20 prawie
nic). Ocena: wszystkie nagrania z treścią (358 słów), te same nuty co tabela:

| odczyt | słowa |
|---|---|
| tabela (grzebień) | 348/358 |
| drugi etap, sklejanie „każda zmiana klasy = znak" | 347/358 |
| **drugi etap, sklejanie odcinkami** | **350/358** |

Sklejanie: odcinek kroków niezerowych = jeden znak (klasa większościowa),
przerwa krótsza niż 2 kroki go nie dzieli. Naprawiło qso5 („579" -> „5709":
9 = ----. dostawało na początku kroki „0"). Lepiej od tabeli: OK1FPS, mic2,
qso4; gorzej: mic1 (31 vs 32: „KK", „GG", „7" na początku — rozcięcia
przerwą >= 2 kroków; pogłos mikrofonu?). Różnica 350 vs 348 mieści się
w rozrzucie — na razie REMIS. Ograniczenie: dokładność kroków 89% to głównie
granice znaków (który krok to jeszcze znak), nie rozpoznanie.

### Drugi etap — główna sieć znaków na regeneracie: gorzej (18.10, wieczór)

15 nagrań kluczownika (20 m, 6 m, bez anteny; 282 słowa), słowa w całości:

| droga | czesci_norm (37 znaków) | czesci_znaki (45 znaków) |
|---|---|---|
| główna sieć na SUROWYM nagraniu (normalizacja tempa przy odczycie) | 238 | **256** |
| główna sieć na regeneracie wzorcowym z nut sieci zboczy (+ szum 25 dB) | 140 | 161 |
| **sieć zboczy + grzebień + tabela** | — | **281** |

Nowa sieć znaków na nagraniach lepsza od czesci_norm (256 vs 238), choć na
syntetyku gorsza (CER 14,2 vs 5,3%). Regenerat jako wejście głównej sieci
— spadek o ~40% (jak 17.10: 4/13): regenerat (czysty sinus, idealne
narastanie, przerwy 3/7 u) jest poza tym, co główna sieć widziała w treningu.
**Wniosek:** drugi etap nie przez regenerat i główną sieć, tylko sieć
uczona na WYJŚCIU sieci zboczy (przebieg P(klucz), tempo znormalizowane),
z błędami takimi, jakie sieć zboczy naprawdę robi. Do tego czasu najlepszy
odczyt: sieć zboczy + grzebień + tabela. Skrypt: scratch `drugi_etap.py`.

### Lepsze próbki testowe: kluczownik IC-7300MK2 + naturalny szum pasma (18.10)

**Dlaczego.** 26 słów i rozrzut ±2 to za mało, żeby rozróżniać warianty
(histereza: różnice widać tylko w tekście). Operator: tekst znany co do znaku,
nadany automatem, potem z ręki z różnymi przerwami, „bez wychodzenia w eter".
**Radio** (źródła w rozmowie 18.10): podsłuch CW na karcie USB — SET >
Connectors > USB AF/IF Output > AF Beep/Speech… Output = ON (RemoteTx,
IC-7300MK2; domyślnie OFF i podsłuchu na USB nie ma — zgodne z obserwacją
operatora). Tekst do kluczownika przez CI-V 0x17 (Hamlib `icom_send_morse`:
do 30 znaków w ramce, FA = bufor pełny, 0x17 0xFF = stop); break-in odczyt
0x16 0x47 (00 wył., 01 pół, 02 pełny). Przy BK-IN OFF kluczownik gra tylko
podsłuch (instrukcja IC-7300).
**Zrobione:** `probki/teksty/qso*.txt` (5 tekstów, wszystkie 44 znaki);
`tools/radio/kluczownik.ps1` (URUCHAMIA OPERATOR; odmawia przy break-in
innym niż 00, trybie innym niż CW, braku odpowiedzi; `-Sucho` = same
bezpieczniki; parsowanie odpowiedzi sprawdzone na podstawionym porcie);
`tools/zaszum.py` (czysty sygnał + szum z `probki/szum` przy zadanym S/N,
ton na środku pasa -6 dB szumu; `--syntetyk WPM` = sygnał kluczownika
z tekstu, dopóki nie ma nagrań). Pierwszy zestaw: 5 tekstów x S/N 20/10/6/3/0
dB, szum 7025 kHz FIL 500 Hz; S/N zmierzone = zadane ±0,5 dB (przy 0 dB
+1,1...+1,4 — miara zawyża przy słabym sygnale).

**Pierwsze nagrania z kluczownika (18.10, 17 WPM, podsłuch USB, 14,040 MHz
CW-R).** Po drodze:
- `mic2wav` ucinał nagranie (27 s -> 10,7 s): pętla kończyła się po czasie
  zegarowym, a bloki czekały w kolejce — przeliczanie co blok nie nadążało
  przy generowaniu zbioru na wszystkich rdzeniach. Teraz kolejka dopisywana
  po zamknięciu strumienia; `latency="high"` (były dziury 1-13 ms w znakach).
- Początek ucięty: karta oddaje dźwięk ~2-3 s po otwarciu strumienia —
  kluczownik rusza 3 s po „NAGRYWANIE TRWA".
- „VVV =" w jednym nagraniu nadawał operator RĘCZNIE — podsłuch klucza
  ręcznego też idzie na USB (nagrania z ręki tą samą drogą). Moja hipoteza
  o stacji na paśmie była błędna.
- Podsłuch IC-7300MK2 nie jest idealny: zbocza ~1 ms (kliknięcia do 3 kHz),
  amplituda siada w elemencie (0,55 -> 0,4) i różni się między elementami
  (hipoteza: ARW), szum pasma 20 m w filtrze CW w przerwach.
**Wynik** (`tester_zbocza` na `probki/kluczownik`, 94 słowa): próg klasyczny
+ grzebień 66/94, **sieć zboczy_3 + grzebień 84/94**; pewność 0,95-1,00;
grzebień: 16,9 WPM przy 17 zadanych.

**Pętla tonu na nagraniu zaczynającym się od szumu — OTWARTE.** Zestaw
zaszumiony (sekunda szumu banku przed nadaniem): `tune.track_tone`
zaczepiała się w pierwszym bloku na szpilce szumu (556 Hz; szpilki w bloku
200 ms wystają 15-17 dB ponad medianę, próg zaczepu 8 dB) i trzymała szum
do końca — stacji 40 dB silniejszej przy 756 Hz nie przejęła (strefa
zaczepu ±12 Hz). Do tego cyfrowa cisza (same zera) dawała zaczep na
dowolnym prążku — **naprawione** (blok zer = brak sygnału; prawdziwe
nagrania: tor tonu bit w bit bez zmian). Sprawdzone i odrzucone:
(1) próg zaczepu 15 dB — szpilki szumu go przekraczają; (2) zaczep po 0,3 s
w tym samym miejscu — mic3: wygrał stały przydźwięk 539 Hz zamiast stacji
750 Hz; (3) pierwszy zaczep z całego nagrania (80. percentyl widma) —
naprawia zestaw, ale zmienia ton na 4 z 16 nagrań z kilkoma sygnałami
(DP75HSC, OK1FPS, Nagrywanie 6 i 9), bez miary, który wybór jest dobry.
Na razie `zaszum` zaczyna nadanie od pierwszej próbki.
Ten sam problem na PRAWDZIWYM nagraniu: kluczownik na 6 m (50,009 MHz, CW,
FIL3) — pusty odbiornik z ARW daje głośny szum (szczyt ~0,25 przy sygnale
0,6, za to równy: szczyty nagrań 0,80-0,86, na 20 m 0,64-0,98); rejestrator
nagrywa ~3-4 s szumu przed kluczownikiem; pętla zaczepiła się na szumie
(672 Hz, potem wędrówka 645-677 Hz) — qso1: 0 okien, qso2: 19 z 26.
Sprawdzone i odrzucone jeszcze dwa: (4) zaczep tylko na prążku wąskim
(ponad sąsiedztwo 40-150 Hz) — bez zmian, bo to nie kliknięcie, a szum;
(5) puszczanie zaczepu, gdy trafienia z ostatniej sekundy rozjeżdżają się
> 5 Hz — naprawia 6 m i syntetyk, ale zmienia ton na 9 prawdziwych
nagraniach stacji (dryf, chirp, zanik też „wędrują"). Do zrobienia porządnie:
zestaw z tonem znanym co do herca (np. nagrania kluczownika ze znanym tonem
podsłuchu + nagrania z pasma z opisem) i dopiero na nim zmiana pętli.
**Obejście w testach:** `nagraj_kluczownik.przytnij` — nagranie zaczyna się
0,1 s przed pierwszym znakiem (0,3 s to wciąż za dużo: blok 200 ms samego
szumu wystarczył do zaczepu); oryginał `surowe/` pełny, przycięcie w opisie.
**Po przycięciu** (`out/zbocza/tester_kluczownik.txt`, 20 m + 6 m, 188 słów):
próg klasyczny + grzebień 149, **sieć zboczy + grzebień 186, z histerezą
187**. Na 20 m skok 84 -> 93/94 tylko przez właściwy zaczep tonu — słabość
pętli kosztowała też na 20 m (tam ~2 s szumu przed kluczownikiem).
**Bez anteny** (6 m, antena odłączona, szum własny odbiornika z ARW; szczyt
0,51 we wszystkich pięciu): sieć zboczy + grzebień **94/94**, próg klasyczny
+ grzebień **2/94** (pewność grzebienia 0,94, a tekst śmieciowy — próg Otsu
na równym szumie odbiornika; nie badane). Razem 282 słowa: sieć 280-281,
klasyczna 151.

**Zestaw zaszumiony — wynik** (`out/zbocza/tester_zaszumione.txt`; sygnał
kluczownika z tekstu 18 WPM + szum banku 7025 kHz FIL 500 Hz; 94 słowa na
poziom; sieć zboczy_3 + grzebień, z histerezą):

| S/N zadane (zmierzone) | +20 | +10 | +6 | +3 (3,3-3,6) | 0 (1,0-1,4) |
|---|---|---|---|---|---|
| słowa | 94/94 | 94/94 | 94/94 | 56/94 | 0/94 |

Przy 3 i 0 dB odcina BRAMKA (okno czytane, gdy S/N >= 3 dB): przy +3 dB
część okien odpada (qso1: 3 z 5), przy 0 dB wszystkie. Odczytu okien, które
przeszły, nie psuje szum — ograniczeniem jest próg bramki, nie sieć.
Próg klasyczny + grzebień: 334/470 (sieć 338/470).

### Grzebień — odzyskanie taktu, nuty, regenerator, tester (17.10)

**Pomysł operatora.** Jak odzyskiwanie zegara: wewnątrz znaku krawędzie na
siatce jednostki, przerwy między znakami sprowadzone do 3 u, „wirtualny
przebieg prostokątny" przyłożony jak grzebień do gwintu. Wynik = „nuty",
z których: regenerator (czysty sygnał, „idealny filtr CW"), tester sieci
(sieć na regeneracie vs tabela Morse'a z tych samych nut), odczyt
klasyczny; docelowo fuzja dróg z wagami jak w metrologii.

**Zrobione.** `dsp/grzebien.py` (dopasowanie u i wagi b do położeń
krawędzi, odporna funkcja błędu, pewność), `tools/tester_grzebien.py`.

**Syntetyk:** tempo mediana < 3% (stałe +1,5-2,5% przy dobrym S/N — do
wyjaśnienia); odczyt klasyczny z nut CER 0% od 10 dB, mediana 0% przy
3-5 dB, 37% przy 0 dB; pewność 0,93-0,97 / ~0,85 przy 0 dB.

**Nagrania** (model czesci_tempo): sieć surowy 19/22, tabela 14/16, sieć
na regeneracie 4/13. Regenerat musi mieć szum jak w treningu (pierwsza
wersja bez szumu — tło ~-40 dB poza rozkładem). W SN0FMT_c tabela i
regenerat dają ciągi „DDDD" — **operator odsłuchał: to naprawdę D (ktoś
stroił nadajnik)**. Grzebień miał rację, sieć na surowym czytała tam
przypadkowe znaki: podział winy działa (tu: SYGNAŁ). Pewność grzebienia
odróżnia nagrania: SN0FMT 0,92-0,98, zawody/mic/F5OHS 0,72-0,79.

### Noc normalizacji tempa (16/17.10) — syntetyk skok, nagrania nie

`runs/fcn_4000000_czesci_norm` (4 mln, 12 epok, fcn, generator z normalizacją):

| | czesci_tempo | **czesci_norm** |
|---|---|---|
| walidacja | 92,6% | **96,9%** |
| CER | 13,9% | **5,3%** |
| okno w całości | 76,6% | **91,2%** |
| SKRÓTY czysta / pełny | 90,5 / 90,2 | **98,7 / 96,0** |
| trafność całe 10-16 / 16-25 / 25-40 WPM | 94,0 / 96,2 / 94,4 (*) | **97,6 / 96,4 / 94,4** |
| nagrania (w całości / w kolejności) | 19 / 22 (*) | 14 / 22 |

(*) czesci_tempo odczytane z normalizacją tempa przy odczycie (bez niej
12 / 21). Koperta czesci_norm: 10-35 WPM.

**Nagrania gorzej w całości** — głównie SN0FMT 3565 (4/4 → 1/4, w kolejności
4/4 oba): „SN0FMT" czytane „SN9FM", „SN8T". **Test czułości na tempo**
(obraz liczony z tempem zmierzonym × 0,75…1,3): nowy model wąsko dostrojony
— przy ×0,75 i ×1,3 milknie (0/0), stary czyta dalej; nowy ma maksimum
często OBOK tempa zmierzonego (SN0FMT ×0,85: 3/4, ×1,0: 1/4).

**Hipoteza (do sprawdzenia):** niedopasowanie RYTMU prawdziwych nagrań do
treningu — (1) błąd pomiaru tempa większy niż zapas TEMPO_BLAD ±15%,
(2) WAGA kluczowania, której generator nie ma: zmierzone w nagraniach
pogrubienie znaków +0,1…+0,5 u (pogłos, ARW, ustawienie keyera). Stary model
widział wiele długości bezwzględnych i był na to przypadkiem odporny.

### Trening w tempie znormalizowanym — przebudowa generatora (16/17.10)

**Decyzja operatora.** „Trenowanie do prędkości znormalizowanej plus minus
margines na błąd normalizacji — bardzo wolne i bardzo szybkie tempo w oknie
albo się nie mieści, albo nabiera za dużo; zamiast uczyć różnych temp, uczyć
małego zakresu, ale różnych wykwintnych zniekształceń."

**Jak.** Stacja (i QRM) nadaje w PRAWDZIWYM tempie z `TEMPO_ZAKRES =
(10, 40)` — zjawiska fizyczne (narastanie klucza, ARW, zanik) mają stały
czas w sekundach. Obraz dostaje tempo „zmierzone" = prawdziwe × (1 ±
`TEMPO_BLAD = 0,15`) i jest liczony w tempie wzorcowym (`C.WPM` = 22):
widmo co 5 ms, ramka = tyle czasu, ile przy 22 WPM trwa 20 ms. Długość
klipu dobrana tak, żeby okno zajmowało ten sam ułamek klipu
(`CLIP_SAMPLES · 22 / tempo`). Jedna droga klip → obraz → etykiety ramek:
`dsp/klip.py` (kopia w `train_rtx.py`, TEST 12 bit w bit: 12 ziaren,
różnica 0, 45 stałych). Na nią przepięte: generator, koperta, skróty,
trafność, X-Ray ocena; odczyt nagrań (`wav2net`) przez `tempo.tor_tempa`.
`TEMPO_NORM = False` = droga sprzed 16.10.

**Po drodze.**
- Plik banku 10 s krótszy niż klip przy 8,5 WPM (~10,4 s) — przedłużanie
  odbiciem w czasie, bez dodatkowych losowań.
- **Generowanie 5,5× szybsze:** 11 procesów odpalało każdy wątki BLAS na
  wszystkie rdzenie. Jeden wątek na proces przy `generate` (przed importem
  numpy): 20 000 próbek 355 s → 65 s; część 200 tys. ~11 min (było ~25 —
  stare noce też to miały).
- Strażnik `_sprawdz_tempo`: trening na zbiorze niepasującym do
  `TEMPO_NORM` (brak/obecność `wpm_norm`) kończy się błędem — inaczej trening
  i odczyt liczyłyby obraz inaczej i nic by tego nie zgłosiło. Najpierw
  pominął drogę „jeden plik" (wracała przed sprawdzeniem) — poprawione;
  potem wywrócił TEST 15 (części testowe bez kolumny) — dostały kolumnę.
- TEST 24: ten sam znak zajmuje tyle samo ramek przy 10, 22 i 40 WPM;
  tempo, błąd i długość klipu zgodne z configiem. diag 119/119.

**Stary model (czesci_tempo, bez normalizacji w treningu) na nowej drodze:**
koperta 10-35 WPM 100% (wcześniej 10 i 35 WPM ~50%); trafność 10-16 WPM:
ucięte znaki 6% kroków (było 42%), całe 94%; nagrania 19/26 / 22/26.
Arkusz obrazów: `out/xray_tempo_norm.png` (10-39 WPM, znaki w oknie jak
~22 WPM). Przedziały tempa w `tools/trafnosc` od teraz 10-16 / 16-25 /
25-40 (prawdziwe tempo) — tabele sprzed 16.10 niewprost porównywalne.

**Noc do uruchomienia:** `noc.bat 200000 12 256 czesci_norm 40 3000 20 0
auto fcn` — porównać z czesci_tempo (12/21, 12/19; z normalizacją przy
odczycie 19/22) i maską.

### Normalizacja tempa przy odczycie — BEZ trenowania (16.10, wieczór)

**Uwaga operatora.** Telegrafista też nie wie, czy pierwszy element to
kropka, czy kreska — rozstrzyga przerwa za nim i kolejne znaki; dekodery
na rynku „najpierw pokazują bzdury, potem przepisują bufor", kursy dają
VVV =, żeby słuchacz złapał tempo. Adaptacja do tempa jest normalna.

**Zrobione.** `dsp/tempo.tor_tempa` (pomiar w buforze 8 s co 2 s, w obie
strony nagrania, mediana z 5) i `obraz_w_tempie_wzorcowym`: widmo co 5 ms,
moc uśredniana w przedziale, który przy 22 WPM trwałby 20 ms — każda stacja
wygląda w oknie jak 22 WPM. Wejście sieci bez zmian (128×32).

**Nagrania, modele bez zmian** (w całości / w kolejności, z 26):

| | (a) obraz jak dotąd | (b) nowa droga, 22 na sztywno | (c) tempo zmierzone |
|---|---|---|---|
| czesci_tempo (bez maski) | 12 / 21 | 12 / 21 | **19 / 22** |
| czesci_tempo_maska | 17 / 21 | 16 / 23 | 14 / **25** |

(b) to kontrola: samo uśrednianie ramek nie zmienia sumy. Zysk (c) bez
maski rozłożony na 6 nagrań (LA3WAA, OK1FPS, SN0FMT ×3, mic2) — więcej niż
rozrzut dwóch identycznych treningów (do 2 słów na nagraniu). Z maską
normalizacja daje rekord w kolejności, ale mniej w całości — dwie poprawki
nie sumują się. Zmierzone tempa: SN0FMT 15-20, mic 19-20, stacje zawodowe
28-37 WPM.

**Dalej:** trening na obrazach znormalizowanych (generator zna prawdziwe
tempo; resztkowy rozrzut ±15-20% na błąd pomiaru), odczyt nagrań przez
`tor_tempa`; potem tryb na żywo z przepisaniem bufora.

### Maska uciętych znaków — pierwszy trening (16.10)

`runs/fcn_4000000_czesci_tempo_maska`: zbiór, ustawienia i ziarno 42 jak
`czesci_tempo`, plus `--maska-uciete`. Środkowy znak 96,69%; CER 20,61%
i SKRÓTY 80% — obie liczby liczą też znaki ucięte, których ten model z
założenia nie uczył się nazywać (SKRÓTY: czysta 79,4 / pełny 80,0 — OK).

**Nagrania: 17/26 w całości (najwięcej w projekcie), 21/26 w kolejności**
(bez maski: 12 i 12 / 21 i 19). Zysk na SN0FMT_c 1→3, SN0FMT_b 2→3, LA3WAA
0→1, mic2 1→2; strata: LA4CIR i DP75HSC w kolejności.

**Syntetyk** (`tools/trafnosc`, 800 klipów na przedział; „środek" =
kroki 24-39, dokładnie to, co bierze `kroki_nagrania`):

| tempo | całe: bez maski | całe: maska | środek: bez maski | środek: maska |
|---|---|---|---|---|
| 12-18 WPM | 94,0 / 94,4 | 93,1 | 95,9 / 96,1 | **94,2** |
| 18-25 WPM | 96,7 / 96,3 | 95,1 | 97,4 / 96,9 | 96,5 |
| 25-32 WPM | 95,4 / 95,2 | 95,3 | 95,8 / 95,4 | 95,6 |

Na uciętych model z maską trafia 2-6% (nie nazywa ich — tak miało być).
**Nierozstrzygnięte:** syntetyk mówi „nieznacznie gorzej" (−1,8 pkt przy
wolnym tempie, więcej niż różnica dwóch treningów bez maski), nagrania
„lepiej" (+5 słów; dwa identyczne treningi bez maski różniły się o 0 w
sumie, o 2 na nagraniu). Jeden trening z maską to za mało. Maska zostaje
opcją, nie domyślną. Rozstrzygnie: druga noc z maską i/lub więcej nagrań.

**Druga para — rozstrzygnięcie (16.10, 20:49).** `czesci_tempo_maska_s7`
(ziarno 7 jak powtórka bez maski): środkowy znak 96,65%, SKRÓTY OK.

| nagrania (w całości / w kolejności) | bez maski | z maską |
|---|---|---|
| ziarno 42 | 12 / 21 | 17 / 21 |
| ziarno 7 | 12 / 19 | 14 / 24 |
| średnio | 12 / 20 | **15,5 / 22,5** |

W OBU parach maska czyta w całości LA3WAA (0→1), SN0FMT_c (1→3), SN0FMT_b
(2→3) — powtarzalnie; bez maski żaden z dwóch treningów. Syntetyk też
powtarzalny: środek okna 12-18 WPM 94,2 i 94,2 z maską wobec 95,9 i 96,1
bez (−1,8 pkt); 18-25 WPM −0,6…−0,9; 25-32 bez różnicy. Oba efekty są
prawdziwe. Hipoteza: przy wolnym tempie długi znak ucięty krawędzią okna
sięga do środka okna, a model z maską go tam nie nazywa — to dotyczy
tylko wolnych stacji (nagrania z zapisaną treścią są głównie 15-25 WPM).

**Poprawka miary.** `tools/trafnosc` liczył „środek" jako kroki 16-47
(połowa okna); odczyt nagrań bierze 24-39. Poprawione — tabele z 16.10
przed 13:50 mają szerszy środek.

### Rozrzut miary nagrań — powtórka treningu (16.10)

`runs/fcn_4000000_czesci_tempo_s7`: TE SAME ustawienia i zbiór co
`czesci_tempo`, inne ziarno podziału (wagi startowe i tak losowe przy
każdym treningu). Środkowy znak 96,72% (96,61), CER 14,09% (13,91), SKRÓTY
OK (czysta 89,9 / pełny 89,5). Nagrania:

| | w całości | w kolejności |
|---|---|---|
| czesci_tempo | 12/26 | 21/26 |
| czesci_tempo_s7 (powtórka) | 12/26 | 19/26 |

Pod sumami słowa się przetasowały: SN0FMT_c w kolejności 3/4 → 1/4,
DP75HSC i OK1FPS w kolejności 1/1 → 0/1, mic2 1/3 → 2/3 w całości i 1/3 →
3/3 w kolejności. **Między dwoma identycznymi treningami pojedyncze
nagranie potrafi przeskoczyć o 2 słowa, a suma o 2.** Z jednej pary nie da
się podać rozrzutu, ale wniosek praktyczny: różnice nocy o 2-3 słowa na
26 to szum. Różnica czesci_nad (16/24) wobec czesci_tempo (12/21, 12/19)
— 4 słowa w całości — jest na granicy; nie rozstrzygnięta. Porównania
modeli opierać na `tools/trafnosc` (syntetyk, stałe klipy), a nagrania
traktować jako sprawdzian kierunku, dopóki nie przybędzie nagrań.

### Wolne tempo „słabe" — to głównie ucięte znaki (16.10)

**Objaw.** Na syntetyku przy pełnym realizmie 12-15 WPM 67%, 15-18 WPM 82%
trafnych kroków, a koperta (środkowy znak, sygnał idealny) — 100%.

**Test „po jednym" w dwóch przedziałach tempa** (czesci_tempo, S/N 15-30):
już CZYSTA stacja 79,4% przy 12-18 WPM wobec 99,7% przy 22-28; żadne
zjawisko kanału nie tłumaczy różnicy (wszystkie wiersze −14…−28 pkt).

**Przyczyna (zmierzone, 400 klipów):**

| | wszystkie kroki | znaki całe | ucięte krawędzią | środek okna | udział uciętych |
|---|---|---|---|---|---|
| czysto 12-18 WPM | 78,0 | **97,1** | 47,8 | 94,8 | **38,7%** |
| czysto 22-28 WPM | 99,8 | 99,9 | 90,6 | 99,9 | 1,2% |
| realizm 12-18 WPM | 72,3 | **94,0** | 45,1 | 91,4 | **44,3%** |
| realizm 22-28 WPM | 96,8 | 96,9 | 81,9 | 96,6 | 0,7% |

Przy wolnym tempie znaki są długie i prawie połowa kroków ze znakiem należy
do znaków uciętych krawędzią okna — na nich model zgaduje (~46%). Na znakach
całych wolne tempo 94-97%. „Słabość" to w dużej części miara licząca ucięte
znaki; prawdziwa różnica w środku okna (z niego składa się odczyt nagrań)
to 91-95 wobec 97-100%. Trening uczy jednak sieć zgadywania na prawie
połowie kroków ze znakiem przy wolnym tempie — to argument za maską.

**Co zrobione.** `train_rtx.py train --maska-uciete` (`_maska_uciete`):
kroki znaku dotykającego krawędzi okna mają w TRENINGU wagę 0; walidacja
i pomiary bez maski (porównywalne z nocami przed). Maska liczona z etykiet
kroków — bez nowego zbioru. Test jednostkowy i trening próbny obiema drogami
(z rotacją i bez) na CPU; diag 116/116.

### Zanik zasilania w trakcie generowania zbioru (14.10)

**Objaw.** Noc `czesci_nad` (start 18:14) przerwana zanikiem zasilania
w trakcie szóstej części (126 500 / 200 000 próbek, po 20:24).

**Stan po awarii (sprawdzone).** `git fsck` bez błędów; paszport nocy bez
różnicy od commita; części 00–04 całe (CRC archiwum OK, po 200 000 próbek,
ziarna 12345…16345); części 05 nie ma wcale — plik powstaje dopiero po
wygenerowaniu całości. Treningu jeszcze nie było.

**Wznowienie było już w kodzie.** `train_rtx.py generate --shards` pomija
części kompletne; `noc.sh` przy 5 z 20 częściach woła generowanie, które
dorabia brakujące 15.

**Co poprawione.** Zapis części szedł prosto pod docelową nazwę — awaria
w samym zapisie zostawiłaby ucięty plik. Teraz `<część>.npz.part`, fsync,
`os.replace` (`.part` nie pasuje do wzorca `*.npz`). Sprawdzone poza
repozytorium: 2 części, potem ucięta trzecia i śmieciowy `.part` —
wznowienie pominęło dwie, ucięta „NIEKOMPLETNA — generuje od nowa",
po zapisie bez resztek. diag 116/116.

---

## Sprawdzone i odrzucone

### Rekurencja (GRU) zamiast czystej sieci splotowej

Noc 9/10.09.2026, ten sam zbiór, te same 40 epok:

| | dokładność | czas | koperta tonu |
|---|---|---|---|
| `dpu` (splotowa) | 97,51% | 16 min | 650–850 Hz |
| `gru` (rekurencyjna) | 97,51% | 60 min | 650–750 Hz |

Identyczny wynik, czterokrotnie dłuższy trening, **węższa** koperta.

**ZAKRES TEGO WNIOSKU — dopisane 17.09.** Pomiar dotyczy głowicy
„jeden znak z okna" i **tylko jej**. W dekoderze sekwencyjnym (CTC)
rekurencja ma inne zadanie: modeluje ciąg, a nie pojedynczy znak, więc
z tego wyniku nie wolno wnioskować, że tam też nic nie da. Referencyjny
dekoder AG1LE używa dwóch warstw LSTM właśnie w tej roli.

Wniosek sprzętowy zostaje więc warunkowy: **przy obecnej architekturze
KV260 wystarcza**. Gdyby projekt poszedł w CTC z rekurencją, pytanie
o DPUCZDX8G wraca — choć CTC daje się zbudować także na samych splotach,
bez żadnej warstwy rekurencyjnej, więc i to nie jest przesądzone.

### Generowanie danych w locie

Odrzucone przed napisaniem kodu, na podstawie pomiaru: generowanie idzie
238 próbek/s na 11 procesach, a karta konsumuje 8000/s. Strumień
zagłodziłby GPU 34-krotnie — epoka trwałaby 13 minut zamiast 23 sekund.
Zamiast tego zbiór powstaje zawczasu w kilku częściach.

### Model AG1LE na TF1

Uruchomiony jako pierwszy punkt odniesienia tego projektu i **działał**.
Operator: „dekodowało 1:1, ale delikatny odjazd czegoś w bok, np. nośnej,
i po dekodowaniu". Odrzucony, bo był nieodporny na szum, zmianę tempa
i zmianę tonu. Buildy i materiały w `AG1LE/` na D888.

To „1:1 aż do odjazdu nośnej" jest ważniejsze niż samo odrzucenie —
opisuje tryb awarii, który **mamy do dziś**, tylko obudowany
zabezpieczeniem. Patrz niżej.

---

## Otwarte

### Dekoder sekwencyjny (CTC) — jest gotowy kod odniesienia

Wraca przy każdym problemie z powtórzeniami i przy gubieniu znaków, więc
warto mieć zebrane, co o nim wiadomo.

**Dlaczego to jest właściwa droga, a nie kolejne obejście.** CTC uczy
sieć etykietować CAŁY ciąg zamiast wybierać jeden znak z okna. Scalanie
powtórzeń jest jego wbudowaną własnością, nie dodatkiem — w TF1 widać to
wprost w parametrze `ctc_merge_repeated=True`. Czyli `CCQQQCCCC`, lutowe
`last_char` i wrześniowy próg 0,35 s to trzy objawy jednego braku.

**Kod odniesienia leży na D888:** `AG1LE/LSTM_morse-master.zip`,
plik `MorseDecoder.py`. Działający CTC na TF1:

```python
tf.compat.v1.nn.ctc_loss(labels=..., inputs=self.ctcIn3dTBC,
                         sequence_length=..., ctc_merge_repeated=True)
tf.nn.ctc_greedy_decoder(inputs=self.ctcIn3dTBC, sequence_length=...)
```

**Architektura (klasyczny CRNN, ten sam co w rozpoznawaniu pisma):**

```
5 warstw splotowych   jadra 5,5,3,3,3   kanaly 1->32->64->128->128->256
pooling               (2,2)(2,2)(1,2)(1,2)(1,2)
                      czas /4, czestotliwosc /32
squeeze osi czestotliwosci  ->  sekwencja w czasie
2 warstwy LSTM po 256 jednostek
CTC
```

Warto zauważyć, jak dobrany jest pooling: częstotliwość jest zgniatana
32-krotnie, a czas tylko 4-krotnie. Oś czasu musi zostać, bo to po niej
biegnie sekwencja — i to jest różnica wobec naszej obecnej sieci, która
spłaszcza obie osie do jednego wektora.

**Czego ten kod NIE rozwiązuje.** Model AG1LE był uruchomiony w tym
projekcie jako pierwszy punkt odniesienia i działał, ale był nieodporny
na szum, zmianę tempa i zmianę tonu — czyli dokładnie na to, czemu służy
nasz model kanału w `dsp/radio.py`. Do wzięcia jest struktura wyjścia,
nie cały pomysł.

### Brak notcha — ZAMKNIĘTE 19.10 przeciwsygnałem

Luka była taka: przy dwóch stacjach obok siebie operator sięga po notch,
układ nie miał czym. Zmierzone 19.10 („Przeciwsygnał: obca stacja odtworzona
i odjęta"): notch ±10 / ±20 / ±30 Hz 115 / 131 / 138 ze 145, przeciwsygnał
142; w drodze jest przeciwsygnał (`dsp/przeciwsygnal.py`). Przewidywanie
stąd („notch musi być węższy niż ~30 Hz, żeby nie zjadać wstęg") potwierdzone:
±30 Hz traci właśnie przy obcej 30 Hz obok.

### Model zapamiętuje zbiór

`val_loss` ma minimum w epoce 13 i potem rośnie, przy dokładności
treningowej bliskiej 100%. Pięciokrotne zwiększenie zbioru (200 tys. ->
1 mln) zmniejszyło błąd o połowę, więc dźwignia nie jest wyczerpana.

Przy 4 mln (06.10) to samo: minimum `val_loss` 0,0288 w epoce 15, na
koniec 0,0574. Najlepsza dokładność w epoce 32, ale epoki po 20 dały
niewiele. Wniosek: 20 epok zamiast 40, a zaoszczędzony czas na dane.

Przy 10 mln (08/09.10) zapamiętywanie prawie znikło: minimum `val_loss`
0,0211 w epoce 16, na koniec 0,0231 (+10%, przy 4 mln było +100%).
Najlepsza dokładność w epoce 19 z 20 — model jeszcze nie skończył się
uczyć, więc kilka epok więcej na tym samym zbiorze może coś dać.

### Więcej danych zwęża kopertę tonu

Nieoczekiwane i zmierzone: przy 650 Hz model na 200 tys. trafiał 40–82%,
model na 1 mln trafia 0–20%. Lepsze dopasowanie do rozkładu treningowego
(750 ± 80 Hz) oznacza ostrzejsze milczenie poza nim. To nie jest regres,
tylko wybrany kompromis selektywność–odporność — ale **zależność od
`dsp/tune.py` przez to wzrosła**.

**Przy 10 mln trend się odwrócił — ale tylko na brzegach** (siatka
koperty, `out/koperta_dpu_20261006_0004.txt` kontra `..._20261008_2220.txt`):

| | 4 mln | 10 mln |
|---|---|---|
| 650 Hz przy 25 / 27 / 30 WPM | 2 / 15 / 0% | 50 / 62 / 55% |
| 850 Hz przy 10 / 13 WPM | 18 / 50% | 48 / 70% |
| 650 i 850 Hz przy 15–20 WPM | 0–8% | 0–8% |
| 750 Hz przy 30 WPM | 100% | 90% |

`RANO.txt` pisze „ton 650–850 Hz", bo bierze skrajne komórki ≥ 50%.
To myli: w środku zakresu tempa (15–22 WPM) model nadal czyta wyłącznie
750 Hz. Zależność od `tune.py` się nie zmniejszyła.

### Sugerowany raport RST pod S-metrem (04.11)

**Wersja:** 0.9.5 (po wydaniu instalatora z 03.11 — jeszcze nie w exe)

**Skąd.** Operator 03.11: po S z kalibracji zostaje R i T. Skala RST (W2BSR,
QST 1934) jest tylko słowna; liczbowo zdefiniowany jest wyłącznie S (IARU R1).
Przełożenie R i T ustalone z operatorem: R — „procent dopasowania do idealnego
sygnału, uśredniony w długim czasie (20-30 znaków)”; T — z definicji wyłącznie
tętnienie zasilania, więc z modulacji amplitudy 50/100 Hz w elementach, progi
operatora: 5 % T9, 10 % T8, 15 % T7, ~20 % słyszalne tętnienie, 0-100 % brak
filtra; T1-T2 dla zasilania bez prostowania (nadajnik nie nadaje przez pół okresu).

**Pomiar.** Najpierw w odczycie całości (scratchpad `rst/ton_t.py`, `rst/rt.py`,
17 nagrań z probki/ i sesja ze śpiewem operatora 03.11): chirpu w nagraniach
z pasma brak (< 2 Hz); wahania częstotliwości 100 Hz u wielu różnych stacji ponad
tłem — raczej linia 110 kV u operatora niż nadajniki (hipoteza); śpiew: wahania
częstotliwości 35 Hz w kresce (CW 0,15-6 Hz). Średnia obwiedni „od naciśnięcia
klucza” miała odróżnić siadający zasilacz od QSB, ale amplituda opada w kresce
o 10-20 % u prawie każdej stacji — najpewniej ARW odbiornika (hipoteza, do
sprawdzenia nagraniem z AGC OFF), więc wolne zmiany są z T usunięte (odjęta
prosta z obwiedni elementu). Test syntetyczny `dsp/raport.py` (40 kresek):
tętnienie 3/8/12/20/35/50/80/100 % zmierzone jako 2,9/8,1/12,1/19,9/34,9/49,9/79,5/99,5 %
— po dwóch poprawkach: okno Hanna (bez niego 100 Hz przeciekało do częstotliwości
tła: 6 % „tła” przy 100 % tętnienia) i korekta |H|² filtra 130 Hz (bez niej 100 Hz
zaniżone o ~11 %). Zasilanie bez prostowania: 148 % → T1. Tło (ta sama miara na
65/80/120 Hz) odejmowane; przy SNR 12 dB w 250 Hz tło 10 %, 10 % tętnienia
zmierzone jako 8,9 %; powyżej 15 % tła T = „?”.

Na żywo (dekoder kawałkami, nagrania z probki/): pierwsza wersja liczyła też
znaki z szumu w przerwach (E, T) — LA4CIR z dobrym odczytem kończył R1. Teraz do
raportu tylko znaki 8 dB ponad podłogą. Pewność na żywo: manipulator i
kluczownik 0,985, SN0FMT 0,96, OK1FPS 0,93-0,95, LA4CIR w czasie 0,965 (czysty
tekst) → 0,918 (z błędami) → 0,76-0,87 (sieczka), Nagrywanie (8) i śpiew 0,82.
Stąd progi: R5 ≥ 0,95, R4 ≥ 0,90, R3 ≥ 0,85, R2 ≥ 0,80. T na tych nagraniach:
T9 (manipulator, kluczownik, SN0FMT), T8 (OK1FPS, 7,8 % przy tle 10,7 %), „?” dla
słabych (tło 19-30 %). Ani jednego nagrania z prawdziwie złym tonem — T poza T9/T8
sprawdzone tylko syntetycznie.

**Co zrobione.** `dsp/raport.py` (`Raport`, `pomiar_elementu`, progi), w
`OdczytNaZywo._do_raportu` każdy zatwierdzony znak: pewność wzdłuż ścieżki
Viterbiego (bez blokady szumów — zerowałaby p w przerwach) i elementy z surowego
dźwięku przy tonie naszej. Okno: pod S-metrem „raport RST” — trzy cyfry, składnik
bez danych szarą kreską, obok pewność i tętnienie; w raporcie zgłoszenia
`stan_okna.raport_rst`. Pasek „ton nad szumem” 320 → 250 px, suwak 260 → 200 px,
żeby całość mieściła się w oknie 1000 px. Sprawdzone: okno z nagraniem SN0FMT
i udawanym S-metrem — „3 8 9, pewność 89 %, tętnienie 3 % (tło 3 %)”.

**Gdzie mieszka.** `dsp/raport.py`, `tools/na_zywo.py` (`_do_raportu`, `rysuj_raport`).


### Okno „nie odpowiada” po nocy: cały tekst w jednej linii (05.11)

**Wersja:** 0.9.5 (po instalatorze z 03.11 — jeszcze nie w exe)

**Objaw.** Noc 03/04.11: 0.9.5 z mikrofonem (bez radia) chodziło 7,6 h. Rano
wentylatory na pełnych obrotach, okno nie dawało się zamknąć krzyżykiem, potem
Windows: „Program DekoderCW.exe nie odpowiada”. Nagranie sesji ~480 MB (8 kHz,
16 bit, 7,6 h — zgodnie z wyliczeniem; „skakanie” rozmiaru to tylko odświeżanie
Eksploratora). W dzienniku po starcie sesji 23:49 nic — program zamknięty siłą,
bez „sesja zapisana”.

**Przyczyna.** Okno tekstu było jedną logiczną linią z zawijaniem słów; Tk przy
każdej zmianie przelicza zawijanie całej linii. Pomiar 05.11 (Tk, Consolas 18,
krok jak w oknie): 1000 znaków — 9 ms na krok, 5000 — 83 ms, 20 000 — 450 ms.
Szum z mikrofonu czytany jako E/T daje tysiące znaków na godzinę; kilka kroków
na sekundę — po godzinach okno nie nadąża, kroki czekają w kolejce, każdy
rysowany osobno. Pierwsza poprawka (koniec linii co 300 znaków zamrożonego
tekstu) nie działała: Tk przy `delete("otwarte", "end")`, gdy znacznik stoi na
początku ostatniej linii, kasuje też poprzedni koniec linii — wstawiony „\n”
znikał w następnym kroku (odtworzone w osobnym teście: 2959 znaków, 1 linia).

**Co pomogło.** Koniec linii co `LINIA_ZNAKOW` = 300 znaków zamrożonego tekstu,
kasowanie otwartej końcówki do `"end-1c"`, a wszystkie kroki zebrane w kolejce
rysowane raz (`pokaz`). Test w oknie (sesja ze śpiewem 03.11, 26 min, tempo 3×,
pomiar czasu operacji Tk co 30 s): wstawianie tekstu przed poprawką 0,03 → 5,7 s
na 30 s i rosło, po poprawce 0,03-0,06 s na 30 s bez wzrostu; linie po ~300
znaków. Wcześniejszy test tempem maks.: okno odpowiadało w 0-52 ms przez 9 min,
zamknięcie 0,13 s. Noc 04/05.11 z instalatora 0.9.5 (f12ce9b), mikrofon: 27 959 s
(7,8 h), 88 830 kroków; operator rano — okno normalne, zamknięte krzyżykiem bez
kłopotu; w dzienniku „sesja zapisana”, nagranie 447 MB zamknięte poprawnie. Krok
dekodera w każdej godzinie 0,114-0,124 s średnio, bez wzrostu.

**Gdzie mieszka.** `tools/na_zywo.py` (`okno`: `pokaz`, `odswiez`, `LINIA_ZNAKOW`).

### Halucynacje: pomiar wyjściowy na nagraniach bez telegrafii (05.11)

**Objaw.** Operator 05.11: na mikrofonie (mowa, hałas w pokoju) dekoder bez
przerwy wypisuje E, T, EE…; „sieć sama z siebie nie powinna rozpoznawać zboczy
tam, gdzie ich nie ma” — bramka za siecią to „cerowanie”, naprawić trzeba sieć.

**Przyczyna (z kodu).** Generator jako „brak tonu” zna tylko szum: puste radio
(`SILENCE_FRACTION` 0,15), tło z probki/szum, QRN. Mowy, muzyki, SSB, gwizdów,
pływającego tonu sieć w treningu nie widziała.

**Pomiar.** `tools/halucynacje.py`: bank negatywów `W:\nagrania_cw\negatywy\<rodzaj>\`
(poza gitem), na razie `pokoj_mikrofon` — noc 04/05.11, 466 kawałków po 1 min.
Model `runs/zbocza_5`, odczyt całości, co 5. kawałek (94 min):
**21,3 znaku/min** (mediana 18, p90 44, najgorsza minuta 91). Na żywo w tej samej
nocy (dziennik sesji, 0.9.5): 17 344 znaki w 466 min = **37,2 znaku/min**.
Druga strona porównania (stacje CW): test słów `tools/tester_viterbi`,
`out/viterbi_zb5_tf.txt` — 1491/1628. Nowa sieć ma obniżyć pierwszą liczbę bez
spadku drugiej.

**Gdzie mieszka.** `tools/halucynacje.py`, `out/halucynacje_bazowa.txt/.json`.

### Negatywy w treningu sieci zboczy: zboczy_6 (06.11, gałąź `elementy`)

**Objaw.** Pomiar z 05.11: zboczy_5 czyta mowę, muzykę i hałas jako E, T, I.

**Co zrobione.** `dsp/negatywy.py`: dźwięk bez telegrafii z etykietą „klucz
puszczony” — bank prawdziwy (minuty 0000-0299 nocy 04/05.11 z mikrofonu,
`W:\nagrania_cw\negatywy\trening_8k.npy`, spis w `TRENING.txt`), mowa
syntetyczna (impulsy krtaniowe przez formanty, sylaby 3-6/s), śpiew (nuty
z vibrato 4-7 Hz, 12-60 Hz), gwizdy (przestrajany ton), muzyka (akordy,
perkusja). Śpiew i gwizd zawsze z ruchem częstotliwości — stała nuta
włączana i wyłączana to w radiu kluczowany ton. Połowa negatywów przesunięta
tak, jak robi odczyt (najsilniejszy ton na 750 Hz). `ZAKRESY_ZBOCZY_6`: puste
klipy 35% (było 15%), negatyw w 75% pustych i 20% klipów ze stacją, poziom
-5...+35 dB względem szumu w paśmie 400-1200 Hz. Generator zboczy_5 bit w bit
bez zmian (40 klipów, md5). Klip 34 ms (zboczy_5: 20 ms).
Przebieg całości: `tools/bieg_zboczy.sh` (zbiór, trening, ocena, test słów,
halucynacje), log `out/zbocza/bieg_6.log`. 160 tys. klipów, 20 epok.

**Pomiar.** Halucynacje na minutach, których sieć nie widziała (pokój: 166 min
z 0300-0465; KiwiSDR w całości — rodzaj, którego w treningu nie było):

| negatywy | zboczy_5 | **zboczy_6** |
|---|---|---|
| pokój, mikrofon | 29,6 /min | **12,0** |
| radiofonia AM | 35,7 | **10,0** |
| SSB | 29,9 | **2,0** |

Test słów na zestawie z 06.11 (w `probki/reka` przybyło nagrań — 1659 słów):
zboczy_5 **1520**, zboczy_6 **1500** (-20: pasmo -2, kluczownik -3, syntetyk
+ szum -2, kluczownik + szum -8, QRM -5). `out/viterbi_zb5_teraz.txt`,
`out/viterbi_zb6.txt`.

**Wniosek.** Negatywy działają — także na rodzaju, którego w treningu nie było
(AM, SSB z KiwiSDR). Koszt 1,3% słów. Hipoteza: klipów ze stacją było mniej
(65% ze 160 tys. = 104 tys.; zboczy_5: 136 tys.). Sprawdzenie: bieg 6b,
te same dwie części + trzecia (240 tys., 156 tys. ze stacją).

**Bieg 6b (06.11, `out/zbocza/bieg_6b.log`).** Pierwsze podejście padło na
OOM (python 18,6 GB z 23 GB WSL): `wczytaj` sklejał części `np.concatenate`
(dwie kopie naraz), a `from_tensor_slices` brał trzecią. Teraz tablice
rezerwowane raz i wypełniane część po części, do `tf.data` idą same indeksy,
wsady z numpy (`tf.numpy_function`) — krok bez zmian (~0,33 s przy 64).
Wynik, 240 tys. klipów, 20 epok (najlepsza epoka 12, val_loss 0,0862;
zboczy_6: 0,0951):

| | zboczy_5 | zboczy_6 | **zboczy_6b** |
|---|---|---|---|
| test słów (1659) | 1520 | 1500 | **1509** |
| pokój, mikrofon | 29,6 /min | 12,0 | **17,7** |
| radiofonia AM | 35,7 | 10,0 | **12,6** |
| SSB | 29,9 | 2,0 | **2,6** |

Słowa wobec zboczy_6: kluczownik +1, syntetyk + szum -1, kluczownik + szum +6,
QRM +3. Więcej klipów ze stacją oddało 9 z 20 słów, ale halucynacje w pokoju
wzrosły o połowę, choć udział negatywów w zbiorze ten sam (35% pustych).
Hipoteza (niesprawdzona): rozrzut między biegami jest tego samego rzędu co
różnica — jeden bieg na wariant nie rozstrzyga. Żaden wariant nie jest
lepszy w obu liczbach naraz; zboczy_6 zostaje odniesieniem dla halucynacji,
6b dla słów. Dalej: klasyfikator elementów (kropka/kreska/przerwa/„nie CW”),
nie dalsze dokładanie danych do sieci zboczy.

**Gdzie mieszka.** `dsp/negatywy.py`, `ZAKRESY_ZBOCZY_6` w `dsp/zbocza.py`,
`radio.receive` (`zakresy["NEGATYW"]`), `tools/zbocza_trening.py --wersja 6`,
`tools/halucynacje.py` (pomija `TRENING.txt`), wagi `runs/zbocza_6` (poza gitem).

### Etap A klasyfikatora elementów: przegródka grzebienia -> dziura / ton / śmieć (06.11, gałąź `elementy`)

**Skąd.** Zboczy_6/6b: żaden wariant nie wygrywa w obu liczbach naraz —
dokładanie danych do sieci zboczy przestało pomagać. Pomysł operatora (rysunek
06.11): grzebień z zębami co u jedzie po sygnale, sieć ocenia, co leży między
zębami; dwa etapy — A: każda przegródka osobno („wzorce rozwalonych kropek
i dziur"), B: grupowanie (3 tony = kreska, długość dziur = rodzaj przerwy)
z kotwicą i zatrzaśnięciem zegara. Wejście: wodospad, nie obwiednia
(„kolor jako wysokość — przestrzennie traktować widmo"): sieć zboczy widzi
34 ms i daje jedną liczbę, sylaba mowy wygląda w niej jak klucz.

**Co zrobione.** `dsp/elementy.py`: wycinek 24 rzędy (ton +/- 300 Hz) x 12
kolumn (3 przegródki po K=4), okno FFT u/2 (10-40 ms) — kropka przy 12
i 32 WPM wygląda tak samo (podgląd). Poziom: dB nad medianą wodospadu klipu.
Etykieta środkowej przegródki: ton (klucz > połowy), śmieć (negatyw wystaje
3 dB ponad tło = szum + mediana negatywu — pierwsza wersja „ponad szum" dała
śmieć na całym nagraniu pokoju +5 dB, którego na wodospadzie nie widać),
inaczej dziura. Jednostka i ton siatki z błędem +/-10% i +/-15 Hz.
`tools/elementy_trening.py`, `tools/bieg_elementow.sh`. 60 tys. klipów
(zakresy zboczy_6) -> 9,6 mln wycinków, 4 min generowania; sieć Conv2D
128 tys. parametrów, 20 epok po 7 min. Walidacja na OSOBNYCH klipach (3000).
`radio.receive`: `NEGATYW["zwroc_audio"]` — zboczy_5/6 bit w bit (md5).

**Pomiar** (`out/elementy/bieg_1.log`). Walidacja 94,0% przegródek (bez
przegródek na granicy elementu 94,7%):

| prawda \ sieć | dziura | ton | śmieć |
|---|---|---|---|
| dziura | **96,7%** | 2,4% | 0,9% |
| ton | 7,5% | **91,7%** | 0,8% |
| śmieć | 32,9% | 4,0% | **63,2%** |

Ton: precyzja 94,4%, czułość 91,7%; czułość wg S/N: -3..3 dB 71,5%,
3..10 dB 89,3%, 10..20 dB 95,5%, > 20 dB 97,9%. Śmieć mylony z dziurą
nie szkodzi (oba „nie ton"). Klipy bez CW: sieć „ton" w 0,9% (sam szum,
QRM) do 5,0% (gwizd) przegródek.

Negatywy spoza treningu, przegródki „ton" na minutę (siatki 15/25/35 WPM, ton
750 Hz; przy 25 WPM minuta to ~1250 przegródek): pokój 12,3 /min (mediana 2,3),
AM 28,3 (mediana 15,0), SSB 11,9. To NIE są znaki — pojedyncza przegródka
„ton" bez sąsiadów na siatce ma odpaść w etapie B (kotwica wymaga 2-3
elementów na tych samych zębach). Porównanie z zboczy_6 (12,0 / 10,0 / 2,0
znaków/min) dopiero po etapie B. Najgorsze AM: 6070 kHz (31), minuty 08-09
— 194 i 138 /min; minuty 05-07 tego nagrania odsiew odrzucił jako CW
(prążek 334 Hz, skok 22-25 dB). Hipoteza: w 08-09 też jest kluczowany
sygnał, tuż pod progiem odsiewu — do odsłuchu.

**Dalej.** Etap B: oceny A jako emisje Viterbiego (kropka = 1 przegródka
„ton", kreska = 3, dziury 1/3/7), stan „nie CW", kotwica z potwierdzeniem;
potem te same dwie liczby co zawsze (test słów 1659, halucynacje znaków/min).

**Gdzie mieszka.** `dsp/elementy.py`, `tools/elementy_trening.py`,
`tools/bieg_elementow.sh`, wagi `runs/elementy_1` (poza gitem).

### Zbocza czy wnętrza: pierwsze porównanie w tych samych jednostkach (06.11, gałąź `elementy`)

**Po co.** Operator: obie drogi odtwarzają prostokąt keyera — da się je porównać
przed etapem B. `tools/porownaj_przegrodki.py`: sieć zboczy_6 (P co 5 ms)
kontra etap A elementy_1, te same klipy (zakresy zboczy_6, 150 na przedział
S/N), miara: elementy (odcinki P > 0,5) zgubione / fałszywe / zły typ, błąd
zbocza; negatywy spoza treningu: elementy na minutę.

**Cztery rzeczy wyszły po drodze.**
1. Generator nadaje z WAGĄ keyera do +/-0,5 u (kropka 1,33 u, przerwa 0,67 u)
   i przerwami między literami 3,0-7,8 u — nie wielokrotność u. Zbocza nie
   leżą na zębach sztywnej siatki.
2. Kotwica z największego prawdopodobieństwa NIE DZIAŁA na elementy_1: sieć
   ocenia przegródkę wypełnioną w 76% jako „ton 1,00", tak samo jak pełną
   (etykieta „klucz > połowy") — prawdopodobieństwa nie spadają przy
   przesunięciu grzebienia (rysunek operatora: 70 / 60 / 40%), faza wybrana
   o ćwierć u obok (czysty klip 40 dB: wypełnienie wybranych przegródek
   0,76 / 0,17). Kotwica wymaga uczenia STOPNIA WYPEŁNIENIA (ułamek jest
   w zbiorze, `ul`).
3. Bez fazy: P(ton) przegródki = stan klucza w jej środku, wycinek co u/4 —
   przebieg w środkach przegródek to odtworzony prostokąt (rozdzielczość u/4).
4. Negatywy trzeba przepuścić przez `odczyt.przygotuj` (najsilniejszy ton na
   750 Hz, wycięcie obcych, wzmocnienie). Na surowym dźwięku sieć zboczy
   dała w pokoju 0 elementów/min — a przez odczyt 12 znaków/min.

**Pomiar** (`out/elementy/porownanie_1.log`, `porownanie_1_negatywy.txt`).
Syntetyk, elementy zgubione / fałszywe, błąd zbocza:

| S/N | zbocza_6 | przegródki (środki) |
|---|---|---|
| -3..3 dB | 21,5% / 18,7%, 3,1 ms | 33,0% / 21,4%, 4,4 ms |
| 3..10 | 5,0% / 5,6%, 1,2 ms | 8,5% / 10,2%, 2,5 ms |
| 10..20 | 6,8% / 6,3%, 0,5 ms | 7,9% / 12,4%, 2,5 ms |
| 20..31 | 2,4% / 4,2%, 0,3 ms | 2,3% / 7,7%, 2,6 ms |
| 31..46 | 0,8% / 1,7%, 0,2 ms | 0,8% / 4,6%, 2,6 ms |

Negatywy spoza treningu (jak w odczycie), elementy na minutę, PRZED grupowaniem:

| | zbocza_6 | przegródki |
|---|---|---|
| pokój | 63,2 (mediana 50) | **28,6** (21,5) |
| radiofonia AM | 61,6 (41) | **44,7** (33) |
| SSB | **15,1** (9) | 18,5 (16) |

**Wniosek.** Na syntetyku sieć zboczy lepsza: dokładniejsze zbocza (5 ms
kontra u/4) i mniej fałszywych elementów — przegródki dokładają krótkie
„mrugnięcia" na krawędziach. Na negatywach z pokoju przegródki dają o połowę
mniej elementów, na AM o ćwierć, na SSB o ćwierć więcej. To jeszcze nie
znaki — grupowanie (B) i gramatyka odsieją część po obu stronach. Nic tu nie
rozstrzyga; najmocniejsza przesłanka za wnętrzami to pokój (te same rodzaje
dźwięku co w treningu negatywów obu sieci, minuty spoza treningu).

**Dalej.** Etap A uczony stopnia wypełnienia (warunek kotwicy), potem B.

### Etap A ze stopniem wypełnienia: elementy_2 (07.11, gałąź `elementy`)

**Objaw.** elementy_1 (etykieta „klucz > połowy przegródki") oceniała
przegródkę wypełnioną w 76% jako „ton 1,00" — kotwica nie miała po czym
znaleźć fazy (wpis wyżej).

**Co zrobione.** `tools/elementy_trening.py trenuj --miekkie`: cel
`[(1-w)(1-śmieć), w, (1-w)·śmieć]`, w = ułamek wypełnienia (`ul` w zbiorze);
ten sam zbiór i walidacja co elementy_1, 20 epok po ok. 7 min
(`out/elementy/bieg_2.log`, `runs/elementy_2/log.csv`).

**Pomiar.** Kalibracja — średnie P(ton) wg wypełnienia przegródki:

| wypełnienie | 0-0,05 | 0,2-0,4 | 0,4-0,6 | 0,6-0,8 | 0,95-1 |
|---|---|---|---|---|---|
| P(ton) | 0,04 | 0,30 | 0,47 | 0,65 | 0,91 |

Sieć mówi teraz „ile tonu", nie „czy ton". Twarda trafność spadła nieznacznie,
jak trzeba się było spodziewać (walidacja 94,0 -> 93,4%, ton precyzja 94,4 ->
93,1%, czułość 91,7 -> 90,8%).

Porównanie (`out/elementy/porownanie_2.txt`), elementy zgubione / fałszywe,
błąd zbocza — przegródki (środki) elementy_1 -> elementy_2, kotwica 1 -> 2:

| S/N | przegródki 1 | przegródki 2 | kotwica 1 | kotwica 2 |
|---|---|---|---|---|
| -3..3 | 33,0/21,4, 4,4 ms | 35,8/18,4, 5,1 ms | 41,8/12,9, 8,2 ms | 43,3/11,7, 6,9 ms |
| 3..10 | 8,5/10,2, 2,5 | 10,0/8,8, 2,3 | 16,8/6,3, 8,1 | 14,2/5,0, 5,4 |
| 10..20 | 7,9/12,4, 2,5 | 9,2/10,2, 1,3 | 19,4/7,6, 9,0 | 13,5/6,5, 5,2 |
| 20..31 | 2,3/7,7, 2,6 | 2,9/6,6, 1,0 | 12,0/4,7, 8,9 | 6,9/4,1, 4,9 |
| 31..46 | 0,8/4,6, 2,6 | 1,3/3,6, 1,0 | 14,6/3,8, 9,7 | 3,7/2,6, 5,1 |

(zbocza_6 bez zmian: 21,5/18,7 ... 0,8/1,7, 3,1 ... 0,2 ms.)

Negatywy (jak w odczycie), elementy/min: pokój 28,6 -> **21,3** (zbocza 63,0),
AM 44,7 -> **41,6** (61,6), SSB 18,5 -> 17,5 (15,0).

**Wniosek.**
- Stopień wypełnienia działa: zbocze z przegródek 2,6 -> 1,0 ms przy dobrym
  S/N (miękkie P interpoluje się między środkami), mniej fałszywych
  elementów, mniej halucynacji na wszystkich trzech negatywach. Cena: przy
  słabym sygnale ok. 1-3 pkt więcej zgubionych (graniczny element ma teraz
  P ~0,5 zamiast 1 — próg 0,5 na skalibrowanym P jest zbyt ostry; to robota
  dla etapu B, nie progu).
- Kotwica poprawiła się wyraźnie (przy 31-46 dB zgubione 14,6 -> 3,7%), ale
  nadal przegrywa z odczytem ze środków: sztywny grzebień daje zbocza
  w krokach u/4 (25 WPM: 12 ms, mediana błędu ~5 ms), a waga keyera do
  +/-0,5 u przesuwa każde zbocze względem zębów. Hipoteza: kotwica nie jest
  dobrą drogą do ZBOCZY — jest zegarem (tempo, „jest/nie ma CW") dla etapu B;
  zbocza bierze się ze środków przegródek.
- Zbocza_6 dalej lepsza na syntetyku, przegródki na pokoju (o 2/3 mniej) i AM.
  Rozstrzygnie etap B: znaki/min na negatywach i test słów.

**Gdzie mieszka.** `tools/elementy_trening.py` (`--miekkie`, kalibracja
w `ocen`), `runs/elementy_2/best.keras` (poza gitem), `tools/bieg_elementow_2.sh`.

### Zbocza + przegródki razem: kaskada i iloczyn (07.11, gałąź `elementy`)

**Po co.** Operator: „jak przy szukaniu egzoplanet — łączyć metody". Sieć
zboczy precyzyjna (zbocze 0,2 ms), ale na pokoju 63 elementy/min; przegródki
spokojniejsze (21/min), ale tępsze. `dsp/elementy.polacz_kaskada` (odcinek
zboczy zostaje, gdy średnie P(ton) przegródek na nim >= próg — zbocza
wyzwalają, wnętrze potwierdza) i `polacz_iloczyn` (suma log-szans, waga
przegródek). Wejście dla Viterbiego to dalej P co 5 ms — gramatyka bez zmian.
`tools/odczyt.przebieg_laczony`, `--elementy/--laczenie` w `tester_viterbi`
i `halucynacje`, `tools/bieg_laczenia.sh`.

**Pułapka po drodze.** Pierwszy pomiar: kaskada 1269 słów, iloczyn 1366. Spadek
w jednym poziomie zaszumionych — najczystszym (sn+20: 28 -> 2 słów). u dla
grzebienia przegródek brane z samego cepstrum, a cepstrum dało 195 ms zamiast
66 (długość kreski; ten sam błąd co 19.10, stąd w dekoderze wybór z dwóch
kandydatek). Teraz etap A dostaje u wybrane przez dekoder.

**Pomiar** (`out/elementy/przeglad_laczenia.txt`; sieci liczone raz,
warianty na tych samych P; zbocza_6 + elementy_2). Słowa z 1659, halucynacje
znaków/min pokój / AM / SSB:

| wariant | słowa | pokój | AM | SSB |
|---|---|---|---|---|
| zbocza_6 | 1498 | 11,9 | 9,8 | 1,9 |
| kaskada 0,15 | 1454 | 3,8 | 8,7 | 0,9 |
| kaskada 0,25 | 1438 | 2,7 | 8,5 | 0,5 |
| kaskada 0,5 | 1402 | 1,7 | 8,1 | 0,0 |
| iloczyn 0,3 | **1500** | 6,8 | 10,4 | 1,1 |
| iloczyn 0,5 | 1496 | **5,1** | **8,9** | 0,9 |
| iloczyn 1,0 | 1473 | 5,1 | 10,4 | 1,0 |

Syntetyk (`out/elementy/porownanie_laczenie.txt`, u znane): iloczyn 1,0
zgubione/fałszywe przy 20-31 dB 1,0/2,4% (zbocza 2,4/4,2%), przy 31-46 dB
0,3/1,2% (0,8/1,7%); zbocze tak samo dokładne jak w zboczach (0,2-0,5 ms).

**Wniosek.**
- Pierwszy raz od początku pomiaru halucynacji: połowa halucynacji w pokoju
  BEZ straty słów (iloczyn 0,5: 1496 kontra 1498) — i bez bramki.
- Kaskada tnie halucynacje najmocniej (pokój 7x), ale kosztuje 44-96 słów,
  prawie całość w `zaszumione_real` (434 -> 367..407): przegródki przy
  słabym sygnale mają czułość tonu 72% (elementy_2), a kaskada wetuje
  odcinek, gdy wnętrze „nie widzi". Iloczyn pozwala pewnym zboczom
  przegłosować niepewne wnętrze.
- AM (radiofonia) prawie się nie rusza w żadnym wariancie (8-10/min) — tam
  obie sieci widzą to samo (hipoteza: kluczowanie mową/muzyką wygląda jak
  ton w obu reprezentacjach; do odsłuchu, por. 6070 kHz 08-09).
- Dalej (pomysł operatora): uczyć wnętrze ZAKŁÓCEŃ wprost — klasa „śmieć"
  na fragmentach, które zbocza biorą za element (wydobyte z negatywów).

**Gdzie mieszka.** `dsp/elementy.py` (polacz_*), `tools/odczyt.py`
(przebieg_laczony), `tools/bieg_laczenia.sh`; aplikacja nadal na samych
zboczach — przełączenie po decyzji operatora.

### KV260: pierwsze uruchomienie (07.11)

**Co.** Płytka z Mousera (zwrot do ok. 20.11) — sprawdzenie, czy działa.
- Bez karty: FSBL/PMU 2023.2, U-Boot 2023.01 (05.2024) z QSPI, moduł
  SMK-K26-XCL2G, płyta SCK-KV-G rev 2, 4 GiB. Firmware świeży — Ubuntu 24.04
  wstaje bez aktualizacji QSPI.
- Karta „SC64G" 64 GB (stara, z Raspberry Pi). Najpierw kopia
  na `W:\Karta64GB` (1471 plików, SHA-256 zgodne). Obraz
  `iot-limerick-kria-classic-server-2404-classic-24.04-x07-20250423.img.xz`
  (xz -t OK, 4,4 GB po rozpakowaniu) zapisany `W:\KV-260\zapisz_karte.ps1`
  (+ `.py`: blokada woluminu, zapis strumieniem, odczyt i SHA-256): 9 MB/s,
  odczyt kontrolny zgodny.
- Sieć przewodowa 192.168.137.0/24 bez DHCP: płytka 192.168.137.26 przez
  `/etc/netplan/99-kv260.yaml` (99 — po `50-cloud-init.yaml`). SSH kluczem
  `~/.ssh/kv260` (PC). Wklejenie klucza przez konsolę szeregową NIE
  zadziałało (gubi znaki w długiej linii) — skopiowany przez `ssh ... cat >>`.
- Linux: jądro 6.8.0-1015-xilinx, 29-30 °C, moduł 5,05 V x 0,69 A = 3,5 W
  na jałowym (INA260 u14), karta rozszerzona do 58 GB. Dźwięk tylko „DP mon"
  (wyjście DisplayPort); HDMI na tej płycie idzie przez PL.

**Objaw.** Pierwszy start: w 1. sekundzie `usb usb1-port1: disabled by hub
(EMI?)`, koncentrator USB 2.0 (USB2744) odłączony na stałe — pendrive
niewidoczny; USB 3.0 (USB5744) został. Po `reboot` wszystko na miejscu,
pendrive jako sda, zero „EMI" w dzienniku. Hipoteza: przypadłość startu,
nie sprzęt (1 z 2 startów) — liczyć dalej (`journalctl -k -b -N | grep EMI`);
jeśli wraca, usługa przeładowania koncentratora po starcie.

### KV260: odczyt na samym ARM, bez DPU (07.11)

Pakiety: numpy 1.26.4, scipy 1.11.4, soundfile z apt; numba 0.68.1 i librosa
z pip do `~/venv` (python3-numba nie ma w Ubuntu 24.04 arm64). Internet przez
komputer udostępniający (brama 192.168.137.1); `apt` z
`Acquire::ForceIPv4` (DNS daje IPv6, sieć go nie routuje).

`tools/odczyt.odczytaj` importował TensorFlow zawsze — teraz tylko, gdy model
trzeba wczytać z pliku; z `dsp.siec_numpy.SiecNumpy` (wagi zboczy_5) działa bez TF.

Pomiar: `qso1_cq_kluczownik17wpm` (26,9 s) — ten sam tekst co na PC
(„AN CQ CQ CQ DE SQ2BVN SQ2BVN PSE K"), 34,3 s za pierwszym razem
(kompilacja numba), potem 20,4 s = 0,76 czasu nagrania. Rozkład:

| etap | czas |
|---|---|
| wczytanie | 0,01 s |
| przygotuj (pętla tonu, kasowanie obcych, wzmocnienie) | **10,0 s** |
| sieć zboczy (numpy) | 9,5 s |
| jednostka (cepstrum + grzebień) | 0,6 s |
| Viterbi | 0,2 s |

Wniosek: na ARM tyle samo czasu co sieć zjada przygotowanie dźwięku — DPU
przyspieszy tylko połowę. Przed DPU: profil `przygotuj` (tune.track_tone,
przeciwsygnal.kasuj_obce) na ARM.

### KV260: ładowanie bitstreamu (07.11)

`dfx-mgr` przy starcie sam ładuje `k26-starter-kits`
(`/lib/firmware/xilinx/k26-starter-kits/`: `.bit.bin` 1,9 MB + `.dtbo`).
Próba cyklu: `xmutil unloadapp` -> slot pusty, `xmutil loadapp
k26-starter-kits` -> „Loaded with slot_handle 0" w 0,59 s, FPGA Manager
`operating`. Ostrzeżenia `OF: overlay: WARNING: memory leak will occur if
overlay removed` — typowe dla nakładek device tree, nie błąd.
Ten bitstream to sama „skorupa" płyty (bez DPU); do sieci potrzebna aplikacja
z DPU (np. B4096 z Vitis AI) — model kompiluje się pod jej `arch.json`.

### KV260: sieć zboczy w INT8 — symulacja DPU (07.11)

Pytanie przed narzędziami Vitis AI (docker 2,12 GB, zocl i VART na Ubuntu
24.04 nie istnieją gotowe): czy 8 bitów w ogóle wystarcza tej sieci.
`dsp/siec_int8.py` liczy jak DPUCZDX8G: int8, skala potęga dwójki, wagi
z max|w|, aktywacje z kalibracji min MSE (60 klipów generatora, nie test),
złączenie i suma rezydualna we wspólnej skali. Pozycje wyszły 2^-2…2^-7,
żadna warstwa skrajna. Pomiar `tools/int8_ocena.py`, zbocza_5,
`out/int8_zbocza_5.txt`:

| | float | int8 |
|---|---|---|
| test słów (/1659) | 1517 | 1521 |
| halucynacje pokój, zn./min | 29,6 | 30,6 |
| halucynacje AM | 35,7 | 36,4 |
| halucynacje SSB | 29,9 | 30,2 |

|P_float − P_int8|: średnio 0,0035, 99. percentyl 0,079, maks 0,483;
ramki po progu 0,5 zgodne w 99,64%. Halucynacje tu bez łączenia
z przegródkami i bez bramki — porównanie float/int8, nie z zb6.

Wniosek: kwantyzacja nie psuje odczytu (+4 słowa, +2–3% halucynacji —
w szumie pomiaru). Otwarte: czy DPU liczy jak symulacja — dopiero
`.xmodel` na płytce, wejście te same pozycje (`runs/zbocza_5/siec_int8_pozycje.npz`,
poza gitem jak inne npz; odtwarza je `tools.int8_ocena`).

### KV260: sieć zboczy skompilowana pod DPU B4096 (07.11)

Docker w WSL (`apt install docker.io`, Ubuntu 26.04), obraz
`xilinx/vitis-ai-tensorflow2-cpu:latest` (Vitis AI 3.5, 9,7 GB po
rozpakowaniu; przez Wi-Fi ok. 0,3 MB/s, ok. 1,5 h). `best.keras` jest
z Keras 3 i TF 2.12 w kontenerze go nie wczyta — sieć buduje się od nowa
z `runs/zbocza_5/siec.npz` (normalizacja wliczona w sploty):
`tools/dpu_eksport.py` (okna kalibracyjne w środowisku projektu, potem
budowa i vai_q w kontenerze), `tools/dpu_kompiluj.sh` (całość + vai_c).

Pomiar (`out/dpu/kompilacja.log`):
- TF 2.12 z wag npz zgodny z numpy: maks |dlogit| 1,5e-5 przy zakresie 32;
- vai_q (kalibracja 240 okien z tych samych 60 klipów co `tools.int8_ocena`)
  na 21 oknach kluczownika qso1: |P_float − P_int8| średnio 0,0013,
  99. percentyl 0,039, maks 0,102, ramki zgodne 99,87% — lepiej niż moja
  symulacja (0,0035 / 99,64%, ale tamta na całym teście słów);
- vai_c, cel DPUCZDX8G_ISA1_B4096: „DPU subgraph number 1" — cała sieć
  (sploty z rozszerzeniem do 32, pooling, złączenie, sumy) idzie na DPU,
  nic na CPU. `out/dpu/xmodel/zbocza_5.xmodel` 1,8 MB, skopiowany na płytkę
  do `~/dpu/`.

Otwarte: bitstream kv260-benchmark-b4096 zbudowany Vitis 2022.1 (era
Vitis AI 2.5), kompilator z 3.5 — zgodność „fingerprint" DPU sprawdzi
dopiero VART przy ładowaniu modelu. Na płytce wciąż brak zocl i VART.

### KV260: sieć zboczy liczy się na DPU (07.11)

Objaw po kolei i co pomogło (stos: `srodowisko/kv260/buduj_vart.sh`):

1. **Brak sterownika.** Ubuntu 24.04 dla Kria ma XRT 2.18 z obrazu, ale bez
   zocl; `xrt-dkms` z universe to 2.8 (2020), nie pasuje — usunięty (razem
   z `libxrt1` 2022.10, które konfliktowało z XRT 2.18). zocl 2.16 nie
   kompiluje się na jądrze 6.8 (`vm_flags`, `DRM_UNLOCKED`,
   `of_overlay_fdt_apply`). zocl 2.18 ze źródeł (tag 202420.2.18.179) —
   tak; w `/lib/modules/.../updates`, ładowany przy starcie.
2. **VART 3.5 nie linkuje się z XRT 2.18:** `libxrt_core` 2.18 ukrywa stary
   interfejs C (`XCL_DRIVER_DLLHIDDEN` = `visibility("hidden")` dla
   `xclOpen`, `xclAllocBO`, `xclExecBuf`, `xclOpenContext`,
   `xclIPName2Index`...). Własne `libxrt_core`/`libxrt_coreutil` z tych
   samych źródeł z widocznością „default", w `/opt/xilinx/xrt`
   (`/etc/ld.so.conf.d/00-xrt-opt.conf`); pakiet systemowy nieruszony.
   Po drodze: `XRT_NATIVE_BUILD=no` to zmienna środowiska, nie opcja CMake
   (pierwsza budowa dała wersję PCIe); budowa bez AIE w 2.18 ma błąd
   w `hwctx_object.cpp` (łatka w skrypcie); xdp wyłączone.
3. **VART + gcc 13:** brak `<cstdint>` (`-include cstdint`), `-Werror`
   na nowych ostrzeżeniach (usunięte z CMake), biblioteki statyczne bez
   -fPIC (`BUILD_SHARED_LIBS=ON`), brak `uuid-dev`; `<xrt/xrt.h>` brany
   z `/usr/include` z ukrytymi funkcjami -> „undefined reference"
   (`-I/opt/xilinx/xrt/include` na początku).
4. **Zawieszenie płytki** przy pierwszym `show_dpu` (równolegle Python
   wczytywał model; zocl ładowany ręcznie insmod). Sprawdzone: zegary PL0/PL1
   100 MHz włączone (CRL_APB CLKACT=1, `clk_ignore_unused`), szerokości
   portów HPM 32 bity jak w platformie (AFI `0xFD615000` -> 0), rejestr
   DPU czytany wprost przez /dev/mem odpowiada. Po restarcie (zocl przy
   starcie, potem `xmutil loadapp`) `show_dpu` i model działają — przyczyna
   nieznana, hipoteza: kolejność ładowania zocl / równoległe procesy.
5. **„fingerprint check failure":** `KV260/arch.json` z Vitis AI 3.5 to
   0x101000056010407, DPU z bitstreamu 2022.1 zgłasza 0x101000016010407.
   `tools/dpu_kompiluj.sh` daje kompilatorowi odcisk sprzętu.
6. **Wynik zły (ramki 75%, korelacja 0,54).** Małe sieci testowe
   (`srodowisko/kv260/testy_warstw.py`): splot, pooling (1,2), złączenie,
   suma — co do bitu jak vai_q; splot rozszerzony `dilation (d,1)` — korelacja
   ok. 0. `dilation (d,d)` (przy jądrze (5,1) i szerokości 1 ta sama operacja)
   i „przestawienie czasu" reshape — co do bitu. W `tools/dpu_eksport.py` (d,d).

Pomiar (`out/dpu/dpu_proba.txt`, 21 okien kluczownika qso1):
DPU vs vai_q z PC — ramki zgodne 100%, logity identyczne 98,8%, maks |dP|
0,052; DPU vs float — ramki 99,87%. Czas 6,3 ms na okno 2,56 s (z Pythonem,
wsad 1) — sieć ok. 400× szybciej niż nagranie; na ARM w numpy sieć brała
ok. połowę z 0,76× czasu nagrania. Teraz wąskie gardło to `przygotuj`.

### KV260: odczyt z siecią na DPU (07.11)

`dsp/siec_dpu.py` — `SiecDPU` z tym samym interfejsem co `SiecNumpy`
(`inputs`, `przod`), więc `zbocza.przebieg_sieci` i `odczyt.odczytaj` bez
zmian. Pierwsza wersja: segfault w `execute_async` — `xir.Graph` był
zmienną lokalną konstruktora, runner wskazywał na zwolniony podgraf;
graf trzymany w obiekcie. Działa bez sudo (użytkownik w grupie render).

Pomiar `tools/pomiar_kv260.py` (`out/pomiar_kv260_dpu.txt`), 9 nagrań
kluczownik + ręka, 862 s, części czasu nagrania:

| etap | ARM (numpy) | DPU |
|---|---|---|
| przygotuj (pętla tonu, kasowanie obcych) | 0,218× | 0,218× |
| sieć (z obrazami mel i drobnym na ARM) | 0,362× | 0,022× |
| dekoder (Viterbi) | 0,031× | 0,031× |
| **cały odczyt** | **0,614×** | **0,274×** |

Słowa te same (kluczownik 7/7, cq 6/6, kkb 8/8, qso6 29/31); w 3 nagraniach
tekst różni się poza oczekiwanymi słowami (int8 vs float). Sieć 16× szybsza;
teraz 80% czasu to `przygotuj` — następne do przyspieszenia. Pierwsze
nagranie zawiera rozgrzewkę numby (przygotuj 15,9 s na 26,9 s).

### Okno Qt: jeden widok sygnału zamiast trzech wodospadów (08.11)

Operator: trzy osobne wodospady to „partyzantka". `tools/gui/widok_sygnalu.py`
— pasy (wejście, po obróbce, oczami sieci, P(klucz)) na wspólnej osi czasu,
kolumna 5 ms jak sieć zboczy; lupa (kółko / suwak `sldLupa`, 0,25 s–120 s),
przesuwanie, pomiar Δt prawym przyciskiem, skala w ms od prawego brzegu;
nakładki: zęby grzebienia (białe) i zbocza po regeneracji (żółte) przez
wszystkie pasy. W `okno.ui` jedna `ramkaWidokSygnalu` rośnie z oknem.

Dwie rzeczy wyszły na zrzutach atrapy: (1) przy szerokim widoku kolumny
łączone MAKSIMUM — tło szumu jasne, ton ginie; teraz średnia (kropka to
≥ 8 kolumn przy 30 WPM). (2) przy 30 s linie nakładek zalewają obraz —
gdy średni odstęp < 8 px, nakładka znika z napisem „przybliż lupą".
Na razie tylko atrapa (`podglad.py`); prawdziwe dane po przeniesieniu
logiki z tkintera.

Kursory (08.11, operator: „jak na oscyloskopie"): na każdym pasie A i B
(Δt), na każdym dwie kropki — poziom i częstotliwość wiersza, stosunek
kropek, Δf, dryf A1→B1. Przyciąganie do widocznej linii (ząb, zbocze) —
test myszą: kursor puszczony 6 px obok zbocza staje dokładnie na nim.
Poziom w % amplitudy liniowej (kolor w dB przeliczony z powrotem), nie
w % koloru i nie w dB bezwzględnych — bez kalibracji karty. Atrapa: ton
35%, tło 1,4%, stosunek 24x. Przerywane linie kursorów ginęły w szumie —
ciągłe 2 px.

Prawdziwe dane (08.11): `tools/gui/analiza.py` (łańcuch odczytu z widmami
po drodze, sieć numpy) i `tools/gui/dekoder.py` (`dekoder.bat`) — „Otwórz
plik…", odczyt w tle, tekst do skopiowania. Grzebień do nakładek w oknach
~8 s ciętych zawsze w przerwie (żaden element nie jest przecięty).
Widmo wejścia FFT 512 z korektą -20,35 dB — zmierzona `zmierz_korekte()`,
ten sam ton ma ten sam odcień co w obrazie sieci. Pięć nagrań (Windows,
numpy): qso1 kluczownik 27 s / 10 s odczytu, pewność grzebienia 0,99;
mic2 ręka 237 s / 39 s, 0,97; LA3WAA 180 s / 34 s, 0,93; OK1FPS 182 s /
21 s, 0,91; dwie stacje 104 s / 11 s, 0,76 (tekst śmieciowy — jak było).

Pas regeneratu i odchyłki zboczy (08.11, pomysł operatora: regenerat
przyłożony do sygnału). `analiza.odchylki`: dla każdego zbocza regeneratu
najbliższe przecięcie P przez 0,5 (interpolowane), bliżej niż u/2.
Narastające i opadające osobno: różnica średnich to waga, rozrzut wokół
średnich to „pofalowanie". Pierwszy pomiar: kluczownik qso1 2,7 ms =
0,04 u (172 zbocza), mic2 4,5 ms = 0,07 u (1358), LA3WAA z pasma 5,0 ms =
0,11 u (820) — kolejność zgodna z oczekiwaniem (keyer < ręka/mikrofon <
pasmo). Waga −0,7…−1,7 ms: nuty biorą wagę z grzebienia, zostaje mało.
Hipoteza do sprawdzenia: rozrzut w u jako składnik R w raporcie.
Wybór pasów: menu „pasy ▾", zapamiętany w QSettings (jak w IC-7300).

Pasek przy tekście (08.11): A+/A− (zapamiętane), Wyczyść (przeniesione
z górnego paska), Kopiuj (zaznaczenie albo całość; do schowka idzie też
HTML, więc w Wordzie/Thunderbirdzie kolory zostają), Zapisz… — HTML
z kolorami albo TXT. HTML zamiast RTF: Qt zapisuje go sam, otwiera każda
przeglądarka, Word i LibreOffice. Test: kolory #30c060/#888888 przeszły
przez schowek i plik.

Ustawienia w INI i zakładki (08.11, operator: „żeby 20 razy tego samego
nie ustawiał", program będzie też na Linuksie — tam nie ma rejestru).
`tools/gui/ustawienia.py`: QSettings w formacie INI, plik ustawienia.ini
w folderze nagrań (Windows: Dokumenty\DekoderCW jak aplikacja 0.9.x,
Linux: Dokumenty wg XDG) — na koncie użytkownika, obok sesji. Pierwszy
start przejmuje z rejestru ustawienia 0.9.x (karta, CI-V, port, ton...).
Okno: zakładki „Odbiór" i „Ustawienia" — zakładka zamiast okienka
startowego; przy czystym pierwszym starcie otwiera się „Ustawienia".
Zapamiętane: pola ustawień (od razu po zmianie), położenie i rozmiar okna,
lupa, nakładki, pasy, czcionka, ostatni folder plików. Test w osobnym
folderze (DEKODER_KATALOG): drugi start wraca z tymi samymi wartościami.
Język — jeszcze nie: przyjdzie z tłumaczeniami Qt (.ts / Linguist).

Odbiór na żywo w oknie Qt (08.11, operator: „na początek na kartonie…
user wybierał z listy źródło"). Zakładka „Źródło": lista wejść
dźwiękowych + „nagranie odtwarzane jak z radia" — jedno źródło naraz
(lista z checkboxami nie ma sensu: dekoder słucha jednego wejścia), karta
zapamiętana NAZWĄ (Windows przenumerowuje po przepięciu USB). Dekoder ten
sam co w 0.9.x: `na_zywo._praca_okna` w osobnym procesie; jedyna zmiana
w nim — przy cfg["widok"] dokłada do kolejki kolumny 5 ms dla widoku
sygnału (`tools/gui/strumien.py`, bez Qt). Kolumny strumienia sprawdzone:
identyczne z analizą całego pliku. Pasy przychodzą z różnym opóźnieniem
(obróbka i sieć dopiero po pierwszej analizie), więc widok zapisuje je
POZYCYJNIE (`ustaw(j0, blok)`), nie doklejaniem — wcześniej pasy były
przesunięte względem siebie. Nakładki (grzebień, zbocza, regenerat,
odchyłki) co 4 kroki, podmieniane od t_od. `tools/gui/odbior.py`: tekst
(zatwierdzony, słownik na zielono, wstępny szary, zamrażanie jak w 0.9.x),
miernik tonu z progiem blokady, raport RST, S-metr przez CI-V (tylko odczyt).
Test bez okna, przez prawdziwy proces: qso1 w tempie 2× -> „AN CQ CQ CQ DE
SQ2BVN SQ2BVN PSE K" (jak z pliku), 87 kroków, krok śr. 0,10 s, maks.
0,39 s; rozrzut zboczy od regeneratu 1,6 ms = 0,02 u. NIE sprawdzone:
prawdziwa karta z radia i S-metr przez CI-V — wymaga operatora przy IC-7300.

Pierwsza próba okna Qt z IC-7300 (08.11): pasy stały. Przyczyna: okno
podawało dekoderowi opis z listy („Mikrofon (3 — USB Audio Device) — MME"),
a `znajdz_karte` szuka kawałka NAZWY urządzenia — dopisek „— MME" nie pasował,
proces kończył się `SystemExit`, którego `_praca_okna` nie łapało (tylko
Exception) — okno nie dostało ani słowa. Do tego napis o końcu nadpisywał
ostatni krok z tej samej porcji kolejki. Teraz: `cfg_karty` zamienia opis na
numer z bieżącej listy (jak 0.9.x przy starcie), `_praca_okna` łapie też
SystemExit, błąd idzie na pasek stanu. Test na karcie radia (bez okna,
z kopią ustawień operatora): 20 s, 66 kroków, krok śr. 0,11 s, widok szedł
równo z zegarem, S-metr ≤S5. Test nieistniejącej karty: na pasku „Nie ma
karty wejściowej z …", przycisk wraca na „Słuchaj".

Płynny przesuw na żywo (08.11, operator przy IC-7300: „wodospady nie są
płynne"). Widok skakał o porcję co krok dekodera (~0,3 s = ~80 px przy
lupie 4 s). Prawy brzeg ma teraz własny zegar (QTimer 33 ms, PreciseTimer —
domyślny zgrubny tykał co 47 ms), prędkość z pętli PI do napływu danych,
0,4 s za końcem danych. Pierwsze wzmocnienie P = 2 przenosiło piłę porcji
na prędkość: p10–p90 = 0,0–1,9 przy tempie 1×. Po P = 0,4, I = 0,15:
1,03 (0,91–1,11), skok maks. 72 ms na klatkę, 0,43 s za danymi;
rysowanie 11 ms na klatkę. Tempo 2× (test z pliku) dochodzi wolniej,
ale bez zatrzymań. Odczyt pliku (cały naraz) bez zegara — jak był.

### Halucynacje na stałej nośnej z pasma (08.11)

**Objaw.** Pierwszy odbiór oknem Qt z IC-7300 (14,005 MHz CW-R, FIL3):
na tonie stała nośna, dekoder wypisywał „E E EE E E S PW*EME…".

**Pomiar.** Nowy rodzaj w banku negatywów: `ic7300_nosna` (9 min, sesja
20261108_112359, nośna 766 Hz bez dryfu, ~18 dB nad szumem w filtrze, w widmie
bez kluczowanej stacji). `tools.halucynacje ocen`, znaki/min:

| model | nośna IC-7300 | pokój | AM | SSB |
|---|---|---|---|---|
| zbocza_5 (w programie) | 18,5 | 29,6 | 35,7 | 29,9 |
| zbocza_6 | 11,0 | 12,0 | 10,0 | 2,0 |
| zbocza_6 + elementy_2 kaskada | 6,3 | 1,6 | 8,1 | 0,0 |

Kaskada, która w pokoju tnie halucynacje 7×, na nośnej tnie tylko ~3× —
nośna na tonie to dziś najtrudniejszy negatyw obok AM. Hipoteza (bez
pomiaru): szum w wąskim filtrze daje nośnej obwiednię jak z kluczowania
(zaniki do −10 dB, p5 11,6 dB nad tłem), a generator zna stałą nośną tylko
OBOK tonu (60–200 Hz dalej) — nośnej NA tonie jako „brak telegrafii" sieć
nie widziała. Wyniki: `out/halucynacje_zbocza_{5,6}_ic7300_nosna.txt`,
`out/elementy/halucynacje_kaskada_ic7300_nosna.txt`; nagrania w banku
(poza gitem, W:\nagrania_cw\negatywy\ic7300_nosna, opis w ZRODLO.txt).

### KV260: jądro zmienione przez automatyczne aktualizacje (08.11)

**Objaw.** Po ponownym włożeniu karty płytka sama instalowała paczki
(unattended-upgrades, ~140 paczek, 09:25–11:57 na karcie SD), w tym jądro
6.8.0-1036 — a zocl (sterownik DPU, budowany ze źródeł) był tylko pod 1015.
Po restarcie na nowym jądrze DPU by nie wstało.

**Co zrobione (za zgodą operatora).** Automatyczne aktualizacje wyłączone
(usługa unattended-upgrades, timery apt-daily i apt-daily-upgrade,
/etc/apt/apt.conf.d/20auto-upgrades = 0). zocl zbudowany pod 1036
(`make KERNEL_SRC=/lib/modules/6.8.0-1036-xilinx/build`), vermagic się
zgadza, w /lib/modules/6.8.0-1036-xilinx/updates + depmod; moduł dla 1015
został. Do sprawdzenia po restarcie: loadapp i dpu_proba. Uwaga w
`srodowisko/kv260/buduj_vart.sh`.
**Sprawdzone 08.11 po restarcie operatora:** 6.8.0-1036, zocl załadowany;
`xmutil loadapp` dawało „Load Error: -1", bo po starcie siedzi
k26-starter-kits — najpierw `sudo xmutil unloadapp`, potem loadapp.
dpu_proba zbocza_5: korelacja DPU~vai_q 0,9999977, logity równe. USB 2.0
(połowa 2.0 huba USB5744) znowu nie wstało — szyna 1 sama, szyna 3.0
z hubem jest.

### Kaskada w programie — przełącznik, nie zamiana (08.11)

**Prośba operatora.** „Przełącz program na kaskadę" — po pomiarze
halucynacji na stałej nośnej z IC-7300.

**Co wyszło przy przełączaniu.** Pomiar 07.11 porównywał kaskadę z zbocza_6;
program liczył na zbocza_5. Wobec programu: test słów 1520 -> 1402 (−118,
prawie 8%). Na OK1FPS z pasma (probki) zbocza_6 — podstawa kaskady —
nie czyta prawie nic, a zbocza_5 czyta (sprawdzone w TensorFlow i numpy,
tekst identyczny: to sieć, nie przeniesienie). Iloczyn 0,5 na nośnej:
10,4 zn./min — prawie jak sama zbocza_6 (11,0), więc nie zastępuje kaskady.

**Jak teraz.** Ustawienia -> „Tłumienie fałszywych znaków" (aplikacja/kaskada,
domyślnie włączone — prośba operatora); wyłączone = zbocza_5 jak w 0.9.x.
Dotyczy i odbioru na żywo, i „Otwórz plik". Sieć przegródek w numpy
(`dsp/siec_numpy.SiecElementowNumpy`, zgodność z TF 1,5e-6; zbocza_6 w
numpy 8,6e-6). Na żywo przegródki liczone przyrostowo
(`tools/na_zywo.PrzegrodkiNaZywo`): cały odcinek 4 s co krok to 135 ms,
przyrost ~24 wycinki = 12 ms; siatka kolumn stała w czasie, od nowa przy
zmianie u > 6%; normalizacja mediana odcinka kroku (w pliku — całego
nagrania; różnica niezmierzona).

**Test na żywo (proces dekodera, tempo 4×).**

| nagranie | zbocza_5 | kaskada |
|---|---|---|
| qso1 kluczownik | tekst pełny | ten sam tekst |
| nośna IC-7300, 1 min | 33 znaki | 1 znak |
| LA3WAA, 180 s | 183 znaki (śmieci w przerwach) | 108 znaków |

Krok śr. 0,14 s (qso1), 0,25 s (LA3WAA; zbocza_5 0,21 s) — przy 4×
proces analizy konkuruje z dekoderem; przy 1× na radiu nie zmierzone.
Obserwacja operatora tego samego dnia: na nośnej „jest zbocze i zaliczono
to jako E, ale impuls się nie kończy" — P faluje wokół 0,5 od szumu
w filtrze; kaskada wetuje takie odcinki, bo przegródki nie widzą w nich
kluczowania.

### Takt z cepstrum — „okienka" zamiast progu kontrastu (08.11)

**Objaw.** Z kaskadą nośna z IC-7300 dalej dawała E (18 na 3,5 min sesji);
dekoder pokazywał 24–33 WPM. Odtworzenie sesji: nośna stoi na 761 Hz
(+50 dB nad medianą pasma), a pętla tonu skacze 705–806 Hz (łapie środek
szumu w filtrze), każda analiza przestraja; sieć daje na stałym tonie P ~0,4.

**Najpierw próg kontrastu** (element musi wystawać o X dB ponad przerwy obok,
poziom z blokady): negatywy w dół, ale słowa też — operator przewidział:
„przestaniemy czytać słabe sygnały”. Zestaw 1659 słów, zbocza_5: 1517 ->
1489 (3 dB) -> 1371 (6 dB), `zaszumione_real` 442 -> 421 -> 324; nośna przy
3 dB nawet gorzej (17,4 -> 22,2 zn./min). Odrzucony.

**Pomysł operatora.** Grzebień na nośnej powinien dać „tempo nieskończenie
małe”; poszarpana nośna = szum w cepstrum = prędkości nie znamy. Okienka na
cepstrum: `dsp/takt.py` — dołek przy u i przy 3u (±6 %) względem tła obok
(±6–35 %), w jednostkach rozrzutu tła (z); takt okna = u z największym
min(z1, z3). Rozkład z w oknach 8 s (zbocza_6): negatywy mediana ~2,1,
99. percentyl 3,4–3,9, maks. 5,75 (nośna); kluczownik 24, qrm 15, ręka 14,
zaszumione 7,7, zaszumione_real 6,6 (część okien to przerwy w nadawaniu).
Takt na nośnej skacze (82, 162, 192, 77 ms), na kluczowniku stoi (71 ms).

**Bramka** (ramka przepuszczona, gdy obejmujące ją okno 8 s ma z >= próg),
P zapisane raz, przygotowanie jak `tools.odczyt` (słowa: 1675, z sesjami):

| | słowa | zaszum._real | nośna | pokój | AM | SSB |
|---|---|---|---|---|---|---|
| zbocza_6 | 1466 | 434 | 15,1 | 6,3 | 9,9 | 1,9 |
| zbocza_6 + z>=3 | 1422 | 404 | 1,0 | 0,3 | 1,6 | 0,2 |
| zbocza_6 + z>=4 | 1384 | 369 | 0,0 | 0,0 | 0,1 | 0,0 |
| zbocza_5 | 1483 | 442 | 17,4 | 17,2 | 35,7 | 29,9 |
| zbocza_5 + z>=3 | 1458 | 428 | 1,8 | 3,8 | 9,6 | 7,5 |
| **zbocza_5 + z>=4** | **1447** | 419 | **0,2** | **0,8** | **1,9** | **0,0** |

(Kaskada dla porównania, zestaw 1659: 1402 słowa, nośna 6,7, AM 7,6.)
Wariant z zgodnością taktu sąsiednich okien (z >= 2,5 i u ±8 %) nic nie
dał (zbocza_6: 1425 / 1406 przy progach 3 / 4) — usunięty, nie wszedł do kodu.

**Wniosek.** zbocza_5 + bramka taktu z >= 4: −36 słów (2,4 %), halucynacje
10–20x mniej na wszystkich negatywach — lepiej niż kaskada w obu liczbach
naraz i bez utraty OK1FPS (zbocza_5). Pomiar na całych plikach (okna 8 s);
w dekoderze na żywo jeszcze nie ma.

### Bramka taktu w programie zamiast kaskady (08.11)

**Prośba operatora.** „Wepnij bramkę taktu w program zamiast kaskady" — po
pomiarze z wpisu wyżej (zbocza_5 + takt z >= 4 lepsze od kaskady w słowach
i w halucynacjach naraz).

**Co zmieniono.** Kaskada (zbocza_6 + przegródki) wyszła z programu całkiem:
`PrzegrodkiNaZywo` usunięte z `tools/na_zywo.py`, przełącznik w Ustawieniach
to teraz „Tłumienie fałszywych znaków (bramka taktu)" (`aplikacja/takt`,
domyślnie włączony). Sieć zawsze zbocza_5 (`analiza.SIEC`).
- Na żywo (`OdczytNaZywo._bramka`): co 2 s dźwięku okno taktu z ostatnich
  8 s P (`dsp/takt.okno`, ~30 ms), pierwsze już przy 4 s historii; Viterbi
  dostaje P tylko pod oknami z z >= `TAKT_PROG_Z` (4), reszta jak cisza.
  Bez taktu w stanie: „— WPM (brak taktu)".
- Plik (`analiza.bramka_taktu`): te same okna 8 s co 4 s na całym P.
- Pas P(klucz) w widoku pokazuje surowe P sieci (widać, co sieć widzi na
  nośnej); grzebień i regenerat — z P po bramce, jak tekst.

**Sprawdzone** (kopia ustawień w `DEKODER_KATALOG`, tempo 4×, plik jak na
żywo):

| | bez bramki | z bramką |
|---|---|---|
| nośna IC-7300 (60 s), na żywo | 21 znaków „E EE N…" | 0 |
| nośna, plik | „* EE ME E E E U…" | pusto |
| Nagrywanie (6), na żywo | „F5OHS ETT N E E ET SE E" | „F5OHS" |
| LA3WAA, plik | „…F5*YJ ID LA3WAA…" | „…FH ID LA3WAA…" |
| OK1FPS, plik | „…TEST CQ OC OK1FPS…" | gubi część „TEST CQ" |

Krok na żywo bez zmian (średnio 0,11 s przy obu). OK1FPS to ta cena
z pomiaru (−2,4 % słów): słaba stacja z pasma, część okien 8 s poniżej
z = 4. Przy słabych sygnałach przełącznik można wyłączyć.

### Ton z radia przyciągał pętlę do szumu — stacja 50 Hz obok (08.11)

**Objaw.** Odbiór na żywo, 14,005 MHz CW-R, FIL3, ton z radia 760 Hz:
w „wejściu" wyraźna telegrafia, a „po obróbce" rozmyta; P sieci ~0,05,
bramka taktu „brak taktu", tekst „EE I IE E S E E II". Bez bramki też
śmieci („E E E UTN E H…") — bramka nie była przyczyną.

**Przyczyna.** Stacja nadawała na 811 Hz (kontrast 90/10: 24–29 dB, kropki
~60 ms), 51 Hz od tonu z radia. Reguła z 20.10: kluczowana w ±25 Hz od tonu
z radia wygrywa bez względu na poziom. Przy 760 Hz w filtrze był sam szum —
a szum przechodzi test „kluczowana": kontrast 90/10 10–13 dB (szum Rayleigha
daje tyle sam z siebie), próg 10 dB. Pętla siadała na szumie, `kasuj_obce`
wycinało prawdziwą stację jako obcą.

**Co nie pomogło.** Wyższy próg kontrastu dla reguły radia. Nasza stacja
w teście QRM obok obcej +12 dB (df 30 Hz) ma w pętli 12–13,5 dB:
15 dB — QRM 145 -> 138 słów; 13 dB — pętla na celu 15/16, sesja dalej
w 2/3 czasu na szumie. Kontrast się nakłada, nie rozdziela.

**Co pomogło.** Wybitność prążka: szczyt „góry" (90. percentyl) ponad
medianę pierścienia 15–40 Hz obok, niższą z dwóch stron (obca może stać po
jednej). Szum przy 760 Hz: maks. 4,2 dB; nasza w 16 plikach QRM: min. 13,6 dB.
Próg 8 dB:
- sesja: pętla poza szumem 760 Hz przez 83 % czasu (było 0 %), tekst
  z treścią („…CIAO…", „QRZ?") — nadal poszarpany, na częstotliwości co
  najmniej dwie stacje (811 i 831 Hz);
- QRM na celu 16/16 (bez zmian);
- tester_viterbi na wszystkim z polem „ton CW:" (qrm, kluczownik, ręka,
  sesje): 568/687 przed i po, każdy plik bez zmian.

**Gdzie mieszka.** `dsp/tune.py`: `KL_RADIO_WYBITNOSC_DB = 8`,
`KL_RADIO_PIERSCIEN_HZ = (15, 40)`, `_wybitnosc()`. Nagranie sesji:
`Dokumenty\DekoderCW\sesje\sesja_20261108_142656` (bez znanej treści —
nie wchodzi do testera).

### Bramka taktu „nie startuje" na paśmie — podtrzymanie 12 s (08.11)

**Objaw.** Sesja 16:30–16:48, 14,005 MHz: przez 18 minut tekst tylko
w kilku miejscach, „— WPM (brak taktu)" przy widocznym kluczowaniu w P.

**Pomiar.** Pasmo zatłoczone: naraz stacje na 754 / 775 / 796 Hz, kontrast
7–13 dB. Bez bramki ta sesja też daje śmieci; prawdziwa treść tylko
w 800–870 s (OK2YN, OK2DIN, R5NNTU). Tam okna mają z = 4,5–7,8, ale
sąsiednie 2,3–3,3 — sama bramka z >= 4 zostawiała „2YN OK2 R5NNTU".

**Co pomogło.** Po oknie z >= 4 bramka otwarta jeszcze `TAKT_TRZYMAJ_S`:

| | słowa /1675 | nośna | pokój | AM | SSB (zn./min) |
|---|---|---|---|---|---|
| bez bramki | 1483 | 17,4 | 17,2 | 35,7 | 29,9 |
| z >= 4 | 1447 | 0,2 | 0,8 | 1,9 | 0,0 |
| **+ 12 s** | **1458** | 0,4 | 1,3 | 4,4 | 2,0 |
| + 20 s | 1459 | 0,6 | 1,5 | 5,8 | 3,2 |
| + 30 s | 1460 | 0,7 | 1,6 | 6,9 | 4,1 |

Sesja 800–870 s: „…2YN OK2YN OK2DIN R5NNTU" (na żywo, 4×: to samo);
nośna z IC-7300 nadal 0 znaków. W probki/ (62 słowa) −3 przy podtrzymaniu
(56 -> 53) — cena przyjęta.

**Gdzie mieszka.** `tools/na_zywo.py`: `TAKT_TRZYMAJ_S = 12`, okno taktu
ma znacznik „otwarte"; `tools/gui/analiza.bramka_taktu` — to samo dla pliku.

### Bramka taktu wycinała rękę — dwie grupy długości (zgłoszenie SQ2MMX, 09.11)

**Wersja:** 0.9.6

**Objaw.** Dwa zgłoszenia SQ2MMX z 09.11 (0.9.5, 14 MHz, 14,5 i 10 min).
Wydana 0.9.5 nie ma bramki taktu, więc u zgłaszającego czytało jak dotąd:
treść plus 26–38 % pojedynczych E/T w przerwach. Odczyt kodem z bramką
(08.11) pokazał błąd, zanim trafił do wydania: z raportu 2 (FTDX10,
QSO R6UA–YU0X i EA4BB–DM6 „DR LUTZ TNX FER NICE RPRT… WX HR IS RAINY")
zostawało 47 słów z 354, całe QSO EA4BB wycięte.

**Przyczyna.** EA4BB nadaje ręką albo bugiem: kropki 20–60 ms, kreski
100–160 ms, kreska ~2,5 kropki. Bramka z cepstrum szuka dołków dokładnie
przy u i 3u (±6 %) — tu okna z >= 4 to 5 %. Sieć czyta to dobrze,
gubiła dopiero bramka.

**Sprawdzone i odrzucone.** Szersze okienko przy 3u (±12/20/30 %):
raport 2 tylko 36/79/94 słowa, a negatywy AM 13–16 zn./min.
Same dwie grupy (bez cepstrum): negatywy 0,0–0,2 zn./min, ale 1419 słów
z 1675 (gubią część klucza elektronicznego: probki 46, kluczownik 338).

**Co pomogło.** Druga miara taktu w oknie 8 s: długości znaków i osobno
przerw (do 0,6 s) dzielą się na dwie grupy w stosunku 2–4,5 (log,
najlepszy podział, eta = wariancja międzygrupowa / całkowita, mniejsza
z dwóch). Okno ma takt, gdy z >= 4 ALBO eta >= 0,8:

| | słowa /1675 | nośna | pokój | AM | SSB (zn./min) | raport 1 | raport 2 |
|---|---|---|---|---|---|---|---|
| bez bramki | 1483 | 17,4 | 17,2 | 35,7 | 29,9 | 329 | 354 |
| z >= 4 + 12 s (08.11) | 1458 | 0,4 | 1,3 | 4,4 | 2,0 | 143 | 47 |
| eta 0,7 lub z | 1461 | 1,0 | 3,9 | 8,3 | 6,0 | 257 | 220 |
| **eta 0,8 lub z** | **1459** | 0,4 | 1,3 | 4,7 | 2,0 | 251 | 202 |

Raport 2 z bramką: 21 % pojedynczych E/T (bez bramki 32 %). Na żywo
(program, nagranie 4×): 210 słów, „DR LUTZ" i „RAINY" są. Sesje z 08.11:
16:30 dalej „2YN OK2YN", 17:08 (nieczytelna dla sieci) dalej pusta.

**Gdzie mieszka.** `dsp/takt.py`: `dwie_grupy()`, `ma_takt()`,
`GRUPY_ETA = 0.8`, `GRUPY_STOSUNEK`, `okno()` zwraca też 'eta';
`tools/na_zywo._bramka` i `tools/gui/analiza.bramka_taktu` pytają `ma_takt`.
W exe od 0.9.6: `tools/aplikacja.py` -> `na_zywo.okno(takt=True)` (wcześniej
bramkę miało tylko okno Qt). Próba exe ze źródeł: nośna IC-7300 60 s —
pusto (bez bramki „E E E…"); raport 2, 90 s — „…DR TOMO TNX FER CALL ME 73".
Nagrania: `zgloszenia/20261109_181713_SQ2MMX`, `…_182144_SQ2MMX` (poza
gitem, bez znanej treści).

### Test na beaconie SA6RR — znana treść z pasma, znak po znaku (nagranie SQ2MMX, 10.11)

**Wersja:** —

**Skąd.** Zgłoszenie SQ2MMX z 10.11 (0.9.6, FTDX10): beacon SA6RR z wpisem
„BEACON 30MHz" w polu „nadane". Nagrań z pasma ze znaną treścią jest mało,
a beacon powtarza ten sam komunikat co ~61 s — wiadomo dokładnie, co
powinno wyjść, także w zanikach.

**Treść.** Z elementów (kropki/kreski) trzech cykli plus opis SK6RUD/SA6RR
jako beaconów „QRPP" (dxzone.com): `VVV QRPP BEACON DE SA6RR = QTH JO67KI =
PSE RPRT TO WWW.RADIORUD.SE =`, potem trzy długie tony ~2 s. W nagraniu
3 pełne cykle (starty 18,7 / 79,5 / 140,4 s); od ~205 s inne stacje.

**Narzędzie.** `python -m tools.test_beacon` — łańcuch jak w programie
(sieć numpy, bramka taktu z nią i bez), słowa jak w testerach i CER
(odległość edycyjna od najlepiej pasującego fragmentu) na każdy cykl.
Pierwszy wynik (zbocza_5, 10.11):

| | słowa /39 | CER | cykl 1 | cykl 2 | cykl 3 |
|---|---|---|---|---|---|
| z bramką | 23 | 31,5 % | 25 % | 59 % | 11 % |
| bez bramki | 24 | 27,4 % | 23 % | 46 % | 12 % |

Cykl 2 leży w zaniku („VVVE7MAIP BEACOD…"); bramka wycina tam ~20 s
poszarpanego tekstu, w którym były strzępy treści („…TD.SE"). Czysty cykl 3:
„VVV *PP BEACON LE SA6RR = QTH JO67KI = PSI RPRT TO WWW.RADIORUD.I".

**Gdzie mieszka.** `tools/test_beacon.py`; nagranie i opis
(`komunikat:`, `cykle:`, `od_s:`, `do_s:`) w `W:\nagrania_cw\beacony\` —
poza `probki/`, bo nagrania zgłaszających są do użytku wewnętrznego, nie CC0.

### Słownik rozdziela śmielej — LA8IG bez odstępów między słowami (zgłoszenie SQ2MMX, 17.11)

**Wersja:** 0.9.7

**Objaw.** Zgłoszenia SQ2MMX z 16.11 (0.9.6, FTDX10). QSO LA8IG–M0ISZ:
litery prawie bez błędu, słowa zlane — „=GM=TNXFER”, „MYNAMEISKNUT”,
„TNXFERPOPPINGIN”. R3PJN odwrotnie: „R3 P J N”, „V LA D”.

**Przyczyna — zmierzona.** LA8IG: odstęp między słowami 2,4–3,5 u, tyle co
między literami („DE LA8IG”: po E 3,5 u; „TNX FER”: 2,4 u). R3PJN: przerwy
liter 4–5,3 u, słów 5,4–7,7 u. Z samego czasu granic nie ma — rozstrzyga
słownik (wpis 24.10). Ten w oknie już sklejał „R3PJN”, „SQ2MMX DE”,
„RST 599”, ale rozdzielał dopiero od 3,0 u, więc „TNX FER” zostawało razem.

**Co pomogło.** `ROZDZIEL_U` 3,0 -> 2,2. Całe słowa (słowo osobno, ze
spacjami jak w oknie), bramka taktu + Viterbi + słownik, 106 nagrań, P z sieci
zbocza_5 numpy (`out/p_cache/cw.npz`, liczone na nowo — cache z 08.11 zniknął
ze scratchpadu):

| | bez słownika | 3,0 | 2,5 | **2,2** | 2,0 |
|---|---|---|---|---|---|
| razem /1675 | 1263 | 1375 | 1383 | **1384** | 1384 |
| kluczownik /369 | 301 | 327 | 329 | 330 | 330 |
| zaszumione_real /456 | 386 | 396 | 402 | 402 | 402 |

Pozostałe grupy (próbki, QRM, ręka, sesje, zaszumione) bez zmian; strat
nigdzie — bezpiecznik z 24.10 (rozdzielać tylko między znanymi) trzyma.
Przy 2,0 czas przestaje cokolwiek wnosić (przerwa liter w Viterbim ma min. 2,0 u).
LA8IG po zmianie: „DE LA8IG = GM = TNX FER CALL = UR RST 559… = MY NAME IS
KNUT”. Zostaje „ISKNUT”, „TNXFERPOPPINGIN” (imion i POPPING słownik nie zna)
oraz „V LA D” (imię).

**Gdzie mieszka.** `dsp/slownik.py`: `ROZDZIEL_U = 2.2`.

### „GA5NNBK" brany za znak wywoławczy — kara dla samego wzoru znaku (zgłoszenie SQ2MMX, 18.11)

**Wersja:** 0.9.8

**Objaw.** Zgłoszenie SQ2MMX z 18.11 (0.9.6, FTDX10): pile-up UE36DX — wołający
czytani dobrze, ale wymiana DX-a za każdym razem sklejona: „DJ3GKC GA5NNBK”,
„DL2YCK GA5NNBK”, 7 razy w 8 min. Słownik z 0.9.7 tego nie rozdzielał.

**Przyczyna — zmierzona.** UE36DX nadaje „GA 5NN BK” z przerwami 2,4–4,2 u
(jak między literami — rozdzielić wolno od 2,2 u). Ale cały ciąg „GA5NNBK”
pasuje do wzoru znaku wywoławczego (2 litery, cyfra, do 4 liter), więc dla
słownika był „znany”: zysk 7, tyle co GA + 5NN + BK, a każde rozdzielenie
kosztuje 0,3 — wygrywał ciąg w całości.

**Co pomogło.** Ciąg pasujący tylko do wzoru znaku (nie ze słownika, nie RST)
zyskuje o `KARA_WZORU = 1,0` mniej. Raport: 7/7 „GA 5NN BK”, przy okazji
„GD 5NN TU 73”. Całe słowa (106 nagrań, bramka + Viterbi + słownik): 1384
z 1675 przed i po; przy karze 1,0 / 1,5 / 2,0 bez zmian w żadnej grupie.
Zostaje „RM8GGA 5NN” (RM8G + GA): sam znak RM8G też jest tylko wzorem,
a podział kosztowałby więcej niż zysk.

**Gdzie mieszka.** `dsp/slownik.py`: `KARA_WZORU`, w `podziel()` przy zysku
znanego słowa.

### Walidator „prążkowy” kropki — energia w przewidywanych prążkach (pomysł operatora, 19.11) — NIE DAJE ZYSKU

**Wersja:** —

**Pomysł** (po zgłoszeniach SQ2MMX z pile-upu VK9XY, 36 WPM: w przerwach DX-a
„E E T I”). Pudełko podejrzane o kropkę: przy danym tempie kropka w pudełku
2u ma w widmie prążki w przewidywalnych miejscach (k=0 i nieparzyste co
1/(2u), amplitudy |sinc(k/2)|) i zera w parzystych — jak przy emisjach
koherentnych; mierzyć energię w przewidywanych pasemkach i zerach.

**Pomiar** (syntetyk, scratchpad, 3000 prób na punkt; kropka ±10% u, ton
±5 Hz, faza losowa, zbocza 5 ms; SNR w 500 Hz; trafienia przy 1% fałszywych
alarmów na samym szumie):

| 36 WPM, SNR | A: blokada (Hann 128 ms, ±8 Hz) | B: prążek k=0 | C: prążki − zera | D: filtr dopasowany |
|---|---|---|---|---|
| −6 dB | 34,6% | 19,0% | 23,6% | 37,5% |
| −3 dB | 71,3% | 45,8% | 58,4% | 74,3% |
| 0 dB | 97,6% | 83,9% | 93,1% | 98,0% |

Przy 15 i 25 WPM ten sam porządek. Nośna przyjmowana za kropkę przez
wszystkie cztery (98–100%), obca kropka 40–120 Hz obok przez żaden (0–6%).

**Wniosek.** Przeciw szumowi prążki nic nie dodają: to ten sam sygnał
w innej bazie, a najlepszy możliwy detektor (filtr dopasowany, D) jest
o 1–3 punkty od dzisiejszej blokady. Odejmowanie energii zer dokłada
wariancję szumu — C jest o ~1–2 dB gorszy od A. Hipoteza, że blokada
„nie widzi” szybkich kropek (±8 Hz przy listku ±30 Hz), NIE potwierdzona
dla wykrywalności.
Kształt (stosunek prążków ±1 do k=0: kropka ~0,8, nośna ~0) odróżnia
kropkę od nośnej przy 36 WPM w 88% (0 dB) – 99,7% (+10 dB), przy 25 WPM
81–92%, ale przy 15 WPM tylko 72–76%: niepewność tonu ±5 Hz jest porównywalna
z rozstawem prążków 6 Hz. Nośną i tak zatrzymuje bramka taktu, a kropkę
od kreski sieć rozróżnia z tej samej obwiedni.
**Koherencja FAZY między elementami — zmierzona na nagraniach VK9XY**
(20.11, oba zgłoszenia, 35–36 WPM; czasy elementów z sieci, faza z surowego
audio zmieszanego z tonem, filtr 60 Hz; grupa = elementy z przerwą < 5u;
poprawka częstotliwości dopasowana w ±3 Hz; odniesienie: te same grupy
z losowymi fazami):

| SNR elementów | grup | koherencja (med.) | szum (med.) | ponad 95% szumu |
|---|---|---|---|---|
| ≥ 12 dB | 3 + 17 | 1,00 / 0,99 | 0,78 / 0,55 | 100% / 100% |
| 6–12 dB | 53 + 85 | 0,97 / 0,98 | 0,58 / 0,58 | 91% / 96% |
| < 6 dB | 108 + 144 | 0,83 / 0,84 | 0,76 / 0,80 | 27% / 28% |

W słowie faza DX-a trzyma się w całości (jeden oscylator, kanał spokojny
przez ~1 s). Przez przerwę między słowami (0,3–0,6 s) już tylko częściowo:
R 0,53–0,55 przy szumie 0,18–0,24 (18 + 32 pary). Przez sekundy, między
nadawaniami DX-a, R 0,22–0,37 przy szumie 0,19–0,30 — praktycznie brak.
Słabe grupy 1–2 elementów (śmieci E/T) względem toru fazy DX-a: na
poziomie szumu (R 0,17–0,24 przy 0,12–0,32).
**Wniosek:** koherencja odróżnia słowa ≥ 6 dB od losowych faz, ale
pojedynczych E/T nie zweryfikuje: w grupie 1–2 elementów dopasowanie
częstotliwości zawsze daje ~1, a tor fazy DX-a nie przeżywa jego przerw.
Otwarte: czy słabe grupy ≥ 3 elementów, niekoherentne w 72%, to śmieci,
czy słabe prawdziwe stacje — bez znanej treści nie do rozstrzygnięcia.

**Gdzie mieszka.** Nigdzie — skrypt został w scratchpadzie, w kodzie nic.

### „RW9FMGM” — znak sklejony z następnym słowem, kara dla sufiksu 4 liter (zgłoszenie SQ2MMX, 20.11)

**Wersja:** 0.9.8

**Objaw.** Zgłoszenie SQ2MMX z 20.11 (0.9.7, FTDX10, 15 min): QSO RW9FM z HA3HS,
potem pile-up 3X4U. Odczyt bez słownika: „DERW9FMGMRSTIS599BK”, „73GLESNICE”.

**Przyczyna — zmierzona.** Fragment 60–235 s, Viterbi (24 WPM, u 50 ms):
RW9FM daje między słowami 2,7–4,0 u, jak między literami (mediana przerw
liter 3,0 u, P90 4,0). Słownik (rozdziela od 2,2 u) dzieli to dobrze:
„RST IS 599 BK”, „73 GL ES NICE”, „VY STRONG” — poza „RW9FMGM”. Ten ciąg
pasuje do wzoru znaku (sufiks FMGM), a znak + słowo ma zawsze tyle samo liter
co cały wzór: podział przegrywa o KARA_ZMIANY (0,3) bez względu na KARA_WZORU.

**Co pomogło.** Wzór znaku z sufiksem 4 liter dostaje dodatkowo
`KARA_SUFIKSU4 = 0,5`: „RW9FM GM RST IS 599 BK”, „RW9FM ES”; „DE SP2ABCD”
zostaje całe. Całe słowa (106 nagrań, bramka + Viterbi + słownik): 1384
z 1675 przy 0 / 0,5 / 1,0, w każdej grupie bez zmian.
**Nie ruszone, świadomie:** sufiks 3 liter („3X4UUP”, „3X4UEUP”) — kara dla
„znaku kończącego się słowem” rozbiłaby prawdziwe znaki (RA6FYL -> „RA6F YL”)
przy przerwach liter ~3 u; z samych liter nie do rozstrzygnięcia. Na całym
nagraniu (jedno u na 15 min, dwa tempa 24 i 30 WPM) Viterbi skleja też
„RSTI S599BKE” — tam poprawka nie sięga; aplikacja liczy u w oknach.
Pile-up 3X4U czytany dobrze (F5BOY, LB6KC, SP5APW, HA7KBR, LY2PX, G3WZT,
IZ7NLV, RK3KM); w przerwach DX-a znów E/T, blokada szumów 0 dB.

**Gdzie mieszka.** `dsp/slownik.py`: `KARA_SUFIKSU4`, `SUFIKS4`, w `podziel()`
przy karze wzoru.

### „CQCQCQDE” — kluczownik bez odstępów słów, rozdzielanie od 2,0 u (zgłoszenie SQ2MMX, 25.11)

**Wersja:** 0.9.8

**Objaw.** Zgłoszenie SQ2MMX z 25.11 (0.9.7, FTDX10, ostatnie 15 min z 19-minutowej
sesji): OY1CT prowadzi łączności (m.in. z SQ2MMX i OH3YR). W oknie „CQCQCQDE OY1CT”,
choć CQ i DE są w słowniku.

**Przyczyna — zmierzona.** OY1CT nadaje z kluczownika bez odstępów słów:
przerwy (u 56 ms, 21 WPM) od 2,0 do ~4,5 u jednym rozkładem (2,0–2,5 u: 65,
2,5–3,0: 126, 3,0–3,5: 96, 3,5–4,0: 103), między „DE” a znakiem 3,9 u.
W „CQCQCQDE” przerwy 2,9 / 2,9 / 2,9 / 3,9 / 2,9 / **2,1** / 2,9 — Q|D poniżej
progu rozdzielania 2,2 u. „CQDE” nie jest słowem, a rozdzielać wolno tylko
między znanymi, więc cały ciąg zostawał.

**Co pomogło.** `ROZDZIEL_U` 2,2 -> 2,0 (najkrótsza przerwa liter w Viterbim):
„CQ CQ CQ DE OY1CT” (2 razy), „CQ DE”, „= OH3YR”. Całe słowa (106 nagrań): 1384
z 1675 przy 2,2 i 2,0, w każdej grupie bez zmian — jak 17.11, kiedy 2,2 zostało
tylko dlatego, że 2,0 niczego nie dawało. Spacje między znanymi słowami
rozstrzyga odtąd sam słownik; czas liczy się przy sklejaniu (`SKLEJ_U`).
**Zostaje:** „73GBTU”, „FB5NNPL UU PLUS”, „OH3YRHE ITANE”, „SKIPTANETNX RPRT” —
przekłamane litery albo słowa spoza słownika (imiona, fińskie).

**Gdzie mieszka.** `dsp/slownik.py`: `ROZDZIEL_U = 2.0`.

### Echo znaku — rozciągnięte powtórzenia sklejane do 9 u (zgłoszenia SQ2MMX, 26.11)

**Wersja:** 0.9.9

**Objaw.** Sześć zgłoszeń SQ2MMX z 26.11 (0.9.8, FTDX10). Ten sam znak raz
w całości, raz rozsypany: HB9TWU w każdym CQ „HB9TWU H B 9 T WU H B 9 TWU PSE K”,
SM5OMP „S Q2 M MX DE S M 5 O MP”, w surowym odczycie także „EW2A R”.

**Przyczyna — zmierzona.** Nadający rozciągają przerwy liter w powtórzeniach
albo literują wolno. HB9TWU (u 52 ms): litery w pierwszym „HB9TWU” 3,9–4,9 u,
w powtórzeniach 6,0–7,0 u — tyle co jego przerwa słów (PSE|K 7,0 u). SM5OMP:
S|Q 7,1 u, S|M 8,0 u. Ponad `SKLEJ_U` 6,0 słownik nie skleja. „EW2A R” (5,5 u)
okno już skleja („EW2AR EW2AR EW2AR”) — to było tylko w surowym logu.
DM2BRF „DRES D E N” (6,1–6,2 u) — słowa spoza słownika, echo nie pomoże.

**Co pomogło.** Echo: znak wywoławczy (wzór `ZNAK`, min. 4 znaki, nie ze
słownika), który słownik ułożył w całe słowo, trafia do pamięci okna
(30 ostatnich); takie ciągi wolno skleić przy przerwie do `SKLEJ_ECHO_U` 9,0 u.
Znak operatora z ustawień jest w echu zawsze. Kara wzoru zostaje.
Próby po drodze: (1) echo z wyłączoną karą wzoru — na zgłoszeniu EW2AR robiło
„EW2A R” z dobrego „EW2AR”, bo fragment „EW2A” też trafiał do echa, a „EW2ARBK”
wygrywało z „EW2AR BK”; (2) echo z surowych spacji zamiast ze słownika — puste
dla HB9TWU (pierwsze przyszło sklejone z DE). Wynik ostateczny:
całe słowa (106 nagrań) 1384 z 1675 przy 6,0 / 7,5 / 9,0 u i min. 4 / 5 liter,
w każdej grupie bez zmian — także w kawałkach po ~120 znaków jak w oknie.
Zmienia się 9 nagrań, wszystkie na lepsze („SQ2BVN”, „SP2KKB” x9 — licznik
tego nie widzi, te znaki zaliczał już z innego miejsca). Zgłoszenia 19–26.11
(11 nagrań, okna 40 s): „HB9TWU HB9TWU HB9TWU” w 3 CQ, „RY3C RY3C”, nic gorzej;
SM5OMP ze znakiem operatora: „SQ2MMX DE” (bez niego „S Q2M MXDE”). 9,0 a nie 7,5:
S|M 8,0 u u SM5OMP; na pomiarach bez różnicy. `koloruj` z echem: 1,0 ms śr.,
3,1 ms maks. na kawałek. Okna z GUI nie uruchamiałem — sprawdzone samo `koloruj`.

**Gdzie mieszka.** `dsp/slownik.py`: `SKLEJ_ECHO_U`, `ECHO_MIN`, `ECHO_PAMIEC`,
`podziel(echo=)`, `koloruj(echo, stale)`; pamięć echa w `tools/na_zywo.py`
(`zat["echo"]`, czyszczona przy zmianie nagrania) i `tools/gui/odbior.py`;
znak operatora: `tools/aplikacja.py` -> `okno(znak=)`.

### Ciężkie kluczowanie — trzecia kandydatka jednostki i dłuższa kreska (zgłoszenie SQ2MMX, 27.11)

**Wersja:** 0.9.9

**Objaw.** Zgłoszenie SQ2MMX 27.11 (0.9.8, FTDX10), QSO z F4GOU. Na żywo
„ZEF4GO* F4GO* PSEQ” zamiast „DE F4GOU F4GOU PSE K”; „SQ2MMX DE F4GOU” i
„RUFFEC” tylko czasem. Kolejne zgłoszenia tej sesji (204943, 205436) to samo.

**Przyczyna — zmierzona na przebiegu sieci.** F4GOU kluczuje ciężko: kropki
~75 ms, przerwy w literze ~40 ms, między literami ~145 ms, kreski w środku
litery 150–205 ms, na końcu litery 290–405 ms. Dwa skutki:
(1) jednostka — w oknie 20 s cepstrum dawało 75 ms (w części okien 148–170,
czyli kreska), grzebień nic; przy 75 ms przerwa liter ma < 2 u i litery się
zlewały (`..-.....---.` = F4G); (2) przy jednostce ~58 ms kreska na końcu
litery ma do 7 u, a K3 w Viterbim kończy się na 5 u — dzielona na dwie
(U -> `..--`, D -> Z, K -> Q).

**Co pomogło.** Trzecia kandydatka jednostki: pół okresu kropka+przerwa
(dolne kwartyle tonów i przerw z okien 8 s), czytana tabelą `ODCINKI_CIEZKIE`
(K3 do 7 u, sigma 0,30). Tylko przy ciężkim kluczowaniu: kropka/przerwa >= 1,5
i >= 18 tonów na 8 s — inaczej NaN.
Próby po drodze (okna 20 s jak na żywo, 34 zgłoszenia MMX bez wzorca —
licznik znanych słów, bank negatywów — znaki/min):
(1) sama K3 7 u / 0,30 dla wszystkich: całe słowa 1384 i 1289 (okna) bez zmian,
na zgłoszeniach po 1–2 słowa w dół w kilku, F4GOU tylko 22 -> 24 — odrzucone;
(2) kandydatka okresu bez progu: F4GOU 22 -> 50, ale na innych zgłoszeniach
+3..15% znaków śmieci („NIE E3T IGN…” w przerwach), halucynacje nośna IC-7300
0,71 -> 1,51, pokój 0,94 -> 1,47, AM 4,70 -> 5,23 zn/min — odrzucone.
Próg z cech okien, w których okres wygrywał: u F4GOU kropka/przerwa 1,6–1,9,
w oknach ze śmieciami (zgłoszenia, negatywy) 0,2–1,4 (dwa okna AM 1,5–1,7,
po kilka znaków).
Wynik ostateczny (próg + K3 tylko przy tej kandydatce): całe słowa 1384
(całe pliki) i 1289 (okna 20 s), w każdej grupie bez zmian; halucynacje
nośna 0,71, pokój 0,94, SSB 1,90 bez zmian, AM 4,70 -> 4,75; zgłoszenia:
F4GOU 22 -> 52, 56 -> 67, 85 -> 94 znanych słów, A61Q (16 WPM, 27.11) 56 -> 58,
pozostałe 29 bez zmian w słowach (dwa +7 i +14 znaków).
Symulacja okna (takt, blokada 4 dB, bez procesu analizy) na zgłoszeniu F4GOU:
„F4GOU” 5 -> 12 razy, „RUFFEC” 0 -> 2, „RST 55N 55N”. `jednostka_okresu`
3,5 ms na okno 20 s (grzebień 77 ms). Ścieżka z procesem analizy (symuluj)
działa; na Nagrywanie (6) wynik jak przed zmianą (rozrzut kolejności analiz:
2 z 3 przebiegów identyczne ze starym kodem).
Zostaje: słownik dzieli „F4GOUF4GOU” (bez przerwy słów) na „F4GO UF4GOU”.
Odczyt całości („Otwórz nagranie”) bez zmian — tam kandydatka niczego nie
zmieniała, a F4GOU dostaje 55 ms z grzebienia.

**Gdzie mieszka.** `dsp/viterbi.py`: `ODCINKI_CIEZKIE`, `dekoduj(odcinki=)`;
`tools/odczyt.py`: `jednostka_okresu`, `OKRES_CIEZAR`, `OKRES_TONOW`;
`tools/na_zywo.py`: kandydatki jako (u, ciężkie), `self.ciezkie`.

### Przekłamania 9A170TESLA, wyostrzenie P², konstelacja — krok 1 (zgłoszenia SQ2MMX 01–02.12)

**Wersja:** —

**Objaw.** Zgłoszenie SQ2MMX 01.12 11:31 (24 WPM, S/N ok. 13 dB): część
wywołań „9A170TESLA” czytana jako „9A170DSLA”, „9A1Z *ESLA”, „9A170TETLA”,
„*TESE”. Na żywo 0.9.8 i symulacja okna 0.9.9 — to samo (10 pełnych znaków
na tym samym odcinku).

**Przyczyna — zmierzona** (przebieg sieci, czasy odcinków Viterbiego,
spektrogram, obwiednia). Kluczownik stacji jest równy (elementy i przerwy
1,0 / 3,0 u); błędy robi kanał:
- szpilka szumu w przerwie między literami: sieć daje jej P 0,5–0,8 (prawdziwe
  elementy 0,95–1,0), Viterbi dzieli przerwę 3 u na PZ + K1 + PZ i T E -> D
  (3 razy „DSLA”, „MW” w zerze); szpilki są 7,5 i 12,9 dB słabsze od elementów
  tej stacji w ±4 s (elementów > 6 dB słabszych od sąsiadów: 5%);
- szum zapełnia przerwy w literze (S -> T: „TETLA”);
- zaniki (QSB): brak początku albo końca znaku — sygnału tam nie ma.
Część „błędów” to tylko znak sklejony z CQ („CQ9A170TESLA”).

**Próba: wyostrzenie P^γ przed Viterbim — ODŁOŻONE.** γ = 2: całe pliki
1384 -> 1385, okna 20 s 1289 -> 1291; najsłabsze (S/N −3 dB) po 1–2 słowa
w dół; halucynacje zn./min nośna 0,71 -> 0,32, pokój 0,94 -> 0,44,
SSB 1,90 -> 1,40, AM 4,75 -> 4,12; zgłoszenia MMX (37) znane słowa
2562 -> 2592, ale „ATT” u CR3DX 3–4 -> 1–2 (słaba końcowa kreska -> E);
9A170TESLA 10 -> 11. Leczy objaw na ślepo dla wszystkich sygnałów —
odłożone na rzecz konstelacji.

**Konstelacja (pomysł operatora, 01–02.12).** CW to kluczowanie wł./wył.:
względem nośnej stacji odtworzonej z sąsiednich elementów (częstotliwość,
faza, amplituda) elementy tworzą „fasolkę” wokół (1, 0), przerwy chmurę wokół
zera. Obie szpilki z 9A170TESLA leżą w chmurze przerw (0,26 amplitudy stacji
przy −73°, 0,45 przy +20°) — sieć zboczy (sama energia, okno 34 ms) dała im
P 0,5–0,8. Kwadratura z dźwięku (Hilbert) wystarcza: odbiornik tylko przesuwa
widmo. Zyskiem IQ z radia (KiwiSDR `mod=iq`) byłoby wyłączone ARW.

**Krok 1 — czy faza między elementami jest ciągła** (wszystkie nagrania
zbioru testowego i 36 zgłoszeń MMX; jedna częstotliwość odniesienia na
nagranie, poprawka w ±25 Hz dopasowana do sąsiadów w ±1,5 s BEZ ocenianego
elementu; kontrola: te same elementy z losowymi fazami):

| zestaw | nagrań | odchyłka fazy, mediana | elementów < 30° | losowe < 30° |
|---|---|---|---|---|
| zgłoszenia MMX (antena) | 36 | 15° | 68% | 17% |
| probki (IC-7300, antena i mikrofon) | 11 | 12° | 73% | 17% |
| kluczownik / ręka / zaszumione (syntetyczny szum) | 49 | 3° | 98–100% | 17% |
| zaszumione_real | 32 | 5° | 98% | 17% |
| qrm | 16 | 7° | 93% | 16% |

Na antenie faza jest ciągła w ok. 2/3 elementów (słabsze, zaniki, obce
stacje, błędnie wycięte odcinki — w reszcie). Najsłabsze zgłoszenia:
20261126_194329 (13%, 54 elementy), 20261029_183846 (21%), 20261110_182942
(30%) — do sprawdzenia, co tam jest. Zgodne z pomiarem 20.11 (VK9XY):
faza trzyma się w słowie, nie przez sekundy przerw — konstelacja nadaje się
do sprawdzania elementów W ŚRODKU nadania (szpilka w przerwie litery), nie
pojedynczych E/T między nadaniami.
Pierwsza wersja pomiaru była błędna: każdy element sprowadzany własną
chwilową częstotliwością tonu (rozbija fazę), a spójność liczona jako
maksimum po siatce częstotliwości dla 6–12 sąsiadów — na losowych fazach
dawała 0,6–0,8, tyle co prawdziwe nagrania.

**Po drodze.** Karta 44,1 kHz (SQ2MMX): `_Decymator` przepróbkowuje kawałki
0,1 s bez ciągłości filtra — w nagraniach sesji stuki co 100 ms, 32 dB ponad
tło przy 3,3–4 kHz, ale w paśmie CW (600–820 Hz) tylko 0,4–0,8 dB. Fazy tonu
nie psują. Do poprawki przy okazji (filtr ze stanem dla dowolnego stosunku).
F6GFA (zgłoszenie 01.12 09:56, korespondent OH3JM, 744 Hz, ok. 6 dB pod
OH3JM): ciężka ręka (kropki ~100 ms, kreski ~310, przerwy w literze 20–50 ms)
i zaniki w elementach — nieczytelny przy każdej jednostce 60–110 ms, także
z `ODCINKI_CIEZKIE`. Tor tonu przechodzi na niego poprawnie.

**Krok 2 — rozdział element/przerwa: rzut na nośną kontra energia** (02.12;
czyste nagrania: kluczownik qso2, qso5, ręka cq, kkb, qso6; szum pasma IC-7300
3566 i 7025 kHz jak w `tools/zaszum`; prawda z obwiedni czystego sygnału,
odcinki pocięte na sloty 1 u; pasmo podstawowe z filtrem ±150 Hz, środek
slotu bez 15% brzegów; amplituda, faza i poprawka częstotliwości z elementów
w ±1,5 s z innych odcinków). Błąd zrównoważony przy najlepszym progu:

| S/N | energia | rzut na nośną (odniesienie z energii) | rzut na nośną (odniesienie z prawdy) |
|---|---|---|---|
| −6 dB | 30,3% | 9,3% | 5,1% |
| −3 dB | 16,2% | 2,5% | 1,6% |
| 0 dB | 4,3% | 0,8% | 0,7% |
| +3, +6, +10 dB | 0,7 / 0,4 / 0,4% | 0,6 / 0,5 / 0,5% | 0,6 / 0,5 / 0,5% |

Przerwy 1 u wzięte za element przy progu łapiącym 95% elementów, −3 dB:
energia 38,8%, rzut (odniesienie z energii) 9,4%. Przy S/N <= 0 dB rzut na
nośną 4–6 razy rzadziej się myli; od +3 dB bez różnicy. Zastrzeżenia: tor
lokalny ma fazę ciągłą w 98–100% elementów (antena 68%); porównanie slotów,
nie całego dekodera (sieć + Viterbi korzysta z kontekstu). 9A170TESLA
(~13 dB) to inny przypadek — szpilki odpadają już przez porównanie z amplitudą
stacji (8–13 dB słabsze); konstelacja daje to razem z fazą. Pierwsza wersja
pomiaru: jedno nagranie (kluczownik qso6_nowy) z prawdą pociętą źle
(u 13 ms zamiast ~100) — wyłączone.

**Krok 3a — generator z kanałem fazy** (02.12, commit 871aa81,
`radio.kanal_fazy`, zakresy w `dsp/konstelacja.py`). Bez kanału fazy zbiór
był ZA MAŁO spójny, nie za bardzo: dryf tonu ±8 Hz na nadanie (w klipie 4 s
do 2 Hz/s) sam zbijał spójność do 59,7% (bez dryfu i przydźwięku 100%), cały
generator 52,9% — antena 68%. Dodane: nadajniki bez ciągłej fazy (losowa
faza od każdego wciśnięcia klucza, 15% nadań), rozmycie Dopplera/Rice
(0,02–1 Hz, 5% flutter 2–10 Hz, K 0–20 dB), zmiana stacji w przerwie słów
(30%: ±30 Hz, −10..+6 dB) i dryf ×0,25. Pomiar (klipy 12 s, S/N 15–25 dB,
80 klipów): dryf ×0,125 / ×0,25 przy resecie 0,15 / 0,25 — 69,8 / 62,5 /
68,0 / 60,3%; wybrane ×0,25 i 0,15 (68,0%, jak antena). Stare zbiory bit
w bit (md5 klipu przed i po zmianie: 66b48aa5…), kanał fazy działa tylko
przez klucz `FAZA` w zakresach.

**Krok 3b — front-end I/Q** (02.12, `konstelacja.ramki_iq`). Ramki co 5 ms
jak sieć zboczy (ramka i = próbka i·40). Sygnał analityczny przesunięty
o 750 Hz, filtr ±80 Hz; co 50 ramek (0,25 s) nośna z widma g·|u|·u w oknie
Hanninga ±1,5 s, szczyt w ±8 Hz daje częstotliwość i fazę — waga |u| ciągnie
odniesienie ku elementom, bez prawdy i bez dekodera. Kanały: I, Q (obrót
do nośnej / amplituda stacji), M = |u|/A, C (spójność w oknie), R (S/N okna,
dB/30). Amplituda stacji: RMS górnych 30% |u| w oknie, szum: dolnych 30%.
Czas: 2 min audio w 0,2 s.

Sprawdzenie na mieszankach kroku 2 (te same nagrania i szum, sloty z prawdy,
odniesienie WYŁĄCZNIE z front-endu): błąd zrównoważony energia M² / rzut I

| S/N | energia M² | rzut I | przerwy 1 u za element (próg 95% elementów): E / I | mediana C |
|---|---|---|---|---|
| −6 dB | 17,6% | 5,1% | 50,1 / 5,4% | 0,48 |
| −3 dB | 7,0% | 1,5% | 10,1 / 1,8% | 0,61 |
| 0 dB | 1,5% | 0,6% | 1,3 / 1,3% | 0,73 |
| +3 / +6 / +10 dB | 0,5 / 0,4 / 0,3% | 0,5 / 0,4 / 0,4% | — | 0,83 / 0,90 / 0,96 |

Front-end bez prawdy dorównuje odniesieniu z prawdy z kroku 2 (−6 dB: 5,1%).
Energia też zyskała względem kroku 2 (30,3 → 17,6% przy −6 dB) — to filtr
±80 zamiast ±150 Hz; przewaga rzutu zostaje 3–5 razy przy S/N <= −3 dB.

9A170TESLA (zgłoszenie 01.12, odcinki szpilek z Viterbiego, średnia po
odcinku): 458,455 s — I +0,10, |z| 0,20∠+59°; 165,715 s — I −0,01,
|z| 0,27∠−91°; sieć zboczy dała im P 0,65 i 0,68. Przerwy stacji: I mediana
0,00, 90% < 0,11; kropki: mediana 0,77, ale 7–10% odcinków „K1" ma I tak
niskie jak szpilki — tu nie ma prawdy, część z nich to zapewne te same
przekłamania albo zaniki. Pojedyncza ramka (maksimum M) szpilek nie
odróżnia (I 0,5–0,6) — rozstrzyga uśrednianie po odcinku, sieć musi widzieć
kontekst.

Klipy generatora (40 klipów 12 s na punkt, ramki ≥ 2 od zbocza, średnia
z 3 ramek): błąd ramek E / I — konstelacja: −6 dB 37,8 / 29,2%, −3 dB 30,4 /
22,5%, 0 dB 22,0 / 16,4%, +10 dB 7,0 / 6,7%; bez kanału fazy (zbocza_6):
−3 dB 28,6 / 19,2%. Zbiór jest trudniejszy niż mieszanki (QRM, tłok, zaniki,
negatywy); kanał fazy zjada część przewagi rzutu — tak jak antena.

**Dalej.** Krok 3c: zbiór i format klipów (dłuższe niż 4 s, z przerwami
słów; kalibracja spójności sprawdzona jeszcze raz na tej długości), sieć
Conv1D (DPU) na kanałach I/Q, pomiar jak zwykle: zbiór testowy, halucynacje,
zgłoszenia MMX, TESLA i HS0ZRU.

**Gdzie mieszka.** `dsp/konstelacja.py` (zakresy, `ramki_iq`),
`dsp/radio.py` (`kanal_fazy`, `DRYF_SKALA`); pomiary w scratchpadzie
(tesla_*.py, gamma_*.py, faza.py, konst.py, spojnosc2.py, krok2b.py,
gen_kal.py, krok_fe.py, tesla_fe.py, gen_fe.py).

### Konstelacja — krok 3c: zbiór 7 i sieć z wejściem I/Q (02–03.12)

**Co.** Zbiór 7 (`--wersja 7`, `KO.klip_konst`): klip 6 s z tekstem
w słowach (nadanie dłuższe niż klip), zakresy zboczy_6 + kanał fazy, sieć
widzi środkowe 512 ramek, trzecie wejście — ramki I/Q [512, 1, 5] (float16,
±4). 3 × 80 000 klipów (2,9 GB na część, ~1000 s generowania na część).
Dwie sieci na TYCH SAMYCH danych: `runs/zbocza_7` (gałąź I/Q: Conv2D (5,1)
32/64/64, Concatenate z gałęziami zboczy_5; 1,10 mln parametrów) i kontrola
`runs/zbocza_7b` (`--bez-iq`, architektura zboczy_5). Bieg
`tools/bieg_konstelacji.sh`, log `out/zbocza/bieg_7.log`. Trening: 7 —
18 epok, najlepsza 13 (val_loss 0,0957), 18 min/epokę; 7b — 20 epok,
najlepsza 16 (0,1042).

**Wynik** (pomiar standardowy jak gamma_zbior/gamma_rap, bramka taktu jak
w programie; negatywy spoza treningu w zn/min):

| | zboczy_5 | 7b (dane, bez I/Q) | 7 (z I/Q) |
|---|---|---|---|
| zbiór testowy: całe pliki / okna 20 s | 1384 / 1289 | 1325 / 1233 | 1370 / 1276 |
| tester_viterbi (z 1659) | 1520 | 1465 | 1502 |
| nośna IC-7300 | 0,71 | 3,33 | **0,00** |
| AM (Kiwi) | 4,75 | 1,19 | **0,19** |
| SSB (Kiwi) | 1,90 | 0,00 | 0,00 |
| pokój, mikrofon | 0,94 | 0,00 | 0,06 |
| zgłoszenia SQ2MMX, znane słowa | 2602 | 2535 | **2717** |
| — 9A170TESLA (01.12 17:46) | 94 | 92 | 114 |
| — HS0ZRU (02.12, dwa raporty) | 31 + 9 | 35 + 13 | 45 + 19 |

7 − 7b to zysk z konstelacji: +45 słów testu, +182 słowa zgłoszeń, nośna
i AM do zera. 7b − 5 to same dane (kanał fazy, klipy 6 s): mniej halucynacji
na mowie i pokoju, ale GORZEJ na słowach (−59) i na nośnej — dane same nie
pomagają, pomaga sieć, która widzi fazę. Syntetyk (`ocen --konst`, S/N
−3..3 dB): pominięte 28,7 / 28,8 / 26,3%, fałszywe 23,9 / 21,8 / 20,0% —
różnice małe, zysk widać dopiero na antenie.

9A170TESLA: przekłamanie „9A170DSLA” 2 → 1 razy, odcinków z „TESLA”/„170T”
21 → 24 (okna 20 s obcinają brzegi — stąd „A170TESL”). HS0ZRU: pełny znak
1 → 3, odcinków z „HS0”/„ZRU” 5 → 14.

**Słabe miejsca.**
- Zbiór testowy −14 słów: dwa pliki (Nagrywanie (6), OK1FPS 7028)
  bramka taktu odrzuca w całości, SN0FMT_c przycina z 62 do 22% czasu.
  Sieć nie dowierza tam czystej, stałej stacji: P pod kluczem (ramki, gdzie
  zboczy_5 > 0,5) — zboczy_5 1,00 / 1,00 / 1,00, zboczy_6 0,81 / 0,69 /
  0,39, 7b 0,86 / 0,24 / 0,14, 7 0,56 / 0,31 / 0,28 — przy spójności pod
  kluczem 0,82 / 0,87 / 0,61, S/N 19–31 dB, nośnej na 750 Hz ±0,5 Hz. To
  nie I/Q (7b bez I/Q gorsza) — sieci słabną na takich stacjach od zbioru
  6 (negatywy), zbiór 7 to pogłębił. Sprawdzone i ODRZUCONE 03.12:
  niska spójność (pierwsza wersja tego wpisu: „C średnio 0,27” — średnia
  po całym pliku, który jest prawie samym szumem; pod kluczem C wysokie;
  rozmycie Dopplera w generatorze nie zbija C poniżej 0,58); M i I poza
  rozkładem (pod kluczem 0,9–1, jak w zbiorze); rzadkie kluczowanie
  (zboczy_7 na klipach z jednym słowem 1–4 znaków gubi 2,5% ramek klucza,
  tyle co na gęstych). Przyczyna NIEZNANA.
- BEZ bramki (`tools.halucynacje`, liczy bez niej) nośna daje 50,6 zn/min
  (zboczy_5: 17,4, 7b: 21,5): wszystkie trzy sieci migoczą na stałej
  nośnej, zboczy_7 niżej (mediana P 0,29), ale gęściej. W programie bramka
  to łapie (0,00), ale to bramka, nie sieć.
- Pomiar zbioru testowego MUSI brać ton z opisu (`civ.ton_z_opisu`, jak
  tester_viterbi i `out/p_cache/cw.npz`): bez tego tor tonu w 7 plikach QRM
  i qso6_nowy łapie obcą stację, wynik zboczy_5 spadał 1384 → 1337.
- `ocen` z I/Q dopisywał ramki I/Q także dla klipów spoza przedziału S/N
  (1905 kontra 150) — poprawione 03.12, przebieg zboczy_7 policzony ponownie.

**Dalej.** zboczy_7 jest lepsza na antenie, ale nie wchodzi jeszcze do
programu: SiecNumpy i aplikacja nie mają trzeciego wejścia, front-end I/Q
na żywo (bufor 1,5 s nośnej) do zrobienia; DPU — gałąź I/Q to Conv2D (5,1),
powinna przejść, niesprawdzone. Przed tym: niska spójność w zbiorze
(Nagrywanie (6)) i nośna bez bramki — negatyw „stała nośna” w zbiorze.

**Gdzie mieszka.** `dsp/konstelacja.py` (`klip_konst`, `tekst_klipu`,
`wejscie_iq`), `dsp/zbocza.py` (`przebieg_sieci` z trzema wejściami),
`tools/zbocza_trening.py` (`--wersja 7`, `model_konst`, `--bez-iq`,
`ocen --konst`), `tools/bieg_konstelacji.sh`; pomiar standardowy
w scratchpadzie (`ocena_modelu.py`, `diag_z7.py`), wyniki
`out/zbocza/bieg_7.log`, `out/viterbi_zbocza_7*.txt`,
`out/halucynacje_zbocza_7*_test.*`, `runs/zbocza_7*/log.csv`.

### Konstelacja — zbiór 8: stała nośna na tonie jako negatyw (03.12, noc)

**Po co.** Zera halucynacji zboczy_7 na nośnej daje bramka taktu, nie sieć:
bez bramki 50,6 zn/min na nośnej IC-7300 (zboczy_5 17,4). Generator znał
stałą nośną tylko OBOK tonu (QRM 60–200 Hz dalej). Operator 03.12: zera
mają być zasługą sieci.

**Co.** `negatywy.nosna`: stała nośna z wolnymi zanikami (Rice K 3–20 dB,
0,02–0,5 Hz — gładkie, bez zboczy klucza), dryf do ±3 Hz w klipie, faza
ciągła. W klipie pustym na tonie ±6 Hz (założenie: odczyt sprowadza nośną
do 750 — FAŁSZYWE dla samej nośnej, patrz wynik niżej; front-end szuka
±8 Hz — przy ±15 Hz część nośnych wypadała z okna, C 0,01),
w klipie ze stacją 30–200 Hz obok (nośna na tonie stacji zasłoniłaby klucz,
etykieta byłaby sprzeczna). `ZAKRESY_KONST_8`: zbiór 7 + waga „nosna” 0,25
(7,5% klipów). Zbiory 6 i 7 bit w bit (md5 12 klipów każdego, stary kod
z commita c78410f z tym samym probki/szum). Bieg:
`tools/bieg_konstelacji.sh 80000 20 3 8`, log `out/zbocza/bieg_8.log`,
sieć `runs/zbocza_8`.

**Ryzyko.** Sieci słabną na czystych stacjach IC-7300 od negatywów (wpis
wyżej); nośna na tonie to negatyw najbardziej do nich podobny. Pomiar rano:
oprócz zwykłego — P pod kluczem w Nagrywanie (6), OK1FPS 7028, SN0FMT_c.

**Wynik (04.12).** Trening: 19 epok, najlepsza 14 (val_loss 0,0888 —
na innym zbiorze walidacyjnym niż 7, nie porównywać). Pomiar standardowy
(bramka taktu jak w programie):

| | zboczy_5 | 7 | 8 |
|---|---|---|---|
| zbiór testowy: całe pliki / okna 20 s | 1384 / 1289 | 1370 / 1276 | 1379 / 1283 |
| — plików odrzuconych w całości przez bramkę | 0 | 2 | 0 |
| tester_viterbi (z 1659) | 1520 | 1502 | 1507 |
| nośna / AM / SSB / pokój (zn/min) | 0,71 / 4,75 / 1,90 / 0,94 | 0 / 0,19 / 0 / 0,06 | 0 / 0,44 / 0 / 0,18 |
| BEZ bramki: nośna / AM / SSB / pokój | 17,4 / 35,6 / 29,9 / 29,6 | 50,6 / 12,7 / 2,2 / 2,4 | 30,4 / 10,8 / 3,5 / 5,2 |
| zgłoszenia SQ2MMX, znane słowa | 2602 | **2717** | 2450 |
| — 9A170TESLA / HS0ZRU | 94 / 31 + 9 | 114 / 45 + 19 | 96 / 36 + 17 |
| syntetyk −3..3 dB: pominięte / fałszywe | 28,7 / 23,9% | 26,3 / 20,0% | 24,5 / 21,7% |

P pod kluczem w czystych stacjach IC-7300 (mediana, ramki gdzie zboczy_5
> 0,5) — Nagrywanie (6) / OK1FPS 7028 / SN0FMT_c: 7 0,56 / 0,31 / 0,28,
8 **1,00 / 0,96 / 0,51**. Obawa z „Ryzyka” się nie sprawdziła — przeciwnie.
Czy to zasługa negatywu, czy rozrzut treningu, nie wiadomo (jeden bieg).

Ale zgłoszenia −267 słów: strata w 32 nagraniach (−285), zysk w 6 (+18) —
równo, nie jedno złe nagranie. Sieć 8 ostrożniejsza na słabych sygnałach
z anteny. **zboczy_7 zostaje najlepszą siecią na raporty; 8 nie zastępuje 7.**

**Czemu nośna bez bramki nadal 30 zn/min** (`scratchpad/nosna8.py`,
`nosna_widmo.py`): sieć 8 na nagraniu nośnej z wyzerowanym I/Q daje P ≈ 0
(pct99 0,01–0,08); z prawdziwym I/Q P > 0,5 w 31–35% ramek. Kanały I/Q
nagrania: C średnio 0,11, M 0,68 ± 0,27 z prążkami 2–11 Hz; nośna
z generatora po tym samym `odczyt.przygotuj`: C 0,42, M 0,88 ± 0,1, P > 0,5
w 2–3% ramek. Przyczyna — FRONT-END, nie sieć: `tune.track_tone`
świadomie odsiewa stałą nośną (kontrast kluczowania), więc przy SAMEJ
nośnej tor błądzi po szumie (mediana 746–748 Hz, nośna stoi na 766 Hz),
a `retune` ciągnie nośną za błądzącym torem — moc w ±1 Hz wokół szczytu
0,81 przed, 0,14–0,22 po. Sieć widzi rozmazany, wahający się sygnał
16–30 Hz od 750, nie nośną „na tonie” z generatora. Generator klipów
nie przechodzi przez tor tonu — tego obrazu w treningu nie ma.

**Dalej (propozycja, nie zrobione).** Albo (a) `retune` bez toru, gdy tor
nie znalazł kluczowanej stacji (zamiast śledzić szum) — dotyka całego
odczytu, wymaga test_tonu i zbioru testowego; albo (b) negatyw „nośna” w
generatorze przepuszczony przez `track_tone` + `retune` jak w odczycie.
(a) usuwa przyczynę; (b) uczy sieć skutku. Bramka taktu i tak to dziś
łapie (0,00 zn/min w programie).

**Gdzie mieszka.** `dsp/negatywy.nosna`, `KO.ZAKRESY_KONST_8`,
`tools/bieg_konstelacji.sh … 8`; wyniki `out/zbocza/bieg_8.log`,
`out/zbocza/ocen_konst_zbocza_8.txt`, `out/viterbi_zbocza_8.txt`,
`out/halucynacje_zbocza_8_test.*`, `runs/zbocza_8/log.csv`. Zbiór 8
zostaje jako wersja (P pod kluczem i syntetyk lepsze — materiał do
wariantu (b)); sieć 8 nie idzie do programu.

### Tor tonu przy samej nośnej: bramka wybitności (04.12, cofnięta 05.12)

**Objaw.** Sieci czytały znaki na stałej nośnej IC-7300 bez bramki taktu
(zboczy_7 50,6 zn/min, zboczy_8 30,4) mimo nośnej w zbiorze 8 (wpis wyżej).

**Przyczyna.** `tune.track_tone` świadomie odsiewa niekluczowaną nośną,
więc przy samej nośnej wybiera garby szumu (mediana toru 741–778 Hz przy
nośnej 766 Hz). `retune` ciągnie nośną za błądzącym torem (5 s mediany nie
wystarcza): moc w ±1 Hz wokół szczytu z 0,81 spada do 0,14–0,30. Sieć dostaje
falujący sygnał 16–30 Hz od 750 Hz.

**Co.** Bramka wybitności w torze (`dsp/tune.py`, `KL_WYBITNY_DB` 8 dB,
`_trzymaj`):
- Chwila toru liczy się jako „ze stacją”, gdy któryś kandydat wystaje ponad
  OBIE strony pierścienia 15–40 Hz.
- Poza takimi chwilami tor trzyma medianę z ostatnich 10 s chwil ze stacją.
- W pliku bez żadnej takiej chwili tor bierze medianę całego toru.
- Wybór kandydata zostaje bez zmian.

Wynik bez sieci (`scratchpad/wyb_proto.py`, `tor_stat.py`):
- Nośna po `przygotuj`: moc w ±1 Hz 0,14–0,30 → 0,54–0,81. W 12 z 13 plików
  nie ma ani jednej chwili z wybitnym kandydatem.
- test_tonu 92,2% bit w bit, bo syntetyczne stacje są wybitne cały czas.
- Stacje z `probki/`, `zaszumione_real` i `qrm`: ton bez zmian (do ±3 Hz),
  z wyjątkiem Nagrywanie (6–8), DP75HSC (760 → 736 Hz) i OK1FPS
  (772 → 790 Hz) — mediana toru, gdy plik jest w większości szumem.

**Po drodze (dwie odrzucone wersje, oba błędy zmierzone):**
- Kryterium „tor lokalnie stabilny” nie rozdziela: na nośnej 48–59%
  „stabilnych” chwil. Estymata pochodzi z okna 6 s, więc tor jest schodkowy
  także na szumie.
- Bramka na LIŚCIE kandydatów (tylko wybitni mogą wygrać):
  - Wersja z niższą stroną pierścienia, jak przy tonie z radia: wybitne
    wychodzą krawędzie filtra odbiornika (650/865 Hz), bo po jednej stronie
    jest cisza za filtrem.
  - Wersja z obiema stronami: Nagrywanie (6–8) tracą stację. AGC IC-7300
    pompuje całe pasmo filtra (góra ok. 55 dB i kontrast ok. 10 dB w 650–850 Hz),
    F5OHS ma wybitność 0–1 dB, a tor zostaje na pierwszym wybitnym prążku.
- Trzymanie OSTATNIEJ estymaty zamroziło chwilowy skok 816 Hz.
- Bramka na liście kandydatów dawała w test_tonu 93,3% (zysk w „nic” i
  „nośna”), ale prawdziwe nagrania przeważyły.

**Wynik nocy 04/05.12 — bramka COFNIĘTA.** Pomiar z `tools/bieg_toru.sh`
(commit 01f28f2): warianty a0 (chwila ze stacją obejmuje tylko siebie) i a6
(±6 s) kontra „stary” (P z 03–04.12). Całość: `out/tor/PODSUMOWANIE.txt`.

| | z7 stary | z7 a0 | z7 a6 | z5 stary | z5 a0 | z5 a6 |
|---|---|---|---|---|---|---|
| zbiór testowy: całe / okna | 1370/1276 | 1372/1278 | 1370/1276 | 1384/1289 | 1384/1289 | 1384/1289 |
| nośna zn/min (bez bramki taktu) | 0,00 (51,4) | 5,71 (57,4) | 5,71 (57,4) | 0,71 (20,2) | 0,32 (35,2) | 0,32 (33,5) |
| AM | 0,19 (11,3) | 0,23 (11,2) | 0,37 (11,1) | 4,75 (31,5) | 2,98 (29,2) | 3,75 (31,5) |
| SSB | 0,00 (2,0) | 0,00 (1,7) | 0,00 (2,0) | 1,90 (25,5) | 4,40 (19,4) | 2,80 (19,0) |
| pokój | 0,06 (1,7) | 0,76 (4,7) | 0,76 (2,7) | 0,94 (23,0) | 0,00 (12,3) | 0,00 (12,8) |
| zgłoszenia SQ2MMX | 2717 | 2745 | 2720 | 2602 | 2606 | 2594 |
| tester_viterbi (z 1659) | 1502 | 1503 | 1502 | 1520 | 1519 | 1520 |
| halucynacje nośna (narzędzie) | 50,6 | 52,1 | 52,8 | 17,4 | 22,8 | 22,1 |

test_tonu 92,2% we wszystkich wariantach; P pod kluczem w czystych stacjach
IC-7300 bez zmian.

- Cel chybiony: nośna bez bramki taktu na zboczy_7 51,4 → 57,4 zn/min, a z
  bramką taktu 0,00 → 5,71 — na sieci, która idzie do programu, gorzej.
- Stacje: różnice w granicach szumu pomiaru (zgłoszenia ±1%, tester ±1,
  TESLA 114 → 107 przy a0). Nic, co by uzasadniało zmianę toru.
- Na zboczy_5 nośna i pokój lepiej, SSB gorzej — sieć do wymiany, nie liczy się.

**Wniosek.** Tor naprawdę trzyma nośną (moc w ±1 Hz 0,54–0,81), a sieć czyta
ją dalej, więc hipoteza „rozmazanie przez retune = halucynacje” jest
OBALONA. Rozmazanie było, ale nie ono karmi sieć. Hipoteza „nośna poza oknem I/Q ±8 Hz” —
sprawdzona niżej (05.12): potwierdzona tylko częściowo.

**Nośna przesunięta stałym retune (05.12).** 13 plików `ic7300_nosna`:
ton nośnej z FFT całego pliku (760,7–766,3 Hz), retune stałym torem tak,
by stała na zadanym tonie (reszta jak `przygotuj`). Sieć zboczy_7, ta sama
z wyzerowanym I/Q i zboczy_5 (bez I/Q). Znaki/min z bramką taktu (bez niej):

| nośna na | zwykły front | 740 | 750 | 754 | 758 | 762 | 770 |
|---|---|---|---|---|---|---|---|
| zboczy_7 | 0,00 (51,7) | 0,00 (57,1) | 2,54 (38,1) | 2,30 (40,1) | 0,00 (27,6) | 0,00 (57,1) | 0,00 (57,0) |
| zboczy_7, I/Q = 0 | 1,43 (18,8) | 0,00 (0,5) | 0,00 (3,0) | 0,00 (1,3) | 0,00 (0,2) | 0,00 (0,5) | 1,59 (28,2) |
| zboczy_5 | 0,71 (20,2) | 0,24 (3,2) | 0,24 (1,6) | 0,63 (1,3) | 0,32 (2,2) | 0,56 (4,4) | 2,62 (39,6) |

- Spójność I/Q (kanał C, mediana): w oknie 750–758 Hz 0,94 (jeden plik 0,82),
  poza nim 0,11–0,17 — okno ±8 Hz działa, jak opisano.
- Zwykły front stawia nośną na 721–786 Hz (szczyt po `przygotuj`), czyli
  zwykle poza oknem I/Q i często poza ±12 Hz.
- Część obrazowa zboczy_7 (I/Q = 0) ostrej nośnej w ±12 Hz od 750 prawie nie
  czyta (0,2–3 zn/min); od +20 Hz czyta (28). zboczy_5 widzi w niej długi
  ton (P > 0,5 przez 90% czasu, mediana P 0,83–0,90), znaków mało.
- **Halucynacje zboczy_7 robi wejście I/Q**: z nim ostra nośna daje 28–40
  zn/min w oknie i 57 poza nim; bez niego 0,2–3. Nośna w oknie zmniejsza
  szkodę o 30–50%, ale jej nie usuwa, a z bramką taktu jest nawet gorzej
  (2,5 zamiast 0).

Wniosek: samo ustawienie nośnej na 750 Hz w froncie nie naprawi zboczy_7.
Pomogłoby sieci bez I/Q (zboczy_5: 20,2 → 1,6 zn/min bez bramki taktu).
Gałąź I/Q nie nauczyła się, że stała, spójna nośna bez modulacji to nie
kluczowanie (zbiór 8 dał nośną w treningu — zboczy_8 bez bramki 30,4, też
za dużo). Skrypt: scratchpad sesji 05.12, `nosna_przes.py`.

**Krok 0 pod zmianę wejścia I/Q: zboczy_8 na przesuniętej nośnej (05.12).**
Zbiór 8 uczył nośnej DOKŁADNIE na tonie (`negatywy.nosna`, generator bez
toru tonu), czyli zawsze w oknie I/Q. Ten sam pomiar, sieć zboczy_8:

| nośna na | zwykły front | 740 | 750 | 754 | 758 | 762 | 770 |
|---|---|---|---|---|---|---|---|
| zboczy_8 | 0,00 (45,9) | 0,00 (26,5) | 0,24 (6,3) | 0,00 (5,6) | 0,00 (3,7) | 0,00 (25,3) | 2,54 (63,2) |
| mediana P | 0,37 | 0,23 | 0,08 | 0,09 | 0,07 | 0,21 | 0,58 |

- W oknie I/Q (750–758) zboczy_8 nośnej prawie nie czyta: 3,7–6,3 zn/min bez
  bramki taktu (zboczy_7 tamże 28–40). Poza oknem 25–63, przy zwykłym froncie 46.
  Hipoteza się trzyma: trening na nośnej działa, ale tylko tam, gdzie front
  stawia ją w oknie — a prawdziwy front stawia ją na 721–786 Hz.
- zboczy_8 z wyzerowanym I/Q daje P = 0 wszędzie (bez I/Q nie widzi niczego),
  więc kontrola „bez I/Q” na tej sieci nic nie mówi.
- 45,9 przy zwykłym froncie to więcej niż 30,4 z narzędzia halucynacje
  (03.12) — inne cięcie na kawałki i odczyt okien jak w programie; porównywać
  w obrębie jednej tabeli.

Dalej: szukanie nośnej dwustopniowe w `ramki_iq` (±8 Hz, a gdy C małe —
stała, spójna składowa w ±60 Hz), najpierw bez treningu na zboczy_8.

### Wejście I/Q: drugi stopień szukania nośnej i zbiór 9 (05.12)

**Objaw.** Nośna IC-7300 bez stacji: zboczy_8 czyta ją 46 zn/min bez bramki
taktu, choć uczyła się na niej (krok 0 wyżej: w oknie I/Q tylko 3,7–6,3).

**Przyczyna.** Dwie, obie zmierzone:
- Okno I/Q ±8 Hz. Prawdziwy front stawia nośną na 721–786 Hz, więc I/Q
  wygląda jak szum (C 0,11–0,17).
- Zbiór 8 uczył nośnej na ±6 Hz od tonu i bez pływania (fałszywe założenie
  „odczyt sprowadza ją do 750”). Po zwykłym froncie nośna (114 odcinków 6 s,
  `scratchpad/plyw.py`) ma |przesunięcie| od 750 Hz z medianą 20 Hz (p95 34)
  i rozrzut w odcinku z medianą 20 Hz, |df/dt| p90 1–5 Hz/s.

**Co — krok 1, I/Q bez treningu** (`dsp/konstelacja.py`, `NOSNA_*`):
- Gdy w ±8 Hz nic spójnego (C < 0,5), a blok jest stały (R ≤ 12 dB),
  szukanie składowej w ±60 Hz.
- Kluczowana obca stacja ma R wysokie i zostaje szumem, jak dotąd.

Progi z rozkładów bloków (`scratchpad/stat_iq.py`):
- Stacje ze zbioru testowego: C w oknie mediana 0,88, R p25 13 dB.
- Nośna: R 7,7–11,5 dB (p5–p95). Nie bliskie 0, jak zakładałem — w paśmie
  ±80 Hz jest dużo szumu. Sam szum ma ~11 dB.
- Drugi stopień zmienia 1% bloków stacji, 86% bloków nośnej, ≤ 0,6% AM/SSB
  i 70% pokoju (stały ton w pokoju — pokazany jako nośna, czyli negatyw).

Zboczy_8 bez treningu (pomiar standardowy, negatywy), zn/min z bramką taktu
(bez bramki):

| | z8 stare I/Q | z8 nowe I/Q | z7 nowe I/Q (stare: 0,00 (51,4), pokój 0,06 (1,7)) |
|---|---|---|---|
| nośna | 0,00 (45,9) | 0,00 (31,3) | 1,51 (41,6) |
| AM | 0,44 (10,0) | 0,44 (10,1) | 0,54 (11,5) |
| SSB | 0,00 (2,2) | 0,00 (2,2) | 0,00 (1,4) |
| pokój | 0,18 (3,8) | 0,03 (1,8) | 0,00 (0,5) |

Nośna przesunięta stałym retune, zboczy_8 z nowym I/Q (C 0,94 wszędzie):
- 740 i 762 Hz: 2,7 i 2,3 zn/min bez bramki taktu (stare I/Q 26,5 i 25,3).
  Drugi stopień działa.
- 770 Hz: 19,6. Hipoteza: tu już obraz mel — zbiór 8 pokazywał nośną tylko
  przy 750.
- Front z cofniętą bramką wybitności (nośna stoi ostro na ~769 Hz): 14,0.
- Zwykły front: C 0,73–0,76, bo nośna pływa za torem; zostaje 31.

**Krok 2 — zbiór 9** (`ZAKRESY_KONST_9`, `negatywy.nosna(plyw_hz)`):
- Nośna bez stacji ±35 Hz od tonu.
- Pływa: gładki przebieg, węzły co 3–10 s, amplituda do 12 Hz. Pierwsza
  wersja miała węzły co 2 s, co dawało do 12 Hz/s i C w I/Q z medianą 0,62.
  Po poprawce mediana C klipów z nośną wynosi 0,71 (p10 0,34, p90 0,93);
  prawdziwe pliki mają 0,73–0,76.
- Waga nośnej 0,25, jak w 8 — jedna zmiana naraz.
- I/Q z drugim stopniem: `NOSNA_SZEROKO_HZ = 60` domyślnie, bo trening
  i odczyt muszą liczyć I/Q tak samo. Program (zboczy_5, bez I/Q) bez zmian.

Test generatora (`scratchpad/test_z9.py`, 500 klipów, kod z HEAD obok):
zbiór 8 bit w bit w X, X2, K i NEG; I/Q różni się w 5,8% klipów, to drugi
stopień. Pierwsze porównanie wyszło „wszystko różne”, bo kopia HEAD nie
miała `probki/szum` (prawdziwy szum, ścieżka względem ROOT) — przy
porównaniu generatora kopia musi widzieć `probki`.

Nie sprawdzone: trening na pliku zbioru 9. Format jest taki sam jak w zbiorze 8;
karta była zajęta pomiarem.

**Noc 05/06.12:** `wsl -u root -- bash tools/bieg_konstelacji.sh 80000 20 3 9`,
czyli runs/zbocza_9, a na końcu pomiar standardowy (`out/zbocza/pomiar_z9.txt`).
Pełny pomiar stacji z nowym I/Q dla z8 i z7 (zbiór testowy, zgłoszenia,
tester, halucynacje) liczy się 05.12 po południu — porównanie rano.

**Gdzie mieszka.**
- `dsp/konstelacja.py`: `NOSNA_SZEROKO_HZ`, `NOSNA_C`, `NOSNA_R_DB`,
  `ZAKRESY_KONST_9`.
- `dsp/negatywy.py`: `nosna(plyw_hz)`, `nosna_obok_hz` i `nosna_plyw_hz`
  w parametrach negatywów.
- `tools/zbocza_trening.py` (`--wersja 9`), `tools/bieg_konstelacji.sh`.

### CRLF w skrypcie nocy (05.12)

**Objaw.** `wsl -u root -- bash tools/bieg_konstelacji.sh 80000 20 3 9`:
`line 21: $'': command not found`, `syntax error near unexpected token $'do'`.
Noc nie ruszyła.

**Przyczyna.** Skrypt dopisany Pythonem na Windows (`Path.write_text`):
tryb tekstowy zamienia `
` na CRLF. W gicie było LF (`.gitattributes`:
`*.sh eol=lf`), w kopii roboczej CRLF. `bash -n` w Git Bash przeszedł, bo
Git Bash znosi ``.

**Co pomogło.** Plik przywrócony z gita (`rm` + `git checkout`), składnia
sprawdzona `wsl -u root -- bash -n`. Pułapka dopisana w CLAUDE.md.

**Gdzie mieszka.**
- `dsp/tune.py` wrócił do stanu sprzed 01f28f2 (bez `KL_WYBITNY_*`,
  `_trzymaj`). `tools/wariant_toru.py` i `tools/bieg_toru.sh` usunięte —
  są w historii gita (01f28f2), gdyby trzeba było powtórzyć porównanie.
- `tools/pomiar_standardowy.py` zostaje: pomiar z tabel HISTORII, do 04.12
  w scratchpadzie sesji (z7: 1370/1276, 2717; z5: 1384/1289, 2602),
  ze znakami/min bez bramki taktu.
- Wyniki: `out/tor/` (podsumowanie, pomiary, tester, halucynacje, log).

### Zbiór 9: wynik nocy 05/06.12 i pełny pomiar kroku 1

**Noc.** `bieg_konstelacji.sh 80000 20 3 9`, 14:00–22:21. Trening stanął
sam po 19 epokach, najlepsza epoka 13 (val_loss 0,0916; z8 0,0888 na
łatwiejszej walidacji). Pomiar kroku 1 dla z8 i z7 z nowym I/Q policzony
po nocy (22:23–00:29). Wyniki: `out/zbocza/bieg_9.log`,
`out/zbocza/pomiar_z9.txt`, `out/zbocza/pomiar_krok1_iq.txt`.

Wszystkie kolumny z drugim stopniem szukania nośnej, poza „z8 stare I/Q”.
Negatywy z `pomiar_standardowy`: znaki/min z bramką taktu (bez bramki).

| | z7 | z8 stare I/Q | z8 | **z9** |
|---|---|---|---|---|
| nośna IC-7300 | 1,51 (41,6) | 0,00 (45,9) | 0,00 (31,3) | 0,24 (**18,3**) |
| kiwi_am | 0,54 (11,5) | 0,44 (10,0) | 0,44 (10,1) | 0,33 (11,9) |
| kiwi_ssb | 0,00 (1,4) | 0,00 (2,2) | 0,00 (2,2) | 0,00 (1,6) |
| mikrofon w pokoju | 0,00 (0,5) | 0,18 (3,8) | 0,03 (1,8) | 0,00 (**8,4**) |
| zbiór testowy, całe / okna 20 s | 1368/1274 | 1379/1283 | 1379/1283 | 1371/1276 |
| zgłoszenia SQ2MMX, znane słowa | **2721** | 2448 | 2452 | 2559 |
| tester, Viterbi | 1502 | 1507 | 1507 | 1503 |
| `halucynacje`: nośna / pokój zn/min | 43,6 / 1,1 | 30,3 / 5,2 | 29,1 / 3,3 | 27,6 / 11,9 |

**Wniosek.**
- Zbiór 9 zmniejsza czytanie nośnej bez bramki taktu o 40% (31,3 → 18,3
  przy tym samym I/Q), ale go nie usuwa. Z bramką taktu z8 trzymał zero,
  z9 nie (0,24).
- Za to z9 czyta szum pokoju bez bramki 4–5 razy częściej niż z8
  (8,4 wobec 1,8). Hipoteza, niesprawdzona: negatyw z nośną daleko od
  tonu i drugi stopień szukania uczą sieć ufać słabemu spójnemu
  sygnałowi poza tonem, a w szumie pokoju drugi stopień zawsze coś znajduje
  (69,7% bloków przełączonych, `stat_iq` 05.12).
- Stacje: zbiór testowy i tester bez zmian, zgłoszenia 2559 — między z8
  a z7. Drugi stopień nie szkodzi stacjom: z8 zgłoszenia 2448 → 2452,
  reszta bez zmian; z7 zgłoszenia 2717 → 2721, zbiór testowy 1370 → 1368,
  tester 1502 jak w nocy 7 — wszystkie 30 nagrań plik w plik
  (`out/viterbi_zbocza_7.txt` kontra pomiar kroku 1). 06.12 najpierw
  wpisane tu „1520 → 1502”: 1520 to zboczy_5 z tej samej nocy, pomyłka
  przy przepisywaniu z `bieg_7.log`.
- z9 niczego nie zastępuje. Program dalej na zboczy_5 (bez I/Q).

**Gdzie mieszka.** `runs/zbocza_9` (na `W:`, poza gitem), wyniki jak wyżej.

### Powtórka z7 i 7b (06.12, przygotowanie)

**Po co.** Cała gałąź konstelacji stoi na jednej parze treningów z nocy 7:
7 (I/Q) nad 7b (bez I/Q) +182 słowa zgłoszeń, +45 zbioru testowego. A z8,
ta sama architektura, inny negatyw: −267 słów zgłoszeń wobec 7 — rozrzut
tego samego rzędu co zysk. Każda sieć trenowana raz, więc nie wiadomo, czy
2717 to konstelacja, czy szczęśliwy trening.

**Co.** Ten sam zbiór `out/zbocza/z7` (bez generowania), ta sama walidacja,
inny start wag i kolejność wsadów (`trenuj --ziarno 2`). Noc:
`wsl -u root -- bash tools/bieg_konstelacji.sh 80000 20 3 7 p2` —
`runs/zbocza_7_p2`, `runs/zbocza_7b_p2`, log `out/zbocza/bieg_7_p2.log`,
pomiar standardowy obu (`out/zbocza/pomiar_z7_p2.txt`, `pomiar_z7b_p2.txt`).
Ocena już z drugim stopniem szukania nośnej — z7 dał z nim to samo co
w nocy 7 (tester plik w plik, zgłoszenia 2717 → 2721).

**Kryterium (ustalone przed nocą).** z7_p2 około 2650 słów zgłoszeń lub
więcej i wyraźnie nad 7b_p2 — konstelacja działa, następny krok to program
(trzecie wejście w SiecNumpy, I/Q na żywo, DPU). Różnica znika albo się
odwraca — 2717 było szczęściem, gałąź do zamknięcia.

Sprawdzone 06.12: składnia skryptu (`wsl bash -n`), nazwy i flagi sieci,
trening z ziarnem na 1200 klipach (obie sieci, 1 101 281 i 1 060 929
parametrów jak w nocy 7). Nie sprawdzone: cała noc. Szacunek z nocy 7:
trening 5,5 + 6 h, ocena i pomiar ok. 2,5 h — razem ok. 14 h.

**Wynik powtórki (06.12, noc 00:50–15:38).** Ziarno 2, ten sam zbiór
i walidacja. Kolumny z nocy 7 z HISTORII wyżej (z7 z nowym I/Q 05.12:
zgłoszenia 2721, reszta jak w nocy 7). Negatywy z bramką taktu
(bez bramki), `pomiar_standardowy`.

| | 7 (noc 7) | 7b (noc 7) | **7_p2** | **7b_p2** | zboczy_5 |
|---|---|---|---|---|---|
| najlepszy val_loss | 0,0957 | 0,1042 | 0,0975 | 0,1030 | — |
| zgłoszenia SQ2MMX, znane słowa | 2717 | 2535 | **2604** | **2604** | 2602 |
| zbiór testowy, całe / okna 20 s | 1370/1276 | 1325/1233 | 1357/1261 | 1370/1274 | 1384/1289 |
| tester, Viterbi | 1502 | 1465 | 1481 | 1501 | 1520 |
| nośna IC-7300 | 0,00 | 3,33 | 0,00 (50,8) | 3,49 (62,0) | 0,71 |
| AM (Kiwi) | 0,19 | 1,19 | 0,16 (8,5) | 0,68 (14,1) | 4,75 |
| SSB (Kiwi) | 0,00 | 0,00 | 0,70 (0,7) | 0,00 (6,2) | 1,90 |

**Wniosek.** Kryterium nie spełnione: 7_p2 ma 2604 słowa zgłoszeń, tyle
samo co 7b_p2 i zboczy_5 — zysk +182 z nocy 7 się nie powtórzył, 2717
było szczęśliwym treningiem. Na zbiorze testowym i w testerze 7_p2 jest
nawet niżej od 7b_p2 (−13 / −20). Powtarza się tylko to, co nie jest
słowami: niższy val_loss z I/Q (o 0,006–0,008 w obu parach) i nośna
z bramką taktu 0,00 zamiast ~3,4. Rozrzut między treningami tej samej
sieci na tych samych danych: zgłoszenia 2717 / 2604 (113 słów), tester
1502 / 1481 — tego rzędu są wszystkie różnice z gałęzi konstelacji.

**Decyzja do podjęcia przez operatora:** gałąź konstelacji (wejście I/Q
w sieci) nie poprawia odczytu stacji. Program zostaje na zboczy_5.

### Szpilki z „9A170DSLA” to szum, nie trzaski (06.12)

**Pytanie operatora.** Czy szpilki, które robią „DSLA” z „TESLA”, to trzaski
okaleczone filtrem radia — wtedy sieć mogłaby je rozpoznać, gdyby znała
filtr.

**Zmierzone** (zgłoszenie SQ2MMX 01.12 17:46, P zboczy_5, wszystkie 5 „D”
zamiast „TE”, okno 8 ms co 2 ms; skrypty `szpilki.py`, `szpilki2.py`
w scratchpadzie sesji):
- filtr radia z widma szumu: −6 dB 656–750 Hz (94 Hz), ton 695 Hz — poza
  pasem 150–400 Hz od tonu nic, więc śladu szerokopasmowego tam nie ma
  z czego zmierzyć: w szpilce i w prawdziwym elemencie jednakowo (maks.
  2–8 dB nad medianą);
- szpilka 28–58 ms powyżej szczyt−6 dB, prawdziwe kropki obok 40–64 ms —
  długość kropki, nie dzwonienie filtra (przy 94 Hz rzędu 10 ms);
- szczyt szpilki 6–12 dB nad szumem, elementy tej stacji 6–13 dB;
- obwiednia przerw T–E w 8 POPRAWNIE przeczytanych „TESLA” ma takie same
  garby 4–6 dB jak przerwy w błędnych. Szpilka zawsze „1 u po kreszce”
  to siatka Viterbiego, nie fizyka: dekoder kładzie każdy element w takcie.

**Wniosek.** To fluktuacje szumu przy S/N elementu ok. 7–9 dB, a nie trzaski.
Nie ma w nich cechy, która odróżnia je od słabej kropki — informacja
o filtrze tu nie pomoże (pomysł zostaje dla trzasków prawdziwych, tu
niezbadanych). Pomóc może tylko nadmiarowość: ten znak pada w nagraniu
kilkadziesiąt razy, a błędy w różnych powtórzeniach leżą w różnych
miejscach — łączenie P powtórzeń przed Viterbim.

### Łączenie powtórzeń znaku przed Viterbim — próba na 9A170TESLA (06.12)

**Pomysł.** Przy S/N elementu 7–9 dB szum sam robi kropki (wpis wyżej) —
w jednym wystąpieniu nie ma cechy, która je odróżni. Ale znak pada w QSO
wiele razy, a szum w każdym jest inny: średnia P z kilku wyrównanych
wystąpień, potem Viterbi (jak składanie pulsara / track-before-detect
w radarze). Bez treningu.

**Układ** (`powtorzenia.py`, `powt_kontrola.py` w scratchpadzie sesji):
zgłoszenie SQ2MMX 01.12 17:46, P zboczy_5. Wystąpienia: słowa odczytu
w odległości edycyjnej ≤ 5 od 9A170TESLA (29), wyrównane korelacją P ze
wzorcem (średnia 6 poprawnych) w ±0,6 s; zostaje 27 z korelacją > 0,5.
Łączone TYLKO z poprzednimi wystąpieniami (jak na żywo). Ocena: czy odczyt
okna (znak ± 0,3 s) zawiera dokładnie 9A170TESLA.

| | dokładnie | śr. odległość edycyjna |
|---|---|---|
| pojedynczo | 12/27 (44%) | 1,48 |
| średnia P, 2 wystąpienia | 16/26 | 0,77 |
| średnia logitów, 2 | 19/26 | 0,65 |
| średnia logitów, 3 | **25/25** | 0,00 |
| średnia P / logitów, 5 i 9 | 23/23, 19/19 | 0,00 |

Wszystkie DSLA, TETLA, 9A17MWTE4, *170TESE po złączeniu z dwoma
poprzednimi czytają się 9A170TESLA.

**Kontrola.** 200 losowych miejsc bez tego znaku (po 480 s, inne stacje):
korelacja ze wzorcem maks. 0,32 (p95 0,24) — prawdziwe wystąpienia 0,76–0,99,
rozdział czysty. ALE połączenie obcego fragmentu z dwoma prawdziwymi
TESLA czyta się „9A170TESLA” (5 z 5) — większość przegłosowuje treść.
Bramka korelacji jest więc obowiązkowa: bez niej to generator halucynacji.

**Ograniczenia (nie sprawdzone).**
- Wystąpienia znalezione z odczytu, a znak znany z góry. Na żywo trzeba
  samemu wykryć, że słowo się powtarza (kandydat = odczytane słowo, wzorzec
  = jego wcześniejsze P).
- Kluczownik o równym takcie — wyrównanie samym przesunięciem. Ręka:
  potrzebne rozciąganie czasu (DTW), niesprawdzone.
- Jedno nagranie, jeden znak, wzorzec wyrównania z poprawnych wystąpień.

**Dalej.** Wykrywanie powtórzeń bez znajomości znaku i ta sama próba na
innych zgłoszeniach (HS0ZRU, CR3DX), potem pomiar na całym zbiorze
zgłoszeń SQ2MMX.

### Przewaga dopasowania elementu: fałszywe kropki wygrywają ledwo (06.12)

**Pomysł operatora** („EGR przetwarzacza”): odczyt odtworzyć jako idealny
przebieg i porównać z tym, co przyszło. Viterbi już wybiera najlepiej
pasujący przebieg, ale nie mówi, O ILE wygrał. Miara: przewaga elementu =
0,3 × Σ [log P − log(1 − P)] po jego ramkach, czyli o ile spada
dopasowanie (log-wiarygodność jak w Viterbim, `WAGA_EMISJI`), gdy element
zamienić na przerwę (`przewaga.py` w scratchpadzie sesji).

**Zmierzone** (zgłoszenie SQ2MMX 01.12 17:46, P zboczy_5):
- prawdziwe kropki w wystąpieniach TESLA (157): p1 5,4, p5 11,8, mediana 17,2;
- prawdziwe kreski (349): p1 13,8, mediana 57,9;
- fałszywe kropki w „D” zamiast „TE” (4): **2,0 / 3,1 / 3,4 / 4,8**.

Poniżej najsilniejszej fałszywej (4,8) leży 1 ze 157 prawdziwych kropek
(0,6%). Fałszywe kropki NIE różnią się od prawdziwych kształtem (wpis
o szpilkach), ale różnią się tym, jak ledwo wygrywają.

**Wniosek.** Przewaga elementu to dobra miara niepewności: element
z przewagą < ~5 to kandydat do rozstrzygnięcia przez powtórzenia, listę
znaków albo gramatykę, a nie fakt. Uwaga: progu nie wolno brać na sztywno
— słabsza stacja ma słabsze prawdziwe kropki; odnosić do przewag
elementów tej samej stacji w ostatnich sekundach. Kasowanie słabych
elementów na ślepo już szkodziło (odrzucanie krótkich impulsów, 17.10).
Jedno nagranie — do sprawdzenia na innych zgłoszeniach.

### Powtórzenia i przewaga elementu na wszystkich zgłoszeniach SQ2MMX (06.12)

**Układ** (`powt_zgl.py`, `powt_zgl2.py`, `powt_zgl3.py`, `powt_diag.py`
w scratchpadzie sesji): 38 zgłoszeń, P zboczy_5 z `out/pomiar/p_z5_stary`,
bramka taktu i okna 20 s jak w pomiarze standardowym. Treści nie znamy —
prawda zastępcza: wzór znaku wywoławczego odczytany DOKŁADNIE ≥ 3 razy
w tym samym nagraniu; pominięte niejednoznaczne (CQ/DE/73/QR/TU na
początku, znaki zawierające inny częsty: LA8IG/DELA8IG, EW2A/EW2AR/EW2ARK).
35 znaków w 25 nagraniach, 310 wystąpień. Łączenie: średnia logitów
z 2 POPRZEDNIMI wystąpieniami (jak na żywo), wyrównanie przesunięciem.

**Powtórzenia** (wystąpienia z ≥ 2 poprzednimi, 240):

| | dobrze | naprawione | zepsute |
|---|---|---|---|
| pojedynczo | 184 (77%) | — | — |
| łączone, korelacja > 0,5 | 218 | 47 | 13 |
| **łączone, korelacja ≥ 0,7** | **223 (93%)** | 41 | **2** |
| łączone, korelacja ≥ 0,8 | 216 | 33 | 1 |

Zysk tam, gdzie pojedynczo słabo: 9A170TESLA 5 → 17 z 19, HS0ZRU 5 → 10
z 10, TA6B (02.12) 5 → 10 z 11, TC29TC 7 → 13 z 13, SX200H 2 → 5 z 5.
Gdzie pojedynczo dobrze (SV1ENG, PA4Y, HA5DDX, CR3DX) — bez zmian.

Zepsute przy progu 0,5 (PA3CWN → PA3CWT, RA9MA → RA9MN): korelacja
0,56–0,62 i zmieniona OSTATNIA litera — odstępy między literami różne
w różnych powtórzeniach („PA 3CWN”, „P A 3 CWN” w odczycie), samo
przesunięcie nie wyrówna. Próg 0,7 je odcina. Próg dobrany na tych samych
danych — do potwierdzenia na innych.

**Przewaga elementu** (najsłabszy element słowa / mediana przewag kropek
tej stacji w jej poprawnych wystąpieniach; 205 słów poprawnych, 105 błędnych):
- mediana: poprawne 0,89, błędne 0,60;
- poniżej 0,2: poprawnych 1,0%, błędnych 22,9%; poniżej 0,3: 2,0% / 26,7%;
  poniżej 0,5: 6,8% / 41,9%.
Słaby element wskazuje co czwarte błędne słowo przy 1–2% fałszywych
alarmów. Reszta błędów ma wszystkie elementy pewne — to błędy innego
rodzaju (zgubiony element, zła granica liter), których ta miara nie widzi.

**Wniosek.** Łączenie powtórzeń działa nie tylko na TESLA: 77% → 93%
znaków, 41 naprawionych na 2 zepsute. Warunki: bramka korelacji ≥ 0,7
i łączenie tylko wystąpień o tym samym takcie. Dalej: wykrywanie
powtórzeń bez znajomości znaku (na żywo), wyrównanie elastyczne
(rozciąganie odstępów), pomiar w programie.

### Dudnienie z falą idealną: faza fałszywych kropek (06.12)

**Pomysł operatora:** zdudnić falę idealną (odtworzoną z odczytu) z tym,
co przyszło — gdzie odczyt dobry, reszta się zniesie. Odejmowanie samej
obwiedni nie wnosi nic ponad przewagę elementu (Viterbi już minimalizuje
tę resztę). Nowe jest dudnienie z FAZĄ: prawdziwa kropka pochodzi z tego
samego oscylatora co sąsiednie elementy stacji, jej faza leży na prostej
(dryf) wyznaczonej z sąsiadów; szpilka szumu ma fazę losową.

**Zmierzone** (`dudnienie.py`, `dudnienie2.py` w scratchpadzie sesji;
nagranie TESLA, mieszanie z 695 Hz, dolnoprzepustowy 40 Hz, faza
elementu = średnia z jego środka, prosta z elementów w ±0,6 s):
- prawdziwe kropki w poprawnych 9A170TESLA (168): błąd fazy p50 9°,
  p75 17°, p90 41°, p95 57°;
- fałszywe kropki „D” (5): **116°, 164°, 60°** (powyżej 95–99%
  prawdziwych), 28° (83%, ale sąsiedzi rozrzuceni o 40°), **16°**.

**Wniosek.** Faza to niezależny od przewagi dowód: 3 z 5 szpilek wyraźnie
spoza fazy stacji. Ale jedna (100,14 s, najsilniejszy sygnał, 13 dB) jest
z fazą stacji zgodna — to raczej NIE szum, tylko energia z tego samego
nadajnika (hipoteza, niesprawdzona: odbicie / echo, niedomknięty klucz).
Takiej szpilki nie odróżni ani faza, ani przewaga — tylko powtórzenia.
Jedno nagranie, 5 przypadków.

### Różnica widm: odebrane minus idealne z odczytu (06.12)

**Pomysł operatora:** „zdudnić” obrazy — widmo idealne z odczytu (ton
stacji kluczowany odczytem, amplituda stacji z elementów okna, + poziom
szumu) odjąć od odebranego (dB) i zobaczyć resztę. `roznica_widm.py`
w scratchpadzie sesji, rysunek `out/roznica_widm_tesla.png`.

**Zmierzone** — średnia |reszta| w miejscu fałszywej kropki (±40 Hz od
tonu), odczyt „DSLA” kontra ten sam bez szpilki („TESLA”):
165,52 s 4,2 → 3,1 dB; 215,47 s 7,5 → 6,2; 458,26 s 6,9 → 5,1;
100,00 s 5,9 → 5,6. W całym pasie tonu bez zmian (4,0–4,5).

**Wniosek.** W 4 z 4 widmo idealne BEZ szpilki pasuje lepiej — szpilka
jest za słaba jak na element tej stacji. Viterbi na P wybrał kropkę, bo
sieć ocenia ramkę bez wiedzy o amplitudzie stacji (P 0,5–0,8). To ta sama
fizyka co w kroku 1–2 konstelacji (szpilki 8–13 dB pod amplitudą
stacji, w chmurze przerw), ale jako SPRAWDZIAN po Viterbim, nie wejście
sieci — tak jeszcze nie próbowane. Najmniejsza różnica (5,9 → 5,6)
w przypadku 100,00 s, tym samym, w którym faza szpilki zgadza się ze
stacją. Dalej: weryfikator elementów z małą przewagą (z amplitudą i fazą
stacji) i pomiar na 38 zgłoszeniach.

## Weryfikator elementów po Viterbim — amplituda i faza stacji (06.12)

Objaw: po różnicy widm, przewadze i dudnieniu wiadomo było, że słabe
elementy z Viterbiego da się sprawdzić w samym audio. Pytanie: czy
usunięcie ich i ponowne dekodowanie daje słowa.

Co zrobiono (próba w scratchpadzie, `weryf.py`, sieć zboczy_5, P z
`out/pomiar/p_z5_stary`): okno 20 s, słaby element = przewaga < T × mediana
przewag kropek. Sąsiedzi = nie-słabe elementy w ±0,6 s (min. 3). Pasmo
podstawowe: mieszanie na tonie, dolnoprzepustowy 40 Hz. Wariant `amp`:
usuń, gdy |środek elementu| < połowa mediany amplitudy sąsiadów. Wariant
`faza`: gdy faza sąsiadów leży na prostej (rms < 40°), usuń, gdy rzut na
fazę przewidzianą < połowa amplitudy; inaczej jak `amp`. Usunięty element:
P = 0,02 i Viterbi jeszcze raz.

| wariant | zbiór testowy (okna 20 s) | 38 zgłoszeń SQ2MMX (znane słowa) | znaki z powtórzeń | usuniętych |
|---|---|---|---|---|
| brak | 1289 | 2602 | 379 | 0 |
| amp 0,3 | 1289 | 2615 | 387 | 224 |
| amp 0,5 | 1287 | 2626 | 386 | 308 |
| faza 0,3 | 1289 | 2637 | 388 | 419 |
| faza 0,5 | 1288 | 2656 | 390 | 611 |

Wynik: faza 0,5 daje +54 słowa na zgłoszeniach (+2,1%) i +11 znaków,
na zbiorze testowym −1 (bez zmian). To ta sama sieć i te same P —
rozrzut treningu (~113 słów) tu nie wchodzi, różnica jest deterministyczna.
Zysk rośnie równo w każdym zgłoszeniu, nie z jednego pliku. Faza bije
amplitudę: sprawdza element tam, gdzie amplituda waha się od QSB.
Na zbiorze syntetycznym fałszywych kropek z szumu prawie nie ma, stąd
brak zysku — weryfikator działa na tym, czego generator nie robi.

Dalej: wbudować w dekoder (`faza`, T = 0,5) za flagą, porównać z
łączeniem powtórzeń (czy się sumują), sprawdzić T 0,7.
Czas próby: 3733 s (Python na Windows, 106 plików + 38 zgłoszeń × 5 wariantów).

## Weryfikator fazowy w dekoderze — za flagą (06.12)

Reguła z próby (wpis wyżej) przeniesiona do `dsp/weryfikator.py`: T = 0,5,
sąsiedzi ±0,6 s z tego samego bloku 20 s, faza spójna < 40°, usunięty
element P = 0,02 i Viterbi jeszcze raz. Mediana przewag kropek liczona
w blokach 20 s, więc na całym pliku działa tak samo jak w oknach pomiaru.

Flagi: `python -m tools.odczyt plik --weryfikator` (wypisuje liczbę
usuniętych elementów) i `python -m tools.pomiar_standardowy MODEL TAG [tnr]
--weryfikator` (pasmo podstawowe liczone z ponownego przygotowania dźwięku).

Pomiar z flagą (zboczy_5, `p_z5_stary`, `out/zbocza/pomiar_z5_weryfikator.txt`)
odtwarza próbę bit w bit: zgłoszenia SQ2MMX (38) 2602 -> 2656, okna 20 s
1289 -> 1288; całe pliki 1384 -> 1383. Trzy nowe zgłoszenia SQ2MMX z 4-5.12
(0.9.8): 118 -> 120 (18 -> 15, 22 -> 25, 78 -> 80) — za mało, żeby coś
rozstrzygać.

Odbiór na żywo (`tools/na_zywo.py`, aplikacja) weryfikatora jeszcze nie ma:
trzyma surowy dźwięk, a pasmo podstawowe potrzebuje dźwięku po przygotowaniu
(retune, kasowanie obcych). To osobny krok z własnym pomiarem (symulacja).

## Weryfikator fazowy w odbiorze na żywo (06-07.12)

Odbiór na żywo nie ma całego nagrania, więc filtru 40 Hz w obie strony
nie da się policzyć. `dsp/weryfikator` liczy teraz pasmo podstawowe jako
średnią zespoloną w ramce 5 ms (ta sama siatka co P). Offline, 38 zgłoszeń
SQ2MMX (`out/zbocza/weryfikator_ramki.txt`): bez weryfikatora 2602, z filtrem
2656, sama średnia w ramce 2653; zbiór testowy 1289 / 1288 / 1290 —
filtr nie jest potrzebny.

`tools/na_zywo.py`: `OdczytNaZywo(..., weryfikator=True)` trzyma `hist_ub`
(pasmo bez wzmocnienia — zmienia się co analiza) na siatce `hist`; po
Viterbim słabe elementy sprawdzane, okno czytane jeszcze raz. Domyślnie
WYŁĄCZONY; w oknie aplikacji przełącznika jeszcze nie ma.

Pomiar: symulacja na żywo bez tempa, analiza w tym samym procesie, zboczy_5
npz + bramka taktu, 41 zgłoszeń SQ2MMX (`tools/zywo_weryfikator.py`, 6 procesów,
3,3 h; `out/zbocza/zywo_weryfikator.txt`):

| | bez | z weryfikatorem | lepiej / gorzej (plików) |
|---|---|---|---|
| krok co 0,25 s dźwięku | 2832 | 2868 (+1,3%) | 25 / 10 |
| krok czeka na czas liczenia (jak aplikacja) | 2661 | 2809 | 25 / 14 |

Pierwszy przebieg (jak aplikacja: krok nie wcześniej niż czas liczenia
poprzedniego) nie jest powtarzalny przy 6 procesach naraz — ten sam plik
raz 18, raz 17 słów, wahania 67 -> 33 i 28 -> 97. Liczy się wiersz pierwszy.
Zysk na żywo mniejszy niż offline (+2,1%), ale po tej samej stronie.

Przy okazji — HIPOTEZA do sprawdzenia: bez weryfikatora krok zależny od
czasu liczenia dał 2661, a stały 2832 (+171). Przy obciążonym procesorze
kroki się wydłużają i odczyt traci słowa. 27.10 (wolny krok SQ2MMX)
spowolnienie 2,5x/5x nie zmieniało tekstu — ale to był jeden plik. Trzeba
zmierzyć na zgłoszeniach przy kroku sztucznie wydłużonym, jednym procesem.

Dalej: przełącznik w oknie aplikacji, potem wydanie.

### „73TUEE”, „TCQCQDXDE” — E/T z szumu odcinane od znanych słów (zgłoszenia SQ2MMX, 08.12)

**Wersja:** — (po 0.9.9)

**Objaw.** Sześć zgłoszeń SQ2MMX z 08.12 (0.9.9, FTDX10): słowa sklejone bez
odstępów — w surowym odczycie „CQCQDEYT7AB”, „QSODUPURHBVSORRY”, w oknie ze
słownikiem nadal „ACQCQDE”, „73TUEE”, „DSWTUEE”, „ENNOPSTOJAN”.

**Przyczyna — zmierzona.** Przerwy w sklejonych słowach (okna 20 s, zboczy_5):
YT7AB „ACQCQDE” 2,5–3,6 u, II2ZME „73TUEE” 3,8 / 3,6 / 4,6 / 5,5 u, „QSO|DUP” 4,5,
„HBV|SORRY” 4,9 u — przy przerwach liter tych stacji do 4 u (histogramy
w `out/zbocza/slownik_szum_et.txt`). Z czasu się tego nie rozstrzygnie; to robi
słownik. Ale słownik rozdzielał tylko między dwoma znanymi albo obok długiego
znanego, a pojedyncze E/T (szum w przerwie albo „E E” na końcu łączności)
znane nie są — jedno „E” przy „TU” trzymało całe „73TUEE” w kupie.
Drugi powód: słów spoza słownika (DUP, SORRY, CIAO, imiona) — dopisanie DUP,
SORRY, CIAO dało tylko +6 słów, nie dopisane.

**Co pomogło.** Pojedyncze E/T wolno oddzielić od znanego słowa (2+ litery),
ale do nieznanych liter przylegają tylko tam, gdzie odczyt miał spację, a AT,
IN, IT (same litery szumu) tak nie odcinają. Okna 20 s, zgłoszenia SQ2MMX
(50 nagrań): znane słowa 3020 -> 3088, 27 nagrań lepiej, 0 gorzej; zbiór testowy
1384 / 1289 bez zmian. „73 TU EE”, „T CQ CQ DX DE”, „DL8LAS T”, „UA9AT AT”.
Warianty po drodze: bez warunku spacji 3165 — ale „TAMPERE” -> „T AMP E R E”,
„ANTENNA”, „STOJAN”, „JACEK” rozbite na kawałki; z warunkiem spacji 3104, w tym
13 fałszywych „AT” z „MW0BFY ATT” (pile-up CR3DX); próg przerwy przed szumem
3,5 u: 3056, 4,0 u: 3037 — „TU E E” bywa po 3 u, próg zabiera dobre podziały.
`koloruj`: 3,4 -> 4,2 ms na 120 znaków (krok odbioru 250 ms).

**Zostaje.** „TOM” -> „T OM” (imię złożone z E/T i znanego słowa — z liter nie
do odróżnienia). Sklejenia z nieznanymi słowami: „OPSTOJAN”, „QTHIS”,
„QSODUPURHBVSORRY” — słownik rozdziela tylko przy znanych z obu stron; przy
przerwach słów 3–5 u jak liter rozstrzygnąć to może dopiero rytm stacji
(przerwa słów tej stacji, nie u ogólne).

**Gdzie mieszka.** `dsp/slownik.py`: `SZUM`, `LITERY_SZUMU`, stany `NIEZN`..`JAK_SZUM`
w `podziel()`; pomiar `out/zbocza/slownik_szum_et.txt`.

### Rytm stacji nie rozdzieli sklejonych słów — pomiar (08.12)

**Pytanie.** Po odcinaniu E/T (wpis wyżej) zostały sklejenia z nieznanymi
słowami: „OPSTOJAN”, „QTHIS”, „QSODUPURHBVSORRY”. Hipoteza: przerwa słów danej
stacji (z jej własnego rytmu, okno ±20 s) odróżni się od jej przerw liter
lepiej niż jeden próg dla wszystkich.

**Pomiar.** Zgłoszenia SQ2MMX (49 nagrań, okna 20 s, zboczy_5 + bramka). Etykiety
ze słownika: przerwa wewnątrz znanego słowa = litera (8100), między dwoma znanymi
= słowo (1574). Viterbi stawia spację w 4,5% przerw liter i w 72% przerw słów.
Przerwy słów, które Viterbi przegapił (434): mediana 3,75 u, P90 4,9 u — tyle co
przerwy liter (mediana 3,1, P90 4,4). Stacja po prostu nie robi tam przerwy.
Odzyskanie ich progiem kosztuje rozbijanie słów:

| reguła | przerw liter rozbitych | przerw słów odzyskanych |
|---|---|---|
| globalnie >= 4,0 u | 1190 (14,7%) | 167 |
| globalnie >= 5,0 u | 324 (4,0%) | 31 |
| lokalnie >= 1,3 x mediana liter stacji | 600 (7,6%) | 134 |
| lokalnie >= 1,1 x P90 liter stacji | 400 (5,1%) | 103 |
| lokalnie >= 1,5 x mediana | 268 (3,4%) | 45 |

Za każde odzyskane słowo 4–6 rozbitych. Rytm lokalny jest lepszy od progu
globalnego (trafność zrównoważona 0,86 wobec 0,82; w przedziale 3,5–6,5 u
0,74 wobec 0,73), ale za mało, żeby ciąć nieznane ciągi. Nie wdrożone; skrypty
zostały w scratchpadzie.

**Wniosek.** Słowa sklejone przy przerwie liter rozdzieli tylko wiedza, jakie to
słowa: słownik (imiona operatorów, DUP, SORRY, CIAO — te trzy dały +6) albo
model języka łączności. Czas tu już nic nie powie.

### Biblioteka próbek — jeden format dla syntetyków i nagrań (10.12)

**Decyzja (z operatorem, 10.12).** Odczyt to sieć zboczy + Viterbi, nie sieć
liter — więc wspólną prawdą próbki jest przebieg klucza: sieć zboczy uczy się
z niego (dźwięk -> klucz co 5 ms), Viterbi bierze z niego statystykę długości.
Dotąd syntetyki istniały tylko jako tensory w częściach zbioru, a nagrań
z pewną treścią nie było wcale. Teraz jeden format: dźwięk 8 kHz + klucz
i granice znaków w sekundach + skąd wiadomo, że treść jest prawdziwa
(generator / log / ciąg numerów / ręcznie). NIE tensory: front-end zmieniał się
kilka razy (tor tonu, retune), biblioteka tensorów szłaby do kosza — tensor
liczy się z próbki w locie.

**Sprawdzone.** Klucz odtworzony z zapisanych czasów kontra miękki klucz
generatora (30 nadań, 15–35 WPM): średnia różnica w ramce 0,0024, żadna ramka
po złej stronie 0,5 — format nie gubi etykiety. 200 syntetyków (zakresy
zboczy_5, 32 min), mediany długości: kropka 1,08 u, kreska 3,08, przerwa
w znaku 0,92, między literami 4,16 (P95 7,55), między słowami 9,98 u — rozjazd
ręki generatora; do porównania z nagraniami, gdy będą.

**Gdzie mieszka.** `dsp/biblioteka.py` (format, czytaj, tensory_sieci,
dlugosci), `tools/biblioteka.py` (syntetyczne, opis), `tools/przegladarka.py`
(widmo + klucz + znaki + P sieci, odsłuch, oznaczanie wątpliwych). Korzeń
biblioteki poza repozytorium: `W:\cw_probki`. Dalej: wymuszone dopasowanie
Viterbiego do znanej treści -> pierwsza paczka rzeczywista (SN0HQ, nadania SN2B).


## Log SN2B kontra nagranie — pierwszy prawdziwy Cabrillo (10.12)

**Wersja:** —

Objaw. Log SN2B z WAE DX CW (N1MM, 1417 QSO, 2288 wierszy QTC) przeczytany bez
zmian w czytniku, ale pierwszy przebieg tools/log_zawodow: 397 QSO „brak numeru
wysłanego w nagraniu” i 107 „ZNAK INNY” — za dużo, żeby to był sam dekoder.

Przyczyna — sprawdzone na przykładach. (1) Nagranie to jeden odbiornik na jednym
paśmie, a SN2B (multi-op, jeden nadajnik) robiła QSO na kilku: PY5IQ na 14012
w minucie, gdy nagranie słyszy 7016. (2) Numer rozbity albo sklejony przez
dekoder: „K2LNS 5NN 7 42”, „HNN210”. (3) „ZNAK INNY” to prawie zawsze samo
„5NN 565” bez znaku albo niesłyszalny korespondent — znaku nie odczytano,
a nie inny znak.

Co pomogło. Pasmo z kolumny częstotliwości; QSO bez kotwicy na innym paśmie niż
dopasowane QSO w +/-10 min = „inne pasmo” (196). Numery także z 2–3 sąsiednich
słów razem i z ciągu cyfr na końcu słowa: kotwic 1050 -> 1096. Wynik:
1221 QSO na paśmie nagrania, 1096 znalezionych (90%): 381 zgodne, 443 znak
zgodny bez numeru odebranego, 129 znak podobny, 115 znaku nie odczytano;
153 numeru nie odczytano. Zegar nagrania −20 s wobec logu (IQR 30 s — log ma
pełne minuty). Wyniki jako CSV ze średnikiem i BOM (Excel dwuklikiem).

Zostaje. QTC nieporównane. QSO z numerem dokładnie 599 bez kotwicy (RST).

Gdzie mieszka. tools/log_zawodow.py: pasmo, pasmo_nagrania, numery. Wyniki
poza repozytorium: W:\nagrania_cw\SN0HQ\porownanie (nagrania cudze, tylko do
użytku wewnętrznego).


## Pierwsze paczki rzeczywiste: SN2B i korespondenci, wyrównanie do logu (10.12)

**Wersja:** —

Cel. Biblioteka próbek (docs/BIBLIOTEKA.md) potrzebuje nagrań z pewną treścią
i czasami klucza. Treść daje log Cabrillo SN2B (WAE DX CW 08–09.08.2026),
czasy — wyrównanie: Viterbi ze znaną treścią (dsp/wyrownanie.py), granice
długości szersze niż w odczycie, wynik porównany z odczytem swobodnym.

Sprawdzenie na syntetykach (40 próbek, 10.12): 40/40 wyrównane, błąd czasu
klucza mediana 2,5 ms, p95 5,6 ms (ramka 5 ms). Treść odwrócona: wynik gorszy
od swobodnego o 0,06–0,80 na ramkę, dobra treść −0,06..+0,05 — próg −0,05.
Bramka taktu (analiza.bramka_taktu) psuje wyrównanie (błędy do sekund) —
wyrównanie bierze surowe P sieci.

Co wyszło (tools/paczka_zawodow, 4+4 procesy, ok. 65 min):
- stacja (SN2B): 964 próbki z 1068 QSO znalezionych w nagraniu (90%), 92 min.
  Pierwszy przebieg 786 — 169 ze 192 słabych dopasowań to „5NN1189”: między
  raportem a numerem przerwa liter, nie słów; dodany wariant sklejony.
- korespondenci (odpowiedź po numerze stacji, osobne okno i przygotowanie):
  312 próbek (29%), 20 min. Reszta niesłyszalna — SN2B od razu daje
  „TU SN2B”, odpowiedź pod spodem słaba (zgodne z 443 QSO „numer nie słychać”).

Rozkłady długości [u], mediana (p5–p95) — out/biblioteka/rozklady_sn2b.txt:

    |               | kropka          | kreska         | przerwa liter  | przerwa słów    |
    | SN2B          | 1,00 (0,87–1,12)| 3,00 (2,62–3,25)| 2,95 (2,55–3,12)| 6,98 (6,50–11,0)|
    | korespondenci | 1,00 (0,81–1,16)| 3,00 (2,71–3,33)| 3,00 (2,50–4,00)| 6,10 (5,00–8,58)|
    | syntetyki     | 1,09 (0,82–1,39)| 3,09 (2,81–3,38)| 4,25 (2,90–7,69)| 9,97 (6,98–18,2)|
    | Viterbi       | 1 (0,4–2)       | 3 (2–5)        | 3,5 (2–6)      | 7 (5–12)        |

Wnioski (pomiar, nie wdrożone). (1) Syntetyki mają przerwy liter i słów dużo
dłuższe niż operatorzy z zawodów: litery mediana 4,25 u wobec 3,0, słowa
10 u wobec 6–7. (2) U korespondentów przerwa słów schodzi do 5,0 u (p5),
czyli na dolną granicę PS w Viterbim — część przerw słów odczyt bierze za
przerwy liter. To ten sam kierunek co sklejanie słów w zgłoszeniach
(„IK8JAH5NN”, HISTORIA 08.12). Hipoteza: tablica Viterbiego i generator
dostrojone do bazy dałyby mniej sklejeń — do sprawdzenia na zbiorze testowym
i zgłoszeniach, nie na tych samych próbkach. (3) Zawody to głównie klucze
komputerowe (SN2B równo 30 WPM); ręki i bugów tu mało — na nie potrzebne
inne źródła (zgłoszenia, nagrania własne).

Decyzja operatora (10.12): w próbce dźwięk PO przygotowaniu (ton na środek,
obce skasowane, wzmocnienie) — tak jak widzi go sieć; oryginał przez pole
zrodlo (plik i sekunda).

Gdzie mieszka. dsp/wyrownanie.py, tools/paczka_zawodow.py (--kto stacja |
korespondent, --scal). Paczki poza repozytorium (nagrania cudze, tylko do
użytku wewnętrznego): W:\cw_probki\rzeczywiste\sn2b_wae_2026,
sn2b_wae_2026_korespondenci.


## Paczka ze zgłoszeń: rytm prawdziwych rąk, treść z odczytu (10.12)

**Wersja:** —

Cel. Paczki z zawodów (SN2B, korespondenci) to klucze komputerowe — ręki
i bugów w nich prawie nie ma. Zgłoszenia (56 nagrań, ok. 9 h, prawie wszystko
SQ2MMX) mają pile-upy, słabe stacje i QSO ręczne, ale nikt nie spisał treści.

Co zrobione. tools/paczka_zgloszen: odczyt jak w programie (bramka taktu,
okna 20 s, słownik z echem znaku zgłaszającego), nadanie = słowa z przerwami
< 2 s (najwyżej 15 s), nieznane słowa z brzegów odcinane (szum „N9 O T”,
„T G ( I”), czasy klucza z wyrównania na surowym P. Nowa pewność treści
„odczyt” (dsp/biblioteka.PEWNOSC) — treść nieprzesłuchana; pole „znane”
(ile słów potwierdza słownik) i „w_ocenie” (te same nagrania są w ocenie
słownika — trening na nich wymaga osobnego zbioru do oceny).

Wynik: 1228 próbek (106 min) z 2271 nadań; odrzucone: 1043 sam szum E/T bez
znanego słowa, 143 słabe dopasowanie, 99 znaki nieznane. Wszystkie słowa
znane: 1036 próbek (76 min). Treść ma błędy odczytu, których słownik nie
łapie — słowo w kształcie znaku jest „znane” („EQ2MMX”, „EM35UAE”).

Rozkłady [u], mediana (p5–p95), próbki z wszystkimi słowami znanymi:
kropka 1,02 (0,83–1,18), kreska 3,00 (2,69–3,46), przerwa liter 3,02
(2,40–4,69), przerwa słów 6,72 (3,98–13,6). Przerwa słów schodzi do 4 u
— to dolna granica PS w wyrównaniu, więc prawdziwy dół może być niżej;
Viterbi odczytu zaczyna PS od 5 u. Uwaga, krąg: spacje w treści dał słownik,
więc krótkie przerwy słów to także słowa przez niego rozdzielone — pomiar
mówi, jakie przerwy słów występują, nie ile ich odczyt gubi.

Gdzie mieszka. tools/paczka_zgloszen.py; paczka poza repozytorium
(W:\cw_probki\rzeczywiste\zgloszenia_2026); rozkłady wszystkich paczek:
out/biblioteka/rozklady_sn2b.txt.


## Przerwy liter i słów w Viterbim z biblioteki próbek (11.12)

**Wersja:** — (po 0.9.9)

Objaw. Słowa sklejone w szybkich wymianach: „SQ2MMXGM 5NN”, „5NNTU”, „73QRZ”,
„4X8NERK” (zgłoszenia SQ2MMX 10–11.12), wcześniej „IK8JAH5NN”, „GM5NNFB”.

Przyczyna — zmierzona na bibliotece próbek (HISTORIA 10.12). Wyrównanie do
logu SN2B i do odczytu zgłoszeń: przerwa liter mediana 3,0 u (Viterbi zakładał
3,5), przerwa słów 6,1–6,7 u (zakładał 7), u prawdziwych rąk od 4 u (granica
PS była 5 u). Przerwy 4–5 u szły jako przerwy liter.

Co sprawdzone (tools/pomiar_standardowy, model zboczy_5, odczyt jak w programie):

    | wariant                                | test cale/okna | zgłoszenia | 11.12 (spoza pomiaru) |
    | A0 obecny                              | 1384 / 1289    | 3497       | 236                   |
    | A1 tylko PS min 4 u                    | 1384 / 1289    | 3497       | 236                   |
    | A2 PS 6,0/0,35/4                       | 1387 / 1295    | 3601       | 242                   |
    | A3 PS 6,0/0,35/4 + PL 3,0/0,35/2–5     | 1387 / 1295    | 3692       | 245                   |
    | A4 PS 5,5/0,35/4 + PL 3,0/0,35/2–5     | 1385 / 1294    | 3752       | 244                   |

Sama granica (A1) nie zmienia nic — o wyborze decyduje kara długości wokół
wzorca, nie min. Negatywy z bramką taktu bez zmian (A3: nośna 0,71, kiwi_am
4,88 wobec 4,75, kiwi_ssb 1,90, pokój 0,91 wobec 0,94 zn/min). Wdrożone A3:
na nagraniach spoza pomiaru i zbiorze testowym tak samo dobre jak A4,
mniej agresywne. Zgłoszenia: 43 nagrania lepiej, 7 gorzej. Rozdzielone m.in.
„4X8NER K”, „EN ABT SAME SAME BK”, „BUT AS”, „QSO ES HNY HNY HPE”,
„73 MURTADA”. Gorzej: „DIFF” -> „D IFF”, „RZ” -> „R Z”, więcej pojedynczych
E/T w szumie jako osobne słowa (bez bramki szum daje 20 -> 26 zn/min na
nośnej — z bramką bez zmian).

Gdzie mieszka. dsp/viterbi.ODCINKI (PL, PS); ODCINKI_CIEZKIE pochodzi z niej.


## Rytm przerw z pasma w generatorze — mieszanka (11.12)

**Wersja:** —

Objaw. Biblioteka próbek (HISTORIA 10.12): generator robi przerwy liter
mediana 4,25 u (p95 8,0), słów 10 u (p95 18), a na pasmie litery 3,0 u
(p5 2,4), słowa 6,1–6,7 u (p5 4,0). Sieć zboczy uczyła się luźniejszego
nadawania niż to, które czyta.

Skąd tak było. Decyzje operatora: 13.10 przerwa międzyznakowa od 3 t w górę
(„jak ktoś klei, to źle nadaje”), 17.10 do 10 t (klawiatura) — GAP_JITTER
0…2,33 na klip, w klipie 0…tyle na przerwę, tylko w górę.

Decyzja operatora 11.12: mieszanka. Część klipów (RYTM_PASMA, w nocy 0,75)
z rytmem z pasma: przerwa = wzorzec × exp(N(mu, sigma)) — litery (0; 0,15),
słowa (−0,07; 0,25), nie krócej niż 2,4 t (RYTM_GAP_MIN_T; 1,8 t z „JVD”
dalej wykluczone). Reszta klipów jak dotąd (klawiatura).

Pomiar (300 próbek, seed 7, tools/biblioteka syntetyczne, p5/p25/mediana/p75/p95):

    |                    | przerwa liter                | przerwa słów                  |
    | dotąd              | 2,91 3,34 4,22 5,57 8,00     | 6,99 8,13 10,2 13,8 18,3      |
    | mieszanka 0,75     | 2,25 2,70 3,06 3,56 5,61     | 4,32 5,58 7,02 8,54 12,9      |
    | zgłoszenia (pasmo) | 2,40 2,89 3,02 3,38 4,69     | 3,98 5,47 6,72 7,50 13,6      |

Stare wersje zbioru losują jak dotąd (klucz RYTM_PASMA tylko w zakresach
podanych wprost; bez niego żadnego dodatkowego losowania). train_rtx.py ma
własną kopię generatora — nie zmieniana (sieć zboczy idzie przez dsp/zbocza).

Sprawdzian: bieg zboczy „5r75” — jak zboczy_5 (wersja 5, 2 × 80 000 klipów,
20 epok), tylko rytm; tools/bieg_zboczy.sh kończy pomiarem standardowym
nowego modelu i zboczy_5 (zgłoszenia z podziałem ocena/trening).
Wynik (13.12, pomiar standardowy; bieg w nocy urwał się o 01:19
w teście słów, bez błędu w logu — pomiar liczony potem na Windows):

    |                         | zboczy_5 | 5r75  |
    | zbiór testowy cały/okna | 1387/1295| 1372/1281 |
    | zgłoszenia ocena        | 1286     | 1267  |
    | zgłoszenia trening      | 2406     | 2413  |
    | negatywy nośna          | 0,71     | 1,03 zn/min |
    | negatywy kiwi_am        | 4,88     | 3,12  |
    | negatywy kiwi_ssb       | 1,90     | 1,80  |
    | negatywy pokój          | 0,91     | 0,53  |

Na odłożonych zgłoszeniach −19 słów (−1,5%), test −15: sam rytm z pasma
NIE poprawia odczytu. Mniej śmieci w szumie AM i w pokoju, więcej na nośnej.
Program zostaje na zboczy_5. runs/zbocza_5r75 zostaje na W: (poza gitem)
jako odniesienie dla treningu z prawdziwymi próbkami z biblioteki.
Hipoteza: sieć zboczy patrzy na ~100 ms wokół zbocza i rytmu przerw prawie
nie widzi — rytm liczy się w Viterbim (poprawiony 11.12), nie w sieci.

Gdzie mieszka. dsp/config.RYTM_*, dsp/morse.keying_envelope (rytm_pasma),
dsp/radio.receive (zakresy RYTM_PASMA), tools/zbocza_trening --rytm,
tools/biblioteka syntetyczne --rytm, tools/bieg_zboczy.sh (6. pozycja).


## Bieg urwany przez strażnika innego projektu — blokada W:\_noc_trwa (13.12)

**Wersja:** —

Objaw. Bieg zboczy 5r75 (11/12.12) skończył trening, a log urywa się
o 01:19 w teście słów — bez błędu, bez KONIEC.

Przyczyna (dziennik Windows, zdarzenie 1074): o 01:09 shutdown.exe
z komentarzem „Trening zakonczony, log zapisu: W:\_archiwum_claude\
pomiary\zapis_dyskow_20261212_0030.csv". Strażnik projektu 3D
(loguj_zapis_dysku.ps1) pilnował SWOJEGO pidu w WSL i po jego końcu
wyłączył komputer z 10-min zwłoką — razem z naszym biegiem. Nie uśpienie.

Co zrobione. srodowisko/noc_trwa.sh: póki bieg trwa, leży
W:\_noc_trwa\<nazwa>.txt (start, pid, log). Przy starcie: plik z martwym
pidem = poprzedni bieg urwany — wypisuje ostatnie wiersze jego logu
i zamknięcia Windows od jego startu (1074 z procesem i komentarzem,
6008/41 = nagłe). TERM/HUP/INT dopisują do logu „PRZERWANE sygnałem".
Podpięte w noc.sh i tools/bieg_zboczy.sh. Strażnik 3D przed wyłączeniem
czeka, póki któryś pid z W:\_noc_trwa żyje (kopia sprzed zmiany obok:
.przed_1312).

Sprawdzone (13.12, kopia w scratchpadzie): kill -9 zostawia blokadę,
następny start ją wypisuje; TERM — wpis w logu i blokada znika; odczyt
dziennika z WSL pokazał zamknięcie z 12.12 01:09 z komentarzem; strażnik
widzi żywy pid roota, martwy pomija. Pułapka po drodze: kill -0 na
procesie roota z konta bvn = EPERM (wyglądałby na martwy) — stąd ps -p.
Czego nie sprawdzono: czy przy zamykaniu Windows WSL zdąży dać sygnał
TERM — wtedy wpis „PRZERWANE" może nie powstać, ale blokada zostaje
i następny start i tak powie, co się stało.


## Prawdziwe nagrania w treningu sieci zboczy; klucz z wyrównania spóźniony o pół ramki (13.12)

**Wersja:** —

Po co. Bieg 5r75 (wyżej): sam rytm przerw w syntetykach nie poprawił
odczytu. Następny krok — okna z biblioteki próbek (SN2B, korespondenci,
zgłoszenia treningowe) obok syntetyków: prawdziwe zbocza, zaniki, QRM.

Co zrobione. tools/zbocza_trening z_biblioteki: paczki -> część zbioru
w formacie wersji 5 (X, X2, K), okna 2,56 s co 0,32 s. Pomijane: próbki
krótsze od okna (dopełnienie zerami to obraz, którego w syntetykach nie ma)
i odczyty ze słowami spoza słownika (pewnosc=odczyt: treść z odczytu
samego programu — sieć uczyłaby się własnych pomyłek). trenuj --dolacz
dokłada katalogi części bez ruszania out/zbocza/z5. bieg_zboczy.sh:
7. pozycja = katalog okien (tworzy, gdy pusty).

Wynik: 16 550 okien (SN2B 10 118, korespondenci 1 423, zgłoszenia 5 009),
ok. 10% obok 2 x 80 000 klipów syntetycznych.

Błąd znaleziony po drodze. Kontrola: zboczy_5 na oknach z biblioteki,
zgodność P>0,5 z kluczem przy przesunięciu o -4..+4 ramek. Szczyt rozmyty
między 0 a +1 (0,9642 / 0,9644) — klucz spóźniony o pół ramki.
Przyczyny dwie:
1. wyrownanie zamieniało granice ramek na sekundy jako a*DT, a ramka i ma
   ŚRODEK w i*DT — element z ramek a..b-1 trwa od (a-1/2)*DT. Syntetyki
   ze znanym kluczem (80 próbek, zboczy_5, S/N >= 6 dB): średni błąd
   zbocza +2,58 ms, mediana |b| 2,60, p95 5,60; po poprawce +0,08 / 1,40 /
   3,50 ms. „Mediana 2,5 ms" z 10.12 była tym przesunięciem, nie rozrzutem.
2. paczki cięły dźwięk od od*SR, a klucz liczyły od ramki round(od/DT);
   margines „pół przerwy" bywał poza siatką — do ±2,5 ms losowo.
Poprawka: wyrownanie.do_dzwieku (-1/2 ramki) przy zapisie próbki — wewnątrz
(jakość, _em, Viterbi) zostaje konwencja programu; od/do na siatce ramek
w paczka_zawodow i paczka_zgloszen. Statystyk długości dla Viterbiego
(11.12) to nie zmienia — liczone z różnic.

Paczki przeliczone (12 procesów, 80 min): SN2B 964 -> 968, korespondenci
312 -> 319, zgłoszenia 857 -> 857 (cięcie na siatce przesuwa kilka
dopasowań przez próg jakości). Kontrola na wszystkich oknach: szczyt na 0,
zgodność 0,9943, po obu stronach równo (0,9378 / 0,9377). Stare paczki:
W:\cw_probki\stare_przed_1312.

Sprawdzian: bieg zboczy „5b" — jak zboczy_5 (z5, 2 x 80 000, 20 epok)
+ okna z biblioteki; pomiar standardowy na końcu (zgłoszenia oceny nie są
w bibliotece — tools/podzial_zgloszen). Wynik — do dopisania.

Gdzie mieszka. tools/zbocza_trening.py (z_biblioteki, wczytaj/trenuj
--dolacz), dsp/wyrownanie.do_dzwieku, tools/paczka_zawodow.py,
tools/paczka_zgloszen.py, tools/bieg_zboczy.sh, docs/BIBLIOTEKA.md (Stan).


## Okno Qt gotowe do zastąpienia okna tkinter — języki, wersja, raport, exe (13.12)

**Wersja:** — (do 0.10)

Decyzja operatora 13.12: program przechodzi na okno Qt (tools/gui) — daje
estetykę i narzędzia pomiaru sygnału (pasy, lupa, kursory A/B, odchyłki
zboczy). Przegląd tkinter kontra Qt pokazał braki: „Zgłoś problem”
wyłączone, okno tylko po polsku, bez numeru wersji i sprawdzania nowszej,
słownik osobisty i znak operatora niepodpięte, exe budowane z tkintera.

Co zrobione.
- Języki mechanizmem Qt (operator: „nie cerowanie”): napisy po polsku
  w .ui i w kodzie (tr / QT_TRANSLATE_NOOP), tools/gui/jezyki/dekoder_en.ts
  -> .qm; python -m tools.gui.tlumaczenia (lupdate + lrelease, liczy brakujące),
  linguist.bat. Nowy język = nowy .ts. Sprawdzone: QUiLoader tłumaczy .ui
  przy ładowaniu; lupdate daje gołym tr("…") pusty kontekst (tr w jezyk.py
  tak tłumaczy). Komunikaty procesu dekodera (klucze) przez KOMUNIKATY.
  Nazwy pasów zostają kluczami (ustawienia.ini), etykiety tłumaczone.
  qtbase_<kod> — standardowe okna Qt (pliki, przyciski) w tym samym języku.
- Wersja przy przyciskach (link do wydań); nowsza na GitHubie — czerwone
  pole nad zakładkami z przyciskiem „Pobierz nową wersję” (operator:
  „żeby to widział”). Sprawdzanie jak 0.9.x (latest.json, licznik pobrań).
- Ustawienia: znak operatora (echo słownika, raport), język, „Edytuj słownik”;
  slownik_osobisty.txt zakładany ze wzorem i podpięty (SL.OSOBISTY).
- „Zgłoś problem”: raport.ui (formularz, potem wysyłka), raport z tej samej
  funkcji co 0.9.x (_zbuduj_raport — folder i język okna), radio z listy.
  Test (sesja z probki): ZIP raport.json + nagranie.flac + sesja.txt/.log,
  format cw-raport-1, radio i znak zapamiętane. Po drodze: QStackedWidget
  liczy wysokość z najwyższej strony — formularz wychodzi ze stosu.
- Exe: budowa_exe_qt.bat -> dist_qt (obok budowy 0.9.x do czasu wydania):
  freeze_support, dziennik.txt w folderze nagrań, --proba (nagranie przez
  dekoder na żywo, wynik do dziennika), --zrzut (zakładki do PNG). Pułapka:
  analiza.SIEC była ścieżką względną od bieżącego katalogu — w exe przez
  _zasob.

Pomiar (13.12): budowa 175 s; próba exe — LA3WAA x4 z ic7300_usb_LA3WAA
(dekoder w osobnym procesie działa w exe); okno po ~1,6 s od startu exe;
dist_qt 377 MB (764 pliki) wobec dist 0.9.x 293 MB (1547) — PySide6 85 MB,
llvmlite 115 MB jak dotąd. Instalatora z Qt jeszcze nie budowano (0.9.9:
84 MB).

Czego nie sprawdzono: radio przez CI-V i karta USB w exe Qt (tylko nagranie);
wysyłka MAPI z okna Qt (przycisk nie klikany w teście — wysłałby pocztę);
wygląd na innym komputerze i skali ekranu. Odbiór wyglądu — operator.

Gdzie mieszka. tools/gui/jezyk.py, tlumaczenia.py, linguist.bat, jezyki/,
raport.py, raport.ui, okno.ui (ramkaNowaWersja, grpOperator), dekoder.py
(_wersja, main), budowa_exe_qt.bat; tools/aplikacja.py (_zbuduj_raport,
_dziennik z folderem).

Uzupełnienie 14.12 — instalator. budowa_exe.bat buduje już okno Qt
(budowa_exe_qt.bat usunięty — jedna droga budowy), z próbą exe w środku
(LA3WAA, bez sprawdzania wersji — testy nie nabijają licznika startów);
WERSJA_APLIKACJI 0.10.0. Pomiar: budowa 324 s, DekoderCW_setup_0.10.0.exe
102 MB (0.9.9: 84 MB), zip 152 MB. Próba 40 s: LA3WAA x4 i początek kolejnej
stacji z pileupu (F5*YE) — nagranie ma 180 s, okno próby sięga dalej niż
13.12. Nie wydane: instrukcja (PDF) i CZYTAJ.txt opisują jeszcze okno tkinter.

Uzupełnienie 15.12 — instrukcja i CZYTAJ pod okno Qt. instrukcja_pl.html
przepisana: trzy zakładki, Źródło, Ustawienia (znak, język, bramka taktu,
słownik), Odbiór (pasy, raport RST), nowy punkt 5 „Otwórz plik — pomiar
sygnału” (lupa, zbocza, grzebień, kropki odchyłek, kursory A/B — znaczenie
kolorów sprawdzone w widok_sygnalu.py), raport w dwóch krokach, czerwony
pasek nowej wersji. Zrzuty z programu na nagraniu sesji operatora
(sesja_20261023_204213, CQ DE SQ2BVN) — ścieżka folderu na zrzutach
zastąpiona przykładową. PDF 9 stron (pierwsza próba 12 — kroki z obrazkami
przeskakiwały w całości na następną stronę). CZYTAJ.txt i README_EN.txt
pod okno Qt. Nie zmieniony: zrzut strony GitHuba (pokazuje 0.9.2) —
nowy dopiero po wydaniu 0.10.

Uzupełnienie 15.12 — dwie poprawki przed wydaniem 0.10 (wyszły przy zrzutach
do instrukcji, operator: „popraw przed wydaniem”).
- Odczyt pliku bez słownika: „Otwórz plik” wstawiał goły tekst Viterbiego —
  szary, bez spacji ze słownika („S Q2BVN”), a na żywo to samo nagranie dawało
  „SQ2BVN” na zielono. Teraz analiza zwraca znaki z czasem (znaki_z_odcinkow,
  jak pomiar standardowy) i okno przepuszcza je przez SL.koloruj z własnym
  znakiem — jak Odbior._wstaw. Sesja 23.10: CQ CMT CQ CQ CQ CQ DE SQ2BVN x3
  PSE K… — wszystko poza CMT zielone; LA3WAA: znaki i ON4AMC zielone.
- Pole S-metra bez CI-V było ciemne bez słowa (w 0.9.x podpowiadało). Teraz
  „bez CI-V — włącz w Ustawieniach”, przy włączonym CI-V poza odbiorem
  „CI-V: w czasie odbioru”; tekst za długi skraca się wielokropkiem (pierwsza
  wersja podpowiedzi nie mieściła się w polu — sprawdzone zrzutem PL i EN).


## Sklejone słowa w odbiorze na żywo — to nie tempo, to imiona (16.12)

Objaw: zgłoszenia SQ2MMX 14–15.12 (RX6FJ, R3PJN, TF3DC; 0.9.9) — na żywo
słowa sklejone: „GADROMJACEK”, „GLDRJACEKES”, „SOLIDCPYAN”. 14.12 uznałem
to za skutek zmiany tempa RX6FJ (u 53 -> 40 ms) i zaplanowałem na 0.10.1
kandydatkę jednostki z ostatnich 8 s obok 20 s.
Pomiar (odbiór na żywo bez tempa rzeczywistego, analiza w procesie, sieć
zboczy_5 numpy, bramka taktu; 4 nagrania, 465 słów): kandydatka 8 s łapie
zmianę tempa ok. 2 s szybciej, sklejeń surowo 8 -> 8, krok 316 -> 342 ms.
Nie weszła. Przyczyna sklejeń: nadawcy stawiają między słowami przerwy jak
między literami — „GL DR JACEK” 150–215 ms przy u 53 ms; „GADROMJACEK” zostaje
sklejone przy każdym u od 45 do 56 ms, rozdziela się dopiero przy 40 ms, ale
wtedy rozpada się reszta („RX 6 FJ”, „DROM”). Z czasu tego się nie rozstrzygnie
— tylko słownik, a ten imion nie zna.
Co pomogło: pole „Twoje imię” w Ustawieniach okna Qt (aplikacja/imie w
ustawienia.ini) -> dsp/slownik.WLASNE, zawsze znane słowo (kilka wariantów po
spacji). Okno po słowniku (kawałki 20 s, echo, znak SQ2MMX): sklejeń 6 -> 3,
znanych słów 203 -> 216 z „JACEK”; „ES BEST DX GL DR JACEK ES HPE CUAGN” całe
zielone. Puste pole niczego nie zmienia (bez imienia słownik działa jak
przedtem). Imię idzie też do raportu zgłoszenia (ust.imie) — widać, czy było.
Zostały SOLIDCPYAN, PERFECTCPYANDRE (TF3DC): SOLID/PERFECT nie ma w słowniku
ogólnym; dopisywać tylko z listy zwrotów, nie z tych nagrań, i z pomiarem
na 106 nagraniach. Mieszka: dsp/slownik.py (WLASNE, znane), tools/gui/odbior.py
(imie_operatora), okno.ui (edtImie). Stanowisko pomiaru: scratchpad tempo/
(stanowisko.py, kolor.py) — do przeniesienia do tools/, gdy będzie potrzebne
drugi raz.


## Diagnoza zgłoszeń: „tempo poza zakresem” tylko przy słabym odczycie (16.12)

Objaw: zgłoszenie SQ2MMX 15.12 (LZ6D w zawodach, 37,5 WPM) — automatyczna
diagnoza „tempo poza zakresem treningu”, a odczyt był dobry (TEST LZ6D,
LY3KA, DL8QS). Przyczyna: próg samego tempa (> 35 WPM), bez patrzenia na
odczyt. Pomiar na 61 zgłoszeniach SQ2MMX: udział znanych słów (słownik, słowa
2+ litery) przy 35–38 WPM 0,12–0,63, przy 21–30 WPM 0,01–0,73 — tempo samo
słabego odczytu nie przewiduje. Teraz analiza zapisuje znane_slowa, a tempo
jest przyczyną tylko przy znane_slowa < 0,3 (mediana zgłoszeń): z pięciu
zgłoszeń > 35 WPM zostają trzy (0,12 / 0,27 / 0,28), LZ6D (0,63) i EA6/EA3M
(0,34) już nie. Mieszka: tools/zgloszenia.py (diagnoza, ZNANE_SLABO).

Przy okazji: sesja.log ma piątą kolumnę — jednostka [ms] z każdego kroku
(Sesja.krok, tools/na_zywo.py). Przy sklejeniach 14–15.12 brakowało jej, żeby
z samego raportu rozstrzygnąć, czy winne tempo; trzeba było puszczać nagrania
przez silnik. Odczyt raportu (aplikacja._zbuduj_raport) bierze kolumnę 2 —
bez zmian. Sprawdzone: LA3WAA 30 s, 62 z 68 kroków z jednostką (45 ms), pierwsze
kroki przed jednostką puste.


## Zwroty rozmowy CW w słowniku (16.12)

Objaw: po polu imienia zostały sklejenia TF3DC „SOLIDCPYAN”,
„PERFECTCPYANDRE” (zgłoszenie SQ2MMX 15.12) — SOLID i PERFECT nie było
w słowniku, więc słownik nie miał czym rozdzielić. Co pomogło: dsp/slownik.ZWROTY
— ok. 60 słów z przebiegu zwykłego QSO (raport, odbiór, sprzęt, pogoda,
życzenia), spisanych z praktyki, nie z nagrań; tylko 4+ litery (trzyliterowe
SEE, YOU, DAY, NET rozcinałyby znaki wywoławcze — nie dodane, nie mierzone).
Pomiar (tools/pomiar_standardowy, zbocza_5, P z out/pomiar/p_z5_stary):
zbiór testowy 1387 / 1295 (całe pliki / okna 20 s) bez zmian; zgłoszenia
SQ2MMX 4011 -> 4046 znanych słów (część do oceny 1340 -> 1350), 15 lepiej,
0 gorzej. Odbiór na żywo, 4 nagrania 14–15.12, okno po słowniku: sklejeń
6 -> 5, z imieniem JACEK 3 -> 2 (zostały GADROMJACEK-podobne i „CPYANDRE”
— ANDRE to imię korespondenta).


## Lista źródeł: tylko wejścia z Windows (16.12)

Objaw: zakładka Źródło okna Qt pokazywała u operatora 11 pozycji, choć
ustawienia dźwięku Windows mają 3 wejścia (Mikrofon, Miks stereo, radio USB
— to ostatnie wyłączone w chwili sprawdzania). Przyczyna: lista szła wprost
z PortAudio (aplikacja._karty, jeszcze z okna 0.9.x) — każde wejście po
cztery razy (MME, DirectSound, WASAPI, WDM-KS), do tego przekierowania na
domyślne wejście i gniazdo „Wejście liniowe” widoczne tylko przez WDM-KS.
Co pomogło (decyzja operatora): na liście tylko WASAPI, czyli dokładnie
wejścia, które pokazuje Windows; bez przełącznika „wszystkie interfejsy” —
żadnego zmierzonego przypadku, gdzie WASAPI nie wystarcza, a odbiór na żywo
i próba na kluczu 16.12 i tak szły przez WASAPI. Gdy WASAPI nie da żadnego
wejścia, lista mówi „Brak wejść dźwięku — tylko odczyt z pliku”. Wybór
zapamiętany z innego interfejsu przechodzi na to samo wejście przez WASAPI
(po początku nazwy — MME obcina nazwy do 31 znaków). Sprawdzone zrzutami
(DEKODER_KATALOG w kopii): zwykły start 2 wejścia + plik; zapamiętane
„Miks stereo … — MME” -> „Miks stereo … — Windows WASAPI”; brak WASAPI ->
napis i sam plik. Z podłączonym radiem nie sprawdzone. Mieszka:
tools/gui/dekoder.py (_zakladka_zrodla).


## Kursory tylko na stojącym przebiegu (17.12)

Objaw: operator na 0.10.1 włączył kursory przy płynącym wodospadzie
(odbiór na żywo) — kursory odjeżdżają z obrazem, pomiar bez sensu, a widok
skończył zatrzymany na 0:00.000, pusty, z odczytami „nan%”. Dokładnej drogi
do pustego widoku nie odtworzyłem; hipoteza: zatrzymanie widoku (klik
w przebieg albo „na żywo”) tuż po starcie, zanim przyszły dane — powrót
przyciskiem „na żywo” albo podwójnym kliknięciem. Co zmieniono (decyzja
operatora): przycisk „kursory” jest nieaktywny, gdy przebieg płynie (na żywo
i odbiór trwa); aktywny po zatrzymaniu widoku albo odbioru; przebieg rusza
znowu -> kursory skasowane, przycisk odznaczony i nieaktywny. Sprawdzone
w oknie z nagraniem LA3WAA odtwarzanym jak z radia (DEKODER_KATALOG w kopii):
płynie -> nieaktywny i nie da się włączyć; stop widoku -> kursory A/B
działają; znowu na żywo -> znikają; Zatrzymaj odbiór -> aktywny.
Mieszka: tools/gui/widok_sygnalu.py (w_ruchu, _ruch, ruch_zmieniony),
tools/gui/podglad.py (polacz_lupe).

Dopisek 17.12 (operator): na liście i w opisie sama nazwa wejścia, jak
w Windows — bez „— Windows WASAPI”; pełna nazwa z API zostaje w ustawienia.ini
(aplikacja/karta) i w raporcie.


## Dekodujemy zawsze: demo, start z ini, Pomiar, pole wersji (18.12)

Objaw: operator „odbierał” na 0.10.1 i nie było tekstu — sesje szły
z mikrofonu Realtek, bo radio USB było wyłączone (Windows: stan Unknown),
a do odbioru trzeba było znaleźć „Słuchaj” na jednej z dwóch zakładek.
Decyzja operatora: program dekoduje ZAWSZE. Pierwsze uruchomienie: Demo
(syntetyczne CW w kółko, tools/gui/demo.py: 20 WPM, 700 Hz, S/N 3 dB —
zmierzone 18.12: 6 i 3 dB czytane bez błędu, 0 dB już „NQ”, „DECODEL”).
Potem wejście z ustawienia.ini, od razu przy starcie; kliknięcie innej
pozycji listy przełącza odbiór i zapisuje wybór. Zapamiętanego wejścia brak
(radio wyłączone): radio USB, jeśli jest, inaczej demo — nie mikrofon
komputera; ini się wtedy nie zmienia. Usunięte: „Słuchaj / Pauza / Wznów”,
„Słuchaj / Rozłącz”, „na żywo”, pole „kursory” — jeden przycisk „Pomiar”
pod wodospadem (obraz stoi + kursory; dekodowanie trwa). „Otwórz plik…”
nie zatrzymuje odbioru: obraz odbioru zbiera się w niewidocznym widoku
(dekoder.cien, WidokSygnalu.zamien_dane), tekst w pamięci; „◀ Wróć do
odbioru” oddaje oba bez dziury. Nagranie „jak z radia” po końcu wraca do
poprzedniego źródła. Czerwony pasek nowej wersji zastąpiło pole wersji
u góry: szare „wersja 0.10.1”, przy nowszej czerwone grube „Dostępna nowa
wersja X”. Pułapka znaleziona w próbie: „Wróć do odbioru” w trakcie
liczenia pliku — wynik nadpisywał obraz odbioru; teraz wynik jest pomijany.
Sprawdzone w oknie (DEKODER_KATALOG w kopii): demo od startu czyta cały
tekst; Pomiar/drugi klik; plik LA3WAA (odczyt 40 s) i powrót — 74 s obrazu
odbioru ciągłe; wybór Mikrofon -> ini -> restart słucha mikrofonu.
Nie sprawdzone: z radiem USB, w zbudowanym exe. Mieszka: tools/gui/dekoder.py
(_zakladka_zrodla, polacz, powrot, _wersja), tools/gui/odbior.py (cel,
przerysuj_tekst), tools/gui/podglad.py (Pomiar), tools/na_zywo.py
(_strumien_wav petla), tools/gui/demo.py.


## Lista źródeł sama widzi podłączone USB (19.12)

Objaw (operator): przy otwartym oknie wpiął radio USB — nowe wejście się nie
pojawiło; „Odśwież listę” też nic nie dawało. Przyczyna: PortAudio czyta
listę urządzeń raz, przy pierwszym użyciu w procesie, a przycisk pytał tę
samą, starą listę. Co pomogło: przy każdym odświeżeniu PortAudio od nowa
(aplikacja._karty(od_nowa) — w procesie okna nie gra żaden strumień, dźwięk
otwiera proces dekodera) i nasłuch komunikatu Windows WM_DEVICECHANGE
(DEVNODES_CHANGED / ARRIVAL / REMOVECOMPLETE) filtrem natywnym Qt; lista
odświeża się 1,5 s po ostatnim komunikacie i jeszcze raz po 5 s (wejście
dźwięku powstaje chwilę po urządzeniu USB). Pasek stanu: „Nowe / Odłączone
wejście dźwięku: …”. Zapamiętane w ini wejście, które się pojawiło, od razu
przejmuje odbiór (radio włączone po starcie programu); zniknięcie bieżącego
-> radio USB albo demo. Odbioru z innego wejścia ani nagrania „jak z radia”
nowe urządzenie nie przerywa. Sprawdzone komunikatem wysłanym do okna
(PostMessage) i udawanym wejściem na liście; prawdziwego wpięcia USB nie
sprawdziłem. Mieszka: tools/gui/dekoder.py (_sluchaj_urzadzen,
_zakladka_zrodla), tools/aplikacja.py (_karty).


## Czarne okienka („duchy”) przy zmianie źródła w exe (19.12)

Objaw (operator, film z 19.12): każda zmiana pozycji na liście źródeł
w zainstalowanym exe błyskała dwoma czarnymi okienkami jak terminale,
które zaraz znikały. Przyczyna: proces dekodera (spawn) pytał przy każdym
starcie gita o wersję (na_zywo._wersja: git describe + git branch) — dwa
procesy konsolowe z programu bez konsoli = dwa okienka. W exe na_zywo.WERSJA
ustawia tylko okno tkinter z 0.9.x; okno Qt wersji nie przekazywało,
a proces spawn nie dziedziczy zmiennych modułu. Skutek uboczny: w plikach
sesji z exe „dekoder: nieznana” (widać w sesjach z 19.12). Co pomogło:
okno Qt w exe przekazuje dekoderowi wersję z budowy (odbior._wersja_exe ->
cfg["wersja"]), a git (uruchomienie ze źródeł) idzie z CREATE_NO_WINDOW.
Sprawdzone ze źródeł: wersja dochodzi do pliku sesji („dekoder: TEST
0.10.1”). Brak okienek w exe — do sprawdzenia po budowie. Mieszka:
tools/gui/odbior.py (_wersja_exe), tools/na_zywo.py (_wersja).

## Pas „wejście” kłamał o sygnale; zegar na formularzu (19.12)

Objaw: film operatora 19.12 19:35-19:55 (sesja 193436, 7,0298 MHz, E7CW
w zawodach, FIL3). Do 19:47 dekoder czytał E7CW i wołających prawie czysto.
Od 19:47:45 przestał. Na pasie „wejście” dalej jaskrawe, kluczowane
prążki, za to „po obróbce” bez linii tonu, P(klucz) płaskie. Wyglądało na
„mocny sygnał, a dekoder stoi”.

Przyczyna: stacja wyszła z filtra radia (przestrojenie, filtr albo QSY —
z pliku nie widać). Moc 690-740 Hz: do 13:00 sesji szczyty 43 dB przy szumie
29, od 13:20 szczyty 33 przy szumie 28 — w filtrze sam szum. Dekoder robił
dobrze. Kłamał widok: skala od 17.12 brała tło jako 20. percentyl całego pasa
300-1200 Hz, czyli poziom SPOZA filtra (-44 dB). Szum w filtrze leży ok. 65 dB
wyżej, więc pasmo przepustowe było jednolicie czerwone, a stacje poza
filtrem (30 dB pod szumem w filtrze, na ucho niesłyszalne) świeciły jak
mocne sygnały.

Co pomogło: odniesieniem jest szum W FILTRZE — mediana każdego prążka
w czasie, z tego 85. percentyl po prążkach (`analiza.odniesienie_wejscia`).
Ten poziom na 0,45 skali, 40 dB na całą skalę. Stacja w filtrze czerwona,
pusty filtr to zielono-żółty szum, poza filtrem ciemno. Porównanie starej
i nowej skali na 6 nagraniach: E7CW w filtrze, pusty filtr, zawody 14 MHz
(sesja 190619), LA3WAA FIL2, OK1FPS FIL3, mikrofon z kluczem — w każdym
stacja widoczna, w pustym filtrze nic nie udaje sygnału. Okno na żywo na
wycinku 12:30-14:10 sesji 193436 i odczyt pliku — to samo. Instrukcja:
zdanie, jak czytać kolory pasa; zrzuty okno_pl i plik_pl nowe.

Zegar: operator nagrywa kamerą ekran i radio obok siebie (ICOM też dekoduje
CW). Zegar komputera (`lblZegar`, obok pola wersji) zgrywa film z plikiem
sesji — nazwa sesji ma godzinę startu. Odświeżany równo z sekundą.

Z tego samego przeglądu, nie ruszone: jednostka ucieka na 3u (kreska jako
kropka) w pile-upie i przy przestrajaniu — sesja 190619 (14 MHz): odtworzenie
w czasie rzeczywistym 7:26-8:26 u = 114 ms przy prawdziwych 34-38, w drugim
przebiegu 100 ms od 7:40 (wynik zależy od chwili, w której kończy się
analiza w osobnym procesie). W sesji 193436 dwa krótkie skoki (115, 165 ms),
same wróciły w kilka sekund.

Gdzie mieszka: `tools/gui/analiza.py` (WEJ_*, odniesienie_wejscia),
`tools/gui/strumien.py` (_widmo), `tools/gui/dekoder.py` (_zegar),
`tools/gui/okno.ui` (lblZegar).

## Szybkie „5NN” i „TU” w zawodach — ICOM wygrywa (20.12, nierozwiązane)

Objaw: film z kamery 19.12 23:45-23:55 (sesja 234440, 7,0368 MHz, FIL3),
na jednym kadrze dekoder IC-7300MK2 i program, zegar programu zgrywa
oba. RG6G woła CQ. Znaki wołających, „CQ RG6G” i „2N” obaj czytają
dobrze. Raport: ICOM „DL5RMH 5NTON TU RG6G”, „K4BAI 5NN 2N TU RG6G”,
„RN4HAB 5NN 2N TU RG6G”; program „DL5RMH ATE 2N”, „K4BAI ATE 2N TT RG6G”,
„RN4HAB AEE 2N E TT”. Pierwszy zarejestrowany przypadek, w którym radio
czyta lepiej (film 23:17-23:32 z LZ7J: program równo albo lepiej, ICOM
śmieci przy strojeniu).

Przyczyna (zmierzone w pliku sesji, obwiednia 750 Hz): keyer RG6G nadaje
„5NN” i „TU” ponad 2x szybciej. Reszta: kropka 41-47 ms, kreska 100-119,
przerwa w znaku 19-27 ms (ok. 30 WPM, jednostka ok. 40 ms). „5NN”: kropka
29-32 ms, przerwa w znaku 10-15 ms, między znakami ok. 54 ms (jednostka
15-18 ms, 65-80 WPM). Przy jednej jednostce na okno (35 ms) przerwy 10-15 ms
znikają, kropki się zlewają: 5NN -> ATE/ATT/NET/AEE, TU -> TT. ICOM
dopasowuje tempo do elementu.

Wzorzec: `probki/ic7300_usb_RG6G_7037kHz_FIL3_20261219_2347.wav` (360 s,
23:47:25-23:53:25), w `nadane:` tylko to, co radio odczytało czysto.
Punkt wyjścia (`analiza.analizuj`): z 44 oczekiwanych słów 29 z bramką
taktu, 31 bez; brakuje dokładnie 6x 5NN i 7x TU (0 z 13).

Do zrobienia (decyzja operatora 20.12: wzorzec najpierw): gramatyka zwrotów
(pomysł 31.10) z „5NN”/„TU” w innym tempie, albo krótkie przejście
Viterbiego na szybszą jednostkę. Mierzyć na tym wzorcu i na zestawie
halucynacji (szybsza jednostka = więcej śmieci z szumu?).

## Szybka jednostka w Viterbim (20.12)

Dalszy ciąg „Szybkie 5NN i TU” (wpis wyżej). Decyzja operatora: dodać
szybszą jednostkę. Operator: „5NN” to skrót od 599 (cyfry skrócone,
N = 9) — 9 długo się nadaje.

Co zrobione: `dsp/viterbi.py` — drugi komplet stanów (K1s, K3s, PZs, PLs),
elementy z jednostką SZYBKIE x u, przerwy jeszcze x SZYBKIE_PRZERWY,
KARA_SZYBKICH za każdy szybki element; przejście tempa tylko przez PS/CI.
Na wyjściu te same nazwy odcinków. Pierwsza próba (0,45 u) nic nie dała:
szybka kropka to 30 ms, nie 15 — keyer dokłada kropkom stałe ms, więc
szybka jednostka to ok. 0,6-0,7 wolnej, a przerwy względnie krótsze.

Pomiar (siatka na wzorcu RG6G, potem pomiar standardowy zbocza_5,
p_z5_stary, bez -> 0,7/0,6/kara 1):
- wzorzec RG6G 31 -> 36 z 44 (TU 0 -> 5 z 7, CQ częściej — część CQ też
  szybka); 5NN dalej 0 z 6: wychodzi WNN/GNT/AENT. N już dobre, piątki
  sieć nie rozdziela (dwie z pięciu przerw tylko do P 0,3-0,5 na 2 ramki).
- zbiór testowy 1387/1295 -> 1387/1294
- zgłoszenia SQ2MMX 4244 -> 4283 (ocena 1350 -> 1352)
- negatywy z bramką: nośna 0,71 -> 0,79, AM 4,88 -> 5,16, SSB 1,90 i pokój
  0,91 bez zmian
- wariant 0,6/1,0/kara 0: SQ2MMX 4306, ale pokój 0,91 -> 1,32, nośna
  0,71 -> 1,11 — odrzucony
- czas: 3 kandydatki na 12 s P 19 -> 25 ms na krok; diag.py 121/121.

Zostaje: „5” z szybkiego 5NN. Viterbi nie odtworzy przerwy, której nie ma
w P — albo sieć (trening z szybkimi wstawkami), albo gramatyka zwrotów
(pomysł 31.10: „?NN” po znaku wywoławczym jako 5NN). Nie sprawdzone na
żywo z radiem.

Gdzie mieszka: `dsp/viterbi.py` (SZYBKIE, SZYBKIE_PRZERWY, KARA_SZYBKICH,
_gramatyka), wzorzec `probki/ic7300_usb_RG6G_7037kHz_FIL3_20261219_2347`.

## Zniekształcenie nadajnika DELTA w Viterbim; wzorzec LZ1ZF (20.12)

Objaw: film z kamery 20.12 11:11-11:17 (14,014 MHz). LZ1ZF w zawodach.
ICOM: „RK4NB 5NN 28 TU LZ1ZF”, „CQ LZ1ZF LZ1ZF TEST”. Program z szybką
jednostką z 19.12: „RK4NB E T T 28”, „R5FU EE T TE 28”, „CQ LZ1ZF LZ1ZF T E T”.
Keyer LZ1ZF przyspiesza 5NN i TEST ok. 0,75x i nie skraca przerw (kropka
24-27, przerwa 28-30 ms; zwykle 34/37). Współczynnik przerw 0,6, dobrany
pod RG6G, tu szkodził. Film 10:54-11:00 (IU0PVM, bez szybkich wstawek):
stary i nowy Viterbi identycznie (5NN 15, TU 15, TEST 51) — program
lepszy od ICOM-a w większości wymian.

Pomysł operatora: nadajnik nie włącza się i nie wyłącza w mikrosekundę (tor
formujący: narastanie i wygasanie obwiedni), więc każdy element jest
dłuższy o stałe DELTA ms, przerwy krótsze — względnie DELTA/u, niewidoczne
przy wolnym tempie, przy szybkim do zaniku przerwy (granica czytelności).
Jak Doppler: systematyczne zniekształcenie mierzone z sygnału i odejmowane.
Pomiar na obwiedni tonu potwierdza: RG6G +10 ms przy 30 WPM i +9 w szybkim
5NN; LZ1ZF -1 / -2 ms.

Ważne: w P sieci DELTA wygląda inaczej — sieć sama częściowo odkręca wagę
(RG6G w P: kropka 35, przerwa 35 ms), a u LZ1ZF przesadza (kropka 25,
przerwa 45 ms, DELTA -10 ms). Dlatego DELTA liczone z P:
`viterbi.delta_stacji` = (mediana kropek - mediana przerw w znaku) / 2,
w każdym oknie, najwyżej 0,4 u i 15 ms, przy < 8 kropkach/przerwach 0.
Wzorce Viterbiego: elementy n·u + DELTA, przerwy m·u - DELTA (wolne
i szybkie stany). Współczynnik przerw usunięty.

Pomiar (wzorce RG6G /44, LZ1ZF /65; standardowy zbocza_5 p_z5_stary):
- bez szybkich: 31 / 49; test 1387/1295; SQ2MMX 4244 (ocena 1350);
  negatywy nośna 0,71 AM 4,88 SSB 1,90 pokój 0,91
- 19.12 (0,7, przerwy 0,6, kara 1): 36 / 49; 1387/1294; 4283 (1352);
  0,79 5,16 1,90 0,91
- 0,7 kara 0 bez DELTA: 34 / 62; 1387/1295; 4321 (1367); 1,11 5,18 1,90 1,09
- 0,7 kara 0 z DELTA: 34 / 63; 1387/1293; 4332 (1371); 1,27 5,26 1,90 1,15
- PRZYJĘTE 0,7 kara 0,5 z DELTA: 33 / 63; 1387/1293; 4331 (1375);
  1,03 5,16 1,90 1,00 (bez bramki nośna 24,1 wobec 27,9-28,0)
LZ1ZF: 5NN 7 z 7, TEST 8 z 8. RG6G: 5NN dalej 0 z 6. Czas 3 kandydatek na 12 s P
26 ms (było 19). diag.py 121/121. Na żywo nie sprawdzone.

Gdzie mieszka: `dsp/viterbi.py` (DELTA*, delta_stacji, SZYBKIE, KARA_SZYBKICH),
wzorzec `probki/ic7300_usb_LZ1ZF_14014kHz_FIL3_20261220_1114` (210 s, prawda
z ICOM-a na filmie).

## Zmiana tempa na przerwie między znakami; wzorzec R5DC (20.12)

Objaw: film z kamery 20.12 12:29-12:40 (14,014 MHz), R5DC woła „R5DC R5DC
TEST”. ICOM: „R5DC R5DCTEST”; program (z DELTA): „R5DC R5DCT ST” za każdym
razem. Obwiednia tonu: znak kropka 50, przerwa 30, kreska 131 ms; „TEST”
doklejone przerwą 108 ms (międzyznakową) i szybsze: T 101, E 41, przerwy
między literami 79, S z przerwami 20 ms.

Przyczyna: sieć widzi „E” wyraźnie (P > 0,9 przez 40 ms). Viterbi pozwalał
zmienić tempo (szybkie stany) tylko na PS/CI — żeby przejść na szybkie
„TEST”, wstawiał przerwę słowną 210 ms, połykając „E”.

Co pomogło: przejście PL <-> szybki element (PLs <-> wolny) z karą
KARA_ZMIANY_PL = 4 (log). Bez kary: SQ2MMX 4331 -> 4269 (ocena 1375 -> 1363),
negatywy nośna 1,03 -> 1,19, SSB 1,90 -> 2,00. Z karą 4: test 1387/1293,
SQ2MMX 4331 (ocena 1376), negatywy 1,03 / 5,16 / 1,90 / 1,00 — jak bez
zmiany. Wzorzec R5DC (9 x „R5DC R5DC TEST”, 27 słów): 19 -> 27; ten sam
wynik dla kar 0-8. RG6G 33/44 i LZ1ZF 63/65 bez zmian. diag.py 121/121.
Kara przejścia wymagała nowego argumentu `pkara` w `_naprzod` (numba).

Inne z filmu: wymiany „5NN 2N” (RN5AA, YT1XC, SQ9FQY, EA3AVV, F1ADG, SV9MBH,
SP2MHS, SM6IQD, YO5BDL, R6DX, PG0T, S50DK, DA2K, UA6GO) program czyta co
najmniej jak ICOM, często czyściej (YT1XC: ICOM „TYT1XC EINN 2N”). Film
12:19 (I3FIY): program ok. 15 x I3FIY wobec ok. 10 czystych u ICOM-a.

Gdzie mieszka: `dsp/viterbi.py` (ZMIANA_NA_PL, KARA_ZMIANY_PL, _gramatyka,
pkara), wzorzec `probki/ic7300_usb_R5DC_14014kHz_FIL3_20261220_1239`
(55 s, prawda: ICOM + liczba powtórzeń z obwiedni).

## RG6G drugi raz: wstawki 0,6, nie 0,7 — wybór tempa odrzucony (20.12)

Film z kamery 20.12 12:56-13:14 (14 MHz). EA6N (12:56-13:02): program co
najmniej jak ICOM. RG6G (13:04-13:14): ICOM „5NN 2N”, „TU RG6G”, „CQ RG6G”;
program (wersja z 12:12, DELTA, bez zmiany tempa na PL) „RNT 2N”/„RNN 2N”,
„TET RG6G”, „TNMT/CMT RG6G”. Obwiednia (YU1XO, 13:11): zwykle kropka 44,
przerwa 32, kreska 119 ms; 5NN i TU: kropka 27-29, przerwa 16-20, kreska
71-74 — 0,6 zwykłego tempa (LZ1ZF: 0,75). „2N” zwykłym tempem.

Na fragmencie 13:08-13:14 (370 s): TU RG6G / CQ RG6G przy 0,7: 5 / 5,
przy 0,65 i 0,6: 8 / 9-10. Ale 0,6 psuje LZ1ZF (63 -> 49/65).
Próba: odczyt dla wariantów 0,6 i 0,7, wygrywa lepszy wynik na ramkę (jak
przy jednostce). Okna 12 s: RG6G 32/44, LZ1ZF 58/65, R5DC 27/27, fragment
TU 8 CQ 8 — najlepsze z obu. Pomiar standardowy wobec samego 0,7:
SQ2MMX 4331 -> 4337, ale ocena 1376 -> 1369; negatywy nośna 1,03 -> 1,19,
AM 5,16 -> 5,25, pokój 1,00 -> 1,09; czas Viterbiego 37 -> 74 ms na krok.
ODRZUCONE (zysk na jednej stacji, strata na danych do oceny). Zostaje 0,7.

5 w szybkim 5NN RG6G dalej nieczytelne (sieć nie rozdziela kropek 27 ms
z przerwami 18 ms). Do rozważenia: gramatyka zwrotów (?NN po znaku -> 5NN)
albo trening z szybkimi wstawkami.


## Pas pod oknem: próg na widmie, S-metr zegar, sugerowany RST (0.10.2, 20.12)

Wizja operatora 20.12 (pomysly/front_pas/POMYSL.md, przekazana z sesji
COBRA1 3D): zmian w silniku nikt nie widzi, wygląd ma pokazać, że projekt
żyje (latest.json: 12 pobrań, 71 uruchomień). Zamiast wiersza „ton nad
szumem / suwak progu / S-metr paskiem / raport literami” — trzy panele 1:1:1
(tools/gui/pas.py, ramka `ramkaPas` w okno.ui).

Pułapka sprawdzona przed rysowaniem: suwak nie ustawiał poziomu prążka FFT,
tylko próg blokady `prog_db` w dekoderze — ile dB ton nad podłogą
(`nad_szumem_db` z obwiedni, na_zywo). Linia progu na zwykłym widmie
wyglądałaby dobrze, a znaczyła co innego. Dlatego: widmo rysowane w dB nad
szumem w filtrze (pas „wejście”, analiza.skala_wejscia), a złota kropka
i trójkąt to `nad_szumem_db` dekodera — TA wielkość idzie do porównania.
Kreska ciągnięta liniowo w %, 0-100 % = 0-40 dB; do dekodera dopiero po
puszczeniu myszy (decyzja operatora 20.12). Widmo z u8 pasa „wejście” sięga
tylko 22 dB nad szumem (0,55 skali) — silna stacja ma płaski wierzchołek,
kropka dekodera i tak pokazuje prawdę.

Sprawdzone w oknie ze źródeł na LZ1ZF (11:14): próg 0 % — tekst jak w 0.10.1;
30 dB (ton 23 dB) — zero znaków, „zapas −7 dB”; 12 dB — „OZF TEST RW3AI 5NN
28 E TU LZ1ZF CQ LZ1ZF LT”. Bez CI-V zegar i RST szare (tak chciał
operator: RST tylko z S z radia). Z radiem przez CI-V — nie sprawdzone,
czeka na operatora.


## S-metr zegar pokazywał S7 przy S1 na radiu (0.10.2, 20.12)

Objaw: operator po instalacji 0.10.2 — radio S1, zegar S7. Przyczyna: zegar
szedł z dBm po kalibracji IC-7300MK2 (tools/radio/smetr.dbm), a przy słabym
sygnale kalibracja daje tylko granicę z najniższego zmierzonego punktu:
bez P.AMP każde CI-V poniżej ~55 to „≤S7 (≤−87 dBm)” (AMP1 ≤S5, AMP2 ≤S4).
Stary pasek miał ten sam napis, ale wskazówka zrobiła z granicy wartość.
Co pomogło: `smetr.s_radia(civ)` — skala z opisu CI-V (0 = S0, 120 = S9,
241 = S9+60), czyli to, co na ekranie radia; z niej zegar i S w sugerowanym
RST (wizja pasa: „radio podaje S9, wskazówka staje na S9”). dBm po
kalibracji zostają w zapisie sesji i raporcie. Sprawdzone rysunkiem dla
CI-V 13/67/120/180/241 -> S1/S5/S9/S9+30/S9+60; z radiem — u operatora.


## S-metr zegar czytelniejszy (0.10.2, 20.12)

Operator po instalacji: „istotne dane bez koncentracji”. Łuk spłaszczony
(promień 2,2 szerokości panelu, łuk na całą szerokość), liczby skali
i odczyt 16 pt zamiast 8, linie 2× grubsze (łuk 4,8, kreski 2,8, wskazówka
4,4). Przy S1–S9 na 60 % łuku „+20+40+60” w 16 pt się sklejały — teraz
połowa łuku na S1–S9, połowa na +60 dB.


## Próg przestawiany kliknięciem w widmo (0.10.2, 20.12)

Zrzut operatora 18:41: próg 85 % (34 dB), stacja 12 dB, „zapas −22 dB” —
dekoder nic nie pokaże. 34 dB nie mogło przyjść ze starego suwaka (maks.
30), więc z nowego pasa. Hipoteza: kliknięcie gdziekolwiek w panel widma
przenosiło kreskę w to miejsce. Teraz ruszyć można tylko chwyconą kreskę
lub kulkę (±10 px); sprawdzone QTest: klik daleko — próg bez zmian,
ciągnięcie kreski — nowy próg po puszczeniu.


## Sieć zboczy z szybkimi wstawkami (zbocza_5s, 20.12)

Po filmach RG6G: szybkie 5NN/TU/CQ to 0,6 tempa (kropka 27-29 ms), poza
zakresem treningu (10-40 WPM). Bieg `tools/bieg_zboczy.sh 5 80000 20 2 5s 0
'' 0.3`: 30 % klipów z wstawką 0,55-0,8 tempa (generator e010f0d), 2×80 000
próbek, 18 epok (13:53-20:02), najlepsza val_loss 0,0575 (ep. 17).

Pomiar standardowy, ten sam Viterbi (7fc588e), zbocza_5 -> zbocza_5s:
zbiór testowy 1387/1293 -> 1378/1287; SQ2MMX 4331 (ocena 1376) -> 4155
(ocena 1341); negatywy z bramką [zn/min] nośna 1,03 -> 0,32, AM 5,16 -> 3,26,
SSB 1,90 -> 0,70, pokój 1,00 -> 0,26. Bez bramki nośna gorzej (25,8 -> 47,8).
Nagrania z kamerą (okna 20 s): RG6G 26 -> 32/44 (5NN 0 -> 3, TU 0 -> 3),
LZ1ZF 59 -> 60/65, R5DC 21 -> 21/27.

Wniosek: cel trafiony (pierwsze szybkie 5NN RG6G) i mniej śmieci, ale
ocena SQ2MMX −2,5 %. Do programu na razie NIE (decyzja operatora); model
w runs/zbocza_5s, logi out/zbocza/bieg_5s.log i pomiar_zb5s.txt (na W:).


## Wyrocznia tempa: ile da lepsze śledzenie jednostki (20.12)

Pytanie operatora: CLL (pętla na szczycie cepstrum) albo sieć rozpoznająca
zmiany tempa? Najpierw górna granica: tools/wyrocznia_tempa.py wybiera
jednostkę ZNAJĄC prawdę (siatka 25-150 ms co 4 % + kandydaci programu, obie
tabele), okna składa ta sama funkcja co program. Zbiór testowy (106 plików,
1675 słów), P zbocza_5, bramka taktu:
  całe pliki  1387 -> 1405 (+1,3 %)
  okna 20 s   1293 -> 1326 (+2,6 %)
  okna 8 s    1123 -> 1155 (śledzenie co 8 s gorsze od okien 20 s nawet z wyrocznią)
Zysk rozłożony po 1-2 słowa na plik; jednostka programu > 15 % od wyroczni
w 14 plikach, prawie same klucz ręczny (program 0,64 jednostki wyroczni).
Szybkie wstawki: przy znanym czynniku RG6G 0,6 — 35/44 zamiast 33 (wcześniej 20.12).

Wniosek: na tym zbiorze tempo nie ogranicza — żaden estymator nie da więcej
niż ~2-3 %. CLL / sieć tempa odłożone; wrócić, gdy będą nagrania pile-upów
z prawdą (tam tempo skacze między stacjami — w zbiorze ich prawie nie ma).
Rozmowa z operatorem: pochodna jednostki nie nadaje się do skoku tempa
(makro w programie zawodów: 5NN/TU szybciej); skok = tempo stałe w kawałkach,
a to robi już Viterbi (dwa tempa, zmiana na PL z karą 4). Pomysł na później:
czynnik wstawek zapamiętany per znak wywoławczy (makro stacji jest stałe).

## Tolerancja jednostki: jak daleko od dobrego tempa dekoder jeszcze czyta (20.12)

Pytanie operatora: czy zrobić bank pasm prędkości (jak szereg E rezystorów)
i dać Viterbiemu wybór. Najpierw tolerancja: jednostka wyroczni w oknie 20 s
razy f, zbiór testowy, 467 okien (`tools/tolerancja_jednostki.py`, krok 4 %).

Słowa względem jednostki wyroczni: f 0,92 → 96,5 %, 0,89–0,79 → ok. 91 %,
0,70 → 83 %, 0,62 → 55 %; w górę 1,17 → 96 %, 1,32 → 95 %, 1,43 → 92 %,
1,55 → 82 %, 1,68 → 63 %. Pasmo 90 %: ok. 0,77–1,46.

Krzywa jest niesymetryczna: za długą jednostkę dekoder znosi lepiej.
Hipoteza: ratują ją stany szybkie ×0,7 (1/0,7 = 1,43 — tam kończy się
półka). W dół takiego pasma nie ma, stąd ostrzejszy spadek.
Wniosek do sprawdzenia: nie pięć pasm, tylko lustro stanów szybkich —
pasmo wolne ×1,4; razem trzy pasma 0,7 / 1 / 1,4 pokrywają ok. 0,55–2.
Sumy słów są zawyżone (okno oceniane wobec prawdy całego pliku);
porównywać tylko kształt.

## Pasmo wolne x1,4 i częstość liter w Viterbim: dwie próby bez wdrożenia (20.12)

**Pasmo wolne.** Z pomiaru tolerancji (wpis wyżej) wynikało lustro stanów
szybkich: trzeci komplet stanów K1/K3/PZ/PL z jednostką x1,4, kara 0,5 za
element, zmiana tempa jak dla szybkich. Pomiar standardowy zbocza_5
(p_z5_stary), Viterbi podmieniony w locie, repozytorium nietknięte:
zbiór testowy 1387/1293 -> 1387/1293, SQ2MMX 4331 (ocena 1376) -> 4328
(1377), negatywy z bramką nośna 1,03 -> 0,95, AM 5,16 -> 5,12, SSB 1,90,
pokój 1,00 -> 0,91; nagrania z kamery (LZ1ZF 59/65, R5DC 21/27, RG6G 26/44)
bez zmian; czas +9 %. Zysku brak -- nie wprowadzone.

**Częstość liter (pomysł operatora).** Viterbi ze stanami znającymi pozycję
w drzewie kodu (`tools/proba_drzewa_kodow.py`): ostatni element litery
wchodzi do wspólnego stanu KE1/KE3, tam dochodzi LAM*log(P*K). Częstości
z prawdy zbioru testowego bez bieżącego pliku (leave-one-out); najczęstsze
S, N, Q, E -- nie książkowe E, T, A, jak operator przewidział.

| LAM | okna 20 s | całe | SQ2MMX (ocena) | negatywy nośna/AM/SSB/pokój | LZ1ZF |
|---|---|---|---|---|---|
| program | 1293 | 1387 | 4331 (1376) | 1,03/5,16/1,90/1,00 | 59 |
| 0 | 1283 | 1388 | 4638 (1443) | 1,11/5,25/1,90/1,00 | -- |
| 0,5 | 1282 | 1388 | 4693 (1454) | 1,27/5,47/2,00/1,21 | -- |
| 1 | 1281 | 1389 | 4730 (1478) | 1,43/5,72/2,00/1,26 | 54 |
| 2 | 1282 | 1388 | 4730 (1497) | 1,43/6,02/2,30/1,68 | 52 |

Sama częstość (LAM > 0) szkodzi: więcej halucynacji, LZ1ZF gubi 5NN
(7 -> 3 -> 1, „SENN": piątka rzadka, S częste), w tekście mnożą się E.
Ciekawe jest LAM 0 -- samo drzewo, czyli tylko kody z tabeli, bez „*":
zgłoszenia SQ2MMX +307 słów (ocena +67, +4,9 %), np. „9* CB M" ->
„9A1CBM", „DEF*SZF*SZPSE" -> „DE F4FS ZF4FSZ PSE". Znak spoza tabeli
rozbijał słowa; z drzewem Viterbi wybiera najbliższy istniejący kod.
Ale zbiór testowy -10 słów w oknach. Hipoteza: tam „*" działał jak
bezpiecznik dla śmieci. Do zbadania, które pliki tracą, zanim LAM 0
pójdzie do programu. Wniosek ogólny: wiedza językowa na poziomie zwrotów
(5NN, TU, znaki), nie pojedynczych liter.

## Drzewo kodów po poprawce brzegu okna: kandydat do programu (20.12)

Dalszy ciąg wpisu wyżej. Straty zbioru testowego przy LAM 0 (-10 słów)
miały jedną przyczynę: 9 z 10 to „599" -> „EH 99" w kopiach jednego
nagrania (qso5_cyfry). Piątka wypadała na końcu okna 20 s; program kończył
okno w przerwie wewnątrz znaku, a drzewo nie miało przerwy po pełnej
literze — rozbijało ją na E + H. Dodany ślepy stan „PZ|KONIEC" (przerwa
po pełnej literze, tylko na końcu okna).

Pomiar standardowy (zbocza_5, p_z5_stary), program -> drzewo:
zbiór testowy 1387/1293 -> 1388/1295 (3 pliki lepiej, 1 gorzej: sesja
„CQ CQ" -> „CQC TK"); SQ2MMX 4331 (ocena 1376) -> 4645 (1444, +4,9 %);
negatywy z bramką nośna 1,03 -> 1,11, AM 5,16 -> 5,25, SSB 1,90, pokój
1,00 bez zmian; kamera LZ1ZF 59 -> 58 (LZ1ZF -> DZ1ZF raz), R5DC 21,
RG6G 26 bez zmian. Zysk w zgłoszeniach jest prawdziwy w tekście („9* CB M"
-> „9A1CBM", „DEF*SZF*SZPSE" -> „DE F4FS ZF4FSZ PSE").
Koszt: Viterbi 56 -> 232 ms na okno 20 s (stanów 10 -> ok. 130; pomiar
przy obciążonej maszynie, stosunek ok. 4x). Do decyzji operatora: wpięcie
do dsp/viterbi.py i sprawdzenie odczytu na żywo (czas!).

## Wibrograf tempa, prostowanie czasu, trzaski, atomy — kolejka 20.12, pkt 6/7/9/16

**Wibrograf tempa (pkt 6, pomysł operatora — jak wibrograf do kalibracji
stoperów w wojsku).** `tools/wibrograf.py`: próbka jednostki z pary
element + następna przerwa ((d_el + d_prz)/(k_el + k_prz) — stałe DELTA się
znosi), śledzenie w log z odrzucaniem odstających i skokiem po 3 odstających
w tę samą stronę. Obrazy: `out/wibrograf_LZ1ZF_0-30s.png`,
`out/wibrograf_RG6G_150-180s.png`. Prostokąt jest: LZ1ZF 34 WPM, na
„TEST" (1,7 s, 25,5 s) i „5NN" (8,3 s) skok do ok. 45 WPM i powrót; RG6G
34 WPM, wstawki 40-57 WPM. Są też fałszywe dołki do ok. 28 WPM tam, gdzie
P słabo oddziela elementy (hipoteza: zła klasa elementu).

**Prostowanie czasu (pkt 7, pomysł operatora): NIE.** P przepróbkowane
czasem własnym tau = całka k/u(t) dt z wibrografu, Viterbi z jedną
jednostką. Pomiar standardowy (program: test 1293, SQ2MMX 4331/ocena 1376,
negatywy nośna 1,03 AM 5,16 pokój 1,00):
- tylko prostowane: test 1263, SQ2MMX 3832 (1186), nośna 3,17 AM 6,17 pokój 1,85;
- prostowane w obie strony: 1266, 3601 (1127), 3,09 / 6,17 / 2,12;
- prostowane i zwykłe konkurują: 1293, 4316 (1362), 2,30 / 5,49 / 1,79.
Kamera: RG6G 26 -> 28-31 (TU 0 -> 3), LZ1ZF 59 -> 47-53. Przyczyna:
wibrograf na szumie i słabych fragmentach „widzi" tempo i rozciąga szum
w elementy („MTMT TTTT" w zgłoszeniach), halucynacje x2-3. Stany szybkie
w Viterbim robią to samo bezpieczniej (zmiana tempa ma koszt).

**Trzaski (pkt 9): obecnej sieci nie szkodzą.** Syntetycznie: 30 tekstów
prawdy zbioru testowego, synth_cw 20-35 WPM, szum biały 0,06 i 0,15,
trzaski `radio.add_qrn` 0/1/3/10 na sekundę, amplituda x1 i x3 tonu.
Słowa: szum 0,06 — 396 bez trzasków, 396-397 z trzaskami (każda
gęstość); szum 0,15 — 399 wszędzie. Sam szum + 10 trzasków/s x3:
0 znaków (bramka). Zastrzeżenie: to trzaski tego samego rodzaju co
w treningu i dokładane za filtrem, bez ARW radia. Prawdziwy test: linia
110 kV i wyładowania (ARW pompowane trzaskiem może wygaszać elementy).
Detektor QRN — na razie jako wskaźnik dla operatora, nie dla dekodera.

**Atomy (pkt 16, prototyp).** Surowy dźwięk, ramka 64 ms co 10 ms, pasemko
ton +-150 Hz, matching pursuit garbem okna Hanna (do 4 na ramkę, > 8 dB nad
podłogą). `out/atomy_radio1.png` (dwie stacje 55 Hz): stacja 789 Hz pod
naszą 845 Hz widoczna jako ciągły pas „QRM niżej" — dobrze. Ale „QRM wyżej"
kopiuje dokładnie rytm naszej: to boczne prążki NASZEGO kluczowania, nie
obca stacja; znacznik QRN odpala na zboczach naszej silnej stacji (trzaski
klucza). Do zrobienia: atom zsynchronizowany z naszym i słabszy = nasze
pasmo boczne; QRN tylko poza zboczami naszego.

## Macierz QRM, blokada przeskoku tonu, pętla na dwóch sąsiadach (21.12, kolejka pkt 14/17)

**Macierz prymitywów QRM (pomysł operatora).** `tools/macierz_qrm.py`:
nagrania kluczownika (17 WPM), szum z banku, S/N 10 dB, ton z radia =
ton docelowej; sąsiad z lewej / z prawej / z obu stron / z obu bez naszej
x df x poziom sąsiada. 12 nagrań, 98 słów „tylko naszej" = 100 %:

```

tylko nasza razem: 98 słów (= 100 %)

L: procent słów naszej
   df\poz    -10 dB    +0 dB    +6 dB   +12 dB
     10 Hz       81%       0%      19%      19%
     20 Hz      100%      99%      84%      20%
     30 Hz      100%     100%     100%      88%
     50 Hz      100%     100%     100%     100%
     80 Hz      100%     100%     100%     100%
    150 Hz      100%     100%     100%     100%

P: procent słów naszej
   df\poz    -10 dB    +0 dB    +6 dB   +12 dB
     10 Hz       83%       3%      16%      13%
     20 Hz      100%     100%     100%      48%
     30 Hz      100%     100%     100%      93%
     50 Hz      100%     100%     100%     100%
     80 Hz      100%     100%     100%     100%
    150 Hz      100%     100%     100%     100%

LP: procent słów naszej
   df\poz    -10 dB    +0 dB    +6 dB   +12 dB
     10 Hz       15%       0%       2%      16%
     20 Hz      100%      29%      24%      21%
     30 Hz      100%     100%      98%      21%
     50 Hz      100%     100%     100%      22%
     80 Hz      100%     100%     100%     100%
    150 Hz      100%     100%     100%     100%

LP-: znaki/min bez naszej (halucynacje)
   df\poz    -10 dB    +0 dB    +6 dB   +12 dB
     10 Hz      62.0     64.0     64.0     64.9
     20 Hz      63.8     63.8     64.5     64.2
     30 Hz      58.2     63.9     63.9     64.2
     50 Hz      61.4     63.9     63.9     64.1
     80 Hz      56.4     64.1     64.4     64.4
    150 Hz      53.8     64.2     64.2     64.2
```

- Jeden sąsiad: granica ok. 20 Hz przy równym poziomie, 30 Hz przy +12 dB.
  Fizyczna granica df*u ~ 1 dla 17 WPM (u ok. 70 ms) to ok. 14 Hz —
  sieć jest blisko niej.
- Sąsiedzi z obu stron: +12 dB zabiera słowa nawet przy 50 Hz (22 %), choć
  jeden taki sąsiad nic nie psuje.
- Bez naszej stacji dekoder czyta sąsiadów (ok. 64 zn/min) nawet 150 Hz
  obok — tekst obcej stacji w QSO operatora.

**Przyczyna „obie strony, 50 Hz, +12 dB" (pkt 17, do zrobienia).** Diagnoza
na 4 przypadkach: kasowanie obcych, obcinanie poziomu — bez znaczenia (te
same słowa); pętla tonu w 96-100 % czasu siedzi na DOLNYM sąsiedzie mimo
tonu z radia. Hipoteza: test wybitności przy tonie radia (`KL_RADIO_WYBITNOSC_DB`
8 dB ponad pierścień 15-40 Hz, cichsza strona) — przy dwóch silnych sąsiadach
ich pasma boczne zapełniają pierścień z obu stron, nasza „nie wystaje",
pętla bierze najgłośniejszą. Poprawka ostrożnie: ten próg chroni przed
szumem na tonie radia (HISTORIA, szum przy 760 Hz 4,2 dB); mierzyć test_tonu
+ macierz.

**Blokada przeskoku tonu 60 Hz (decyzja operatora: sprawdzić).** Z tonem
z radia pętla nie odchodzi dalej niż 60 Hz — dalej trzyma ton radia (słucha
ciszy). W nagraniach testowych z tonem z radia nasza stacja nie odchodzi od
niego dalej niż 22 Hz (p95), zgłoszenia SQ2MMX tonu z radia nie mają.
Wynik: zbiór testowy 1387/1293 = program, kamera 59/21/26 = program,
macierz bez zmian, a bez naszej stacji: sąsiedzi 80 Hz 0-6 zn/min, 150 Hz
0-1 (było ok. 64). Kandydat do programu bez kosztów (dsp/tune.track_tone).

**Atomy v2 (pkt 16).** Odrzucone atomy > 12 dB słabsze od naszej w tej samej
ramce i QRN w +-2 ramki od zbocza naszej. Pas „QRM wyżej" w radio1 został —
to nie pasmo boczne, tylko intermodulacja: nasza 845, sąsiad 789 Hz,
nagranie przesterowane (mikrofon) -> 2*845-789 = 901 Hz, dokładnie tam
i tylko gdy obie nadają. Rozkład na atomy sam pokazał zniekształcenie toru.

**Pkt 8 (CUSUM)** — wykrywanie punktu zmiany jest w wibrografie (prostokąt
na 5NN widać), użycie do prostowania czasu szkodzi (wpis wyżej): zamknięty.
**Pkt 13 (czynnik wstawek dla znaku)** — nie do zmierzenia na zbiorze
testowym; czeka na nagrania zawodów z wieloma QSO tej samej stacji.

**Pkt 17 — pomiar wybitności (21.12): to nie próg, tylko fizyka.** Wybitność
szczytów w +-25 Hz od tonu radia (sąsiedzi 50 Hz, +12 dB, 4 nagrania):
jeden sąsiad — mediana 4,9-7,3 dB (ponad pierścień 15-40 Hz), dwóch — ok.
0 dB (25. centyl pierścienia zamiast mediany: 0,7-1,3 dB). Pierścień jest
w całości pod spódnicami widm kluczowania dwóch silnych stacji: na naszej
częstotliwości ich pasma boczne mają tyle co nasza. Obniżenie progu tego
nie rozwiąże (szum przy tonie radia 4,2 dB, wpis 08.11). Do rozdzielenia
potrzebna inna cecha — rytm (nasza kluczuje inaczej niż spódnice sąsiadów)
albo atomy (pkt 16). Zostaje otwarte.

## Gramatyka zwrotów w szybkim paśmie (21.12, kolejka pkt 11)

Na drzewie kodów (wpis 20.12): w paśmie szybkim (x0,7) Viterbi może złożyć
tylko znaki zwrotów nadawanych szybko przez makra — 5 N T U E S C Q R
i cyfry (5NN, TU, TEST, CQ, numery). Skrypt: drzewo kodów z osobnym
zestawem kodów dla pasma szybkiego (scratchpad sesji, wynik tu).
Odniesienie — samo drzewo: test 1295, SQ2MMX 4645 (ocena 1444), negatywy
nośna 1,11 AM 5,25 SSB 1,90 pokój 1,00, kamera RG6G 26 LZ1ZF 58.
- ograniczenie + kara szybkich 0,5: test 1295, SQ2MMX 4655 (1445), negatywy
  1,11 / 5,19 / 1,90 / 1,00, RG6G 27 (TU 0 -> 1), LZ1ZF 58;
- ograniczenie, kara 0: test 1295, SQ2MMX 4705 (1463), negatywy
  1,35 / 5,33 / 1,90 / 1,15, RG6G 27, LZ1ZF 59.
Wniosek: z karą 0,5 neutralne (+1 słowo oceny); bez kary +1,3 % ocena
kosztem halucynacji. Zysk za mały, by komplikować Viterbiego — nie
wprowadzone. Szybkie wstawki RG6G dalej czyta źle (5NN 0/6) — tam
problemem są elementy z sieci (piątki 65-80 WPM), nie gramatyka.

## Kasowanie obcych stacji nic już nie daje (21.12, teza operatora)

Operator 20.12: „nie wygasimy tego z pasma, które nas interesuje — sieć
musi się nauczyć słuchać pasma takim, jakie jest". Przy wprowadzeniu
(`dsp/przeciwsygnal.kasuj_obce`, starsza sieć) QRM 75 -> 104 słowa; od 20.10
trening ma bliskie stacje i tłok. Pomiar standardowy obecnej sieci
(zbocza_5) z `przygotuj(kasuj=False)`, P od nowa (tag z5_bezkas):
zbiór testowy 1387/1293 -> 1388/1294; SQ2MMX 4331 (ocena 1376) -> 4347
(1377); negatywy z bramką nośna 1,03 -> 1,03, AM 5,16 -> 4,18, SSB 1,90,
pokój 1,00 -> 1,35. Macierz QRM (wpis wyżej): kasowanie bez wpływu na
„obie strony 50 Hz". Teza się potwierdza: z obecną siecią kasowanie jest
zbędne, a kosztuje czas (na ARM przygotowanie = tyle co sieć, HISTORIA
KV260). Do decyzji operatora: usunąć z łańcucha (co nie działa, usuń);
wymaga też wyłączenia na żywo i jednej nocy pomiaru.

## Wodospad tempa i rozdział pile-upu po tempie (21.12, kolejka pkt 12)

Pomysł operatora: falki na obwiedni jako wodospad tempa. `tools/wodospad_tempa.py`:
falka Morleta (10 cykli) na obwiedni pasma +-100 Hz wokół tonu, oś
WPM = 2,4*f, kolumny unormowane. Jedna stacja 15-45 WPM: szczyt profilu
dokładnie na tempie (+-0,5 WPM); obok podharmoniczne (pół tempa — kreski).
Pile-up syntetyczny (2 stacje, -3..+3 dB, df 0/20/60 Hz, 3 próby): oba
tempa w profilu całego nagrania 51/54; najsłabiej 20/24 WPM (stosunek 1,2)
przy df 0. Oba naraz w kolumnie 1 s: 53-91 %. Dudnienie stacji df Hz
daje własny pas 2,4*df WPM (20 Hz -> 48 WPM). LZ1ZF z kamery: równy pas
34 WPM przy CQ, między nimi inne tempa (QSO).

**Rozdział stacji po tempie — nie.** Pile-up (5 par temp x df 0/20/60,
2 próby), łańcuch programu z tonem z radia na stacji A, jednostka narzucona
z wodospadu: stacja B (znak) 0 razy przy każdej jednostce — przygotowanie
i sieć trzymają stację na tonie, a obca tego samego tonu (df 0) zabija
odczyt obu (0/0, też program). Jednostka narzucona nie dodała ani jednego
znaku ponad wybór programu. Wodospad zostaje jako wskaźnik dla operatora
(czy w pasemku jest jedno tempo czy dwa), nie dla dekodera.

**Detektor kolizji z dudnienia (pkt 15) — nie.** Widmo obwiedni 2 s,
prążek 8-95 Hz: harmoniczne kluczowania dają 100 % fałszywych alarmów
przy samej stacji. Widmo obwiedni WEWNĄTRZ elementów > 80 ms: df 10 Hz
83 %, 15-30 Hz 0 % (dudnienie przy równych poziomach tnie element na
kawałki), fałszywe 17-33 %. Kolizję wykrywać w widmie (atomy, pętla tonu),
nie w obwiedni.

## Wzmocnienie w ciszy i bramka „brak równego pasa tempa" (22.12, pomysł operatora)

Operator: w ciszy program podnosi wzmocnienie, szum rośnie do poziomu
elementów, stąd halucynacje — wzmacniać tylko pod warunkiem.

**Pomiar.** Odczyt na żywo (symulacja, `tools/na_zywo`, takt) na nagraniach
z kamery, wzmocnienie co 2 s: przez całe QSO -12 dB (szczyt okna 29 dB),
w ciszy na końcu LZ1ZF -3 dB (+9 dB), RG6G w przerwach do +3 dB (+15 dB).
Próg ciszy SPADEK_CISZY_DB 30 -> 12 dB: słowa i znaki bez zmian (LZ1ZF 62/306,
RG6G 68/351->353, R5DC 26/107) — spadek szczytu po zamilknięciu (9 dB)
nie przekracza żadnego z nich. „E E E" na końcu LZ1ZF jest też w odczycie
całego pliku ze STAŁYM wzmocnieniem: to sieć na samym szumie, nie
wzmocnienie. Skalowanie, które widać w oknie Qt, to skala pasa „wejście"
(tło śledzone ze stałą TLO_S 5 s, tools/gui/strumien) — tylko obraz.
Rozpiętość szczyt-podłoga obrazu (99,9 centyl - mediana, okna 10 s): sam
szum z banku 8 dB, pokój 16, stacje 14-57, ale AM 26, SSB 23, nośna 44 —
negatywy to inne sygnały, nie szum; warunek na wzmocnienie ich nie odsieje.

**Bramka stabilności pasa w wodospadzie (tools/wodospad_tempa).** Okno
20 s puszczane, gdy maks. po tempie średniej kolumny >= próg (P z5_stary):

```
próg   test okna  SQ2MMX ocena  nośna  AM    SSB   pokój
brak   1234       1348          1,03   5,16  1,90  1,00
0,75   1231       1019          0,16   3,02  1,00  1,00
0,80   1227        770          0,00   1,93  1,00  1,00
0,85   1209        536          0,00   0,25  0,00  1,00
```

(bez pasma weryfikatora, stąd 1234/1348 zamiast 1293/1376). Na czystym
zbiorze testowym prawie darmo, ale prawdziwe zgłoszenia (słabe stacje,
QSB, tłok) mają pas tak samo poszarpany jak negatywy (mediana 0,79 vs
0,78) — bramka zabiera 24-60 % słów. Jako twarda bramka: nie. Najwyżej
miękko — kolor pewności liter w oknie; do sprawdzenia z operatorem.


## 22.12.2026 — Pkt 10: sieć z wyjściami QRN / QRM (zbocza_10q)

Architektura zboczy_5 (DPU), ostatnia warstwa 4 kanały: klucz, QRN,
QRM poniżej, QRM powyżej tonu. Etykiety z opakowanego radio.add_qrn /
add_qrm (bez zużycia rng — wynik bit w bit jak generator w repo).
160 tys. klipów, 20 epok, val_loss 0,0517 (klucz 0,0623). Skrypty
w brudnopisie (siec10.py, ocen10.py), model runs/zbocza_10q.

Głowice QRM działają. Syntetyk (seed 99, 2000 klipów): QRM_L/P AUC
0,993/0,994, precyzja 0,95-0,96, czułość 0,88-0,89. Sąsiad dosztukowany
do 4 nagrań (df 20/50/100 Hz, 0/+12 dB): strona trafiona zawsze, udział
ramek ok. 0,5 (tyle sąsiad kluczuje), bez sąsiada 0,00 — zero fałszywych.
Przy dwóch sąsiadach 20 Hz od tonu dolny ginie (0,10-0,16). Nagrania:
radio1 (dwie stacje) QRM_P 0,25, LZ1ZF pile-up QRM_L 0,15, RG6G i R5DC
0,00-0,04 — zgodnie z tym, co słychać.

Głowica QRN słaba: AUC 0,87, czułość 0,44 (trzasków 0,5 % ramek — za
mało przykładów); na nagraniach prawie nic.

Głowica klucza GORSZA od zboczy_5 (pomiar standardowy, z10q vs z5):
test 1354/1262 vs 1387/1293, SQ2MMX 3994 (ocena 1266) vs 4331 (1376),
negatywy 1,11/6,12/0,00/1,68 vs 1,03/5,16/1,90/1,00. Hipoteza: dzielenie
pojemności z dodatkowymi głowicami albo inny (nowszy) generator danych —
nie rozdzielone, z5 uczona na październikowych danych.

Wniosek: jako sieć klucza nie. QRM jako osobny wskaźnik strony
zakłóceń dla okna/taśmy — tak, do decyzji operatora (koszt: druga sieć
albo ta sama z gorszym kluczem). Do sprawdzenia: z5 na nowych danych
(rozdzielić hipotezy), więcej trzasków w danych dla QRN.

## 22.12.2026 — Pkt 15: taśma filmowa (makieta)

Pionowa taśma w brudnopisie (tasma/tasma.py): środek kluczowanie P,
perforacja L/P = QRM z atomów, czerwone kreski QRN, WPM z wibrografu.
Obrazy radio1 i LZ1ZF pokazane operatorowi. Pomysł operatora z oglądania:
trzask nigdy nie zakrywa całego elementu — wykrywać zderzenie QRN z
elementem i kasować P pod trzaskiem przed Viterbim (nowy prymityw, do
zrobienia na gęstych silnych trzaskach). Do kodu jeszcze nic.


## 22.12.2026 — Dlaczego głowica QRN wyszła słaba (sprostowanie do pkt 10)

**Pytanie operatora.** Płyty winylowe się odtrzaskuje i to działa — czemu
nie u nas? Wpis wyżej zrzucał winę na małą liczbę trzasków. To była
hipoteza; pomiar pokazuje co innego. Brudnopis: trzaski/trz.py, diag2.py,
filtr.py (seed 99, 4000 klipów, 2770 trzasków; detektory czasowe 1000).

**1. Część etykiet to trzaski niesłyszalne.** Etykieta powstaje przed
filtrem, a amplituda nie patrzy na szum. Szczyt trzasku po filtrze do rms
szumu: centyle 10/50/90 = 2/18/30 dB. Czułość zbocza_10q na trzask (próg
0,5; 0,5 fałszywego/min): < 6 dB 0,00-0,01; 6-12 dB 0,04; 12-18 dB 0,26;
>= 18 dB 0,75. Razem 0,44 — średnia z niewykrywalnych i wyraźnych.

**2. Filtr radia.** Tło syntetyczne (bez filtra) 0,66, po filtrze z banku
0,22. Ten sam trzask w tym samym szumie: pasmo 20 kHz 34,6 dB i 1,5 ms;
2700 Hz 30,3 dB; 500 Hz 25,1 dB i 3,8 ms; 250 Hz 21,0 dB i 5,7 ms.

**3. Zbocze klucza wygląda jak trzask.** Detektory czasowe (reszta
predykcji AR jak przy winylach; odjęcie tonów + energia 4 ms; energia poza
tonem), próg na 6 fałszywych/min. Odjęcie tonów, trzaski >= 18 dB: sam szum
0,95, z naszą stacją 0,01. AR: 0,74 i 0,00. Z naszą stacją WSZYSTKIE
fałszywe (AR 69/69, tony 68/68, poza tonem 68/68) w +-4 ramkach (20 ms) od
zbocza naszego klucza. W muzyce skok jest wyjątkiem, w CW jest treścią.
Sieć przy stacji jest od nich lepsza, bo zna kształt kluczowania.

**Dalej (hipotezy, niesprawdzone):** etykieta QRN tylko dla trzasku
>= ok. 10 dB nad szumem po filtrze; trzaski częstsze; wejście sieci
z krótkim oknem (dziś 32 i 128 ms, trzask 2-6 ms). Detektor czasowy
(odjęcie tonów) nadaje się w przerwach nadawania.


## 22.12.2026 — W programie: drzewo kodów, blokada 60 Hz, bez kasowania obcych

Decyzja operatora 22.12, po pomiarach z 20-21.12. Trzy zmiany razem:

- **Drzewo kodów** w `dsp/viterbi` (~130 stanów zamiast 10): powstają tylko
  kody z tabeli, „*” zostaje najwyżej przy literze uciętej brzegiem okna.
  60 z 60 okien identycznych z prototypem (`tools/proba_drzewa_kodow`,
  usunięty). Najlepszy poprzednik liczony raz na chwilę, a nie dla każdej
  długości odcinka: okno 20 s 119 ms (prototyp 264, stary Viterbi 53;
  maszyna obciążona).
- **Blokada tonu**: `dsp/tune.KL_RADIO_BLOKADA_HZ` = 60, tylko z tonem z radia
  (CI-V albo wpisanym ręcznie). Stacji dalej niż 60 Hz od tonu radia program
  wtedy nie czyta — trzeba się dostroić.
- **Kasowanie obcych usunięte** z odczytu plików i na żywo.
  `dsp/przeciwsygnal.py` -> `dsp/obce.py`, zostało samo rozpoznanie obcych
  do diagnozy zgłoszeń.

Pomiar standardowy (zbocza_5, tag z5_wpiete), program przed -> po:

```
zbiór testowy całe / okna 20 s   1387 / 1293  ->  1389 / 1296
SQ2MMX razem / ocena             4331 / 1376  ->  4658 / 1444  (+4,9 %)
negatywy nośna / AM              1,03 / 5,16  ->  1,11 / 4,19  zn/min
negatywy SSB / pokój             1,90 / 1,00  ->  1,90 / 1,35
```

P negatywów i zgłoszeń z pomiaru z5_bezkas (3 zgłoszenia przeliczone
nowym kodem: różnica 0), zbiór testowy liczony od nowa.

**Czas** (maszyna wolna, sieć numpy): krok na żywo R5DC średnio 203 -> 163 ms,
maks. 865 -> 615; przygotowanie pliku LZ1ZF (210 s) 13,8 -> 3,3 s. Droższy
Viterbi mieści się z zapasem w tym, co zwolniło kasowanie.

**Na żywo** (symulacja, stary -> nowy): LZ1ZF 62 -> 60 z 65 słów, ale 402 -> 343
znaki (mniej śmieci); LA3WAA „*” 6 -> 1; R5DC 25/27 i QRM 30 Hz 5/15 bez zmian.

**Macierz QRM** (4 nagrania): bez naszej stacji, sąsiedzi 150 Hz obok:
68,6 -> 0 zn/min; 30 i 50 Hz bez zmian (w zasięgu blokady). Sąsiad 30 Hz
+12 dB, 12 nagrań, bez kasowania / z kasowaniem: poniżej 80 / 89 %, powyżej
95 / 87 % — razem na zero. test_tonu 92,2 % (jak przed; bez tonu z radia).


## 22.12.2026 — „Utwórz raport” nie działał (0.10.1, 0.10.2)

Objaw (operator, 0.10.2): przycisk „Utwórz raport” nic nie robi, w dzienniku
pusto, „Anuluj” działa. Przyczyna: `OknoRaportu(...).okno.show()` — obiektu
nikt nie trzymał, a sygnały Qt trzymają metody słabo, więc Python kasował go
zaraz po pokazaniu okna i kliknięcie nie miało odbiorcy. Kod taki od pierwszej
wersji okna Qt (668e8bb, 13.12), jest też w wydanym v0.10.1 — jego użytkownicy
nie mogą zgłosić problemu tą drogą. Pomogło: odwołanie w `dek.okno_raportu` do zamknięcia okna
(tools/gui/raport.py). Test kliknięciem (QTest, przycisk naprawdę wciśnięty):
przed — nic, po — ZIP z raport.json, nagranie.flac, sesją i logiem, także przy
drugim raporcie. Wniosek: testować kliknięciem w oknie, nie wywołaniem metody.


## 22.12.2026 — Odtrzaskiwanie odporne na zbocza klucza (0.10.3)

Pomysł operatora: trzask usuwać tak, żeby nie brać za niego zboczy kropek
i kresek. `dsp/trzaski.py`, przełącznik „Tłumienie trzasków” w Ustawieniach.

**Kiedy trzaski szkodzą** (sprostowanie do pkt 9 „nie szkodzą”: tam były bez
filtra radia i słabsze). Nagrania kluczownika + szum z banku S/N 10 dB, trzaski
przez filtr radia, poziom względem klucza, 6 nagrań, 56 słów bez trzasków:
3/s +30 dB 27; 15/s +20 dB 26; serie jak wyładowania +30 dB 34; co 10 ms jak
z linii +10 / +30 dB 32 / 3.

**Droga.** Wykrycie i zszycie dziury (jak przy winylach): 99 % trzasków
wykrytych, ale odczyt gorszy niż ze zwykłym ogranicznikiem (15/s +20 dB, 39
słów bez trzasków: 28 wobec 35). Najlepsze połączenie: ogranicznik, którego
sufit wyznacza głośniejsza ze stron (przed / po) — po zboczu klucza jedna
strona zostaje, trzask wystaje ponad obie — i faza stacji na kresce: 38 z 39.

**Łańcuch programu, 8 nagrań, 76 słów bez trzasków, bez / z odtrzaskiwaniem:**

```
             +10 dB     +20 dB     +30 dB
3/s          76 / 76    66 / 76    28 / 76
15/s         69 / 76    27 / 75    26 / 60
serie        74 / 76    62 / 73    42 / 65
co 10 ms     36 / 66    25 / 28     3 / 25
```

Z ARW: 15/s +20 dB 31 / 71, serie +30 dB 46 / 55, co 10 ms +20 dB 22 / 28.
(tabela z kodu 0.10.3, tor tonu z dźwięku surowego). Na żywo (symulacja): 3/s
+30 dB 0 -> 10 z 27 słów, 15/s +20 dB 0 -> 10 z 17.

**Pułapki.** (1) Próg włączania 1,5 brał szczyty szumu przy słabej stacji za
trzaski (99 % czasu bez trzasków); 3,0 — 0 %. (2) Okna 12 ms ścinają kropki od
70 WPM (do 60 WPM bez zmian) — stąd działanie tylko koło trzasków. (3) Tor tonu
szukany drugi raz po odtrzaskaniu 5 s z 900 zmienił się w tłoku przez 23 %
czasu pliku: zgłoszenie SQ2MMX 01.12 131 -> 119 słów. Tor zostaje z dźwięku
surowego, jak na żywo.

**Nagrania prawdziwe** (pomiar standardowy, jeszcze z torem szukanym drugi raz):
test 1389/1296 -> 1389/1296, SQ2MMX 4658 (1444) -> 4649 (1443), negatywy
1,11/4,19/1,90/1,35 -> 1,11/4,21/1,90/1,35. Prawdziwych burz i linii 110 kV
w nagraniach nie mamy — skuteczność znana tylko ze sztucznych trzasków.

**Po poprawce toru tonu** (z5_trz4, to jest w 0.10.3), bez -> z odtrzaskiwaniem:
test 1389/1296 -> 1389/1295, SQ2MMX 4658 (1444) -> 4660 (1444), zgłoszenie 01.12
131 -> 130, negatywy 1,11/4,19/1,90/1,35 -> 1,11/4,12/1,90/1,35.


## 22.12.2026 — 0.10.1 nie wstaje po użyciu 0.10.2 / 0.10.3

Objaw (operator): przy starcie 0.10.1 „ValueError: invalid literal for int()
with base 10: '16.595744680851062'”. Przyczyna: wszystkie wersje mają wspólny
`ustawienia.ini`; od 0.10.2 próg blokady ciągnie się kreską i zapisywał się
z ułamkiem, a okna Qt do 0.10.1 czytają go przez `int()`. Pomogło: zapis
w całych dB (tools/gui/dekoder.py); pierwszy start poprawionej wersji naprawia też
plik z ułamkiem. Wydana 0.10.2 i zbudowana 0.10.3 jeszcze zapisują ułamek.
Wniosek: zmiana typu pola w ustawieniach psuje starsze wersje obok.


## 24.12.2026 — Sesje z pustym nagłówkiem WAV

Objaw: z sesji operatora na 0.10.3 (24.12) trzy z czterech dłuższych (11:15, 13:07,
13:13) nie otwierają się: nagłówek WAV mówi 0 próbek, dźwięk w pliku jest cały
(30,4 MB = 1900,8 s). W logach brak „# odczyt”, czyli dekoder skończył bez
`Sesja.zamknij()`. Przyczyna pustego nagłówka: `SoundFile.flush()` wypycha dane,
ale długości w nagłówku nie poprawia — komentarz przy ZRZUT_S obiecywał to od
23.10, a nikt nie sprawdził na przerwanym procesie. Pomogło:
SFC_UPDATE_HEADER_NOW przed flush (tools/na_zywo.py, `Sesja._zrzut`). Test:
proces zabity po 12 s nagrywania — plik otwiera się z 10 s (najwyżej ostatnie
5 s poza nagłówkiem), zamknięty normalnie ma komplet.
Nie wiadomo jeszcze, dlaczego dekoder nie doszedł do zamknij(): `koniec()` trwa
0,3-1,4 s, okno czeka 8 s i dopiero wtedy zabija proces.
Stare pliki da się uratować: wpisać długości w bajty 4-7 i 40-43 nagłówka.


## 24.12.2026 — Dymek nad znakiem: kraj i qrz.com

Pomysł operatora. Najechanie na znak w odczycie pokazuje kraj, Ctrl + klik
otwiera stronę stacji na qrz.com (tools/gui/dymek.py). Kraj z `cty.dat` (AD1C,
country-files.com, warunki jak MIT) — dsp/kraje.py, dane w dsp/prefiksy, polskie
nazwy w `polskie.txt` (346, zatwierdzone przez operatora). Bez stref: operator
chce tego, co z prefiksu pewne. Filtr zdarzeń, nie odnośniki w tekście, bo odczyt
przerysowuje się co krok. Program sam nic do qrz.com nie wysyła.
Test w prawdziwym oknie symulowaną myszą: znaki, puste miejsce, klik bez Ctrl.

**Znaki okolicznościowe** z trzema cyframi (LZ911TD z 14 MHz 24.12, HF100PZK) nie
były uznawane za znaki: `slownik.ZNAK` przyjmował najwyżej dwie. Teraz trzy, bez
599 (UR599TU to sklejony raport). Pomiar standardowy: test 1389/1295 i negatywy bez
zmian, te same zgłoszenia SQ2MMX 4660 -> 4662; „DE S X200HS” -> „DE SX200HS”.
Z ośmioma zgłoszeniami z 22.12 podstawa to teraz 5040 (ocena 1580).


## 24.12.2026 — Tłumienie trzasków: pamięć poziomu stacji

Objaw: na trzech sesjach operatora z 14 MHz (24.12, 25 min) tłumienie z 0.10.3
dokładało śmieci w przerwach — luźnych E/T/I/A/N 31 -> 75, liter i cyfr 1027 ->
1188, znanych znaków stacji 86 -> 85. Włączone było 19-39 % czasu. Przyczyna:
poziom klucza brany z ±2 s; gdy stacja milknie, jest to poziom szumu i zwykły skok
szumu przechodzi próg TRZASK.

**Nie pomogło:** wzmocnienie liczone z dźwięku surowego — na jednym fragmencie
śmieci 69 -> 37, na całości luźnych 75 -> 76. Nie weszło.

**Pomogło:** porównywać z najgłośniejszym kluczem z ostatnich 30 s
(dsp/trzaski.PAMIEC_S; na żywo pamięć z kolejnych analiz, `OdczytNaZywo.klucze`).
Włączone 1-7 % czasu, a na 14 MHz:

```
                         0.10.2   bez tłumienia   0.10.3   pamięć 30 s
luźne E/T/I/A/N              58              31       75            31
znane znaki stacji           84              86       85            86
liter i cyfr               1064            1027     1188          1028
```

60 s daje to samo. Sztuczne trzaski na żywo (4 nagrania, 87 słów w treści),
bez tłumienia / 0.10.3 / z pamięcią: 3/s +30 dB 15 / 39 / 39, 15/s +20 dB
15 / 38 / 38, serie +30 dB 20 / 33 / 32. Sesja z 10,109 MHz bez poprawy (kawałek
5 min: 16 liter bez tłumienia, 30 z pamięcią i bez niej), ale tam żadna wersja nie
odczytała nic sensownego.

Pomiar standardowy (z5_trz4 -> z5_trz5): test 1389/1295 -> 1389/1296, negatywy
1,11/4,12/1,90/1,35 -> 1,11/4,19/1,90/1,35, SQ2MMX 5040 (1580) -> 5038 (1580).
Wniosek: detektor sprawdzać też na przerwach w prawdziwym paśmie — sztuczne
trzaski były na nagraniach, w których stacja nadaje prawie bez przerwy.


## 24.12.2026 — Niedomknięte sesje: karta milknie, dekoder czeka bez końca

Objaw: trzy sesje operatora bez „# odczyt” (por. „Sesje z pustym nagłówkiem WAV”).
Przyczyna odtworzona w teście: `_strumien_karty` czekał na próbki bez limitu
(`q.get()`). Gdy karta przestaje je przysyłać (kabel USB, zanik USB),
dekoder nie widzi polecenia końca, okno zabija go po 8 s i sesja się nie domyka.
Czy tak było u operatora, nie wiadomo na pewno (dziennik milczał, patrz niżej),
ale objawy te same: dźwięk i log urwane w tej samej chwili, bez awarii w Windows.
Pomogło: limit 0,5 s i pusty kawałek (tools/na_zywo.py), po 3 s napis w oknie
„brak dźwięku z wejścia…”, a sesja domykana PRZED zamknięciem karty (ono też może
się zawiesić). Test z kartą milknącą po 5 s: przed — zabity po 8 s, sesja
niedomknięta; po — sam po 0,5 s, domknięta; przy zawieszonej karcie też domknięta.
Samo wyłączenie radia tego nie robi: wyłączony IC-7300 przysyła przez USB dalej
próbki, samą ciszę (-96 dB; szum z włączonego -8 do -30 dB; sesja 19:47). Napis
pojawia się więc także przy ciszy poniżej -80 dB przez 3 s (CISZA_RMS) i znika,
gdy dźwięk wróci. Pilnowana tylko karta, nie nagrania i demo.

**Dziennik w exe** od 0.10 miał sam wiersz startu: okno Qt nie przekazywało
dekoderowi ścieżki (`cfg["dziennik"]`), więc karta, sesje i błędy szły w próżnię,
także w raportach użytkowników. Teraz przekazuje (tools/gui/odbior._wersja_exe),
a okno dopisuje, gdy musiało dekoder zabić. Budowa sprawdza to w próbie exe.


## 24.12.2026 — Wejście dźwięku na pasku stanu

Objaw: operator nagrał 5 minut szumu „z radia”, a w opisie sesji (19:10) stał
mikrofon komputera (Realtek). S-metr i pasmo szły z radia przez CI-V, dźwięk
z innego wejścia, i okno nigdzie tego nie mówiło. Propozycję ostrzeżenia
z przyciskiem operator odrzucił: ma być profesjonalnie, na pasku stanu.
Pomogło: stały napis „Wejście dźwięku: …” po prawej na pasku (dekoder.lbl_wejscie),
komunikaty paska go nie zasłaniają; po końcu odbioru kreska.

Przy okazji: nazwa „Mikrofon (4 — USB Audio Device) — Windows WASAPI” była cięta
na PIERWSZYM myślniku do „Mikrofon (4”; teraz na ostatnim (`rsplit`). Opis
regeneratu i słowo „krok” przychodziły z procesu dekodera po polsku także do
angielskiego okna; opis idzie teraz jako pola, zdanie składa okno (jezyk.py).


## 24.12.2026 — Odejmowanie szumu i filtry radarowe przed siecią: ODRZUCONE

Pomysły operatora: odjąć średnie widmo szumu; wygładzić wodospad filtrami plamkowania
z radaru (Lee, Kuan, Gamma-MAP, Frost, także z podziałem na lewo/prawo od zbocza).
Sieć zboczy_5 bez zmian i bez ponownego uczenia, próby poza programem.

**Odejmowanie szumu.** Na sztucznym kluczowaniu z prawdziwym szumem zysk (0 dB: 3 -> 34
z 233 słów), na prawdziwych stacjach strata. Dziś / odjęta połowa / odjęta całość:
zbiór testowy 1296 / 1287 / 1264 słów, 78 zgłoszeń SQ2MMX (11,4 h) 5038 / 5025 / 4959,
z tego trudniejsza jedna trzecia 628 / 597 / 562. Fałszywe znaki/min: AM 4,2 / 7,0 / 6,6,
SSB 1,9 / 4,4 / 5,0, mikrofon w pokoju 1,4 / 3,1 / 6,4.

**Filtry radarowe** (moc widma 32 ms, przed mel i dB; 32 pliki zaszumione_real, słowa):

| | dziś | Lee | Kuan | Gamma-MAP | Lee l/p | Kuan l/p | Frost l/p |
|---|---|---|---|---|---|---|---|
| z bramką taktu | 374 | 311 | 261 | 331 | 321 | 332 | 339 |
| bez bramki | 375 | 351 | 352 | 355 | 351 | 354 | 358 |
| mikrofon w pokoju, zn/min z bramką | 1,35 | 0,62 | 0,00 | 0,68 | 0,00 | 0,29 | 1,97 |
| mikrofon w pokoju, zn/min bez bramki | 27,6 | 17,8 | 15,7 | 21,8 | 19,0 | 17,6 | 42,8 |
| AM, zn/min bez bramki | 35,3 | 48,8 | 53,7 | 43,4 | 41,7 | 41,4 | 51,4 |

Żaden filtr nie poprawił ani jednego pliku. Śmieć z samego szumu maleje, z mowy
i muzyki rośnie; bramki nie da się przez to otworzyć. Hipoteza (nie sprawdzona): sieć
uczona na obrazie z ziarnem nie zna wygładzonego.

**Wniosek na przyszłość:** zysk na syntetyku nie wystarcza, próba na prawdziwych
stacjach i na nagraniach bez telegrafii jest obowiązkowa.


## 24.12.2026 — Walec I/Q obok sieci: elementy tak, słowa na razie nie

Pomysł operatora: sygnał w przestrzeni czas-częstotliwość-I-Q; stacja to tunel, klucz go
otwiera. Walec: suma I/Q wzdłuż tonu, faza i ton z sąsiednich elementów (±0,5 s). Próby
poza programem, sieć zboczy_5 bez zmian.

**Faza na paśmie** trzyma się około sekundy (35 zgłoszeń, mediana spójności 0,94 na 1 s,
0,87 na 2 s, 0,70 na 4 s; z fazą wylosowaną 0,57 / 0,41 / 0,27).

**Elementy** (7498 wycinków, prawdziwy szum dodany do zgłoszeń, 5 % fałszywych): sieć 85 / 69 %
przy 0 / -3 dB, sieć z walcem 87 / 76 %; zwykła moc zamiast walca 85 / 70 %.
**Słowa** (375, z bramką, +3 / 0 / -3 dB): dziś 104 / 44 / 3, ta sama sieć z wygładzonym
wyjściem 151 / 73 / 16, z mocą 158 / 68 / 5, z walcem 133 / 85 / 17. Pewnego zysku walca nie ma.

**Pułapka 1:** zgłoszenia nie mają zapisanego tonu; szum dodany na 750 Hz mijał stacje
(ok. 700 Hz) i dwie rundy wyszły za dobre (sieć 90 % przy „-9 dB"). Skrypt musi mierzyć S/N
dodanego szumu na tonie stacji.
**Pułapka 2:** wygładzone wyjście sieci, tak dobre na tych 35 zgłoszeniach, na zbiorze testowym
przegrywa z bramką 1265 do 1296 słów (zaszumione 372 do 400; 1 plik lepszy pośród kluczownika
i 1 pośród zaszumione_real, 17 gorszych). Bez bramki 1299 do 1302 i mniej śmieci (mikrofon
27,6 -> 13,6 zn/min, SSB 28,5 -> 17,5, AM 35,3 -> 27,3), za mało, żeby bramkę zdjąć. ODRZUCONE.

Otwarte: walec jako sprawdzian po odczycie (elementy pełne, przerwy puste), NOTATKI 23.


## 24.12.2026 — Filtr „puste przerwy" po odczycie: kandydat do programu

Pomysł operatora: halucynacje i bramkę usunąć modelem tunelu. Dla każdego odczytanego znaku,
z otoczenia ±1,5 s: czy przerwy są puste, faza zgodna, elementy równo pełne, plus pewność
sieci i liczba elementów (regresja logistyczna, 5 liczb). Uczenie bez sprawdzanych plików
i bez sprawdzanego rodzaju śmiecia. Próba poza programem, okna 20 s, bez weryfikatora.
Próg = ile znaków stacji wolno stracić.

| | słowa, zbiór testowy | znane słowa / znaki, 78 zgłoszeń | nośna | AM | SSB | mikrofon |
|---|---|---|---|---|---|---|
| dziś (bramka taktu) | 1296 | 5038 / 33636 | 1,11 | 3,93 | 1,90 | 1,35 |
| bramka + filtr 1 % | 1293 | 4918 / 28915 | 0,00 | 1,58 | 0,10 | 0,03 |
| filtr 1 % ZAMIAST bramki | 1299 | 5511 / 33354 | 0,16 | 9,24 | 4,50 | 2,68 |
| filtr 3 % ZAMIAST bramki | 1261 | 5331 / 30866 | 0,00 | 3,09 | 0,30 | 0,47 |

(fałszywe znaki na minutę). Znane słowa trafiają się w śmieciu przypadkiem 0,02-0,12 razy
na minutę, czyli najwyżej ok. 80 na 11,4 h; zysk 473 jest w większości prawdziwy.
Nośną gaszą puste przerwy (bez bramki 34 -> 0 zn/min), resztę głównie pewność sieci; sama
faza prawie nic. Otwarte: próba w odbiorze na żywo, skrypty tylko lokalnie (out/czworo).


## 25.12.2026 — Filtr „puste przerwy" zamiast bramki taktu W ODBIORZE NA ŻYWO: lepszy

SPROSTOWANIE: obie wersje miały włączony weryfikator, a program go nie włącza; próba
powtarzana na wbudowanym kodzie bez niego (wpis niżej).
Tor OdczytNaZywo, krok 0,25 s, na kopii. Dwa dekodery na
tym samym dźwięku: z bramką i bez niej; cechy znaku liczone w chwili zatwierdzenia. 226 nagrań:
78 zgłoszeń po 90 s ze środka, zbiór testowy 169 min, 46 min bez telegrafii.

| | słowa, zbiór testowy | znane słowa / znaki, zgłoszenia | nośna | AM | SSB | mikrofon |
|---|---|---|---|---|---|---|
| dziś (bramka) | 1353 | 860 / 6085 | 2,06 | 13,58 | 12,10 | 5,58 |
| filtr 1 % zamiast bramki | 1367 | 967 / 5850 | 3,43 | 15,75 | 8,90 | 11,75 |
| **filtr 2 % zamiast bramki** | 1350 | 951 / 5530 | 0,94 | 9,25 | 1,60 | 2,17 |
| filtr 3 % zamiast bramki | 1337 | 931 / 5415 | 0,26 | 6,00 | 0,50 | 0,50 |
| bramka + filtr 1 % | 1351 | 845 / 4980 | 0,00 | 4,17 | 1,30 | 0,42 |

Filtr 2 %: znanych słów w zgłoszeniach +11 % (41 nagrań lepiej, 14 gorzej), zbiór testowy -3 słowa
z 1353 (14 lepiej, 7 gorzej), śmieci mniej w każdym rodzaju. Bramka na żywo przepuszcza więcej
śmiecia niż w pomiarze całych nagrań (AM 13,6 wobec 3,9 zn/min) i zjada początki.
Zastrzeżenia: wagi filtra dopasowane na zbiorze testowym (zgłoszeń nie widziały, śmieć liczony
bez sprawdzanego rodzaju); próg 2 % był jednym z trzech wybranych przed próbą. W programie
jeszcze go nie ma. Skrypty i wagi lokalnie: out/czworo (zywo.py, zywo_wynik.py, puste.pkl).


## 25.12.2026 — Test z podpowiedziami: gdzie giną słowa

35 zgłoszeń po 30 s + prawdziwy szum, bez bramki taktu. Podajemy algorytmowi prawdę z nagrania
przed dodaniem szumu i liczymy słowa (z 375 na każdy poziom S/N w 500 Hz).

| | +3 dB | 0 dB | -3 dB | razem |
|---|---|---|---|---|
| dziś | 194 | 100 | 16 | 310 |
| kontrola: ta sama sieć, wyjście wygładzone | 213 | 109 | 18 | 340 |
| Kalman (bez podpowiedzi) | 219 | 124 | 21 | 364 |
| prawdziwy ton | 204 | 121 | 20 | 345 |
| prawdziwy ton + Kalman | 233 | 154 | 24 | 411 |
| prawdziwe tempo | 206 | 119 | 29 | 354 |
| prawdziwy ton + faza | 246 | 172 | 32 | 450 |
| ton + faza + tempo | 256 | 192 | 82 | 530 |
| granice elementów | 265 | 190 | 80 | 535 |
| ton + faza + granice | 291 | 253 | 162 | 706 |

Wniosek: pojedyncza podpowiedź tonu albo tempa daje mało, razem z fazą dużo (przy -3 dB 16 -> 82).
Informacja w sygnale jest, traci ją algorytm. Granice to podpowiedź na wyrost: same długości
odcinków prawie zdradzają literę, więc 706 jest sufitem nie do osiągnięcia; uczciwszy cel to
ton + faza + tempo, 530. Dalej: Kalman tunelu w ramach grzebienia (NOTATKI 26). Skrypt lokalnie:
out/czworo/podp.py.


## 25.12.2026 — Filtr pustych przerw wbudowany: powtórka na żywo potwierdza

Gałąź `puste-przerwy`, `dsp/puste_przerwy.py`, przełącznik `chkFiltr` w Ustawieniach (włączony;
wyłączony = bramka taktu jak dotąd). Kod z programu, bez weryfikatora, te same 226 nagrań:

| | słowa, zbiór testowy | znane słowa / znaki, zgłoszenia | nośna | AM | SSB | mikrofon |
|---|---|---|---|---|---|---|
| bramka taktu | 1354 | 861 / 6099 | 2,06 | 13,58 | 12,10 | 5,67 |
| filtr 2 % | 1351 | 943 / 5521 | 0,94 | 5,25 | 1,80 | 0,58 |

Zgłoszenia: 39 nagrań lepiej, 17 gorzej; zbiór testowy 14 lepiej, 7 gorzej. Warunki ustalone
przed próbą (więcej znanych słów, najwyżej kilka mniej na zbiorze testowym, nie więcej śmiecia)
spełnione. Uwaga: wagi w programie dopasowane także na tych nagraniach bez telegrafii, więc
śmieć jest tu zaniżony; uczciwsze liczby są we wpisie wyżej (AM 9,25, SSB 1,60, mikrofon 2,17).
Zgłoszeń wagi nie widziały. Pliki z dysku nadal z bramką. Do zrobienia: próba przy radiu.


## 25.12.2026 — Pierwsza próba filtra pustych przerw przy radiu

IC-7300, 14,0266 MHz, 13:33-13:39, stacja 4Z8T (Izrael, ok. 29 WPM, S0-S2), sesja_20261225_133329.
Operator: dekoder radia nie wypisał nic (obserwacja, bez zrzutu), nasz składał znaki.
Cała sesja z filtrem: przełącznik odznaczony w trakcie, a działa dopiero po ponownym
uruchomieniu; dziennik sesji nie zapisuje, co było włączone. Do poprawy jedno i drugie.

To samo nagranie odtworzone (krok 0,3 s, blokada 14 dB): bramka 206 znaków, 4Z8T 10 razy;
filtr 183 i 8; bez niczego 220 i 9. Filtr usunął pojedyncze E/T i zostawił TM 4ZZT (pewnie
TU 4Z8T), które bramka zjadła, ale zgubił dwa razy brzeg 4Z8T. Na tej jednej sesji filtr nie
jest więc wyraźnie lepszy: odczyt słabej stacji to zasługa sieci i Viterbiego, nie filtra.
Odtworzenie nie jest identyczne z odczytem na żywo (zgodność 0,91 z filtrem, 0,85 z bramką).

Podłączenie USB radia do komputera podnosi szum na wodospadzie (operator). Do sprawdzenia:
ferryty, inny kabel, potem izolator USB.


## 25.12.2026 — Prążki co 1 kHz na wodospadzie radia, gdy program odbiera przez USB

Objaw (operator, IC-7300, 14,026 MHz): po starcie programu na wodospadzie radia pojawia się
siateczka i jaśniejsze tło; po zatrzymaniu programu znika. Samo podłączenie kabla nic nie robi.
Pomiar z czterech zrzutów radia (out/szum_usb, lokalnie): prążki co 9,51 punktu, skala
9,525 punktu na kHz, czyli odstęp 1,00 kHz w całym oknie 50 kHz. Na jednym zrzucie widać
granicę: starsza połowa z prążkami, nowsza czysta. Bez programu prążków nie ma.
Wniosek: 1 kHz to rytm ramek USB full speed (1 ms), więc sieje ruch na USB, najpewniej strumień
dźwięku; CI-V pyta tylko 2 razy na sekundę. Niezmierzone: którą drogą wchodzi (antena, masa,
wnętrze radia) i ile dB zabiera. Osobna sprawa: dwa szerokie garby, ok. 14,013 i 14,037 MHz,
są także bez programu. Plan: tor audio przez transformator separujący, USB odłączone.


## 25.12.2026 — Wersja 0.10.4: przełącznik filtra działa od razu, sesja go zapisuje

Objaw: operator odznaczył filtr w trakcie odbioru, a dekoder pracował dalej z filtrem;
z dziennika nie dało się tego poznać. Teraz okno i proces dekodera mają wspólną wartość
(tools/gui/odbior.py, filtr), dekoder czyta ją co kawałek dźwięku, a dziennik sesji dostaje
wiersz „filtr pustych przerw włączony/wyłączony, bramka taktu …” z chwilą zmiany.
Sprawdzone na dzisiejszym nagraniu (dwie zmiany w trakcie) i kliknięciem w oknie.
Numer 0.10.4 na gałęzi puste-przerwy; instalatora jeszcze nie ma. 0.11 zostaje na Kalmana i fazę.


## 25.12.2026 — Rozdzielanie dwóch stacji nadających naraz: na modelu działa

Pomysł operatora: suma dwóch stacji to na I/Q cztery punkty 0, A1, A2, A1+A2, więc znając
tory i fazy da się je rozdzielić. Model: dwie równie silne stacje (25 i 29 WPM), tony znane
z błędem 0,3 Hz, faza pełznie jak na paśmie (0,94 spójności na 1 s), S/N w 500 Hz dla każdej.
Błędy klucza w % (mediana z 12 prób), każda osobno wąskim filtrem -> obie razem, cztery punkty:

| odstęp tonów | 15 dB | 9 dB | 3 dB |
|---|---|---|---|
| 2 Hz | 30,3 -> 4,7 | 30,6 -> 5,7 | 31,3 -> 14,9 |
| 5 Hz | 30,0 -> 2,4 | 30,3 -> 2,8 | 30,9 -> 11,9 |
| 10 Hz | 28,5 -> 1,6 | 28,7 -> 1,9 | 29,0 -> 10,1 |
| 20 Hz | 6,1 -> 1,3 | 6,7 -> 1,7 | 9,2 -> 5,0 |
| 50 Hz | 1,3 -> 1,1 | 2,0 -> 1,5 | 3,5 -> 4,3 |

Zysk jest poniżej ok. 20 Hz, gdzie filtr nie ma już jak rozdzielić; przy 50 Hz wystarcza filtr.
To MODEL: bez zaników, tony podane z góry, siły równe, słów nie liczono. Następny krok:
prawdziwe nagrania dwóch stacji zmieszane z przesunięciem tonu, tony szukane z sygnału.
Lokalnie: out/dwie_stacje (dwie.py i próbka dźwięku: razem, stacja_1, stacja_2; 20 Hz, 15 dB).

Najmniejszy odstęp (pytanie operatora). Miara ostrzejsza: udana próba = GORSZA z dwóch stacji
ma najwyżej 5 % błędów klucza. Siły równe, S/N 15 dB, w nawiasie mediana błędu w %:

| odstęp tonów | 0 Hz | 1 Hz | 3 Hz | 5 Hz | 8 Hz | 12 Hz |
|---|---|---|---|---|---|---|
| faza znana dokładnie | 100 % (1,2) | 100 % (0,9) | 100 % (0,6) | 100 % (0,6) | 100 % (0,5) | 100 % (0,6) |
| faza z błędem 0,25 rad | 20 % (7,3) | 3 % (6,7) | 17 % (5,7) | 60 % (4,8) | 93 % (4,2) | 100 % (3,6) |
| dzisiejszy prosty algorytm | 0 % (31,7) | 40 % (8,3) | 45 % (5,8) | 45 % (5,4) | 60 % (3,0) | 60 % (2,8) |

W samym sygnale nie ma więc najmniejszego odstępu (na modelu), o wszystkim decyduje błąd fazy.
Przy realnym błędzie ok. 0,25 rad (14 stopni) granica wypada przy 5-8 Hz. Przy S/N 9 dB wyniki
prawie te same: ogranicza prowadzenie fazy, nie szum. Prosty algorytm udaje się w 40-60 % prób
albo gubi się całkiem (tory zamieniają się stacjami). Prowadzenie blokami 0,25 s od znanego
początku wyszło GORZEJ (1 Hz: 20 %, 26,0): nie poprawia częstotliwości, więc faza ucieka.
Następne: Kalman z fazą i częstotliwością dla każdej stacji (NOTATKI 26, 27).


## 25.12.2026 — Dwie stacje naraz: Kalman z fazą, tonem i siłą dla każdej (MODEL)

Każda stacja ma własny stan (faza, częstotliwość, siła), a stan idzie z każdą z 32 najlepszych
ścieżek klucza. Wersja z grzebieniem dodatkowo zna tempo z błędem 3 % i woli długości 1u i 3u.
Start: faza z błędem 0,15 rad, ton 0,3 Hz, siła 10 %, czyli wiedza sprzed zderzenia. Po 20 prób
po 15 s, udana = gorsza stacja <= 5 % błędów klucza (w nawiasie mediana), S/N 15 dB:

| odstęp tonów | 0 Hz | 1 Hz | 3 Hz | 5-12 Hz |
|---|---|---|---|---|
| prosty algorytm (wpis wyżej, 30 s) | 0 % (31,7) | 40 % (8,3) | 45 % (5,8) | 45-60 % |
| Kalman | 50 % (5,3) | 100 % (1,2) | 100 % (0,7) | 100 % (0,6-0,7) |
| Kalman + grzebień | 100 % (0,5) | 100 % (0,6) | 100 % (0,6) | 100 % (0,5-0,6) |

Próba zepsucia, odstęp 3 Hz, po 24 próby, Kalman / z grzebieniem: krzywa ręka 20 % 24/24;
faza 3 razy szybsza 24/24; zaniki 10 dB 24/24; druga stacja 10 dB słabsza 23/24; tempo złe
o 10 % 24/24; S/N 3 dB 4/24 i 24/24; S/N 0 dB 0/24 i 18/24; faza startu nieznana 19/24 i 18/24; wszystko naraz
umiarkowanie 0/24 i 8/24 (mediana 8,5 / 5,6 %). Grzebień ratuje słaby sygnał, najsłabszy jest start
bez wiedzy sprzed zderzenia. To MODEL: szum biały, bez trzasków i trzeciej stacji, słów nie
liczono. Następne: prawdziwe nagrania zmieszane, start z sygnału. Lokalnie: out/dwie_stacje.


## 25.12.2026 — Dwie PRAWDZIWE stacje naraz: odjęcie drugiej daje 2-2,5 raza więcej słów

34 stacje ze zgłoszeń SQ2MMX, po 30 s, w 17 parach, wyrównane siłą i zmieszane; szum, zaniki
i ręce prawdziwe. Prawda = odczyt każdego nagrania osobno (370 słów). Kalman z grzebieniem
(wpis wyżej) prowadzi obie stacje; „odjęta druga” = druga stacja odjęta od dźwięku, resztę
czyta sieć zboczy jak dziś. Słowa z 370, w nawiasie mediana błędów klucza i stacje <= 5 %:

| odstęp tonów | dziś | sam Kalman | odjęta druga + sieć |
|---|---|---|---|
| 3 Hz | 40 (26,3 %, 0/34) | 84 (15,9 %, 9/34) | 100 (14,2 %, 9/34) |
| 10 Hz | 55 (21,5 %, 2/34) | 114 (11,1 %, 12/34) | 118 (7,9 %, 12/34) |
| 30 Hz | 258 (1,9 %, 24/34) | 167 (4,7 %, 18/34) | 258 (1,2 %, 26/34) |

Zysk słów, przedział 95 % po parach: 3 Hz +60 [16; 111], 10 Hz +63 [14; 116], 30 Hz 0 [-16; 17].
Rozrzut duży: ćwierć stacji ma <= 5 % błędów, ćwierć ponad 20 % (Kalman gubi tor). Od modelu
(100 % udanych) daleko. UŁATWIENIE: ton, siła, faza startu i tempo z nagrań osobnych, czyli
wiedza sprzed zderzenia; z samej mieszanki jeszcze nie próbowane. Koszt: ok. 3 s na 30 s dźwięku.
Następne: gdzie i dlaczego gubi tor (zaniki, trzaski, skok tonu), ponowne łapanie, start
z mieszanki. Lokalnie: out/dwie_stacje/mix.py.


## 25.12.2026 — Gdzie Kalman gubi tor: gdy po przerwie odzywa się INNY operator

Te same 34 wycinki, 17 par. W 9 wycinkach ton skacze między odcinkami o ponad 3 Hz (do 68 Hz),
często razem z siłą i tempem: to dwie strony łączności na zmianę, a model zakłada jedną
stację. Błąd klucza (mediana), stacje <= 5 %:

| pary | 3 Hz | 10 Hz |
|---|---|---|
| bez skoku tonu (8 par) | 5,5 %, 8/16 | 4,9 %, 8/16 |
| ze skokiem w co najmniej jednym wycinku (9 par) | 27,6 %, 1/18 | 21,2 %, 4/18 |

Korelacja błędu pary ze skokiem tonu 0,57 (p 0,016) przy 3 Hz i 0,75 (p 0,001) przy 10 Hz;
z różnicą siły 0,30 (nieistotna). Zaniki, trzaski i ucieczka tonu nie wyróżniają chwili zgubienia,
częste są start i długa przerwa. Pary bez skoku też nie są czyste: 8 z 16 powyżej 5 %.

Sprawdzone i bez pewnego zysku: luźniejsza siła, ton, faza, odporność na trzaski, 96 ścieżek
zamiast 32, sześć hipotez fazy po ciszy (3 Hz: mediana 14-37 % wobec 15,9; 10 Hz: 7,9-28 %
wobec 11,1). Nawet faza i siła znane z nagrania osobnego dają tylko 18-19 z 34 stacji <= 5 %.
Następne: po przerwie szukać toru od nowa na sąsiednich tonach (pasma nad i pod), z nową siłą
i tempem, i pamiętać obu operatorów. Lokalnie: out/dwie_stacje (gubi.py, lap.py, ktory.py).


## 25.12.2026 — Kalman pamiętający obu operatorów: sam gorszy, z podpowiedzią lepszy

Po przerwie >= 0,4 s start elementu może być tym samym operatorem, zapamiętanym drugim (jego ton,
siła, tempo) albo nowym; kandydaci ze szczytów widma mieszanki z najbliższych 0,4 s. Te same
17 par. Błąd klucza, mediana (stacje <= 5 %):

| | 3 Hz, wszystkie | 3 Hz, ze skokiem | 10 Hz, wszystkie | 10 Hz, ze skokiem |
|---|---|---|---|---|
| jeden operator | 14,9 % (9/34) | 28,5 % (1/18) | 9,9 % (13/34) | 18,7 % (4/18) |
| pamięta obu, nowy tani (7) | 24,0 % (4/34) | 22,8 % (1/18) | 24,9 % (4/34) | 27,1 % (0/18) |
| pamięta obu, nowy drogi (25) | 13,4 % (8/34) | 16,8 % (1/18) | 22,2 % (9/34) | 26,3 % (3/18) |
| PODPOWIEDZIANA chwila, ton i tor | 10,0 % (12/34) | 13,4 % (4/18) | 8,5 % (13/34) | 11,5 % (4/18) |

Samodzielnie ODRZUCONY: przy 10 Hz błąd większy o 5,7 [2,0; 9,8] pkt w najlepszym wariancie, przy
3 Hz różnica niepewna (-1,9 [-5,1; 0,5]). Widzi nowych operatorów tam, gdzie ich nie ma: szczyty
w widmie z 0,4 s daje też druga stacja i samo kluczowanie. Z podpowiedzią błąd mniejszy o 6,2 [1,4; 12,4]
pkt przy 3 Hz i 2,9 [0,4; 6,0] przy 10 Hz, więc przyczyna (wpis wyżej) prawdziwa, zawodzi
rozpoznanie, kto się odezwał. Następne: rozpoznawać z dłuższego odcinka (1-2 s, z opóźnieniem)
i w chwilach, gdy nadaje tylko jedna stacja. Lokalnie: out/dwie_stacje (dwoch.py, dwoch2.py).


## 25.12.2026 — Rozpoznanie operatora z 2 s w przód: bez zysku, 95 % zmian zmyślonych

Co 0,5 s Kalman liczy 2 s w przód bez zmiany operatora; to, czego nie wytłumaczył (reszta po odjęciu
obu stacji), daje najwyżej dwa nowe tony, do tego ton zapamiętanego. Każda możliwość liczona od tego
samego stanu, wygrywa z zapasem ZAP, zatwierdzane jest pierwsze 0,5 s. Te same 17 par.
Kontrola = to samo 32 ścieżki bez rozpoznawania (poprzednie tabele: 64). Błąd klucza, mediana
(stacje <= 5 %), zmiana średniej z przedziałem 95 %:

| | 3 Hz | 10 Hz |
|---|---|---|
| kontrola | 16,1 % (9/34) | 11,1 % (12/34) |
| ZAP 20 | 20,5 % (6/34), +1,8 [-2,6; 4,9] pkt | 18,0 % (8/34), +3,0 [-0,8; 6,9] pkt |
| ZAP 60 | 16,9 % (8/34), -0,4 [-4,4; 2,4] pkt | 12,0 % (10/34), +0,6 [-2,4; 4,1] pkt |

ODRZUCONE. Zgłoszonych zmian słusznych 4 z 73 (3 Hz) i 4 z 80 (10 Hz) przy ZAP 60, prawdziwych
było 21 i 23. „Słuszna” = ton do 3 Hz i chwila do ok. 0,8 s od skoku w nagraniu osobnym; część
„zmyślonych” może być powrotem do zgubionego toru, tego nie rozdzielono. Zysk słusznych zwykle
większy (mediana 310 wobec 128 i 182 wobec 145), ale przy 10 Hz prawie się nie różni, więc sam
próg nie wystarczy. HIPOTEZA: gdy tor już jest zły, reszta po odejmowaniu udaje nową stację.
Poprzednia próba (0,4 s) i ta pytały o zmianę dopiero w mieszance.
Następne: rozpoznawać operatorów tam, gdzie słychać jedną stację (przed zderzeniem), i w zderzeniu
wybierać tylko spośród znanych. Lokalnie: out/dwie_stacje (dalej.py, dalej_k.py).


## 25.12.2026 — Wybór tylko spośród znanych operatorów: zysk przy 3 Hz, ale tylko z właściwą książką

Każda stacja ma najwyżej dwóch operatorów: tego z początku wycinka i jednego znanego z góry (ton, siła,
tempo). Po przerwie wybór tylko między nimi, z 2 s w przód. Książka „wycinek” = drugi operator zmierzony
na tym samym 30 s (UŁATWIENIE, 9 z 34 stacji go ma). Książka „przed” = ostatni inny ton słyszany przed
wycinkiem, jak na żywo (27 stacji). Te same 17 par, 32 ścieżki, ZAP 30. Mediana błędu klucza
(stacje <= 5 %), zmiana średniej z przedziałem 95 %:

| | 3 Hz | 10 Hz |
|---|---|---|
| kontrola | 16,1 % (9/34) | 11,1 % (12/34) |
| książka „wycinek” | 13,5 % (10/34), -3,2 [-6,4; -0,8] pkt | 9,4 % (11/34), -1,1 [-3,6; 0,8] pkt |
| książka „przed” | 16,0 % (9/34), -2,6 [-6,7; 0,8] pkt | 12,5 % (12/34), -0,3 [-1,9; 1,2] pkt |

ZAP 10 daje to samo. Pewny jest tylko zysk z ułatwieniem przy 3 Hz (9 stacji lepiej, 1 gorzej).
Książka „przed” zgadza się z operatorem z wycinka tylko u 2 stacji: nagranie sprzed zderzenia ma wielu
rozmówców (zgłoszenia SQ2MMX), „ostatni” to zwykle nie ten. Zmian słusznych nadal mało: 5 z 24
(„wycinek”, 3 Hz), 0 z 26 („przed”, 3 Hz). HIPOTEZA: część zysku to nie rozpoznanie, tylko ponowne
złapanie zgubionego toru, bo „przed” bez jednej słusznej zmiany też poprawia niektóre pary (6 i 10).
DO PROGRAMU NIE WCHODZI; zmiana operatora w zderzeniu odłożona. Warto wrócić przy łączności dwóch
stałych rozmówców. Następne: start z mieszanki i ponowne łapanie toru tej samej stacji.
Lokalnie: out/dwie_stacje/znani.py.


## 25.12.2026 — Ponowne łapanie tej samej stacji: mały zysk przy 10 Hz, żaden przy 3 Hz

Co 0,5 s, gdy reszta po odjęciu obu stacji przekracza 1,5 raza szum, Kalman próbuje wystartować tor 1, 2
albo oba od nowa: ton i siła ze startu, sześć faz, tempo bez zmian; 2 s w przód, wygrana z zapasem ZAP.
„Podpowiedź” = co 0,5 s prawdziwa faza, ton i siła z nagrania osobnego. Te same 17 par, 32 ścieżki.
Mediana błędu klucza (stacje <= 5 %), zmiana średniej z przedziałem 95 %, stacje lepiej/gorzej:

| | 3 Hz | 10 Hz |
|---|---|---|
| kontrola | 16,1 % (9/34) | 11,1 % (12/34) |
| łapanie, ZAP 10 | 17,8 % (9/34), +0,8 [-0,7; 2,5], 5/9 | 9,9 % (13/34), -0,3 [-1,2; 0,8], 9/4 |
| łapanie, ZAP 30 | 18,1 % (9/34), +0,8 [-0,7; 2,5], 5/9 | 10,1 % (13/34), -1,3 [-2,0; -0,6], 11/0 |
| podpowiedź | 16,6 % (9/34), -2,5 [-6,2; 1,0], 13/10 | 8,8 % (10/34), 0,0 [-1,6; 1,4], 11/14 |

Zysk przy 10 Hz mały i z najlepszego z czterech porównań; słów nie liczono. Do programu nie wchodzi.
WAŻNIEJSZE: nawet prawdziwa faza co 0,5 s nie daje pewnego zysku, a w parach bez zmiany operatora
zmiana wynosi +0,4 (3 Hz) i -1,0 pkt (10 Hz). Zgubiona faza NIE jest więc główną przyczyną błędów.
Pierwszy bieg podpowiedzi był błędny: ton z 0,1 s, a przy 5 Hz to pół obrotu fazy (znak przypadkowy);
ważny jest odnowa_sufit.txt, wiersze „podpowiedz” w odnowa.txt pominąć.
Następne: obejrzeć pary bez zmiany operatora z błędem > 5 % (prawda z sieci, przyjęty szum, tempo,
siła). Lokalnie: out/dwie_stacje (odnowa.py).


## 25.12.2026 — Część nadajników zaczyna każdy znak od przypadkowej fazy; po poprawce 181 słów zamiast 118

Objaw: w parach BEZ zmiany operatora połowa stacji miała > 5 % błędów, a Kalman mylił się (do 20 %)
nawet na stacji nadającej SAMEJ, silnej i czystej, gdzie próg na obwiedni zgadza się z wzorcem w > 97 %.
Przyczyna: Kalman zakładał, że nośna biegnie dalej przy zwolnionym kluczu. Zgodność przeskoku fazy
między sąsiednimi znakami z jednym tonem (okna po 15 przejść; czysty przypadek 0,43 [0,29; 0,59]):
większość z 34 stacji 0,85-1,00, dziewięć <= 0,65. Z tych dziewięciu pięć ma w znakach równy ton
(rozrzut <= 2 Hz) i zgodność 0,36-0,43, czyli faza przypadkowa; u pozostałych czterech miesza się
zmiana operatora albo za mało przejść. Dlaczego nadajnik tak robi, nie wiemy (HIPOTEZA: synteza
startuje od nowa przy każdym naciśnięciu).
Poprawka: przy początku znaku sześć faz co 60 stopni zamiast ciągłej.

Stacja sama, 34 stacje: błąd klucza, mediana 2,5 -> 0,5 %, stacji <= 5 % 21 -> 27.
Dwie stacje, 17 par, 64 ścieżki, mediana (stacje <= 5 %), zmiana średniej z przedziałem 95 %:

| | 3 Hz | 10 Hz |
|---|---|---|
| faza ciągła | 14,9 % (9/34) | 9,9 % (13/34) |
| nowa faza u obu | 9,7 % (10/34), +0,4 [-6,4; 6,5] pkt | 3,7 % (18/34), -2,7 [-4,7; -0,8] pkt |
| nowa faza tylko, gdy zgodność < 0,8 | 7,1 % (12/34), -6,3 [-12,8; -0,6] pkt | 4,0 % (22/34), -3,1 [-6,0; -0,8] pkt |

Słowa z 370 (ostatni wariant; druga odjęta, resztę czyta sieć): dziś 40 i 55, poprzedni Kalman
(32 ścieżki) 100 i 118, teraz 124 (+24 [-7; 66], niepewne) i 181 (+63 [30; 101]).
UŁATWIENIA: ton, siła, tempo, faza startu i zgodność faz z nagrań osobnych; próg 0,8 dobrany na
tych samych nagraniach. DO SPRAWDZENIA na innych zgłoszeniach.
SPROSTOWANIE: wpis „Kalman gubi tor, gdy po przerwie odzywa się INNY operator” przecenia tę przyczynę.
Większość stacji o niskiej zgodności faz siedzi właśnie w parach „ze skokiem”, a przypadkowa faza
rozmywa też pomiar tonu. Oba skutki są tam zmieszane. Zdanie „zgubiona faza nie jest główną
przyczyną” dotyczyło fazy podpowiadanej co 0,5 s; faza wymaga odnowienia przy KAŻDYM znaku.
Lokalnie: out/dwie_stacje (pacjent, sama, slad, fazy, fazy2, slowa2).


## 25.12.2026 — Potwierdzenie na drugiej połowie zgłoszeń: odejmowanie tak, zysk słów z nowej fazy nie

Pierwsze 34 stacje to co drugie zgłoszenie z listy; tu użyto tych pominiętych: 40, jedno odpadło
(wzorzec bez znaków), 38 w 19 parach. Wszystko zamrożone przed biegiem: 64 ścieżki, próg 0,8, te same
odstępy, bez odsiewu jakości. Warunek ustalony z góry: przy 10 Hz więcej słów z nową fazą niż z ciągłą
i cały przedział 95 % powyżej zera.

| słowa z 397 | 3 Hz | 10 Hz |
|---|---|---|
| dziś | 45 | 68 |
| Kalman, faza ciągła | 109 | 160 |
| Kalman, nowa faza przy zgodności < 0,8 | 114 | 169 |
| nowa minus ciągła | +5 [-3; 14] | +9 [-1; 24] |
| nowa minus dziś | +69 [17; 117] | +101 [44; 157] |

WARUNEK NIESPEŁNIONY: zysk słów z nowej fazy niepotwierdzony. Wcześniejsze +63 porównywało też 32
z 64 ścieżkami, więc nie było samą zasługą fazy.
Potwierdzone: (1) odjęcie drugiej stacji daje ponad 2 razy więcej słów niż dziś; (2) nadajniki
z przypadkową fazą istnieją: 6 z 38 ma zgodność <= 0,45 (przypadek: 0,43); (3) mniej błędów klucza:
3 Hz 11,6 -> 7,5 % (średnio -3,2 [-6,7; -0,7] pkt), 10 Hz 12,9 -> 3,4 % (-2,7 [-5,3; -0,3]);
(4) stacja sama: mediana 1,7 -> 0,6 %, stacji <= 5 % 25 -> 33 z 38.
Zysk słów siedzi tylko w 7 z 19 par ze stacją o niskiej zgodności (10 Hz: 25 -> 34), reszta z definicji
bez zmian (135). Te same UŁATWIENIA co wyżej (ton, siła, tempo, zgodność z nagrań osobnych),
ten sam odbiornik SQ2MMX. Lokalnie: out/dwie_stacje/potw.py.


## 25.12.2026 — Jedna słaba stacja, Kalman z grzebieniem i nową fazą: bez zysku; zysk zależy od nadajnika

Próba jak z podpowiedziami: 35 zgłoszeń po 30 s z dodanym prawdziwym szumem, +3/0/-3 dB, razem 1125 słów
do odczytania, waga cech uczona na innych nagraniach. Kalman BEZ podpowiedzi (ton z trackera, siła i tempo
z zaszumionego dźwięku), wynik = szansa klucza z 48 ścieżek z opóźnieniem 1 s, dodana do cech sieci.

| wariant | słów razem | +3 | 0 | -3 dB |
|---|---|---|---|---|
| dziś | 310 | 194 | 100 | 16 |
| kontrola (sieć przeliczona) | 340 | 213 | 109 | 18 |
| Kalman z nocy (bank tonów, bez grzebienia) | 364 | 219 | 124 | 21 |
| + grzebień, faza ciągła | 343 | 202 | 114 | 27 |
| + grzebień, nowa faza | 342 | 209 | 108 | 25 |
| + nowa faza, sieć w środku Kalmana | 372 | 217 | 122 | 33 |
| + nowa faza, prawdziwe tempo | 328 | 202 | 97 | 29 |

ODRZUCONE jako ulepszenie: nowa faza wobec Kalmana z nocy -22 [-49; 7], z siecią w środku +8 [-18; 35]
słów (12 nagrań lepiej, 14 gorzej). Prawdziwe tempo nie pomaga, więc to nie wina tempa (w szumie trafione
do 10 % w 51 z 105). Sam Kalman bez sieci: 186.
Po fakcie, z rozbicia (HIPOTEZA, zgodność faz mierzona na czystym dźwięku): Kalman z nocy
pomaga stacjom trzymającym fazę (26 nagrań: 237 -> 281), a szkodzi tym o zgodności < 0,8
(9 nagrań: 103 -> 83). Pięć nagrań z pewnie przypadkową fazą: 82 -> 64. Nowa faza tylko łagodzi szkodę.
Następne: Kalman z nocy włączany według nadajnika, zgodność faz mierzona w szumie; sprawdzać na
nieużywanej połowie zgłoszeń. Lokalnie: out/dwie_stacje (slaba1.py, slaba2.py, grupy.py).


## 25.12.2026 — Kalman według nadajnika na nieużywanej połowie: 441 słów wobec 340 dziś

Kalman z nocy (bank tonów, bez grzebienia) włączany tylko, gdy nadajnik trzyma fazę; zgodność faz mierzona
W SZUMIE, z odczytu sieci. Wagi cech i próg (0,65; płasko między 0,50 a 0,80) z pierwszych 35 zgłoszeń, ocena
na 40 pominiętych: 408 słów x 3 poziomy szumu (+3/0/-3 dB). Bez podpowiedzi.

| | słów razem | +3 | 0 | -3 dB |
|---|---|---|---|---|
| dziś | 340 | 216 | 98 | 26 |
| sieć przeliczona | 380 | 227 | 118 | 35 |
| Kalman zawsze | 433 | 247 | 152 | 34 |
| Kalman według nadajnika | 441 | 254 | 156 | 31 |

Warunek ustalony przed biegiem miał dwie części: lepiej niż sieć przeliczona +61 [33; 91] SPEŁNIONE
(nagrania 23 lepiej, 5 gorzej); lepiej niż Kalman zawsze +8 [-1; 19] NIESPEŁNIONE (6 lepiej, 3 gorzej).
Wobec dziś +101 [54; 148], 27 lepiej, 10 gorzej. Sam „Kalman zawsze” wobec sieci przeliczonej: +53 [22; 86].
Rozpoznanie w szumie: przy zgodności >= 0,8 na czystym włączony w 77 z 87, przy < 0,8 w 4 z 27.
Powtórzył się podział: stacje trzymające fazę 307 -> 367, pozostałe 62 -> 52.
NIE ZMIERZONE: fałszywe znaki na samym szumie, prawdziwe słabe stacje (tu szum dodany), odbiór na żywo.
Kalman liczy tam i z powrotem, więc na żywo potrzebuje opóźnienia. Do programu jeszcze nie wchodzi.
Lokalnie: out/dwie_stacje/slaba3.py.


## 25.12.2026 — Kalman według nadajnika na całych nagraniach: nie szkodzi, ale i nie pomaga

Ten sam układ co wyżej (wagi z połowy zgłoszeń, próg 0,65), okna 30 s, BEZ dodanego szumu. Dekoder z bramką
taktu (jak pliki) i z filtrem pustych przerw (jak na żywo). „Nowy” = sieć przeliczona, Kalman według nadajnika.

| | bramka: dziś | nowy | filtr: dziś | nowy |
|---|---|---|---|---|
| nośna IC-7300, zn/min | 1,11 | 2,62 | 0,00 | 0,16 |
| AM z KiwiSDR | 4,19 | 3,56 | 2,26 | 3,11 |
| SSB z KiwiSDR | 1,90 | 1,60 | 1,00 | 0,80 |
| pokój, mikrofon | 1,35 | 0,00 | 0,35 | 0,41 |
| znana treść, 106 nagrań, słów z 1675 | 1296 | 1297 | 1291 | 1295 |
| zgłoszenia (43 nieużywane, pierwsze 5 min), znane słowa | 1352 | 1363 | 1444 | 1434 |

Różnice słów nieistotne: znana treść +1 [-13; 14] i +4 [0; 9], zgłoszenia +11 [-38; 64] i -10 [-39; 18]
(14 nagrań lepiej, 17-18 gorzej). Fałszywe znaki raz mniej, raz więcej; z filtrem na AM o 0,85/min
więcej. Kalman na nagraniach bez telegrafii prawie się nie włącza (0-4 % okien), więc te zmiany robi
samo przeliczenie sieci.
DO PROGRAMU NIE WCHODZI. Zysk +101 słów z wpisu wyżej dotyczył stacji zagłuszonych DODANYM szumem.
HIPOTEZA: w prawdziwych zgłoszeniach słowa giną głównie z innych powodów niż szum (zakłócenia, zaniki,
ręka), a stacje na granicy szumu rzadko tam są, bo operator zgłasza to, co słyszy. Do rozstrzygnięcia
potrzebne prawdziwe słabe stacje ze znaną treścią. Lokalnie: out/dwie_stacje/cale.py.


## 25.12.2026 — Kalman na beaconach NCDXF (prawdziwe słabe stacje): bez zysku, temat zamknięty

Znak znany z rozkładu, okienko 10 s, znak nadany raz (~22 WPM). Wagi i próg zamrożone z połowy zgłoszeń.
Październik: 14 nagrań, 8 z rozpoznanym układem okienek (338 okienek). Dziś 18:52-19:04 UTC: 10 nowych
nagrań z KiwiSDR (14/18/21 MHz), 8 z układem (473 okienka). „Nowy” = Kalman według nadajnika.

| | całe znaki: dziś | nowy | dobre litery: nowy minus dziś |
|---|---|---|---|
| październik | 29 | 25 | -18 [-28; -9] |
| 25.12 | 13 | 13 | +3 [-17; 23] |

Żaden sposób nie odczytał ANI JEDNEGO całego znaku przy sygnale między -3 a 9 dB (719 okienek; sygnał w paśmie
50 Hz względem końca okienka). Całe znaki są prawie tylko powyżej 9 dB, a tam Kalman w październiku
popsuł 4, naprawił 0. Sama sieć przeliczona, bez Kalmana, gorsza w obu: -14 [-24; -5] i -21 [-38; -6] liter.
ZAMKNIĘTE: na prawdziwym paśmie Kalman nie dał zysku ani w zgłoszeniach, ani na beaconach; +101 słów było tylko
przy szumie dodanym do nagrań. Wniosek na przyszłość: próba z dodanym szumem nie wystarcza do decyzji.
OGRANICZENIA: znak trwa ~4 s, więc Kalman ma mało czasu (w długim nadawaniu może być inaczej); układ okienek
w kilku nagraniach słaby (10-16 punktów), więc część „dobrych liter” to przypadek, u obu tak samo.
Lokalnie: out/dwie_stacje/beacony_*; nagrania w W:/nagrania_cw/beacony_ncdxf_kiwisdr/dzien/20261225_18UTC.


## 25.12.2026 — Filtr pustych przerw nie obcina już końców znaków wywoławczych (4Z8 -> 4Z8T)

Objaw: próba przy radiu 25.12, filtr dwa razy zostawił CQ 4Z8 zamiast CQ 4Z8T (T z oceną -3,5 i -3,4,
próg -2,6). Przyczyna: znak na końcu nadania ma sąsiadów z jednej strony, a filtr oceniał każdy
znak osobno. Co pomogło: słabszy znak (ocena >= -6) zostaje, gdy w tym samym słowie jest znak pewny
(>= 0), a wszystkie między nimi same przeszły próg. Mieszka w dsp/puste_przerwy.py (zostaja) i
tools/na_zywo.py (oceny_ost). Samotny śmieć nie ma za kim stanąć.

Tor na żywo, stały krok 0,25 s, stara i nowa zasada w tym samym przebiegu, 226 nagrań:

| | stara | nowa |
|---|---|---|
| test, słowa | 1351 | 1359 (+8 [2; 15], 6 lepiej, 0 gorzej) |
| zgłoszenia, znane słowa | 943 | 950 (+7 [-1; 14], 10 lepiej, 2 gorzej) |
| zmyślone znaki: nośna, AM, SSB, pokój (46 min) | 99 | 104 |

Połowa nagrań, na której progów nie dobierano: test 672 -> 679, zgłoszenia 461 -> 467, zmyślone 60 -> 65.
Uwaga: „znaki dalej w słowie” dodano PO obejrzeniu tej sesji (sam sąsiad obok nie ratował T przy 8
z oceną -1,1), a druga połowa była wtedy już raz oglądana. Powrót 4Z8T to dowód, że usterka znikła, nie niezależna próba.
Pułapka pomiaru: OdczytNaZywo.dodaj pomija kroki, gdy poprzedni trwał za długo, więc przy 7-11 biegach
naraz tekst zależy od obciążenia (5 z 20 nagrań powtórzyło się co do znaku). Do pomiarów wymuszać
stały krok (out/czworo/sprawdz2.py); wtedy program zgadza się z symulacją 227/227.


## 25.12.2026 — „DEMO – radio niepodłączone” na pasku stanu

Objaw: operator przez 20 minut oceniał filtr przy radiu, a program grał demo; sesja nie powstała
(demo celowo nie nagrywa). Przyczyna: radia nie było w Windows (ani karty, ani COM4), więc start
przeszedł na demo, jak ma być od 18.12 — ale mówiło o tym tylko „Wejście dźwięku: demo” zwykłym drukiem.
Co pomogło: pogrubiony czerwony napis w tym samym miejscu: „DEMO – radio niepodłączone”, gdy zapamiętanego
wejścia nie ma, albo „DEMO – sygnał z programu, nie z radia”, gdy demo wybrano lub to pierwszy start.
Bez okienek i przycisków. Po przejściu na inne źródło wraca zwykła nazwa. Mieszka w
tools/gui/dekoder.py (_pokaz_wejscie), po angielsku w dekoder_en.ts.
