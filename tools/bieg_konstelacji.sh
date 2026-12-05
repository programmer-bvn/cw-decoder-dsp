#!/bin/bash
# Bieg konstelacji (02.12, gałąź konstelacja): zbiór 7 -> dwie sieci -> porównanie.
#
#   wsl -u root -- bash tools/bieg_konstelacji.sh 80000 20 3 [8]   (z katalogu projektu)
#   pozycje: klipów na część, epoki, części, wersja zbioru (7 domyślnie)
#
# Wersja 8 (03.12): zbiór z negatywem „stała nośna na tonie”, jedna sieć
# runs/zbocza_8 (bez kontroli — porównanie z zboczy_7 z biegu 7), log bieg_8.log.
#
# Wersja 9 (05.12): nośna bez stacji ±35 Hz od tonu i pływająca, I/Q
# z drugim stopniem (dsp/konstelacja NOSNA_*); runs/zbocza_9, log bieg_9.log.
#   wsl -u root -- bash tools/bieg_konstelacji.sh 80000 20 3 9
# Od 9 na końcu także pomiar standardowy (out/zbocza/pomiar_z9.txt) —
# porównanie z z7/z8 liczonymi 05.12 z tym samym I/Q.
#
# Powtórka (06.12): piąta pozycja = przebieg, np. p2. Ten sam zbiór
# (out/zbocza/z7 jest — bez generowania), sieci runs/zbocza_7_p2
# i runs/zbocza_7b_p2 z ziarnem treningu z cyfr przebiegu, log bieg_7_p2.log,
# pomiar standardowy obu. Pytanie: czy +182 słowa zgłoszeń 7 nad 7b
# z nocy 7 przetrwają inny trening (z8 tą samą architekturą: -267).
#   wsl -u root -- bash tools/bieg_konstelacji.sh 80000 20 3 7 p2
#
# Dwie sieci na TYCH SAMYCH danych (out/zbocza/z7): runs/zbocza_7 z wejściem
# I/Q i runs/zbocza_7b bez niego (architektura zboczy_5). Różnica 7 - 7b to
# zysk z konstelacji; 7b - zboczy_5 to zysk z samych danych (kanał fazy,
# klipy 6 s ze słowami). Bez kontroli nie da się tego rozdzielić.
# Wszystko do out/zbocza/bieg_7.log; tabela na końcu.

N=${1:-80000}
EPOKI=${2:-20}
CZESCI=${3:-3}
WERSJA=${4:-7}
PRZEBIEG=${5:-}
SUF=${PRZEBIEG:+_$PRZEBIEG}
ZIARNO=${PRZEBIEG//[!0-9]/}
cd "$(dirname "$0")/.." || { echo "BŁĄD: brak katalogu projektu"; exit 1; }
LOG=out/zbocza/bieg_$WERSJA$SUF.log
ZBIOR=out/zbocza/z$WERSJA
if [ "$WERSJA" = 7 ]; then
  SIECI="runs/zbocza_7$SUF runs/zbocza_7b$SUF"; OCENA="runs/zbocza_5 runs/zbocza_7b runs/zbocza_7"
  [ -n "$SUF" ] && OCENA="runs/zbocza_7b$SUF runs/zbocza_7$SUF"
else
  SIECI="runs/zbocza_$WERSJA"; OCENA="runs/zbocza_$WERSJA"
fi
NEG=${CW_NEGATYWY:-/mnt/w/nagrania_cw/negatywy}
mkdir -p out/zbocza "$ZBIOR"
exec > >(tee -a "$LOG") 2>&1
echo "start $(date)  konstelacja, zbiór $WERSJA${PRZEBIEG:+, przebieg $PRZEBIEG (ziarno ${ZIARNO:-losowe})}, $N klipów x $CZESCI, $EPOKI epok, kod $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + zmiany')"

source srodowisko/rtx3050_setenv.sh || { echo "BŁĄD: setenv.sh"; exit 1; }
python -c "import tensorflow as tf; print('karty:', tf.config.list_physical_devices('GPU'))" 2>&1 | grep karty

krok() { echo; echo "=== $1 ($(date +%H:%M)) ==="; }
filtr() { grep -av "^I0000\|^W0000\|bfc_allocator\|^  *[0-9]*/[0-9]* \["; }

for i in $(seq 0 $((CZESCI - 1))); do
  if [ -f "$ZBIOR/czesc_$i.npz" ]; then
    echo "część $i jest — pomijam generowanie"
  else
    krok "zbiór, część $i"
    python -m tools.zbocza_trening generuj "$ZBIOR/czesc_$i.npz" "$N" --seed $((i + 1)) --wersja "$WERSJA" \
      || { echo "BŁĄD: generowanie części $i"; exit 1; }
  fi
done

for RUN in $SIECI; do
  if [ -f "$RUN/best.keras" ]; then
    echo "$RUN/best.keras jest — pomijam trening"
    continue
  fi
  FLAGA=""; case "$RUN" in runs/zbocza_7b*) FLAGA="--bez-iq" ;; esac
  [ -n "$ZIARNO" ] && FLAGA="$FLAGA --ziarno $ZIARNO"
  krok "trening $RUN $FLAGA"
  python -m tools.zbocza_trening trenuj "$ZBIOR" "$RUN" --epoki "$EPOKI" $FLAGA 2>&1 | filtr || true
  [ -f "$RUN/best.keras" ] || { echo "BŁĄD: brak $RUN/best.keras po treningu"; exit 1; }
done

for RUN in $OCENA; do
  N_=$(basename "$RUN")
  krok "$N_: syntetyk (klipy konstelacji)"
  python -m tools.zbocza_trening ocen "$RUN/best.keras" --konst 2>&1 | filtr | tee "out/zbocza/ocen_konst_$N_.txt"
  krok "$N_: test słów"
  python -m tools.tester_viterbi --model "$RUN/best.keras" > "out/viterbi_$N_.txt" 2>&1
  grep -a "RAZEM" "out/viterbi_$N_.txt"
  krok "$N_: halucynacje na negatywach spoza treningu"
  python -m tools.halucynacje ocen --model "$RUN/best.keras" --bank "$NEG" \
    --out "out/halucynacje_${N_}_test.txt" 2>&1 | filtr
done

if [ "$WERSJA" -ge 9 ] || [ -n "$PRZEBIEG" ]; then
  for RUN in $SIECI; do
    N_=$(basename "$RUN"); TAG="z${N_#zbocza_}"
    krok "$N_: pomiar standardowy"
    python -m tools.pomiar_standardowy "$RUN/best.keras" "$TAG" 2>&1 | filtr | grep -av "^  20" | tee "out/zbocza/pomiar_$TAG.txt"
  done
fi

krok "PODSUMOWANIE"
for RUN in $OCENA; do
  N_=$(basename "$RUN")
  echo "--- $N_"
  grep -a "RAZEM" "out/viterbi_$N_.txt"
  tail -n 8 "out/halucynacje_${N_}_test.txt" 2>/dev/null
  grep -a "sieć" "out/zbocza/ocen_konst_$N_.txt"
  T_="out/zbocza/pomiar_z${N_#zbocza_}.txt"; [ -f "$T_" ] && grep -a "zbiór testowy\|negatywy\|zgłoszenia" "$T_"
done
echo; echo "KONIEC $(date)"
