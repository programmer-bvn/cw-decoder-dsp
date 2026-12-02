#!/bin/bash
# Bieg konstelacji (02.12, gałąź konstelacja): zbiór 7 -> dwie sieci -> porównanie.
#
#   wsl -u root -- bash tools/bieg_konstelacji.sh 80000 20 3      (z katalogu projektu)
#   pozycje: klipów na część, epoki, części
#
# Dwie sieci na TYCH SAMYCH danych (out/zbocza/z7): runs/zbocza_7 z wejściem
# I/Q i runs/zbocza_7b bez niego (architektura zboczy_5). Różnica 7 - 7b to
# zysk z konstelacji; 7b - zboczy_5 to zysk z samych danych (kanał fazy,
# klipy 6 s ze słowami). Bez kontroli nie da się tego rozdzielić.
# Wszystko do out/zbocza/bieg_7.log; tabela na końcu.

N=${1:-80000}
EPOKI=${2:-20}
CZESCI=${3:-3}
cd "$(dirname "$0")/.." || { echo "BŁĄD: brak katalogu projektu"; exit 1; }
LOG=out/zbocza/bieg_7.log
ZBIOR=out/zbocza/z7
NEG=${CW_NEGATYWY:-/mnt/w/nagrania_cw/negatywy}
mkdir -p out/zbocza "$ZBIOR"
exec > >(tee -a "$LOG") 2>&1
echo "start $(date)  konstelacja, $N klipów x $CZESCI, $EPOKI epok, kod $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + zmiany')"

source srodowisko/rtx3050_setenv.sh || { echo "BŁĄD: setenv.sh"; exit 1; }
python -c "import tensorflow as tf; print('karty:', tf.config.list_physical_devices('GPU'))" 2>&1 | grep karty

krok() { echo; echo "=== $1 ($(date +%H:%M)) ==="; }
filtr() { grep -av "^I0000\|^W0000\|bfc_allocator\|^  *[0-9]*/[0-9]* \["; }

for i in $(seq 0 $((CZESCI - 1))); do
  if [ -f "$ZBIOR/czesc_$i.npz" ]; then
    echo "część $i jest — pomijam generowanie"
  else
    krok "zbiór, część $i"
    python -m tools.zbocza_trening generuj "$ZBIOR/czesc_$i.npz" "$N" --seed $((i + 1)) --wersja 7 \
      || { echo "BŁĄD: generowanie części $i"; exit 1; }
  fi
done

for RUN in runs/zbocza_7 runs/zbocza_7b; do
  if [ -f "$RUN/best.keras" ]; then
    echo "$RUN/best.keras jest — pomijam trening"
    continue
  fi
  FLAGA=""; [ "$RUN" = runs/zbocza_7b ] && FLAGA="--bez-iq"
  krok "trening $RUN $FLAGA"
  python -m tools.zbocza_trening trenuj "$ZBIOR" "$RUN" --epoki "$EPOKI" $FLAGA 2>&1 | filtr || true
  [ -f "$RUN/best.keras" ] || { echo "BŁĄD: brak $RUN/best.keras po treningu"; exit 1; }
done

for RUN in runs/zbocza_5 runs/zbocza_7b runs/zbocza_7; do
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

krok "PODSUMOWANIE"
for N_ in zbocza_5 zbocza_7b zbocza_7; do
  echo "--- $N_"
  grep -a "RAZEM" "out/viterbi_$N_.txt"
  tail -n 8 "out/halucynacje_${N_}_test.txt" 2>/dev/null
  grep -a "sieć" "out/zbocza/ocen_konst_$N_.txt"
done
echo; echo "KONIEC $(date)"
