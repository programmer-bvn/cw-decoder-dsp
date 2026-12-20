#!/bin/bash
# Przebieg sieci zboczy od zbioru do porównania (06.11, gałąź elementy).
#
#   wsl -u root -- bash tools/bieg_zboczy.sh 6 80000 20        (z katalogu projektu)
#   pozycje: wersja generatora (5/6), klipów na część, epoki, części (2),
#            nazwa biegu (domyślnie = wersja; runs/zbocza_<nazwa>),
#            rytm — udział klipów z rytmem przerw z pasma (11.12; 0 = jak dawniej)
#   11.12: wsl -u root -- bash tools/bieg_zboczy.sh 5 80000 20 2 5r75 0.75
#   — jak zboczy_5, tylko rytm przerw; na końcu pomiar standardowy obu modeli.
#            szybkie — udział klipów z szybką wstawką (20.12; 0 = bez; 8. pozycja,
#            bib można dać "" ); CW_PROCESY=n — mniej procesów generatora
#   20.12: wsl -u root -- bash tools/bieg_zboczy.sh 5 80000 20 2 5s 0 "" 0.3
#            bib — katalog z oknami z biblioteki próbek (13.12; tools.zbocza_trening
#            z_biblioteki), dołączany do treningu obok syntetyków; brak = bez
#   13.12: wsl -u root -- bash tools/bieg_zboczy.sh 5 80000 20 2 5b 0 out/zbocza/bib
#   Części zbioru wspólne dla wersji (out/zbocza/z<wersja>) — istniejące
#   nie są generowane drugi raz, więcej części = dołożenie nowych.
#
# Wcześniejsze biegi (zboczy_1..5, out/zbocza/bieg_*.log) szły ręcznymi
# poleceniami — ten skrypt robi to samo w jednym kawałku i kończy dwiema
# liczbami, które muszą iść razem: test słów (zboczy_5 na zestawie z 06.11: 1520/1659) i fałszywe
# znaki na minutę na negatywach, których sieć nie widziała (TRENING.txt).
# Wszystko do out/zbocza/bieg_<nazwa>.log; wynik na końcu logu.

WERSJA=${1:-6}
N=${2:-80000}
EPOKI=${3:-20}
CZESCI=${4:-2}
NAZWA=${5:-$WERSJA}
RYTM=${6:-0}
BIB=${7:-}
SZYBKIE=${8:-0}
cd "$(dirname "$0")/.." || { echo "BŁĄD: brak katalogu projektu"; exit 1; }
LOG=out/zbocza/bieg_${NAZWA}.log
ZBIOR=out/zbocza/z${WERSJA}
[ "$RYTM" != "0" ] && ZBIOR=out/zbocza/z${WERSJA}r${RYTM}
[ "$SZYBKIE" != "0" ] && ZBIOR=${ZBIOR}s${SZYBKIE}
RUN=runs/zbocza_${NAZWA}
NEG=${CW_NEGATYWY:-/mnt/w/nagrania_cw/negatywy}
mkdir -p out/zbocza "$ZBIOR"
exec > >(tee -a "$LOG") 2>&1
# 13.12: blokada W:\_noc_trwa (12.12 bieg 5r75 wyłączony przez strażnika innego projektu)
source srodowisko/noc_trwa.sh && noc_trwa_start "zbocza_${NAZWA}" "$LOG"
echo "start $(date)  bieg $NAZWA, wersja $WERSJA, rytm $RYTM, szybkie $SZYBKIE, zbiór $ZBIOR${BIB:+ + $BIB}, $N klipów x $CZESCI, $EPOKI epok, kod $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + zmiany')"

source srodowisko/rtx3050_setenv.sh || { echo "BŁĄD: setenv.sh"; exit 1; }
python -c "import tensorflow as tf; print('karty:', tf.config.list_physical_devices('GPU'))" 2>&1 | grep karty

krok() { echo; echo "=== $1 ($(date +%H:%M)) ==="; }

for i in $(seq 0 $((CZESCI - 1))); do
  if [ -f "$ZBIOR/czesc_$i.npz" ]; then
    echo "część $i jest — pomijam generowanie"
  else
    krok "zbiór, część $i"
    python -m tools.zbocza_trening generuj "$ZBIOR/czesc_$i.npz" "$N" --seed $((i + 1)) --wersja "$WERSJA" --rytm "$RYTM" --szybkie "$SZYBKIE" ${CW_PROCESY:+--procesy "$CW_PROCESY"} \
      || { echo "BŁĄD: generowanie części $i"; exit 1; }
  fi
done

DOLACZ=()
if [ -n "$BIB" ]; then
  if ! ls "$BIB"/*.npz >/dev/null 2>&1; then
    krok "okna z biblioteki próbek -> $BIB"
    python -m tools.zbocza_trening z_biblioteki "$BIB/okna.npz" \
      "${CW_PROBKI:-/mnt/w/cw_probki}/rzeczywiste" || { echo "BŁĄD: okna z biblioteki"; exit 1; }
  fi
  DOLACZ=(--dolacz "$BIB")
fi

krok "trening $RUN"
python -m tools.zbocza_trening trenuj "$ZBIOR" "$RUN" --epoki "$EPOKI" "${DOLACZ[@]}" 2>&1 | grep -v "^I0000\|^W0000\|bfc_allocator\|^  *[0-9]*/[0-9]* \[" \
  || true
[ -f "$RUN/best.keras" ] || { echo "BŁĄD: brak $RUN/best.keras po treningu"; exit 1; }

krok "syntetyk: sieć vs próg klasyczny"
python -m tools.zbocza_trening ocen "$RUN/best.keras" 2>&1 | grep -v "^I0000\|^W0000"

krok "test słów (zboczy_5 na zestawie z 06.11: 1520/1659)"
python -m tools.tester_viterbi --model "$RUN/best.keras" > "out/viterbi_zb${NAZWA}.txt" 2>&1
grep "RAZEM" "out/viterbi_zb${NAZWA}.txt"

krok "halucynacje na negatywach spoza treningu"
for m in runs/zbocza_5 "$RUN"; do
  [ "$m" = runs/zbocza_5 ] && [ -f out/halucynacje_zbocza_5_test.txt ] && { cat out/halucynacje_zbocza_5_test.txt; continue; }
  python -m tools.halucynacje ocen --model "$m/best.keras" --bank "$NEG" \
    --out "out/halucynacje_$(basename "$m")_test.txt" 2>&1 | grep -v "^I0000\|^W0000"
done

# 11.12: pomiar standardowy (jak program: przygotowanie, bramka taktu, Viterbi;
# zbiór testowy, negatywy, zgłoszenia z podziałem ocena/trening) — liczby z HISTORII
krok "pomiar standardowy: $RUN"
python -m tools.pomiar_standardowy "$RUN/best.keras" "zb${NAZWA}" tnr 2>&1 | grep -v "^I0000\|^W0000\|^  [0-9]" \
  | tee "out/zbocza/pomiar_zb${NAZWA}.txt"
if [ ! -f out/zbocza/pomiar_zb5.txt ]; then
  krok "pomiar standardowy: runs/zbocza_5 (odniesienie)"
  python -m tools.pomiar_standardowy runs/zbocza_5/siec.npz z5_stary tnr 2>&1 | grep -v "^I0000\|^W0000\|^  [0-9]" \
    | tee out/zbocza/pomiar_zb5.txt
fi

echo; echo "KONIEC $(date)"
