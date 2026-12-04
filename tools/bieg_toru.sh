#!/bin/bash
# Noc 04/05.12: tor tonu z bramką wybitności (dsp/tune, KL_WYBITNY_DB) kontra
# stara droga — na sieciach zboczy_7 (najlepsza na raporty) i zboczy_5 (w programie).
#
#   wsl -u root -- bash tools/bieg_toru.sh          (z katalogu projektu)
#
# Po co: przy samej nośnej tor błądził po szumie, retune rozmazywał nośną
# i sieć czytała znaki (HISTORIA „Tor tonu przy samej nośnej”). Bramka nie
# rusza syntetyku (test_tonu bit w bit), zmienia prawdziwe nagrania — ile
# i w którą stronę, mówi dopiero pomiar sieci.
#
# Odniesienie („stary”) NIE jest liczone: P z 03-04.12 w out/pomiar/p_z7_stary
# i p_z5_stary (sprawdzone 04.12 — dają liczby z HISTORIA), tester i
# halucynacje w out/viterbi_zbocza_{5,7}.txt, out/halucynacje_zbocza_{5,7}_test.txt.
# Kolejność wg ważności: a0 na zboczy_7, a0 na zboczy_5, potem a6 — urwana noc
# i tak zostawia najważniejsze. Wszystko do out/tor/; zestawienie na końcu
# out/tor/bieg.log i out/tor/PODSUMOWANIE.txt.

cd "$(dirname "$0")/.." || { echo "BŁĄD: brak katalogu projektu"; exit 1; }
mkdir -p out/tor
LOG=out/tor/bieg.log
NEG=${CW_NEGATYWY:-/mnt/w/nagrania_cw/negatywy}
exec > >(tee -a "$LOG") 2>&1
echo "start $(date)  tor tonu: warianty a0, a6; kod $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + zmiany')"

source srodowisko/rtx3050_setenv.sh || { echo "BŁĄD: setenv.sh"; exit 1; }
python -c "import tensorflow as tf; print('karty:', tf.config.list_physical_devices('GPU'))" 2>&1 | grep karty
for d in out/pomiar/p_z7_stary out/pomiar/p_z5_stary; do
  [ "$(ls "$d" 2>/dev/null | wc -l)" -ge 250 ] || { echo "BŁĄD: brak odniesienia $d (P z 04.12)"; exit 1; }
done

krok() { echo; echo "=== $1 ($(date +%H:%M)) ==="; }
filtr() { grep -av "^I0000\|^W0000\|bfc_allocator\|^  *[0-9]*/[0-9]* \[\|WARNING\|absl::"; }
W() { python -m tools.wariant_toru "$@"; }

for WAR in a0 a6; do
  krok "test_tonu, wariant $WAR"
  W "$WAR" tools.test_tonu ocen 2>&1 | filtr | tail -n 4 | tee "out/tor/test_tonu_$WAR.txt"
  for SIEC in 7 5; do
    RUN=runs/zbocza_$SIEC
    MODEL=$RUN/best.keras; [ "$SIEC" = 5 ] && MODEL=$RUN/siec.npz   # jak odniesienie
    TAG=z${SIEC}_$WAR
    krok "zboczy_$SIEC, $WAR: pomiar standardowy"
    W "$WAR" tools.pomiar_standardowy "$MODEL" "$TAG" 2>&1 | filtr > "out/tor/pomiar_$TAG.txt"
    grep -av "^  20" "out/tor/pomiar_$TAG.txt"
    krok "zboczy_$SIEC, $WAR: tester_viterbi"
    W "$WAR" tools.tester_viterbi --model "$RUN/best.keras" > "out/tor/viterbi_$TAG.txt" 2>&1
    grep -a "^RAZEM" "out/tor/viterbi_$TAG.txt" || echo "BŁĄD: tester_viterbi $TAG (out/tor/viterbi_$TAG.txt)"
    krok "zboczy_$SIEC, $WAR: halucynacje bez bramki"
    W "$WAR" tools.halucynacje ocen --model "$RUN/best.keras" --bank "$NEG" \
      --out "out/tor/halucynacje_$TAG.txt" 2>&1 | filtr | grep -a "znaków/min"
  done
done

krok "PODSUMOWANIE"
python - <<'EOF' 2>&1 | filtr | tee out/tor/PODSUMOWANIE.txt
import re
from pathlib import Path
import numpy as np


def pomiar(tag):
    f = Path(f"out/tor/pomiar_{tag}.txt")
    if tag.endswith("stary"):
        return None
    return f.read_text(encoding="utf-8", errors="replace") if f.exists() else None


def liczby(txt):
    if txt is None:
        return {}
    d = {}
    m = re.search(r"całe pliki (\d+), okna 20 s (\d+); plików bez taktu (\d+)", txt)
    if m:
        d["test"] = f"{m[1]} / {m[2]} ({m[3]} bez taktu)"
    for k, a, b in re.findall(r"negatywy (\S+)\s+[\d.]+ min: ([\d.]+) zn/min \(bez bramki ([\d.]+)\)", txt):
        d[k] = f"{a} ({b})"
    m = re.search(r"znane słowa razem (\d+)", txt)
    if m:
        d["SQ2MMX"] = m[1]
    for z in ("20261201_174608", "20261202_184504", "20261202_184920"):
        m = re.search(z + r"_SQ2MMX: znane (\d+)", txt)
        if m:
            d[z] = m[1]
    return d


ODN = {   # 04.12, ten sam pomiar na P z out/pomiar/p_z*_stary
    "z7_stary": {"test": "1370 / 1276 (2 bez taktu)", "ic7300_nosna": "0.00 (51.4)", "kiwi_am": "0.19 (11.3)",
                 "kiwi_ssb": "0.00 (2.0)", "pokoj_mikrofon": "0.06 (1.7)", "SQ2MMX": "2717",
                 "20261201_174608": "114", "20261202_184504": "45", "20261202_184920": "19"},
    "z5_stary": {"test": "1384 / 1289 (0 bez taktu)", "ic7300_nosna": "0.71 (20.2)", "kiwi_am": "4.75 (31.5)",
                 "kiwi_ssb": "1.90 (25.5)", "pokoj_mikrofon": "0.94 (23.0)", "SQ2MMX": "2602",
                 "20261201_174608": "94", "20261202_184504": "31", "20261202_184920": "9"},
}


def viterbi(tag):
    f = Path(f"out/tor/viterbi_{tag}.txt") if not tag.endswith("stary") else \
        Path(f"out/viterbi_zbocza_{tag[1]}.txt")
    if not f.exists():
        return "-"
    m = re.findall(r"^RAZEM: tabela \d+/\d+, viterbi (\d+/\d+)", f.read_text(encoding="utf-8", errors="replace"), re.M)
    return m[-1] if m else "-"


def haluc(tag):
    f = Path(f"out/tor/halucynacje_{tag}.txt") if not tag.endswith("stary") else \
        Path(f"out/halucynacje_zbocza_{tag[1]}_test.txt")
    if not f.exists():
        return "-"
    t = f.read_text(encoding="utf-8", errors="replace")
    return " / ".join(re.findall(r"^\s*(?:ic7300_nosna|kiwi_am|kiwi_ssb|pokoj_mikrofon): ([\d.]+)", t, re.M)) or "-"


CZYSTE = ("probki__Nagrywanie (6)", "probki__ic7300_usb_OK1FPS_7028kHz_FIL3_20261010_1827",
          "probki__ic7300_usb_SN0FMT_20261009_c")


def pod_kluczem(tag):
    """Mediana P pod kluczem (ramki, gdzie zboczy_5 stary > 0,5) — czyste stacje IC-7300."""
    w = []
    for n in CZYSTE:
        k5, p = Path(f"out/pomiar/p_z5_stary/{n}.npy"), Path(f"out/pomiar/p_{tag}/{n}.npy")
        if not (k5.exists() and p.exists()):
            w.append("-"); continue
        k = np.load(k5) > 0.5; p = np.load(p); m = min(k.size, p.size)
        w.append(f"{np.median(p[:m][k[:m]]):.2f}")
    return " / ".join(w)


tagi = [t for s in ("7", "5") for t in (f"z{s}_stary", f"z{s}_a0", f"z{s}_a6")]
dane = {t: (ODN[t] if t in ODN else liczby(pomiar(t))) for t in tagi}
wiersze = [("zbiór testowy: całe / okna 20 s", "test"), ("nośna IC-7300 zn/min (bez bramki)", "ic7300_nosna"),
           ("AM (Kiwi)", "kiwi_am"), ("SSB (Kiwi)", "kiwi_ssb"), ("pokój, mikrofon", "pokoj_mikrofon"),
           ("zgłoszenia SQ2MMX, znane słowa", "SQ2MMX"), ("— 9A170TESLA", "20261201_174608"),
           ("— HS0ZRU (1)", "20261202_184504"), ("— HS0ZRU (2)", "20261202_184920")]
print("TOR TONU: stary / a0 (bramka wybitności) / a6 (bramka ±6 s)\n")
print(f"{'':36s} " + " ".join(f"{t:>26s}" for t in tagi))
for opis, k in wiersze:
    print(f"{opis:36s} " + " ".join(f"{dane[t].get(k, '-'):>26s}" for t in tagi))
print(f"{'tester_viterbi (z 1659)':36s} " + " ".join(f"{viterbi(t):>26s}" for t in tagi))
print(f"{'halucynacje bez bramki n/AM/SSB/pok':36s} " + " ".join(f"{haluc(t):>26s}" for t in tagi))
print(f"{'P pod kluczem N(6)/OK1FPS/SN0FMT_c':36s} " + " ".join(f"{pod_kluczem(t):>26s}" for t in tagi))
for w in ("a0", "a6"):
    f = Path(f"out/tor/test_tonu_{w}.txt")
    print(f"\ntest_tonu {w} (stary: średnio 92.2%):", f.read_text(encoding="utf-8", errors="replace").splitlines()[0] if f.exists() else "-")
EOF
echo; echo "KONIEC $(date)"
