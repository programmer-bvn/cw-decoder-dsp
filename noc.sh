#!/bin/bash
# =============================================================================
#  noc.sh  --  kolejka pomiarów bez nadzoru, na całą noc
#
#  Uruchomienie (w WSL) — bez niczego przed tym:
#
#      ./noc.sh
#      ./noc.sh 200000 40                       # próbki na czesc, epoki
#      ./noc.sh 200000 40 256 '' 40 3000 10     # 10 czesci = 2 mln probek
#      ./noc.sh 200000 40 256 '' 40 3000 5 1    # ostatnia 1 = tez gru
#
#  Pozycje: probki_na_czesc  epoki  batch  wzorzec_zbioru
#           koperta_n  koperta_bledy  czesci  trenuj_gru  rotacja  arch
#
#  arch (10. pozycja): dpu (domyślnie) albo fcn — dekoder ze znakiem na
#  każdy krok 40 ms. Obie wdrażalne na KV260.
#
#  wzorzec_zbioru (4. pozycja): '-' = czesci/, albo SAMA NAZWA KATALOGU,
#  np. czesci_rt (zbiór z prawdziwym tłem, 10.10). Z noc.bat nigdy wzorca
#  z gwiazdką: wsl.exe rozwija ją w listę plików.
#
#  Pusty wzorzec ('') znaczy "wylicz z rozmiaru" -- wtedy zbior i katalogi
#  przebiegow nazywaja sie od LACZNEJ liczby probek, wiec nowy eksperyment
#  nigdy nie wchodzi w katalog starego.
#
#  CO ROBI, PO KOLEI
#      0. ładuje środowisko SAM (nie trzeba source setenv.sh)
#      1. karta -- przerywa, jeśli jej nie widzi
#      2. diag.py
#      3. zbiór -- generuje, jeśli brak albo niekompletny
#      4. trening dpu  -> runs/cw2      (wdrażalny na KV260)
#      5. trening gru  -> runs/gru1     (odniesienie: koszt braku rekurencji)
#      6. koperta i błędy dla dpu
#      7. ODCZYT PRAWDZIWYCH NAGRAŃ z probki/ i porównanie z nadanym
#      8. out/RANO.txt -- kilkanaście linii do przeczytania po powrocie
#      9. commit wyników (push robi noc.bat z Windows)
#
#  Etap 7 jest jedynym, który mówi o pracy NA ANTENIE. Dokładność
#  walidacyjna dotyczy syntetyku: pierwszy model tego projektu miał
#  98,68% i na paśmie dawał fragmenty.
#
#  Etapy 1-3 PRZERYWAJĄ przy awarii, bo bez nich nic nie ma sensu.
#  Od etapu 4 awaria JEDNEGO nie zabija pozostałych: jeśli 'gru' padnie,
#  koperta dla 'dpu' i tak się policzy.
#
#  ZMIERZONE 8/9.09.2026 na RTX 3050, nie szacowane. Poprzednia wersja
#  tego nagłówka mówiła 119 ms/krok i była zmyślona — pomyliłem się
#  czterokrotnie, co doprowadziło do domyślnych 120 epok.
#
#      200 tys., batch 256  ->  719 kroków/epokę, 31 ms/krok
#                           ->  23 s/epokę
#
#  DLACZEGO DOMYŚLNIE 40 EPOK, A NIE 120. Z log.csv przebiegu 'dpu':
#      val_loss ma MINIMUM w epoce 16 (0,1361) i potem tylko rośnie,
#      do 0,2130 w setnej. val_accuracy stoi od 20. epoki.
#      Epoki 17-100 dały +0,3 punktu procentowego i podniosły val_loss
#      o 57%, przy dokładności treningowej 99,98%.
#  Czyli po 20. epoce model już tylko zapamiętuje zbiór. 40 epok daje
#  zapas na wolniejszą zbieżność 'gru' i nic nie traci.
#
#  Wąskim gardłem NIE JEST moc obliczeniowa, a DANE: 200 tys. stałych
#  obrazów to za mało na 624 tys. parametrów przy tej zmienności. Dłuższy
#  trening tego nie naprawia — naprawi to generowanie w locie albo
#  większy zbiór.
#
#  Skoro epoka trwa 23 s, w oknie nocnym mieści się nie jeden trening,
#  a KOLEJKA pomiarów. Dwa przebiegi po 40 epok to około 40 minut.
#
#  Ten skrypt WOLNO uruchamiać przez ./ i NIE trzeba nic robić przed nim.
#
#  Dlaczego to działa, choć setenv.sh trzeba sourcować: wykonanie przez ./
#  tworzy powłokę potomną, a zmienne ustawione w niej giną razem z nią.
#  Ale trening dzieje się WEWNĄTRZ tej powłoki, więc środowisko jest
#  potrzebne dokładnie tyle, ile ona żyje. Dlatego noc.sh sourcuje je SAM
#  (etap 0) i tryb awarii "zapomniałem source" przestaje istnieć.
#
#  CO ROBI, W TEJ KOLEJNOŚCI
#    1. Sprawdza kartę i PRZERYWA, jeśli jej nie widzi. Najpierw, zanim
#       cokolwiek policzy — 12 godzin przeliczone na CPU to strata nocy,
#       a wykrycie tego zajmuje sekundę.
#    2. Sprawdza spójność łańcucha (diag.py). Też przed treningiem.
#    3. Generuje zbiór, JEŚLI go nie ma albo jest niekompletny.
#    4. Trenuje architekturę 'dpu' — tę wdrażalną na KV260.
#    5. Trenuje 'gru' — punkt odniesienia, ile kosztuje brak rekurencji.
#    6. Wypisuje podsumowanie obu przebiegów.
#
#  Etapy 3-5 są POMIJANE, jeśli już się udały. Można więc uruchomić
#  ponownie po przerwaniu i nie zaczynać od zera.
#
#  Wszystko idzie do out/noc_*.log, żeby rano było co czytać.
# =============================================================================

set -u

N_PROBEK="${1:-200000}"
EPOK="${2:-40}"
BATCH="${3:-256}"

# Rozmiar pomiaru koperty. Domyślne 40 próbek na komórkę siatki 9x7 to
# 2520 obrazów -- kilkadziesiąt sekund. Błędy z 3000 próbek pełnego modelu
# kanału dają w kubełkach widoczności po kilkaset sztuk, czyli dość, żeby
# różnica 15 punktów procentowych nie była szumem.
KOPERTA_N="${5:-40}"
KOPERTA_BLEDY="${6:-3000}"

# ILE CZESCI ZBIORU. Zmierzone 9/10.09: oba modele zapamietuja zbior od
# epoki 13-15, a rozklad bledow jest plaski -- nie ma jednej choroby, jest
# za malo danych na 624 tys. parametrow.
#
# Generowania W LOCIE nie da sie zrobic: idzie 238 probek/s na 11 procesach,
# a karta konsumuje 8000/s. Epoka trwalaby 13 minut zamiast 23 sekund.
# Wiec dane robi sie zawczasu, w kilku czesciach, i skleja przy wczytaniu.
#
# 5 czesci po 200 tys. = 1 mln probek. Generowanie ~70 min, epoka ~115 s.
#
# Bylo tymczasowo 2, bo trening padal na wiekszych zbiorach. Przyczyna
# znaleziona 11.09 i naprawiona: tf.data.from_tensor_slices umieszczalo
# CALY zbior w pamieci KARTY (6 GB), nie w RAM systemu (15 GB). Stad
# 200 tys. dzialalo, a 400 tys. juz nie. Teraz dane sa jawnie na CPU.
#
# W RAM: ~4 GB danych, szczyt ~8 GB w trakcie budowy potoku. Straznik
# w load_dataset przerwie z wyliczona bezpieczna liczba czesci, jesli
# maszyna ma mniej pamieci.
CZESCI="${7:-5}"

# GRU domyslnie WYLACZONE. Noc 9/10.09 dala 97,51% dla obu architektur,
# przy czterokrotnie dluzszym treningu i WEZSZEJ kopercie tonu dla gru.
# Pytanie "czy rekurencja pomaga" jest zamkniete -- nie pomaga. Wlaczyc
# mozna osma pozycja, gdy zmieni sie cos, co moze ten wynik odwrocic.
TRENUJ_GRU="${8:-0}"

# ROTACJA CZESCI. Do 22.09 caly zbior szedl do RAM-u naraz i to RAM
# wyznaczal sufit wielkosci danych: przy 2,5 kopiach w drodze do
# model.fit() maszyna z 24 GB miesci okolo 2,1 mln probek. Prawo skalowania
# (blad ~ n^-0,41) mowi, ze to za malo, zeby zejsc wyraznie ponizej 1%.
#
# Z rotacja czesci wczytuja sie PO KOLEI i w pamieci lezy jedna. Oplaca sie
# to dzieki pomiarowi z out/hdd.log: 289 MB/s, czyli czesc 818 MB wchodzi
# w 2,8 s. Przy dziesieciu czesciach to 28 s na epoke -- procent narzutu.
#
#   auto  wlacz, gdy zbior NIE MIESCI SIE w pamieci (domyslnie)
#   1     wlacz zawsze
#   0     nigdy; zbyt duzy zbior przerywa noc, tak jak dawniej
#
# "auto" jest domyslne, bo to zachowanie bezobslugowe: zamiast przerwac
# noc komunikatem o pamieci, maszyna po prostu liczy inaczej i rano sa
# wyniki. Przerwana noc to noc stracona.
ROTACJA="${9:-auto}"

# ARCHITEKTURA GŁÓWNA. "fcn" od 09.10: próba na 400 tys. próbek i 5 epokach
# przeczytała nagrania 9/9 w całości, dpu na 10 mln — 5/9. Krok fcn
# trwa 66 ms (dpu 31 ms), więc ta sama noc mieści o połowę mniej epok.
ARCH="${10:-dpu}"
case "$ARCH" in
    dpu|fcn) ;;
    *) echo "PRZERWANO: arch '$ARCH' — dozwolone: dpu, fcn"; exit 1 ;;
esac

# Nazwa domyślna zgodna z tym, co generuje train_rtx.py bez --out.
# Dzięki temu istniejący zbiór jest UŻYWANY, a nie generowany od nowa —
# 800 MB i kilka minut do stracenia przy 12-godzinnym oknie na trening.
ZBIOR="${4:-}"
# "-" = domyślny. Pusty argument '' NIE przechodzi przez noc.bat -> cmd ->
# wsl.exe: znika po drodze i przesuwa wszystkie następne o jedno miejsce
# (liczba części lądowała w miejscu liczby epok). Z Windows podaje się więc
# kreskę, a z WSL można dalej pisać ''.
[ "$ZBIOR" = "-" ] && ZBIOR=""

# Nazwa zbioru i katalogow przebiegow WYNIKA Z ROZMIARU. Dzieki temu nowy
# eksperyment nigdy nie wchodzi w katalog starego -- inaczej noc.sh zobaczy
# ukonczone 40 epok w runs/cw2 i pominie trening, mimo ze dane sa inne.
# Przy okazji stary przebieg zostaje do porownania, a to jest caly sens:
# ta sama architektura, 5x wiecej danych.
LACZNIE=$(( N_PROBEK * CZESCI ))
# Sama nazwa katalogu (bez gwiazdki i bez .npz) = części w tym katalogu.
# Tak należy podawać zbiór z noc.bat: wsl.exe ROZWIJA gwiazdkę w listę
# plików (sprawdzone 10.10: "czesci/morse_200000_0*.npz" przyszło jako
# dziesięć argumentów), co przesunęłoby wszystkie dalsze pozycje — liczbę
# części, architekturę. Przy pierwszej nocy plików jeszcze nie ma i błąd
# wyszedłby dopiero przy wznowieniu.
case "$ZBIOR" in
    ""|*"*"*|*.npz) ;;
    *) ZBIOR="${ZBIOR%/}/morse_${N_PROBEK}_*.npz" ;;
esac
if [ -z "$ZBIOR" ]; then
    if [ "$CZESCI" -gt 1 ]; then
        ZBIOR="czesci/morse_${N_PROBEK}_*.npz"
    else
        ZBIOR="morse_dataset.npz"
    fi
fi
# Zbiór spoza czesci/ (np. czesci_rt/ z prawdziwym tłem od 10.10) dostaje
# katalog przebiegu z dopiskiem — inaczej fcn na 2 mln z prawdziwym tłem
# i bez niego weszłyby do tego samego runs/fcn_2000000, a wznowienie wzięłoby
# jeden za drugi.
KAT_ZBIORU="$(dirname "$ZBIOR")"
DOPISEK=""
case "$KAT_ZBIORU" in
    .|czesci) ;;
    *) DOPISEK="_$(basename "$KAT_ZBIORU")" ;;
esac
RUN_DPU="runs/${ARCH}_${LACZNIE}${DOPISEK}"
RUN_GRU="runs/gru_${LACZNIE}${DOPISEK}"
LOGI="out"
mkdir -p "$LOGI"

STEMPEL="$(date +%Y%m%d_%H%M)"

# =============================================================================
#  CZARNA SKRZYNKA
#
#  Po co: "sprawdź nvidia-smi" dopisane do logu jest bezużyteczne, kiedy
#  wracasz o 23:00 — wtedy stan maszyny jest już inny. Dowody trzeba
#  zebrać W MOMENCIE awarii, dopóki skrypt jeszcze działa.
#
#  Wywoływana raz na starcie (stan odniesienia) i za każdym razem, gdy
#  etap się nie uda. Wszystko idzie do osobnego pliku, nie na ekran —
#  ekran ma zostać czytelny.
# =============================================================================
SKRZYNKA="$LOGI/noc_${STEMPEL}_srodowisko.log"

czarna_skrzynka () {
    local POWOD="$1"
    {
        echo
        echo "########################################################"
        echo "# $POWOD     $(date '+%Y-%m-%d %H:%M:%S')"
        echo "########################################################"
        echo
        echo "--- powloka i katalog ---"
        echo "pwd:    $(pwd)"
        echo "user:   $(id -un) (uid $(id -u))"
        echo "bash:   $BASH_VERSION"
        echo "argv:   $0 $*"
        echo
        echo "--- python ---"
        echo "which:  $(command -v python 2>&1)"
        echo "wersja: $(python --version 2>&1)"
        echo "VIRTUAL_ENV: ${VIRTUAL_ENV:-<brak>}"
        echo
        echo "--- LD_LIBRARY_PATH (po jednym na wiersz) ---"
        echo "${LD_LIBRARY_PATH:-<pusty>}" | tr ':' '\n' | sed 's/^/  /'
        echo
        echo "--- XLA_FLAGS ---"
        echo "  ${XLA_FLAGS:-<brak>}"
        echo
        echo "--- nvidia-smi ---"
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi 2>&1
        else
            echo "  nvidia-smi NIE ISTNIEJE w PATH"
            echo "  (w WSL przychodzi z /usr/lib/wsl/lib — jeśli go nie ma,"
            echo "   sterownik po stronie Windows nie jest przekazany)"
        fi
        echo
        echo "--- biblioteki CUDA po jednej ---"
        if [ -x srodowisko/gpu_libs.sh ]; then
            ./srodowisko/gpu_libs.sh 2>&1
        else
            python - <<'PYLIB' 2>&1
import ctypes
for lib in ("libcuda.so.1", "libcudart.so.12", "libcublas.so.12",
            "libcudnn.so.9", "libnvJitLink.so.12"):
    try:
        ctypes.CDLL(lib)
        print(f"  [ OK ] {lib}")
    except OSError as e:
        print(f"  [BRAK] {lib} -> {e}")
PYLIB
        fi
        echo
        echo "--- pamiec ---"
        free -h 2>&1 || true
        echo
        echo "--- miejsce na dysku ---"
        df -h . 2>&1 || true
        echo
        echo "--- limity ---"
        ulimit -a 2>&1 || true
        echo
        echo "--- najwieksze pliki w katalogu ---"
        ls -lS 2>/dev/null | head -8
    } >> "$SKRZYNKA" 2>&1
}

czarna_skrzynka "STAN ODNIESIENIA (start)"
GLOWNY="$LOGI/noc_${STEMPEL}.log"

# Wszystko na ekran I do pliku jednocześnie.
exec > >(tee -a "$GLOWNY") 2>&1

# 13.12: blokada W:\_noc_trwa — strażnik innego projektu wyłączył komputer
# w środku biegu 12.12; urwany poprzedni bieg wypisuje się tu z przyczyną.
source srodowisko/noc_trwa.sh && noc_trwa_start "noc_${STEMPEL}" "$GLOWNY"

echo "============================================================"
echo " NOC TRENINGOWA  $(date '+%Y-%m-%d %H:%M')"
echo "============================================================"
echo " zbiór:  $ZBIOR  ($N_PROBEK próbek)"
echo " epoki:  $EPOK   batch: $BATCH"
echo " log:    $GLOWNY"
echo

# --- 0. ŚRODOWISKO — ZAWSZE przez jedną regułę ---------------------------
#  Do 05.10 był tu skrót: "jeśli python z TensorFlow już działa, nie
#  ruszam". 28.09 przez ten skrót noc wzięła STARY venv spod /mnt/ (minuta
#  na każdy import), bo akurat był aktywny w powłoce — a CW_VENV wskazujące
#  nowy zostało zignorowane, bez śladu w logu.
#
#  Teraz środowisko wybiera ZAWSZE srodowisko/rtx3050_setenv.sh i wypisuje
#  wszystkich kandydatów z ich stanem — z logu widać, które venvy są na
#  maszynie i dlaczego wygrał ten, a nie inny. $CW_SETENV zostaje jako
#  furtka na zupełnie inny skrypt. Stary setenv.sh z korzenia już NIE jest
#  szukany: to doraźna kopia, która mogłaby po cichu wygrać.
echo "--- środowisko ---"
_s="${CW_SETENV:-srodowisko/rtx3050_setenv.sh}"
if [ ! -f "$_s" ]; then
    echo "PRZERWANO: nie ma $_s"
    exit 1
fi
echo "ładuję $_s"
# set +u NA CZAS SOURCOWANIA — ZDARZYŁO SIĘ 10.09: venv_gpu/bin/activate
# odwołuje się do $LD_LIBRARY_PATH, gdy ta jest jeszcze nieustawiona, a przy
# set -u to błąd krytyczny ("LD_LIBRARY_PATH: unbound variable").
set +u
# shellcheck disable=SC1090
source "$_s"
_rc=$?
set -u
if [ "$_rc" -ne 0 ] || ! command -v python >/dev/null 2>&1; then
    # Bez tego sprawdzenia nieudany wybór venv przechodziłby niezauważony,
    # jeśli w powłoce akurat działał jakiś inny Python z TensorFlow.
    echo
    echo "PRZERWANO: nie udało się ustawić środowiska (kod $_rc) — powód wyżej."
    exit 1
fi

echo "python: $(command -v python)  ($(python --version 2>&1))"

# --- PASZPORT: CO SIĘ WYKONUJE I Z CZYM ----------------------------------
#  Do 05.10 log nie mówił, jaki kod uruchomił. 28.09 noc liczyła kodem
#  sprzed tygodnia i nikt tego nie widział — padła na błędzie, którego
#  poprawka od czterech dni leżała na GitHubie.
#
#  Od 08.10 kod i noc są na jednej maszynie, w jednym repozytorium git
#  (pendrak między pracą a domem odpadł), więc wersją jest commit. Spis
#  odcisków z WERSJA.txt był potrzebny, dopóki na HDD nie było gita.
#
#  Niezacommitowane zmiany NIE przerywają nocy — decyzja operatora 08.10:
#  zapomniany commit nie może kosztować nocy. Pełna różnica idzie za to do
#  out/noc_<stempel>_kod.diff, razem z treścią nowych, niedodanych plików
#  kodu, więc wynik da się przypisać do dokładnego kodu: commit + ten plik.
#  out/ i runs/ są pominięte — to wyniki, nie kod.
echo
echo "--- paszport ---"
KOD_DIFF=""
if KOD_COMMIT="$(git rev-parse --short=12 HEAD 2>/dev/null)"; then
    KOD_GALAZ="$(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
    KOD_WERSJA="$KOD_COMMIT ($KOD_GALAZ)"
    _zm="$(git status --porcelain --untracked-files=no -- . ':!out' ':!runs' 2>/dev/null)"
    _nowe="$(git ls-files --others --exclude-standard -- '*.py' '*.sh' '*.bat' \
             ':!out' ':!runs' 2>/dev/null)"
    echo "commit:  $(git log -1 --format='%h %ad %s' --date=format:'%Y-%m-%d %H:%M')"
    echo "gałąź:   $KOD_GALAZ"
    if [ -z "$_zm" ] && [ -z "$_nowe" ]; then
        echo "zmiany:  brak — kod = commit"
    else
        KOD_DIFF="$LOGI/noc_${STEMPEL}_kod.diff"
        {
            git diff HEAD -- . ':!out' ':!runs'
            for _f in $_nowe; do git diff --no-index -- /dev/null "$_f"; done
        } > "$KOD_DIFF" 2>/dev/null
        _n=$(( $(printf '%s' "$_zm" | grep -c .) + $(printf '%s' "$_nowe" | grep -c .) ))
        KOD_WERSJA="$KOD_WERSJA + zmiany w $_n plikach"
        echo "zmiany:  $_n plików poza commitem — różnica w $KOD_DIFF"
        [ -n "$_zm" ]   && printf '%s\n' "$_zm"   | sed 's/^/           /'
        [ -n "$_nowe" ] && printf '%s\n' "$_nowe" | sed 's/^/        ?? /'
    fi
else
    KOD_COMMIT=""
    KOD_WERSJA="NIEZNANA — to nie jest repozytorium git"
    echo "commit:  $KOD_WERSJA"
fi
# Dla train_rtx.py: zapisuje to w state.json i w zbiorze.
export CW_KOD_COMMIT="$KOD_COMMIT" CW_KOD_DIFF="$KOD_DIFF"
echo "venv:    ${CW_VENV_WYBRANY:-?}  (${CW_VENV_POWOD:-?})"
# importlib.metadata czyta numery wersji BEZ importowania pakietów —
# import TensorFlow tylko po to, żeby wypisać jego numer, kosztowałby czas.
echo "pakiety: $(python -c '
import importlib.metadata as m
w = []
for p in ("tensorflow", "keras", "numpy", "scipy", "librosa"):
    try: w.append(p + " " + m.version(p))
    except Exception: w.append(p + " BRAK")
print(", ".join(w))' 2>&1)"

# --- ILE KOSZTUJE SAM START ---------------------------------------------
#  Import TensorFlow to kilka tysięcy drobnych plików. Gdy środowisko leży
#  pod /mnt/ (czyli za drvfs — warstwą tłumaczącą WSL do dysku Windows),
#  każdy z nich idzie przez tę warstwę i sam import potrafi trwać minuty.
#  Objaw jest mylący: jeden rdzeń na 100%, karta bezczynna, wiatraki
#  milczą — wygląda jak trening, który nie umie użyć karty, a to jeszcze
#  nie zaczął się trening.
#
#  22.09 noc stanęła dokładnie na tym i została przerwana Ctrl+C
#  w trakcie 'import wrapt' wewnątrz TensorFlow.
#
#  Ten pomiar NIE kosztuje nocy: zaraz po nim idzie sprawdzenie karty,
#  które i tak importuje TensorFlow. Drugi import jest już z pamięci
#  podręcznej, więc płacimy raz za coś, za co i tak byśmy zapłacili.
#
#  Liczba jest tu mierzona, a nie zakładana, bo to jedyny sposób, żeby
#  wiedzieć, czy przeniesienie venv na natywny system plików WSL coś da.
_venv_gdzie="$(python -c 'import sys; print(sys.prefix)' 2>/dev/null)"
_t0=$(date +%s)
python -c 'import tensorflow' >/dev/null 2>&1
_timp=$(( $(date +%s) - _t0 ))
echo "import tensorflow: ${_timp} s   (venv: ${_venv_gdzie})"
case "$_venv_gdzie" in
  /mnt/*)
    if [ "$_timp" -ge 20 ]; then
      echo
      echo "  UWAGA: środowisko leży za drvfs i start kosztuje ${_timp} s."
      echo "  Przeniesienie go na natywny system plików WSL zwykle skraca"
      echo "  to do kilku sekund. Koszt ponosi się przy KAŻDYM etapie,"
      echo "  bo każdy woła pythona od nowa."
      echo "      export CW_VENV=\$HOME/venv_gpu"
      echo "      ./srodowisko/setup_gpu_env.sh"
      echo "  Potem to samo CW_VENV przed każdym ./noc.sh (albo do .bashrc)."
      echo "  Dane i kod zostają na SSD — przenosi się TYLKO biblioteki."
    fi
    ;;
esac

# Wersja Pythona jest tu sprawdzana ODDZIELNIE, bo to najtańsza możliwa
# diagnoza: TensorFlow ma koła tylko dla cp310-cp313, a WSL domyślnie
# podaje 3.14. Bez tego objawem jest "No module named tensorflow" albo
# pip bez pasującej wersji — komunikaty, które nie wskazują przyczyny.
case "$(python --version 2>&1)" in
    *3.1[0-3]*) : ;;
    *) echo
       echo "PRZERWANO: TensorFlow nie ma koła dla tej wersji Pythona."
       echo "Potrzebny 3.10-3.13 (PyPI ma cp310-cp313)."
       echo "To NIE jest kwestia sterowników NVIDIA — te są niezależne"
       echo "od Pythona. Bramką jest wyłącznie dostępność koła."
       exit 1 ;;
esac

# --- 1. KARTA — sprawdzamy PRZED wszystkim -------------------------------
echo
echo "--- karta ---"
if ! python - <<'PY'
import sys
try:
    import tensorflow as tf
except Exception as e:
    print("BLAD importu tensorflow:", e); sys.exit(1)
g = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPU:", [d.name for d in g] or "BRAK")
sys.exit(0 if g else 2)
PY
then
    echo
    echo "PRZERWANO: karta nie jest widziana, a bez niej ta noc nic nie da."
    echo
    # Dowody zbieramy TERAZ, bo rano tego stanu już nie będzie.
    echo "zbieram dowody do $SKRZYNKA ..."
    czarna_skrzynka "AWARIA ETAPU 1: karta nie widziana"
    python train_rtx.py train --require-gpu \
        > "$LOGI/noc_${STEMPEL}_karta.log" 2>&1 || true
    {
        echo
        echo "--- train_rtx.py --require-gpu (pelny powod) ---"
        cat "$LOGI/noc_${STEMPEL}_karta.log"
    } >> "$SKRZYNKA" 2>&1
    echo
    echo "Najczestsze przyczyny, w kolejnosci:"
    echo "  1. brak katalogow nvidia/*/lib w LD_LIBRARY_PATH"
    echo "     -> source srodowisko/rtx3050_setenv.sh"
    echo "  2. Python poza 3.10-3.13 (TensorFlow nie ma kola)"
    echo "  3. sterownik po stronie Windows -> nvidia-smi"
    echo
    echo "--- ostatnie 25 wierszy z train_rtx.py --require-gpu ---"
    tail -25 "$LOGI/noc_${STEMPEL}_karta.log" || true
    echo
    # Wskazanie pliku MUSI byc ostatnie na ekranie. Inaczej ginie pod
    # surowym Tracebackiem i po ciemku nie wiadomo, gdzie zajrzec.
    echo "PELNY STAN MASZYNY W MOMENCIE AWARII:"
    echo "    $SKRZYNKA"
    exit 1
fi

# --- 2. SPÓJNOŚĆ ŁAŃCUCHA ------------------------------------------------
echo
# --- czy zbiór zmieści się w pamięci naraz ---
#  Rachunek ten sam, co w load_dataset: 820 MB na 200 tys. próbek razy 2,5
#  kopii w drodze do model.fit(). Liczony TUTAJ, a nie dopiero przy
#  treningu, bo przy ośmiu częściach komunikat o pamięci padłby po 42
#  minutach generowania.
ROTACJA_ARG=""
RAM_MB=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo 2>/dev/null)
RAM_POTRZEBA=$(awk -v n="$LACZNIE" 'BEGIN{printf "%d", n/200000*820*2.5}')
MIESCI=1
if [ -n "${RAM_MB:-}" ] && [ "$RAM_MB" -gt 0 ] \
   && [ "$RAM_POTRZEBA" -gt $(( RAM_MB * 8 / 10 )) ]; then
    MIESCI=0
fi

if [ "$ROTACJA" = "1" ] || { [ "$ROTACJA" = "auto" ] && [ "$MIESCI" = "0" ]; }
then
    ROTACJA_ARG="--rotacja"
    echo "ROTACJA CZĘŚCI WŁĄCZONA"
    echo "  zbiór ${LACZNIE} próbek potrzebowałby ~${RAM_POTRZEBA} MB naraz,"
    echo "  wolne jest ${RAM_MB:-?} MB. Części pójdą po kolei — w pamięci"
    echo "  będzie leżeć jedna (~820 MB) plus walidacja."
    echo "  Koszt przy zmierzonych 289 MB/s: ~3 s na część na epokę."
    echo
fi

echo "--- diag.py ---"
if [ -f diag.py ]; then
    if python diag.py > "$LOGI/noc_${STEMPEL}_diag.log" 2>&1; then
        tail -3 "$LOGI/noc_${STEMPEL}_diag.log"
    else
        # KTÓRE kontrole nie przeszły. diag.py wypisuje je na końcu
        # jako listę pod nagłówkiem "Nie przeszły:".
        NIEPRZESZLY="$(awk '/^Nie przeszły:/{f=1;next} /^====/{f=0} f' \
            "$LOGI/noc_${STEMPEL}_diag.log" | sed 's/^  - //')"

        # CZY TO UNIEWAŻNIA TĘ NOC.
        #
        #  Zasada zostaje twarda: trening na niespójnym łańcuchu to noc
        #  stracona, bo daje LICZBĘ, która wygląda wiarygodnie i jest
        #  zła. Ale 24.09 noc przepadła na kontroli zbioru NA RATY,
        #  przy 1,6 mln próbek — które mieszczą się w pamięci, więc
        #  rotacja i tak nie miała być użyta. Zablokowana droga,
        #  którą tej nocy nikt nie pojedzie, nie unieważnia pomiaru.
        #  (Dodatkowo tamta awaria siedziała w samym teście, nie
        #  w kodzie — ale noc nie ma jak tego odróżnić i nie powinna.)
        #
        #  Wyjątek jest WĄSKI i dopasowany PO NAZWIE kontroli. Gdy
        #  nazwa się zmieni, dopasowanie przestanie działać i noc się
        #  zatrzyma — czyli pomyłka w tę stronę, w którą bezpieczniej.
        NIEISTOTNE=0
        if [ -n "$NIEPRZESZLY" ] && [ -z "$ROTACJA_ARG" ]; then
            RESZTA="$(printf '%s\n' "$NIEPRZESZLY" \
                      | grep -av '^zbiór na raty$' || true)"
            [ -z "$RESZTA" ] && NIEISTOTNE=1
        fi

        if [ "$NIEISTOTNE" = "1" ]; then
            echo "UWAGA: diag.py nie przeszedł, ale WYŁĄCZNIE na kontroli"
            echo "       zbioru na raty — a ta noc rotacji nie używa,"
            echo "       bo ${LACZNIE} próbek mieści się w pamięci."
            echo "       IDĘ DALEJ. Ale napraw to przed nocą, która"
            echo "       rotacji BĘDZIE potrzebować — wtedy zatrzyma."
            echo "       Szczegóły: $LOGI/noc_${STEMPEL}_diag.log"
            czarna_skrzynka "OSTRZEŻENIE ETAPU 2: diag.py padł na drodze nieużywanej tej nocy"
        else
            echo "BŁĄD: diag.py nie przeszedł. Szczegóły w"
            echo "      $LOGI/noc_${STEMPEL}_diag.log"
            tail -12 "$LOGI/noc_${STEMPEL}_diag.log"
            czarna_skrzynka "AWARIA ETAPU 2: diag.py nie przeszedł"
            {
                echo
                echo "--- diag.py: linie z bledami ---"
                grep -anE "BLAD|BŁĄD|FAIL|Traceback|Error" \
                    "$LOGI/noc_${STEMPEL}_diag.log" || true
            } >> "$SKRZYNKA" 2>&1
            echo
            echo "PRZERWANO. Trening na niespójnym łańcuchu to zmarnowana noc."
            echo "Środowisko w momencie awarii: $SKRZYNKA"
            exit 1
        fi
    fi
else
    echo "brak diag.py — pomijam (ale lepiej go mieć)"
fi

# --- 3. ZBIÓR ------------------------------------------------------------
echo
echo "--- zbiór ---"
# yf = etykiety na ramke. Czesc bez nich powstala przed 21.09 i musi
# byc wygenerowana od nowa, inaczej architektury w pelni splotowe nie
# maja czego uczyc.
POTRZEBNE="chirp sag hum agc_tau fist_drift gap_jitter yf"
echo "wzorzec: $ZBIOR   (${CZESCI} x ${N_PROBEK} = ${LACZNIE} próbek)"
GENERUJ=1
# Sprawdzamy KAZDA czesc, nie tylko pierwsza: jedna uszkodzona albo
# wygenerowana przed modelem kanalu zatruje caly sklejony zbior, a objawem
# byloby tylko dziwne zachowanie modelu.
if python - "$ZBIOR" "$CZESCI" $POTRZEBNE <<'PY'
import sys
from glob import glob
import numpy as np
wzor, ile_ma_byc, wymagane = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
pliki = sorted(glob(wzor))
if not pliki:
    print(f"{wzor}: brak plikow"); sys.exit(1)
if len(pliki) < ile_ma_byc:
    print(f"{wzor}: jest {len(pliki)} czesci, ma byc {ile_ma_byc}")
    sys.exit(2)
razem = 0
ziarna = []
for p in pliki:
    try:
        d = np.load(p, allow_pickle=False)
    except Exception as e:
        print(f"{p}: nie moge otworzyc: {e}"); sys.exit(1)
    brak = [k for k in wymagane if k not in d.files]
    if brak:
        print(f"{p}: BRAKUJE kolumn modelu kanalu: {' '.join(brak)}")
        print("-> czesc powstala PRZED modelem kanalu, generuje od nowa")
        sys.exit(2)
    m = str(d["meta"])
    razem += len(d["y"])
    if "seed=" in m:
        ziarna.append(m.split("seed=")[1].split(";")[0])
    print(f"  {p}: {len(d['y'])} probek | {m}")
if len(set(ziarna)) < len(ziarna):
    print("BLAD: czesci maja POWTORZONE ziarna -- to te same dane w kilku")
    print("plikach, czyli 'wiecej danych' byloby zludzeniem.")
    sys.exit(2)
print(f"razem {razem} probek w {len(pliki)} czesciach, ziarna rozne")
sys.exit(0)
PY
then
    GENERUJ=0
    echo "zbiór aktualny — nie generuję"
fi

if [ "$GENERUJ" = "1" ]; then
    # Miejsce sprawdzamy PRZED, bo generowanie 800 MB na pelnym dysku
    # konczy sie po kilku minutach i noc jest stracona. Zapas 2 GB:
    # zbior 200 tys. to ~800 MB, plus modele i logi.
    # PAMIEC SPRAWDZAMY PRZED GENEROWANIEM, NIE PO.
    # Straznik w load_dataset odpala sie dopiero przy treningu, czyli po
    # wygenerowaniu zbioru -- przy osmiu czesciach to 42 minuty w plecy,
    # zanim padnie komunikat. Ten sam rachunek, tylko wczesniej.
    # RAM_MB i RAM_POTRZEBA sa juz policzone wyzej, przy decyzji o rotacji.
    if [ -n "${RAM_MB:-}" ] && [ "$RAM_MB" -gt 0 ] && [ -z "$ROTACJA_ARG" ]; then
        echo "pamięć: wolne ${RAM_MB} MB, zbiór potrzebuje ~${RAM_POTRZEBA} MB"
        if [ "$RAM_POTRZEBA" -gt $(( RAM_MB * 8 / 10 )) ]; then
            BEZPIECZNE=$(awk -v m="$RAM_MB" 'BEGIN{printf "%d", m*0.8/2.5/820}')
            echo
            echo "PRZERWANO PRZED GENEROWANIEM: zbiór się nie zmieści."
            echo "  W drodze do model.fit() obrazy istnieją w ~2,5 kopiach."
            echo "  Bezpieczna liczba części przy tej pamięci: ${BEZPIECZNE}"
            echo
            echo "  TO PRZERWANIE JEST WYBOREM: ROTACJA=0 w dziewiątej"
            echo "  pozycji. Przy domyślnym 'auto' noc policzyłaby się"
            echo "  z rotacją części zamiast się zatrzymać."
            echo
            echo "  ALBO PODNIEŚ LIMIT WSL. WSL2 bierze domyślnie POŁOWĘ"
            echo "  pamięci hosta, więc maszyna z 32 GB daje tu ~15 GB."
            echo "  W C:\\Users\\<użytkownik>\\.wslconfig po stronie Windows:"
            echo "      [wsl2]"
            echo "      memory=24GB"
            echo "  potem 'wsl --shutdown'. Szczegóły: srodowisko/README.md"
            czarna_skrzynka "AWARIA ETAPU 3: za mało pamięci na ${CZESCI} części"
            exit 1
        fi
    fi

    WOLNE_MB=$(df -Pm . | awk 'NR==2 {print $4}')
    # 800 MB na kazde 200 tys. probek, plus 2 GB zapasu na modele i logi.
    POTRZEBA_MB=$(( LACZNIE / 200000 * 820 + 2048 ))
    echo "wolne miejsce: ${WOLNE_MB} MB, potrzeba ~${POTRZEBA_MB} MB"
    if [ "${WOLNE_MB:-0}" -lt "$POTRZEBA_MB" ]; then
        echo
        echo "PRZERWANO: za malo miejsca na dysku."
        czarna_skrzynka "AWARIA ETAPU 3: brak miejsca (${WOLNE_MB} MB)"
        echo "Szczegoly: $SKRZYNKA"
        exit 1
    fi
    if [ "$CZESCI" -gt 1 ]; then
        echo "generuję $CZESCI części po $N_PROBEK próbek (~11 min każda, pomiar 16.10: jeden wątek BLAS na proces)..."
        # Części tam, gdzie wskazuje wzorzec zbioru: "kat/nazwa_*.npz" ->
        # --out "kat/nazwa.npz" (train_rtx dopisuje _00, _01...). Do 10.10
        # było na sztywno czesci/morse_N.npz — zbiór w innym katalogu
        # (czesci_rt/) nigdy by nie powstał, a noc uznałaby go za brakujący.
        GEN_ARG="--shards $CZESCI --out ${ZBIOR%_\*.npz}.npz"
    else
        echo "generuję $N_PROBEK próbek..."
        GEN_ARG="--out $ZBIOR"
    fi
    if ! python train_rtx.py generate --n "$N_PROBEK" $GEN_ARG \
            > "$LOGI/noc_${STEMPEL}_gen.log" 2>&1; then
        echo "BŁĄD generowania, szczegóły w $LOGI/noc_${STEMPEL}_gen.log"
        tail -15 "$LOGI/noc_${STEMPEL}_gen.log"
        czarna_skrzynka "AWARIA ETAPU 3: generowanie zbioru"
        echo "Środowisko w momencie awarii: $SKRZYNKA"
        exit 1
    fi
    tail -12 "$LOGI/noc_${STEMPEL}_gen.log"
fi

# =============================================================================
#  KOLEJKA POMIARÓW
#
#  Dlaczego kolejka, a nie dwa treningi: epoka trwa 23 s, więc 40 epok to
#  15 minut. Okno nocne ma 12 godzin. Wąskim gardłem nie jest moc, a to,
#  że przy pracy w przerwach między inną robotą jest JEDEN strzał na dobę.
#  Więc jedna noc musi odpowiedzieć na wszystkie otwarte pytania, a nie
#  na jedno.
#
#  ZASADA: od tego miejsca awaria etapu NIE przerywa skryptu. Etapy 1-3
#  (karta, diag, zbiór) przerywają, bo bez nich nic nie ma sensu. Dalej
#  każdy etap jest niezależny — jeśli 'gru' się wywali, koperta dla 'dpu'
#  ma się i tak policzyć.
# =============================================================================

# Stan etapów do podsumowania. Format: "nazwa|wynik|szczegół".
STAN=()

# Log konkretnego etapu ustawia sam etap przez tę zmienną — RANO.txt ma
# wtedy podać ŚCIEŻKĘ, a nie kazać szukać. Bez tego "zbadaj czemu nie
# działa" oznacza przeglądanie katalogu out/ po ciemku.
ETAP_LOG=""

etap () {
    local NAZWA="$1"; shift
    ETAP_LOG=""
    local T0=$SECONDS
    echo
    echo "============================================================"
    echo " $NAZWA     $(date '+%H:%M')"
    echo "============================================================"

    # Kod wyjścia MUSI być zdjęty od razu po wywołaniu.
    # ZDARZYŁO SIĘ 10.09: było "if "$@"; then ... fi" i dopiero potem
    # "local RC=$?". Instrukcja "if" bez gałęzi else, której warunek jest
    # fałszywy, kończy się statusem 0 — więc każda awaria była raportowana
    # jako "kod 0". Log mówił "NIE UDAŁO SIĘ (kod 0)", co jest sprzeczne
    # samo w sobie i nic nie wnosi.
    "$@"
    local RC=$?
    local MIN=$(( (SECONDS - T0) / 60 ))

    if [ "$RC" -eq 0 ]; then
        echo "  OK, ${MIN} min"
        STAN+=("$NAZWA|OK|${MIN} min")
        return 0
    fi

    # Dowody TERAZ, nie rano. To jest cała różnica między logiem, który
    # mówi "nie wyszło", i logiem, z którego wiadomo dlaczego.
    czarna_skrzynka "AWARIA: $NAZWA (kod $RC, po ${MIN} min)"
    if [ -n "$ETAP_LOG" ] && [ -f "$ETAP_LOG" ]; then
        {
            echo
            echo "--- $ETAP_LOG: ostatnie 40 wierszy ---"
            tail -40 "$ETAP_LOG"
            echo
            echo "--- $ETAP_LOG: wiersze z bledami ---"
            grep -anE "Error|Traceback|BLAD|BŁĄD|OOM|out of memory|Killed" \
                "$ETAP_LOG" | tail -20 || true
        } >> "$SKRZYNKA" 2>&1
        echo "  NIE UDAŁO SIĘ (kod $RC, ${MIN} min) — dowody w:"
        echo "      $ETAP_LOG"
        echo "      $SKRZYNKA"
        STAN+=("$NAZWA|BŁĄD|kod $RC, log: $ETAP_LOG")
    else
        echo "  NIE UDAŁO SIĘ (kod $RC, ${MIN} min) — dowody w $SKRZYNKA"
        STAN+=("$NAZWA|BŁĄD|kod $RC, log: $SKRZYNKA")
    fi
    echo "  lecę dalej — pozostałe etapy są niezależne"
    return 0
}

# --- TRENING -------------------------------------------------------------
trenuj () {
    local ARCH="$1" RUN="$2"

    if [ -f "$RUN/state.json" ] && python - "$RUN/state.json" "$EPOK" <<'PY'
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))
done, want = int(s.get("epoch", 0)), int(sys.argv[2])
print(f"  w {sys.argv[1]}: epoka {done} z {want}")
sys.exit(0 if done >= want else 1)
PY
    then
        echo "  ten przebieg jest już ukończony — pomijam"
        return 0
    fi

    local LOG="$LOGI/noc_${STEMPEL}_${ARCH}.log"
    ETAP_LOG="$LOG"
    # --fresh TYLKO gdy nie ma stanu. Przy wznowieniu po przerwaniu
    # chcemy kontynuować, a nie zaczynać od zera.
    local SWIEZY=""
    [ -f "$RUN/state.json" ] || SWIEZY="--fresh"

    python train_rtx.py train \
        --dataset "$ZBIOR" --run "$RUN" --arch "$ARCH" \
        --epochs "$EPOK" --batch "$BATCH" --mixed --require-gpu \
        $SWIEZY $ROTACJA_ARG \
        > "$LOG" 2>&1
    local RC=$?

    grep -a "val_accuracy" "$LOG" | tail -3
    echo
    grep -aE "Dokładność na walidacji|klasa 0|znaki:|wzięty za ciszę|środkowy znak|okno odczytane|CER:" "$LOG" || true
    return $RC
}

# --- KOPERTA I BŁĘDY -----------------------------------------------------
#  To odpowiada na dwa pytania, których dokładność walidacyjna nie dotyka:
#  w jakim zakresie tempa i tonu model czyta, oraz czy gubienie elementów
#  bierze się z obcinania okna 2,56 s, czy z niezdolności sieci do
#  zliczania. Drugie rozstrzyga się przez widoczność znaku w oknie —
#  patrz opis w tools/koperta.py.
koperta () {
    local ARCH="$1" RUN="$2"
    if [ ! -f "$RUN/best.keras" ]; then
        echo "  brak $RUN/best.keras — nie ma czego mierzyć"
        return 1
    fi
    local WYNIK="$LOGI/koperta_${ARCH}_${STEMPEL}.txt"
    ETAP_LOG="$LOGI/noc_${STEMPEL}_koperta_${ARCH}.log"
    python -m tools.koperta --model "$RUN/best.keras" \
        --n "$KOPERTA_N" --n-bledy "$KOPERTA_BLEDY" --out "$WYNIK" \
        > "$LOGI/noc_${STEMPEL}_koperta_${ARCH}.log" 2>&1
    local RC=$?
    if [ -f "$WYNIK" ]; then
        sed -n '/^KOPERTA/,/kropka = ZERO/p' "$WYNIK"
        echo
        awk '/^WYROK/{b=1} b&&/^[A-ZŁŻŚĆ]{3,}/&&!/^WYROK/{exit} b' "$WYNIK"
    else
        tail -12 "$LOGI/noc_${STEMPEL}_koperta_${ARCH}.log"
    fi
    return $RC
}

# --- ODCZYT PRAWDZIWYCH NAGRAŃ ------------------------------------------
#  To jest jedyny etap, który mówi coś o pracy na antenie. Dokładność
#  walidacyjna dotyczy syntetyku — pierwszy model tego projektu miał
#  98,68% i na paśmie dawał fragmenty, a model z 15.09 ma 98,73% i dopóki
#  nikt nie puści go na nagraniu z radia, ta liczba znaczy tyle samo.
#
#  Nagrań .wav nie ma w repozytorium (106 MB) — leżą w probki/ na tej
#  maszynie, a do pobrania są w wydaniu probki-v1.
nagrania () {
    local ARCH="$1" RUN="$2"
    if [ ! -f "$RUN/best.keras" ]; then
        echo "  brak $RUN/best.keras — nie ma czym odczytywać"
        return 1
    fi
    if ! ls probki/*.wav >/dev/null 2>&1; then
        echo "  brak nagrań w probki/ — pomijam"
        echo "  (pobierz wydanie probki-v1 albo wgraj z BD-R)"
        return 1
    fi
    local WYNIK="$LOGI/nagrania_${ARCH}_${STEMPEL}.txt"
    ETAP_LOG="$LOGI/noc_${STEMPEL}_nagrania_${ARCH}.log"
    python -m tools.nagrania --model "$RUN/best.keras" --out "$WYNIK" \
        > "$ETAP_LOG" 2>&1
    local RC=$?
    if [ -f "$WYNIK" ]; then
        grep -aE "^(mic|radio|  odczyt:|  w całości|  w kolejności|RAZEM)" \
            "$WYNIK" | sed 's/^/  /'
    else
        tail -12 "$ETAP_LOG"
    fi
    return $RC
}

# --- SKRÓTY ------------------------------------------------------------
#  Czy model czyta STACJĘ, czy przypadkową cechę generatora. 14.10 model
#  z walidacją 92% nie widział czystej stacji, bo QRM był generowany bez
#  chirpu (tools/skroty.py, HISTORIA „Noc 14.10"). Walidacja ma ten sam
#  skrót co trening, więc go nie pokaże — stąd osobny etap. Tylko fcn.
skroty () {
    local ARCH="$1" RUN="$2"
    if [ "$ARCH" != "fcn" ]; then
        echo "  tylko dla fcn — pomijam"
        return 0
    fi
    if [ ! -f "$RUN/best.keras" ]; then
        echo "  brak $RUN/best.keras"
        return 1
    fi
    local WYNIK="$LOGI/skroty_${ARCH}_${STEMPEL}.txt"
    ETAP_LOG="$LOGI/noc_${STEMPEL}_skroty_${ARCH}.log"
    python -m tools.skroty --model "$RUN/best.keras" --out "$WYNIK" \
        > "$ETAP_LOG" 2>&1
    local RC=$?
    if [ -f "$WYNIK" ]; then
        sed -n '4,$p' "$WYNIK"
    else
        tail -12 "$ETAP_LOG"
    fi
    return $RC
}

# --- TRAFNOŚĆ: znaki całe / ucięte / środek okna ------------------------
#  val_accuracy liczy też znaki ucięte krawędzią okna, na których trafić się
#  nie da; przy 12-18 WPM to ~40% kroków ze znakiem (HISTORIA „Wolne
#  tempo", 16.10). Ta tabela mówi, jak model czyta to, z czego składa się
#  odczyt nagrań — i ma mniejszy rozrzut niż 26 słów z nagrań. Tylko fcn.
trafnosc () {
    local ARCH="$1" RUN="$2"
    if [ "$ARCH" != "fcn" ]; then
        echo "  tylko dla fcn — pomijam"
        return 0
    fi
    if [ ! -f "$RUN/best.keras" ]; then
        echo "  brak $RUN/best.keras"
        return 1
    fi
    local WYNIK="$LOGI/trafnosc_${ARCH}_${STEMPEL}.txt"
    ETAP_LOG="$LOGI/noc_${STEMPEL}_trafnosc_${ARCH}.log"
    python -m tools.trafnosc "$RUN/best.keras" --out "$WYNIK" \
        > "$ETAP_LOG" 2>&1
    local RC=$?
    if [ -f "$WYNIK" ]; then
        sed -n '3,$p' "$WYNIK"
    else
        tail -12 "$ETAP_LOG"
    fi
    return $RC
}

# --- PRZEPUSTOWOŚĆ ------------------------------------------------------
#  Odpowiada na pytanie, które przez cały projekt było ZAŁOŻENIEM, a nie
#  pomiarem: czy tempo treningu wyznacza karta, czy potok wejściowy.
#  Liczba 8000 próbek/s, na której opierają się rachunki (m.in. odrzucenie
#  generowania w locie), powstała z podzielenia czasu epoki przez liczbę
#  próbek — czyli z pomiaru CAŁOŚCI, bez rozbicia na składniki.
#
#  Etap trwa pół minuty i rozbija to na trzy liczby: sam potok, sam model
#  na karcie, oba naraz. Dopiero wtedy widać, które z nich rządzi.
przepustowosc () {
    ETAP_LOG="$LOGI/noc_${STEMPEL}_przepustowosc.log"
    python -m tools.przepustowosc --batch "$BATCH" > "$ETAP_LOG" 2>&1
    local RC=$?
    grep -aE "próbek/s|WĄSKIM GARDŁEM|W PARZE|UWAGA:|bezczynnie" "$ETAP_LOG" \
        | sed 's/^/  /' || tail -12 "$ETAP_LOG"
    return $RC
}

etap "PRZEPUSTOWOSC"            przepustowosc

etap "TRENING $ARCH -> $RUN_DPU"  trenuj "$ARCH" "$RUN_DPU"
etap "KOPERTA $ARCH"              koperta "$ARCH" "$RUN_DPU"
etap "NAGRANIA $ARCH"             nagrania "$ARCH" "$RUN_DPU"
etap "SKROTY $ARCH"               skroty "$ARCH" "$RUN_DPU"
etap "TRAFNOSC $ARCH"             trafnosc "$ARCH" "$RUN_DPU"

if [ "$TRENUJ_GRU" = "1" ]; then
    etap "TRENING gru -> $RUN_GRU"  trenuj gru "$RUN_GRU"
    etap "KOPERTA gru"              koperta gru "$RUN_GRU"
    etap "NAGRANIA gru"             nagrania gru "$RUN_GRU"
else
    echo
    echo "gru POMINIETE (osma pozycja = 1, zeby wlaczyc)."
    echo "Noc 9/10.09: dpu i gru dały identyczne 97,51%, przy 4x dłuższym"
    echo "treningu i węższej kopercie tonu dla gru. Pytanie zamknięte."
fi

# --- PODSUMOWANIE DLA CZŁOWIEKA -----------------------------------------
#  out/RANO.txt: kilkanaście linii do przeczytania po ciemku, po powrocie
#  od innej roboty. Pełne logi zostają obok, ale nie po to, żeby ich
#  szukać o 23:00.
RANO="$LOGI/RANO.txt"

{
    echo "============================================================"
    echo " NOC $(date '+%Y-%m-%d')  --  co wyszło"
    echo "============================================================"
    echo
    echo "KOD:   $KOD_WERSJA"
    [ -n "$KOD_DIFF" ] && echo "       różnica od commita: $KOD_DIFF"
    echo "VENV:  ${CW_VENV_WYBRANY:-?}"
    echo
    echo "ETAPY"
    for w in "${STAN[@]}"; do
        NAZWA="${w%%|*}"; RESZTA="${w#*|}"
        WYNIK="${RESZTA%%|*}"; SZCZ="${RESZTA#*|}"
        printf "  %-28s %-6s %s\n" "$NAZWA" "$WYNIK" "$SZCZ"
    done
    echo
} > "$RANO"

python - "$RANO" "$RUN_DPU" "$RUN_GRU" "$ARCH" <<'PY' || true
import json
import sys
from pathlib import Path

rano = Path(sys.argv[1])
w = ["WYNIKI TRENINGU", ""]

for run, opis in ((sys.argv[2], f"{sys.argv[4]} (wdrażalny na KV260)"),
                  (sys.argv[3], "gru (odniesienie, NIE wdrażalny)")):
    p = Path(run) / "state.json"
    if not p.exists():
        w.append(f"  {run:12s} {opis:34s} brak wyniku")
        continue
    s = json.load(open(p, encoding="utf-8"))
    h = s.get("history", {})
    va, ac, vl = (h.get("val_accuracy", []), h.get("accuracy", []),
                  h.get("val_loss", []))
    w.append(f"  {run}  {opis}")
    w.append(f"      epok {s.get('epoch', 0)}, "
             f"najlepsza walidacja {s.get('best_val_acc', -1) * 100:.2f}%"
             + (f" (epoka {va.index(max(va)) + 1})" if va else ""))
    # fcn: val_accuracy liczy KROKI, nie odczyt — porównywalny z dpu jest
    # dopiero "środkowy znak" z raportu po treningu (train_rtx.raport_fcn).
    r = s.get("raport_fcn")
    if r:
        w.append(f"      (walidacja wyżej = kroki 40 ms z dobrą klasą)")
        w.append(f"      środkowy znak {r['srodek'] * 100:.2f}%  <- jak dpu;"
                 f"  okno w całości {r['okno'] * 100:.2f}%;"
                 f"  CER {r['cer'] * 100:.2f}%")
    if vl:
        i = vl.index(min(vl)) + 1
        w.append(f"      val_loss: minimum {min(vl):.4f} w epoce {i}, "
                 f"koniec {vl[-1]:.4f}")
        # Ten warunek jest tu, bo to najczęstszy sposób zmarnowania nocy:
        # trening biegnie dalej, a od pewnej epoki tylko zapamiętuje zbiór.
        if len(vl) > i + 5 and vl[-1] > min(vl) * 1.2:
            w.append(f"      ZAPAMIĘTYWANIE: val_loss rośnie od epoki {i}."
                     f" Epoki po {i + 5} nic nie wniosły.")
    if ac and ac[-1] > 0.995:
        w.append("      accuracy treningowa ~100% = model zapamiętał zbiór."
                 " Potrzeba WIĘCEJ DANYCH, nie epok.")

w.append("")
with open(rano, "a", encoding="utf-8") as f:
    f.write("\n".join(w) + "\n")
PY

# Wyroki z koperty — po jednej linii sedem, bez powtarzania całych tabel.
{
    echo "KOPERTA I PRZYCZYNA BŁĘDÓW"
    echo
    for A in "$ARCH" gru; do
        F="$LOGI/koperta_${A}_${STEMPEL}.txt"
        [ "$A" = "gru" ] && [ "$TRENUJ_GRU" != "1" ] && continue
        if [ -f "$F" ]; then
            echo "  --- $A ---"
            grep -aE "^  czyta \(" "$F" | sed 's/^/  /' || true
            awk '/^WYROK/{b=1;next} b&&/^[A-ZŁŻŚĆ]{3,}/{exit} b' "$F"                 | sed '/^[[:space:]]*$/d;s/^/  /'
            echo
        else
            echo "  --- $A --- brak pomiaru"
            echo
        fi
    done
    # Sekcja tylko wtedy, gdy jest o czym mówić — pusty nagłówek
    # "co się nie udało" o 23:00 tylko dezorientuje.
    if printf '%s\n' "${STAN[@]}" | grep -q "|BŁĄD|"; then
        echo "CO SIĘ NIE UDAŁO — I GDZIE TEGO SZUKAĆ"
        echo
        for w in "${STAN[@]}"; do
            case "$w" in
                *"|BŁĄD|"*)
                    echo "  ${w%%|*}"
                    echo "      ${w##*|}"
                    ;;
            esac
        done
        echo
        echo "  Stan maszyny w momencie każdej awarii (nvidia-smi,"
        echo "  LD_LIBRARY_PATH, biblioteki CUDA, pamięć, dysk):"
        echo "      $SKRZYNKA"
        echo
    fi

    # Odczyt z prawdziwego radia idzie PRZED lista logow, bo to jest
    # liczba, po ktora sie tu zaglada. Reszta to droga do niej.
    for A in "$ARCH" gru; do
        F="$LOGI/nagrania_${A}_${STEMPEL}.txt"
        [ -f "$F" ] || continue
        echo "PRAWDZIWE NAGRANIA ($A)"
        echo
        grep -aE "^(mic|radio)" "$F" | sed 's/^/  /'
        echo
        grep -aE "^  (odczyt|nadane|w całości|w kolejności):" "$F" \
            | sed 's/^/  /' | head -24
        echo
        grep -a "^RAZEM" "$F" | sed 's/^/  /'
        echo
    done

    F="$LOGI/trafnosc_${ARCH}_${STEMPEL}.txt"
    if [ -f "$F" ]; then
        echo "TRAFNOŚĆ ($ARCH) — znaki całe / ucięte / środek okna"
        echo
        sed -n '3,$p' "$F"
        echo
    fi

    F="$LOGI/skroty_${ARCH}_${STEMPEL}.txt"
    if [ -f "$F" ]; then
        echo "SKRÓTY ($ARCH) — czy czyta stację, czy cechę generatora"
        echo
        sed -n '4,$p' "$F"
        echo
    fi

    echo "PEŁNE LOGI"
    echo "  $GLOWNY"
    for F in "$LOGI"/noc_${STEMPEL}_*.log "$LOGI"/koperta_*_${STEMPEL}.txt; do
        [ -f "$F" ] && printf "  %-46s %s\n" "$F" "$(du -h "$F" | cut -f1)"
    done
    echo
    echo "Na GitHub:  noc.bat wypycha sam po nocy; po nocy z WSL — git push z Windows"
} >> "$RANO"

echo
echo "============================================================"
cat "$RANO"
echo "============================================================"

# --- HISTORIA TRENINGU: commit -----------------------------------------
#  Po co: wynik ma trafić do historii i rano na GitHub, czyli poza maszynę,
#  która go policzyła. Jeśli dysk stęknie, log.csv i state.json są gdzie
#  indziej.
#
#  PUSH NIE STĄD, tylko z noc.bat po powrocie z WSL. Poświadczenia GitHuba
#  ma Windows (Credential Manager) i ustawia je operator; w WSL ich nie ma
#  i nie będzie — tutaj leżałyby czystym tekstem. Do 08.10 była tu paczka
#  git bundle wożona pendrakiem do maszyny z poświadczeniami; od kiedy
#  wszystko jest na jednej maszynie, nie ma czego wozić.
#
#  CO trafia do commita: TYLKO historia treningu i pomiary (runs/**/log.csv,
#  runs/**/state.json, out/*.log, out/koperta_*.txt, out/RANO.txt).
#  BEZ logu samego treningu (out/noc_<stempel>_dpu.log): pasek postępu
#  Kerasa robi z niego 88 MB przy 10 mln próbek, a GitHub odrzuca pliki
#  > 100 MB. Wyklucza go .gitignore; plik zostaje na dysku W: (09.10).
#  Świadomie NIE "git add -A", i commit idzie z listą ścieżek (tryb --only):
#  skrypt bez nadzoru nie ma prawa wciągnąć do historii zmian w kodzie
#  zostawionych z wieczora — także tych, które operator już dodał do indeksu.
#  Ich ślad i tak jest w out/noc_<stempel>_kod.diff.
# -------------------------------------------------------------------------
echo
echo "--- historia treningu ---"

if [ -z "$KOD_COMMIT" ]; then
    echo "brak repozytorium git albo commita — pomijam"
else
    WYNIKI=( 'runs/**/log.csv' 'runs/**/state.json'
             "$LOGI/noc_*.log" "$LOGI/noc_*_kod.diff" "$LOGI/koperta_*.txt"
             "$LOGI/nagrania_*.txt" "$LOGI/skroty_*.txt"
             "$LOGI/trafnosc_*.txt" "$RANO" )
    # Po jednym wzorcu, i commit z NAZWAMI plików, nie wzorcami: wzorzec,
    # który nic nie łapie (np. brak *_kod.diff, gdy kod = commit, albo brak
    # nagrań), wywraca CAŁE "git add" i cały commit — nic by nie weszło.
    for _w in "${WYNIKI[@]}"; do git add -- "$_w" 2>/dev/null; done
    mapfile -t DO_COMMITU < <(git diff --cached --name-only -- "${WYNIKI[@]}")

    if [ "${#DO_COMMITU[@]}" -eq 0 ]; then
        echo "nic nowego w historii treningu — nie commituję"
    # core.hooksPath wyłączony: hook, który w nocy zapyta o cokolwiek,
    # zatrzymałby skrypt.
    elif git -c core.hooksPath=/dev/null commit -q \
             -m "trening $STEMPEL: historia przebiegów i pomiary" \
             -- "${DO_COMMITU[@]}"; then
        echo "commit: $(git log -1 --format='%h %s')"
    else
        echo "commit NIE przeszedł — patrz wyżej"
    fi
fi

echo
echo "Koniec: $(date '+%Y-%m-%d %H:%M')"
echo "Do przeczytania: $RANO"
