#!/bin/bash
# Blokada „noc trwa" — wspólna dla wszystkich projektów na tej maszynie.
#
# Dlaczego (13.12): bieg zboczy 5r75 urwał się 12.12 o 01:19 w teście słów,
# bez błędu w logu. Dziennik Windows: o 01:09 shutdown.exe z komentarzem
# „Trening zakonczony" — strażnik innego projektu (W:\_archiwum_claude\
# pomiary\loguj_zapis_dysku.ps1) pilnował SWOJEGO procesu w WSL i wyłączył
# komputer, gdy ten skończył, razem z naszym biegiem.
#
# Umowa: póki bieg trwa, leży W:\_noc_trwa\<nazwa>.txt (start, pid, log).
# Kto chce wyłączyć komputer, sprawdza katalog (pid żyje = czekaj).
# Plik, którego pid nie żyje, to bieg urwany — następny start to wypisuje
# razem z zamknięciami z dziennika Windows od jego startu.
#
#   source srodowisko/noc_trwa.sh; noc_trwa_start <nazwa> <log>
# (po przekierowaniu wyjścia do logu, żeby komunikaty tam trafiły)

NOC_TRWA_DIR=${NOC_TRWA_DIR:-/mnt/w/_noc_trwa}

_noc_trwa_zamkniecia() {   # zamknięcia/restarty Windows od chwili $1
    # 1074: Properties 0 = proces, 4 = typ, 5 = komentarz (tam strażnik pisze, czemu)
    local ps="[Console]::OutputEncoding=[Text.Encoding]::UTF8
Get-WinEvent -FilterHashtable @{LogName='System'; Id=1074,6008,41; StartTime=[datetime]'$1'} -ErrorAction SilentlyContinue |
 Sort-Object TimeCreated | ForEach-Object {
  \$t = '    ' + \$_.TimeCreated.ToString('yyyy-MM-dd HH:mm') + '  '
  if (\$_.Id -eq 1074) { \$p = \$_.Properties; \$t + (Split-Path (\$p[0].Value -replace ' \(.*','') -Leaf) + ': ' + \$p[4].Value + \$(if (\$p[5].Value) { ' - ' + \$p[5].Value }) }
  else { \$t + 'zdarzenie ' + \$_.Id + ' (zamknięcie nieoczekiwane / utrata zasilania)' } }"
    command -v powershell.exe >/dev/null 2>&1 || { echo "    (brak powershell.exe w WSL — dziennik Windows niedostępny)"; return; }
    timeout 60 powershell.exe -NoProfile -Command "$ps" 2>/dev/null | tr -d '\r' \
      || echo "    (nie udało się odczytać dziennika Windows)"
}

noc_trwa_start() {
    local nazwa=$1 log=$2 f pid st plog
    mkdir -p "$NOC_TRWA_DIR" 2>/dev/null || { echo "UWAGA: nie mogę założyć $NOC_TRWA_DIR — bieg bez blokady"; return 0; }
    for f in "$NOC_TRWA_DIR"/*.txt; do
        [ -f "$f" ] || continue
        pid=$(sed -n 's/^pid=//p' "$f" | tr -d '\r')
        if [ -n "$pid" ] && ps -p "$pid" >/dev/null 2>&1; then  # ps, nie kill -0: inny użytkownik dostaje EPERM
            echo "UWAGA: równolegle trwa $(basename "$f" .txt) (pid $pid) — dwa biegi dzielą kartę i dysk"
            continue
        fi
        echo "UWAGA: poprzedni bieg $(basename "$f" .txt) NIE skończył się (blokada została):"
        sed 's/^/    /' "$f" | tr -d '\r'
        plog=$(sed -n 's/^log=//p' "$f" | tr -d '\r')
        if [ -f "$plog" ]; then echo "  ostatnie wiersze jego logu:"; tail -n 3 "$plog" | sed 's/^/    /'; fi
        st=$(sed -n 's/^start=//p' "$f" | tr -d '\r')
        echo "  zamknięcia Windows od jego startu (1074 = ktoś wyłączył, 6008/41 = nagle):"
        _noc_trwa_zamkniecia "$st"
        rm -f "$f"
    done
    NOC_TRWA_PLIK="$NOC_TRWA_DIR/$nazwa.txt"
    printf 'start=%s\npid=%s\nlog=%s\nprojekt=%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$$" \
        "$(readlink -f "$log" 2>/dev/null || echo "$log")" "$(pwd)" > "$NOC_TRWA_PLIK"
    trap 'rm -f "$NOC_TRWA_PLIK"' EXIT
    trap 'echo; echo "PRZERWANE sygnałem TERM $(date)"; exit 143' TERM
    trap 'echo; echo "PRZERWANE sygnałem HUP $(date)"; exit 129' HUP
    trap 'echo; echo "PRZERWANE sygnałem INT (Ctrl+C) $(date)"; exit 130' INT
}
