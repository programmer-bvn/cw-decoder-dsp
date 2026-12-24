"""SŁOWNIK — spacje rozstrzygane słownikiem krótkofalarskim (24.10).

Ręka (HISTORIA „Przerwy dopasowane do nadawcy"): przerwa międzyliterowa
operatora mediana 3,4 u (P10-P90 2,6-4,3), międzywyrazowa 6,9 u (5,4-8,8) —
rozkłady zachodzą na siebie, przerwy ~5 u z samego czasu nie rozstrzygnie
się. Odczyt: „CQCQCQDESQ2BVN", „MYNAME", „TKSF ER", „SP2 MSA".

Decyzja operatora (24.10): słowa znalezione w słowniku (albo pasujące do
wzoru znaku wywoławczego, raportu RST) ZIELONE, spacje wokół nich poprawione;
LITER NIE POPRAWIAMY — inaczej nie będzie widać, czy dekoder pracuje.

Spację wolno przestawić tylko tam, gdzie przerwa była niejednoznaczna:
rozdzielić — przerwa >= ROZDZIEL_U, skleić — przerwa <= SKLEJ_U.
Podział: programowanie dynamiczne po literach; słowo znane zyskuje tyle,
ile ma liter (>= 2), każda przestawiona spacja kosztuje KARA_ZMIANY.
"""

from __future__ import annotations

import re
from pathlib import Path

# Zmierzone 24.10 (114 nagrań p_zb5, całe słowa): rozdziel >= 3,0 / sklej <= 6,0 —
# ręka 25 -> 38/45, pasmo + mikrofon 45 -> 51/62, kluczownik 362 -> 363/369,
# zaszumione 470 + 434 i QRM 141 bez zmian; sklej <= 7: kluczownik 359 (-4).
# 17.11 (zgłoszenie SQ2MMX, LA8IG: odstęp słów 2,4–3,5 u jak liter —
# „=GM=TNXFER”, „MYNAMEISKNUT”): rozdziel 3,0 -> 2,2. Całe słowa po bramce
# taktu (106 nagrań, zbocza_5 numpy): 1375 -> 1384 z 1675 (kluczownik 327 -> 330,
# zaszumione_real 396 -> 402), nigdzie strat; 2,5: 1383, 2,0: 1384 — ale przy
# 2,0 czas przestaje cokolwiek wnosić (przerwa liter w Viterbim ma min. 2,0 u).
# 25.11 (zgłoszenie SQ2MMX, OY1CT — kluczownik bez odstępów słów, przerwy
# 2,0–4,5 u jednym rozkładem): w „CQCQCQDE” Q|D = 2,1 u, poniżej progu — zostawało
# sklejone. 2,2 -> 2,0: „CQ CQ CQ DE OY1CT”; całe słowa 1384 przy obu progach,
# w każdej grupie bez zmian. Spacje między znanymi słowami rozstrzyga odtąd
# sam słownik, czas tylko przy ich sklejaniu.
ROZDZIEL_U = 2.0
SKLEJ_U = 6.0
KARA_ZMIANY = 0.3
# Ciąg pasujący TYLKO do wzoru znaku wywoławczego (nie ze słownika) zyskuje
# o tyle mniej (18.11, zgłoszenie SQ2MMX): UE36DX nadawał „GA 5NN BK” z przerwami
# 2,4–4,2 u, a „GA5NNBK” pasuje do wzoru znaku i remisował z GA + 5NN + BK
# (7 = 7, a każde rozdzielenie kosztuje KARA_ZMIANY) — 7 razy w 8 min zostawało
# sklejone. Kara 1,0: 7/7 rozdzielone („GD 5NN TU 73” też); całe słowa na 106
# nagraniach bez zmian przy 1,0 / 1,5 / 2,0 w każdej grupie.
KARA_WZORU = 1.0
# Wzór znaku z sufiksem 4 liter — dodatkowa kara (20.11, zgłoszenie SQ2MMX):
# RW9FM nadawał „DE RW9FM GM RST IS 599 BK” z przerwami słów 3–4 u jak liter,
# słownik rozdzielał wszystko poza „RW9FMGM” — znak + słowo to zawsze tyle
# samo liter co cały wzór, więc podział przegrywa o KARA_ZMIANY niezależnie od
# KARA_WZORU. Znaki z 4-literowym sufiksem bywają (okolicznościowe), ale rzadziej
# niż znak sklejony z GM/ES/DE. Kara 0,5: „RW9FM GM RST IS 599 BK”, „RW9FM ES”,
# „DE SP2ABCD” zostaje; całe słowa (106 nagrań) 1384 przy 0 / 0,5 / 1,0.
# Sufiksu 3 liter („3X4UUP”) tak nie ruszać: RA6FYL -> „RA6F YL” przy przerwach
# liter ~3 u — znak kończący się słowem jest nie do rozstrzygnięcia z liter.
KARA_SUFIKSU4 = 0.5
SUFIKS4 = re.compile(r"[0-9][A-Z]{4}(?:/|$)")
# Echo znaku (26.11, sześć zgłoszeń SQ2MMX): ten sam znak raz równo, raz
# z przerwami liter jak słów. HB9TWU w każdym CQ: „HB9TWU” w całości, potem
# „H B 9 T WU” (przerwy 6,0–7,0 u, litery w słowie 3–5 u); SM5OMP literował
# „S Q2 M MX DE S M 5 O MP” (S|Q 7,1 u, S|M 8,0 u). Z samego czasu tego się nie
# rozstrzygnie, ale znak, który słownik niedawno ułożył w całe słowo (albo znak
# operatora z ustawień), wolno skleić przy przerwie do SKLEJ_ECHO_U. Kara wzoru
# ZOSTAJE: echo bez niej (pierwsza próba) robiło z „EW2AR” „EW2A R”, bo fragment
# „EW2A” też trafiał do echa. Echo z surowych spacji (druga próba) było puste —
# pierwsze „HB9TWU” przyszło sklejone z DE. Całe słowa (106 nagrań): 1384 przy
# 6,0 / 7,5 / 9,0 u i min. 4 / 5 liter, w każdej grupie bez zmian; zmienia się
# 9 nagrań, wszystkie na lepsze (SQ2BVN, SP2KKB x9). Na zgłoszeniach 19–26.11:
# „HB9TWU HB9TWU HB9TWU” (3 CQ), „RY3C RY3C”, nic gorzej.
SKLEJ_ECHO_U = 9.0
ECHO_MIN = 4                # krótsze ciągi pasujące do wzoru to częściej śmieci
ECHO_PAMIEC = 30            # ostatnich znaków pamiętanych w oknie
NAJDLUZSZE = 14
DLUGIE = 4                  # znane słowo „długie”: może samo uzasadnić rozdzielenie
# K, R — same w sobie słowem (koniec nadania, potwierdzenie): „PSEK” -> „PSE K”
POJEDYNCZE = {"K", "R"}
ZYSK_POJEDYNCZEJ = 0.5

# Q-kody, skróty i słowa łączności CW — z praktyki krótkofalarskiej, NIE
# z tekstów nagrań testowych (inaczej miara całych słów byłaby oszukana).
# EL, OB, OT, GG, AA, AB wróciły ze SLANG (decyzja operatora) — bywają zielone
# w śmieciach przed pierwszą stacją („EL”, 24.10); w pomiarze bez zmian.
OGOLNY = """
QRA QRB QRG QRH QRI QRK QRL QRM QRN QRO QRP QRQ QRS QRT QRU QRV QRX QRZ
QSA QSB QSD QSK QSL QSM QSO QSP QST QSV QSX QSY QTC QTH QTR QRR
CQ DE PSE KN SK BK AR AS BT TU TNX TKS THX TX RX TRX RIG ANT PWR WX
OM YL XYL OP NAME QTH RST UR MY HR HW HPE CPY CPI AGN RPT SRI NIL DR
GM GA GE GN GD GB GL GUD FB UFB VY NW SO ES ND FER FOR THE AND IS AT TO
IN ON OF ALL ABT BCNU CUL CUAGN CU 73 88 55 DX DXCC IOTA SOTA POTA
WKD WKG WRK BURO VIA DIRECT LOTW EQSL MGR QSLL QSLS
NR AGE YRS ELE DIPOLE VERTICAL YAGI BEAM LW GP LOOP WIRE
WATTS WATT KW HI HIHI OK SURE TEST CONTEST CW SSB FT8 RTTY
SUNNY CLOUDY RAIN RAINY SNOW WINDY FOG FOGGY COLD WARM HOT TEMP
NICE GOOD FINE BAD VERY MANY THANKS CALL REPORT SIGS SIG STRONG WEAK
BAND BANDS CONDX CONDITIONS LOCAL SKED MIN HOURS NOW HERE THERE
MSG
"""
# Slang krótkofalarski — tabela z Wikipedii („Slang krótkofalarski”), wkleił
# operator 24.10; same skróty (pierwsza kolumna, warianty rozdzielone).
SLANG = """
AA AB ABT AC ADR AER AF AGN AHD ALNG AM AMP ANI ANS ANT AS AT AUD AUSSIE AVC
AWH AWS BA BCI BCL BCUS BECUS BD BEAM BEST BF BFRE B4 BFO BK BLV BOX BT BTR
BTU BTWN BU BUG BUK BURO BUREAU BY CALL CB CC CFM CL CLD CLG CMG CN CNT CO
CONGRATS CP CPY CPI CQ CRD CTS CUAGN CUA CUD CUDNT CUL CUM CW DWN DBL DC DCN
DE DNT DR DUNNO DX EL ELS EM ENAF EU EX FAN FB FD FR FOR FEW FM FONE FRD FREQ
FQ FRM FROM FWD FYI GA GANG GB GD GE GEN GESS GG GNG GL GLD GM GMT GN GND GUD
GV GVG HAM HF HLO HP HPI HQ HR HRD HT HUM HV HVE HVI HVNT HW HWS HWSAT IF IM
IN INFO INPT IRPT IS KC KHZ KN KNW KW KY LAT LDSKPR LS LF LFT LIC LIS LKG LOG
LONG LOTSA LP LR LSN LSTN LT LTR LW MA MAG MC MF MFD MHZ MIKE MILL MILS MIN
MISD MNI MNL MO MOD MSG MST MTR MY MI NG NIL NITE NM NN NR NVR NW OB OC ODX
OFT OK OM ONLI OP OPS OSC OT OUTPUT PA PART PDC PER PIRATE PM POB PR PSE PSED
PT PWR RCD RCTF RX RCVR RDI RIG RITE RMKS ROK RST RPRT RPT SA SEC SET SIG SIGS
SIGN SK SN SOS SPK SRI SSB STDI STN SUM SURE SVC SW SWL SWR TB TEST TFC THRU
TILL TIL TIME TK TKS TNX THX TKU TMW TMR TONE TONITE 2NITE TOO TR TRUB TRX TU
TVI TX TXT UR UHF UL UNLIS UNSTDI UP UT VALVE VFO VIA VY WAT WATSA WEAK WEN WK
WRK WKD WKG WT WW WX XCUSE XCUS XTAL XTL XYL YDAY YET YL YR YSTN 55 73 88 99
"""
# Kody Q (lista z opisami, wkleił operator 24.10) — same kody.
QKODY = """
QAZ QHL QHM QLH QLM QMH QML QQQ QRA QRAR QRB QRD QRE QRF QRG QRH QRI QRJ QRK
QRL QRM QRN QRO QRP QRQ QRR QRRR QRS QRSS QRT QRU QRV QRW QRX QRY QRZ QSA QSB
QSD QSI QSK QSL QSLL QSLN QSM QSN QSO QSP QSQ QSR QSS QST QSU QSUF QSV QSW QSX
QSY QSZ QTA QTB QTC QTG QTH QTN QTR QTS QTT QTU QTV QTX
"""
# Zwroty z typowej rozmowy na CW (16.12, zgłoszenia SQ2MMX: „SOLIDCPYAN”,
# „PERFECTCPYANDRE” u TF3DC — SOLID / PERFECT nie było). Spisane z przebiegu
# QSO (raport, odbiór, sprzęt, pogoda, życzenia), nie z nagrań; tylko 4+ litery
# — trzyliterowe (SEE, YOU, DAY, NET) łatwo rozcinają znaki wywoławcze.
ZWROTY = """
SOLID PERFECT COPY COPIED RCVD RECEIVED SIGNAL SIGNALS NOISE FADING PLEASE
AGAIN THANK YOUR MEET HOPE SOON REGARDS WISHES MERRY XMAS CHRISTMAS HAPPY
YEAR WEATHER ANTENNA RADIO POWER GRID UPLOAD CLEAR WITH INVERTED MOBILE
PORTABLE HOME CITY TOWN NEAR GREAT LOUD WIND RETIRED LICENSED SINCE YEARS
FAMILY WORK HOBBY PADDLE STRAIGHT KEYER LOVE ENJOY LUCK TOMORROW TODAY
TONIGHT MORNING EVENING NIGHT
"""
OSOBISTY = Path(__file__).with_name("slownik_osobisty.txt")

# Trzy cyfry: stacje okolicznościowe (LZ911TD czytany czysto 24.12, a nie uznany za
# znak; HF100PZK). Bez 599 — „UR599TU” to sklejony raport, nie stacja.
ZNAK = re.compile(r"^(?:(?:[A-Z]{1,2}|[0-9][A-Z]|[A-Z][0-9])[0-9]{1,2}|[A-Z]{1,2}(?!599)[1-9][0-9]{2})[A-Z]{1,4}"
                  r"(?:/(?:P|M|MM|AM|QRP|[0-9]))?$")
RST = re.compile(r"^(?:[1-5][1-9][1-9N]|5NN)$")
LITERA = re.compile(r"[A-Z0-9/]")


def _slowa() -> set[str]:
    s = set(OGOLNY.split()) | set(SLANG.split()) | set(QKODY.split()) | set(ZWROTY.split())
    if OSOBISTY.exists():
        for w in OSOBISTY.read_text(encoding="utf-8").splitlines():
            w = w.split("#", 1)[0].strip().upper()
            s.update(w.split())
    return s


SLOWA = _slowa()


# Dwuliterowe tylko najczęstsze: ze slangiem świeciły kawałki złych słów —
# „T MA YNAMIS”, „MO O M” (okno na radiu 24.10). Rzadkie dwuliterowe
# (MA, MO, EL, OB, ...) słownik pomija: ani zielone, ani nie przestawiają spacji.
DWULITEROWE = set("""
CQ DE UR OM GM GA GE GN ES HR FB TU GL VY WX TX RX OK OP IS MY NR HW DX YL
SK KN BK CU DR GD 73 88 55 99 IN AT TO SO NW AB AS AR
""".split())
QSET = set(QKODY.split())
# Kod Q wolno skleić przy dłuższej przerwie: „QS B”, „QR Z”, „QS L” (okno 24.10)
SKLEJ_Q_U = 9.0
# Szum w przerwach jako E/T przyklejone do znanych słów (08.12, zgłoszenia
# SQ2MMX z 0.9.9): „73TUEE”, „TCQCQDXDE”, „DL8LAST”, „UA9ATAT” — rozdzielać
# wolno było tylko między dwoma znanymi, a E/T znane nie są, więc całe słowo
# zostawało sklejone. Teraz pojedyncze E/T wolno oddzielić od znanego słowa
# (2+ litery), ale do nieznanych liter przylegają tylko tam, gdzie odczyt miał
# spację — bez tego „TAMPERE” -> „T AMP E R E”, „ANTENNA”, „STOJAN” rozbite.
# AT, IN, IT tak nie odcinają: „MW0BFY ATT” (CR3DX) robiło zielone „AT T”.
# Okna 20 s, zboczy_5 + bramka: zgłoszenia SQ2MMX (50 nagrań) 3020 -> 3088 znanych
# słów, 27 lepiej, 0 gorzej; zbiór testowy 1384 / 1289 bez zmian. Wersja bez
# warunku spacji: 3165, ale z rozbitymi słowami; z warunkiem przerwy >= 3,5 u:
# 3056 — przerwa przed szumem bywa krótka („TU E E” po 3 u).
# Zostaje: „TOM” -> „T OM” (imię z samego E/T + znanego — z liter nie do odróżnienia).
SZUM = {"E", "T"}
LITERY_SZUMU = set("ETIANM")
NIEZN, KROTKIE, DLUGIE_Z, SZUM_Z, POJ, JAK_SZUM = range(6)
_STANOW = 6
_JAK = {NIEZN: 0, KROTKIE: 1, DLUGIE_Z: 2, SZUM_Z: 0, POJ: 1, JAK_SZUM: 1}


# Imię operatora z Ustawień okna Qt (16.12, zgłoszenia SQ2MMX 14–15.12): imion
# nie ma w słowniku, a korespondent pisze je w każdym QSO, często z przerwami
# słów jak liter — „GLDRJACEKES”, „GADROMJACEK” (przerwy 150–215 ms przy
# u 53 ms; żadna jednostka tego nie rozdzieli, sprawdzone u = 40–56 ms).
# Odbiór na żywo, 4 nagrania SQ2MMX, okno po słowniku: sklejeń 6 -> 3,
# znanych słów 203 -> 216 z „JACEK” w słowniku.
WLASNE: set[str] = set()


def znane(w: str) -> bool:
    if len(w) == 1:
        return w in POJEDYNCZE
    if w in WLASNE:
        return True
    if len(w) == 2:
        return w in DWULITEROWE
    return w in SLOWA or bool(ZNAK.match(w)) or bool(RST.match(w))


def podziel(litery: list[str], spacja: list[bool], przerwa_u: list[float],
            rozdziel_u: float = ROZDZIEL_U, sklej_u: float = SKLEJ_U,
            sklej_q_u: float | None = None, echo: frozenset = frozenset(),
            sklej_echo_u: float = SKLEJ_ECHO_U) -> list[tuple[str, bool]]:
    """litery[i]; spacja[k], przerwa_u[k] — granica PRZED literą k (k >= 1;
    [0] nieużywane), przerwa w jednostkach (nan = nieznana: nie ruszamy).
    -> [(słowo, czy znane)] po kolei; słowa nieznane to ciągi liter między
    spacjami tak jak w odczycie (poza granicami wymuszonymi przez znane).
    echo — znaki wywoławcze, które wolno skleić przy przerwie do sklej_echo_u."""
    n = len(litery)
    if not n:
        return []
    if sklej_q_u is None:
        sklej_q_u = SKLEJ_Q_U

    def granica(k: int, chce_spacji: bool) -> float | None:
        """Koszt ustawienia granicy k; None = niedozwolone."""
        if chce_spacji == spacja[k]:
            return 0.0
        g = przerwa_u[k]
        if g != g:                                   # nan
            return None
        if chce_spacji and g >= rozdziel_u:
            return KARA_ZMIANY
        if not chce_spacji and g <= sklej_u:
            return KARA_ZMIANY
        return None

    NEG = float("-inf")
    # f[i][z]: najlepszy wynik dla liter [0, i); z — ostatni kawałek: NIEZN nieznany,
    # KROTKIE znane słowo krótkie (< DLUGIE liter), DLUGIE_Z znane długie,
    # SZUM_Z pojedyncze E/T, POJ znana pojedyncza (K, R), JAK_SZUM AT/IN/IT.
    f = [[NEG] * _STANOW for _ in range(n + 1)]
    skad: list[list[tuple | None]] = [[None] * _STANOW for _ in range(n + 1)]
    f[0][NIEZN] = 0.0

    def rozdzielenie_wolno(zp: int, zc: int) -> bool:
        if {zp, zc} in ({SZUM_Z, KROTKIE}, {SZUM_Z, DLUGIE_Z}):
            return True
        # „MAR IUS” -> „M AR IUS” (AR w słowniku, 24.10): rozdzielić ciąg z odczytu
        # wolno tylko między dwoma znanymi albo obok długiego znanego (znak wywoławczy)
        zp, zc = _JAK[zp], _JAK[zc]
        return (zp > 0 and zc > 0) or zp == 2 or zc == 2

    def przed(i: int, zp: int, zc: int) -> float | None:
        """Koszt granicy przed kawałkiem zaczynającym się w i (poprzedni zp, ten zc)."""
        if i == 0:
            return 0.0
        if SZUM_Z in (zp, zc) and zp != zc and not spacja[i] and {zp, zc} & {NIEZN, POJ, JAK_SZUM}:
            return None                               # E/T z szumu przyklejone do nieznanych liter
        if zp in (NIEZN, SZUM_Z) and zc in (NIEZN, SZUM_Z):
            return 0.0                                # jak w odczycie
        k = granica(i, True)
        # obok „=”, „?”, „+” granica naturalna („OM=” -> „OM =”, okno 24.10)
        interp = not LITERA.match(litery[i]) or not LITERA.match(litery[i - 1])
        if k is None or (k > 0 and not interp and not rozdzielenie_wolno(zp, zc)):
            return None
        return k

    for i in range(n):
        for zp in range(_STANOW):
            if f[i][zp] == NEG:
                continue
            # 1) pojedyncza litera, nieznana (E/T także jako możliwy szum)
            for zs in ((NIEZN, SZUM_Z) if litery[i] in SZUM else (NIEZN,)):
                k = przed(i, zp, zs)
                if k is not None and f[i][zp] - k > f[i + 1][zs]:
                    f[i + 1][zs] = f[i][zp] - k
                    skad[i + 1][zs] = (i, zp, False)
            # 2) słowo znane litery[i:j]: w środku bez spacji
            if not LITERA.match(litery[i]):
                continue
            wew = 0.0
            gmax = 0.0                        # najdłuższa przerwa sklejona ponad sklej_u
            dalej = max(sklej_q_u if litery[i] == "Q" else 0.0, sklej_echo_u if echo else 0.0)
            for j in range(i + 1, min(n, i + NAJDLUZSZE) + 1):
                if not LITERA.match(litery[j - 1]):
                    break
                if j - 1 > i:
                    k = granica(j - 1, False)
                    if k is None:
                        g = przerwa_u[j - 1]
                        if not (spacja[j - 1] and g == g and g <= dalej):
                            break
                        k, gmax = KARA_ZMIANY, max(gmax, g)
                    wew += k
                w = "".join(litery[i:j])
                je = w in echo
                if not (znane(w) or je):
                    continue
                if gmax > 0 and not ((je and gmax <= sklej_echo_u)
                                     or (w in QSET and litery[i] == "Q" and gmax <= sklej_q_u)):
                    continue
                zc = (DLUGIE_Z if len(w) >= DLUGIE else POJ if len(w) == 1
                      else JAK_SZUM if set(w) <= LITERY_SZUMU else KROTKIE)
                k = przed(i, zp, zc)
                if k is None:
                    continue
                zysk = len(w) if len(w) >= 2 else ZYSK_POJEDYNCZEJ
                if w not in SLOWA and ZNAK.match(w) and not RST.match(w):
                    zysk -= KARA_WZORU
                    if SUFIKS4.search(w):
                        zysk -= KARA_SUFIKSU4
                wyn = f[i][zp] + zysk - wew - k
                if wyn > f[j][zc]:
                    f[j][zc] = wyn
                    skad[j][zc] = (i, zp, True)
    # odtworzenie
    z = max(range(_STANOW), key=lambda q: f[n][q])
    j, kaw = n, []
    while j > 0:
        i, zp, zn = skad[j][z]
        kaw.append((i, j, zn))
        j, z = i, zp
    kaw.reverse()
    # kawałki -> słowa: znane osobno; nieznane litery sklejane wg spacji z odczytu
    wynik: list[tuple[str, bool]] = []
    for i, j, zn in kaw:
        w = "".join(litery[i:j])
        if zn:
            wynik.append((w, True))
        elif wynik and not wynik[-1][1] and not spacja[i]:
            wynik[-1] = (wynik[-1][0] + w, False)
        else:
            wynik.append((w, False))
    return wynik


def z_znakow(znaki: list[tuple[str, float, float]], u: float) -> tuple[list[str], list[bool], list[float]]:
    """[(znak, od, do)] z odczytu (spacje jako osobne wpisy) -> wejście podziel()."""
    litery, spacja, przerwa = [], [], []
    byla_spacja, ost_do = False, None
    for z, a0, b0 in znaki:
        if z == " ":
            byla_spacja = True
            continue
        litery.append(z)
        spacja.append(byla_spacja)
        przerwa.append((a0 - ost_do) / u if ost_do is not None and u > 0 else float("nan"))
        byla_spacja, ost_do = False, b0
    return litery, spacja, przerwa


def jest_znakiem(w: str) -> bool:
    return len(w) >= ECHO_MIN and w not in SLOWA and bool(ZNAK.match(w)) and not RST.match(w)


def koloruj(znaki: list[tuple[str, float, float]], u: float,
            echo: dict | None = None, stale: frozenset = frozenset()) -> list[tuple[str, bool]]:
    """Odczyt [(znak, od, do)] -> [(słowo, czy znane)] ze spacjami ze słownika.
    echo — pamięć okna {znak: None} (kolejność = świeżość); znaki ułożone tu
    w całe słowo są dopisywane, potem drugi przebieg z echem; stale — znaki
    zawsze w echu (znak operatora z ustawień: jest w każdym jego QSO)."""
    lit, spa, prz = z_znakow(znaki, u)
    wyn = podziel(lit, spa, prz)
    if echo is None:
        return wyn
    for w, zn in wyn:
        if zn and jest_znakiem(w):
            echo.pop(w, None)
            echo[w] = None
    while len(echo) > ECHO_PAMIEC:
        echo.pop(next(iter(echo)))
    e = frozenset(echo) | stale
    return podziel(lit, spa, prz, echo=e) if e else wyn
