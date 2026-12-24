@echo off
rem Budowa Dekodera CW dla innych operatorow: exe + instalator.
rem Od 0.10 (14.12) okno Qt (tools\gui\dekoder.py); 0.9.x budowalo okno tkinter.
rem 1) tlumaczenia (.ts -> .qm), 2) wagi sieci w numpy z aktualnego modelu,
rem 3) PyInstaller -> dist\DekoderCW (bez TensorFlow),
rem 4) proba exe: nagranie LA3WAA przez dekoder na zywo 40 s (dist\proba\dziennik.txt),
rem    bez sprawdzania wersji - nie nabija licznika startow na GitHubie,
rem 5) Inno Setup 7 -> dist\DekoderCW_setup_<wersja>.exe (to sie wysyla ludziom),
rem    oraz dist\DekoderCW.zip (wersja bez instalacji).
rem Wersja programu: WERSJA_APLIKACJI w tools\aplikacja.py.
cd /d "%~dp0"
set TF_CPP_MIN_LOG_LEVEL=2
set ISCC=C:\Program Files\Inno Setup 7\ISCC.exe
python -m tools.gui.tlumaczenia || goto blad
python -m dsp.siec_numpy runs\zbocza_5\best.keras runs\zbocza_5\siec.npz || goto blad
for /f "delims=" %%v in ('python -c "from tools.aplikacja import WERSJA_APLIKACJI as w; print(w)"') do set WERSJA=%%v
for /f "delims=" %%v in ('git describe --always --tags --dirty') do set GIT=%%v
>wersja.txt echo %GIT%, zbudowano %DATE%
echo Wersja %WERSJA% (%GIT%)
python -m PyInstaller --noconfirm --clean --name DekoderCW --windowed --onedir --paths . ^
  --icon tools\instalator\dekoder_cw.ico ^
  --add-data "runs\zbocza_5\siec.npz;." --add-data "tools\radio\civ_odczyt.ps1;tools\radio" ^
  --add-data "dsp\prefiksy;dsp\prefiksy" ^
  --add-data "wersja.txt;." --add-data "tools\instalator\dekoder_cw.ico;." ^
  --add-data "tools\gui\okno.ui;tools\gui" --add-data "tools\gui\raport.ui;tools\gui" ^
  --add-data "tools\gui\jezyki\*.qm;tools\gui\jezyki" ^
  --exclude-module tensorflow --exclude-module keras --exclude-module tf_keras --exclude-module matplotlib ^
  --exclude-module torch --exclude-module IPython --exclude-module pandas --exclude-module h5py ^
  --exclude-module tkinter ^
  tools\gui\dekoder.py || goto blad
if exist dist\proba rmdir /s /q dist\proba
mkdir dist\proba
>dist\proba\ustawienia.ini echo [aplikacja]
>>dist\proba\ustawienia.ini echo zapis=false
>>dist\proba\ustawienia.ini echo aktualizacje=false
set DEKODER_KATALOG=%~dp0dist\proba
start /wait "" dist\DekoderCW\DekoderCW.exe --proba "%~dp0probki\ic7300_usb_LA3WAA_7007kHz_FIL2_20261009_2146.wav" 40
set DEKODER_KATALOG=
findstr /c:"LA3WAA" dist\proba\dziennik.txt | findstr /c:"proba:" || goto blad_proby
findstr /c:"proba-kraj: Norway" dist\proba\dziennik.txt || goto blad_proby
rem proces dekodera pisze do dziennika (24.12: od 0.10 nie pisal)
findstr /c:"proces dekodera" dist\proba\dziennik.txt || goto blad_proby
copy /y tools\CZYTAJ_DekoderCW.txt dist\DekoderCW\CZYTAJ.txt >nul || goto blad
rem instrukcja z obrazkami (docs\instrukcja): HTML -> PDF przez Edge;
rem tabela sprawdzonych radiow (rozdzial 7) z tools\radia.py - jedno zrodlo listy
python -m tools.radia --instrukcja docs\instrukcja\instrukcja_pl.html || goto blad
set EDGE=C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe
if exist "%EDGE%" "%EDGE%" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="%~dp0docs\instrukcja\Dekoder_CW_instrukcja.pdf" "file:///%~dp0docs/instrukcja/instrukcja_pl.html" 2>nul
copy /y docs\instrukcja\Dekoder_CW_instrukcja.pdf dist\DekoderCW\Instrukcja.pdf >nul || goto blad
copy /y tools\README_EN_DekoderCW.txt dist\DekoderCW\README_EN.txt >nul || goto blad
powershell -NoProfile -Command "Compress-Archive -Force -Path dist\DekoderCW -DestinationPath dist\DekoderCW.zip" || goto blad
if not exist "%ISCC%" (
    echo Brak Inno Setup 7 ^(%ISCC%^) - instalator pominiety, jest tylko dist\DekoderCW.zip
    goto koniec
)
"%ISCC%" /Q /DWersja=%WERSJA% tools\instalator\DekoderCW.iss || goto blad
rem latest.json dolacza sie do wydania obok instalatora: program sprawdza po nim
rem nowa wersje, a GitHub liczy pobrania (licznik uruchomien, HISTORIA 31.10)
>dist\latest.json echo {"version": "%WERSJA%", "url": "https://github.com/programmer-bvn/cw-decoder-dsp/releases/tag/v%WERSJA%"}
echo.
echo GOTOWE: dist\DekoderCW_setup_%WERSJA%.exe  (oraz dist\DekoderCW.zip)
echo DO WYDANIA DOLACZ TAKZE: dist\latest.json
:koniec
pause
exit /b 0
:blad_proby
echo PROBA EXE NIE ODCZYTALA LA3WAA - dist\proba\dziennik.txt:
type dist\proba\dziennik.txt
:blad
echo.
echo BUDOWA NIE POWIODLA SIE - komunikat wyzej
pause
exit /b 1
