@echo off
rem Budowa Dekodera CW z oknem Qt (13.12) - obok budowa_exe.bat (okno tkinter 0.9.x),
rem do dist_qt\DekoderCW, zeby porownac i przetestowac przed wydaniem 0.10.
rem 1) tlumaczenia (.ts -> .qm), 2) wagi sieci w numpy, 3) PyInstaller,
rem 4) proba exe: nagranie przez dekoder na zywo 40 s, wynik w dist_qt\proba\dziennik.txt.
rem Instalator (Inno Setup) przejdzie na Qt przy wydaniu, po akceptacji okna.
cd /d "%~dp0"
set TF_CPP_MIN_LOG_LEVEL=2
python -m tools.gui.tlumaczenia || goto blad
python -m dsp.siec_numpy runs\zbocza_5\best.keras runs\zbocza_5\siec.npz || goto blad
for /f "delims=" %%v in ('git describe --always --tags --dirty') do set GIT=%%v
>wersja.txt echo %GIT%, zbudowano %DATE%
python -m PyInstaller --noconfirm --clean --name DekoderCW --windowed --onedir --paths . ^
  --distpath dist_qt --workpath build_qt --specpath build_qt ^
  --icon "%~dp0tools\instalator\dekoder_cw.ico" ^
  --add-data "%~dp0runs\zbocza_5\siec.npz;." --add-data "%~dp0tools\radio\civ_odczyt.ps1;tools\radio" ^
  --add-data "%~dp0wersja.txt;." --add-data "%~dp0tools\instalator\dekoder_cw.ico;." ^
  --add-data "%~dp0tools\gui\okno.ui;tools\gui" --add-data "%~dp0tools\gui\raport.ui;tools\gui" ^
  --add-data "%~dp0tools\gui\jezyki\*.qm;tools\gui\jezyki" ^
  --exclude-module tensorflow --exclude-module keras --exclude-module tf_keras --exclude-module matplotlib ^
  --exclude-module torch --exclude-module IPython --exclude-module pandas --exclude-module h5py ^
  --exclude-module tkinter ^
  tools\gui\dekoder.py || goto blad
if exist dist_qt\proba rmdir /s /q dist_qt\proba
mkdir dist_qt\proba
>dist_qt\proba\ustawienia.ini echo [aplikacja]
>>dist_qt\proba\ustawienia.ini echo zapis=false
>>dist_qt\proba\ustawienia.ini echo aktualizacje=false
set DEKODER_KATALOG=%~dp0dist_qt\proba
start /wait "" dist_qt\DekoderCW\DekoderCW.exe --proba "%~dp0probki\ic7300_usb_LA3WAA_7007kHz_FIL2_20261009_2146.wav" 40
set DEKODER_KATALOG=
findstr /c:"proba:" dist_qt\proba\dziennik.txt || goto blad_proby
echo.
echo GOTOWE: dist_qt\DekoderCW\DekoderCW.exe (proba wyzej: powinno byc LA3WAA)
exit /b 0
:blad_proby
echo PROBA EXE NIE DALA WYNIKU - dist_qt\proba\dziennik.txt:
type dist_qt\proba\dziennik.txt
exit /b 1
:blad
echo.
echo BUDOWA NIE POWIODLA SIE - komunikat wyzej
exit /b 1
