@echo off
rem Qt Linguist z tlumaczeniem okna (13.12). Bez argumentu: angielski.
rem Nowy jezyk: python -m tools.gui.tlumaczenia de, potem linguist.bat de.
rem Po tlumaczeniu: python -m tools.gui.tlumaczenia (lrelease: .ts -> .qm).
cd /d "%~dp0"
set JEZ=%1
if "%JEZ%"=="" set JEZ=en
for /f "delims=" %%d in ('python -c "import PySide6,os;print(os.path.dirname(PySide6.__file__))"') do set PS6=%%d
start "" "%PS6%\linguist.exe" "%~dp0jezyki\dekoder_%JEZ%.ts"
