@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creando entorno virtual...
    py -m venv .venv
    if errorlevel 1 goto :error
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :error
python -m pip install -r requirements.txt
if errorlevel 1 goto :error
python simulador_ib_v3_corregido.py
if errorlevel 1 goto :error

goto :end

:error
echo.
echo Ocurrio un error. Revisa que Python 3 este instalado y disponible como 'py'.
pause

:end
endlocal
