@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creando entorno virtual...
    py -m venv .venv
    if errorlevel 1 goto :error
)

call ".venv\Scripts\activate.bat"
python -m pip install -r requirements.txt
if errorlevel 1 goto :error
python simulador_ib_v3_corregido.py --self-test
if errorlevel 1 goto :error
python simulador_ib_v3_corregido.py --batch --output outputs_ib_v3
if errorlevel 1 goto :error

echo.
echo Experimento completado. Revisa la carpeta outputs_ib_v3.
pause
goto :end

:error
echo.
echo La ejecucion fallo. Lee el mensaje anterior para identificar la causa.
pause

:end
endlocal
