@echo off
REM Double-click to run the whole Monte Carlo study, then draw every graph.
REM Uses the project's virtual environment (.venv) if it exists.
cd /d "%~dp0\.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" montecarlo\run.py %*
) else (
    python montecarlo\run.py %*
)
echo.
echo Finished. Graphs are in montecarlo\figures, numbers in montecarlo\results\summary.md
pause
