@echo off
cd /d C:\prod\fx

:: Deactivate conda if active (prevents NumPy 2.x conflict)
call conda deactivate 2>nul
call conda deactivate 2>nul

set PYTHON=python

echo ============================================================
echo  HISTORICAL BACKFILL — Dec 2025 to Jun 2026
echo  Requires Bloomberg Terminal to be running
echo ============================================================
echo.

echo Step 1/4: Pull Bloomberg history into market_vols...
%PYTHON% backfill_history.py --start 2025-12-03 --end 2026-06-26
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in backfill_history.py — check Bloomberg Terminal connection
    pause
    exit /b 1
)

echo.
echo Step 2/4: Calibrate SABR from new market_vols rows...
%PYTHON% fast_backtest.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in fast_backtest.py
    pause
    exit /b 1
)

echo.
echo Step 3/4: Extend data.csv with real repriced P&L...
%PYTHON% update_data.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in update_data.py
    pause
    exit /b 1
)

echo.
echo Step 4/4: Rebuild ML features + run backtest + update dashboard...
%PYTHON% ml_pipeline.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in ml_pipeline.py
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  BACKFILL COMPLETE — backtest now runs through Jun 2026
echo  Dashboard: ml_portfolio_backtest.html
echo ============================================================
pause
