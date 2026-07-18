@echo off
cd /d C:\prod\fx

:: Deactivate conda if active (prevents NumPy 2.x conflict)
call conda deactivate 2>nul
call conda deactivate 2>nul

:: Use Windows Store Python 3.11 (has all required packages)
set PYTHON=python

echo ============================================================
echo  DB Schema Diagnostic
echo ============================================================
%PYTHON% diagnose_db.py
echo.

echo ============================================================
echo  Step 1: Calibrate SABR from market_vols (new dates only)
echo ============================================================
%PYTHON% fast_backtest.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in fast_backtest.py — check output above
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Step 2: Extend data.csv with new SABR + fwd data
echo ============================================================
%PYTHON% update_data.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in update_data.py — check output above
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Step 3: Expected returns (fills expected_ret in data.csv)
echo ============================================================
%PYTHON% compute_expected_returns.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in compute_expected_returns.py — check output above
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Step 4: LP walk-forward backtest (6 combos)
echo ============================================================
%PYTHON% main.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in main.py — check output above
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Step 5: Rebuild ML features + run backtest + update dashboard
echo ============================================================
%PYTHON% ml_pipeline.py
if %ERRORLEVEL% NEQ 0 (
    echo ERROR in ml_pipeline.py — check output above
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  ALL DONE — ml_portfolio_backtest.html updated!
echo ============================================================
pause
