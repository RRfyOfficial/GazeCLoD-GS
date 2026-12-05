@echo off
rem GazeCLoD-GS "e6" exploratory run, added Dec 3 2026. The rule was written down in the CMSC740 to-do doc before running.
rem One knob fed both the crowd heat (gaze + head) and photo importance, equal weight after each one is
rem scaled by its own 99th percentile, k = 4. Rows: uniform, combo_k4, photo_k4 and the blend combo+photo_k4.
rem
rem Double-click it. Close other GPU programs first and keep the laptop plugged in.
rem About 15 to 20 minutes. If a long run gets interrupted, rerun its line by hand with --resume added.
setlocal
set "ENV_NAME=clodgs"

rem Work from the repo root no matter where this was started from.
cd /d "%~dp0.."

rem Already inside the right conda env? Then just run.
if /i "%CONDA_DEFAULT_ENV%"=="%ENV_NAME%" goto run
rem Otherwise find conda's activate script: the conda on PATH first, then the usual install folders.
set "ACT="
if defined CONDA_EXE for %%I in ("%CONDA_EXE%") do if exist "%%~dpIactivate.bat" set "ACT=%%~dpIactivate.bat"
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do if not defined ACT if exist "%%~D\Scripts\activate.bat" set "ACT=%%~D\Scripts\activate.bat"
if not defined ACT goto noconda
call "%ACT%" %ENV_NAME%
if errorlevel 1 goto noenv

:run
rem Settings shared by every run of each scene. Same as e5, plus --blend-heat for the new row.
set "T=output\truck_clod\gaze_heat"
set "P=output\playroom_clod\gaze_heat"
set "TRUCK=-m output\truck_clod --scene truck --heat %T%\heat_nthu_truck_mass_sig2.5.npz+%T%\heat_nthu_truck_mass_head_sig2.5.npz --main-name combo --k 4 --no-shuffled --no-live --no-oracle --fixed-heat photo=%T%\heat_photos_truck.npz --blend-heat photo=%T%\heat_photos_truck.npz"
set "PLAY=-m output\playroom_clod --scene playroom --heat %P%\heat_nthu_playroom_mass_sig2.5.npz+%P%\heat_nthu_playroom_mass_head_sig2.5.npz --main-name combo --k 4 --no-shuffled --no-live --no-oracle --fixed-heat photo=%P%\heat_photos_playroom.npz --blend-heat photo=%P%\heat_photos_playroom.npz"

rem A tiny run first, so a mistake shows up in seconds instead of after a long wait.
echo === 1/3 Smoke test: 1 viewer per fold, 2 frames each
if exist output\truck_clod\gaze_lod\results_e6smoke.csv del output\truck_clod\gaze_lod\results_e6smoke.csv
python gazeclod\eval_gaze_lod.py %TRUCK% --max-users 1 --max-frames 2 --tag e6smoke
if errorlevel 1 goto failed

rem The full runs. uniform, combo_k4 and photo_k4 here must come out identical to e5.
echo === 2/3 Full run, truck (about 9 minutes)
python gazeclod\eval_gaze_lod.py %TRUCK% --tag e6
if errorlevel 1 goto failed
echo === 3/3 Full run, playroom (about 7 minutes)
python gazeclod\eval_gaze_lod.py %PLAY% --tag e6
if errorlevel 1 goto failed

rem Viewer-level statistics tables next to each results CSV.
python gazeclod\stats_people.py output\truck_clod\gaze_lod\results_e6.csv
python gazeclod\stats_people.py output\playroom_clod\gaze_lod\results_e6.csv
echo.
echo All done. The e6 results and statistics tables are in output\truck_clod\gaze_lod and output\playroom_clod\gaze_lod.
pause
exit /b 0

:noconda
echo Could not find Miniconda or Anaconda on this PC.
echo Open "Anaconda Prompt", run:  conda activate %ENV_NAME%  and then run this file from there.
pause
exit /b 1

:noenv
echo Found conda but could not activate the "%ENV_NAME%" environment.
pause
exit /b 1

:failed
echo.
echo Something stopped with an error. The message above says why.
pause
exit /b 1
