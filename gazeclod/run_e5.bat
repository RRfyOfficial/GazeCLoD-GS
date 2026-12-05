@echo off
rem GazeCLoD-GS "e5" batch run, added Dec 3 2026 after the measurement review.
rem It adds new comparison rows next to uniform and combo_k4, all at k = 4 and the same in-view budget:
rem   center10_k4, center20_k4  fixed foveation (protect the middle of the view, no eye tracker, no crowd)
rem   photo_k4                  photo importance (the pruning papers' score, no people at all)
rem   livemass_k4               one glance at the viewer's gaze right now, mass formula (a live eye tracker)
rem   oracle_k4                 truck only (playroom already has it)
rem Every row also gets its error in rings around the gaze.
rem
rem Double-click it. Close other GPU programs first and keep the laptop plugged in (render times are logged).
rem About 35 to 40 minutes. If a long run gets interrupted, rerun its line by hand with --resume added.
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
rem Settings shared by every run of each scene. Playroom skips the oracle because its e1 run already has it.
set "T=output\truck_clod\gaze_heat"
set "P=output\playroom_clod\gaze_heat"
set "TRUCK=-m output\truck_clod --scene truck --heat %T%\heat_nthu_truck_mass_sig2.5.npz+%T%\heat_nthu_truck_mass_head_sig2.5.npz --main-name combo --k 4 --no-shuffled --no-live --livemass --center 10 20 --fixed-heat photo=%T%\heat_photos_truck.npz"
set "PLAY=-m output\playroom_clod --scene playroom --heat %P%\heat_nthu_playroom_mass_sig2.5.npz+%P%\heat_nthu_playroom_mass_head_sig2.5.npz --main-name combo --k 4 --no-shuffled --no-live --no-oracle --livemass --center 10 20 --fixed-heat photo=%P%\heat_photos_playroom.npz"

rem Photo importance has to exist before the runs that use it.
echo === 1/5 Photo importance, truck
python gazeclod\photo_heat.py -m output\truck_clod --scene truck
if errorlevel 1 goto failed
echo === 2/5 Photo importance, playroom
python gazeclod\photo_heat.py -m output\playroom_clod --scene playroom
if errorlevel 1 goto failed

rem A tiny run first, so a mistake shows up in seconds instead of after half an hour.
echo === 3/5 Smoke test: 1 viewer per fold, 2 frames each
if exist output\truck_clod\gaze_lod\results_e5smoke.csv del output\truck_clod\gaze_lod\results_e5smoke.csv
python gazeclod\eval_gaze_lod.py %TRUCK% --max-users 1 --max-frames 2 --tag e5smoke
if errorlevel 1 goto failed

rem The full runs. uniform and combo_k4 here must come out identical to truck e1c and playroom e1.
echo === 4/5 Full run, truck (about 17 minutes)
python gazeclod\eval_gaze_lod.py %TRUCK% --tag e5
if errorlevel 1 goto failed
echo === 5/5 Full run, playroom (about 12 minutes)
python gazeclod\eval_gaze_lod.py %PLAY% --tag e5
if errorlevel 1 goto failed

rem Viewer-level statistics tables next to each results CSV.
python gazeclod\stats_people.py output\truck_clod\gaze_lod\results_e5.csv
python gazeclod\stats_people.py output\playroom_clod\gaze_lod\results_e5.csv
echo.
echo All done. The e5 results and statistics tables are in output\truck_clod\gaze_lod and output\playroom_clod\gaze_lod.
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
