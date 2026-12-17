:: Jacob Zimmerman
:: CSIS 335
:: .bat file to compile and run program making it easier for user experience. (Created based off of 
:: 40 series .bat made entirely by claude).

@echo off
setlocal
cd /d "%~dp0"

where cl >nul 2>nul || call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -O3 -std=c++17 -arch=sm_120 RTX50seriesBenchmark.cu -o RTX50seriesBenchmark -lcublas
if %errorlevel%==0 RTX50seriesBenchmark.exe %*
pause