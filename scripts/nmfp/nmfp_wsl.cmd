@echo off
rem Executavel para MIRBENCH_NMFP_PYTHON no Windows: repassa os argumentos ao Python do ambiente nmfp no WSL.
rem Os caminhos do Windows chegam com barra invertida, que o shell do WSL consumiria; convertemos para "/".
rem Variavel opcional: NMFP_WSL_DISTRO (padrao: Ubuntu).
setlocal
set "ARGS=%*"
set "ARGS=%ARGS:\=/%"
if "%NMFP_WSL_DISTRO%"=="" set "NMFP_WSL_DISTRO=Ubuntu"
wsl.exe -d %NMFP_WSL_DISTRO% --cd "%~dp0." -- bash ./nmfp_run.sh %ARGS%
exit /b %ERRORLEVEL%
