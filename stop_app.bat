@echo off
setlocal EnableExtensions

title Stop ChurnInsight Servers

echo Stopping servers on ports 8000-8020...
echo.

for /L %%p in (8000,1,8020) do (
    for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%%p " ^| findstr LISTENING') do (
        echo Stopping process on port %%p ^(PID %%a^)
        taskkill /PID %%a /F >nul 2>&1
    )
)

echo.
echo Done. You can now run run_app.bat again.
echo.
pause
