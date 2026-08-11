@echo off
chcp 65001 >nul
echo ========================================
echo   手电筒产品分析平台
echo   http://localhost:5050
echo   后台: http://localhost:5050/admin
echo ========================================
cd /d "%~dp0"
python -m pip install django beautifulsoup4 duckduckgo-search -q 2>nul
python manage.py migrate --run-syncdb
echo.
echo 启动服务器...
python manage.py runserver 127.0.0.1:5050
pause
