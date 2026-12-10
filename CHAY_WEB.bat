@echo off
rem IA-ESP / Risk Radar: cai dat lan dau va mo web. Chay: nhap dup file nay (hoac: CHAY_WEB.bat 8080)
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"

if exist ".venv\.cai_xong" goto :serve

echo [1/3] Tạo môi trường Python riêng trong thư mục .venv ...
if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv >nul 2>&1 || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo.
  echo Không tìm thấy Python. Hãy cài Python 3.13 từ https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH" khi cài^), rồi chạy lại file này.
  pause
  exit /b 1
)

echo [2/3] Cài thư viện đúng phiên bản đã dùng ^(lần đầu, khoảng 2-5 phút, cần Internet^) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements-web.txt --quiet || goto :fail
".venv\Scripts\python.exe" -m pip install --no-deps -e . --quiet || goto :fail
echo ok> ".venv\.cai_xong"

:serve
echo [3/3] Web chạy tại http://127.0.0.1:%PORT%   ^(API: http://127.0.0.1:%PORT%/docs^)
echo        Đóng cửa sổ này hoặc bấm Ctrl+C để tắt.
start "" /b cmd /c "ping -n 6 127.0.0.1 >nul & start "" http://127.0.0.1:%PORT%"
".venv\Scripts\iaesp.exe" serve --port %PORT%
goto :eof

:fail
echo.
echo Cài thư viện không thành công. Kiểm tra kết nối Internet và phiên bản Python ^(cần 3.11 trở lên, khuyến nghị 3.13^).
echo Xóa thư mục .venv rồi chạy lại file này.
pause
exit /b 1
