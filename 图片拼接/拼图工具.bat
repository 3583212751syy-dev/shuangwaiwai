@echo off
chcp 65001 >nul 2>&1
set "PY=C:\Users\Administrator\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "RUN=%~dp0pack_runner.py"

if "%~1"=="" (
  echo ============================================
  echo   多图拼接工具 - 把图片拖到这个文件上即可
  echo   支持：纵向长图 / 网格 / 瀑布流
  echo ============================================
  echo.
  echo 用法：选中多张图片，直接拖到本文件图标上松手，
  echo       然后在弹出的窗口按 1 / 2 / 3 选择拼法。
  echo.
  pause
  exit /b
)

echo ============================================
echo   选择拼接方式：
echo     1 = 纵向长图   (聊天截图/长图流，零空隙)
echo     2 = 网格       (整齐对齐，默认3列)
echo     3 = 瀑布流     (紧凑错落，保持原比例)
echo ============================================
choice /c 123 /n /m "请按 1 / 2 / 3 选择："

if errorlevel 3 (set "MODE=m" & set "TAG=masonry")
if errorlevel 2 (set "MODE=g" & set "TAG=grid")
if errorlevel 1 (set "MODE=v" & set "TAG=vertical")

set "OUT=C:\Users\Administrator\Desktop\合并_%TAG%.png"

echo.
echo 正在拼接 %TAG% ...
"%PY%" "%RUN%" %MODE% "%OUT%" %*

echo.
if exist "%OUT%" (
  echo 完成！输出文件：%OUT%
) else (
  echo 拼接失败，请检查上面的错误信息。
)
pause
