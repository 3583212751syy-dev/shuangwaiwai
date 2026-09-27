@echo off
chcp 65001 >nul 2>&1
set "PY=C:\Users\Administrator\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "WEB=%~dp0image_pack_web.py"
echo 正在启动拼图网站…
echo 浏览器将自动打开 http://127.0.0.1:8765/
echo （若未自动弹出，请手动在浏览器地址栏输入该地址后回车）
echo 使用完毕请关闭下方弹出的服务器窗口以停止。
start "" "%PY%" "%WEB%"
