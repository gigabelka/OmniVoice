@echo off
rem Запуск сервера OmniVoice: long-form API + веб-плеер (/longform) и Gradio-демо (/).
rem Откройте в браузере: http://localhost:50000

cd /d "%~dp0"

if not exist ".venv\Scripts\omnivoice-server.exe" (
    echo Не найдено виртуальное окружение. Сначала выполните: uv sync
    pause
    exit /b 1
)

rem Если HuggingFace недоступен, раскомментируйте строку ниже:
rem set HF_ENDPOINT=https://hf-mirror.com

".venv\Scripts\omnivoice-server.exe" --ip 127.0.0.1 --port 50000
pause
