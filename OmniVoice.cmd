@echo off
rem Запуск веб-интерфейса OmniVoice (Gradio).
rem Откройте в браузере: http://localhost:50000

cd /d "%~dp0"

if not exist ".venv\Scripts\omnivoice-demo.exe" (
    echo Не найдено виртуальное окружение. Сначала выполните: uv sync
    pause
    exit /b 1
)

rem Если HuggingFace недоступен, раскомментируйте строку ниже:
rem set HF_ENDPOINT=https://hf-mirror.com

".venv\Scripts\omnivoice-demo.exe" --ip 0.0.0.0 --port 50000
pause
