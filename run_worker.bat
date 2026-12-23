@echo off
rem Windows: set the secrets once (open a new window afterwards):
rem   setx TELEGRAM_BOT_TOKEN "123456:ABC"
rem   setx TELEGRAM_CHAT_ID "-1001234567890"
rem   setx GSHEET_ID "your-sheet-id"
rem   setx GCP_SERVICE_ACCOUNT_FILE "C:\path\to\service_account.json"
cd /d %~dp0
:loop
python worker.py
echo Worker stopped, restarting in 30 seconds...
timeout /t 30 /nobreak >nul
goto loop
