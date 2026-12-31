#!/bin/sh
# Runs the speech service and the Discord bot together in one container.
/opt/venv/bin/uvicorn server:app --app-dir stt --host 127.0.0.1 --port 8000 &
STT_PID=$!
node bot/index.js &
BOT_PID=$!
# If either one stops, stop the container so the host restarts it.
while kill -0 $STT_PID 2>/dev/null && kill -0 $BOT_PID 2>/dev/null; do sleep 5; done
kill $STT_PID $BOT_PID 2>/dev/null
exit 1
