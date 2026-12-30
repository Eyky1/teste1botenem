#!/bin/sh
# Vigia: se o bot nao estiver rodando, liga ele. O cron chama a cada 5 min.
cd "$HOME/teste1botenem" || exit 1
if pgrep -f "venv/bin/python bot.py" > /dev/null; then
  exit 0
fi
nohup ./venv/bin/python -u bot.py >> bot.log 2>&1 &
echo "$(date) bot religado pelo vigia" >> vigia.log
