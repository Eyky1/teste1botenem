#!/bin/sh
# Instalacao do Aprova 800+ no Serv00 (FreeBSD)
set -e
cd "$HOME"
if [ ! -d teste1botenem ]; then
  git clone https://github.com/Eyky1/teste1botenem.git
fi
cd teste1botenem
python3 --version
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
mkdir -p dados
if [ ! -f .env ]; then
  cat > .env <<EOF
TELEGRAM_BOT_TOKEN=cole_aqui
GEMINI_API_KEY=cole_aqui
ADMIN_USER_IDS=
DB_PATH=$HOME/teste1botenem/dados/enem_2027.db
EOF
  echo ">>> Edite o .env: nano .env"
fi
chmod +x vigia_serv00.sh
echo "Pronto. Edite o .env e rode: ./vigia_serv00.sh"
