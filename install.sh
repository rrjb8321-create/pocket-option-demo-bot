#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install numpy BinaryOptionsToolsV2 playwright
./venv/bin/python -m playwright install --with-deps chromium
[ -f .env ] || cp env.example .env
chmod 600 .env
if ! grep -q '^TELEGRAM_PAIR_CODE=.\+' .env; then
  CODE=$(python3 -c "import secrets;print(secrets.token_hex(4))")
  sed -i "s/^TELEGRAM_PAIR_CODE=.*/TELEGRAM_PAIR_CODE=$CODE/" .env
  echo "Your pairing code (also in .env): $CODE"
fi
cat > pobot.service <<SVC
[Unit]
Description=Pocket Option demo bot
After=network-online.target
[Service]
WorkingDirectory=$PWD
ExecStart=$PWD/venv/bin/python $PWD/bot.py run
Restart=on-failure
User=$USER
[Install]
WantedBy=multi-user.target
SVC
echo "DONE. Now edit .env then run: ./venv/bin/python bot.py selftest"
