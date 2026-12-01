#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
SUDO=""; [ "$(id -u)" != "0" ] && SUDO="sudo"
$SUDO apt-get update
$SUDO apt-get install -y python3 python3-venv python3-pip
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install numpy BinaryOptionsToolsV2
# browser login is optional: if this fails use /ssid in Telegram instead
( ./venv/bin/pip install playwright && ./venv/bin/python -m playwright install --with-deps chromium ) || echo "NOTE: Chromium/playwright not available here. Use /ssid in Telegram (see README_AR.txt)."
[ -f .env ] || cp env.example .env
chmod 600 .env
if ! grep -q '^TELEGRAM_PAIR_CODE=.\+' .env; then
  CODE=$(python3 -c "import secrets;print(secrets.token_hex(4))")
  sed -i "s/^TELEGRAM_PAIR_CODE=.*/TELEGRAM_PAIR_CODE=$CODE/" .env
  echo "Your pairing code (also in .env): $CODE"
fi
echo "DONE. Put TELEGRAM_BOT_TOKEN in .env, then run: ./venv/bin/python bot.py"
echo "Then in Telegram: /start CODE  then  /login EMAIL PASSWORD  (or /ssid SESSION)"
