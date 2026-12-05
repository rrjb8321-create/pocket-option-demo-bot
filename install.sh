#!/usr/bin/env bash
# One-shot installer for Ubuntu/Debian (works inside Andronix/proot on arm64).
# If you prefer one command at a time, use the list in README_AR.txt instead.
set -e
cd "$(dirname "$0")"
SUDO=""; [ "$(id -u)" != "0" ] && SUDO="sudo"
$SUDO apt-get update
$SUDO apt-get install -y python3 python3-venv python3-pip tmux
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install numpy BinaryOptionsToolsV2 playwright
# Playwright ships its own Chromium for linux arm64 (Ubuntu 22.04/24.04, Debian 12/13).
# Do NOT use Ubuntu's apt chromium: it is a snap stub and snap cannot run in proot.
./venv/bin/python -m playwright install --with-deps chromium
[ -f .env ] || cp env.example .env
chmod 600 .env
if ! grep -q '^TELEGRAM_PAIR_CODE=.\+' .env; then
  CODE=$(python3 -c "import secrets;print(secrets.token_hex(4))")
  sed -i "s/^TELEGRAM_PAIR_CODE=.*/TELEGRAM_PAIR_CODE=$CODE/" .env
  echo "Your pairing code (also in .env): $CODE"
fi
echo "DONE. Put TELEGRAM_BOT_TOKEN in .env, then run:"
echo "  DISPLAY=:1 ./venv/bin/python bot.py"
echo "In Telegram: /start CODE  then press the login button"
