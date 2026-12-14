#!/bin/bash
# Personal LinkedIn bot — daily run (draft or publish).
set -a
[ -f /home/dietpi/.brigade/promo/promo.env ] && source /home/dietpi/.brigade/promo/promo.env
set +a
export PERSONAL_REQUIRE_APPROVAL="${PERSONAL_REQUIRE_APPROVAL:-1}"
LOG=/home/dietpi/.brigade/logs/personal-$(date +%F).log
{
  echo "=== personal bot $(date) ==="
  python3 /home/dietpi/.brigade/personal_bot/personal_bot.py "$@"
} >> "$LOG" 2>&1
