#!/bin/bash
# Deploy fuel bot v2 + promo image support to the DietPi (192.168.1.31).
# Usage: bash deploy_fuel.sh [user@host]   (default dietpi@192.168.1.31)
set -e
DEST="${1:-dietpi@192.168.1.31}"
DIR="$(cd "$(dirname "$0")" && pwd)"
REMOTE_DIR=".brigade/promo"

ssh "$DEST" "mkdir -p ~/$REMOTE_DIR"
scp "$DIR/fuel_bot.py" "$DIR/buffer_post.py" "$DIR/promo_gen.py" "$DEST:$REMOTE_DIR/"

# cron: replace any existing fuel line, add the 3 daily slots (all shareNow via --now)
ssh "$DEST" bash -s <<'EOF'
CRON_TMP=$(mktemp)
crontab -l 2>/dev/null | grep -v "fuel_bot.py" > "$CRON_TMP" || true
cat >> "$CRON_TMP" <<'CRON'
# StationetRechar fuel bot v2 (thread du matin, point midi, bilan soir)
15 8 * * * cd $HOME/.brigade/promo && python3 fuel_bot.py --slot morning --now >> $HOME/.brigade/logs/fuel.log 2>&1
30 12 * * * cd $HOME/.brigade/promo && python3 fuel_bot.py --slot midday  --now >> $HOME/.brigade/logs/fuel.log 2>&1
30 19 * * * cd $HOME/.brigade/promo && python3 fuel_bot.py --slot evening --now >> $HOME/.brigade/logs/fuel.log 2>&1
CRON
crontab "$CRON_TMP"
rm -f "$CRON_TMP"
echo "--- crontab fuel lines ---"
crontab -l | grep fuel_bot
EOF

# dry-run de verification sur le Pi (pas de post)
ssh "$DEST" "cd ~/$REMOTE_DIR && python3 fuel_bot.py --dry --outdir /tmp/fuel | head -5"
echo "DEPLOY OK"
