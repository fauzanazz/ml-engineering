#!/usr/bin/env bash
# Bring generated data and reports back down to the laptop.
set -euo pipefail

HOST="${RLCD_HOST:-riftuser@118.163.199.138}"
PORT="${RLCD_PORT:-60002}"
REMOTE_DIR="${RLCD_REMOTE_DIR:-/home/riftuser/rlcd}"
LOCAL="$(dirname "$0")/.."

# Adapters are small (LoRA), so they come down too. Base model weights do not.
for sub in data reports; do
  rsync -avz -e "ssh -p ${PORT}" \
    "${HOST}:${REMOTE_DIR}/${sub}/" "${LOCAL}/${sub}/" || true
done

echo "pulled data/ and reports/ from ${HOST}"
