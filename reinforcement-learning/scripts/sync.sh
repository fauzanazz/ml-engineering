#!/usr/bin/env bash
# Push local code to the GPU box. Code goes up; data and artifacts stay put.
set -euo pipefail

HOST="${RLCD_HOST:-riftuser@118.163.199.138}"
PORT="${RLCD_PORT:-60002}"
REMOTE_DIR="${RLCD_REMOTE_DIR:-/home/riftuser/rlcd}"

rsync -avz --delete \
  -e "ssh -p ${PORT}" \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  "$(dirname "$0")/../src/" \
  "${HOST}:${REMOTE_DIR}/src/"

rsync -avz \
  -e "ssh -p ${PORT}" \
  "$(dirname "$0")/" \
  "${HOST}:${REMOTE_DIR}/scripts/"

echo "synced -> ${HOST}:${REMOTE_DIR}"
