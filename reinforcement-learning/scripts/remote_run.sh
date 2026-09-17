#!/usr/bin/env bash
# Run one pipeline step on the GPU box and block until it finishes.
#
# Meant to be invoked from the laptop inside a background task, so nothing
# sits polling in the foreground. Usage:
#
#   scripts/remote_run.sh <tag> <env> <module> [args...]
#
#   tag     short name, used for the log file
#   env     gen | train   (which of the two venvs to use)
#
# Example:
#   scripts/remote_run.sh gen7b gen rlcd.generate --model Qwen/Qwen2.5-7B
set -euo pipefail

TAG="$1"; shift
ENVNAME="$1"; shift

REMOTE_DIR="/home/riftuser/rlcd"
PY="${REMOTE_DIR}/.venv-${ENVNAME}/bin/python"
LOG="${REMOTE_DIR}/logs/${TAG}.log"

mkdir -p "${REMOTE_DIR}/logs"
cd "${REMOTE_DIR}"

# Launch and record the real process id.
#
# Do NOT wait by pattern-matching command lines with `pgrep -f`. This script's
# own command line contains the pattern, so pgrep matches ITSELF and the wait
# loop never ends. That exact bug cost a 30-minute timeout on a job that had
# already finished in 12 seconds. Wait on a PID instead -- it cannot self-match.
PIDFILE="${REMOTE_DIR}/logs/${TAG}.pid"

if [[ -f "${PIDFILE}" ]] && kill -0 "$(cat "${PIDFILE}")" 2>/dev/null; then
  CHILD="$(cat "${PIDFILE}")"
  echo "[${TAG}] already running as pid ${CHILD}; waiting on it"
else
  echo "[${TAG}] launching: ${PY} -m $*"
  PYTHONPATH=src nohup setsid "${PY}" -m "$@" >> "${LOG}" 2>&1 < /dev/null &
  CHILD=$!
  echo "${CHILD}" > "${PIDFILE}"
  echo "[${TAG}] pid ${CHILD}"
fi

# kill -0 does not kill anything; it just asks "is this pid alive?".
while kill -0 "${CHILD}" 2>/dev/null; do
  sleep 15
done
rm -f "${PIDFILE}"

echo "=============== [${TAG}] finished ==============="

# Show our own progress markers AND any results block the script printed.
# An earlier version grepped only for markers, which threw away the actual
# results table and left the summary showing nothing but vLLM shutdown spam.
grep -aE '^\[(data|gen|score|done|train|audit|eval|judge)\]' "${LOG}" | tail -20 || true

# Anything between a '====' banner and the end is a results block.
if grep -aq '^=\{20,\}' "${LOG}"; then
  echo
  sed -n '/^=\{20,\}/,$p' "${LOG}" | grep -av 'EngineCore\|INFO \|it/s\]' | tail -60
else
  echo "--- last lines ---"
  tail -4 "${LOG}"
fi
