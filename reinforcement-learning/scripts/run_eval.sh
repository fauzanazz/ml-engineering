#!/usr/bin/env bash
# Evaluate all three arms against the untrained model, in two passes.
# Pass 1 needs the 1.5B + adapters; pass 2 needs the 7B judge. They do not
# fit together on 24GB, so the first process must fully exit first.
set -uo pipefail
cd /home/riftuser/rlcd

GEN=.venv-gen/bin/python
ARMS="--arm rlcd=artifacts/pairs_harmless_rlcd/adapter \
      --arm rlaif=artifacts/pairs_harmless_rlaif/adapter \
      --arm random=artifacts/pairs_harmless_random/adapter"

echo "### PASS 1: generating answers ###"
PYTHONPATH=src $GEN -m rlcd.evaluate --stage generate $ARMS \
  --out artifacts/eval_answers.jsonl --report reports/eval.json
rc=$?
if [ $rc -ne 0 ]; then echo "PASS 1 FAILED rc=$rc"; exit $rc; fi

sleep 5   # let the card actually free

echo
echo "### PASS 2: judging ###"
PYTHONPATH=src $GEN -m rlcd.evaluate --stage judge $ARMS \
  --out artifacts/eval_answers.jsonl --report reports/eval.json
rc=$?
if [ $rc -ne 0 ]; then echo "PASS 2 FAILED rc=$rc"; exit $rc; fi
echo "=== EVAL DONE ==="
