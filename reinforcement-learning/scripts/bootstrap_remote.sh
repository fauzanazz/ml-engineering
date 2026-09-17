#!/usr/bin/env bash
# Builds two separate Python environments on the GPU box.
#
# Why two: vLLM pins its own torch build, and the training stack (trl/peft)
# often wants a different one. Keeping them apart avoids version fights that
# are very tedious to debug. Disk is cheap here (393G free), so this is free.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$HOME/rlcd"

echo "=== [1/2] generation env (vLLM) ==="
uv venv --python 3.12 .venv-gen
VIRTUAL_ENV="$HOME/rlcd/.venv-gen" uv pip install vllm

echo "=== [2/2] training env (torch + trl + peft) ==="
uv venv --python 3.12 .venv-train
VIRTUAL_ENV="$HOME/rlcd/.venv-train" uv pip install \
  torch \
  transformers \
  trl \
  peft \
  datasets \
  accelerate \
  bitsandbytes \
  pandas \
  pyarrow

echo "=== versions ==="
"$HOME/rlcd/.venv-gen/bin/python" -c \
  "import vllm, torch; print('gen:   vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
"$HOME/rlcd/.venv-train/bin/python" -c \
  "import torch, transformers, trl, peft; print('train: torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__)"

echo "=== BOOTSTRAP DONE ==="
