#!/usr/bin/env bash
# Launch the interactive mini-gpt playground. Works from any directory.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "No virtualenv found. Run: make install" >&2
  exit 1
fi

if [ ! -f artifacts/checkpoints/model.pt ]; then
  echo "No checkpoint yet. Run: make train   (about 12 minutes on MPS)" >&2
  exit 1
fi

exec ./.venv/bin/python -m mini_gpt.play "$@"