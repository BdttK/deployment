#!/usr/bin/env bash
# Offline self-check: no robot, no GPU server, no checkpoints required.
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

python -m unittest discover -s tests -v
python run_pi05_client.py --spec-only >/dev/null
python run_fastwam_client.py --spec-only >/dev/null
python run_fastwam_native_client.py --spec-only >/dev/null
echo "selfcheck ok"
