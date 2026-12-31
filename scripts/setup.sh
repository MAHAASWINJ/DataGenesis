#!/usr/bin/env bash
# Linux and macOS setup: environment, database, demonstration dataset and dashboard.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev,tuning,interchange]"
.venv/bin/dg init-db
.venv/bin/dg import digits
(cd frontend && npm ci && npm run build)
echo "Ready. Start with: .venv/bin/dg serve"
