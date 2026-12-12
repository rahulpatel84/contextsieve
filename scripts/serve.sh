#!/usr/bin/env bash
# Start the ContextSieve API + dashboard on http://127.0.0.1:8000 (local only).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=backend
exec ./venv/bin/uvicorn contextsieve.api:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
