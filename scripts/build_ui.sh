#!/usr/bin/env bash
# Build the dashboard into backend/static_ui (served by FastAPI at /).
set -euo pipefail
cd "$(dirname "$0")/../web"
npm install --no-audit --no-fund
npm run build
