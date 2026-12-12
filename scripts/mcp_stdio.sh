#!/usr/bin/env bash
# Run the ContextSieve MCP server over stdio (point an MCP client at this script).
set -euo pipefail
cd "$(dirname "$0")/.."
exec ./venv/bin/python -m mcp_server.server "$@"
