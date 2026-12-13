#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")" && pwd)"
pkill -f "scripts/run_a2.py" ; pkill -f "scripts/run_a1.py" ; pkill -f "src.model_server.server"
"$ROOT/Assignment_1/scripts/stop_streams.sh" >/dev/null 2>&1
"$ROOT/Assignment_2/scripts/langfuse.sh" down >/dev/null 2>&1  # keeps the traces
echo stopped
