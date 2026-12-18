#!/usr/bin/env bash
cd "$(dirname "$0")"
while true; do
  ./swarmtr "$@"
  echo "SWARMTR exited. Restarting in 10 seconds (Ctrl+C to stop)..."
  sleep 10
done
