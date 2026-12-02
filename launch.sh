#!/bin/bash
# Starts the full experiment detached from any terminal. Safe to re-run: finished cells are skipped.
cd "$(dirname "$0")"
mkdir -p logs
if [ -f logs/run.pid ] && kill -0 "$(cat logs/run.pid)" 2>/dev/null; then
  echo "already running (pid $(cat logs/run.pid))"; exit 0
fi
setsid nohup python3 run.py "$@" >> logs/run.log 2>&1 < /dev/null &
echo $! > logs/run.pid
echo "started pid $! - follow with: tail -f $(pwd)/logs/run.log"
