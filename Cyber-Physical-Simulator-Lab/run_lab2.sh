#!/usr/bin/env bash
# Open Lab 2 of the Cyber-Physical Simulator Lab. A thin launcher: run_lab.sh does the work.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/run_lab.sh" --lab lab2 "$@"
