#!/usr/bin/env bash
# Double-click this file in Finder to open the Cyber-Physical Simulator Lab on a Mac.
# It runs run_lab.sh from this folder. Keep the Terminal window open while you use the lab;
# closing the lab window stops the engine.
cd "$(dirname "$0")" || exit 1
./run_lab.sh
status=$?
if [ $status -ne 0 ]; then
  echo
  read -r -p "Something went wrong (see the message above). Press Return to close this window." _
fi
exit $status
