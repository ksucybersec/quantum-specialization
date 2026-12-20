#!/usr/bin/env bash
# Cyber-Physical Simulator Lab: set up (first time) and open the lab window.
#
#   ./run_lab.sh          open the lab window on Lab 1 (sets things up the first time)
#   ./run_lab.sh --lab lab3     open the window on one lab (lab1 to lab5 or capstone); run_lab1.sh .. run_lab5.sh and run_capstone.sh do this
#                               (--data-dir PATH may be added; each option at most once; anything else is refused)
#   ./run_lab.sh setup    only create the Python environment for the window
#   ./run_lab.sh check    start the engine, run one known experiment, stop it
#   ./run_lab.sh verify   check the engine files against their checksums
#   ./run_lab.sh stop     stop a lab engine that was left running
#   ./run_lab.sh progress            print one student's progress
#   ./run_lab.sh students            list the students with a record on this computer
#
# The data folder is, in order: --data-dir, CPS_LAB_DATA, QUAM_LAB_DATA, then the platform default.
# Docker is checked by the window itself after sign-in and only for a lab you may open, never before.
#
# The window's Python environment lives outside this folder, in ~/.cyber-physical-lab/venv
# (override with CPS_LAB_ENV), so the folder itself never changes and can be copied or sent as is.
set -euo pipefail

LAB="$(cd "$(dirname "$0")" && pwd)"
ENV_DIR="${CPS_LAB_ENV:-$HOME/.cyber-physical-lab/venv}"
CMD="${1:-run}"
case "$CMD" in
  -*) CMD=run ;;                            # options only (--lab, --data-dir): open the window
  run) if [ $# -gt 0 ]; then shift; fi ;;
  *) ;;
esac

check_options() {
  # Refuse an unknown, repeated or unsupported option before anything is set up. The window checks again.
  local labs=0 dirs=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --lab|--lab=*)
        local v
        if [ "$1" = "--lab" ]; then
          [ $# -ge 2 ] || { echo "--lab needs a value (lab1 to lab5 or capstone)." >&2; exit 2; }
          v="$2"; shift
        else
          v="${1#--lab=}"
        fi
        case "$v" in lab1|lab2|lab3|lab4|lab5|capstone) ;; *) echo "'$v' is not a lab this window can open. Use lab1, lab2, lab3, lab4, lab5 or capstone." >&2; exit 2 ;; esac
        labs=$((labs + 1)) ;;
      --data-dir|--data-dir=*)
        if [ "$1" = "--data-dir" ]; then
          [ $# -ge 2 ] && [ -n "$2" ] || { echo "--data-dir needs a folder." >&2; exit 2; }
          shift
        else
          [ -n "${1#--data-dir=}" ] || { echo "--data-dir needs a folder." >&2; exit 2; }
        fi
        dirs=$((dirs + 1)) ;;
      *) echo "Unknown option '$1'. Use --lab lab1..lab5 or capstone and optionally --data-dir PATH." >&2; exit 2 ;;
    esac
    shift
  done
  if [ "$labs" -gt 1 ]; then echo "--lab was given more than once; a launcher opens exactly one lab." >&2; exit 2; fi
  if [ "$dirs" -gt 1 ]; then echo "--data-dir was given more than once." >&2; exit 2; fi
}

export PYTHONDONTWRITEBYTECODE=1          # keep __pycache__ folders out of the lab folder
export QUAM_EDU_PACK="$LAB/engine"        # where the window finds the engine launcher and images
export PYTHONPATH="$LAB/app"

pick_python() {
  # PySide6 publishes wheels for these versions; 3.12 is the one this folder was tested with.
  for c in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys, venv; sys.exit(0 if (3, 9) <= sys.version_info[:2] < (3, 15) else 1)' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  return 1
}

setup() {
  if [ -x "$ENV_DIR/bin/python" ] && "$ENV_DIR/bin/python" -c 'import PySide6' 2>/dev/null; then
    return 0
  fi
  PY="$(pick_python)" || {
    echo "No suitable Python found (need 3.9 to 3.14). Install Python 3.12 from python.org and run this again."
    exit 1
  }
  echo "First run: creating the lab window's Python environment in $ENV_DIR"
  echo "(uses $("$PY" -c 'import sys; print(sys.executable, sys.version.split()[0])'); downloads Qt once, about 150 MB)"
  mkdir -p "$(dirname "$ENV_DIR")"
  "$PY" -m venv "$ENV_DIR"
  "$ENV_DIR/bin/python" -m pip install --quiet --upgrade pip
  "$ENV_DIR/bin/python" -m pip install --quiet -r "$LAB/app/requirements.txt"
  "$ENV_DIR/bin/python" -c 'import PySide6; print("Qt for Python", PySide6.__version__, "installed.")'
}

need_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    echo "Docker is not installed. Install Docker Desktop (docker.com), open it once, then run this again."
    exit 1
  fi
  if ! docker version --format '{{.Server.Version}}' >/dev/null 2>&1; then
    echo "Docker is installed but not running. Open Docker Desktop, wait until it says it is running, then run this again."
    exit 1
  fi
}

case "$CMD" in
  run)
    check_options "$@"
    setup
    echo "Opening the lab window. After you sign in it checks Docker; the first start imports the engine image (about a minute)."
    exec "$ENV_DIR/bin/python" -m cps_window "$@"
    ;;
  setup)
    setup
    echo "Setup complete. Run ./run_lab.sh to open the lab."
    ;;
  check)
    need_docker
    PY="$(pick_python)" || PY=python3
    "$PY" "$LAB/engine/quam_edu_launcher.py" selftest
    ;;
  verify)
    PY="$(pick_python)" || PY=python3
    "$PY" "$LAB/engine/quam_edu_launcher.py" verify
    ;;
  stop)
    need_docker
    PY="$(pick_python)" || PY=python3
    "$PY" "$LAB/engine/quam_edu_launcher.py" stop
    ;;
  progress)
    PY="$(pick_python)" || PY=python3
    read -r -p "Student ID (leave empty for a record from before sign-in existed): " SID
    "$PY" -m cps_window.progress status ${SID:+--student "$SID"} ${CPS_LAB_DATA:+--data-dir "$CPS_LAB_DATA"}
    ;;
  students)
    PY="$(pick_python)" || PY=python3
    "$PY" -m cps_window.progress students ${CPS_LAB_DATA:+--data-dir "$CPS_LAB_DATA"}
    ;;
  *)
    sed -n '2,15p' "$0"
    exit 2
    ;;
esac
