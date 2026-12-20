# Cyber-Physical Simulator Lab

Version 2.2.2-student.

A five-lab course on microgrid cybersecurity, plus a Capstone. You work in a desktop window on your own computer. The simulations run inside a small Docker container on the same computer. Nothing is sent anywhere, and your records stay on your computer.

## What you need

- A Mac, a Windows 10/11 computer (64-bit) or Linux, with a screen of at least 1280x800.
- About 3 GB of free disk space.
- [Docker Desktop](https://www.docker.com), installed and running.
- Python 3 from [python.org](https://www.python.org). Version 3.12 is recommended. On Windows, tick "Add python.exe to PATH" when you install it.
- Internet once, at the first start, to download the window's Qt library.

Tested on Apple Silicon Macs. Intel Macs, Windows 10/11 and Linux are expected to work but have not been tested yet.

## How to start

Unzip the download and keep the folder together. Open Docker Desktop and wait until it says it is running.

**Mac.** Open the folder `launchers`, then `mac`, and double-click the lab you want, starting with **Lab 1 - Energy**. If macOS says it cannot verify the developer, right-click the item, choose **Open**, then **Open** again. You do this once for each item.

**Windows.** Double-click `run_lab.bat` for Lab 1. The other labs have `run_lab2.bat` to `run_lab5.bat`, and the Capstone has `run_capstone.bat`. To put a shortcut for each lab on the Desktop, run `Create Lab Shortcuts.bat` in `launchers\windows` once.

**Linux or a Mac terminal.** Run `./run_lab.sh`, or `./run_lab2.sh` to `./run_lab5.sh` and `./run_capstone.sh`.

The first start imports the lab engine into Docker, which takes about a minute. Full instructions and troubleshooting are in [docs/02-installation.md](docs/02-installation.md).

## Lab order

| Lab | Topic | Opens when |
|---|---|---|
| 1 | How a microgrid works | Open from the start |
| 2 | Classical communications and SCADA | You pass the Lab 1 quiz |
| 3 | Quantum key establishment | You pass the Lab 2 quiz |
| 4 | Attacks and defenses | You pass the Lab 3 quiz |
| 5 | Energy and cyber coordination | You pass the Lab 4 quiz |
| Capstone | A microgrid incident review | You pass the quizzes of Labs 1 to 4 |

In each lab, run the experiments in order and submit each run to your record. The lab's quiz opens when every experiment has been submitted. The pass mark is 70 %, and you can try again. Lab 5 is not needed for the Capstone.

## Manuals

Each lab has a manual with its theory, guided experiments and questions: [Lab 1](docs/Lab-1-Manual.pdf), [Lab 2](docs/Lab-2-Manual.pdf), [Lab 3](docs/Lab-3-Manual.pdf), [Lab 4](docs/Lab-4-Manual.pdf) and [Lab 5](docs/Lab-5-Manual.pdf). The Capstone has no separate manual; the window gives its instructions.

More about the course and the window: [course overview](docs/01-course-overview.md) and [using the lab window](docs/03-using-the-lab-window.md).

## Where your records are kept

You sign in with your name and a student ID. Your runs and progress are kept in your own folder inside the lab's data folder on this computer:

- Mac: `~/Library/Application Support/QuAM Lab/`
- Windows: `%APPDATA%\QuAM Lab\`
- Linux: `~/.local/share/quam-lab/`

**File, Open my records folder** in the window opens your folder. Sign-in identifies you but does not protect your record from other people who use the same computer.

## Getting help

See the troubleshooting table in [docs/02-installation.md](docs/02-installation.md), or ask your instructor.

## Rights

Copyright (c) 2026 the QuAM authors. Licensed under CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/ . Third-party components keep their own licences (see THIRD-PARTY-NOTICES.txt).
