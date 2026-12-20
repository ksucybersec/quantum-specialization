# 2. Installation and running

## What you need

| Item | Notes |
|---|---|
| A computer | A Mac, a Windows 10/11 64-bit computer, or Linux. Tested on Apple Silicon Macs. Intel Macs, Windows 10/11 and Linux are expected to work but have not been tested yet. 8 GB of RAM is the target; the engine container is capped at 1 GB. A screen of at least 1280x800. The window's smallest size is 1061x624 at the default text size and grows with larger text (for example 1206x762 at 24 points); a text size the screen cannot show without cutting something off is greyed out (document 03). |
| Docker Desktop | From docker.com. It must be running when the lab starts. On Windows it needs WSL 2, which in turn needs virtualization enabled in the BIOS. Check Docker's licence terms for your institution. |
| Python | Used only for the window. Tested with Python 3.12.14, which is the recommended version. The two launchers accept different ranges: `run_lab.sh` (Mac and Linux) accepts Python 3.9 to 3.14 (it tries 3.12, 3.11, 3.13 and 3.10 first, then plain `python3`); `run_lab.bat` (Windows) needs Python 3.10 to 3.13 and does not check the version itself. On a Mac, Homebrew or python.org both work. On Windows use python.org and tick "Add python.exe to PATH". |
| Internet, once | The first setup downloads Qt for Python (PySide6, about 350 MB once unpacked). The engine itself never downloads anything. |
| Disk space | The two shipped core archives total 98,493,703 bytes (arm64 49,325,639 and amd64 49,168,064). Allow additional space for the window's Python environment and the imported Docker image. See the manifests for exact image sizes. |
| The Times New Roman font | Installed on every Mac and Windows computer. On Linux install it (for example the `ttf-mscorefonts-installer` package); without it the window uses another font and says so in the command window. |

## Which engine archive is used

The `engine/` folder carries two copies of the same engine:

- `quam-edu-2.2.1-arm64.tar.gz` for Apple Silicon Macs (M1 to M4) and other ARM computers;
- `quam-edu-2.2.1-amd64.tar.gz` for Intel and AMD computers: Windows PCs, Intel Macs, most Linux machines.

The launcher picks the right one automatically from the computer's architecture. Both are core-profile images built from the same source and carry the same source digest; only the processor type differs. The full solver profile is not shipped in 2.2.1.

## Mac

1. Install Docker Desktop and open it. Wait until its whale icon in the menu bar stops animating and the dashboard says the engine is running.
2. In Finder, double-click `Open Lab (Mac).command`.
   - If macOS refuses because the file is "from an unidentified developer" (this happens to files that arrived by download or e-mail), right-click it, choose **Open**, and confirm with **Open**. macOS remembers the choice.
   - If double-clicking does nothing, open Terminal, drag the folder onto the Terminal window after typing `cd ` (with the space), press Return, and run `./run_lab.sh`.
3. The first time, a Terminal window shows the setup:
   ```
   First run: creating the lab window's Python environment in /Users/<you>/.cyber-physical-lab/venv
   (uses .../python3.12 3.12.14; downloads Qt once, about 150 MB)
   Qt for Python 6.11.2 installed.
   Opening the lab window. The first start imports the engine image into Docker (about a minute).
   ```
4. The sign-in window opens first. A student types their name and student ID and presses **Sign in**. The lab window then opens with a progress page ("Checking Docker...", "Checking the course pack...", "Importing ...", "Starting the lab engine..."). When it says the engine is ready, the full window appears with the Labs tree on the left.
5. Keep the Terminal window open while you work. Closing the lab window stops the engine container.

## Windows

1. Install Docker Desktop and start it. If it asks to enable WSL 2 or virtualization, follow its instructions (this may need a restart and administrator rights).
2. Install Python from python.org (3.12 is recommended; 3.10 to 3.13 work) and tick **Add python.exe to PATH** on the first installer page.
3. Double-click `run_lab.bat`. The first run creates the window's environment in `%LOCALAPPDATA%\CyberPhysicalLab\venv` and installs Qt for Python, then opens the lab.

`run_lab.bat` mirrors `run_lab.sh` but **has not been run on a Windows computer yet**. It has the modes `check`, `stop`, `progress` and `students` (the same as `run_lab.sh`, described in the next section), but **no `setup` and no `verify` mode**: any other word after `run_lab.bat` is refused, and the Python environment is created automatically the first time. Tested on Apple Silicon Macs. Intel Macs, Windows 10/11 and Linux are expected to work but have not been tested yet. If something fails on Windows, the error text from the console window is the most useful thing to send back.

## Linux

Install Docker Engine or Docker Desktop and make sure your user can run `docker` without `sudo`. Install Python 3.9 to 3.14 (3.12 recommended) with the `venv` module (on Debian and Ubuntu: `sudo apt install python3-venv`). Then run `./run_lab.sh` from this folder. Qt on Linux may also need a few system libraries (for example `libxcb-cursor0` on Ubuntu); if the window fails to open, the error names the missing library.

## The launcher script in more detail

`run_lab.sh` has these modes:

| Command | What it does |
|---|---|
| `./run_lab.sh` | Sets up the window's Python environment if it is missing, checks Docker, then opens the window |
| `./run_lab.sh setup` | Only creates the Python environment and installs Qt |
| `./run_lab.sh check` | Starts the engine without the window, runs one known experiment (BB84 key rate at 5 % error) and stops it. A healthy 2.2.1 engine prints a line starting `ok:` |
| `./run_lab.sh verify` | Checks every file in `engine/` against `engine/SHA256SUMS` |
| `./run_lab.sh stop` | Removes any lab engine container left running (for example after a crash) |
| `./run_lab.sh progress` | Asks for a student ID and prints that record's saved runs, quiz attempts and completed labs |
| `./run_lab.sh students` | Lists the students who have a record on this computer: ID, name and record folder |

The window's Python environment is kept **outside** this folder (`~/.cyber-physical-lab/venv` on Mac and Linux), so the folder itself is never modified by running it and can be copied or sent on as it is. Set `CPS_LAB_ENV` to put the environment somewhere else.

Two environment variables connect the window to this folder, and the scripts set both: `QUAM_EDU_PACK` points at `engine/`, and `PYTHONPATH` points at `app/`. To keep the records somewhere other than the default data folder, set `CPS_LAB_DATA`: `run_lab.sh` passes it to the window (as `QUAM_LAB_DATA`) and to the commands above. `run_lab.bat` does the same: it reads `CPS_LAB_DATA` before it looks at the mode, so the window and the `progress` and `students` commands all use that folder (Windows: set it with `set CPS_LAB_DATA=C:\path` in the same console window before running the script).

## What happens on the first start

1. The launcher confirms that Docker is installed, running, and pointed at this computer (it refuses a remote Docker endpoint).
2. It checks every file in `engine/` against `SHA256SUMS`. A changed, missing or extra file stops the start with a message naming the file.
3. It checks the engine archive against its own `.sha256` file and its manifest.
4. If Docker does not already hold an image with exactly the manifest's image ID and architecture, it imports the archive (`docker load`). An image with the right name but different contents is removed and replaced.
5. It starts a container with a random local port and a random session token, waits for it to answer, and then confirms that the running container is the verified image, has a read-only file system and no mounted folders, and reports the expected engine version and source digest.

On the development Mac the whole sequence took under 4 seconds with Docker's base layers already cached. On a fresh machine allow a minute or two for the first import.

## Where things end up on your computer

| What | Where |
|---|---|
| The window's Python environment | `~/.cyber-physical-lab/venv` (Windows: `%LOCALAPPDATA%\CyberPhysicalLab\venv`) |
| Student work (the data folder) | `~/Library/Application Support/QuAM Lab/` on Mac, `%APPDATA%\QuAM Lab\` on Windows, `~/.local/share/quam-lab/` on Linux. Override with `QUAM_LAB_DATA`. Each student has a folder of their own inside it (`students/<student ID>-<hash>/`), and the text size and appearance choices are in `settings.json` at the top. Document 03 lists everything in it |
| Engine session file (port and token of the running engine) | `~/.quam-edu/session.json`, readable only by you, removed when the engine stops |
| The engine image | Inside Docker, tagged `quam-edu:2.2.1-arm64` or `quam-edu:2.2.1-amd64`. Earlier images can remain installed separately |

## Uninstalling

1. Close the lab window, or run `./run_lab.sh stop`.
2. Remove this release's image: `docker rmi quam-edu:2.2.1-arm64` (or `-amd64`). Leave any older image in place if another course folder still uses it.
3. Delete `~/.cyber-physical-lab` (the window's environment) and `~/.quam-edu`.
4. If you want to remove saved work as well (every student's records, run history and the appearance settings), delete the data folder listed above.
5. Delete this folder.

## Troubleshooting

| What you see | What to do |
|---|---|
| "Docker is not installed" | Install Docker Desktop, then open a new Terminal window so the `docker` command is found. |
| "Docker is installed but not running" | Open Docker Desktop and wait until it says it is running. |
| "Docker is pointed at a non-local endpoint" | Your Docker context or `DOCKER_HOST` points at another machine. Run `docker context use default`, or unset `DOCKER_HOST`. |
| "This course pack has been changed or is incomplete" | A file in `engine/` was edited, removed or added (a stray `.DS_Store` is ignored, other extra files are not). Replace `engine/` with a fresh copy. `./run_lab.sh verify` lists the problem files. |
| "The engine archive is damaged (checksum mismatch)" | The archive was corrupted in transfer. Copy it again. |
| "The engine did not start in 30 seconds" | Quit other heavy programs, make sure Docker Desktop has at least 2 GB of memory (Settings, Resources), then try again. The message includes the last lines of the engine's log. |
| "No suitable Python found" (Mac and Linux) | Install Python 3.12 from python.org and run the script again. |
| "Python was not found" (Windows) | Install Python 3.10 to 3.13 (3.12 recommended) from python.org, tick **Add python.exe to PATH**, and run `run_lab.bat` again. |
| The window opens but an experiment says it is unavailable | The lesson pack asks for something the engine does not provide. This should not happen with the files as shipped; it means `app/` and `engine/` come from different versions. |
| A run says "the lab engine sent a result this window does not understand" | Same cause as above: mismatched window and engine. Use the folder as shipped. |
| An engine container keeps running after a crash | `./run_lab.sh stop`. The launcher only ever touches containers labelled `quam-edu=1`. |
