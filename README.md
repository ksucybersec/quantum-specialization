# Quantum Specialization
### With Vibe Coding Exercises for Experiential Learning

The Quantum Specialization is a five-unit, 42-module course that takes learners from the mathematical foundations of quantum computing through to real algorithm design. Unit 1 builds the linear algebra toolkit (complex numbers, vector spaces, tensors) needed for everything that follows. Unit 2 introduces qubits, measurement, and multi-qubit entanglement. Unit 3 covers quantum cryptography, including key distribution protocols like BB84 and B92, error correction, and attacks on real implementations. Unit 4 moves into canonical algorithms such as Deutsch-Jozsa, Simon's, Shor's, and Grover's. Unit 5 closes with hands-on circuit design, building oracles and search circuits from first principles. Each module pairs a lecture with a "Vibe Coding" exercise, a quiz, and slides.

The course runs entirely in JupyterLab on Python, using IBM's Qiskit for circuit simulation and execution. It ships as a self-contained Docker image (bundling Qiskit, NumPy, and Matplotlib) published to Docker Hub, so learners need only Docker installed to run every notebook without local setup.

## What's inside the Docker image

- Unit 1 (Modules 1–8): Linear Algebra Basics for Quantum
- Unit 2 (Modules 9–18): Quantum Basics
- Unit 3 (Modules 19–27): Quantum Cryptography
- Unit 4 (Modules 28–35): Quantum Algorithms
- Unit 5 (Modules 36–42): Quantum Circuit Design

Each module has a lecture notebook, Vibe Coding exercises, a final quiz, and a self-assessment quiz. `index.ipynb` is a clickable table of contents with anything missing greyed out, plus a full walkthrough of the learning flow and dependencies.

`Static PDFs/` and `Static PPTs/` hold a PDF and an editable PowerPoint of every lecture, one per module, organized by unit. Solution notebooks are instructor-only and available on request; they're not part of this repo or the Docker image.

## Just want to preview the content?

You don't need Docker (or anything installed) just to look around. Click **`index.ipynb`** right here in the repo (GitHub renders notebooks directly in the browser) and follow the links from there to any module's lecture, Vibe Coding exercises, quiz, PDF, or slide deck. This is read-only: you can read through everything, but code cells won't run and Vibe Coding exercises won't execute. To actually run the notebooks interactively, use the Docker setup below.

## 1. Install Docker

- **Windows / Mac:** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and make sure it's running (you'll see its icon in your menu bar / system tray).
- **Linux:** install [Docker Engine](https://docs.docker.com/engine/install/).

Confirm it's working: open a terminal (PowerShell on Windows) and run:

```bash
docker --version
```

You should see a version number, not an error.

## 2. Pull and run the image

```bash
docker run -p 8888:8888 --name quantum-specialization ksucyber/quantum-specialization:latest
```

The first time you run this, Docker downloads the image (a few GB, since it bundles JupyterLab, the full Qiskit stack, and every module's lecture PDF and slide deck, so this can take a few minutes on a normal connection). Every run after that starts in a couple of seconds.

## 3. Open it

Wait for a line in your terminal that looks like:

```
quantum-specialization | ... Jupyter Server ... is running at:
quantum-specialization | http://127.0.0.1:8888/lab
```

Then open your browser to:

```
http://localhost:8888/lab
```

In the JupyterLab file browser on the left, open **`index.ipynb`**, the table of contents, with a clickable link to every module's lecture, exercises, and quiz notebook.

## 4. Stopping and coming back later

- Stop it: press `Ctrl+C` in the terminal where it's running (or close the terminal).
- Resume the same container later, with everything you saved still in place:

  ```bash
  docker start -a quantum-specialization
  ```
- Avoid `docker rm` on this container unless you deliberately want to wipe your notes and quiz answers and start over.

## Alternative: build it yourself from source

If you'd rather build the image from the repository instead of pulling the pre-built one:

```bash
git clone https://github.com/ksucybersec/quantum-specialization.git
cd quantum-specialization/docker
docker compose up
```

This builds the image locally from the `docker/Dockerfile` and starts it the same way. It's slower the first time (it has to install Qiskit from scratch) but useful if you want to inspect or modify the Dockerfile yourself.

## Troubleshooting

**"port is already allocated"**: something else on your machine is using port 8888. Run with a different port mapping instead, e.g. `docker run -p 8889:8888 ...`, and browse to `http://localhost:8889/lab`.

**"Cannot connect to the Docker daemon"**: Docker Desktop (or the Docker Engine service on Linux) isn't running yet. Start it and try again.

**The pull/build seems stuck**: the first pull is downloading several GB (the Jupyter base image plus Qiskit). Check your connection; Docker resumes/caches completed layers, so retrying doesn't waste the progress you already made.

**Want a clean slate?**

```bash
docker rm -f quantum-specialization
docker rmi ksucyber/quantum-specialization:latest
docker run -p 8888:8888 --name quantum-specialization ksucyber/quantum-specialization:latest
```

This discards any notes or quiz answers you've saved inside the container and pulls the current published image fresh.

## Security note

The container runs JupyterLab with no login token by default, but it's only reachable from `localhost` unless you deliberately expose the port further. If you want a token anyway:

```bash
docker run -p 8888:8888 -e JUPYTER_TOKEN=mysecret ksucyber/quantum-specialization:latest
```

then visit `http://localhost:8888/lab?token=mysecret`.

## Structure

```
Quantum Specialization/
├── index.ipynb
├── Unit 01 - Linear Algebra Basics for Quantum/  … Unit 05 - Quantum Circuit Design/
├── Static PDFs/     ← PDF export per module, by unit
├── Static PPTs/     ← editable .pptx per module, by unit
└── docker/          ← Dockerfile, docker-compose.yml, requirements.txt
```

Units 4 and 5 also keep unit-level `images/` and `lib/` folders their notebooks load from; leave those in place.
