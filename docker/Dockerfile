# Quantum Specialization: student course container
#
# Base: jupyter/scipy-notebook already ships JupyterLab, numpy, matplotlib,
# ipywidgets, and a non-root "jovyan" user with a proper Jupyter environment.
# We add qiskit/qiskit-aer on top and bake in the course content. Edits
# students make persist in the container's writable layer across
# stop/start/restart (see README.md's "Stopping and restarting" section).

FROM quay.io/jupyter/scipy-notebook:python-3.11

LABEL org.opencontainers.image.title="Quantum Specialization: Course Container"
LABEL org.opencontainers.image.description="Self-contained JupyterLab environment for the Quantum Specialization (Units 1-5, all 42 modules; module 27 is lecture-only, all others have full companion sets)."

USER root

# Install the qiskit stack and any extra Python deps the course notebooks need.
# (Build context is the repo root, per docker-compose.yml's `context: ..`,
# so this Dockerfile, which lives in docker/, refers to docker/requirements.txt.)
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

# Copy the course content into the default JupyterLab working directory.
# (.dockerignore, at the repo root, excludes the docker/ and
# supporting_files/ folders, README.md, and other non-course files, so
# only course material ends up in the image.)
# NOTE: the destination path intentionally uses hyphens, not the on-disk
# folder's spaces; container paths are independent of your local folder
# name, and hyphenated paths are simpler to reference from a shell.
COPY --chown=${NB_UID}:${NB_GID} . /home/jovyan/work/Quantum-Specialization/

USER ${NB_UID}

WORKDIR /home/jovyan/work/Quantum-Specialization

# JupyterLab, no token/password by default so `docker run -p 8888:8888` "just works";
# students who want auth can override JUPYTER_TOKEN (see docker-compose.yml / README).
ENV JUPYTER_ENABLE_LAB=yes
CMD ["start-notebook.sh", "--NotebookApp.token=''", "--NotebookApp.password=''"]
