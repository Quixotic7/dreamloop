#!/bin/sh
# One-time setup: make the Python environment and download the models (about 2 GB).
# Needs uv (https://docs.astral.sh/uv/) and ffmpeg. If uv picks a broken Python,
# name one:  UV_PYTHON=/opt/homebrew/bin/python3.12 ./setup.sh
set -e
cd "$(dirname "$0")"
uv sync
.venv/bin/python fetch_models.py
echo "Done. Start it with ./run.sh and open http://127.0.0.1:8377"
