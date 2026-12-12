#!/bin/sh
# Start Dreamloop, then open http://127.0.0.1:8377
cd "$(dirname "$0")" && exec .venv/bin/python server.py
