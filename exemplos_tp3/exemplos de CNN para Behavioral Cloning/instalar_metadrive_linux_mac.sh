#!/usr/bin/env bash
# Execute na pasta VSCode com Python 3.11 disponível.
set -e
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m metadrive.pull_asset
python verificar_ambiente.py
