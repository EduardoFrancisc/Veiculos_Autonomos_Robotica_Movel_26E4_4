#!/usr/bin/env bash
# Execute na pasta VSCode com Python 3.10 instalado.
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
