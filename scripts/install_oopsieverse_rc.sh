#!/bin/bash
# OopsieVerse RoboCasa half in a plain venv (no conda on this machine); mirrors the repo's install.py --robocasa
set -e
cd /home/corey/wksp/oopsieverse
export PYTHONNOUSERSITE=1
[ -d repo ] || git clone -q https://github.com/UT-Austin-RobIn/oopsieverse repo
[ -d venv ] || uv venv -q --python 3.10 --seed venv
PY=$(pwd)/venv/bin/python
$PY -m pip install -q --upgrade pip wheel
cd repo; mkdir -p externals
[ -d externals/robosuite ] || { git clone -q https://github.com/ARISE-Initiative/robosuite externals/robosuite; (cd externals/robosuite && git checkout -q aaa8b9b); }
[ -d externals/robocasa ] || { git clone -q https://github.com/robocasa/robocasa externals/robocasa; (cd externals/robocasa && git checkout -q 97a4060); }
sed -i 's/"numba==0.61.2"/"numba>=0.61.2"/' externals/robocasa/setup.py
$PY -m pip install -q -e externals/robosuite
$PY -m pip install -q -e externals/robocasa
$PY -m pip install -q -e .
$PY -m pip install -q huggingface_hub h5py imageio imageio-ffmpeg
echo "PIP DONE $(date)"
(cd externals/robocasa && yes y | $PY robocasa/scripts/download_kitchen_assets.py && $PY robocasa/scripts/setup_macros.py)
echo "ASSETS DONE $(date)"
$PY scripts/download_demos.py --sim robocasa
echo "DEMOS DONE $(date)"
