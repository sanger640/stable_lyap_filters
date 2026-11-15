#!/bin/bash
cd /home/corey/wksp/stable_lyap_filters; export PNP_VARY=1; PY=/home/corey/wksp/dp_venv/bin/python
$PY eval/pnp_sdata.py data && $PY eval/pnp_sdata.py dec playv && $PY eval/pnp_sdata.py dec gatev && echo SDATA_DONE
