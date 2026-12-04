#!/bin/bash
# usage: g.sh pattern  -> print matching FINDINGS lines in full
grep -n -F -- "$1" /home/corey/wksp/stable_lyap_filters/docs/FINDINGS.md | cut -c1-${2:-6000}
