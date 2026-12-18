#!/bin/sh
# Builds the paper: numbers, tables and figures from results/*.json, then pdflatex + bibtex.
set -e
cd "$(dirname "$0")"
python make.py
pdflatex -interaction=nonstopmode -halt-on-error queuesim.tex > /dev/null
bibtex queuesim > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error queuesim.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error queuesim.tex > /dev/null
if grep -E "undefined|Overfull" queuesim.log; then exit 1; fi
grep "Output written" queuesim.log
