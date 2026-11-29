#!/usr/bin/env bash
# report/part*.md -> report_src.md ; + results/summary.json -> report.md -> report.pdf (pandoc + xelatex)
set -euo pipefail
cd "$(dirname "$0")/.."
cat report/part*.md > report/report_src.md
python3 report/build.py
cd report && pandoc report.md -o report.pdf --pdf-engine=xelatex --resource-path=.:.. 
echo "wrote report/report.pdf"
