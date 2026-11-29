#!/usr/bin/env bash
# Ray validation (run on the host of the Ray run, after it finished; uses the local-disk env).
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=$1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${PY:-/tmp/kgh4513/myenv/bin/python}
$PY -m fedl.evaluate --run ray_C0.04_s0 seq_C0.04_s0
$PY -m fedl.validate --tests ray_equiv ray_full_equiv
echo RAY CHECKS DONE
