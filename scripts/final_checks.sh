#!/usr/bin/env bash
# After all runs: test accuracy of every run, then the validation suite (without the Ray tests).
# usage: final_checks.sh <gpu>
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=$1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${PY:-$HOME/.conda/envs/myenv/bin/python}
$PY -m fedl.evaluate --all
$PY -m fedl.validate --tests gd_equiv subset_gd manual_grad invariants laplace clip_bias b_zero \
    order_sensitivity overfit_one_client reid_attack dup_leak
echo FINAL CHECKS DONE
