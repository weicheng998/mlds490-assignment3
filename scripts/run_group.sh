#!/usr/bin/env bash
# Run experiment group(s) as parallel shards on one host.
# usage: run_group.sh <gpu ids, comma separated> <procs per gpu> <group> [group ...]
#   e.g. run_group.sh 0,1,2,3 2 grid central
#   env SHARD0 / NTOTAL let several hosts split one group (defaults: this host does all shards).
# Every process sees ONE GPU (CUDA_VISIBLE_DEVICES). The MLP is tiny, so a few processes share a card.
# Resumable: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
IFS=, read -ra GPUS <<< "$1"; P=$2; shift 2
N=$(( ${#GPUS[@]} * P )); SHARD0=${SHARD0:-0}; NTOTAL=${NTOTAL:-$N}
PY=${PY:-$HOME/.conda/envs/myenv/bin/python}
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p logs
TAG=$(echo "$@" | tr ' ' '_')
i=0
for g in "${GPUS[@]}"; do
  for p in $(seq 1 $P); do
    s=$((SHARD0 + i))
    CUDA_VISIBLE_DEVICES=$g $PY -m fedl.sweep --group "$@" --shard $s --nshards $NTOTAL \
      > logs/${TAG}_$(hostname -s)_shard${s}.log 2>&1 &
    i=$((i+1))
  done
done
wait
echo "GROUP DONE: $* (shards $SHARD0..$((SHARD0+N-1)) of $NTOTAL) on $(hostname -s)"
