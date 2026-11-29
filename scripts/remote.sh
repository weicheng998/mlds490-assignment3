#!/usr/bin/env bash
# Start a command detached (setsid + nohup) on deepdish<N>; no argument may contain spaces.
# usage: scripts/remote.sh <host number 1-5> <log name> <command> [args...]
#   e.g. SHARD0=8 NTOTAL=24 is passed with:  scripts/remote.sh 2 grid_d2 env SHARD0=8 NTOTAL=24 bash scripts/run_group.sh 0,1,2,3 2 grid central
N=$1; L=$2; shift 2
ssh kgh4513@mlds-deepdish$N.ads.northwestern.edu "cd ~/mlds_a3 && mkdir -p logs && (setsid nohup $* > logs/$L.out 2>&1 < /dev/null &) ; echo started on deepdish$N: $L"
