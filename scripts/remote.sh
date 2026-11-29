#!/usr/bin/env bash
# Start a command detached on a deepdish host:  scripts/remote.sh <host number> <logname> <command...>
H=kgh4513@mlds-deepdish$1.ads.northwestern.edu; L=$2; shift 2
ssh "$H" "cd ~/mlds_a3 && mkdir -p logs && setsid nohup bash -c '$*' > logs/$L.out 2>&1 < /dev/null & echo started on deepdish$1: $L"
