#!/usr/bin/env bash
# Pull results and logs (small) from deepdish. Checkpoints only on request (SYNC_CKPT=1).
cd "$(dirname "$0")/.."
H=${DEEPDISH_HOST:-kgh4513@mlds-deepdish3.ads.northwestern.edu}
rsync -az "$H":~/mlds_a3/results/ results/
rsync -az "$H":~/mlds_a3/logs/ logs/
if [ "${SYNC_CKPT:-0}" = 1 ]; then rsync -az "$H":~/mlds_a3/checkpoints/ checkpoints/; fi
