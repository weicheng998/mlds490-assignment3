#!/usr/bin/env bash
# Push code (and data, once) to deepdish. Never touches remote results/, checkpoints/ or logs/.
cd "$(dirname "$0")/.."
H=${DEEPDISH_HOST:-kgh4513@mlds-deepdish3.ads.northwestern.edu}
rsync -az --exclude .venv --exclude checkpoints --exclude .git --exclude results --exclude logs \
  --exclude __pycache__ --exclude report --exclude '*.pdf' --exclude .DS_Store ./ "$H":~/mlds_a3/
