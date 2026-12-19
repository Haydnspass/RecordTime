#!/usr/bin/env bash
# Launch one managed job per (lookahead, model size): they run in parallel on
# separate rented GPUs. Usage: sky/sweep.sh [image sha]
set -euo pipefail
sha="${1:-$(git rev-parse HEAD)}"
for lookahead in 0 3 6; do
  for hidden in 128 256; do
    run="sweep-la${lookahead}-h${hidden}"
    sky jobs launch -y -n "$run" sky/train.yaml \
      --env RUN="$run" --env SHA="$sha" --env LOOKAHEAD="$lookahead" \
      --env EXTRA_ARGS="--hidden $hidden" &
  done
done
wait
sky jobs queue
