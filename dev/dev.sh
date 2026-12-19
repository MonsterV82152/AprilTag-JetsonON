#!/usr/bin/env bash
# Run a command (or an interactive shell) inside the CUDA dev container,
# with the repo mounted at /work.
set -euo pipefail
cd "$(dirname "$0")"

if [ "$#" -eq 0 ]; then
  exec docker compose run --rm dev bash
else
  exec docker compose run --rm dev "$@"
fi
