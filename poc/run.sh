#!/usr/bin/env bash
# Run the multi-frame super-resolution proof of concept.
set -euo pipefail
cd "$(dirname "$0")/.."
exec ./.venv/bin/python poc/superres_poc.py "$@"