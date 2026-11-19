#!/usr/bin/env bash
# Decode DJI Fly flight records (DJIFlightRecord_*.txt) to JSON "frames" files
# with the open-source Rust tool dji-log-parser (https://github.com/lvauvillier/dji-log-parser).
#
# Usage:
#   export DJI_API_KEY=...           # DJI developer "SDK key"; required for log versions >= 13
#   scripts/decode_dji_log.sh path/to/DJIFlightRecord_2025-05-01_[10-00-00].txt [more logs...]
#
# Output: data/raw/<log name>.json (git-ignored; never commit logs or keychains).
# Override the output directory with OUT_DIR=..., the binary with DJI_LOG_BIN=...
# Add --csv by setting WITH_CSV=1 (writes data/raw/<log name>.csv next to the JSON).
#
# The key is read from the environment only and is passed to the CLI as
# `--api-key` (the tool offers no other way); it is never printed or stored by
# this script. Note that command-line arguments are visible to other local users
# via `ps` while the tool runs.
#
# Install the CLI (no cargo needed): download the binary of the latest release from
# https://github.com/lvauvillier/dji-log-parser/releases and put `dji-log` on PATH.
set -euo pipefail

BIN="${DJI_LOG_BIN:-dji-log}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/data/raw}"

if [ "$#" -lt 1 ]; then
  echo "usage: $0 DJIFlightRecord_*.txt [...]" >&2
  exit 2
fi
if ! command -v "$BIN" >/dev/null 2>&1; then
  echo "error: '$BIN' not found. Install dji-log-parser's CLI (see header of this script)." >&2
  exit 127
fi

mkdir -p "$OUT_DIR"
status=0
for log in "$@"; do
  if [ ! -f "$log" ]; then
    echo "skip: $log (not a file)" >&2
    status=1
    continue
  fi
  name="$(basename "$log")"
  name="${name%.txt}"
  out="$OUT_DIR/$name.json"
  args=(--output "$out")
  if [ "${WITH_CSV:-0}" = "1" ]; then
    args+=(--csv "$OUT_DIR/$name.csv")
  fi
  if [ -n "${DJI_API_KEY:-}" ]; then
    args+=(--api-key "$DJI_API_KEY")
  fi
  echo "decoding $name -> ${out#"$ROOT"/}"
  # The CLI panics ("API Key is required for version 13 and above") for v13+ logs without a key.
  if ! "$BIN" "${args[@]}" "$log"; then
    echo "error: failed to decode $log (v13+ logs need DJI_API_KEY; check the key and network)" >&2
    status=1
  fi
done
exit "$status"
