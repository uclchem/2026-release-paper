#!/usr/bin/env bash
set -e
DEST="$(dirname "$0")/neath_example_data_250430.out"
if [ -f "$DEST" ]; then
    echo "$(basename $DEST) already exists, skipping."
else
    echo "Downloading $(basename $DEST)..."
    curl -L "https://raw.githubusercontent.com/fpriestley/neath/8dc6a1f49a3dba8d0ea7ae528d4f2753975a8c47/data/neath_example_data.out" -o "$DEST"
    echo "Done."
fi
