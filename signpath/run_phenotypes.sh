#!/usr/bin/env sh
# Run signpath for the three phenotype readout nodes (Proliferation, Apoptosis, Autop_digestion)
# on Autophagy_and_apoptosis_Sept26.bnet and save each result to results/.

set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL="$REPO_ROOT/model/autophagy_september26/Autophagy_and_apoptosis_Sept26.bnet"
OUT_DIR="$REPO_ROOT/results"
BIN="$SCRIPT_DIR/signpath"

if [ ! -x "$BIN" ]; then
    echo "Building signpath binary..."
    (cd "$SCRIPT_DIR" && go build -o signpath .)
fi

mkdir -p "$OUT_DIR"

for TARGET in Proliferation Apoptosis Autop_digestion; do
    LOWER_TARGET="$(printf '%s' "$TARGET" | tr '[:upper:]' '[:lower:]')"
    OUT_CSV="$OUT_DIR/signpath_sept26_${LOWER_TARGET}.csv"
    "$BIN" -model "$MODEL" -target "$TARGET" -output "$OUT_CSV"
    echo "Saved $TARGET -> $OUT_CSV"
done
