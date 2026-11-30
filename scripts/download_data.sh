#!/usr/bin/env bash
# Download the three benchmarks into ./data (run from the repo root).
#   bash scripts/download_data.sh            # PlantVillage (raw/color only) + PlantDoc
#   bash scripts/download_data.sh plantdoc   # only one of them
# Apple Leaf Disease is the Apple___* subset of PlantVillage (see configs/apple.yaml).
set -euo pipefail
DATA_DIR="${DATA_DIR:-data}"
mkdir -p "$DATA_DIR"
what="${1:-all}"

if [[ "$what" == "all" || "$what" == "plantvillage" || "$what" == "apple" ]]; then
  if [[ ! -d "$DATA_DIR/PlantVillage-Dataset/raw/color" ]]; then
    echo ">> PlantVillage (sparse checkout of raw/color, ~1 GB)"
    git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset "$DATA_DIR/PlantVillage-Dataset"
    git -C "$DATA_DIR/PlantVillage-Dataset" sparse-checkout set raw/color
  fi
  echo "   classes: $(ls "$DATA_DIR/PlantVillage-Dataset/raw/color" | wc -l)  (expected 38)"
fi

if [[ "$what" == "all" || "$what" == "plantdoc" ]]; then
  if [[ ! -d "$DATA_DIR/PlantDoc-Dataset/train" ]]; then
    echo ">> PlantDoc"
    git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset "$DATA_DIR/PlantDoc-Dataset"
  fi
  echo "   train classes: $(ls "$DATA_DIR/PlantDoc-Dataset/train" | wc -l), test classes: $(ls "$DATA_DIR/PlantDoc-Dataset/test" | wc -l)"
fi

echo "Done. Check the splits with: python scripts/prepare_data.py --config configs/<dataset>.yaml --verify"
