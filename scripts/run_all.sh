#!/usr/bin/env bash
# Full paper pipeline. Each stage writes to runs/<dataset>/... ; stages can be run separately:
#   bash scripts/run_all.sh                 # everything
#   STAGES="train profile" bash scripts/run_all.sh
#   EXTRA="data.root=/kaggle/input/pv/raw/color" bash scripts/run_all.sh   # extra --set overrides
#
# Rough cost on a P100 (PlantVillage, 15 epochs, batch 8): ~2.6 h per IMHA training run.
# ablation = 5 runs, sensitivity = 14 runs, multiseed = 5 (or 10 with a comparison) runs.
set -euo pipefail
PY="${PY:-python}"
STAGES="${STAGES:-train baselines ablation sensitivity multiseed profile}"
EXTRA="${EXTRA:-}"
set_args() { if [[ -n "$EXTRA" ]]; then echo "--set $EXTRA"; fi; }

has() { [[ " $STAGES " == *" $1 "* ]]; }

if has train; then
  for ds in plantvillage plantdoc apple; do
    $PY scripts/train.py --config configs/$ds.yaml $(set_args)
  done
fi

if has baselines; then   # hard-class comparison (Table 3)
  for arch in DenseNet201 ResNet50 ConvNeXtTiny; do
    $PY scripts/train.py --config configs/plantvillage.yaml \
      --set model.name=torchvision model.torchvision.arch=$arch output.run_name=$arch $EXTRA
  done
fi

if has ablation; then    # Table 1
  $PY scripts/ablation.py --config configs/plantvillage.yaml $(set_args)
fi

if has sensitivity; then # Fig. 5
  $PY scripts/sensitivity.py --config configs/plantvillage.yaml $(set_args)
fi

if has multiseed; then   # Table 5
  $PY scripts/multiseed.py --config configs/plantvillage.yaml --seeds 0 1 2 3 4 $(set_args)
fi

if has profile; then     # Table 4
  mkdir -p runs
  $PY scripts/profile_model.py --config configs/plantvillage.yaml --num-classes 38 --out runs/profile_plantvillage.csv
fi
