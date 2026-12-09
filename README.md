# IMHA: Entropy-Guided Iterative Multi-Head Interaction for Fine-Grained Plant Disease Detection

**Accepted at CVIP 2026.** Official PyTorch implementation. The paper's results were produced with
the original TensorFlow/Keras notebook; that version of this repo is kept under the
[`tf-v1.0`](https://github.com/shubham10divakar/IMHA---Interacting-multihead-attention---CVIP-2026/tree/tf-v1.0) tag.

IMHA coordinates attention heads with entropy-guided token weighting, gated iterative refinement and
a diversity loss, so the heads focus on different regions instead of the same one.

<p align="center"><img src="assets/figures/fig1_imha_overall.png" width="850"></p>

| Dataset | Accuracy | Macro-F1 |
|---|---|---|
| PlantVillage (38 classes) | 99.61 % | 99.31 % |
| PlantDoc (27 classes) | 95.60 % | – |
| Apple Leaf Disease (4 classes) | 98.30 % | – |

## Setup

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # GPU build (skip for CPU)
pip install -r requirements.txt
bash scripts/download_data.sh     # PlantVillage + PlantDoc into ./data (Apple = PlantVillage Apple___* classes)
```

The CUDA build also works on native Windows. If the repo lives in a deep folder, create the
virtual environment at a short path (e.g. `C:\venvs\imha`), because Windows limits file paths to 260 characters.

## Train

Dataset locations are set by `data.root` in `configs/plantvillage.yaml`, `configs/plantdoc.yaml` and
`configs/apple.yaml`. Edit those once for your machine. Each command trains one dataset and evaluates
the best checkpoint on its test split:

```bash
# PlantVillage (38 classes, 15 epochs)
python scripts/train.py --config configs/plantvillage.yaml

# PlantDoc (27 classes, up to 60 epochs, early stopping)
python scripts/train.py --config configs/plantdoc.yaml

# Apple Leaf Disease (4 classes, up to 40 epochs, early stopping)
python scripts/train.py --config configs/apple.yaml
```

If a run is interrupted, run the same command again and it resumes after the last completed epoch.
This also works for the ablation, sensitivity and multi-seed studies. Use `--no-resume` to start fresh.

Override any config key with `--set`, e.g. `--set train.epochs=25 data.batch_size=16 train.amp=true`.
To use an ImageNet-pretrained backbone instead of the paper's CNN (trained from scratch), add
`--set model.backbone.arch=ResNet50` to any of the commands above. The other options are ResNet18/34/101,
DenseNet121/169/201, MobileNetV2, EfficientNetB0 and ConvNeXtTiny/Small. Add `model.backbone.trainable=false` to freeze the backbone.
Each run saves `test_metrics.json`, checkpoints, the confusion matrix, the ROC curve and training curves to `runs/<dataset>/imha-full_<timestamp>/`.
Our trained runs (checkpoints, metrics, plots) are on Hugging Face: <https://huggingface.co/sdmlai/imha-cvip-2026-runs> (private).

## Kaggle

- Original notebook (paper results, Tesla P100): <https://www.kaggle.com/code/shubhamdivakar/imha-cvip-2026>, also in `notebooks/imha-cvip-2026-kaggle.ipynb`.
- PlantVillage on Kaggle: [`shubhamdivakar/plantvillagefulldataset`](https://www.kaggle.com/datasets/shubhamdivakar/plantvillagefulldataset).
- To run this repo on Kaggle, enable a GPU and internet in the notebook settings, then:

```bash
!git clone https://github.com/shubham10divakar/IMHA---Interacting-multihead-attention---CVIP-2026.git imha
%cd imha

# PlantVillage
!python scripts/train.py --config configs/plantvillage.yaml --set data.root=/kaggle/input/datasets/shubhamdivakar/plantvillagefulldataset/PlantVillage-Dataset-master/raw/color output.dir=/kaggle/working/runs

# PlantDoc (data.root = the folder that contains train/ and test/)
!python scripts/train.py --config configs/plantdoc.yaml --set data.root=/kaggle/input/<plantdoc-dataset>/PlantDoc-Dataset output.dir=/kaggle/working/runs

# Apple (uses the Apple___* classes from the same PlantVillage folder)
!python scripts/train.py --config configs/apple.yaml --set data.root=/kaggle/input/datasets/shubhamdivakar/plantvillagefulldataset/PlantVillage-Dataset-master/raw/color output.dir=/kaggle/working/runs
```

`notebooks/kaggle_runner.ipynb` has the same steps as notebook cells.

## More

```bash
python scripts/evaluate.py            --run <run_dir>
python scripts/predict.py             --run <run_dir> leaf.jpg
python scripts/visualize_attention.py --run <run_dir>
python scripts/ablation.py            --config configs/plantvillage.yaml
python scripts/sensitivity.py         --config configs/plantvillage.yaml
python scripts/multiseed.py           --config configs/plantvillage.yaml --seeds 0 1 2 3 4
python scripts/profile_model.py       --config configs/plantvillage.yaml
```

## License

The code is released under the [MIT License](LICENSE). The datasets keep their own licenses; see the PlantVillage and PlantDoc repositories.

## Citation

```bibtex
@inproceedings{divakar2026imha,
  title     = {IMHA: Entropy-Guided Iterative Multi-Head Interaction for Fine-Grained Plant Disease Detection},
  author    = {Divakar, Subham and Priyadarshini, Rojalina},
  booktitle = {International Conference on Computer Vision and Image Processing (CVIP)},
  year      = {2026}
}
```
