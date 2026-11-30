# IMHA: Entropy-Guided Iterative Multi-Head Interaction for Fine-Grained Plant Disease Detection

**Accepted at CVIP 2026.** Official TensorFlow/Keras implementation.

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
pip install -r requirements.txt
bash scripts/download_data.sh     # PlantVillage + PlantDoc into ./data (Apple = PlantVillage Apple___* classes)
```

On Windows, create the virtual environment at a short path such as `C:\venvs\imha`, or TensorFlow fails to import because of its long file paths.

## Train

```bash
python scripts/train.py --config configs/plantvillage.yaml
python scripts/train.py --config configs/plantdoc.yaml
python scripts/train.py --config configs/apple.yaml
```

Override any config key with `--set`, e.g. `--set data.root=/kaggle/input/... train.epochs=25`.
Each run saves its checkpoints, metrics, confusion matrix, ROC curve and training curves to `runs/<dataset>/`.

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

## Citation

```bibtex
@inproceedings{divakar2026imha,
  title     = {IMHA: Entropy-Guided Iterative Multi-Head Interaction for Fine-Grained Plant Disease Detection},
  author    = {Divakar, Subham and Priyadarshini, Rojalina},
  booktitle = {International Conference on Computer Vision and Image Processing (CVIP)},
  year      = {2026}
}
```
