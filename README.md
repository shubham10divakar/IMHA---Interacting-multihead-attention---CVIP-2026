# IMHA: Entropy-Guided Iterative Multi-Head Interaction for Fine-Grained Plant Disease Detection

> 🎉 **Accepted at CVIP 2026** — International Conference on Computer Vision and Image Processing.

Official TensorFlow/Keras implementation of **Interacting Multi-Head Attention (IMHA)**.

> Subham Divakar, Rojalina Priyadarshini — C.V. Raman Global University, Bhubaneswar

IMHA is a spatial-attention diversification framework for fine-grained plant disease classification.
Instead of letting attention heads work independently (and collapse onto the same salient region),
IMHA coordinates them through

1. **entropy-guided, confidence-aware token weighting** — tokens whose local class prediction is
   *certain* receive more attention than tokens that are merely salient;
2. **gated iterative global–local interaction** — the aggregated global descriptor is fed back to
   refine every spatial token for `T` iterations;
3. **orthogonality-based diversity regularisation** — head attention maps are pushed towards
   mutually orthogonal (complementary) spatial regions.

| | Accuracy | Macro-F1 |
|---|---|---|
| PlantVillage (38 classes) | **99.61 %** | **99.31 %** |
| PlantDoc (27 classes, in-the-wild) | **95.60 %** | – |
| Apple Leaf Disease (4 classes) | **98.30 %** | – |

<p align="center"><img src="assets/figures/leafs.jpg" width="520"><br>
<em>Visually overlapping diseases: (a) Corn Cercospora leaf spot, (b) Corn Northern leaf blight,
(c) Tomato early blight, (d) Tomato target spot.</em></p>

---

## Contents
- [Method](#method)
- [Installation](#installation)
- [Datasets](#datasets)
- [Quick start](#quick-start)
- [Full experimental pipeline](#full-experimental-pipeline)
- [Run outputs](#run-outputs)
- [Configuration](#configuration)
- [Results reported in the paper](#results-reported-in-the-paper)
- [Implementation notes](#implementation-notes-notebook--this-repo)
- [Repository layout](#repository-layout)
- [Citation](#citation)

---

## Method

<p align="center"><img src="assets/figures/fig1_imha_overall.png" width="900"><br>
<em>Fig. 1 — Overall architecture: a multi-scale residual-SE backbone extracts spatial tokens that
are refined by iterative entropy-guided multi-head interaction before classification.</em></p>

<p align="center"><img src="assets/figures/fig2_imha_module.png" width="780"><br>
<em>Fig. 2 — The iterative interaction module: multi-head local predictions give entropy-based
confidence maps for adaptive aggregation, followed by gated interaction-based refinement.</em></p>

**Backbone** (`imha/models/backbone.py`, 1.23 M params). Four residual stages with
squeeze-and-excitation (32/64/128/256 channels, strides 2/2/2/1, last stage dilation 2). Stage 2–4
maps are fused at the stage-4 resolution → a 28×28×448 map for a 224×224 input (N = 784 tokens).

**IMHA head** (`imha/models/imha.py`, 0.49 M params). Tokens are L2-normalised and projected to
D = 256. For each iteration `t = 1..T`:

| Step | Equation |
|---|---|
| K token-level classifiers | $p_k^{(t)} = \mathrm{softmax}(W_k h^{(t)})$ |
| Shannon entropy per token | $e_k^{(t)}(n) = -\sum_c p_{k,c}^{(t)}(n)\log p_{k,c}^{(t)}(n)$ |
| Confidence-aware attention | $a_k^{(t)}(n) = \mathrm{softmax}_n\big(-e_k^{(t)}(n)/\tau\big)$ |
| Head aggregation | $z^{(t)} = \frac1K\sum_k\sum_n a_k^{(t)}(n)\,h^{(t)}(n)$ |
| Gated refinement | $h^{(t+1)} = h^{(t)} + \sigma(W_g[h^{(t)};\tilde z^{(t)}])\odot \mathrm{ReLU}(W_f[h^{(t)};\tilde z^{(t)}])$ |

Classification uses $\hat y = W_c z^{(T)}$ and the objective is

$$\mathcal L = \mathcal L_{CE} + \beta\,\mathcal L_{ent} + \lambda\,\mathcal L_{div},\qquad
\mathcal L_{ent} = \textstyle\sum_t \overline{a_k^{(t)}(n)\,e_k^{(t)}(n)},\qquad
\mathcal L_{div} = \big\|\hat A\hat A^\top - I\big\|^2$$

with $\hat A\in\mathbb R^{K\times N}$ the L2-normalised attention maps. Defaults: K = 4, T = 3,
τ = 1.0, β = 0.1, λ = 0.05 (all in `configs/default.yaml`).

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # or: pip install -e ".[dev]"
pytest -q                                                # 26 tests, ~1-2 min on CPU
```

Tested with Python 3.12, TensorFlow 2.20, Keras 3.15.

- **GPU**: use Linux, WSL2 or Kaggle (`pip install "tensorflow[and-cuda]"`). TensorFlow ≥ 2.11 is
  CPU-only on native Windows.
- **Windows path length**: TensorFlow ships files with very deep paths. If the repo lives in a long
  directory, `import tensorflow` fails with `ImportError: cannot import name 'calibration_algorithm'`.
  Create the virtual environment at a short path (e.g. `C:\venvs\imha`) or enable
  [long paths](https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation).

---

## Datasets

```bash
bash scripts/download_data.sh          # PlantVillage (raw/color, sparse checkout) + PlantDoc into ./data
```

| Dataset | Config | Source | Layout used | Split |
|---|---|---|---|---|
| **PlantVillage** — 54,305 images, 38 classes | `configs/plantvillage.yaml` | [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) `raw/color` | `root/<class>/*` | stratified 80/10/10 (`split_seed=42`) |
| **PlantDoc** — 2,598 field images, 27 classes | `configs/plantdoc.yaml` | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) | `root/train`, `root/test` | official test set; 10 % of train → val |
| **Apple Leaf Disease** — 3,171 images, 4 classes | `configs/apple.yaml` | the four `Apple___*` classes of PlantVillage | class filter `^Apple___` | stratified 80/10/10 |

- PlantDoc's `train/` has 28 class folders but `test/` has 27. The config drops the class with no
  test images (`drop_classes_missing_in_test: true`), which gives the 27 classes reported in the paper.
- To use a standalone Apple dataset (one folder per class, or `train/ [valid/] [test/]`), pass
  `--set data.root=<dir> data.layout=auto data.class_filter=null`.
- Any other dataset works the same way. Point `data.root` at a class-per-folder directory, at a
  `train/val/test` tree, or at a CSV manifest (`data.manifest`, with columns `path,label[,split]`).

Check a dataset before training (class counts per split, corrupt files):

```bash
python scripts/prepare_data.py --config configs/plantdoc.yaml --verify
```

---

## Quick start

```bash
# train + evaluate IMHA on each benchmark
python scripts/train.py --config configs/plantvillage.yaml
python scripts/train.py --config configs/plantdoc.yaml
python scripts/train.py --config configs/apple.yaml

# any config key can be overridden from the command line
python scripts/train.py --config configs/plantvillage.yaml \
    --set data.root=/kaggle/input/pv/raw/color train.epochs=25 model.temperature=0.5

# re-evaluate / predict / visualise a finished run
python scripts/evaluate.py --run runs/plantvillage/imha-full_<timestamp>
python scripts/predict.py  --run runs/plantvillage/imha-full_<timestamp> leaf1.jpg leaf2.jpg
python scripts/visualize_attention.py --run runs/plantvillage/imha-full_<timestamp> --n 8
```

**Kaggle**: `notebooks/kaggle_runner.ipynb` runs the same pipeline on Kaggle. Upload this repo as a
dataset, attach the image datasets, then run the cells. The original research notebook is kept
unchanged in `notebooks/imha-cvip-2026-kaggle.ipynb`.

---

## Full experimental pipeline

Each script reproduces one table or figure of the paper. Studies made of several runs first freeze
a single data split (`<study>/split.csv`), so every run is compared on exactly the same images.

| Paper | Command | Output |
|---|---|---|
| Table 2 — main results | `python scripts/train.py --config configs/<dataset>.yaml` | `runs/<dataset>/imha-full_*/summary.json` |
| Table 1 — ablation | `python scripts/ablation.py --config configs/plantvillage.yaml` | `runs/plantvillage/ablation_*/ablation.{csv,md}` |
| Table 3 — hard classes vs CNN baselines | `python scripts/train.py --config configs/plantvillage.yaml --set model.name=keras_app model.keras_app.arch=DenseNet201` (also `ResNet50`, `ConvNeXtTiny`, …) | `test_hard_classes.csv` in each run |
| Table 4 — params & latency | `python scripts/profile_model.py --config configs/plantvillage.yaml` | printed table / `--out file.csv` |
| Fig. 5 — sensitivity to τ, T, K | `python scripts/sensitivity.py --config configs/plantvillage.yaml` | `sensitivity.csv`, `sensitivity_analysis.png` |
| Table 5 — 5 seeds + paired t-test | `python scripts/multiseed.py --config configs/plantvillage.yaml --seeds 0 1 2 3 4 [--compare-config … --compare-set …]` | `multiseed_summary.json` |
| Figs. 3–4 — confusion matrix, macro ROC, curves | produced automatically by every training run | `test_confusion_matrix.png`, `test_macro_roc.png`, `*_curve.png` |

Ablation variants (`model.variant`):

| variant | backbone | multi-head aggregation | entropy weighting + L_ent | iterative (T>1) | L_div |
|---|---|---|---|---|---|
| `baseline` | ✓ (GAP + FC) | | | | |
| `mha` | ✓ | learned token scores, T = 1 | | | |
| `entropy` | ✓ | ✓ | ✓ | | |
| `iterative` | ✓ | ✓ | ✓ | ✓ | |
| `full` | ✓ | ✓ | ✓ | ✓ | ✓ |

To run everything in sequence: `bash scripts/run_all.sh`. You can limit it to some stages
(`STAGES="train profile"`) or pass shared overrides
(`EXTRA="data.root=/path/to/raw/color"`). One PlantVillage training run took about 2.6 h on a P100
(15 epochs, batch 8). The ablation, sensitivity and multi-seed studies are 5, 14 and 5–10 runs.

---

## Run outputs

Every training run writes a self-contained directory `runs/<dataset>/<model>-<variant>_<timestamp>/`:

```
config.yaml                    resolved config (re-load with imha.engine.load_run)
class_names.json  split.csv    label mapping and the exact images used in each split
best.weights.h5  last.weights.h5
history.json  history.csv      loss, accuracy, top3, ent_loss, div_loss per epoch (train + val)
accuracy_curve.png  loss_curve.png
{val,test}_metrics.json        accuracy, macro P/R/F1, weighted F1, top-2/3/5, macro ROC-AUC
{val,test}_classification_report.csv
{val,test}_confusion_matrix.png (+ _counts.png)
{val,test}_macro_roc.png  {val,test}_per_class_f1.png  {val,test}_hard_classes.csv
{val,test}_predictions.npz     y_true + softmax probabilities (for any further analysis)
summary.json                   headline numbers, params, training time
attention/                     (after visualize_attention.py) per-head maps for every iteration
```

---

## Configuration

`configs/default.yaml` documents every option. Dataset configs inherit from it with `_base_`.
The keys you will change most often are:

| key | default | meaning |
|---|---|---|
| `data.root` / `data.layout` | per dataset | dataset location; `auto`, `folder`, `split` or `manifest` |
| `data.split`, `data.split_seed` | 0.8/0.1/0.1, 42 | stratified split. The split seed is separate from the model seed |
| `data.batch_size`, `data.image_size` | 8, 224 | |
| `data.augment` | rotation ±20°, zoom ±20 % | as in the paper; flips, brightness and contrast can be added |
| `model.variant` | `full` | ablation row |
| `model.num_heads` / `num_iterations` / `temperature` | 4 / 3 / 1.0 | K / T / τ |
| `model.beta` / `model.lambda_div` | 0.1 / 0.05 | loss weights |
| `train.epochs` / `train.lr` | 15 / 1e-4 (Adam) | PlantDoc 60, Apple 40 (with early stopping) |
| `train.mixed_precision` | false | entropy and softmax stay in fp32 when it is enabled |
| `seed` | 42 | model initialisation, shuffling and augmentation |

---

## Results reported in the paper

**Comparison with recent methods (Table 2)**

| Dataset | Model | Type | Acc. (%) | F1 (%) |
|---|---|---|---|---|
| PlantVillage | Twin Attention CNN | CNN + Attention | 99.56 | 99.21 |
| | Multi-scale Attention CNN | CNN + Attention | 99.35 | – |
| | ConMamba | SSM | 98.62 | 97.38 |
| | Recursive Additive Attention | CNN + Recursive Attention | 98.61 | 98.00 |
| | **IMHA (ours)** | CNN + Interacting Attention | **99.61** | **99.31** |
| PlantDoc | MobileNetV2 | CNN | 89.86 | – |
| | ConMamba | SSM | 94.29 | 93.97 |
| | **IMHA (ours)** | CNN + Interacting Attention | **95.60** | – |
| Apple Leaf | AppViT | CNN + ViT | 96.38 | 96.30 |
| | ResNet-101 + CBAM | CNN + Attention | 96.69 | – |
| | AppleLeafNet | Lightweight CNN | 97.14 | – |
| | **IMHA (ours)** | CNN + Interacting Attention | **98.30** | – |

**Ablation on PlantVillage (Table 1)**

| Variant | Entropy | Iterative | Diversity | F1 (%) |
|---|---|---|---|---|
| Baseline CNN backbone | | | | 98.74 |
| + Standard multi-head aggregation | | | | 98.96 |
| + Entropy-guided weighting | ✓ | | | 99.12 |
| + Iterative refinement | ✓ | ✓ | | 99.24 |
| **+ Diversity regularisation (full IMHA)** | ✓ | ✓ | ✓ | **99.31** |

**Hard, feature-overlapping classes — F1 (Table 3)**

| Class | DenseNet-201 | ResNet | ConvNeXt | ViT | IMHA |
|---|---|---|---|---|---|
| Corn Cercospora leaf spot | 0.899 | 0.87 | 0.91 | 0.92 | **0.939** |
| Corn Northern leaf blight | 0.946 | 0.93 | 0.95 | 0.95 | **0.965** |
| Tomato Target spot | 0.955 | 0.94 | 0.95 | 0.95 | **0.966** |
| Potato healthy | 0.918 | 0.90 | 0.91 | 0.91 | **0.929** |
| Tomato Bacterial spot | **0.992** | 0.96 | 0.97 | 0.97 | 0.979 |

**Cost and significance (Tables 4–5)**

| Model | Params (M) | ms / img (P100) |
|---|---|---|
| Backbone only | 1.23 | – |
| IMHA (T = 1) | 1.72 | 84.65 |
| IMHA (T = 2) | 1.72 | 96.57 |
| IMHA (T = 3, full) | 1.72 | 109.36 |

| Model (5 seeds) | Acc. (%) | F1 (%) | p (paired t-test) |
|---|---|---|---|
| Twin Attention CNN | 99.53 ± 0.09 | 99.18 ± 0.08 | – |
| **IMHA** | **99.59 ± 0.06** | **99.28 ± 0.05** | **0.003** |

<table>
<tr>
<td align="center"><img src="assets/figures/confusion_matrix.png" width="420"><br><em>Confusion matrix (PlantVillage)</em></td>
<td align="center"><img src="assets/figures/macro_roc.png" width="420"><br><em>Macro-average ROC, 38 classes</em></td>
</tr>
<tr>
<td align="center"><img src="assets/figures/accuracy_curve.png" width="420"><br><em>Training / validation accuracy</em></td>
<td align="center"><img src="assets/figures/loss_curve.png" width="420"><br><em>Training / validation loss</em></td>
</tr>
</table>

<p align="center"><img src="assets/figures/sensitivity_analysis.png" width="900"><br>
<em>Sensitivity of validation F1 to (a) temperature τ, (b) iterations T, (c) heads K. Red squares mark the defaults.</em></p>

---

## Implementation notes (notebook → this repo)

The model is a line-by-line port of the Kaggle notebook that produced the paper's results. The
parameter counts match the paper exactly (backbone 1,231,070; full model 1,723,292 for 38 classes),
and a unit test checks this. What changed:

**Fixed from the notebook**
- *Validation was augmented.* The notebook took its validation subset from the same
  `ImageDataGenerator(rotation_range=20, zoom_range=0.2, validation_split=0.2)`, so validation images
  were randomly rotated and zoomed too. Here only the training pipeline is augmented.
- *No held-out test set.* The notebook reported validation metrics. This repo uses a stratified
  train/val/test split, selects the checkpoint on val and reports test. The split is saved with
  every run.
- *Inference colour order.* The notebook's prediction cell read images with `cv2.imread` (BGR),
  but the model was trained on RGB. `scripts/predict.py` uses the training preprocessing.
- *Model reloading.* `load_model(..., custom_objects={"IMHA": IMHA})` referred to a class that does
  not exist. All layers are now registered Keras serialisables. Both `.weights.h5` and `.keras`
  round-trips are tested.
- The entropy and diversity terms are logged every epoch (`ent_loss`, `div_loss`), and entropy and
  softmax are computed in fp32.

**Kept from the notebook (switch to the paper's literal form via config)**
- `L_ent` is summed over the T iterations of a per-token mean. Eq. 14 also divides by T:
  `model.entropy_reduction=mean`.
- `L_div` is the mean over the K×K entries of the last iteration's similarity matrix. Eq. 13 is a
  squared Frobenius norm: `model.diversity_reduction=frobenius`. Applying it to every iteration:
  `model.diversity_on=all`.
- Because every token's attention sums to 1 over N = 784 tokens, the per-token mean in `L_ent` is
  numerically small (around 1e-3 after β). The diversity term dominates the auxiliary loss.

**Small deliberate differences**
- The last iteration's interaction block is skipped, because `ŷ = W_c z^(T)` is computed before it
  and its output was discarded. Predictions and gradients are unchanged. As a consequence, a
  T = 1 model has no interaction block (1.39 M params rather than the 1.72 M in Table 4). T ≥ 2
  is unchanged.
- Images are resized with bilinear interpolation. Keras' `flow_from_directory` defaults to nearest.
- Latency from `profile_model.py` is a compiled `tf.function` forward pass, which excludes
  `model.predict` overhead. Expect lower numbers than Table 4.
- The epoch counts for PlantDoc and Apple are not recorded in the notebook. The configs use 60 and
  40 epochs with early stopping.
- No implementation of Twin Attention CNN or ViT is included. `multiseed.py --compare-config` runs
  the paired t-test against any model this repo can train, such as the `keras_app` baselines or an
  ablation variant.

---

## Repository layout

```
configs/            default.yaml + plantvillage / plantdoc / apple
imha/
  models/           backbone.py (residual-SE multi-scale CNN), imha.py (IMHA + variants), baselines.py
  data.py           discovery, stratified splitting, tf.data pipeline + augmentation
  engine.py         train / checkpoint / evaluate / load_run
  metrics.py        metrics, confusion matrix, macro ROC, per-class F1, hard-class table
  experiments.py    ablation, sensitivity sweep, multi-seed + paired t-test
  analysis.py       attention maps, head similarity, latency profiling
scripts/            CLI entry points (train, evaluate, predict, visualize_attention, ablation,
                    sensitivity, multiseed, profile_model, prepare_data, download_data.sh, run_all.sh)
notebooks/          original Kaggle notebook + Kaggle runner
tests/              unit + end-to-end tests on synthetic data
assets/figures/     figures used in this README
```

---

## Citation

```bibtex
@inproceedings{divakar2026imha,
  title     = {IMHA: Entropy-Guided Iterative Multi-Head Interaction for Fine-Grained Plant Disease Detection},
  author    = {Divakar, Subham and Priyadarshini, Rojalina},
  booktitle = {International Conference on Computer Vision and Image Processing (CVIP)},
  year      = {2026}
}
```

Original notebook: <https://www.kaggle.com/code/shubhamdivakar/imha-cvip-2026>

Datasets: PlantVillage (Hughes & Salathé, 2015), PlantDoc (Singh et al., 2020), and the apple subset
of PlantVillage.
