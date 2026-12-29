# AgriFuseNet: background-free multi-organ feature fusion for sugarcane variety identification

## Description

AgriFuseNet identifies the variety of a sugarcane specimen from photographs of up to four organs: leaf blade,
leaf top, bud and stalk cross-section. The code isolates every organ from its acquisition background, describes it
with frozen deep features (and, for the leaf blade, with a dedicated encoder), and combines the organs of a specimen
with a permutation-invariant organ-set network that also works when organs are missing. It also provides the
evaluation protocols and the diagnostics used to measure how much of a classifier's accuracy comes from the
background or from the capture session rather than from the plant. The code accompanies the article listed under
[Citations](#citations).

**Contents:** [Dataset information](#dataset-information) | [Code information](#code-information) |
[Requirements](#requirements) | [Usage instructions](#usage-instructions) | [Methodology](#methodology) |
[Citations](#citations) | [License and contribution guidelines](#license-and-contribution-guidelines)

## Dataset information

The code uses the public **Sugarcane-PK v1.0** dataset: https://doi.org/10.5281/zenodo.18619387 (CC-BY-4.0). The
images are not included in this repository.

* 7,361 RGB photographs (JPEG, 512 x 512 pixels) of five commercial varieties grown in Punjab, Pakistan: CP77-400,
  CPF-237, CPF-250, CPF-251 and CPF-253.
* Eight image categories, one folder each. Four of them, each showing a single organ at close range, are used here:

| Folder | Organ | Images | Used after curation |
|---|---|---|---|
| `leafwidth` | Leaf blade | 981 | 981 |
| `leavePattern` | Leaf top | 824 | 824 |
| `buddataset` | Bud | 1000 | 998 |
| `crossSection` | Stalk cross-section | 1000 | 974 |

* The other four categories (`internodeDistance`, `individualSugarcane`, `bulk_Sugarcane_images` and
  `bulk_with_near_distance`) are not used.
* `metadata/samples.csv` lists every image with the columns `sample_id`, `relative_path`, `feature_type` (category),
  `variety` (class label), `width`, `height`, `hash_sha256` and `split`. The `split` column is not used; the code
  builds its own leakage-aware splits.
* The dataset has no plant identifiers, so images of different organs cannot be linked to one plant. Multi-organ
  specimens are composed from images of the same variety.

**Getting the data:** download and extract the Zenodo record. The dataset root is the folder that contains
`metadata/samples.csv` and the category folders. Pass it to the scripts as `--data-root` or set `SUGARCANE_PK_ROOT`.

## Code information

| Path | Content |
|---|---|
| `agrifusenet/` | Python package with the method (modules listed under [Methodology](#methodology)) |
| `scripts/` | Command-line scripts, one per step (table below) |
| `run_pipeline.sh` | Runs all steps in order |
| `requirements.txt`, `pyproject.toml` | Dependencies and package definition |
| `CITATION.cff`, `LICENSE` | Citation metadata and licence |

| Script | Purpose |
|---|---|
| `segment_colour.py` | Colour masks of one category. |
| `segment_sam3.py` | SAM 3 masks; `--rank-prompts` ranks candidate concept prompts on a calibration subset. |
| `extract_leaf_features.py` | Frozen backbone features of all leaf-blade views and of augmented copies (`dinov2_s`, `resnet50`, `convnext_t`, `effnet_b0`, `mobilenetv3`). |
| `extract_descriptors.py` | 164-D botanical descriptors and the 34-D whole-image baseline descriptor. |
| `extract_organ_features.py` | DINOv2 features of full frames and corner mosaics (`frames`) and of SAM 3 organ crops and background-only frames (`crops`). |
| `build_groups.py` | Leakage groups, capture periods and background boards. |
| `evaluate_leaf.py` | Any leaf-blade representation and classifier under the grouped, duplicate-only, random, session or cross-board protocol, optionally tested on background-swapped images. |
| `evaluate_organ_views.py` | Balanced accuracy of the frame, corner, background and organ-crop views of each organ. |
| `evaluate_organ_fusion.py` | Organ-set fusion, late and early fusion on identical specimens for every subset of organs. |
| `background_swap.py` | Counterfactual composites (blade pasted onto another variety's board) and their features. |
| `benchmark.py` | Inference cost of the leaf-blade encoder (CPU) and of the four-organ system (GPU). |
| `compare_runs.py` | Corrected resampled t-test between two leaf-blade runs. |

## Requirements

* Python 3.10 or later (tested with Python 3.11).
* Python packages: NumPy, pandas, PyArrow, SciPy, scikit-learn, scikit-image, OpenCV, Pillow, PyTorch, torchvision,
  timm, psutil and, for Segment Anything 3, Transformers 5. `requirements.txt` lists the versions tested on CPU; the
  GPU steps were tested with PyTorch 2.9.1 (CUDA 12.8), timm 1.0.30 and Transformers 5.22.1.
* Hardware: a CUDA GPU for SAM 3 (tested on an NVIDIA GeForce RTX 4070 Ti; the four-organ benchmark needs about
  2.1 GB of GPU memory). All other steps also run on a CPU.
* Internet access on the first run, to download the pretrained weights.

## Usage instructions

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Segment Anything 3 is loaded from the Hugging Face Hub (`facebook/sam3`); accept the model licence on the Hub and
log in (`hf auth login`) before the first run. A CUDA GPU is required for SAM 3 and recommended for
feature extraction and organ-set training; all other steps run on a CPU.

### 2. Load the dataset

```python
from PIL import Image
from agrifusenet.config import Paths
from agrifusenet.data import read_metadata, category

paths = Paths("/path/to/Sugarcane_Varieties_Dataset", "outputs")
meta = read_metadata(paths)               # one row per image, with its absolute path and integer label y
leaf = category(meta, "leafwidth")        # curated images of one organ category
image = Image.open(leaf.path[0]).convert("RGB")
print(len(meta), len(leaf), leaf.variety[0], image.size)      # 7361 981 CP77-400 (512, 512)
```

### 3. Run the complete pipeline

```bash
export SUGARCANE_PK_ROOT=/path/to/Sugarcane_Varieties_Dataset
bash run_pipeline.sh outputs
```

`run_pipeline.sh` lists every step in order. Each script also runs on its own and prints its options with
`--help`. All files are written below `--out-dir` (default `outputs/`):

```
outputs/
  masks/colour/...            colour masks of the leaf blade (mirrors the dataset tree)
  masks/sam3/...              SAM 3 masks of the four organs
  features/                   leaf_<backbone>.npz, leaf_descriptors.parquet, leaf_baseline34.parquet,
                              frames_dinov2_s.npz, organ_crops_dinov2_s.npz, swap_*.npz / .parquet
  groups/<category>.csv       leakage groups, capture periods, background boards (leaf blade)
  background_swap/            counterfactual composites and their donor images
  results/                    evaluation outputs (JSON / CSV)
```

### 4. Run single experiments

Give every variant its own `--name`; runs that share a name overwrite each other's result file.

```bash
A="--data-root $SUGARCANE_PK_ROOT --out-dir outputs"

# leaf-blade encoder and variants
python scripts/evaluate_leaf.py $A --inputs leaf tiles descriptors --model encoder --name encoder
python scripts/evaluate_leaf.py $A --inputs leaf tiles descriptors --model encoder --no-modality-dropout --name encoder_no_modality_dropout
python scripts/evaluate_leaf.py $A --inputs leaf descriptors --model scalar-gate
python scripts/evaluate_leaf.py $A --inputs leaf tiles descriptors --model encoder --head knn --name encoder_knn
python scripts/evaluate_leaf.py $A --inputs leaf tiles descriptors --model encoder --descriptor-groups col glcm lbp gab ven --name encoder_no_morphometrics

# baselines and shortcut probes
python scripts/evaluate_leaf.py $A --inputs full --model svm --name full_image
python scripts/evaluate_leaf.py $A --inputs full baseline34 --model svm --reduce pca128 --name full_baseline34_pca128
python scripts/evaluate_leaf.py $A --inputs background_cells --model svm
python scripts/evaluate_leaf.py $A --inputs leaf tiles descriptors --model encoder --protocol boards

python scripts/compare_runs.py outputs/results/leaf/encoder.json outputs/results/leaf/full_image.json

# organ-set fusion variants
python scripts/evaluate_organ_fusion.py $A --protocol session --organ-dropout 0 --name session_no_organ_dropout
python scripts/evaluate_organ_fusion.py $A --protocol grouped --seeds 0,1,2,3,4 --leaf-encoder sam3-crop
python scripts/evaluate_organ_fusion.py $A --protocol grouped --seeds 0,1,2,3,4 --pairing period
```

### 5. Reproduce the tables and figures of the article

Run steps 1 to 3 of `run_pipeline.sh` first. They compute the features of `dinov2_s` and `resnet50`; for the other
backbones, also run `extract_leaf_features.py --backbone` with `convnext_t`, `effnet_b0` and `mobilenetv3`. Below,
`LEAF` stands for `python scripts/evaluate_leaf.py $A` and `FUSION` for `python scripts/evaluate_organ_fusion.py $A`.
Without further options, `LEAF` evaluates the leaf-blade encoder with DINOv2 under the grouped protocol.

| Article | Command |
|---|---|
| Table 2 (images used), Table S1 | `python scripts/build_groups.py $A` |
| Figure 2 | Masks written by `python scripts/segment_sam3.py $A` |
| Figure 3 | `LEAF --protocol P` for the encoder and `LEAF --model svm --inputs V --protocol P` with `V` = `full`, `baseline34`, `descriptors`; `P` = `random`, `duplicates`, `grouped`; `--backbone resnet50` for the ResNet50 line |
| Figure 4 | `python scripts/evaluate_organ_views.py $A` |
| Figure 5a, b | `background_swap.py` as in step 5 of `run_pipeline.sh`, with `features` for `dinov2_s` and `resnet50`, then the runs of Figure 5c with `--test-on swapped --seeds 0,1` instead of `--protocol boards` |
| Figure 5c | `LEAF --backbone B --protocol boards` and `LEAF --backbone B --model svm --inputs V --protocol boards` with `B` = `resnet50`, `dinov2_s` and `V` = `full`, `baseline34`, `leaf`, `descriptors` |
| Figure 6, Tables 6 and S7 | `FUSION --protocol grouped --seeds 0,1,2,3,4` and `FUSION --protocol session` |
| Table 6, ablation | The same with `--organ-dropout 0`, `--no-augmentation`, `--no-descriptors`, `--leaf-encoder sam3-crop` or `--pairing period` (grouped only) |
| Tables 4, S3 and S4 | `LEAF --backbone B` and `LEAF --backbone B --model svm --inputs V` with `B` = `resnet50`, `dinov2_s` and `V` = `full`, `baseline34`, `full baseline34`, `leaf`, `leaf tiles descriptors`; `--reduce pca128` or `lda` for the reduced versions |
| Tables 4, S3 and S4, scalar gate | `LEAF --backbone B --model scalar-gate --inputs full baseline34 --dropout 0 --label-smoothing 0` |
| Tables 4 to 6, *p*-values | `compare_runs.py` for two leaf-blade runs; `FUSION` prints its own |
| Table 5 | `LEAF` with `--no-augmentation`, `--no-modality-dropout`, `--head softmax`, `--dim` 32, 64 or 256, two of the three `--inputs` (with `--model encoder` or `scalar-gate`), or five of the six `--descriptor-groups` |
| Table 7 | `python scripts/benchmark.py $A leaf --backbone B` for each backbone |
| Table S2 | `LEAF --backbone B --model svm --inputs V` with `V` = `full`, `background`, `background_cells`, `leaf`, `tiles`; last row: `baseline34`, `descriptors` |
| Table S5 | `LEAF --backbone B` and `LEAF --backbone B --model svm --inputs full` for each backbone |
| Table S6 | `LEAF --head H` with `H` = `svm`, `softmax`, `knn`, `rf`, `dt`, `nb` |
| Table S8 | `python scripts/benchmark.py $A organs` |

## Methodology

### Data preprocessing

1. **Label check.** Files whose content (SHA-256) occurs under more than one variety are removed (28 of 3,805 images).
2. **Loading.** Photographs are decoded as 8-bit RGB at their original size. No colour correction, denoising or
   contrast enhancement is applied.
3. **Background removal.** The organ is segmented and all other pixels are set to a constant grey (124, 116, 104).
4. **Geometric normalisation.** The leaf blade is rotated to the horizontal, cropped to its band and divided into four
   tiles. The other organs are cut out as square crops centred on the mask, with a 10% margin.
5. **Resizing and intensity scaling.** Every view is resized to 224 x 224 pixels (bicubic), scaled to [0, 1] and
   normalised with the ImageNet mean and standard deviation.
6. **Feature standardisation.** Features are standardised with statistics of the training images only.

Augmented copies (rotation, horizontal flip, scaling, brightness, saturation and hue) are created by transforming
each image together with its mask, after which steps 3 to 6 are applied. They are used for training only.

### Method and modules

| Stage | Module | Description |
|---|---|---|
| Curation | `agrifusenet/data.py` | Files whose content (SHA-256) occurs under more than one variety are removed. |
| Leakage groups | `agrifusenet/data.py` | Union-find over byte-identical files, near-identical images (cosine similarity >= 0.985 of DINOv2 embeddings) and contiguous capture-order blocks of 10 images within each variety. |
| Capture periods | `agrifusenet/data.py` | The capture sequence of every variety is divided into three contiguous periods. |
| Colour segmentation | `agrifusenet/masks.py` | Hue/saturation gate, morphology and GrabCut refinement against the reference boards. |
| SAM 3 segmentation | `agrifusenet/sam3.py` | Text-prompted Segment Anything 3; union of all instances above the score threshold (0.5, lowered to 0.3 if no instance passes), with the colour mask used for images in which SAM 3 finds no instance. |
| Views | `agrifusenet/views.py` | Masked organ, background only, organ-free background cells, corner mosaic, rectified blade tiles, organ crop. |
| Botanical descriptors | `agrifusenet/descriptors.py` | 164-D colour, vein-aligned texture (GLCM, LBP, Gabor), venation spectrum and morphometric descriptors computed on blade pixels only. |
| Leaf-blade encoder | `agrifusenet/leaf_encoder.py` | Channel-wise attention fusion of the masked-blade embedding, the blade-tile embedding and the botanical descriptors, with modality dropout; 128-D code classified by an SVM. |
| Organ-set fusion | `agrifusenet/organ_fusion.py` | Organ tokens with organ-type embeddings, masked mean (or attention) pooling over the organs present, organ dropout; late- and early-fusion baselines. |
| Evaluation | `agrifusenet/evaluation.py` | Repeated stratified group k-fold, session-level and cross-board protocols, metrics, corrected resampled t-test. |

### Evaluation protocols

* **Grouped**: 5-fold stratified group cross-validation over leakage groups, repeated with five seeds.
* **Session-level**: leave one capture period out (three splits); tests generalisation to unseen sessions.
* **Cross-board** (leaf blade): train on one background board design, test on the other.
* **Random**: ordinary stratified 5-fold cross-validation, which ignores leakage groups; for comparison only.

Augmented copies are generated for training images only, and hyper-parameters are tuned inside the training
part of each split. Multi-organ specimens are composed from images of one variety, one image per organ; training
specimens are drawn from training images and test specimens from test images, with identical test specimens
for all methods.

### Reproducibility notes

* All random choices are seeded (splits, augmentation, specimen draws, network initialisation).
* Results on a GPU and on a CPU can differ slightly because of non-deterministic floating-point reductions.
* The grouped results in Figures 4 and 6 and Tables 5, 6, S6 and S7 were computed with a different assignment of leakage
  groups to folds than the package versions in `requirements.txt` produce. Repeating them gives means that differ by up
  to about one percentage point; single splits can differ more. Session-level results are not affected.
* Colour segmentation and feature extraction process images in a fixed order (sorted relative paths). GrabCut uses
  OpenCV's global random-number generator and the augmentation stream is seeded once per run, so compute the masks
  and features of a whole category in a single run, as the scripts do, to obtain identical results.

## Citations

If you use this code, please cite the article, the software release (metadata in `CITATION.cff`) and the dataset:

* Hussain, T., Younis, K., Alharbi, S., Bano, M., Tan, K. G. AgriFuseNet: Background-free multi-organ feature fusion
  for sugarcane variety identification under leakage- and session-aware evaluation. Submitted to PeerJ Computer
  Science (2026).
* Hussain, T., Younis, K. (2026). AgriFuseNet: background-free multi-organ feature fusion for sugarcane variety
  identification (version 1.0.1) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24151374
* Hussain, T. (2026). Sugarcane-PK v1.0: A Scale-Referenced Dataset and MATLAB Implementation for Precision
  Phenotyping of Pakistani Sugarcane Varieties [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.18619387

## License and contribution guidelines

**License.** The code is released under the MIT License (see `LICENSE`). The dataset (CC-BY-4.0) and the pretrained
models (DINOv2, ResNet50, ConvNeXt, EfficientNet, MobileNetV3, SAM 3) are subject to their own licences.

**Contributing.** Bug reports and questions are welcome as GitHub issues at https://github.com/ucerd/AgriFuseNet/issues.
For code changes, open a pull request that describes the change, keeps the random seeds and evaluation splits
unchanged, and reports the results of the affected scripts before and after the change.
