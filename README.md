# Sugarcane-PK v1.0: image dataset for sugarcane variety identification

## Description

Sugarcane-PK v1.0 contains 7,361 RGB photographs of five commercial sugarcane varieties grown in Punjab, Pakistan. The
images show different parts of the plant, from single buds to whole stands in the field, and support research on variety
identification, plant phenotyping and precision agriculture. MATLAB scripts that train and evaluate two baseline
classifiers (ResNet-50 and MobileNetV2) are included.

## Dataset information

* **Images:** 7,361 JPEG files, RGB, 512 x 512 pixels.
* **Varieties (class labels):** CP77-400, CPF-237, CPF-250, CPF-251 and CPF-253.
* **Acquisition:** several mobile phones under natural daylight in the Mianwali and Bhakkar districts of Punjab,
  Pakistan. Most images include a printed black-and-white reference board; the leaf-top images show a plain sheet.
* **Categories:** eight, one folder each, with one subfolder per variety:

| Folder | Content | CP77-400 | CPF-237 | CPF-250 | CPF-251 | CPF-253 | Total |
|---|---|---|---|---|---|---|---|
| `leafwidth` | Leaf blade | 200 | 200 | 199 | 200 | 182 | 981 |
| `leavePattern` | Leaf top | 200 | 200 | 200 | 170 | 54 | 824 |
| `buddataset` | Bud | 200 | 200 | 200 | 200 | 200 | 1000 |
| `crossSection` | Stalk cross-section | 200 | 200 | 200 | 200 | 200 | 1000 |
| `internodeDistance` | Internode | 200 | 200 | 200 | 200 | 200 | 1000 |
| `individualSugarcane` | Whole stalk | 150 | 153 | 150 | 149 | 101 | 703 |
| `bulk_Sugarcane_images` | Bulk cane | 200 | 126 | 200 | 201 | 28 | 755 |
| `bulk_with_near_distance` | Bulk cane, near distance | 208 | 420 | 211 | 211 | 48 | 1098 |
| **Total** | | 1558 | 1699 | 1560 | 1531 | 1013 | 7361 |

### Files

```text
Sugarcane_Varieties_Dataset.zip
  Sugarcane_Varieties_Dataset/
    <category>/<variety>/img_XXX.jpg    images
    metadata/samples.csv, .parquet      one row per image
    annotations/annotations_coco.json   image-level labels in COCO format
    README/DATASET_CARD.md              dataset card
load_dataset.m, train_resnet50.m, train_mobilenetv2.m, evaluate_model.m, plot_roc_comparison.m, run_all.m
```

`samples.csv` has the columns `sample_id`, `relative_path`, `feature_type` (category), `variety` (class label), `width`,
`height`, `hash_sha256` and `split` (5,152 train, 1,104 validation and 1,105 test images). The COCO boxes cover the whole
image; they carry the label and do not locate the organ.

### Known limitations

* The CPF-251 and CPF-253 folders of `internodeDistance` contain the same 200 images. In addition, 26 images of
  `crossSection` and 2 of `buddataset` occur under more than one variety. The label of these images is ambiguous.
* Some images are byte-identical copies, and copies can fall into different parts of the `split` column. Use
  `hash_sha256` to find them and keep copies in the same part when you measure accuracy.
* Images have no plant identifiers, so images of different organs cannot be linked to one plant.

## Code information

| Script | Purpose |
|---|---|
| `load_dataset.m` | Reads `samples.csv` and returns the training and test images. |
| `train_resnet50.m`, `train_mobilenetv2.m` | Fine-tune a pretrained network for five epochs. |
| `evaluate_model.m` | Confusion matrix, accuracy and per-class metrics. |
| `plot_roc_comparison.m` | Macro-averaged ROC curves of both networks. |
| `run_all.m` | Runs all steps. |

## Usage instructions

Download and extract `Sugarcane_Varieties_Dataset.zip`.

**Python**

```python
import pandas as pd
from pathlib import Path
from PIL import Image

root = Path("/path/to/Sugarcane_Varieties_Dataset")
samples = pd.read_csv(root / "metadata" / "samples.csv")
buds = samples[samples.feature_type == "buddataset"]
image = Image.open(root / buds.relative_path.iloc[0])
print(len(samples), len(buds), buds.variety.iloc[0], image.size)
```

**MATLAB**

1. Put the `.m` files in one folder and open it in MATLAB.
2. In `run_all.m`, pass the metadata file and the dataset folder to `load_dataset`:

   ```matlab
   [imdsTrain, imdsTest, varieties] = load_dataset( ...
       "/path/to/Sugarcane_Varieties_Dataset/metadata/samples.csv", ...
       "/path/to/Sugarcane_Varieties_Dataset");
   ```

3. Run `run_all`. Figures and metric tables are saved in the current folder.

## Requirements

* Python example: Python 3.10 or later with pandas and Pillow.
* MATLAB scripts: MATLAB with the Deep Learning Toolbox, the Statistics and Machine Learning Toolbox, and the support
  packages for ResNet-50 and MobileNet-v2. A GPU is recommended for training.

## Methodology

The baseline scripts use the `split` column, resize the images to 224 x 224 pixels, replace the last layers of an
ImageNet-pretrained network with a five-class output and train it with Adam (batch size 32, five epochs). `load_dataset.m`
uses the images of all categories together.

## Citations

Hussain, T. (2026). Sugarcane-PK v1.0: A Scale-Referenced Dataset and MATLAB Implementation for Precision Phenotyping of
Pakistani Sugarcane Varieties [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.18619387

The dataset is used in AgriFuseNet (code: https://github.com/ucerd/AgriFuseNet).

## License and contribution guidelines

The dataset is released under the Creative Commons Attribution 4.0 licence (CC-BY-4.0). To report a wrong label or
another problem, open an issue at https://github.com/ucerd/AgriFuseNet/issues and give the `sample_id` of the image.
