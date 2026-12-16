# Cloud Image Classification Using Deep Learning

How well can a model trained on a curated cloud dataset recognize clouds in a phone photo? This CSE 533 project compares five models across **11 cloud categories** using the CCSN_v2 dataset and photographs collected by the team at Miami University, in California, and in Nepal.

We trained a baseline convolutional neural network (CNN) and a custom Vision Transformer (ViT) from scratch. We also fine-tuned three ImageNet-pretrained models to study how much prior visual knowledge helps when training data is limited.

**ConvNeXt-Tiny** correctly classified 258 of 456 held-out CCSN images (56.58%) in the selected run. On the team's phone photos, it classified 59 of 172 correctly (34.30%). The drop shows how difficult it was to transfer performance from the benchmark to everyday photographs.

[Final report](docs/report/CSE533_Cloud_Classification_Report.docx) · [Presentation](docs/report/CSE533_Cloud_Classification_Presentation.pptx) · [Training guide](models/README.md)

## Models and results

The table summarizes the main runs in the final report. Each model name links to its implementation.

| Model | Training approach | CCSN validation accuracy | CCSN test accuracy | Field accuracy |
| --- | --- | ---: | ---: | ---: |
| [Baseline CNN](notebooks/03_baseline_cnn.ipynb) | Trained from scratch | 47.8% | — | 26.9% |
| [Custom ViT](models/vit_custom/model.py) | Trained from scratch using 16 × 16 patches | 32.7% | 32.5% | 17.5% |
| [ViT-B/16](notebooks/04_vit_pretrained_and_scratch.ipynb) | Fine-tuned all layers | 61.4% | — | 32.2% |
| [ResNet-18](models/resnet18/train.py) | Fine-tuned all layers | 53.57% | 53.73% | 23.84% |
| [ConvNeXt-Tiny](models/convnext_tiny/train.py) | Fine-tuned the last two stages and classifier | 54.95% | 56.58% | 34.30% |

### How to read the comparison

- **Validation and test scores serve different purposes.** The CNN and pretrained ViT notebooks used the 456 CCSN images for validation. A dash means there was no independent CCSN test score for that run. The other three models reserved those images for testing.
- **The field sets differ slightly.** The CNN and ViT experiments used 171 photos. The ResNet and ConvNeXt evaluation included one additional cumulus photo. Seven photos appear twice in the larger set.
- **Class imbalance affects accuracy.** Cumulus accounts for 61 of 172 photos. Always predicting cumulus would score 35.47% accuracy but only 0.052 macro-F1. ConvNeXt-Tiny scored 0.296 macro-F1. Macro-F1 gives each represented class equal weight, making performance on less common clouds easier to see.
- **Checkpoint choice matters.** The custom ViT's CCSN test score comes from epoch 100. Its field evaluation used the checkpoint selected by validation macro-F1 at epoch 59.

The [saved ResNet metrics](results/full_team/metrics.json) and [per-image predictions](results/full_team/predictions.csv) document an earlier experiment that fine-tuned the final residual block and classifier. That run reached 47.15% CCSN test accuracy and 27.33% field accuracy. The table above uses the later experiment that fine-tuned all layers.

## Data preparation

The [exploratory analysis](notebooks/01_exploratory_data_analysis.ipynb) examines class balance, image properties and near-duplicates. The [preprocessing notebook](notebooks/02_data_preprocessing.ipynb) filters the original 2,543 images, resizes retained images to 256 × 256 pixels and records each split in a CSV manifest.

| Dataset stage | Images |
| --- | ---: |
| Original CCSN_v2 collection | 2,543 |
| Excluded during preprocessing | 268 |
| Retained for experiments | 2,275 |
| Training pool | 1,819 |
| Reserved CCSN split | 456 |

ResNet-18 and ConvNeXt-Tiny split the training pool into 1,455 training and 364 validation images. The custom ViT uses 1,547 training and 272 validation images. The field photographs are evaluated separately.

[Split manifest](data/processed/splits.csv) · [Excluded images](data/processed/removed.csv) · [Preprocessing settings](data/processed/preprocessing_meta.json) · [Field manifest](results/full_team/field_manifest.csv)

## Getting started

Run these commands from the repository root on macOS or Linux. The project was tested with Python 3.12.

```sh
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

### Prepare the images

Check whether your copy contains `data/processed/images/train/` and `data/processed/images/test/`. If both are populated and match the split manifest, skip preprocessing.

For a source-only copy, obtain CCSN_v2 separately and place its 11 class folders under `data/raw/CCSN_v2/`, for example `data/raw/CCSN_v2/Ac/`. Open notebook 02 in a Jupyter-compatible editor, select the project environment and run the cells in order. **Rerunning preprocessing replaces the generated image directory.** CSV files alone do not contain the image pixels.

### Train the custom Vision Transformer

The [custom implementation](models/vit_custom/) resizes each input to 128 × 128 pixels, divides it into 64 patches and processes them with four transformer blocks. The following command trains from random initialization and saves the checkpoint with the best validation macro-F1.

```sh
python -m models.vit_custom.train --epochs 100 --test-final \
  --checkpoint checkpoints/vit/vit_best.pt
```

The `--test-final` option evaluates the last epoch. To score the saved checkpoint on field photos, place the originals in `data/raw/field_images/` with filenames matching [annotations.csv](data/annotations/annotations.csv), then run the following command.

```sh
python -m models.vit_custom.evaluate_field --checkpoint checkpoints/vit/vit_best.pt
```

### Run the other models

- **Baseline CNN** — Run [notebook 03](notebooks/03_baseline_cnn.ipynb) with the prepared images.
- **Pretrained ViT-B/16** — Run [notebook 04](notebooks/04_vit_pretrained_and_scratch.ipynb) with its default `MODEL_KIND = "pretrained"`. Its optional scratch model is separate from the custom ViT above.
- **ResNet-18 and ConvNeXt-Tiny** — Follow the [model guide](models/README.md) for starting weights, training stages and evaluation. Both use the [shared training and evaluation code](models/common/).

For ResNet-18, the following command evaluates the baseline and fine-tuned checkpoints in `checkpoints/resnet18/`. The field portion requires the annotated JPEGs under `data/annotations/annotated_data/` and the additional image referenced by the field manifest. Omit the `--field-manifest` argument and its value to evaluate CCSN alone.

```sh
python -m models.resnet18.evaluate \
  --field-manifest results/full_team/field_manifest.csv \
  --output-dir results/reproduced
```

### Optional photo annotation

The [annotation script](scripts/annotate_images.py) sends selected photos to Gemini for suggested labels. It reads `GEMINI_API_KEY` from a local `.env` file. Only submit photographs you have permission to share. Existing labels can be used without an API key.

## Project team

Rosie Xin, Seema Poudel, Manuja Koirala and Bhuwan Thapa completed this project for CSE 533 at Miami University. The [final report](docs/report/CSE533_Cloud_Classification_Report.docx) describes each contributor's work, additional experiments and limitations.
