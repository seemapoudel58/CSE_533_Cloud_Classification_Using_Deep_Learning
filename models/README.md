# Cloud classification models

ResNet-18 and ConvNeXt-Tiny share [training](common/training.py) and [evaluation](common/evaluation.py) utilities. They use the same seeded split of the preprocessed CCSN training folder. Training uses 1,455 images, and validation uses 364 images. The scripts use validation macro-F1 to select checkpoints. Use the 456 CCSN test images for the final comparison.

## ResNet-18

[Training code](resnet18/train.py) writes checkpoints to `checkpoints/resnet18/`. Stage 1 trains the new classifier on top of ImageNet weights. Stage 2 loads the Stage 1 checkpoint and trains the classifier and the last ResNet block.

```sh
venv/bin/python -m models.resnet18.train
venv/bin/python -m models.resnet18.train --fine-tune
```

Stage 1 expects [the official ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) at `weights/resnet18-f37072fd.pth`.

Run the deeper fine-tuning experiment with `venv/bin/python -m models.resnet18.train --deeper-fine-tune`. It starts from the Stage 2 checkpoint and trains the classifier, `layer4`, and `layer3` for 25 epochs with training-only augmentation and cosine learning-rate decay. It writes the best validation checkpoint to `checkpoints/resnet18/resnet18_deeper_finetuned.pth`.

Run `venv/bin/python -m models.resnet18.train --full-fine-tune` to fine-tune all layers from the deeper checkpoint. The default is 20 epochs. Use `--adapt-batchnorm` to let the running statistics update and `--lr-scale` to change all learning rates together. Use a separate `--output` for each experiment. Select the winner using macro-F1 on the shared validation split.

Score both saved checkpoints on the CCSN test split with `venv/bin/python -m models.resnet18.evaluate`. To score the fine-tuned checkpoint on reviewed field photos too, add `--field-manifest` followed by a CSV with `filename` and `label` columns. The evaluator reads the corresponding JPEGs from the shared annotation output and writes scores, confusion counts, and predictions to `results/`.

### Full-team evaluation

The [baseline](../checkpoints/resnet18/resnet18_baseline.pth) and [fine-tuned](../checkpoints/resnet18/resnet18_finetuned.pth) checkpoints are ready to evaluate. The [full-team report](../results/full_team/resnet18_full_team_evaluation.pdf) covers the 456 held-out CCSN photos and all 172 photos from the team field collection. Its [field manifest](../results/full_team/field_manifest.csv), [predictions](../results/full_team/predictions.csv), and [metrics](../results/full_team/metrics.json) record the evaluated files and results.

```sh
venv/bin/python -m models.resnet18.evaluate \
  --field-manifest results/full_team/field_manifest.csv \
  --output-dir results/reproduced
```

## ConvNeXt-Tiny

Download the [TorchVision ImageNet weights](https://download.pytorch.org/models/convnext_tiny-983f1562.pth) to `weights/convnext_tiny-983f1562.pth`. Train the classifier first, then start from its best validation checkpoint to fine-tune the final feature stage and classifier.

```sh
venv/bin/python -m models.convnext_tiny.train --batch-size 32
venv/bin/python -m models.convnext_tiny.train --fine-tune --batch-size 16
venv/bin/python -m models.convnext_tiny.train --fine-tune --unfreeze-previous-stage --batch-size 16
```

The evaluator selects a ConvNeXt-Tiny checkpoint by validation macro-F1 and writes results to `results/convnext_tiny/`. Both models use the same CCSN splits. With `--full-frame`, the evaluator also checks resize and padding on the team photos.

```sh
venv/bin/python -m models.convnext_tiny.evaluate \
  --deeper checkpoints/convnext_tiny/last_two_stages.pth \
  --resnet checkpoints/resnet18/full_fine_tuning/full_higher_lr.pth \
  --field-manifest results/full_team/field_manifest.csv \
  --full-frame
```

Run these commands from the project root. For a fresh environment, install the shared training dependencies with `venv/bin/python -m pip install -r models/requirements.txt`.
