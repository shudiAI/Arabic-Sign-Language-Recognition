# Arabic Sign Language Alphabet Recognition

ARTI 402 — Deep Learning course project

## Overview

This study examines cross-dataset generalization and computational efficiency in static Arabic sign language alphabet recognition. Three architectures are compared across four experiments: a CNN trained from scratch with and without data augmentation, MobileNetV3-Small, and EfficientNetB0.

## Datasets

- [ArSL2018](https://www.kaggle.com/datasets/gannayasser/arabic-alphabets-sign-language-dataset-arasl): 54,049 images across 32 classes, used for training, validation and internal testing.
- [AASL](https://www.kaggle.com/datasets/muhammadalbrham/rgb-arabic-alphabets-sign-language-dataset): independent external testing only, using 31 shared classes.

## Experimental setup

- Stratified training/validation/test split: 70/15/15.
- Random seed: 42; input size: 128 × 128 × 3; batch size: 64.
- TensorFlow/Keras; Kaggle GPU environment.
- Transfer learning: ImageNet initialization, five frozen-backbone epochs followed by up to 15 fine-tuning epochs, with batch normalization layers kept frozen.
- Primary comparison without augmentation; a separate baseline experiment uses augmentation.

## Results

| Experiment | Full internal accuracy | External accuracy | External macro-F1 | Accuracy gap (pp) |
|---|---:|---:|---:|---:|
| Baseline CNN | 98.40% | 27.35% | 27.22% | 71.03 |
| Baseline CNN + augmentation | 96.56% | 20.56% | 20.73% | 75.97 |
| MobileNetV3-Small | 98.70% | 51.81% | 51.32% | 46.93 |
| EfficientNetB0 | 99.40% | 64.09% | 64.66% | 35.30 |

Accuracy gaps use internal and external scores for the same 31 shared ground-truth classes, rather than full internal accuracy. EfficientNetB0 achieved the highest external accuracy; the tested baseline augmentation did not improve generalization.

## Planned repository structure

```
notebooks/
  01_data_baseline.ipynb
  02_transfer.ipynb
  03_evaluation.ipynb
figures/
results/
screenshots/
requirements.txt
README.md
```

## How to reproduce

1. Open the data and baseline notebook in Kaggle, enable GPU and internet access, and follow its dataset input instructions. Run all cells and save the partitions, class mapping and trained baseline models.
2. Attach the baseline notebook's saved outputs as inputs to the transfer learning notebook. Run all cells and save the trained models and training histories.
3. Attach the baseline and transfer learning artifacts to the evaluation notebook. Run all cells to reproduce internal and external evaluation and comparison figures.
4. Use identical saved partitions and label mappings across experiments. Do not use AASL for training or model selection.

[Evaluation notebook on Kaggle](https://www.kaggle.com/code/engmasaheer/03-arsl-evaluation-masaheer)

## References

- Latif et al. (2019), ArASL dataset: https://doi.org/10.1016/j.dib.2019.103777
- Al-Barham et al. (2023), RGB Arabic Alphabets Sign Language Dataset: https://doi.org/10.48550/arXiv.2301.11932
- Howard et al. (2019), Searching for MobileNetV3: https://doi.org/10.1109/ICCV.2019.00140
- Tan and Le (2019), EfficientNet: https://proceedings.mlr.press/v97/tan19a.html

## Status

Repository assembly in progress. File paths, dependency versions and exact notebook input/output instructions will be verified against the final uploaded files before submission.
