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

## Repository structure

```text
notebooks/
  01_data_baseline.ipynb
  arti402-transfer-learning.ipynb
  03_evaluation.ipynb
figures/                     # Dataset, architecture, training and evaluation figures
results/                     # Four trained models, training histories and evaluation CSVs
  splits/                    # Four fixed data partitions
  comparison.csv             # Final evaluation results
screenshots/                 # Supporting output evidence by team member
requirements.txt
README.md
```

## How to reproduce

1. Use a Kaggle notebook with GPU and internet access enabled. Review `requirements.txt` for dependencies (TensorFlow 2.21.0 was used in the recorded transfer run; other dependency versions are not locked).
2. Run [the data and baseline notebook](notebooks/01_data_baseline.ipynb) to reproduce dataset preparation and baseline training. The original fixed partitions are also provided in [results/splits](results/splits).
3. Attach the baseline outputs, including `arsl_train.csv`, `arsl_val.csv`, `arsl_test.csv` and `aasl_test.csv`, as Kaggle inputs before running [the transfer learning notebook](notebooks/arti402-transfer-learning.ipynb). Keep the shared file names unchanged.
4. Attach the saved baseline and transfer model artifacts and histories, together with the fixed partitions, as Kaggle inputs before running [the evaluation notebook](notebooks/03_evaluation.ipynb). Follow the notebook's input configuration and adjust Kaggle input paths to match the attached dataset if needed.
5. Use identical partitions and label mappings across experiments. AASL is used only for external evaluation, not training or tuning.

The four trained `.keras` models and recorded outputs are provided in [results](results). Use [comparison.csv](results/comparison.csv) for the final cross-model evaluation; the baseline and transfer summaries preserve their original experiment outputs. Figures are in [figures](figures). Supporting output evidence is in [screenshots](screenshots).

[Evaluation notebook on Kaggle](https://www.kaggle.com/code/engmasaheer/03-arsl-evaluation-masaheer)

## References

- Latif et al. (2019), ArASL dataset: https://doi.org/10.1016/j.dib.2019.103777
- Al-Barham et al. (2023), RGB Arabic Alphabets Sign Language Dataset: https://doi.org/10.48550/arXiv.2301.11932
- Howard et al. (2019), Searching for MobileNetV3: https://doi.org/10.1109/ICCV.2019.00140
- Tan and Le (2019), EfficientNet: https://proceedings.mlr.press/v97/tan19a.html

## Reproducibility note

The notebooks, fixed partitions, trained models and recorded evaluation outputs are included. A fresh end-to-end rerun from this repository has not been independently verified.
