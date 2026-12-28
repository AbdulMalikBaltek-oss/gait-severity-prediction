# Severity Prediction of Neurodegenerative Diseases from Gait Data

[Abdulmalik Balogun](https://github.com/AbdulMalikBaltek-oss)'s MSc Computer Science thesis project (Nile University of Nigeria, 2023), rebuilt in 2026 as a tested, reproducible PyTorch pipeline.

The model estimates how severe a person's disease is from the timing of their steps. It covers amyotrophic lateral sclerosis (ALS), Huntington's disease (HD) and Parkinson's disease (PD), with one model per disease trained alongside healthy controls.

```mermaid
flowchart LR
    A[PhysioNet stride data] --> B[12 gait features per stride]
    B --> C[60/20/20 split]
    C --> D[Borderline-SMOTE<br>training rows only]
    D --> E[QR code image]
    E --> F[ImageNet ResNet<br>regression head]
    D --> G[KNN, MLP, RF, XT<br>and median baseline]
    F --> H[Severity score]
    G --> H
```

![Predicted against true severity for each person](results/windows/predictions.png)

*Each point is one person the model had never seen. A perfect model would put every point on the diagonal.*

## Key findings

All of these are for people held out of training entirely.

- **Huntington's disease: gait predicts severity.** The random forest on stride windows reaches an MAE of 1.48 points on the 13-point functional capacity scale, with R² 0.71. It also ranks severity among the patients alone (R 0.68), so it does more than separate patients from healthy people. Age alone reaches R² 0.11.
- **Parkinson's disease: a partial result.** Extra Trees reaches an MAE of 0.70 Hoehn and Yahr stages, with R² 0.67. Part of that comes from age, since the patients average 67 years and the controls 39, and age alone reaches R² 0.38. Ranking among patients is weaker (R 0.52, from 15 people).
- **ALS: no model works.** None clearly beats predicting the median. The only label available is months since diagnosis, which measures duration rather than severity.
- **Looking at 32 strides beats looking at one.** Against the same type of model on single strides, windows cut the random forest's error per person from 2.60 to 1.48 for Huntington's and from 0.97 to 0.76 for Parkinson's.
- **The way data is split matters.** For ALS, the random forest scores R² 0.51 when strides are split at random and -0.70 when people are held out.

## How it works

1. **Data.** The [Gait in Neurodegenerative Disease Database](https://physionet.org/content/gaitndd/1.0.0/) holds stride timings for 64 people: 13 with ALS, 20 with HD, 15 with PD and 16 controls.
2. **Encoding.** Each stride's 12 measurements become a QR code, which turns a row of numbers into an image that a pretrained vision model can process. The severity label is never encoded.
3. **Model.** An ImageNet ResNet (18 or 50 layers) gets a single regression output and is fine-tuned with L1 loss.
4. **Evaluation.** MAE, R, R², MSE and RMSE, always beside classical models trained on the same rows and a baseline that predicts the median.

| Group | Severity target | Direction |
|---|---|---|
| ALS | Months since diagnosis | Higher means longer illness |
| HD | UHDRS total functional capacity, 0 to 13 | Lower means more severe |
| PD | Hoehn and Yahr stage | Higher means more severe |

## Two ways to split the data

Each person contributes many strides, so the way the data is split changes what a score means.

- **Stride split** follows the thesis. Strides are divided at random, so one person's strides can sit in both the training and the test set, and a model can score well by recognising the person.
- **Subject split** keeps each person entirely in one set. It measures performance on someone new, which is what a clinic would need.

## Improved method: stride windows

One stride says little about disease severity. How much the walking pattern changes from stride to stride says more, and a model that sees strides one at a time cannot measure it. The third experiment therefore uses windows of 32 consecutive strides:

- **Gait summary models** (SVR, random forest and Extra Trees) use the level, variability, stride-to-stride change and left-right asymmetry of each window.
- **1D CNN** learns directly from the 12 measurements over time.
- **Gait map + ResNet** draws the window as a heat map, with measurements down and strides across. Unlike in a QR code, neighbouring pixels are related, which is what an image network expects.

People are always held out whole. Each person gets one averaged prediction, the cross-validation is repeated three times, and the MAE carries a 95% interval from resampling people. An age-only model checks for a shortcut, because the controls are younger than the patients. Scores for the patients alone show whether a model ranks severity or only detects disease.

## Results

<!-- results:start -->
### Stride windows (unseen people, one score per person)

**ALS and control**: months since diagnosis, 29 people, 5 of 5 folds, 3 repeats

| Model | MAE (95% interval) | R | R² | RMSE | Patients only: MAE | Patients only: R |
|---|---|---|---|---|---|---|
| Median | 8.21 (3.52 to 14.05) | n/a | -0.31 | 16.78 | 18.31 | n/a |
| Gait summary + SVR | 8.62 (4.29 to 14.10) | 0.22 | -0.21 | 16.12 | 13.04 | -0.03 |
| Gait summary + RF | 10.64 (5.88 to 16.48) | 0.27 | -0.53 | 18.13 | 18.31 | -0.04 |
| Gait summary + XT | 10.03 (5.57 to 15.55) | 0.26 | -0.35 | 17.04 | 16.56 | -0.11 |
| Age only | 9.02 (5.50 to 13.53) | 0.21 | 0.02 | 14.47 | 13.22 | 0.04 |
| 1D CNN | 8.26 (4.62 to 13.10) | 0.30 | 0.04 | 14.35 | 14.70 | -0.11 |
| Average of all models | 8.88 (4.74 to 14.06) | 0.28 | -0.14 | 15.64 | 14.63 | -0.08 |

**HD and control**: UHDRS total functional capacity, 36 people, 5 of 5 folds, 3 repeats

| Model | MAE (95% interval) | R | R² | RMSE | Patients only: MAE | Patients only: R |
|---|---|---|---|---|---|---|
| Median | 3.32 (2.29 to 4.44) | 0.03 | -0.29 | 4.67 | 5.00 | 0.13 |
| Gait summary + SVR | 1.75 (1.17 to 2.40) | 0.77 | 0.59 | 2.62 | 2.74 | 0.53 |
| Gait summary + RF | 1.48 (0.99 to 2.02) | 0.84 | 0.71 | 2.20 | 2.15 | 0.68 |
| Gait summary + XT | 1.54 (1.04 to 2.10) | 0.83 | 0.69 | 2.29 | 2.29 | 0.65 |
| Age only | 3.13 (2.42 to 3.87) | 0.33 | 0.11 | 3.89 | 3.30 | 0.49 |
| 1D CNN | 2.52 (1.74 to 3.38) | 0.63 | 0.17 | 3.73 | 3.80 | 0.43 |
| Average of all models | 1.61 (1.10 to 2.19) | 0.82 | 0.67 | 2.38 | 2.40 | 0.63 |

**PD and control**: Hoehn and Yahr stage, 31 people, 5 of 5 folds, 3 repeats

| Model | MAE (95% interval) | R | R² | RMSE | Patients only: MAE | Patients only: R |
|---|---|---|---|---|---|---|
| Median | 1.35 (0.82 to 1.90) | n/a | -0.80 | 2.03 | 2.80 | n/a |
| Gait summary + SVR | 0.79 (0.60 to 0.99) | 0.74 | 0.54 | 1.03 | 1.01 | 0.37 |
| Gait summary + RF | 0.76 (0.59 to 0.92) | 0.79 | 0.61 | 0.95 | 0.94 | 0.48 |
| Gait summary + XT | 0.70 (0.54 to 0.86) | 0.83 | 0.67 | 0.87 | 0.87 | 0.52 |
| Age only | 0.96 (0.73 to 1.22) | 0.62 | 0.38 | 1.19 | 1.02 | 0.16 |
| 1D CNN | 0.90 (0.71 to 1.11) | 0.70 | 0.46 | 1.11 | 1.19 | 0.48 |
| Average of all models | 0.74 (0.56 to 0.92) | 0.79 | 0.62 | 0.94 | 0.93 | 0.50 |

<details>
<summary>Single strides, random stride split (thesis protocol)</summary>

**ALS and control**: months since diagnosis, 6626 strides, 29 people, 5 of 5 folds

| Model | MAE | R | R² | MSE | RMSE | MAE per person |
|---|---|---|---|---|---|---|
| Median | 7.84 | -0.01 | -0.05 | 184.79 | 13.59 | 8.90 |
| KNN | 4.19 | 0.66 | 0.41 | 103.39 | 10.17 | 4.63 |
| MLP | 5.72 | 0.16 | -7.81 | 1549.62 | 39.37 | 5.53 |
| RF | 4.01 | 0.72 | 0.51 | 85.39 | 9.24 | 4.51 |
| XT | 4.02 | 0.73 | 0.52 | 83.63 | 9.14 | 4.53 |

**HD and control**: UHDRS total functional capacity, 8922 strides, 36 people, 5 of 5 folds

| Model | MAE | R | R² | MSE | RMSE | MAE per person |
|---|---|---|---|---|---|---|
| Median | 3.84 | n/a | -0.03 | 20.63 | 4.54 | 3.78 |
| KNN | 2.73 | 0.48 | 0.18 | 16.36 | 4.04 | 2.51 |
| MLP | 3.08 | 0.41 | 0.09 | 18.19 | 4.26 | 2.85 |
| RF | 2.70 | 0.55 | 0.29 | 14.15 | 3.76 | 2.57 |
| XT | 2.70 | 0.54 | 0.28 | 14.33 | 3.79 | 2.57 |

**PD and control**: Hoehn and Yahr stage, 7764 strides, 31 people, 5 of 5 folds

| Model | MAE | R | R² | MSE | RMSE | MAE per person |
|---|---|---|---|---|---|---|
| Median | 1.48 | n/a | -0.21 | 2.70 | 1.64 | 1.48 |
| KNN | 0.59 | 0.75 | 0.55 | 1.01 | 1.00 | 0.54 |
| MLP | 0.69 | 0.74 | 0.54 | 1.02 | 1.01 | 0.61 |
| RF | 0.59 | 0.78 | 0.60 | 0.89 | 0.95 | 0.56 |
| XT | 0.60 | 0.77 | 0.60 | 0.90 | 0.95 | 0.56 |

</details>

<details>
<summary>Single strides, subject split (people the model has never seen)</summary>

**ALS and control**: months since diagnosis, 6626 strides, 29 people, 5 of 5 folds

| Model | MAE | R | R² | MSE | RMSE | MAE per person |
|---|---|---|---|---|---|---|
| Median | 8.35 | -0.01 | -0.05 | 184.53 | 13.58 | 9.34 |
| KNN | 9.23 | 0.14 | -0.78 | 312.93 | 17.69 | 10.55 |
| MLP | 7.74 | 0.09 | -0.58 | 277.48 | 16.66 | 8.08 |
| RF | 8.94 | 0.15 | -0.70 | 299.22 | 17.30 | 10.48 |
| XT | 8.78 | 0.15 | -0.65 | 289.44 | 17.01 | 10.33 |

**HD and control**: UHDRS total functional capacity, 8922 strides, 36 people, 5 of 5 folds

| Model | MAE | R | R² | MSE | RMSE | MAE per person |
|---|---|---|---|---|---|---|
| Median | 3.48 | -0.11 | -0.09 | 17.92 | 4.23 | 3.56 |
| KNN | 2.87 | 0.47 | 0.10 | 14.90 | 3.86 | 2.63 |
| MLP | 4.30 | 0.11 | -8.35 | 154.25 | 12.42 | 4.02 |
| RF | 2.79 | 0.51 | 0.19 | 13.31 | 3.65 | 2.60 |
| XT | 2.79 | 0.51 | 0.20 | 13.21 | 3.63 | 2.62 |

**PD and control**: Hoehn and Yahr stage, 7764 strides, 31 people, 5 of 5 folds

| Model | MAE | R | R² | MSE | RMSE | MAE per person |
|---|---|---|---|---|---|---|
| Median | 1.43 | 0.05 | -0.04 | 2.32 | 1.52 | 1.44 |
| KNN | 1.04 | 0.48 | 0.13 | 1.95 | 1.40 | 0.95 |
| MLP | 1.02 | 0.51 | 0.16 | 1.87 | 1.37 | 0.93 |
| RF | 1.03 | 0.50 | 0.19 | 1.80 | 1.34 | 0.97 |
| XT | 1.03 | 0.50 | 0.20 | 1.78 | 1.33 | 0.96 |

</details>
<!-- results:end -->

The ResNet models need a GPU and ImageNet weights, and are trained by the [Colab notebook](notebooks/train_colab.ipynb). Their rows appear here once it has been run.

### Figures reported in the 2023 thesis

These come from the original work on a random stride split. They are listed for reference and were not produced by the code in this repository.

| Group | MAE | R | R² | MSE | RMSE |
|---|---|---|---|---|---|
| ALS and control | 2.73 | 0.86 | 0.74 | 26.22 | 5.12 |
| HD and control | 1.32 | 0.85 | 0.72 | 5.80 | 2.41 |
| PD and control | 0.54 | 0.81 | 0.66 | 0.83 | 0.91 |

The thesis R² is the square of R. This repository computes R² as 1 − RSS/TSS, which also penalises biased predictions, so the two columns are not directly comparable.

## Run it

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbdulMalikBaltek-oss/gait-severity-prediction/blob/main/notebooks/train_colab.ipynb)

```bash
git clone https://github.com/AbdulMalikBaltek-oss/gait-severity-prediction
cd gait-severity-prediction
pip install -e ".[dev]"

gaitsev download                                   # fetch the data and verify checksums
gaitsev run --config configs/stride_split.yaml     # thesis protocol
gaitsev run --config configs/subject_split.yaml    # unseen people
gaitsev run --config configs/windows.yaml          # improved method; --no-resnet runs on a laptop
gaitsev report                                     # write the tables into this README
```

A GPU is recommended for the ResNet. Add `--no-cnn` for the classical models alone, which run on a laptop, or `--arch resnet18` for a lighter network.

To try the pipeline without the real data:

```bash
gaitsev demo
gaitsev run --config configs/subject_split.yaml --data demo/data --out demo/results --no-cnn
```

The demo data is random, so its scores carry no meaning.

## Changes from the 2023 version

- Oversampling is applied to training rows only, so no synthetic copy of a test stride reaches training.
- In the subject split, Huntington controls score 13 (normal). The dataset file stores 0 as a placeholder for controls, and 0 is the most severe score on that scale. The stride split keeps the 0.
- Elapsed time is dropped as an input because it records when a stride happened, not how the person walks.
- QR codes use a fixed size, mask and number format, so each digit always sits in the same place in the image.

## Limitations

- 64 people is a small sample, so the intervals are wide and the results need confirming on another dataset.
- Months since diagnosis measures the duration of ALS, which is only a proxy for its severity.
- Several models were compared on the same people, so the best score in each table is slightly optimistic.
- This is a research project and is not suitable for diagnosis or treatment decisions.

## Repository layout

```
configs/      experiment settings
notebooks/    end-to-end Colab notebook
src/gaitsev/  data, QR encoding, stride windows, splits, models, metrics, reporting
tests/        automated tests, run on every push
```

## References

- Hausdorff JM et al. *Journal of Applied Physiology* 88:2045–2053, 2000. Original dataset study.
- [Gait in Neurodegenerative Disease Database](https://physionet.org/content/gaitndd/1.0.0/), PhysioNet, Open Data Commons Attribution License v1.0. The data is downloaded at run time and is not included here.
- Erdaş ÇB, Sümer E, Kibaroğlu S. CNN-based severity prediction of neurodegenerative diseases using gait data. *Digital Health* 8, 2022. [doi:10.1177/20552076221075147](https://doi.org/10.1177/20552076221075147)
- He K et al. Deep residual learning for image recognition. CVPR 2016. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)

Code released under the MIT License.
