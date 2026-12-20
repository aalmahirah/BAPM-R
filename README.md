# BAPM-R: Behavior-Aware Pattern Matrix Representation

Code for the paper *BAPM-R: A Behavior-Aware Pattern Matrix Representation for Robust Intrusion Detection in Industrial IoT Networks*.

This folder holds the scripts that produced the results reported in the paper. The scripts are kept exactly as they were run; only the folder layout is new.

## Datasets

The datasets are public and are not included here.

| Dataset | Source | File used |
|---|---|---|
| Edge-IIoTset | Ferrag et al., IEEE Access 2022 (Kaggle mirror) | `DNN-EdgeIIoT-dataset.csv` |
| CICIoT2023 | Neto et al., Sensors 2023 (Kaggle mirror, first release) | `train.csv` |
| CIC-DDoS2019 | Sharafaldin et al., ICCST 2019 (Kaggle mirror) | `01-12/*.csv` |

## Folder layout and what each part produces

| Folder | Paper section | Contents |
|---|---|---|
| `01_data_preparation` | Section 6.1, Table 2 | Fixed 80,000-record sample (seed 42), 80/20 split, leakage-column removal. One script per dataset, plus the manifests they wrote. CIC-DDoS2019 needs two scripts: preparation, then removal of the `Unnamed: 0` index column. |
| `02_methods` | Sections 4–7 | Baseline, PCA, autoencoder and BAPM-R under the FAIR STRESS V3 protocol, for each dataset (12 scripts). BAPM-R V3 for Edge-IIoTset and CIC-DDoS2019, V6 for CICIoT2023. |
| `03_multiseed_20seeds` | Section 7, Tables 4–6, Figures 4 and 5 | `RC1_Three_Datasets_20Seed_Validation_V4.py` runs the 12 scripts of `02_methods` for seeds 42, 52, …, 232 and computes means, 95% CIs, Wilcoxon tests with Holm correction and rank-biserial correlations. The CSV files are its outputs. |
| `04_ablation_20seeds` | Section 8, Tables 7–9, Figure 7 | Ablation A0–A7 over 20 seeds. |
| `05_roc_20seeds` | Figure 8 | ROC-AUC across datasets and stress levels. |
| `06_augmentation` | Section 7.5, Figure 6 | Baseline and BAPM-R trained with noise augmentation (all types, Gaussian only, substitution only), seeds 0–19. Has its own `README.md`. |
| `07_ciciot2023_iat_check` | Section 6.1 (data note) | Reads the CICIoT2023 test file and reports the IAT and Number distributions by class. `IAT_check_report.txt` is its output. |

## Requirements

Python 3.10 (the runs used 3.10.11 on Windows), with:

```
numpy
pandas<3
scikit-learn
lightgbm
scipy
tensorflow      # autoencoder scripts only
matplotlib      # figure scripts only
```

## How to run

1. Download the datasets.
2. In each script, set the input and output paths at the top of the file. The scripts contain the absolute Windows paths used in the original runs (for example `D:\BAPM_Research_Framework_RC\...`); replace them with your own.
3. Run `01_data_preparation` for each dataset. All methods must use the same prepared train/test files.
4. Run the scripts in `02_methods` for a single seed, or `03_multiseed_20seeds/RC1_Three_Datasets_20Seed_Validation_V4.py` for all 20 seeds and the statistics.
5. Ablation, ROC and augmentation runs are in folders 04–06.

## Protocol summary

- Every learned operation (imputation, encoding, winsorization, scaling, PCA, autoencoder, BAPM-R scoring and selection, LightGBM, threshold) is fitted on the training partition only.
- The threshold is selected on a validation split of the training partition and kept fixed for the clean and stress conditions.
- Stress is applied to the locked test partition only: Gaussian noise (σ = 0.05, 0.10, 0.20) on continuous features and valid-value substitution (2%, 5%, 10%) on discrete features. Stress seeds are fixed, so all methods see identical perturbed test data.

## Note on CICIoT2023

The CICIoT2023 copy used is the first release, in which `IAT` carries part of the capture clock and `Number` reflects how records were built. See Section 9.1 of the paper and `07_ciciot2023_iat_check`.
