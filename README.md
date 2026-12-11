# Glioma Scar

Automated segmentation of post-surgical reactive scarring in glioblastoma MRI and radiomics-based progression-free survival (PFS) modeling.

This repository contains the code for our MIDL 2027 submission:

**Automated Post-Surgical Reactive Scarring Segmentation and Prognostic Evaluation in Post-Surgery Glioma MRI**

## Project Structure

```text
glioma-scar/
├── environment.yml
├── run_deep_ensemble.sh
├── run_predict_ensemble.sh
│
├── data_preparation/
│   ├── convert_fibrosis_to_nnunet_trainUPENN.py
│   ├── convert_fibrosis_to_nnunet_ucsdunlabeled.py
│   ├── task_configs.py
│   └── utils.py
│
├── nnUNet_results_pretrained/
│   └── ensemble_results_50ep/
│
└── scripts/
    ├── train_pfs_survival_ucsd.py
    └── ucsd_helpers.py
```

## Requirements

The project uses Python 3.10 and a Conda environment.

Create the environment using:

```bash
conda env create -f environment.yml
conda activate glioma-scar
```

## Main Components

- **Data preparation:** Conversion and preprocessing of UPENN-GBM and UCSD-PTGBM MRI datasets.
- **Segmentation:** Fine-tuning and inference using a five-model SSL3D-pretrained 3D U-Net ensemble.
- **Survival analysis:** Radiomics-based progression-free survival modeling using Cox proportional hazards models.

## Datasets

The study uses two publicly available datasets:

- [UPENN-GBM](https://www.cancerimagingarchive.net/collection/upenn-gbm/)
- [UCSD-PTGBM](https://www.cancerimagingarchive.net/collection/ucsd-ptgbm/)

Please refer to the original dataset publications and access requirements before downloading or using the data.

## Acknowledgements

This implementation builds upon the nnU-Net framework and pretrained 3D segmentation models. Please refer to the corresponding original publications and repositories when using these components.
