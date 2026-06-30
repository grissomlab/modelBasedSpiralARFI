# Data

This folder contains the MR-ARFI datasets used in the following paper:

> **Alternating-contrast single-shot spiral MR-ARFI with model-based displacement map reconstruction**  
> *Magnetic Resonance in Medicine*, 2025.  
> DOI: [10.1002/mrm.70066](https://doi.org/10.1002/mrm.70066)

The processing script (`proc_spiral_arfi.py`) must be configured for each dataset individually. These data contain the complex MR data and the motion encoding gradient strength and duration.

## Datasets

| Scan # | File | Free-Field Pressure (MPa) | Number of Slices | Triggering Method |
|--------|------|--------------------------|------------------|-------------------|
| 9  | `Scan09_NoFUS.mat`   | 0 (no FUS) | 6 | N/A         |
| 14 | `Scan14_6slAlt.mat`  | 2          | 6 | Alternating |
| 18 | `Scan18_1slAlt.mat`  | 2          | 1 | Alternating |
| 19 | `Scan19_1slSplit.mat` | 2         | 1 | Split       |
| 20 | `Scan20_6slAlt.mat`  | 4          | 6 | Alternating |
| 23 | `Scan23_1slAlt.mat`  | 4          | 1 | Alternating |
| 24 | `Scan24_1slSplit.mat` | 4         | 1 | Split       |
| 8  | `Scan08_6slAlt.mat`  | 7          | 6 | Alternating |
| 10 | `Scan10_1slAlt.mat`  | 7          | 1 | Alternating |
| 11 | `Scan11_1slSplit.mat` | 7         | 1 | Split       |

## EPI-ARFI Comparison Data

The following files contain 3D displacement maps acquired using the EPI-based MR-ARFI method described in the paper, provided for comparison with the spiral method. These data are processed displacement maps.

| File | Free-Field Pressure (MPa) |
|------|--------------------------|
| `EPIARFI_2MPaFF.nii` | 2 |
| `EPIARFI_4MPaFF.nii` | 4 |
| `EPIARFI_7MPaFF.nii` | 7 |
