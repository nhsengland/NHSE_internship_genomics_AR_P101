# Cox-PASNet: Pathway-Structured Survival Modelling in DLBCL

This repository contains the analysis code for a Cox-PASNet deep learning survival model applied to Diffuse Large B-Cell Lymphoma (DLBCL), integrating pathway-structured gene expression with clinical variables (IPI, cell-of-origin subtype). The work was produced as part of a PhD Data Science Internship with NHS England.

The pipeline consists of four scripts, intended to be run in order:

---

## Scripts

### `00_preprocess_GSE181063_discovery.py`
Downloads and preprocesses the GSE181063 discovery cohort from GEO (n=670 after QC and IPI-complete filtering). Outputs a `preprocessed.pkl` file containing the variance-filtered gene expression matrix, full expression matrix, IPI features, survival labels, and cell-of-origin annotations.

### `00_preprocess_GSE10846_validation.py`
Downloads and preprocesses the GSE10846 validation cohort from GEO (n=233 R-CHOP-treated patients after filtering). Outputs a corresponding `preprocessed.pkl` for the validation cohort.

### `01_CoxPASNet_GSE181063_discovery.py`
Runs the Cox-PASNet discovery analysis on GSE181063. Implements nested cross-validation with hyperparameter optimisation (L2 regularisation, variance filter percentage, fusion alpha), pathway-structured sparse neural network training using 50 MSigDB Hallmark pathways, and late fusion with IPI and COO clinical features. Reports C-index performance and SHAP-based gene/pathway importance.

### `02_CoxPASNet_crosscohort_validation.py`
Transfers the optimised Cox-PASNet model trained on GSE181063 to the held-out GSE10846 cohort. Evaluates cross-cohort generalisation via C-index and time-dependent AUC, and reports stable pathway weights and top predictive genes in the validation setting.

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/cox-pasnet-dlbcl.git
cd cox-pasnet-dlbcl
```

### 2. Create and activate a conda environment

Python 3.10 is recommended. PyTorch CPU is sufficient unless you have a CUDA-enabled GPU.

```bash
conda create -n dlbcl python=3.10
conda activate dlbcl
```

### 3. Install dependencies

```bash
# Core scientific stack
pip install numpy pandas scipy matplotlib

# Machine learning / survival analysis
pip install scikit-learn scikit-survival

# Deep learning
pip install torch  # add --index-url https://download.pytorch.org/whl/cu118 for CUDA

# Interpretability
pip install shap

# GEO data download
pip install GEOparse

# Survival analysis utilities
pip install lifelines
```

Or install everything in one line:

```bash
pip install numpy pandas scipy matplotlib scikit-learn scikit-survival torch shap GEOparse lifelines
```

### 4. Create output directories

The scripts write results to local subdirectories. Create these before running:

```bash
mkdir -p results_gse181063 results_gse10846
```

### 5. Update file paths

Both preprocessing scripts and both model scripts contain a short configuration block at the top where you set local paths. Open each file and update the paths to match your directory structure before running.

---

## Usage

Run the scripts in order:

```bash
# Step 1 — preprocess both cohorts (downloads ~500 MB each from GEO on first run)
python 00_preprocess_GSE181063_discovery.py
python 00_preprocess_GSE10846_validation.py

# Step 2 — discovery analysis with nested CV and hyperparameter optimisation
python 01_CoxPASNet_GSE181063_discovery.py

# Step 3 — cross-cohort external validation
python 02_CoxPASNet_crosscohort_validation.py
```

The GEO series matrix files are cached locally after the first download, so re-runs of the preprocessing scripts are fast. Expected runtimes on a standard laptop (CPU only): preprocessing ~5–10 min per cohort; discovery training ~30–60 min depending on CV folds and hardware.

---

## Data

Both datasets are publicly available via NCBI GEO:

- **GSE181063** — Schmitz et al., discovery cohort
- **GSE10846** — Lenz et al., R-CHOP validation cohort

No data files are included in this repository. The preprocessing scripts handle all downloading and formatting.

---

## Reference

MSigDB Hallmark gene sets (v2023.2) are used for pathway structure. Cell-of-origin classification uses the consensus COO labels provided in each GEO deposit.
