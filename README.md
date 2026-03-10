# Mendelian Randomisation of Inflammatory Proteins and DLBCL Risk
## NHSE Genomics Unit - PhD Internship Project

### About the Project
[![status: experimental](https://github.com/GIScience/badges/raw/master/status/experimental.svg)](https://github.com/GIScience/badges#experimental)

This repository contains code for the NHSE Genomics Unit PhD internship project investigating whether circulating inflammatory and immune proteins have a causal effect on Diffuse Large B-Cell Lymphoma (DLBCL) risk using Mendelian Randomisation (MR).

The analysis uses cis-pQTLs from the UK Biobank Pharma Proteomics Project (UKB-PPP, Olink) as genetic instruments across 31 proteins spanning the BAFF/APRIL, IL-6, TNF superfamily, JAK/STAT, and chemokine pathways, with FinnGen R12 DLBCL as the outcome GWAS. A SomaScan-based sensitivity analysis replicates key findings using deCODE genetics data (Ferkingstad et al. 2021). A reverse MR analysis tests whether DLBCL causally affects protein levels.

[Link to original project proposal](https://nhsx.github.io/nhsx-internship-projects/)

_**Note:** Only code is shared in this repository. Individual-level UKB-PPP data and raw GWAS summary statistics are excluded via `.gitignore` and must be obtained separately (see Datasets below)._

---

### Project Structure
```
NHSE_internship_genomics_AR/
├── R/                        ← analysis scripts (run in order)
├── python/                   ← multimodal survival analysis notebooks
├── data/
│   ├── raw/                  ← place input data files here (not committed)
│   └── processed/            ← generated automatically by scripts
├── reports/                  ← output report PDF
├── docs/
└── .gitignore
```

- The main analysis code is in `R/`
- The accompanying [report](./reports/report.pdf) is in `reports/`
- More information about the model can be found in the [model card](./model_card.md)
- Raw data files are excluded via `.gitignore` and must be downloaded separately

---

### Built With

[![R v4.1](https://img.shields.io/badge/R-v4.1-blue.svg)](https://www.r-project.org/)

- `ieugwasr` — LD clumping via IEU OpenGWAS API
- `data.table` — fast loading of large GWAS summary statistics
- `meta` / `metafor` / `rmeta` — IVW meta-analysis and forest plots
- `httr` / `jsonlite` — Ensembl REST API queries for gene coordinates

---

### Getting Started

#### 1. Clone the repository
```bash
git clone https://github.com/AugusteRum/NHSE_internship_genomics_AR
cd NHSE_internship_genomics_AR
```

#### 2. Install required R packages
```r
install.packages(c("ieugwasr", "data.table", "meta", "metafor",
                   "rmeta", "httr", "jsonlite", "stringr"))
```

#### 3. Set up your OpenGWAS API token

Register at https://api.opengwas.io to obtain a token, then add it to your `~/.Renviron` file:
```
OPENGWAS_JWT=your_token_here
```

Restart R after saving. You can open `.Renviron` directly from R with:
```r
usethis::edit_r_environ()
```

#### 4. Place data files in `data/raw/`
```
data/raw/
├── finngen_R12_DLBCL.gz
├── olink_rsid_map_mac5_info03_b0_7_chr1_patched_v2.tsv.gz
├── olink_rsid_map_mac5_info03_b0_7_chr2_patched_v2.tsv.gz
├── ... (one file per chromosome)
├── [UKB-PPP protein .tar files, e.g. TNF:P01375:OID20473_v1.tar]
└── [deCODE SomaScan files, e.g. 5936_53_TNF_TNF_a.txt.gz]
```

See the Datasets table below for download instructions.

---

### Usage

All scripts use relative paths and should be run from the project root directory. Run scripts in order — each script depends on outputs from the previous one.

**`R/01_data_prep.R`**
Loads UKB-PPP pQTL summary statistics for 31 proteins, retrieves gene coordinates from Ensembl GRCh37, extracts cis-SNPs (±5 Mb, P < 5×10⁻⁸), maps rsIDs using the Olink rsID mapping files, and saves intermediate data to `data/processed/`.

**`R/02_MR_analysis_DLBCL.R`**
Runs IVW, MR-Egger, and weighted median MR analyses for all 31 proteins at two LD clumping thresholds (r² < 0.1 and r² < 0.01). Harmonises alleles, removes palindromic SNPs, computes F-statistics, and applies FDR correction across proteins.

**`R/03_sensitivity_somascan.R`**
Replicates forward MR findings for TNF, IL6R, CSF2, and CD40 using deCODE SomaScan pQTL data (Ferkingstad et al. 2021, Nature Genetics) as an independent proteomics platform.

**`R/04_reverse_MR.R`**
Tests reverse causation — whether DLBCL causally affects circulating protein levels — for proteins significant in the forward MR. Uses FinnGen R12 DLBCL GWAS variants as instruments.

#### Outputs

- `MR_results_[PROTEIN]/r2_0.1/` and `MR_results_[PROTEIN]/r2_0.01/`
  - `[PROTEIN]_results.txt` — main IVW results (OR, 95% CI, P-value)
  - `[PROTEIN]_sensitivity.txt` — MR-Egger and weighted median (if ≥3 SNPs)
  - `[PROTEIN]_forest.pdf` — forest plot
- `MR_summary_all_proteins.txt` — combined results across all 31 proteins with FDR correction
- `MR_somascan_summary.txt` — SomaScan replication results
- `reverse_MR_summary.txt` — reverse MR results

---

### Datasets

| Dataset | Description | Access |
|---|---|---|
| UKB-PPP (Olink) | cis-pQTL GWAS summary statistics for ~3,000 plasma proteins | Controlled — apply via [UK Biobank](https://www.ukbiobank.ac.uk/) |
| FinnGen R12 | DLBCL outcome GWAS summary statistics | Public — [finngen.fi](https://www.finngen.fi/en/access_results) |
| deCODE SomaScan | pQTL data for replication (Ferkingstad et al. 2021) | Public — [decode.is](https://www.decode.com/summarydata/) |
| 1000 Genomes EUR | LD reference panel for clumping | Public — via IEU OpenGWAS API (automatic) |

---

### Roadmap

- [x] cis-pQTL extraction and LD clumping (dual r² thresholds: 0.1 and 0.01)
- [x] IVW, MR-Egger, weighted median sensitivity analyses
- [x] FDR correction across 31 proteins
- [x] SomaScan platform replication sensitivity analysis
- [x] Reverse MR analysis
- [ ] Colocalisation analysis (coloc)

---

### Contributing

Contributions are welcome.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

_See [CONTRIBUTING.md](./CONTRIBUTING.md) for detailed guidance._

---

### License

Unless stated otherwise, the codebase is released under [the MIT Licence][mit].
This covers both the codebase and any sample code in the documentation.

_See [LICENCE](./LICENCE) for more information._

The documentation is [© Crown copyright][copyright] and available under the terms of the [Open Government 3.0][ogl] licence.

[mit]: LICENCE
[copyright]: http://www.nationalarchives.gov.uk/information-management/re-using-public-sector-information/uk-government-licensing-framework/crown-copyright/
[ogl]: http://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/

---

### Contact

To find out more about the [Analytics Unit](https://www.nhsx.nhs.uk/key-tools-and-info/nhsx-analytics-unit/) visit our [project website](https://nhsx.github.io/AnalyticsUnit/projects.html) or get in touch at [datascience@nhs.net](mailto:datascience@nhs.net).
