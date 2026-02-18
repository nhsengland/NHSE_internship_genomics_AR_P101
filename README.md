# Mendelian Randomisation and Multimodal AI for DLBCL
## NHSE Genomics Unit - PhD Internship Project

### About the Project
[![status: experimental](https://github.com/GIScience/badges/raw/master/status/experimental.svg)](https://github.com/GIScience/badges#experimental)

This repository holds code for the NHSE Genomics Unit PhD internship project on Mendelian Randomisation (MR) analysis of protein biomarkers in Diffuse Large B-Cell Lymphoma (DLBCL). The project uses cis-pQTLs from the UK Biobank Pharma Proteomics Project (UKB-PPP) as genetic instruments to investigate whether circulating inflammatory and immune proteins have a causal effect on DLBCL risk, using FinnGen R12 as the outcome GWAS.

[Link to original project proposal](https://nhsx.github.io/nhsx-internship-projects/)

_**Note:** Only public or summary-level data are shared in this repository. Individual-level UKB-PPP data is not included._

---

### Project Structure

- The main analysis code is found in the `R/` folder (see Usage below)
- The accompanying [report](./reports/report.pdf) is available in the `reports/` folder
- More information about the model can be found in the [model card](./model_card.md)
- Raw data files (`.gz`, `.tar`, `.tsv.gz`) are excluded via `.gitignore` and not committed

---

### Built With

[![R v4.1](https://img.shields.io/badge/R-v4.1-blue.svg)](https://www.r-project.org/)

- `ieugwasr` — LD clumping via IEU OpenGWAS API
- `data.table` — fast loading of large GWAS summary statistics
- `meta` / `metafor` / `rmeta` — IVW meta-analysis and forest plots
- `httr` / `jsonlite` — Ensembl REST API queries for gene coordinates

---

### Getting Started

#### Installation

To get a local copy up and running follow these simple steps.

To clone the repo:

```bash
git clone https://github.com/AugusteRum/NHSE_internship_genomics_AR 
```

To install required R packages:

```r
install.packages(c("ieugwasr", "data.table", "meta", "metafor",
                   "rmeta", "httr", "jsonlite", "stringr"))
```

Set your IEU OpenGWAS API token (register at https://api.opengwas.io):

```r
Sys.setenv(OPENGWAS_JWT = "your_token_here")
```

---

### Usage

Update the file paths at the top of each script to point to your local data directory, then run scripts in order:

**`R/01_data_prep.R`** — Loads UKB-PPP pQTL summary statistics, extracts cis-SNPs (±5 Mb, P < 5×10⁻⁸), maps rsIDs using the Olink rsID mapping files, and performs LD clumping at r² < 0.1 and r² < 0.01 via the IEU OpenGWAS API.

**`R/02_MR_analysis_DLBCL.R`** — Harmonises exposure and outcome alleles, removes palindromic SNPs, and runs IVW, MR-Egger, and weighted median analyses for 31 proteins across immune pathways. Outputs forest plots and results tables per protein per clumping threshold.

#### Outputs

- `MR_results_[PROTEIN]/r2_0.1/` and `MR_results_[PROTEIN]/r2_0.01/` — per-protein results at each clumping threshold, including:
  - `[PROTEIN]_results.txt` — main IVW results
  - `[PROTEIN]_sensitivity.txt` — MR-Egger and weighted median (if ≥3 SNPs)
  - `[PROTEIN]_forest.pdf` — forest plot
- `MR_summary_all_proteins.txt` — combined results across all proteins with FDR correction

Results are reproducible given access to the same UKB-PPP and FinnGen R12 summary statistics.

#### Datasets

| Dataset | Description | Access |
|---|---|---|
| UKB-PPP | cis-pQTL GWAS summary statistics for ~3,000 plasma proteins (Olink) | Controlled — apply via UK Biobank |
| FinnGen R12 | DLBCL outcome GWAS | Public — [finngen.fi](https://www.finngen.fi/en/access_results) |
| 1000 Genomes EUR | LD reference panel | Public — via IEU OpenGWAS API |

---

### Roadmap

See the [open issues](https://github.com/nhsx/NHSE_internship_genomics_AR/issues) for a list of proposed features and known issues.

- [x] cis-pQTL extraction and LD clumping (dual r² thresholds)
- [x] IVW, MR-Egger, weighted median sensitivity analyses
- [x] FDR correction across 31 proteins
- [ ] SomaScan platform replication sensitivity analysis
- [ ] Colocalization analysis (coloc)

---

### Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature')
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
