# Mendelian Randomisation: Protein biomarkers and DLBCL risk
# Script 01: Data preparation
# - Loads gene coordinates, outcome GWAS, and analysis config
# - Saves intermediate data for use in downstream scripts
#
# BEFORE RUNNING: add your IEU OpenGWAS JWT token to ~/.Renviron:
#   OPENGWAS_JWT=your_token_here
# Then restart R. Never paste the token directly into this script.

library(metafor)
library(plyr)
library(rmeta)
library(data.table)
library(stringr)
library(meta)
library(httr)
library(jsonlite)
library(ieugwasr)

source("utils.R")


# =============================================================================
# IEU OpenGWAS authentication
# Token is read from the OPENGWAS_JWT environment variable (set in ~/.Renviron)
# =============================================================================

ieugwasr::check_access_token()


# =============================================================================
# Configuration
# =============================================================================

CIS_WINDOW  <- 5000000        # +/- 5 Mb around gene
P_THRESHOLD <- 5e-8           # Genome-wide significance

# LD clumping parameters
LD_CLUMP_KB  <- 10000         # 10,000 kb window
LD_CLUMP_R2  <- c(0.1, 0.01) # Run at both thresholds per expert recommendation
LD_CLUMP_P   <- 1             # Include all significant SNPs in clumping input


# =============================================================================
# Functions
# =============================================================================

# Get gene coordinates from Ensembl REST API (GRCh37)
get_coords <- function(gene, build = "GRCh37") {
  base_url <- ifelse(build == "GRCh37",
                     "https://grch37.rest.ensembl.org",
                     "https://rest.ensembl.org")

  url  <- paste0(base_url, "/lookup/symbol/homo_sapiens/", gene,
                 "?content-type=application/json")
  resp <- GET(url)

  if (status_code(resp) == 200) {
    info <- fromJSON(content(resp, "text"))
    chr  <- as.integer(sub("chr", "", info$seq_region_name))

    cat(sprintf("  %-10s chr%-2d: %12s - %12s\n",
                gene, chr,
                format(info$start, big.mark = ","),
                format(info$end,   big.mark = ",")))

    return(list(chr = chr, start = info$start, end = info$end))
  } else {
    warning("Could not find gene: ", gene)
    return(NULL)
  }
}


# =============================================================================
# Define proteins to analyse
# =============================================================================

proteins <- list(
  # === BAFF/APRIL PATHWAY ===
  TNFSF13B   = list(gene = "TNFSF13B",  pattern = "TNFSF13B:Q9Y275:OID20702.*\\.gz$"),  # BAFF
  TNFSF13    = list(gene = "TNFSF13",   pattern = "TNFSF13:O75888:OID20733.*\\.gz$"),    # APRIL
  TNFRSF13B  = list(gene = "TNFRSF13B", pattern = "TNFRSF13B:O14836:OID20702.*\\.gz$"), # TACI
  TNFRSF13C  = list(gene = "TNFRSF13C", pattern = "TNFRSF13C:Q96RJ3:OID20480.*\\.gz$"), # BAFF-R

  # === CD MARKERS ===
  CD8A       = list(gene = "CD8A",  pattern = "CD8A:P01732:OID21018.*\\.gz$"),
  FCER2      = list(gene = "FCER2", pattern = "FCER2:P06734:OID21133.*\\.gz$"),           # CD23
  CD38       = list(gene = "CD38",  pattern = "CD38:P28907:OID21316.*\\.gz$"),

  # === IL2/IL21 PATHWAY ===
  IL2        = list(gene = "IL2",   pattern = "IL2:P60568:OID20419.*\\.gz$"),
  IL2RA      = list(gene = "IL2RA", pattern = "IL2RA:P01589:OID20267.*\\.gz$"),           # CD25
  IL21R      = list(gene = "IL21R", pattern = "IL21R:Q9HBE5:OID30441.*\\.gz$"),

  # === IL6 FAMILY ===
  IL6        = list(gene = "IL6",   pattern = "IL6:P05231:OID20563.*\\.gz$"),
  IL6R       = list(gene = "IL6R",  pattern = "IL6R:P08887:OID20385.*\\.gz$"),
  IL6ST      = list(gene = "IL6ST", pattern = "IL6ST:P40189:OID20147.*\\.gz$"),           # gp130
  IL11       = list(gene = "IL11",  pattern = "IL11:P20809:OID20455.*\\.gz$"),

  # === TNF SUPERFAMILY ===
  TNF        = list(gene = "TNF",    pattern = "TNF:P01375:OID20473.*\\.gz$"),
  CD40       = list(gene = "CD40",   pattern = "CD40:P25942:OID20724.*\\.gz$"),            # TNFRSF5
  CD27       = list(gene = "CD27",   pattern = "CD27:P26842:OID21527.*\\.gz$"),            # TNFRSF7
  LTA        = list(gene = "LTA",    pattern = "LTA:P01374:OID20586.*\\.gz$"),             # Lymphotoxin-alpha
  LTB        = list(gene = "LTB",    pattern = "LTB:Q06643:OID31383.*\\.gz$"),             # Lymphotoxin-beta
  CD40LG     = list(gene = "CD40LG", pattern = "CD40LG:P29965:OID20616.*\\.gz$"),          # CD40 ligand
  FAS        = list(gene = "FAS",    pattern = "FAS:P25445:OID20316.*\\.gz$"),
  FASLG      = list(gene = "FASLG",  pattern = "FASLG:P48023:OID20665.*\\.gz$"),

  # === JAK/STAT PATHWAY ===
  IL10       = list(gene = "IL10", pattern = "IL10:P22301:OID20431.*\\.gz$"),
  IFNG       = list(gene = "IFNG", pattern = "IFNG:P01579:OID20495.*\\.gz$"),
  OSM        = list(gene = "OSM",  pattern = "OSM:P13725:OID20574.*\\.gz$"),               # Oncostatin M
  CSF2       = list(gene = "CSF2", pattern = "CSF2:P04141:OID30072.*\\.gz$"),              # GM-CSF

  # === CHEMOKINES ===
  CXCL13     = list(gene = "CXCL13", pattern = "CXCL13:O43927:OID21024.*\\.gz$"),
  CXCL12     = list(gene = "CXCL12", pattern = "CXCL12:P48061:OID20464.*\\.gz$"),
  CCL19      = list(gene = "CCL19",  pattern = "CCL19:Q99731:OID21030.*\\.gz$"),
  CCL21      = list(gene = "CCL21",  pattern = "CCL21:O00585:OID20686.*\\.gz$"),

  # === IL12 FAMILY ===
  IL12A_IL12B = list(gene = "IL12B", pattern = "IL12A_IL12B:P29459:P29460:OID21327.*\\.gz$")
)


# =============================================================================
# Verify rsID mapping files
# =============================================================================

cat("rsID MAPPING FILES\n")

needed_chrs <- c(1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 16, 17, 19, 20, 22, "X")
missing_chrs <- c()
found_chrs   <- c()

for (chr in needed_chrs) {
  file <- paste0("data/raw/olink_rsid_map_mac5_info03_b0_7_chr",
                 chr, "_patched_v2.tsv.gz")
  if (file.exists(file)) {
    found_chrs <- c(found_chrs, chr)
  } else {
    missing_chrs <- c(missing_chrs, chr)
  }
}

cat("Found:", length(found_chrs), "/", length(needed_chrs), "rsID mapping files\n")

if (length(missing_chrs) > 0) {
  cat("\n  WARNING: Missing rsID mapping files for chromosomes:",
      paste(missing_chrs, collapse = ", "), "\n")
  cat("  Proteins on these chromosomes will be skipped.\n")
} else {
  cat("  All required rsID mapping files present.\n")
}


# =============================================================================
# Get gene coordinates
# =============================================================================

cat("\nGENE COORDINATES\n")

protein_info <- list()
for (prot_id in names(proteins)) {
  gene_name <- if (prot_id == "IL12A_IL12B") "IL12B" else proteins[[prot_id]]$gene
  coords    <- get_coords(gene_name)

  if (!is.null(coords)) {
    protein_info[[prot_id]] <- c(proteins[[prot_id]], coords)
  }
}

cat("\nFound coordinates for", length(protein_info), "proteins\n")


# =============================================================================
# Load outcome data
# =============================================================================

cat("\nLOADING OUTCOME DATA\n")

outcome <- fread("data/raw/finngen_R12_DLBCL.gz")
cat("Loaded", nrow(outcome), "variants from FinnGen R12 DLBCL\n")


# =============================================================================
# Print analysis settings
# =============================================================================

cat("\nANALYSIS SETTINGS\n")
cat("Total proteins to analyze:", length(protein_info), "\n")
cat("cis-pQTL window: ±", CIS_WINDOW / 1000000, "Mb\n")
cat("P-value threshold:", P_THRESHOLD, "\n")
cat("Clumping: LD-based (IEU API)\n")
cat("  - Window:", LD_CLUMP_KB, "kb\n")
cat("  - LD thresholds: r² <", paste(LD_CLUMP_R2, collapse = " and r² < "), "\n")
cat("  - Reference: 1000 Genomes EUR\n")


# =============================================================================
# Save intermediate datasets for use in downstream scripts
# =============================================================================

dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)

# 1. protein_info — gene coordinates + file patterns for all 31 proteins
#    Used in: 02_MR_analysis.R, 03_reverse_MR.R, 04_sensitivity_somascan.R
saveRDS(protein_info, "data/processed/protein_info.rds")

# 2. outcome — FinnGen R12 DLBCL GWAS summary statistics
#    Loaded once here to avoid re-reading the large .gz file in every script
saveRDS(outcome, "data/processed/outcome_finngen_dlbcl.rds")

# 3. config — analysis parameters, so downstream scripts stay in sync
config <- list(
  CIS_WINDOW  = CIS_WINDOW,
  P_THRESHOLD = P_THRESHOLD,
  LD_CLUMP_KB = LD_CLUMP_KB,
  LD_CLUMP_R2 = LD_CLUMP_R2,
  LD_CLUMP_P  = LD_CLUMP_P
)
saveRDS(config, "data/processed/config.rds")

cat("\nINTERMEDIATE DATA SAVED\n")
cat("  data/processed/protein_info.rds\n")
cat("  data/processed/outcome_finngen_dlbcl.rds\n")
cat("  data/processed/config.rds\n")
cat("Load in downstream scripts with readRDS()\n")
