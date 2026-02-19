# Mendelian Randomisation: Protein biomarkers and DLBCL risk
# Analysis of multiple proteins using cis-pQTLs from UKB-PPP

library(metafor)
library(plyr)
library(rmeta)
library(data.table)
library(stringr)
library(meta)
library(httr)
library(jsonlite)
library(ieugwasr)  


# Set your IEU OpenGWAS API token
ieugwasr::check_access_token()
Sys.setenv(OPENGWAS_JWT="eyJhbGciOiJSUzI1NiIsImtpZCI6ImFwaS1qd3QiLCJ0eXAiOiJKV1QifQ.eyJpc3MiOiJhcGkub3Blbmd3YXMuaW8iLCJhdWQiOiJhcGkub3Blbmd3YXMuaW8iLCJzdWIiOiJzY2FyQGxlZWRzLmFjLnVrIiwiaWF0IjoxNzcwODEyMzMxLCJleHAiOjE3NzIwMjE5MzF9.d8AZm1olrjndeNCRwmJT7_P_RZCemovUuxXSF4Qm7eXdkRjG13EYv3N9dCOWY6Y5NTM5Sul8wLUDJ7OszS4fPOD3RRhearz3ay_kEuUtAeLM-FH7M6rCNUgi9Rlmk8rW_tYSc_LCLe5apzhHWRrL1wWmSrI3XaZAjpoGr5zyRGM_wje3tiU8LJuTSuZ38pzORBCLBNm0jP-T0E_y6o-wcgAItY2LV6i0FRevXdvwEc9ih_VXzn-aQZzXA6P6YayMlg1IOosB3fzw3ZbC2DZUiUYYMeZDsh-4VqoZUs2RIztHIoVfVoShD4OdfX36k21G64o_l4bWVFSzRp0BkzSD1Q")
setwd("/Users/scar/Downloads/") # change to your working directory


# Configuration

# Analysis parameters
CIS_WINDOW <- 5000000      # +/- 5Mb around gene
P_THRESHOLD <- 5e-8        # Genome-wide significance

# LD clumping parameters
LD_CLUMP_KB  <- 250        # 250 kb window
LD_CLUMP_R2  <- c(0.1, 0.01)  # Run at both thresholds per expert recommendation
LD_CLUMP_P   <- 1          # Include all significant SNPs


# Functions

# Get gene coordinates from Ensembl
get_coords <- function(gene, build = "GRCh37") {
  base_url <- ifelse(build == "GRCh37", 
                     "https://grch37.rest.ensembl.org",
                     "https://rest.ensembl.org")
  
  url <- paste0(base_url, "/lookup/symbol/homo_sapiens/", gene, 
                "?content-type=application/json")
  
  resp <- GET(url)
  
  if(status_code(resp) == 200) {
    info <- fromJSON(content(resp, "text"))
    chr  <- as.integer(sub("chr", "", info$seq_region_name))
    
    cat(sprintf("  %-10s chr%-2d: %12s - %12s\n", 
                gene, chr,
                format(info$start, big.mark=","),
                format(info$end, big.mark=",")))
    
    return(list(chr = chr, start = info$start, end = info$end))
  } else {
    warning("Could not find gene: ", gene)
    return(NULL)
  }
}

# LD-based clumping using IEU GWAS API
# Runs clumping at each r² threshold in LD_CLUMP_R2 and returns a named list,
# e.g. list(r2_0.1 = <data.frame>, r2_0.01 = <data.frame>)
ld_clump_variants <- function(dat, kb = LD_CLUMP_KB, r2_thresholds = LD_CLUMP_R2, p = LD_CLUMP_P) {
  
  clump_input <- data.frame(
    rsid = dat$rsid,
    pval = dat$pval,
    id   = "exposure"
  )
  clump_input <- clump_input[!is.na(clump_input$rsid), ]
  
  if(nrow(clump_input) == 0) {
    warning("No valid rsIDs for clumping")
    return(setNames(lapply(r2_thresholds, function(x) dat[0, ]),
                    paste0("r2_", r2_thresholds)))
  }
  
  results <- lapply(r2_thresholds, function(r2) {
    cat("  LD clumping: window =", kb, "kb, r² <", r2, "\n")
    
    clumped <- ld_clump(
      dat      = clump_input,
      clump_kb = kb,
      clump_r2 = r2,
      clump_p  = p,
      pop      = "EUR"
    )
    
    out <- dat[dat$rsid %in% clumped$rsid, ]
    cat("  ->", nrow(dat), "SNPs in,", nrow(out), "SNPs retained\n")
    out
  })
  
  names(results) <- paste0("r2_", r2_thresholds)
  return(results)
}

# IVW analysis
ivw_est <- function(bx, by, sx, sy) {
  fit <- summary(lm(by ~ bx - 1, weights = sy^-2))
  
  beta     <- fit$coef[1, 1]
  se       <- fit$coef[1, 2] / min(fit$sigma, 1)
  df       <- length(by) - 1
  pval     <- 2 * (1 - pt(abs(beta/se), df))
  ci_lower <- beta + (-1 * qt(df = df, 0.975) * se)
  ci_upper <- beta + (1  * qt(df = df, 0.975) * se)
  
  return(list(beta = beta, se = se, 
              lower = ci_lower, upper = ci_upper, 
              pval = pval))
}

# MR-Egger
egger_est <- function(bx, by, sx, sy) {
  fit <- summary(lm(by ~ bx, weights = sy^-2))
  df  <- length(by) - 2
  
  # Slope (causal estimate)
  beta          <- fit$coef[2, 1]
  se_beta       <- fit$coef[2, 2] / min(fit$sigma, 1)
  pval_beta     <- 2 * (1 - pt(abs(beta/se_beta), df))
  ci_lower_beta <- beta + (-1 * qt(df = df, 0.975) * se_beta)
  ci_upper_beta <- beta + (1  * qt(df = df, 0.975) * se_beta)
  
  # Intercept (pleiotropy test)
  alpha          <- fit$coef[1, 1]
  se_alpha       <- fit$coef[1, 2] / min(fit$sigma, 1)
  pval_alpha     <- 2 * (1 - pt(abs(alpha/se_alpha), df))
  ci_lower_alpha <- alpha + (-1 * qt(df = df, 0.975) * se_alpha)
  ci_upper_alpha <- alpha + (1  * qt(df = df, 0.975) * se_alpha)
  
  return(list(
    beta = beta, se_beta = se_beta,
    lower_beta = ci_lower_beta, upper_beta = ci_upper_beta,
    pval_beta = pval_beta,
    alpha = alpha, se_alpha = se_alpha,
    lower_alpha = ci_lower_alpha, upper_alpha = ci_upper_alpha,
    pval_alpha = pval_alpha
  ))
}

# Weighted median
wm_est <- function(betas, weights) {
  n           <- length(betas)
  ord         <- order(betas)
  betas_ord   <- betas[ord]
  weights_ord <- weights[ord]
  
  cumsum_w  <- cumsum(weights_ord)
  total_w   <- cumsum_w[n]
  percentiles <- (100 / total_w) * (cumsum_w - weights_ord/2)
  
  if(min(abs(percentiles - 50)) == 0) {
    idx <- which(percentiles == 50)
    return(list(beta = betas_ord[idx]))
  }
  
  below_50   <- sum(percentiles < 50)
  idx1       <- below_50
  idx2       <- below_50 + 1
  median_beta <- betas_ord[idx1] + 
    (50 - percentiles[idx1]) * (betas_ord[idx2] - betas_ord[idx1]) / 
    (percentiles[idx2] - percentiles[idx1])
  
  return(list(beta = median_beta))
}


# Define proteins to analyse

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


# Verify rsID mapping files

cat("rsID MAPPING FILES\n")

needed_chrs <- c(1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 16, 17, 19, 20, 22, "X")
missing_chrs <- c()
found_chrs   <- c()

for(chr in needed_chrs) {
  file <- paste0("olink_rsid_map_mac5_info03_b0_7_chr", chr, "_patched_v2.tsv.gz")
  if(file.exists(file)) {
    found_chrs <- c(found_chrs, chr)
  } else {
    missing_chrs <- c(missing_chrs, chr)
  }
}

cat("Found:", length(found_chrs), "/", length(needed_chrs), "rsID mapping files\n")

if(length(missing_chrs) > 0) {
  cat("\n⚠ WARNING: Missing rsID mapping files for chromosomes:", 
      paste(missing_chrs, collapse=", "), "\n")
  cat("Proteins on these chromosomes will be skipped.\n")
} else {
  cat("✓ All required rsID mapping files present!\n")
}


# Get gene coordinates

protein_info <- list()
for(prot_id in names(proteins)) {
  gene_name <- if(prot_id == "IL12A_IL12B") "IL12B" else proteins[[prot_id]]$gene
  coords    <- get_coords(gene_name)
  
  if(!is.null(coords)) {
    protein_info[[prot_id]] <- c(proteins[[prot_id]], coords)
  }
}

cat("\nFound coordinates for", length(protein_info), "proteins\n")


# Load outcome data

cat("LOADING OUTCOME DATA\n")

setwd("/Users/scar/Downloads/IL10_P22301_OID20431_v1_Inflammation")
outcome <- fread("finngen_R12_DLBCL.gz")
cat("Loaded", nrow(outcome), "variants from FinnGen R12 DLBCL\n")
setwd("/Users/scar/Downloads/")


# Print analysis settings

cat("ANALYSIS SETTINGS\n")
cat("Total proteins to analyze:", length(protein_info), "\n")
cat("cis-pQTL window: ±", CIS_WINDOW/1000000, "Mb\n")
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
#    Used in: 02_MR_analysis_DLBCL.R, 03_sensitivity_somascan.R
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
