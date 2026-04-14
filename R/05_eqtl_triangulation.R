# Mendelian Randomisation: eQTL triangulation
# Script 05: GTEx v11 + eQTLGen eQTL extraction and eQTL-based MR
# - Extracts whole blood cis-eQTLs for 31 inflammatory proteins
# - Uses GTEx v11 as primary source; eQTLGen as fallback for genes not in GTEx
# - Runs eQTL-MR against FinnGen R12 DLBCL as a triangulation sensitivity check
#
# Requires: 01_data_prep.R to have been run first (for outcome RDS)
#
# BEFORE RUNNING: add your IEU OpenGWAS JWT token to ~/.Renviron:
#   OPENGWAS_JWT=your_token_here
# Then restart R. Never paste the token directly into this script.

# install.packages(c("arrow", "dplyr", "data.table", "remotes"))
# remotes::install_github("MRCIEU/TwoSampleMR")
# BiocManager::install("biomaRt")

library(arrow)
library(dplyr)
library(data.table)
library(biomaRt)
library(TwoSampleMR)
library(ieugwasr)

source("utils.R")


# =============================================================================
# IEU OpenGWAS authentication
# Token is read from the OPENGWAS_JWT environment variable (set in ~/.Renviron)
# =============================================================================

ieugwasr::check_access_token()


# =============================================================================
# Configuration — mirrors 02_MR_analysis.R for consistency
# =============================================================================

# Relaxed p-threshold for eQTL instruments (eQTL data; not GWS-level)
# Four low-instrument genes (LTA, TNF, IL2RA, IL21R) use a further-relaxed
# threshold of 5e-5 in the rescue step below.
EQTL_P_THRESHOLD <- 5e-6
EQTL_P_RESCUE    <- 5e-5    # for genes with no instruments at 5e-6

LD_CLUMP_R2 <- 0.01         # strict threshold only — fewer eQTL instruments
LD_CLUMP_KB <- 10000
LD_CLUMP_P  <- 1


# =============================================================================
# 1. DEFINE 31 GENES OF INTEREST
# =============================================================================

genes_of_interest <- c(
  # BAFF/APRIL pathway
  "TNFSF13B", "TNFSF13", "TNFRSF13B", "TNFRSF13C",
  # CD markers
  "CD8A", "FCER2", "CD38",
  # IL2/IL21 pathway
  "IL2", "IL2RA", "IL21R",
  # IL6 family
  "IL6", "IL6R", "IL6ST", "IL11",
  # TNF superfamily
  "TNF", "CD40", "CD27", "LTA", "LTB", "CD40LG", "FAS", "FASLG",
  # JAK/STAT pathway
  "IL10", "IFNG", "OSM", "CSF2",
  # Chemokines
  "CXCL13", "CXCL12", "CCL19", "CCL21",
  # IL12 family
  "IL12A", "IL12B"
)


# =============================================================================
# 2. MAP GENE SYMBOLS TO ENSEMBL IDs USING biomaRt
# =============================================================================

cat("Querying Ensembl for gene ID mappings...\n")

mart <- useMart("ensembl",
                dataset = "hsapiens_gene_ensembl",
                host = "https://useast.ensembl.org")

gene_map <- getBM(
  attributes = c("hgnc_symbol", "ensembl_gene_id", "gene_biotype"),
  filters    = c("hgnc_symbol", "biotype"),
  values     = list(genes_of_interest, "protein_coding"),
  mart       = mart
)

cat("Mapped", nrow(gene_map), "genes to Ensembl IDs\n")

unmapped <- setdiff(genes_of_interest, gene_map$hgnc_symbol)
if (length(unmapped) > 0) {
  cat("WARNING: The following genes did not map to Ensembl IDs:\n")
  print(unmapped)
}

ensembl_ids <- gene_map$ensembl_gene_id


# =============================================================================
# 3. LOAD GTEx v11 WHOLE BLOOD SIGNIFICANT PAIRS
# =============================================================================

gtex_dir <- "data/raw"
whole_blood_file <- file.path(gtex_dir, "Whole_Blood.v11.signif_pairs.parquet")

if (!file.exists(whole_blood_file)) {
  parquet_files <- list.files(gtex_dir, pattern = "Whole_Blood.*signif_pairs.*parquet",
                              recursive = TRUE, full.names = TRUE)
  if (length(parquet_files) > 0) {
    whole_blood_file <- parquet_files[1]
    cat("Found whole blood file:", whole_blood_file, "\n")
  } else {
    stop("Could not find Whole_Blood signif_pairs parquet file. Check gtex_dir path.")
  }
}

cat("Loading GTEx v11 whole blood eQTL data...\n")
wb_eqtl <- read_parquet(whole_blood_file)
cat("Loaded", nrow(wb_eqtl), "significant variant-gene pairs\n")


# =============================================================================
# 4. FILTER TO GENES OF INTEREST
# =============================================================================

wb_eqtl <- wb_eqtl %>%
  mutate(gene_id_base = sub("\\..*", "", phenotype_id))

wb_filtered <- wb_eqtl %>%
  filter(gene_id_base %in% ensembl_ids)

cat("Found", nrow(wb_filtered), "eQTL pairs for your genes\n")

wb_filtered <- wb_filtered %>%
  left_join(dplyr::select(gene_map, hgnc_symbol, ensembl_gene_id),
            by = c("gene_id_base" = "ensembl_gene_id")) %>%
  rename(gene_name = hgnc_symbol)


# =============================================================================
# 5. LOAD eGENES FILE TO GET rsIDs
# =============================================================================

egenes_file <- file.path(gtex_dir, "Whole_Blood.v11.eGenes.txt.gz")

if (!file.exists(egenes_file)) {
  egenes_files <- list.files(gtex_dir, pattern = "Whole_Blood.*eGenes.*\\.gz",
                             recursive = TRUE, full.names = TRUE)
  if (length(egenes_files) > 0) {
    egenes_file <- egenes_files[1]
    cat("Found eGenes file:", egenes_file, "\n")
  } else {
    warning("Could not find eGenes file — rsIDs will not be added.")
    egenes_file <- NULL
  }
}

if (!is.null(egenes_file)) {
  cat("Loading eGenes file for rsID mapping...\n")
  egenes <- read.table(egenes_file, header = TRUE, sep = "\t",
                       stringsAsFactors = FALSE)

  rsid_map <- egenes %>%
    dplyr::select(variant_id, rs_id_dbSNP157_GRCh38p14) %>%
    dplyr::distinct()

  wb_filtered <- wb_filtered %>%
    left_join(rsid_map, by = "variant_id")

  cat("rsIDs added.\n")
}


# =============================================================================
# 6. PARSE VARIANT_ID INTO GENOMIC COORDINATES
# =============================================================================

wb_filtered <- wb_filtered %>%
  mutate(
    chr = sub("_.*", "", variant_id),
    pos = as.integer(sub("^[^_]+_([^_]+)_.*", "\\1", variant_id)),
    ref = sub("^[^_]+_[^_]+_([^_]+)_.*", "\\1", variant_id),
    alt = sub("^[^_]+_[^_]+_[^_]+_([^_]+)_.*", "\\1", variant_id)
  )


# =============================================================================
# 7. FORMAT GTEx RESULTS FOR TwoSampleMR
# =============================================================================

gtex_for_mr <- wb_filtered %>%
  transmute(
    SNP           = coalesce(rs_id_dbSNP157_GRCh38p14, variant_id),
    gene          = gene_name,
    gene_id       = gene_id_base,
    chr           = chr,
    pos           = pos,
    effect_allele = alt,
    other_allele  = ref,
    eaf           = af,
    beta          = slope,
    se            = slope_se,
    pval          = pval_nominal,
    pval_beta     = pval_beta,
    tissue        = "Whole_Blood_GTEx"
  ) %>%
  filter(!is.na(beta), !is.na(se))

cat("\nGTEx:", nrow(gtex_for_mr), "eQTL instruments across",
    length(unique(gtex_for_mr$gene)), "genes\n")
print(gtex_for_mr %>% group_by(gene) %>% summarise(n = n()) %>% arrange(desc(n)))

missing_genes <- setdiff(genes_of_interest, gtex_for_mr$gene)
cat("\nNo GTEx instruments found for:\n")
print(missing_genes)


# =============================================================================
# 8. LOAD eQTLGen FOR MISSING GENES
# =============================================================================

eqtlgen_file <- file.path(
  "data/raw",
  "2019-12-11-cis-eQTLsFDR0.05-ProbeLevel-CohortInfoRemoved-BonferroniAdded.txt.gz"
)

cat("\nLoading eQTLGen data (this may take a moment)...\n")
eqtlgen <- fread(eqtlgen_file)
cat("Loaded", nrow(eqtlgen), "significant eQTL pairs\n")


# =============================================================================
# 9. FILTER eQTLGen TO MISSING GENES
# =============================================================================

eqtlgen_filtered <- eqtlgen %>%
  filter(GeneSymbol %in% missing_genes)

cat("Found", nrow(eqtlgen_filtered), "eQTL pairs for",
    length(unique(eqtlgen_filtered$GeneSymbol)), "of",
    length(missing_genes), "missing genes\n")

still_missing <- setdiff(missing_genes, unique(eqtlgen_filtered$GeneSymbol))
if (length(still_missing) > 0) {
  cat("Still no instruments for:", paste(still_missing, collapse = ", "), "\n")
}


# =============================================================================
# 10. FORMAT eQTLGen FOR TwoSampleMR
# Beta and SE are approximated from Z-score: beta = Z/sqrt(N), SE = 1/sqrt(N).
# This is a standard approximation when only Z-scores are available.
# =============================================================================

eqtlgen_for_mr <- eqtlgen_filtered %>%
  transmute(
    SNP           = SNP,
    gene          = GeneSymbol,
    gene_id       = Gene,
    chr           = paste0("chr", SNPChr),
    pos           = SNPPos,
    effect_allele = AssessedAllele,
    other_allele  = OtherAllele,
    eaf           = NA_real_,
    beta          = Zscore / sqrt(NrSamples),
    se            = 1 / sqrt(NrSamples),
    pval          = Pvalue,
    pval_beta     = NA_real_,
    tissue        = "Whole_Blood_eQTLGen"
  ) %>%
  filter(!is.na(beta), !is.na(se))

cat("\neQTLGen instruments per gene:\n")
print(eqtlgen_for_mr %>% group_by(gene) %>%
        summarise(n = n()) %>% arrange(desc(n)))


# =============================================================================
# 11. COMBINE GTEx AND eQTLGen
# =============================================================================

all_eqtls <- bind_rows(gtex_for_mr, eqtlgen_for_mr)

cat("\nCombined dataset:", nrow(all_eqtls), "instruments across",
    length(unique(all_eqtls$gene)), "genes\n")

print(
  all_eqtls %>%
    group_by(gene, tissue) %>%
    summarise(n_instruments = n(), .groups = "drop") %>%
    arrange(gene), n = 30
)

all_missing <- setdiff(genes_of_interest, unique(all_eqtls$gene))
if (length(all_missing) > 0) {
  cat("\nGenes with no instruments in either GTEx or eQTLGen:\n")
  print(all_missing)
} else {
  cat("\nAll genes have at least one instrument.\n")
}

# Save combined (pre-clumping) file
write.csv(all_eqtls, "data/processed/all_eqtls_31genes_gtex_eqtlgen.csv",
          row.names = FALSE)
cat("\nSaved combined eQTLs to: data/processed/all_eqtls_31genes_gtex_eqtlgen.csv\n")


# =============================================================================
# 12. LD CLUMPING PER GENE
# r² < 0.01, window = 10,000 kb — consistent with 02_MR_analysis.R
# p-threshold = 5e-6 (appropriate for eQTL data; less stringent than GWS)
# Four low-signal genes use a rescue step at p < 5e-5 (see below).
# =============================================================================

genes      <- unique(all_eqtls$gene)
clumped_list <- list()
clumped_all  <- data.frame()

for (g in genes) {
  cat("\nClumping", g, "...\n")

  gene_data <- all_eqtls %>%
    filter(gene == g, pval < EQTL_P_THRESHOLD)

  if (nrow(gene_data) == 0) {
    cat("  No instruments passing p <", EQTL_P_THRESHOLD, "for", g, "\n")
    next
  }

  cat(" ", nrow(gene_data), "instruments before clumping\n")

  exposure_dat <- gene_data %>%
    transmute(
      SNP                    = SNP,
      beta.exposure          = beta,
      se.exposure            = se,
      effect_allele.exposure = effect_allele,
      other_allele.exposure  = other_allele,
      eaf.exposure           = eaf,
      pval.exposure          = pval,
      exposure               = gene,
      id.exposure            = gene
    ) %>%
    filter(grepl("^rs", SNP))  # clump_data requires rsIDs

  if (nrow(exposure_dat) == 0) {
    cat("  No rsID SNPs available for clumping for", g, "\n")
    next
  }

  cat(" ", nrow(exposure_dat), "instruments with rsIDs\n")

  tryCatch({
    clumped <- clump_data(exposure_dat,
                          clump_r2 = LD_CLUMP_R2,
                          clump_kb = LD_CLUMP_KB)
    cat(" ", nrow(clumped), "independent instruments after clumping\n")
    clumped_list[[g]] <- clumped
    clumped_all <- bind_rows(clumped_all, clumped)
  }, error = function(e) {
    cat("  ERROR clumping", g, ":", conditionMessage(e), "\n")
    cat("  Keeping unclumped instruments for this gene.\n")
    clumped_list[[g]] <<- exposure_dat
    clumped_all <<- bind_rows(clumped_all, exposure_dat)
  })
}


# =============================================================================
# 12b. RESCUE STEP FOR LOW-SIGNAL GENES
# LTA, TNF, IL2RA, IL21R had no/few instruments at p < 5e-6
# Relax to p < 5e-5 and take only the best SNP per gene as a single instrument.
# This matches the threshold used in 02_MR_analysis.R for these genes.
# =============================================================================

rescue_genes <- c("LTA", "TNF", "IL2RA", "IL21R")

# Identify which rescue genes are genuinely missing from the main clumped set
genes_already_clumped <- unique(clumped_all$exposure)
rescue_needed <- rescue_genes[!rescue_genes %in% genes_already_clumped]

if (length(rescue_needed) > 0) {

  cat("\nRescue step: relaxing to p <", EQTL_P_RESCUE, "for:",
      paste(rescue_needed, collapse = ", "), "\n")

  rescued <- all_eqtls %>%
    filter(gene %in% rescue_needed, pval < EQTL_P_RESCUE) %>%
    group_by(gene) %>%
    slice_min(pval, n = 1) %>%
    ungroup() %>%
    transmute(
      SNP                    = SNP,
      beta.exposure          = beta,
      se.exposure            = se,
      effect_allele.exposure = effect_allele,
      other_allele.exposure  = other_allele,
      eaf.exposure           = eaf,
      pval.exposure          = pval,
      exposure               = gene,
      id.exposure            = gene
    ) %>%
    filter(grepl("^rs", SNP))

  cat("Rescued", nrow(rescued), "instrument(s):\n")
  print(rescued %>% dplyr::select(exposure, SNP, pval.exposure))

  # Combine with main clumped results
  clumped_all <- bind_rows(clumped_all, rescued)

} else {
  cat("\nNo rescue step needed — all target genes have clumped instruments.\n")
}

cat("\nFinal instrument count:", nrow(clumped_all), "across",
    length(unique(clumped_all$exposure)), "genes\n")

print(clumped_all %>%
        group_by(exposure) %>%
        summarise(n_instruments = n()) %>%
        arrange(desc(n_instruments)))

# Save clumped instruments
write.csv(clumped_all, "data/processed/eqtl_instruments_clumped.csv",
          row.names = FALSE)
cat("Saved clumped instruments to: data/processed/eqtl_instruments_clumped.csv\n")


# =============================================================================
# PART 2: eQTL-BASED MR
# Exposure: eQTL instruments (GTEx v11 + eQTLGen)
# Outcome:  FinnGen R12 DLBCL
# =============================================================================

cat("\n", strrep("=", 60), "\n")
cat("eQTL-BASED MR\n")
cat(strrep("=", 60), "\n")


# =============================================================================
# 1. LOAD CLUMPED eQTL INSTRUMENTS
# (already in memory as clumped_all; reload from file if running standalone)
# =============================================================================

if (!exists("clumped_all") || nrow(clumped_all) == 0) {
  clumped_all <- read.csv("data/processed/eqtl_instruments_clumped.csv",
                          stringsAsFactors = FALSE)
}

cat("Instruments loaded:", nrow(clumped_all), "across",
    length(unique(clumped_all$exposure)), "genes\n")


# =============================================================================
# 2. LOAD OUTCOME GWAS (FinnGen R12 DLBCL)
# Loaded from the RDS saved by 01_data_prep.R for consistency
# =============================================================================

cat("Loading FinnGen DLBCL outcome data...\n")
outcome_raw <- readRDS("data/processed/outcome_finngen_dlbcl.rds")
cat("Loaded", nrow(outcome_raw), "variants\n")

outcome_dat <- outcome_raw %>%
  transmute(
    SNP                   = rsids,
    beta.outcome          = as.numeric(beta),
    se.outcome            = as.numeric(sebeta),
    effect_allele.outcome = alt,
    other_allele.outcome  = ref,
    eaf.outcome           = af_alt,
    pval.outcome          = as.numeric(pval),
    outcome               = "DLBCL",
    id.outcome            = "DLBCL"
  ) %>%
  filter(!is.na(beta.outcome), !is.na(se.outcome), SNP != "")


# =============================================================================
# 3. HARMONISE EXPOSURE AND OUTCOME
# TwoSampleMR::harmonise_data() handles allele alignment internally.
# action = 2: tries to infer strand for palindromic SNPs using EAF.
# Note: EAF is NA for eQTLGen instruments — those palindromic SNPs will be
# dropped, which is the conservative and correct behaviour.
# =============================================================================

cat("Harmonising exposure and outcome...\n")

harmonised <- harmonise_data(
  exposure_dat = clumped_all,
  outcome_dat  = outcome_dat,
  action       = 2
)

cat("Harmonised dataset:", nrow(harmonised), "SNPs across",
    length(unique(harmonised$exposure)), "exposures\n")

print(
  harmonised %>%
    filter(mr_keep == TRUE) %>%
    group_by(exposure) %>%
    summarise(n_snps = n()) %>%
    arrange(desc(n_snps))
)


# =============================================================================
# 4. RUN MR
# IVW is primary; Egger and weighted median are sensitivity methods,
# consistent with the approach in 02_MR_analysis.R.
# Wald ratio is included for single-SNP genes.
# =============================================================================

cat("\nRunning MR analyses...\n")

mr_results <- mr(
  harmonised,
  method_list = c(
    "mr_ivw",
    "mr_egger_regression",
    "mr_weighted_median",
    "mr_wald_ratio"
  )
)

# Add odds ratios and 95% CIs
# Using 1.96 * se for normal approximation (consistent with metagen in 02/03/04)
mr_results <- mr_results %>%
  mutate(
    OR    = exp(b),
    OR_lo = exp(b - 1.96 * se),
    OR_hi = exp(b + 1.96 * se)
  ) %>%
  arrange(pval)

cat("\nMR Results:\n")
print(mr_results %>%
        dplyr::select(exposure, method, nsnp, b, se, pval, OR, OR_lo, OR_hi))


# =============================================================================
# 5. SENSITIVITY ANALYSES
# Heterogeneity (Cochran's Q / Rucker's Q) and Egger intercept — consistent
# with the sensitivity methods run in 02_MR_analysis.R.
# =============================================================================

cat("\nRunning sensitivity analyses...\n")

# Heterogeneity test
heterogeneity <- mr_heterogeneity(harmonised)
cat("\nHeterogeneity tests:\n")
print(heterogeneity %>% dplyr::select(exposure, method, Q, Q_df, Q_pval))

# MR-Egger intercept (directional pleiotropy)
# Note: intercept is an additive bias term, not an OR — consistent with 02/04.
pleiotropy <- mr_pleiotropy_test(harmonised)
cat("\nMR-Egger intercept (pleiotropy) test:\n")
print(pleiotropy %>% dplyr::select(exposure, egger_intercept, se, pval))

# Leave-one-out (only meaningful for genes with >1 instrument)
loo_results <- mr_leaveoneout(harmonised)


# =============================================================================
# 6. SAVE RESULTS
# =============================================================================

dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)

write.csv(mr_results,    "data/processed/eqtl_mr_results.csv",        row.names = FALSE)
write.csv(heterogeneity, "data/processed/eqtl_mr_heterogeneity.csv",  row.names = FALSE)
write.csv(pleiotropy,    "data/processed/eqtl_mr_pleiotropy.csv",     row.names = FALSE)
write.csv(loo_results,   "data/processed/eqtl_mr_leaveoneout.csv",    row.names = FALSE)

# Save RDS for downstream use
saveRDS(mr_results, "data/processed/eqtl_mr_results.rds")

cat("\nSaved all results to data/processed/\n")


# =============================================================================
# 7. SUMMARY — SIGNIFICANT RESULTS
# FDR correction consistent with 02_MR_analysis.R (applied within method)
# =============================================================================

cat("\n", strrep("=", 60), "\n")
cat("SIGNIFICANT RESULTS\n")
cat(strrep("=", 60), "\n")

# FDR across genes within IVW method — consistent with 02_ summary
ivw_results <- mr_results %>%
  filter(method == "Inverse variance weighted")

ivw_results$FDR <- p.adjust(ivw_results$pval, method = "fdr")

bonf_threshold <- 0.05 / nrow(ivw_results)

cat("Bonferroni threshold: P <",
    format(bonf_threshold, scientific = TRUE, digits = 3), "\n")
cat("Bonferroni significant:", sum(ivw_results$pval < bonf_threshold,
                                   na.rm = TRUE), "gene(s)\n")
cat("FDR < 0.05:", sum(ivw_results$FDR < 0.05, na.rm = TRUE), "gene(s)\n")
cat("FDR < 0.10:", sum(ivw_results$FDR < 0.10, na.rm = TRUE), "gene(s)\n")

sig <- ivw_results %>%
  filter(FDR < 0.05) %>%
  dplyr::select(exposure, nsnp, OR, OR_lo, OR_hi, pval, FDR) %>%
  arrange(pval)

if (nrow(sig) > 0) {
  cat("\nFDR < 0.05 (IVW):\n")
  print(sig)
}

# Key proteins from forward MR — include Wald ratio for single-SNP genes
key_proteins <- c("TNF", "CD40", "IL6R", "CSF2")
cat("\nKey proteins (IVW or Wald ratio):\n")
print(mr_results %>%
        filter(exposure %in% key_proteins,
               method %in% c("Inverse variance weighted", "Wald ratio")) %>%
        dplyr::select(exposure, method, nsnp, OR, OR_lo, OR_hi, pval) %>%
        arrange(exposure, method))

cat("\neQTL TRIANGULATION COMPLETE\n")
