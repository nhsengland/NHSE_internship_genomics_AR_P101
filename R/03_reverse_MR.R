# Mendelian Randomisation: Reverse MR — Does DLBCL causally affect protein levels?
# Tests reverse causation for proteins significant in forward MR
# Exposure: DLBCL (FinnGen R12 GWAS)   [was outcome in 02_MR_analysis_DLBCL.R]
# Outcome:  Circulating protein levels  [was exposure in 02_MR_analysis_DLBCL.R]
#
# Requires: 01_data_prep.R and 02_MR_analysis_DLBCL.R to have been run first

library(metafor)
library(plyr)
library(rmeta)
library(data.table)
library(meta)
library(ieugwasr)

ieugwasr::check_access_token()
Sys.setenv(OPENGWAS_JWT = "eyJhbGciOiJSUzI1NiIsImtpZCI6ImFwaS1qd3QiLCJ0eXAiOiJKV1QifQ.eyJpc3MiOiJhcGkub3Blbmd3YXMuaW8iLCJhdWQiOiJhcGkub3Blbmd3YXMuaW8iLCJzdWIiOiJzY2FyQGxlZWRzLmFjLnVrIiwiaWF0IjoxNzcwODEyMzMxLCJleHAiOjE3NzIwMjE5MzF9.d8AZm1olrjndeNCRwmJT7_P_RZCemovUuxXSF4Qm7eXdkRjG13EYv3N9dCOWY6Y5NTM5Sul8wLUDJ7OszS4fPOD3RRhearz3ay_kEuUtAeLM-FH7M6rCNUgi9Rlmk8rW_tYSc_LCLe5apzhHWRrL1wWmSrI3XaZAjpoGr5zyRGM_wje3tiU8LJuTSuZ38pzORBCLBNm0jP-T0E_y6o-wcgAItY2LV6i0FRevXdvwEc9ih_VXzn-aQZzXA6P6YayMlg1IOosB3fzw3ZbC2DZUiUYYMeZDsh-4VqoZUs2RIztHIoVfVoShD4OdfX36k21G64o_l4bWVFSzRp0BkzSD1Q")
setwd("/Users/scar/Downloads/")


# =============================================================================
# Load intermediate data saved by 01_data_prep.R and 02_MR_analysis_DLBCL.R
# =============================================================================

cat("Loading intermediate data...\n")

protein_info    <- readRDS("data/processed/protein_info.rds")
config          <- readRDS("data/processed/config.rds")
forward_summary <- readRDS("data/processed/MR_summary_olink.rds")

CIS_WINDOW  <- config$CIS_WINDOW
P_THRESHOLD <- config$P_THRESHOLD
LD_CLUMP_KB <- config$LD_CLUMP_KB
LD_CLUMP_P  <- config$LD_CLUMP_P

# For reverse MR use only the stricter r2 threshold — fewer DLBCL instruments
# means less tolerance for residual LD
LD_CLUMP_R2_REVERSE <- 0.01

# Select proteins to test: anything FDR < 0.10 in forward MR (adjust as needed)
FDR_THRESHOLD    <- 0.10
proteins_to_test <- unique(
  forward_summary$protein[forward_summary$FDR < FDR_THRESHOLD]
)

cat("Proteins selected for reverse MR (forward FDR <", FDR_THRESHOLD, "):\n")
cat(" ", paste(proteins_to_test, collapse = ", "), "\n\n")


# =============================================================================
# Functions — identical to 02_MR_analysis_DLBCL.R
# =============================================================================

ivw_est <- function(bx, by, sx, sy) {
  fit      <- summary(lm(by ~ bx - 1, weights = sy^-2))
  beta     <- fit$coef[1, 1]
  se       <- fit$coef[1, 2] / min(fit$sigma, 1)
  df       <- length(by) - 1
  pval     <- 2 * (1 - pt(abs(beta/se), df))
  ci_lower <- beta + (-1 * qt(df = df, 0.975) * se)
  ci_upper <- beta + (1  * qt(df = df, 0.975) * se)
  return(list(beta = beta, se = se, lower = ci_lower, upper = ci_upper, pval = pval))
}

egger_est <- function(bx, by, sx, sy) {
  fit           <- summary(lm(by ~ bx, weights = sy^-2))
  df            <- length(by) - 2
  beta          <- fit$coef[2, 1]
  se_beta       <- fit$coef[2, 2] / min(fit$sigma, 1)
  pval_beta     <- 2 * (1 - pt(abs(beta/se_beta), df))
  ci_lower_beta <- beta + (-1 * qt(df = df, 0.975) * se_beta)
  ci_upper_beta <- beta + (1  * qt(df = df, 0.975) * se_beta)
  alpha          <- fit$coef[1, 1]
  se_alpha       <- fit$coef[1, 2] / min(fit$sigma, 1)
  pval_alpha     <- 2 * (1 - pt(abs(alpha/se_alpha), df))
  ci_lower_alpha <- alpha + (-1 * qt(df = df, 0.975) * se_alpha)
  ci_upper_alpha <- alpha + (1  * qt(df = df, 0.975) * se_alpha)
  return(list(
    beta = beta, se_beta = se_beta,
    lower_beta = ci_lower_beta, upper_beta = ci_upper_beta, pval_beta = pval_beta,
    alpha = alpha, se_alpha = se_alpha,
    lower_alpha = ci_lower_alpha, upper_alpha = ci_upper_alpha, pval_alpha = pval_alpha
  ))
}

wm_est <- function(betas, weights) {
  n           <- length(betas)
  ord         <- order(betas)
  betas_ord   <- betas[ord]
  weights_ord <- weights[ord]
  cumsum_w    <- cumsum(weights_ord)
  total_w     <- cumsum_w[n]
  percentiles <- (100 / total_w) * (cumsum_w - weights_ord/2)
  if(min(abs(percentiles - 50)) == 0) {
    idx <- which(percentiles == 50)
    return(list(beta = betas_ord[idx]))
  }
  below_50    <- sum(percentiles < 50)
  idx1        <- below_50
  idx2        <- below_50 + 1
  median_beta <- betas_ord[idx1] +
    (50 - percentiles[idx1]) * (betas_ord[idx2] - betas_ord[idx1]) /
    (percentiles[idx2] - percentiles[idx1])
  return(list(beta = median_beta))
}


# =============================================================================
# Step 1: Build DLBCL exposure from FinnGen R12 GWAS
# Same file used as outcome in 02_MR_analysis_DLBCL.R, now used as exposure
# =============================================================================

cat("Loading FinnGen R12 DLBCL GWAS as exposure...\n")

dlbcl_gwas <- readRDS("data/processed/outcome_finngen_dlbcl.rds")

dlbcl_exposure <- data.frame(
  rsid = dlbcl_gwas$rsids,
  pval = as.numeric(dlbcl_gwas$pval),
  beta = as.numeric(dlbcl_gwas$beta),
  se   = as.numeric(dlbcl_gwas$sebeta),
  ref  = dlbcl_gwas$ref,
  alt  = dlbcl_gwas$alt,
  stringsAsFactors = FALSE
)

dlbcl_exposure <- dlbcl_exposure[!is.na(dlbcl_exposure$rsid) &
                                    dlbcl_exposure$rsid != "", ]

dlbcl_sig <- dlbcl_exposure[dlbcl_exposure$pval < 5e-8, ]
cat("  Genome-wide significant variants (P < 5e-8):", nrow(dlbcl_sig), "\n")

RELAXED_THRESHOLD <- FALSE

if(nrow(dlbcl_sig) < 3) {
  # DLBCL is rare (~1,000 FinnGen cases) — GWS hits are often very few.
  # Relax to P < 1e-5 but flag prominently: a null result at this threshold
  # cannot conclusively exclude reverse causation (underpowered instruments).
  cat("\n  NOTE: Fewer than 3 GWS variants. Relaxing threshold to P < 1e-5.\n")
  cat("  Reverse MR results must be interpreted with caution.\n\n")
  dlbcl_sig <- dlbcl_exposure[dlbcl_exposure$pval < 1e-5, ]
  cat("  Variants at P < 1e-5:", nrow(dlbcl_sig), "\n")
  RELAXED_THRESHOLD <- TRUE
}

# LD clumping of DLBCL instruments
cat("\nLD clumping DLBCL instruments (r2 <", LD_CLUMP_R2_REVERSE,
    ", window =", LD_CLUMP_KB, "kb)...\n")

clump_input <- data.frame(
  rsid = dlbcl_sig$rsid,
  pval = dlbcl_sig$pval,
  id   = "exposure"
)

dlbcl_clumped_rsids <- tryCatch({
  ld_clump(
    dat      = clump_input,
    clump_kb = LD_CLUMP_KB,
    clump_r2 = LD_CLUMP_R2_REVERSE,
    clump_p  = LD_CLUMP_P,
    pop      = "EUR"
  )$rsid
}, error = function(e) {
  cat("  Clumping error:", e$message, "- using unclumped variants\n")
  dlbcl_sig$rsid
})

dlbcl_instruments <- dlbcl_sig[dlbcl_sig$rsid %in% dlbcl_clumped_rsids, ]
cat("  DLBCL instruments after clumping:", nrow(dlbcl_instruments), "\n")

if(nrow(dlbcl_instruments) == 0) stop("No DLBCL instruments available.")

# F-statistics (approximate MAF = 0.5 since we don't have it from the GWAS file)
N_DLBCL <- 1010 + 287137
dlbcl_instruments$R2 <- 2 * 0.5 * 0.5 * dlbcl_instruments$beta^2
dlbcl_instruments$F  <- dlbcl_instruments$R2 * (N_DLBCL - 2) / (1 - dlbcl_instruments$R2)

cat("  Mean F-statistic:", round(mean(dlbcl_instruments$F), 1), "\n")
cat("  Instruments with F > 10:", sum(dlbcl_instruments$F > 10),
    "/", nrow(dlbcl_instruments), "\n\n")


# =============================================================================
# Main reverse MR loop — structure mirrors 02_MR_analysis_DLBCL.R exactly
# =============================================================================

summary_df <- data.frame()

for(prot in proteins_to_test) {

  info <- protein_info[[prot]]
  cat("\nANALYZING (REVERSE):", info$gene, "(", prot, ")\n")
  cat("  Exposure: DLBCL  ->  Outcome:", info$gene, "\n")

  outdir <- paste0("reverse_MR_results_", prot)
  dir.create(outdir, showWarnings = FALSE)

  tryCatch({

    # -------------------------------------------------------------------------
    # Step 1: Load pQTL summary stats (same files as 02_, now used as outcome)
    # -------------------------------------------------------------------------
    cat("\nStep 1: Loading pQTL data (as outcome)...\n")

    tarfile <- list.files(pattern = paste0(prot, ".*\\.tar$|", info$gene, ".*\\.tar$"))
    if(length(tarfile) > 0) {
      cat("  Extracting", tarfile[1], "...\n")
      system(paste0("tar -xf '", tarfile[1], "'"))
    }

    files <- list.files(pattern = info$pattern, full.names = TRUE, recursive = TRUE)
    if(length(files) == 0) { cat("  No pQTL files found\n"); next }

    pqtl      <- rbindlist(lapply(files, fread))
    pqtl$pval <- 10^(-pqtl$LOG10P)
    cat("  Total pQTL variants:", format(nrow(pqtl), big.mark = ","), "\n")

    # -------------------------------------------------------------------------
    # Step 2: Map rsIDs (same rsID map files used in 02_)
    # -------------------------------------------------------------------------
    cat("\nStep 2: Mapping rsIDs...\n")

    rsid_file <- paste0("olink_rsid_map_mac5_info03_b0_7_chr",
                        info$chr, "_patched_v2.tsv.gz")
    if(!file.exists(rsid_file)) { cat("  rsID map not found:", rsid_file, "\n"); next }

    rsid_map <- fread(rsid_file, select = c("ID", "rsid"))
    pqtl     <- merge(pqtl, rsid_map, by = "ID", all.x = TRUE)
    rm(rsid_map); gc()
    cat("  Mapped", sum(!is.na(pqtl$rsid)), "/", nrow(pqtl), "rsIDs\n")

    # -------------------------------------------------------------------------
    # Step 3: Extract DLBCL instrument SNPs from pQTL file
    # Equivalent to Step 6 in 02_ (merge with outcome) — roles are now flipped
    # -------------------------------------------------------------------------
    cat("\nStep 3: Extracting DLBCL instruments from pQTL file...\n")

    merged <- merge(
      dlbcl_instruments,
      pqtl[!is.na(pqtl$rsid),
           c("rsid", "BETA", "SE", "ALLELE1", "ALLELE0", "A1FREQ", "CHROM", "GENPOS")],
      by = "rsid"
    )

    cat("  Overlapping SNPs:", nrow(merged), "/", nrow(dlbcl_instruments), "\n")
    if(nrow(merged) == 0) { cat("  No overlap\n"); next }

    # -------------------------------------------------------------------------
    # Step 4: Harmonise alleles — same logic as Step 7 in 02_
    # Exposure alleles: dlbcl_instruments$ref / $alt
    # Outcome alleles:  pQTL ALLELE0 / ALLELE1
    # -------------------------------------------------------------------------
    cat("\nStep 4: Harmonizing alleles...\n")

    merged$match <- "mismatch"
    merged$match[merged$alt == merged$ALLELE1 & merged$ref == merged$ALLELE0] <- "match"
    merged$match[merged$alt == merged$ALLELE0 & merged$ref == merged$ALLELE1] <- "flip"

    cat("  Match:", sum(merged$match == "match"),
        ", Flip:", sum(merged$match == "flip"),
        ", Mismatch:", sum(merged$match == "mismatch"), "\n")

    merged$beta_protein <- merged$BETA
    merged$se_protein   <- merged$SE
    flip_idx <- which(merged$match == "flip")
    merged$beta_protein[flip_idx] <- -merged$beta_protein[flip_idx]

    palindromic <- (merged$alt == "A" & merged$ref == "T") |
      (merged$alt == "T" & merged$ref == "A") |
      (merged$alt == "G" & merged$ref == "C") |
      (merged$alt == "C" & merged$ref == "G")

    cat("  Removed", sum(palindromic), "palindromic SNPs\n")
    final <- merged[!palindromic & merged$match != "mismatch", ]
    cat("  Final SNPs for MR:", nrow(final), "\n")
    if(nrow(final) == 0) next

    # -------------------------------------------------------------------------
    # Step 5: MR — same methods as Step 8 in 02_
    # bx = DLBCL beta (log-OR), by = protein beta (SD units)
    # Result interpreted as: SD change in protein per log-OR increase in DLBCL
    # Use sm = "MD" not "OR" since outcome is continuous (protein level)
    # -------------------------------------------------------------------------
    cat("\nStep 5: Mendelian Randomization...\n")

    bx      <- final$beta
    sx      <- final$se
    by      <- final$beta_protein
    sy      <- final$se_protein

    wald    <- by / bx
    se_wald <- sqrt((sy^2 / bx^2) + (by^2 / bx^4) * sx^2)
    w       <- 1 / se_wald^2

    mr <- metagen(wald, se_wald, comb.fixed = TRUE, sm = "MD")

    cat("  IVW beta:", round(mr$TE.fixed, 4),
        " (95% CI:", round(mr$lower.fixed, 4), "-", round(mr$upper.fixed, 4), ")\n")
    cat("  [SD change in", info$gene, "per log-OR increase in DLBCL liability]\n")
    cat("  P-value:", format(mr$pval.fixed, scientific = TRUE, digits = 2), "\n")

    # Forest plot — logeffect = FALSE because outcome is continuous, not binary
    pdf(file.path(outdir, paste0(prot, "_reverse_forest.pdf")),
        width = 10, height = max(6, nrow(final) + 3))
    ord <- order(wald)
    metaplot(
      c(wald[ord], mr$TE.fixed),
      c(se_wald[ord], mr$seTE.fixed),
      labels     = c(final$rsid[ord], "Overall"),
      conf.level = 0.95,
      logeffect  = FALSE,
      nn         = 0.1,
      boxsize    = 1,
      xlab       = paste0("Beta (SD change in ", info$gene, " per log-OR DLBCL)"),
      ylab       = "",
      cex        = 0.7,
      main       = paste("Reverse MR: DLBCL ->", info$gene)
    )
    dev.off()

    # -------------------------------------------------------------------------
    # Step 6: Sensitivity analyses — same as Step 9 in 02_
    # -------------------------------------------------------------------------
    sens <- NULL
    if(nrow(final) >= 3) {
      cat("\nStep 6: Sensitivity analyses...\n")

      ivw_res   <- ivw_est(bx, by, sx, sy)
      egger_res <- egger_est(bx, by, sx, sy)
      wm_res    <- wm_est(wald, w)

      cat("  MR-Egger beta:", round(egger_res$beta, 4),
          " (P =", format(egger_res$pval_beta, scientific = TRUE, digits = 2), ")\n")
      cat("  Egger intercept P =",
          format(egger_res$pval_alpha, scientific = TRUE, digits = 2), "\n")
      cat("  Weighted median beta:", round(wm_res$beta, 4), "\n")

      sens <- data.frame(
        protein = prot,
        gene    = info$gene,
        method  = c("IVW", "MR-Egger", "MR-Egger intercept", "Weighted median"),
        beta    = c(ivw_res$beta, egger_res$beta, egger_res$alpha, wm_res$beta),
        se      = c(ivw_res$se, egger_res$se_beta, egger_res$se_alpha, NA),
        lower   = c(ivw_res$lower, egger_res$lower_beta, egger_res$lower_alpha, NA),
        upper   = c(ivw_res$upper, egger_res$upper_beta, egger_res$upper_alpha, NA),
        pval    = c(ivw_res$pval, egger_res$pval_beta, egger_res$pval_alpha, NA)
      )

      write.table(sens, file.path(outdir, paste0(prot, "_reverse_sensitivity.txt")),
                  sep = "\t", row.names = FALSE, quote = FALSE)
    }

    # Save main result — same structure as 02_ for easy comparison
    p_het    <- pchisq(mr$Q, mr$df.Q, lower.tail = FALSE)

    main_res <- data.frame(
      protein            = prot,
      gene               = info$gene,
      direction          = "DLBCL -> protein",
      n_dlbcl_ivs        = nrow(dlbcl_instruments),
      n_overlapping      = nrow(final),
      beta               = mr$TE.fixed,
      se                 = mr$seTE.fixed,
      beta_lower         = mr$lower.fixed,
      beta_upper         = mr$upper.fixed,
      pval               = mr$pval.fixed,
      I2                 = mr$I2,
      p_het              = p_het,
      mean_F_dlbcl       = round(mean(final$F), 1),
      relaxed_threshold  = RELAXED_THRESHOLD
    )

    write.table(main_res, file.path(outdir, paste0(prot, "_reverse_results.txt")),
                sep = "\t", row.names = FALSE, quote = FALSE)

    summary_df <- rbind(summary_df, main_res)
    cat("\n OK Reverse MR complete for", info$gene, "\n")

  }, error = function(e) {
    cat("\n ERROR:", e$message, "\n")
  })
}


# =============================================================================
# Summary
# =============================================================================

cat("\n\nSUMMARY OF REVERSE MR\n")
cat("Exposure: DLBCL (FinnGen R12)  |  Outcome: circulating proteins (UKB-PPP)\n\n")

if(nrow(summary_df) > 0) {

  summary_df$FDR <- p.adjust(summary_df$pval, method = "fdr")
  summary_df     <- summary_df[order(summary_df$pval), ]

  print(summary_df[, c("gene", "n_overlapping", "beta",
                        "beta_lower", "beta_upper", "pval", "FDR",
                        "mean_F_dlbcl", "relaxed_threshold")])

  cat("\nINTERPRETATION\n")
  cat("  pval > 0.05: no evidence DLBCL causally alters protein levels\n")
  cat("               -> supports one-directional forward MR finding\n")
  cat("  pval < 0.05: DLBCL may causally alter protein levels\n")
  cat("               -> bidirectional relationship, discuss in report\n")

  if(RELAXED_THRESHOLD) {
    cat("\n  RELAXED THRESHOLD WARNING:\n")
    cat("  A null result here does not conclusively exclude reverse causation.\n")
    cat("  Limited DLBCL GWAS power means instruments may be weak.\n")
    cat("  Acknowledge this explicitly as a limitation.\n")
  }

  write.table(summary_df, "reverse_MR_summary.txt",
              sep = "\t", row.names = FALSE, quote = FALSE)
  saveRDS(summary_df, "data/processed/reverse_MR_summary.rds")

  cat("\nFiles saved:\n")
  cat("  reverse_MR_summary.txt\n")
  cat("  data/processed/reverse_MR_summary.rds\n")
  cat("  reverse_MR_results_[PROTEIN]/\n")

} else {
  cat("No successful reverse MR analyses completed\n")
}

cat("\nREVERSE MR COMPLETE\n")
