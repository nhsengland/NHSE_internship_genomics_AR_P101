# Mendelian Randomisation: Protein biomarkers and DLBCL risk
# Main analysis loop — runs MR at both r² clumping thresholds (0.1 and 0.01)
# Requires: 01_data_prep.R to have been run first

library(metafor)
library(plyr)
library(rmeta)
library(data.table)
library(meta)
library(ieugwasr)

# Set your IEU OpenGWAS API token
ieugwasr::check_access_token()
Sys.setenv(OPENGWAS_JWT="eyJhbGciOiJSUzI1NiIsImtpZCI6ImFwaS1qd3QiLCJ0eXAiOiJKV1QifQ.eyJpc3MiOiJhcGkub3Blbmd3YXMuaW8iLCJhdWQiOiJhcGkub3Blbmd3YXMuaW8iLCJzdWIiOiJzY2FyQGxlZWRzLmFjLnVrIiwiaWF0IjoxNzcwODEyMzMxLCJleHAiOjE3NzIwMjE5MzF9.d8AZm1olrjndeNCRwmJT7_P_RZCemovUuxXSF4Qm7eXdkRjG13EYv3N9dCOWY6Y5NTM5Sul8wLUDJ7OszS4fPOD3RRhearz3ay_kEuUtAeLM-FH7M6rCNUgi9Rlmk8rW_tYSc_LCLe5apzhHWRrL1wWmSrI3XaZAjpoGr5zyRGM_wje3tiU8LJuTSuZ38pzORBCLBNm0jP-T0E_y6o-wcgAItY2LV6i0FRevXdvwEc9ih_VXzn-aQZzXA6P6YayMlg1IOosB3fzw3ZbC2DZUiUYYMeZDsh-4VqoZUs2RIztHIoVfVoShD4OdfX36k21G64o_l4bWVFSzRp0BkzSD1Q")
setwd("/Users/scar/Downloads/")


# =============================================================================
# Load intermediate data saved by 01_data_prep.R
# =============================================================================

cat("Loading intermediate data from 01_data_prep.R...\n")

protein_info <- readRDS("data/processed/protein_info.rds")
outcome      <- readRDS("data/processed/outcome_finngen_dlbcl.rds")
config       <- readRDS("data/processed/config.rds")

# Unpack config so variable names match the rest of the script
CIS_WINDOW  <- config$CIS_WINDOW
P_THRESHOLD <- config$P_THRESHOLD
LD_CLUMP_KB <- config$LD_CLUMP_KB
LD_CLUMP_R2 <- config$LD_CLUMP_R2
LD_CLUMP_P  <- config$LD_CLUMP_P

cat("  Loaded", length(protein_info), "proteins\n")
cat("  Loaded", nrow(outcome), "outcome variants\n")
cat("  Config: cis-window ±", CIS_WINDOW/1000000, "Mb,",
    "P <", P_THRESHOLD, ",",
    "r² thresholds:", paste(LD_CLUMP_R2, collapse = " and "), "\n\n")


# =============================================================================
# Functions
# =============================================================================

# LD-based clumping using IEU GWAS API
# Returns a named list, e.g. list(r2_0.1 = <df>, r2_0.01 = <df>)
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
# Main analysis loop
# =============================================================================

results    <- list()
summary_df <- data.frame()

for(prot in names(protein_info)) {

  info <- protein_info[[prot]]
  cat("\nANALYZING:", info$gene, "(", prot, ")\n")

  outdir <- paste0("MR_results_", prot)
  dir.create(outdir, showWarnings = FALSE)

  tryCatch({

    # Extract tar if needed
    tarfile <- list.files(pattern = paste0(prot, ".*\\.tar$|", info$gene, ".*\\.tar$"))

    if(length(tarfile) == 0) {
      pattern_search <- gsub(":.*:OID", ".*OID", info$pattern)
      pattern_search <- gsub("\\.gz\\$$", ".tar$", pattern_search)
      tarfile <- list.files(pattern = pattern_search)
    }

    if(length(tarfile) > 0) {
      cat("Extracting", tarfile[1], "...\n")
      system(paste0("tar -xf '", tarfile[1], "'"))
    }

    # Step 1: Load pQTL data
    cat("\nStep 1: Loading pQTL data...\n")
    files <- list.files(pattern = info$pattern, full.names = TRUE, recursive = TRUE)

    if(length(files) == 0) {
      cat("  ✗ No files found\n")
      next
    }

    cat("  Found", length(files), "file(s)\n")
    exposure      <- rbindlist(lapply(files, fread))
    exposure$pval <- 10^(-exposure$LOG10P)

    cat("  Total variants:", format(nrow(exposure), big.mark = ","), "\n")
    cat("  Genome-wide significant:", format(sum(exposure$pval <= P_THRESHOLD), big.mark = ","), "\n")

    # Step 2: Extract cis region
    cat("\nStep 2: Extracting cis-pQTLs (±", CIS_WINDOW/1000000, "Mb)...\n")
    sig <- exposure[exposure$pval <= P_THRESHOLD, ]

    cis <- sig[sig$CHROM == info$chr &
                 sig$GENPOS >= (info$start - CIS_WINDOW) &
                 sig$GENPOS <= (info$end + CIS_WINDOW), ]

    cat("  Found", nrow(cis), "cis-pQTLs\n")

    if(nrow(cis) == 0) {
      cat("  ✗ No cis-pQTLs found\n")
      next
    }

    # Step 3: Map rsIDs
    cat("\nStep 3: Mapping rsIDs...\n")
    rsid_file <- paste0("olink_rsid_map_mac5_info03_b0_7_chr",
                        info$chr, "_patched_v2.tsv.gz")

    if(!file.exists(rsid_file)) {
      cat("  ✗ rsID map not found:", rsid_file, "\n")
      next
    }

    rsid_map <- fread(rsid_file, select = c("ID", "rsid"))
    cis      <- merge(cis, rsid_map, by = "ID", all.x = TRUE)
    rm(rsid_map); gc()

    cat("  Mapped", sum(!is.na(cis$rsid)), "/", nrow(cis), "rsIDs\n")

    # Step 4: Clumping at both r² thresholds
    cat("\nStep 4: Clumping...\n")
    clumped_list <- ld_clump_variants(cis)

    # -------------------------------------------------------------------------
    # Loop over each r² threshold
    # -------------------------------------------------------------------------
    for(r2_label in names(clumped_list)) {

      clumped <- clumped_list[[r2_label]]
      cat("\n--- r² threshold:", r2_label, "---\n")

      if(nrow(clumped) == 0) {
        cat("  ✗ No SNPs after clumping\n")
        next
      }

      r2_outdir <- file.path(outdir, r2_label)
      dir.create(r2_outdir, showWarnings = FALSE)

      # Step 5: F-statistics
      clumped$R2 <- 2 * clumped$A1FREQ * (1 - clumped$A1FREQ) * clumped$BETA^2
      clumped$F  <- clumped$R2 * (clumped$N - 2) / (1 - clumped$R2)

      cat("\nStep 5: Instrument strength (F-statistics):\n")
      cat("  N instruments:", nrow(clumped), "\n")
      cat("  Mean F:", round(mean(clumped$F), 1), "\n")
      cat("  Min F:",  round(min(clumped$F),  1), "\n")
      cat("  All F > 10:", all(clumped$F > 10), "\n")

      # Step 6: Merge with outcome
      cat("\nStep 6: Merging with outcome...\n")
      merged <- merge(clumped[!is.na(clumped$rsid), ],
                      outcome,
                      by.x = "rsid", by.y = "rsids")

      cat("  Found", nrow(merged), "overlapping SNPs\n")

      if(nrow(merged) == 0) {
        cat("  ✗ No overlap with outcome\n")
        next
      }

      # Step 7: Harmonise alleles
      cat("\nStep 7: Harmonizing alleles...\n")

      merged$match <- "mismatch"
      merged$match[merged$ALLELE1 == merged$alt & merged$ALLELE0 == merged$ref] <- "match"
      merged$match[merged$ALLELE1 == merged$ref & merged$ALLELE0 == merged$alt] <- "flip"

      cat("  Match:", sum(merged$match == "match"),
          ", Flip:", sum(merged$match == "flip"),
          ", Mismatch:", sum(merged$match == "mismatch"), "\n")

      merged$beta_outcome <- as.numeric(merged$beta)
      merged$se_outcome   <- as.numeric(merged$sebeta)

      flip_idx <- which(merged$match == "flip")
      merged$beta_outcome[flip_idx] <- -merged$beta_outcome[flip_idx]

      # Remove palindromic SNPs
      palindromic <- (merged$ALLELE1 == "A" & merged$ALLELE0 == "T") |
        (merged$ALLELE1 == "T" & merged$ALLELE0 == "A") |
        (merged$ALLELE1 == "G" & merged$ALLELE0 == "C") |
        (merged$ALLELE1 == "C" & merged$ALLELE0 == "G")

      cat("  Removed", sum(palindromic), "palindromic SNPs\n")

      final <- merged[!palindromic, ]
      cat("  Final:", nrow(final), "SNPs for MR\n")

      if(nrow(final) == 0) {
        cat("  ✗ No SNPs after harmonization\n")
        next
      }

      # Step 8: MR
      cat("\nStep 8: Mendelian Randomization...\n")

      bx      <- final$BETA
      sx      <- final$SE
      by      <- final$beta_outcome
      sy      <- final$se_outcome

      wald    <- by / bx
      se_wald <- sqrt((sy^2 / bx^2) + (by^2 / bx^4) * sx^2)
      w       <- 1 / se_wald^2

      mr <- metagen(wald, se_wald, comb.fixed = TRUE, sm = "OR")

      cat("  IVW OR:", round(exp(mr$TE.fixed), 3),
          " (95% CI:", round(exp(mr$lower.fixed), 3), "-",
          round(exp(mr$upper.fixed), 3), ")\n")
      cat("  P-value:", format(mr$pval.fixed, scientific = TRUE, digits = 2), "\n")

      # Forest plot
      pdf(file.path(r2_outdir, paste0(prot, "_forest.pdf")),
          width = 10, height = 8)

      ord <- order(wald)
      metaplot(
        c(wald[ord], mr$TE.fixed),
        c(se_wald[ord], mr$seTE.fixed),
        labels     = c(final$rsid[ord], "Overall"),
        conf.level = 0.95,
        logeffect  = TRUE,
        nn         = 0.1,
        boxsize    = 1,
        xlab       = "OR (95% CI)",
        ylab       = "",
        cex        = 0.7,
        main       = paste(info$gene, "-> DLBCL |", r2_label)
      )
      dev.off()

      # Step 9: Sensitivity analyses (requires ≥3 SNPs)
      sens <- NULL
      if(nrow(final) >= 3) {
        cat("\nStep 9: Sensitivity analyses...\n")

        ivw_res   <- ivw_est(bx, by, sx, sy)
        egger_res <- egger_est(bx, by, sx, sy)
        wm_res    <- wm_est(wald, w)

        cat("  MR-Egger OR:", round(exp(egger_res$beta), 3),
            " (P =", format(egger_res$pval_beta, scientific = TRUE, digits = 2), ")\n")
        cat("  Egger intercept P =", format(egger_res$pval_alpha, scientific = TRUE, digits = 2), "\n")
        cat("  Weighted median OR:", round(exp(wm_res$beta), 3), "\n")

        sens <- data.frame(
          protein  = prot,
          r2       = r2_label,
          method   = c("IVW", "MR-Egger", "MR-Egger intercept", "Weighted median"),
          estimate = c(ivw_res$beta, egger_res$beta, egger_res$alpha, wm_res$beta),
          se       = c(ivw_res$se, egger_res$se_beta, egger_res$se_alpha, NA),
          lower    = c(ivw_res$lower, egger_res$lower_beta, egger_res$lower_alpha, NA),
          upper    = c(ivw_res$upper, egger_res$upper_beta, egger_res$upper_alpha, NA),
          pval     = c(ivw_res$pval, egger_res$pval_beta, egger_res$pval_alpha, NA),
          OR       = exp(c(ivw_res$beta, egger_res$beta, egger_res$alpha, wm_res$beta))
        )

        write.table(sens, file.path(r2_outdir, paste0(prot, "_sensitivity.txt")),
                    sep = "\t", row.names = FALSE, quote = FALSE)
      }

      # Save main results
      p_het    <- pchisq(mr$Q, mr$df.Q, lower.tail = FALSE)

      main_res <- data.frame(
        protein  = prot,
        gene     = info$gene,
        r2       = r2_label,
        n_snps   = nrow(final),
        log_OR   = mr$TE.fixed,
        se       = mr$seTE.fixed,
        OR       = exp(mr$TE.fixed),
        OR_lower = exp(mr$lower.fixed),
        OR_upper = exp(mr$upper.fixed),
        pval     = mr$pval.fixed,
        I2       = mr$I2,
        p_het    = p_het,
        mean_F   = mean(final$F)
      )

      write.table(main_res, file.path(r2_outdir, paste0(prot, "_results.txt")),
                  sep = "\t", row.names = FALSE, quote = FALSE)

      summary_df <- rbind(summary_df, main_res)

      results[[paste0(prot, "_", r2_label)]] <- list(
        n_cis       = nrow(cis),
        n_clumped   = nrow(clumped),
        n_final     = nrow(final),
        results     = main_res,
        sensitivity = sens,
        instruments = final
      )

      cat("\n✓ Analysis complete for", info$gene, "(", r2_label, ")\n")
    }
    # end r² threshold loop

  }, error = function(e) {
    cat("\n✗ ERROR:", e$message, "\n")
  })
}


# =============================================================================
# Summary
# =============================================================================

cat("\nSUMMARY OF ALL ANALYSES\n")

if(nrow(summary_df) > 0) {

  summary_df <- summary_df[order(summary_df$r2, summary_df$pval), ]

  # FDR correction applied within each r² threshold separately
  summary_df$FDR <- ave(summary_df$pval, summary_df$r2,
                        FUN = function(p) p.adjust(p, method = "fdr"))

  bonf_threshold <- 0.05 / length(unique(summary_df$protein))

  write.table(summary_df, "MR_summary_all_proteins.txt",
              sep = "\t", row.names = FALSE, quote = FALSE)

  cat("Complete results for all proteins:\n\n")
  print(summary_df[, c("gene", "r2", "n_snps", "OR", "OR_lower", "OR_upper", "pval", "FDR")])

  cat("\nSIGNIFICANCE TESTING\n")
  cat("Bonferroni threshold: P <", format(bonf_threshold, scientific = TRUE, digits = 3), "\n")

  for(r2_label in unique(summary_df$r2)) {
    sub <- summary_df[summary_df$r2 == r2_label, ]
    cat("\n[", r2_label, "]\n")
    cat("  Bonferroni significant:", sum(sub$pval < bonf_threshold), "protein(s)\n")
    cat("  FDR < 0.05:", sum(sub$FDR < 0.05), "protein(s)\n")
    cat("  FDR < 0.10:", sum(sub$FDR < 0.10), "protein(s)\n")

    sig <- sub[sub$FDR < 0.05, ]
    if(nrow(sig) > 0) {
      cat("  Significant findings (FDR < 0.05):\n")
      for(i in 1:nrow(sig)) {
        cat(sprintf("    %-12s OR = %.2f (95%% CI: %.2f-%.2f), P = %.2e, FDR = %.3f\n",
                    sig$gene[i], sig$OR[i], sig$OR_lower[i], sig$OR_upper[i],
                    sig$pval[i], sig$FDR[i]))
      }
    }

    sug <- sub[sub$FDR >= 0.05 & sub$FDR < 0.10, ]
    if(nrow(sug) > 0) {
      cat("  Suggestive findings (0.05 ≤ FDR < 0.10):\n")
      for(i in 1:nrow(sug)) {
        cat(sprintf("    %-12s OR = %.2f (95%% CI: %.2f-%.2f), P = %.2e, FDR = %.3f\n",
                    sug$gene[i], sug$OR[i], sug$OR_lower[i], sug$OR_upper[i],
                    sug$pval[i], sug$FDR[i]))
      }
    }
  }

  # Save summary for use in downstream comparison scripts
  saveRDS(summary_df, "data/processed/MR_summary_olink.rds")

  cat("\nFILES SAVED\n")
  cat("Summary table:  MR_summary_all_proteins.txt\n")
  cat("Summary RDS:    data/processed/MR_summary_olink.rds\n")
  cat("                (used by 03_sensitivity_somascan.R for comparison)\n")
  cat("Individual results: MR_results_[PROTEIN]/[r2_threshold]/\n")
  cat("  - [PROTEIN]_results.txt\n")
  cat("  - [PROTEIN]_sensitivity.txt (if ≥3 SNPs)\n")
  cat("  - [PROTEIN]_forest.pdf\n")

} else {
  cat("✗ No successful analyses completed\n")
}

cat("\nANALYSIS COMPLETE\n")
cat("Proteins attempted:", length(protein_info), "\n")
cat("r² thresholds run:", paste(LD_CLUMP_R2, collapse = ", "), "\n")
cat("cis-window: ±", CIS_WINDOW/1000000, "Mb\n")
