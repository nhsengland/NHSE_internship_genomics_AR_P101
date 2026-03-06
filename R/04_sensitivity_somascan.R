# Mendelian Randomisation: SomaScan sensitivity analysis (deCODE genetics)
# Replicates main Olink MR findings using deCODE SomaScan pQTL data
# Ferkingstad et al. 2021, Nature Genetics (35,559 Icelanders, 4,907 aptamers)
# Requires: 02_mr_analysis.R to have been run first (for outcome data)

library(data.table)
library(ieugwasr)
library(meta)
library(metafor)
library(rmeta)
library(httr)
library(jsonlite)

# Set your IEU OpenGWAS API token
Sys.setenv(OPENGWAS_JWT = "eyJhbGciOiJSUzI1NiIsImtpZCI6ImFwaS1qd3QiLCJ0eXAiOiJKV1QifQ.eyJpc3MiOiJhcGkub3Blbmd3YXMuaW8iLCJhdWQiOiJhcGkub3Blbmd3YXMuaW8iLCJzdWIiOiJzY2FyQGxlZWRzLmFjLnVrIiwiaWF0IjoxNzcyNjM2MDcyLCJleHAiOjE3NzM4NDU2NzJ9.QPpPaJGmkGqS9YIwbviThZk58HyfJaC247tZozZrPsxfr2kN3Sz2hCd1yOFF02vSFkQT65_qeRiO2ob1PHv3FfYu9jI3AReUc-TkSVKhnghqqfAyPddlp3sJS0sNCzofzhkqTq_6qC0e7B9DQ7dv8YBq1O23Bi1KQKvuAKAU36qGHyHE6qEC3pwRwL13G2vwGPrl9xLoFkuc1Ulw-mlYrLOR2lzMgVf7SE4-1GVr7q8euNekATwSAv6KhSRyrZ7i17yTsEq4MFgABmfDtLe-mFY059vHY3_ljyvwqDzTgKOgQaeCKpUy6bmMlbDATig6a88_LYJeufQBWx49kPMaUA")

setwd("/Users/scar/Downloads/")

# =============================================================================
# Configuration
# =============================================================================

SOMASCAN_FILES <- list(
  TNF  = "5936_53_TNF_TNF_a.txt.gz",
  IL6R = "15602_43_IL6R_IL_6_sRa.txt.gz",
  CSF2 = "4697_59_CSF2_GM_CSF.txt.gz"
)

CIS_WINDOW  <- 5e6   # ±5 Mb — matches main Olink analysis in 02_mr_analysis.R
P_THRESHOLD <- 5e-8
LD_CLUMP_R2 <- c(0.1, 0.01)
LD_CLUMP_KB <- 10000
LD_CLUMP_P  <- 1

# =============================================================================
# Get gene coordinates from Ensembl GRCh37
# =============================================================================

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

cat("Looking up gene coordinates from Ensembl (GRCh37)...\n")

SOMASCAN_GENES <- list(TNF = "TNF", IL6R = "IL6R", CSF2 = "CSF2", CD40 = "CD40")

PROTEIN_INFO <- list()
for (prot in names(SOMASCAN_GENES)) {
  coords <- get_coords(SOMASCAN_GENES[[prot]])
  if (!is.null(coords)) {
    PROTEIN_INFO[[prot]] <- c(list(gene = SOMASCAN_GENES[[prot]]), coords)
  } else {
    cat("  WARNING: Could not retrieve coordinates for", prot, "— skipping\n")
  }
}
cat("Coordinates retrieved for", length(PROTEIN_INFO), "proteins\n\n")

# =============================================================================
# Load outcome data
# =============================================================================

cat("Loading outcome data...\n")
outcome <- readRDS("data/processed/outcome_finngen_dlbcl.rds")
cat("  Loaded", nrow(outcome), "outcome variants\n\n")

# =============================================================================
# Helper functions
# =============================================================================

ld_clump_variants <- function(dat, kb = LD_CLUMP_KB,
                               r2_thresholds = LD_CLUMP_R2,
                               p = LD_CLUMP_P) {
  clump_input <- data.frame(rsid = dat$rsid, pval = dat$pval, id = "exposure")
  clump_input <- clump_input[!is.na(clump_input$rsid), ]

  if (nrow(clump_input) == 0) {
    warning("No valid rsIDs for clumping")
    return(setNames(lapply(r2_thresholds, function(x) dat[0, ]),
                    paste0("r2_", r2_thresholds)))
  }

  results <- lapply(r2_thresholds, function(r2) {
    cat("  LD clumping: window =", kb, "kb, r² <", r2, "\n")
    clumped <- ld_clump(dat = clump_input, clump_kb = kb,
                        clump_r2 = r2, clump_p = p, pop = "EUR")
    out <- dat[dat$rsid %in% clumped$rsid, ]
    cat("  ->", nrow(dat), "SNPs in,", nrow(out), "SNPs retained\n")
    out
  })
  names(results) <- paste0("r2_", r2_thresholds)
  return(results)
}

ivw_est <- function(bx, by, sx, sy) {
  fit      <- summary(lm(by ~ bx - 1, weights = sy^-2))
  beta     <- fit$coef[1, 1]
  se       <- fit$coef[1, 2] / min(fit$sigma, 1)
  df       <- length(by) - 1
  pval     <- 2 * (1 - pt(abs(beta / se), df))
  ci_lower <- beta + (-1 * qt(df = df, 0.975) * se)
  ci_upper <- beta + (1  * qt(df = df, 0.975) * se)
  list(beta = beta, se = se, lower = ci_lower, upper = ci_upper, pval = pval)
}

egger_est <- function(bx, by, sx, sy) {
  fit            <- summary(lm(by ~ bx, weights = sy^-2))
  df             <- length(by) - 2
  beta           <- fit$coef[2, 1]
  se_beta        <- fit$coef[2, 2] / min(fit$sigma, 1)
  pval_beta      <- 2 * (1 - pt(abs(beta / se_beta), df))
  ci_lower_beta  <- beta + (-1 * qt(df = df, 0.975) * se_beta)
  ci_upper_beta  <- beta + (1  * qt(df = df, 0.975) * se_beta)
  alpha          <- fit$coef[1, 1]
  se_alpha       <- fit$coef[1, 2] / min(fit$sigma, 1)
  pval_alpha     <- 2 * (1 - pt(abs(alpha / se_alpha), df))
  ci_lower_alpha <- alpha + (-1 * qt(df = df, 0.975) * se_alpha)
  ci_upper_alpha <- alpha + (1  * qt(df = df, 0.975) * se_alpha)
  list(beta = beta, se_beta = se_beta,
       lower_beta = ci_lower_beta, upper_beta = ci_upper_beta, pval_beta = pval_beta,
       alpha = alpha, se_alpha = se_alpha,
       lower_alpha = ci_lower_alpha, upper_alpha = ci_upper_alpha, pval_alpha = pval_alpha)
}

wm_est <- function(betas, weights) {
  n           <- length(betas)
  ord         <- order(betas)
  betas_ord   <- betas[ord]
  weights_ord <- weights[ord]
  cumsum_w    <- cumsum(weights_ord)
  total_w     <- cumsum_w[n]
  percentiles <- (100 / total_w) * (cumsum_w - weights_ord / 2)
  if (min(abs(percentiles - 50)) == 0) {
    idx <- which(percentiles == 50)
    return(list(beta = betas_ord[idx]))
  }
  below_50    <- sum(percentiles < 50)
  idx1        <- below_50
  idx2        <- below_50 + 1
  median_beta <- betas_ord[idx1] +
    (50 - percentiles[idx1]) * (betas_ord[idx2] - betas_ord[idx1]) /
    (percentiles[idx2] - percentiles[idx1])
  list(beta = median_beta)
}

# =============================================================================
# Parse deCODE SomaScan file
# =============================================================================

parse_somascan_file <- function(filepath, gene_info) {

  cat("  Reading:", filepath, "\n")
  dat <- fread(filepath)
  cat("  Columns found:", paste(names(dat), collapse = ", "), "\n")

  # Priority-based renaming — first match wins, avoids conflicts
  rename_first <- function(dat, candidates, target) {
    for (col in candidates) {
      if (col %in% names(dat) && !target %in% names(dat)) {
        setnames(dat, col, target)
        return(dat)
      }
    }
    return(dat)
  }

  dat <- rename_first(dat, c("Chrom", "chrom", "Chr", "chromosome"),    "CHROM")
  dat <- rename_first(dat, c("Pos", "pos", "BP", "position"),           "GENPOS")
  dat <- rename_first(dat, c("rsids", "rsid", "Name", "SNP"),           "rsid")
  dat <- rename_first(dat, c("effectAllele", "effect_allele", "A1"),    "ALLELE1")
  dat <- rename_first(dat, c("otherAllele",  "other_allele",  "A2"),    "ALLELE0")
  dat <- rename_first(dat, c("Beta", "beta"),                           "BETA")
  dat <- rename_first(dat, c("SE", "se"),                               "SE")
  dat <- rename_first(dat, c("Pval", "pval", "P"),                      "pval")
  dat <- rename_first(dat, c("ImpMAF", "A1FREQ", "EAF", "eaf", "MAF"), "A1FREQ")
  dat <- rename_first(dat, c("N", "n"),                                 "N")

  # Derive p-value from -log10(p) if missing
  if (!"pval" %in% names(dat) && "minus_log10_pval" %in% names(dat)) {
    dat$pval <- 10^(-dat$minus_log10_pval)
    cat("  Derived pval from minus_log10_pval\n")
  }

  # Strip "chr" prefix from chromosome column
  if ("CHROM" %in% names(dat)) {
    dat$CHROM <- as.integer(gsub("^chr", "", as.character(dat$CHROM)))
  }

  cat("  Total variants:", format(nrow(dat), big.mark = ","), "\n")
  cat("  Genome-wide significant (P <", P_THRESHOLD, "):",
      format(sum(dat$pval <= P_THRESHOLD, na.rm = TRUE), big.mark = ","), "\n")

  # Position diagnostic — catches genome build mismatches
  if ("CHROM" %in% names(dat) && "GENPOS" %in% names(dat)) {
    on_chr  <- dat[!is.na(dat$CHROM) & dat$CHROM == gene_info$chr, ]
    sig_chr <- on_chr[!is.na(on_chr$pval) & on_chr$pval <= P_THRESHOLD, ]
    cat("  Variants on target chr", gene_info$chr, ":", nrow(on_chr), "\n")
    cat("  Significant on target chr:", nrow(sig_chr), "\n")
    if (nrow(sig_chr) > 0) {
      cat("  Position range of significant variants:",
          format(min(sig_chr$GENPOS), big.mark = ","), "-",
          format(max(sig_chr$GENPOS), big.mark = ","), "\n")
    }
    cat("  Cis window:",
        format(gene_info$start - CIS_WINDOW, big.mark = ","), "-",
        format(gene_info$end   + CIS_WINDOW, big.mark = ","), "\n")
  }

  # Filter to cis region
  cis <- dat[
    !is.na(dat$CHROM) &
    dat$CHROM  == gene_info$chr &
    dat$GENPOS >= (gene_info$start - CIS_WINDOW) &
    dat$GENPOS <= (gene_info$end   + CIS_WINDOW) &
    !is.na(dat$pval) &
    dat$pval   <= P_THRESHOLD,
  ]

  cat("  Cis-pQTLs (±1 Mb, P <", P_THRESHOLD, "):", nrow(cis), "\n")

  if (!"A1FREQ" %in% names(cis)) {
    cat("  WARNING: No allele frequency column — using MAF=0.3 placeholder\n")
    cis$A1FREQ <- 0.3
  }
  if (!"N" %in% names(cis)) {
    cis$N <- 35559
    cat("  NOTE: N set to 35,559 (Ferkingstad et al. 2021)\n")
  }

  return(cis)
}

# =============================================================================
# Fetch CD40 from IEU OpenGWAS (no deCODE file available)
# =============================================================================

fetch_cd40_opengwas <- function(gene_info) {

  cat("\nAttempting to fetch CD40 pQTL data from IEU OpenGWAS...\n")

  tryCatch({

    cat("  Searching OpenGWAS catalogue...\n")
    ao <- ieugwasr::gwasinfo()

    cd40_hits <- ao[
      grepl("CD40", ao$trait, ignore.case = TRUE) &
      !grepl("CD40L|CD40LG|ligand", ao$trait, ignore.case = TRUE) &
      grepl("prot|protein|pQTL", ao$trait, ignore.case = TRUE), ]

    if (nrow(cd40_hits) == 0) {
      cd40_hits <- ao[
        grepl("CD40", ao$trait, ignore.case = TRUE) &
        !grepl("CD40L|CD40LG|ligand", ao$trait, ignore.case = TRUE), ]
    }

    if (nrow(cd40_hits) == 0) {
      cat("  ✗ No CD40 pQTL dataset found on OpenGWAS\n")
      return(NULL)
    }

    cat("  Found", nrow(cd40_hits), "candidate dataset(s):\n")
    print(cd40_hits[, c("id", "trait", "author", "year", "nsnp")])

    # Prefer deCODE/SomaScan; otherwise use first hit
    decode_hit <- cd40_hits[grepl("decode|iceland|somascan|ferkingstad",
                                   cd40_hits$author, ignore.case = TRUE), ]
    chosen <- if (nrow(decode_hit) > 0) decode_hit[1, ] else cd40_hits[1, ]
    cat("  Using dataset:", chosen$id, "—", chosen$trait,
        "(", chosen$author, chosen$year, ")\n")

    cis_range <- paste0(gene_info$chr, ":",
                        gene_info$start - CIS_WINDOW, "-",
                        gene_info$end   + CIS_WINDOW)
    cat("  Extracting cis region:", cis_range, "\n")

    cis_raw <- ieugwasr::associations(variants = cis_range,
                                      id = chosen$id, proxies = 0)

    if (is.null(cis_raw) || nrow(cis_raw) == 0) {
      cat("  ✗ No variants returned\n")
      return(NULL)
    }

    cis_raw <- cis_raw[!is.na(cis_raw$p) & cis_raw$p <= P_THRESHOLD, ]
    cat("  Genome-wide significant cis variants:", nrow(cis_raw), "\n")

    if (nrow(cis_raw) == 0) {
      cat("  ✗ No significant cis-pQTLs\n")
      return(NULL)
    }

    cis <- data.frame(
      rsid    = cis_raw$rsid,
      CHROM   = gene_info$chr,
      GENPOS  = cis_raw$position,
      ALLELE1 = toupper(cis_raw$ea),
      ALLELE0 = toupper(cis_raw$nea),
      BETA    = cis_raw$beta,
      SE      = cis_raw$se,
      pval    = cis_raw$p,
      A1FREQ  = ifelse("eaf" %in% names(cis_raw), cis_raw$eaf, 0.3),
      N       = 35559
    )

    cis <- cis[!is.na(cis$rsid) & !is.na(cis$BETA), ]
    cat("  Final cis variants for MR:", nrow(cis), "\n")
    return(cis)

  }, error = function(e) {
    cat("  ✗ OpenGWAS fetch failed:", e$message, "\n")
    return(NULL)
  })
}

# =============================================================================
# Main analysis loop
# =============================================================================

ALL_PROTEINS     <- names(PROTEIN_INFO)
summary_somascan <- data.frame()
results_somascan <- list()

for (prot in ALL_PROTEINS) {

  info <- PROTEIN_INFO[[prot]]

  cat("\n", strrep("=", 60), "\n")
  cat("ANALYZING:", info$gene, "\n")
  cat(strrep("=", 60), "\n")

  outdir <- paste0("MR_somascan_", prot)
  dir.create(outdir, showWarnings = FALSE)

  tryCatch({

    cat("\nStep 1: Loading SomaScan data...\n")

    if (prot == "CD40") {
      cis <- fetch_cd40_opengwas(info)
    } else {
      filepath <- SOMASCAN_FILES[[prot]]
      if (!file.exists(filepath)) {
        cat("  ✗ File not found:", filepath, "\n")
        next
      }
      cis <- parse_somascan_file(filepath, info)
    }

    if (is.null(cis) || nrow(cis) == 0) {
      cat("  ✗ No cis-pQTLs found\n")
      next
    }

    cat("\nStep 2: LD clumping...\n")
    clumped_list <- ld_clump_variants(cis)

    for (r2_label in names(clumped_list)) {

      clumped <- clumped_list[[r2_label]]
      cat("\n--- r² threshold:", r2_label, "---\n")

      if (nrow(clumped) == 0) {
        cat("  ✗ No SNPs after clumping\n")
        next
      }

      r2_outdir <- file.path(outdir, r2_label)
      dir.create(r2_outdir, showWarnings = FALSE)

      # F-statistics
      clumped$R2 <- 2 * clumped$A1FREQ * (1 - clumped$A1FREQ) * clumped$BETA^2
      clumped$F  <- clumped$R2 * (clumped$N - 2) / (1 - clumped$R2)

      cat("\nStep 4: Instrument strength:\n")
      cat("  N instruments:", nrow(clumped), "\n")
      cat("  Mean F:", round(mean(clumped$F, na.rm = TRUE), 1), "\n")
      cat("  Min F:",  round(min(clumped$F,  na.rm = TRUE), 1), "\n")
      cat("  All F > 10:", all(clumped$F > 10, na.rm = TRUE), "\n")

      # Merge with outcome
      cat("\nStep 5: Merging with outcome...\n")
      merged <- merge(clumped[!is.na(clumped$rsid), ],
                      outcome, by.x = "rsid", by.y = "rsids")
      cat("  Overlapping SNPs:", nrow(merged), "\n")

      if (nrow(merged) == 0) {
        cat("  ✗ No overlap with outcome\n")
        next
      }

      # Harmonise alleles
      cat("\nStep 6: Harmonising alleles...\n")
      merged$match <- "mismatch"
      merged$match[merged$ALLELE1 == merged$alt & merged$ALLELE0 == merged$ref] <- "match"
      merged$match[merged$ALLELE1 == merged$ref & merged$ALLELE0 == merged$alt] <- "flip"

      cat("  Match:", sum(merged$match == "match"),
          "| Flip:", sum(merged$match == "flip"),
          "| Mismatch:", sum(merged$match == "mismatch"), "\n")

      merged$beta_outcome <- as.numeric(merged$beta)
      merged$se_outcome   <- as.numeric(merged$sebeta)

      flip_idx <- which(merged$match == "flip")
      merged$beta_outcome[flip_idx] <- -merged$beta_outcome[flip_idx]

      palindromic <- (merged$ALLELE1 == "A" & merged$ALLELE0 == "T") |
                     (merged$ALLELE1 == "T" & merged$ALLELE0 == "A") |
                     (merged$ALLELE1 == "G" & merged$ALLELE0 == "C") |
                     (merged$ALLELE1 == "C" & merged$ALLELE0 == "G")

      cat("  Removed", sum(palindromic), "palindromic SNPs\n")
      final <- merged[!palindromic, ]
      cat("  Final SNPs for MR:", nrow(final), "\n")

      if (nrow(final) == 0) {
        cat("  ✗ No SNPs after harmonisation\n")
        next
      }

      # MR
      cat("\nStep 7: Mendelian Randomisation...\n")
      bx      <- final$BETA
      sx      <- final$SE
      by      <- final$beta_outcome
      sy      <- final$se_outcome

      wald    <- by / bx
      se_wald <- sqrt((sy^2 / bx^2) + (by^2 / bx^4) * sx^2)
      w       <- 1 / se_wald^2

      mr <- metagen(wald, se_wald, common = TRUE, sm = "OR")

      cat("  IVW OR:", round(exp(mr$TE.common), 3),
          "(95% CI:", round(exp(mr$lower.common), 3), "-",
          round(exp(mr$upper.common), 3), ")\n")
      cat("  P-value:", format(mr$pval.common, scientific = TRUE, digits = 2), "\n")

      # Forest plot
      pdf(file.path(r2_outdir, paste0(prot, "_somascan_forest.pdf")),
          width = 10, height = 8)
      ord <- order(wald)
      metaplot(
        c(wald[ord], mr$TE.common),
        c(se_wald[ord], mr$seTE.common),
        labels     = c(final$rsid[ord], "Overall"),
        conf.level = 0.95, logeffect = TRUE,
        nn = 0.1, boxsize = 1, xlab = "OR (95% CI)", ylab = "", cex = 0.7,
        main = paste(info$gene, "-> DLBCL | SomaScan |", r2_label)
      )
      dev.off()

      # Sensitivity analyses (>=3 SNPs)
      sens <- NULL
      if (nrow(final) >= 3) {
        cat("\nStep 8: Sensitivity analyses...\n")
        ivw_res   <- ivw_est(bx, by, sx, sy)
        egger_res <- egger_est(bx, by, sx, sy)
        wm_res    <- wm_est(wald, w)

        cat("  MR-Egger OR:", round(exp(egger_res$beta), 3),
            "(P =", format(egger_res$pval_beta, scientific = TRUE, digits = 2), ")\n")
        cat("  Egger intercept P =",
            format(egger_res$pval_alpha, scientific = TRUE, digits = 2), "\n")
        cat("  Weighted median OR:", round(exp(wm_res$beta), 3), "\n")

        sens <- data.frame(
          protein  = prot,
          platform = "SomaScan",
          r2       = r2_label,
          method   = c("IVW", "MR-Egger", "MR-Egger intercept", "Weighted median"),
          estimate = c(ivw_res$beta, egger_res$beta, egger_res$alpha, wm_res$beta),
          se       = c(ivw_res$se, egger_res$se_beta, egger_res$se_alpha, NA),
          lower    = c(ivw_res$lower, egger_res$lower_beta, egger_res$lower_alpha, NA),
          upper    = c(ivw_res$upper, egger_res$upper_beta, egger_res$upper_alpha, NA),
          pval     = c(ivw_res$pval, egger_res$pval_beta, egger_res$pval_alpha, NA),
          OR       = exp(c(ivw_res$beta, egger_res$beta, egger_res$alpha, wm_res$beta))
        )

        write.table(sens,
                    file.path(r2_outdir, paste0(prot, "_somascan_sensitivity.txt")),
                    sep = "\t", row.names = FALSE, quote = FALSE)
      }

      # Save results
      p_het    <- pchisq(mr$Q, mr$df.Q, lower.tail = FALSE)
      main_res <- data.frame(
        protein  = prot,
        gene     = info$gene,
        platform = "SomaScan",
        r2       = r2_label,
        n_snps   = nrow(final),
        log_OR   = mr$TE.common,
        se       = mr$seTE.common,
        OR       = exp(mr$TE.common),
        OR_lower = exp(mr$lower.common),
        OR_upper = exp(mr$upper.common),
        pval     = mr$pval.common,
        I2       = mr$I2,
        p_het    = p_het,
        mean_F   = mean(final$F, na.rm = TRUE)
      )

      write.table(main_res,
                  file.path(r2_outdir, paste0(prot, "_somascan_results.txt")),
                  sep = "\t", row.names = FALSE, quote = FALSE)

      summary_somascan <- rbind(summary_somascan, main_res)

      results_somascan[[paste0(prot, "_", r2_label)]] <- list(
        n_cis       = nrow(cis),
        n_clumped   = nrow(clumped),
        n_final     = nrow(final),
        results     = main_res,
        sensitivity = sens,
        instruments = final
      )

      cat("\n✓ Complete:", info$gene, "(SomaScan |", r2_label, ")\n")
    }

  }, error = function(e) {
    cat("\n✗ ERROR:", e$message, "\n")
  })
}

# =============================================================================
# Summary and cross-platform comparison
# =============================================================================

cat("\n", strrep("=", 60), "\n")
cat("SOMASCAN SUMMARY\n")
cat(strrep("=", 60), "\n")

if (nrow(summary_somascan) > 0) {

  summary_somascan <- summary_somascan[order(summary_somascan$r2,
                                              summary_somascan$pval), ]
  summary_somascan$FDR <- ave(summary_somascan$pval, summary_somascan$r2,
                               FUN = function(p) p.adjust(p, method = "fdr"))

  write.table(summary_somascan, "MR_somascan_summary.txt",
              sep = "\t", row.names = FALSE, quote = FALSE)

  print(summary_somascan[, c("gene", "r2", "n_snps", "OR",
                               "OR_lower", "OR_upper", "pval", "FDR")])

  cat("\n", strrep("-", 60), "\n")
  cat("CROSS-PLATFORM COMPARISON (Olink vs SomaScan)\n")
  cat(strrep("-", 60), "\n")

  if (file.exists("data/processed/MR_summary_olink.rds")) {

    olink <- readRDS("data/processed/MR_summary_olink.rds")
    shared_proteins <- intersect(unique(summary_somascan$gene), unique(olink$gene))
    cat("Proteins with results in both platforms:",
        paste(shared_proteins, collapse = ", "), "\n\n")

    for (r2_label in unique(summary_somascan$r2)) {
      cat("\n[", r2_label, "]\n")
      cat(sprintf("%-8s  %-22s  %-22s  %s\n",
                  "Gene", "Olink OR (95% CI)", "SomaScan OR (95% CI)", "Direction"))
      cat(strrep("-", 72), "\n")

      for (g in shared_proteins) {
        ol  <- olink[olink$gene == g & olink$r2 == r2_label, ]
        som <- summary_somascan[summary_somascan$gene == g &
                                  summary_somascan$r2 == r2_label, ]
        if (nrow(ol) == 0 || nrow(som) == 0) next

        direction <- ifelse(sign(ol$log_OR) == sign(som$log_OR),
                            "✓ Consistent", "✗ Discordant")

        cat(sprintf("%-8s  OR=%.2f (%.2f-%.2f)      OR=%.2f (%.2f-%.2f)      %s\n",
                    g, ol$OR, ol$OR_lower, ol$OR_upper,
                    som$OR, som$OR_lower, som$OR_upper, direction))
      }
    }

  } else {
    cat("Olink summary not found — run 02_mr_analysis.R first\n")
  }

  saveRDS(summary_somascan, "data/processed/MR_summary_somascan.rds")

  cat("\nFILES SAVED\n")
  cat("Summary table: MR_somascan_summary.txt\n")
  cat("Summary RDS:   data/processed/MR_summary_somascan.rds\n")
  cat("Individual results: MR_somascan_[PROTEIN]/[r2_threshold]/\n")

} else {
  cat("✗ No successful analyses completed\n")
}

cat("\nANALYSIS COMPLETE\n")
cat("Proteins attempted:", length(ALL_PROTEINS), "\n")
cat("Note: TNF/IL6R/CSF2 from deCODE files; CD40 via IEU OpenGWAS\n")
cat("Note: CSF2 has no significant cis-pQTLs in deCODE SomaScan\n")

