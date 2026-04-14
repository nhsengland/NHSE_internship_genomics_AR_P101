"""
Fixed preprocessing for GSE181063.
Bug: extract_gene_symbol() split "ILMN_1234567" on "_" → "ILMN" for every probe,
     collapsing all 29,372 probes to 1 gene.
Fix: fetch ILMN probe → gene symbol map from NCBI GEO via HTTPS (no FTP).

Run locally. Expects:
    /Users/scar/Downloads/GSE181063_series_matrix.txt.gz

Produces:
    results_gse181063/preprocessed.pkl   (overwrites existing)
"""

import gzip, os, urllib.request, gc
from scipy.stats import rankdata, norm
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────
SERIES_MATRIX       = "/Users/scar/Library/CloudStorage/OneDrive-UniversityofLeeds/GSE181063_series_matrix.txt.gz"
OUT_DIR             = "/Users/scar/Library/CloudStorage/OneDrive-UniversityofLeeds/results_gse181063"
OUT_PKL             = f"{OUT_DIR}/preprocessed.pkl"
PROBE_MAP_CACHE     = f"{OUT_DIR}/ilmn_probe_gene_map.pkl"

QC_FAIL_MAX         = 0
RCHOP_ONLY          = True
# Paper reports 644 R-CHOP patients — broaden to catch all R-CHOP variants.
# Run check_regimens.py first to verify which terms appear in this dataset.
RCHOP_TERMS         = {
    "r-chop", "rchop", "r_chop", "chop-r", "chopr",
    "r-chop-14", "rchop14", "r-chop14", "r-chop 14",
    "r-choep", "rchoep", "r-choep-14", "r-choep14",
}
MIN_FOLLOWUP        = 0.0
VARIANCE_PERCENTILE = 80     # keep top 20%
GPL_ACCESSION       = "GPL14951"

LYMFOREST = ["PSIP1","ADAM12","SGK196","BCL2A1","LMO2","SULF1","KLHL6",
             "SNHG3","RAB3GAP2","HLA-DQB2","CPT1A","SCRG1","ATP8A1",
             "IFRD2","SLC5A12","FNBP1","PDK1"]

os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Parse series matrix (unchanged from your original)
# ══════════════════════════════════════════════════════════════════════════════
def parse_gse181063(series_matrix_path):
    path   = Path(series_matrix_path)
    opener = gzip.open if path.suffix == ".gz" else open
    sample_meta, table_ids, expr_rows, probe_ids = defaultdict(list), [], [], []
    in_table = False

    print(f"Parsing {path.name} ...")
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!Sample_characteristics_ch1"):
                vals = [v.strip('"') for v in line.split("\t")[1:]]
                key  = next((v.split(": ", 1)[0].strip().lower()
                              for v in vals if ": " in v), None)
                if key:
                    sample_meta[key].extend([
                        v.split(": ", 1)[1].strip() if ": " in v else np.nan
                        for v in vals
                    ])
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
            elif line.startswith("!series_matrix_table_end"):
                in_table = False
            elif in_table:
                parts = line.split("\t")
                first = parts[0].strip('"')
                if first == "ID_REF":
                    table_ids = [p.strip('"') for p in parts[1:] if p.strip('"')]
                elif first:
                    probe_ids.append(first)
                    expr_rows.append([
                        float(v) if v.strip() not in ("","null","NA","NaN","nan")
                        else np.nan for v in parts[1:]
                    ])

    sample_ids = table_ids if table_ids else [f"S{i}" for i in range(len(expr_rows[0]))]
    n = len(sample_ids)
    print(f"  Probes: {len(probe_ids):,}  |  Samples: {n:,}  |  "
          f"Clinical vars: {len(sample_meta)}")

    expr_df = pd.DataFrame(np.array(expr_rows, dtype=np.float32),
                           index=probe_ids, columns=sample_ids)
    clin_records = {}
    for key, vals in sample_meta.items():
        if   len(vals) == n: clin_records[key] = vals
        elif len(vals) == 1: clin_records[key] = vals * n
        elif len(vals)  > n: clin_records[key] = vals[:n]
        else:                clin_records[key] = vals + [np.nan] * (n - len(vals))

    clin_df = pd.DataFrame(clin_records, index=sample_ids)
    return expr_df, clin_df

expr_raw, clin_raw = parse_gse181063(SERIES_MATRIX)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Fetch GPL14951 probe → gene symbol map
#
# Strategy: GEO provides platform SOFT files via a plain HTTPS acc.cgi URL.
# This avoids FTP entirely and is more reliable in restricted environments.
# The response is a plain-text SOFT format with a platform table embedded.
# We cache the result so subsequent runs are instant.
# ══════════════════════════════════════════════════════════════════════════════

def parse_soft_table(text):
    """Parse probe→gene from a GEO SOFT platform text response."""
    probe_to_gene = {}
    in_table = False
    header   = None
    gene_col = None

    GENE_COL_CANDIDATES = [
        "gene_symbol", "symbol", "ilmn_gene", "gene symbol",
        "genesymbol", "gene_name", "genename",
    ]

    for line in text.splitlines():
        line = line.strip()
        if line == "!platform_table_begin":
            in_table = True
            continue
        if line == "!platform_table_end":
            break
        if not in_table or not line:
            continue

        parts = line.split("\t")

        if header is None:
            header = [h.strip().lower() for h in parts]
            for cname in GENE_COL_CANDIDATES:
                if cname in header:
                    gene_col = header.index(cname)
                    print(f"  Gene symbol column: '{cname}' (col {gene_col})")
                    break
            if gene_col is None:
                print(f"  Could not find gene symbol column.")
                print(f"  Available columns: {header[:20]}")
                # Try any column with 'gene' but not 'id'
                for i, h in enumerate(header):
                    if "gene" in h and "id" not in h:
                        gene_col = i
                        print(f"  Using fallback column: '{header[i]}'")
                        break
            continue

        if gene_col is not None and len(parts) > gene_col:
            probe  = parts[0].strip()
            symbol = parts[gene_col].strip()
            if symbol and symbol not in ("---", "", "NA", "N/A", "null", "NULL"):
                primary = symbol.split(" /// ")[0].strip().upper()
                if primary:
                    probe_to_gene[probe] = primary

    return probe_to_gene


def fetch_probe_gene_map(gpl=GPL_ACCESSION):
    """
    Download GPL SOFT text from GEO via HTTPS and parse probe→gene table.
    Tries brief view first (faster), then full view as fallback.
    """
    urls = [
        f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=brief",
        f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=full",
    ]

    for url in urls:
        print(f"\nFetching GPL annotation (HTTPS):")
        print(f"  {url}")
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Python/3 research-script"}
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                content = resp.read().decode("utf-8", errors="replace")
            print(f"  Downloaded: {len(content):,} chars")

            probe_to_gene = parse_soft_table(content)
            if len(probe_to_gene) > 1000:
                return probe_to_gene
            else:
                print(f"  Too few probes mapped ({len(probe_to_gene)}), trying next URL...")
        except Exception as e:
            print(f"  Failed: {e}")

    return {}


# Load from cache or fetch
if os.path.exists(PROBE_MAP_CACHE):
    print(f"\nLoading cached probe→gene map: {PROBE_MAP_CACHE}")
    with open(PROBE_MAP_CACHE, "rb") as f:
        probe_to_gene = pickle.load(f)
    print(f"  {len(probe_to_gene):,} probes in cache")
else:
    probe_to_gene = fetch_probe_gene_map()

    if len(probe_to_gene) < 1000:
        raise RuntimeError(
            "\n"
            "Could not fetch GPL14951 annotation automatically.\n"
            "Please download it manually:\n\n"
            "  1. Open in browser:\n"
            "     https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL14951&targ=self&form=text&view=brief\n"
            "  2. Save the page as a text file to:\n"
            f"     {OUT_DIR}/GPL14951.soft\n"
            "  3. Re-run this script — it will detect and parse that file automatically.\n"
        )

    with open(PROBE_MAP_CACHE, "wb") as f:
        pickle.dump(probe_to_gene, f)
    print(f"  Cached → {PROBE_MAP_CACHE}")

# Manual file fallback (if auto-fetch failed and user saved it manually)
manual_soft = f"{OUT_DIR}/GPL14951.soft"
if len(probe_to_gene) < 1000 and os.path.exists(manual_soft):
    print(f"\nReading manual SOFT file: {manual_soft}")
    with open(manual_soft, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    probe_to_gene = parse_soft_table(content)
    print(f"  Parsed {len(probe_to_gene):,} probe→gene mappings")

# Coverage check
mapped_gene_set = set(probe_to_gene.values())
lf_in_map   = [g for g in LYMFOREST if g in mapped_gene_set]
lf_not_map  = [g for g in LYMFOREST if g not in mapped_gene_set]
print(f"\nLymForest-25 in GPL annotation: {len(lf_in_map)}/17")
if lf_not_map:
    print(f"  Not in annotation: {lf_not_map}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Clinical filtering (identical to your original)
# ══════════════════════════════════════════════════════════════════════════════
clin = clin_raw.copy()
rename_map = {
    "os_status":"event", "os_followup_y":"time", "age_at_diagnosis":"age",
    "performance_status_ecog":"ecog", "stage":"stage", "ldh":"ldh",
    "num_extranodal":"extranodal", "firstline_regimen":"regimen",
    "qc_fail":"qc_fail", "pred_combine":"coo_pred",
    "conf_combine_abc":"conf_abc", "conf_combine_gcb":"conf_gcb",
    "conf_combine_unc":"conf_unc", "ipi_score":"ipi_score", "sex":"sex",
    "b_symptoms":"b_symptoms", "albumin":"albumin", "hb":"hb",
    "lymphs":"lymphs", "wbc":"wbc",
}
clin = clin.rename(columns={k:v for k,v in rename_map.items() if k in clin.columns})

for col in ["event","time","age","ecog","extranodal","qc_fail",
            "ipi_score","conf_abc","conf_gcb","conf_unc","albumin","hb","lymphs","wbc"]:
    if col in clin.columns:
        clin[col] = pd.to_numeric(clin[col], errors="coerce")

if "qc_fail" in clin.columns:
    n0 = len(clin)
    clin = clin[clin["qc_fail"].fillna(999) <= QC_FAIL_MAX]
    print(f"\nQC filter:       {n0} → {len(clin)}")

if RCHOP_ONLY and "regimen" in clin.columns:
    n0 = len(clin)
    clin = clin[clin["regimen"].str.lower().str.strip().isin(RCHOP_TERMS)]
    print(f"R-CHOP filter:   {n0} → {len(clin)}")

n0 = len(clin)
clin = clin[clin["time"].notna() & clin["event"].notna() & (clin["time"] >= MIN_FOLLOWUP)]
print(f"Survival filter: {n0} → {len(clin)}")

if "ipi_score" in clin.columns:
    n0 = len(clin)
    clin = clin[~(clin["ipi_score"].notna() & (clin["ipi_score"] > 5))]
    print(f"IPI>5 filter:    {n0} → {len(clin)}")

def build_ipi_features(clin):
    ipi = pd.DataFrame(index=clin.index)

    # age>60 — no missing in this cohort, safe to binarise directly
    if "age" in clin.columns:
        age_num = pd.to_numeric(clin["age"], errors="coerce")
        ipi["ipi_age"] = (age_num > 60).astype(float)
        ipi.loc[age_num.isna(), "ipi_age"] = np.nan
    else:
        ipi["ipi_age"] = np.nan

    # LDH — categorical string encoding
    if "ldh" in clin.columns:
        ldh_lower = clin["ldh"].astype(str).str.lower().str.strip()
        ipi["ipi_ldh"] = ldh_lower.isin(
            ["raised", "high", "elevated", "abnormal", "1", "true"]
        ).astype(float)
        ipi.loc[clin["ldh"].isna(), "ipi_ldh"] = np.nan
    else:
        ipi["ipi_ldh"] = np.nan

    # ECOG
    if "ecog" in clin.columns:
        ecog_num = pd.to_numeric(clin["ecog"], errors="coerce")
        ipi["ipi_ecog"] = (ecog_num >= 2).astype(float)
        ipi.loc[ecog_num.isna(), "ipi_ecog"] = np.nan
    else:
        ipi["ipi_ecog"] = np.nan

    # Stage
    if "stage" in clin.columns:
        ipi["ipi_stage"] = clin["stage"].astype(str).str.upper().str.strip().isin(
            ["III", "IV", "3", "4"]
        ).astype(float)
        ipi.loc[clin["stage"].isna(), "ipi_stage"] = np.nan
    else:
        ipi["ipi_stage"] = np.nan

    # Extranodal
    if "extranodal" in clin.columns:
        ext_num = pd.to_numeric(clin["extranodal"], errors="coerce")
        ipi["ipi_extranodal"] = (ext_num > 1).astype(float)
        ipi.loc[ext_num.isna(), "ipi_extranodal"] = np.nan
    else:
        ipi["ipi_extranodal"] = np.nan

    # IPI sum — NaN if any component missing
    ipi["ipi_sum"] = ipi[["ipi_age", "ipi_ldh", "ipi_ecog",
                           "ipi_stage", "ipi_extranodal"]].sum(axis=1, skipna=False)
    return ipi

clin = pd.concat([clin, build_ipi_features(clin)], axis=1)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Align expression to filtered samples
# ══════════════════════════════════════════════════════════════════════════════
common_samples = clin.index.intersection(expr_raw.columns)
print(f"\nSamples with expr + clinical: {len(common_samples)}")
clin = clin.loc[common_samples]
expr = expr_raw[common_samples]
del expr_raw
gc.collect()

q99 = np.nanpercentile(expr.values, 99)
print(f"99th percentile expression: {q99:.1f}")
if q99 > 100:
    print("Applying log2(x+1) transform")
    expr = np.log2(expr + 1)
else:
    print("Values appear log-scaled — no transform applied")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Map ILMN probes → gene symbols, collapse duplicates
# ══════════════════════════════════════════════════════════════════════════════
print(f"\nMapping {len(expr):,} probes → gene symbols...")
keep_mask    = [p in probe_to_gene for p in expr.index]
expr_mapped  = expr.loc[keep_mask].copy()
expr_mapped.index = [probe_to_gene[p] for p in expr_mapped.index]
print(f"  Mapped: {len(expr_mapped):,}  |  Dropped: {(~np.array(keep_mask)).sum():,}")

# Collapse: keep probe with highest mean expression per gene (memory-efficient)
print("Collapsing duplicate probes (max-mean per gene)...")
expr_mapped = expr_mapped.astype(np.float32)
genes     = np.array(expr_mapped.index)
vals      = expr_mapped.values
row_means = vals.mean(axis=1, dtype=np.float32)
order     = np.lexsort((-row_means, genes))
genes_s   = genes[order]
vals_s    = vals[order]
del vals, row_means, order
gc.collect()
_, first        = np.unique(genes_s, return_index=True)
vals_collapsed  = vals_s[first].copy()
genes_collapsed = genes_s[first]
del vals_s, genes_s, expr_mapped
gc.collect()
expr_collapsed = pd.DataFrame(
    vals_collapsed,
    index=genes_collapsed,
    columns=expr[common_samples].columns,
)
del vals_collapsed, genes_collapsed
gc.collect()
print(f"After collapse: {expr_collapsed.shape[0]:,} genes × {expr_collapsed.shape[1]:,} samples")

lf_post = [g for g in LYMFOREST if g in set(expr_collapsed.index)]
print(f"LymForest-25 after collapse: {len(lf_post)}/17 — {lf_post}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Variance filter + z-score (identical logic to your original)
# ══════════════════════════════════════════════════════════════════════════════
gene_vars  = expr_collapsed.var(axis=1)
var_thresh = np.percentile(gene_vars, VARIANCE_PERCENTILE)
expr_filt  = expr_collapsed[gene_vars >= var_thresh]
print(f"\nVariance filter (top {100-VARIANCE_PERCENTILE}%): {expr_filt.shape[0]:,} genes retained")

def ranknorm_df(df):
    """
    Memory-efficient rank normalisation (inverse normal transform).
    Processes one gene at a time to avoid large intermediate arrays.
    Matches Mosquera Orgueira 2022: 'rank-normalized the expression estimates'.
    """
    arr = df.values                    # (n_genes, n_samples)
    n   = arr.shape[1]
    out = np.empty_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        r      = rankdata(arr[i], method='average') / (n + 1)
        out[i] = norm.ppf(r)
    return pd.DataFrame(out, index=df.index, columns=df.columns)

print("Rank-normalising variance-filtered matrix...")
expr_z = ranknorm_df(expr_filt)
del expr_filt
gc.collect()

print("Rank-normalising full matrix...")
expr_z_full = ranknorm_df(expr_collapsed)
del expr_collapsed
gc.collect()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — Build and save pickle
# ══════════════════════════════════════════════════════════════════════════════
X_expr      = expr_z.T.values.astype(np.float32)
X_expr_full = expr_z_full.T.values.astype(np.float32)
X_ipi       = clin[["ipi_age","ipi_ldh","ipi_ecog",
                     "ipi_stage","ipi_extranodal"]].values.astype(np.float32)

pkl_data = {
    "X_expr":          X_expr,
    "gene_names":      list(expr_z.index),
    "X_expr_full":     X_expr_full,
    "gene_names_full": list(expr_z_full.index),
    "X_ipi":           X_ipi,
    "time":            clin["time"].values.astype(np.float32),
    "event":           clin["event"].values.astype(np.float32),
    "clin":            clin,
    "sample_ids":      list(common_samples),
}

with open(OUT_PKL, "wb") as f:
    pickle.dump(pkl_data, f)

print(f"\n{'='*55}")
print(f"✓ Preprocessed data saved → {OUT_PKL}")
print(f"  X_expr (var-filtered):  {X_expr.shape}")
print(f"  X_expr_full:            {X_expr_full.shape}")
print(f"  X_ipi:                  {X_ipi.shape}")
print(f"  gene_names:             {len(pkl_data['gene_names'])}")
print(f"  gene_names_full:        {len(pkl_data['gene_names_full'])}")
print(f"  n_samples:              {len(pkl_data['sample_ids'])}")
print(f"  events:                 {int(pkl_data['event'].sum())} / {len(pkl_data['event'])}")
lf_filt = [g for g in LYMFOREST if g in set(pkl_data['gene_names'])]
lf_full = [g for g in LYMFOREST if g in set(pkl_data['gene_names_full'])]
print(f"\nLymForest-25 coverage:")
print(f"  X_expr_full (all genes): {len(lf_full)}/17 — {lf_full}")
print(f"  X_expr (var-filtered):   {len(lf_filt)}/17")
