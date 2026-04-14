"""
preprocess_gse10846.py  (fixed)
================================
GSE10846 clinical data is stored in characteristics_ch1 as:
  'Clinical info: Follow up years: 2.68'
  'Clinical info: Follow up status: DEAD'
  'Clinical info: Chemotherapy: CHOP-Like Regimen'
  'Clinical info: ECOG performance status: 1'
  'Clinical info: Stage: 3'
  'Clinical info: LDH ratio: NA'
  'Clinical info: Number of extranodal sites: 0'
  'Clinical info: Final microarray diagnosis: GCB DLBCL'
  'Age: 52'
  'Gender: male'

Fix: IPI binary features now preserve NaN for genuinely missing values
     instead of silently coding them as 0 (no risk factor).
     Missing values are handled by within-fold median imputation in the
     notebook via fit_ipi_cox_fold().
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

OUT_DIR = Path("results_gse10846")
OUT_PKL = OUT_DIR / "preprocessed.pkl"
VAR_PCT = 0.20
OUT_DIR.mkdir(exist_ok=True)

print("=" * 65)
print("GSE10846 PREPROCESSING")
print("=" * 65)

# ── Step 1: Load ──────────────────────────────────────────────────────────────
import GEOparse
print("\n[1/6] Loading GSE10846...")
gse = GEOparse.get_GEO(geo="GSE10846", destdir=str(OUT_DIR), silent=True)
all_gsm_ids = list(gse.gsms.keys())
print(f"      {len(all_gsm_ids)} samples loaded")

# ── Step 2: Expression matrix ─────────────────────────────────────────────────
print("\n[2/6] Extracting expression matrix...")
expr_dfs = []
for gsm_id in all_gsm_ids:
    gsm = gse.gsms[gsm_id]
    df  = gsm.table[['ID_REF', 'VALUE']].copy()
    df  = df.rename(columns={'VALUE': gsm_id}).set_index('ID_REF')
    expr_dfs.append(df)

expr_matrix = pd.concat(expr_dfs, axis=1).T   # (n_samples, n_probes)
expr_matrix = expr_matrix.astype(float)
print(f"      Raw matrix: {expr_matrix.shape}")

# ── Step 3: Probe → gene symbol (GPL570) ──────────────────────────────────────
print("\n[3/6] Mapping probes to gene symbols...")
gpl   = gse.gpls['GPL570']
annot = gpl.table[['ID', 'Gene Symbol']].copy()
annot.columns = ['probe_id', 'gene_symbol']
annot['gene_symbol'] = (annot['gene_symbol'].fillna('')
                        .str.split('///').str[0].str.strip().str.upper())
annot = annot[annot['gene_symbol'] != ''].drop_duplicates('probe_id')
probe_to_gene = dict(zip(annot['probe_id'], annot['gene_symbol']))
print(f"      Probes with gene annotation: {len(probe_to_gene):,}")

expr_matrix.columns = expr_matrix.columns.astype(str)
mapped      = {col: probe_to_gene[col]
               for col in expr_matrix.columns if col in probe_to_gene}
expr_mapped = expr_matrix[list(mapped.keys())].copy()
expr_mapped.columns = [mapped[c] for c in expr_mapped.columns]
expr_mapped = expr_mapped.groupby(expr_mapped.columns, axis=1).mean()
print(f"      Unique genes after probe collapse: {expr_mapped.shape[1]:,}")

# ── Step 4: Clinical data ─────────────────────────────────────────────────────
print("\n[4/6] Parsing clinical metadata...")

def parse_chars(metadata):
    """Parse characteristics_ch1 into a flat dict.
    Handles both 'Key: Value' and 'Clinical info: Key: Value' formats.
    """
    chars = {}
    for ch in metadata.get('characteristics_ch1', []):
        ch = ch.strip()
        if ch.startswith('Clinical info:'):
            rest = ch[len('Clinical info:'):].strip()
            if ':' in rest:
                k, v = rest.split(':', 1)
                chars[f'clin_{k.strip().lower()}'] = v.strip()
        elif ':' in ch:
            k, v = ch.split(':', 1)
            chars[k.strip().lower()] = v.strip()
    return chars

clin_rows = []
for gsm_id in all_gsm_ids:
    gsm   = gse.gsms[gsm_id]
    chars = parse_chars(gsm.metadata)
    row   = {'gsm_id': gsm_id}
    row.update(chars)
    clin_rows.append(row)

clin = pd.DataFrame(clin_rows).set_index('gsm_id')
print(f"      All columns: {sorted(clin.columns.tolist())}")

# ── Locate key columns ────────────────────────────────────────────────────────
def find_col(df, keywords):
    """Find first column whose name contains all keywords."""
    for col in df.columns:
        if all(k in col for k in keywords):
            return col
    return None

os_years_col   = find_col(clin, ['follow', 'year'])
os_stat_col    = find_col(clin, ['follow', 'status'])
coo_col        = find_col(clin, ['microarray', 'diagnosis'])
chemo_col      = find_col(clin, ['chemotherapy'])
ecog_col       = find_col(clin, ['ecog'])
stage_col      = find_col(clin, ['stage'])
ldh_col        = find_col(clin, ['ldh'])
extranodal_col = find_col(clin, ['extranodal'])
age_col        = 'age' if 'age' in clin.columns else None

print(f"\n      OS years col:    {os_years_col}")
print(f"      OS status col:   {os_stat_col}")
print(f"      COO col:         {coo_col}")
print(f"      Chemo col:       {chemo_col}")
print(f"      ECOG col:        {ecog_col}")
print(f"      Stage col:       {stage_col}")
print(f"      LDH col:         {ldh_col}")
print(f"      Extranodal col:  {extranodal_col}")
print(f"      Age col:         {age_col}")

def to_num(series):
    return pd.to_numeric(series.replace('NA', np.nan), errors='coerce')

# OS months (years × 12)
clin['os_months'] = (to_num(clin[os_years_col]) * 12
                     if os_years_col else np.nan)

# OS event: DEAD=1, ALIVE=0
if os_stat_col:
    su = clin[os_stat_col].str.upper().fillna('')
    clin['os_event'] = su.map(
        lambda x: 1.0 if any(w in x for w in ['DEAD', 'DECEASED'])
                  else (0.0 if any(w in x for w in ['ALIVE', 'LIVING', 'CENSORED'])
                  else np.nan))
else:
    clin['os_event'] = np.nan

# COO subtype
if coo_col:
    def map_coo(x):
        if not isinstance(x, str): return np.nan
        xu = x.upper()
        if 'GCB' in xu: return 'GCB'
        if 'ABC' in xu or 'ACTIVATED' in xu: return 'ABC'
        return 'UNC'
    clin['coo_pred'] = clin[coo_col].map(map_coo)
else:
    clin['coo_pred'] = np.nan

# Chemotherapy
if chemo_col:
    cu = clin[chemo_col].str.upper().fillna('')
    clin['is_rchop']     = cu.str.contains('R-CHOP|RCHOP|CHOP-R|R CHOP', regex=True)
    clin['is_chop_like'] = cu.str.contains('CHOP', regex=False)
else:
    clin['is_rchop'] = clin['is_chop_like'] = False

# ── IPI binary components — NaN-preserving ────────────────────────────────────
# Missing raw values are preserved as NaN rather than silently coded as 0.
# Within-fold median imputation is applied in fit_ipi_cox_fold() in the notebook.

def _binary_with_nan(series, condition_fn):
    """Apply binary condition but preserve NaN where raw value is missing."""
    num = pd.to_numeric(series.replace('NA', np.nan), errors='coerce')
    result = condition_fn(num).astype(float)
    result[num.isna()] = np.nan
    return result

if age_col:
    clin['ipi_age'] = _binary_with_nan(clin[age_col], lambda x: x > 60)
else:
    clin['ipi_age'] = np.nan

if ldh_col:
    ldh_num = to_num(clin[ldh_col])
    clin['ipi_ldh'] = (ldh_num > 1).astype(float)
    clin.loc[ldh_num.isna(), 'ipi_ldh'] = np.nan
else:
    clin['ipi_ldh'] = np.nan

if ecog_col:
    clin['ipi_ecog'] = _binary_with_nan(clin[ecog_col], lambda x: x >= 2)
else:
    clin['ipi_ecog'] = np.nan

if stage_col:
    clin['ipi_stage'] = _binary_with_nan(clin[stage_col], lambda x: x > 2)
else:
    clin['ipi_stage'] = np.nan

if extranodal_col:
    clin['ipi_extranodal'] = _binary_with_nan(clin[extranodal_col], lambda x: x > 1)
else:
    clin['ipi_extranodal'] = np.nan

print(f"\n      OS months available:  {clin['os_months'].notna().sum()} / {len(clin)}")
print(f"      OS event available:  {clin['os_event'].notna().sum()} / {len(clin)}")
print(f"      COO available:       {clin['coo_pred'].notna().sum()} / {len(clin)}")
print(f"      R-CHOP:              {clin['is_rchop'].sum()} / {len(clin)}")
print(f"      CHOP-like:           {clin['is_chop_like'].sum()} / {len(clin)}")

# IPI missingness summary
ipi_cols = ['ipi_age', 'ipi_ldh', 'ipi_ecog', 'ipi_stage', 'ipi_extranodal']
ipi_names = ['age>60', 'LDH raised', 'ECOG>=2', 'stage III/IV', 'extranodal>1']
for col, name in zip(ipi_cols, ipi_names):
    if col in clin.columns:
        n_miss = clin[col].isna().sum()
        print(f"      IPI {name}: {n_miss} missing / {len(clin)}")

# ── Step 5: Filter samples ────────────────────────────────────────────────────
print("\n[5/6] Filtering samples...")

common_ids  = list(set(clin.index) & set(expr_mapped.index))
clin        = clin.loc[common_ids]
expr_mapped = expr_mapped.loc[common_ids]

has_os = clin['os_months'].notna() & clin['os_event'].notna()
print(f"      Samples with OS data: {has_os.sum()} / {len(has_os)}")

n_rchop = int(clin['is_rchop'].sum())
if n_rchop >= 100:
    keep_mask = has_os & clin['is_rchop']
    print(f"      Applying R-CHOP filter: {keep_mask.sum()} samples")
elif int(clin['is_chop_like'].sum()) >= 100:
    keep_mask = has_os & clin['is_chop_like']
    print(f"      Applying CHOP-like filter: {keep_mask.sum()} samples")
else:
    keep_mask = has_os
    print(f"      No treatment filter — keeping all OS-complete samples")

clin        = clin[keep_mask]
expr_mapped = expr_mapped[keep_mask]
sample_ids  = list(clin.index)

time  = clin['os_months'].values.astype(np.float32)
event = clin['os_event'].values.astype(np.float32)
print(f"      Final n: {len(sample_ids)}")
print(f"      Events:  {int(event.sum())} / {len(event)} ({event.mean()*100:.1f}%)")
print(f"      Median follow-up: {np.median(time):.1f} months")

# ── Step 6: Expression preprocessing ─────────────────────────────────────────
print("\n[6/6] Preprocessing expression matrix...")

X_full         = expr_mapped.values.astype(np.float32)
gene_names_all = list(expr_mapped.columns)

p99 = np.percentile(X_full, 99)
print(f"      99th percentile: {p99:.1f}")
if p99 > 100:
    print("      Applying log2(x+1) transform...")
    X_full = np.log2(X_full + 1)
else:
    print("      Values appear log-scaled — no transform applied")

scaler   = StandardScaler()
X_full_z = scaler.fit_transform(X_full).astype(np.float32)
print(f"      Full z-scored matrix: {X_full_z.shape}")

variances      = X_full_z.var(axis=0)
thresh         = np.percentile(variances, 80)
var_mask       = variances >= thresh
X_var          = X_full_z[:, var_mask]
gene_names_var = [g for g, m in zip(gene_names_all, var_mask) if m]
print(f"      After top-20% variance filter: {X_var.shape[1]:,} genes")

# Build X_ipi — NaNs preserved for missing values
X_ipi = np.full((len(sample_ids), 5), np.nan, dtype=np.float32)
for j, col in enumerate(ipi_cols):
    if col in clin.columns:
        X_ipi[:, j] = pd.to_numeric(clin[col], errors='coerce').values.astype(np.float32)

n_ipi_complete = (~np.isnan(X_ipi).any(axis=1)).sum()
print(f"      IPI complete (all 5 features): {n_ipi_complete} / {len(sample_ids)}")
print(f"      IPI missing (≥1 feature):      {len(sample_ids) - n_ipi_complete} / {len(sample_ids)}")

# ── Save ──────────────────────────────────────────────────────────────────────
payload = {
    'X_expr':           X_var,
    'X_expr_full':      X_full_z,
    'gene_names':       gene_names_var,
    'gene_names_full':  gene_names_all,
    'X_ipi':            X_ipi,
    'time':             time,
    'event':            event,
    'clin':             clin,
    'sample_ids':       sample_ids,
}

with open(OUT_PKL, 'wb') as f:
    pickle.dump(payload, f, protocol=4)

print(f"\n{'='*65}")
print(f"SAVED → {OUT_PKL}")
print(f"{'='*65}")
print(f"  Samples:           {len(sample_ids)}")
print(f"  Events:            {int(event.sum())} ({event.mean()*100:.1f}%)")
print(f"  Genes (var filt):  {len(gene_names_var):,}")
print(f"  Genes (full):      {len(gene_names_all):,}")
print(f"  IPI complete:      {n_ipi_complete} / {len(sample_ids)}")
print(f"\nUpdate PKL_GSE10846 in the validation notebook to:")
print(f"  '{OUT_PKL}'")
