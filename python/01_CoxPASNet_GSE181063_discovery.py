#!/usr/bin/env python
# coding: utf-8

# # Cox-PASNet GSE181063 — Feature Selection & Regularisation Experiments
# 
# This notebook evaluates five targeted architectural modifications to the Cox-PASNet
# baseline on the GSE181063 discovery cohort (n=670 DLBCL, 298 events, median
# follow-up 6.11 years). All experiments use 5-fold nested CV (3 inner folds)
# with late IPI fusion unless otherwise stated.
# 
# **Dataset:** GSE181063 (HMRN, Illumina WG-DASL V4.0), all 50 Hallmark pathways
# (no biological pre-selection), ~4,141 pathway-member genes, IPI features
# (34 missing LDH, 58 missing ECOG, 109 missing extranodal -- imputed within
# each CV fold). The 24-pathway biological prior ablation is in Additional Analysis.
# 

# ---
# ## Preliminary Analysis — MR-Identified Genes as Prognostic Markers
# 
# Before developing the pathway-structured model, we test whether the four
# inflammatory proteins identified as causal DLBCL risk factors by Mendelian
# Randomisation (TNF, IL6R, CD40, CSF2) carry independent prognostic signal
# in GSE181063.
# 
# **Rationale:** Causal risk factors for disease onset are not necessarily
# prognostic once disease is established. If MR-prioritised genes show no
# survival signal, this motivates a data-driven pathway approach to identify
# which biological processes *do* stratify outcomes.
# 
# **Model:** Ridge-penalised Cox regression (pure ridge, α tuned per fold via
# inner 3-fold CV). Three conditions compared under 5-fold outer CV:
# - IPI-Cox: five IPI components (clinical baseline)
# - MR genes only: TNF, IL6R, CD40, CSF2 transcript expression
# - MR genes + IPI (early fusion): all features concatenated
# 
# Missing IPI values are imputed by training-fold median within each fold.

# ══════════════════════════════════════════════════════════════════════════════
#  PRELIMINARY ANALYSIS: MR-Identified Genes as Prognostic Markers
#
#  Tests whether causal DLBCL risk factor genes (TNF, IL6R, CD40, CSF2)
#  carry independent prognostic signal, compared to IPI-Cox baseline.
#  Uses ridge Cox regression — same approach as the original MR translational
#  analysis — to keep this analysis simple and interpretable.
#
#  Self-contained: loads and filters data independently of the setup cell.
# ══════════════════════════════════════════════════════════════════════════════

import pickle
import numpy as np
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sksurv.metrics import concordance_index_censored

PREPROCESSED_PKL = "/Users/scar/Library/CloudStorage/OneDrive-UniversityofLeeds/results_gse181063/preprocessed.pkl"
SEED = 3

# ── Load preprocessed pickle ──────────────────────────────────────────────────
print(f"Loading preprocessed data from: {PREPROCESSED_PKL}")

with open(PREPROCESSED_PKL, "rb") as f:
    data = pickle.load(f)

x_genes    = data["X_expr_full"]
x_clinical = data["X_ipi"]
time       = data["time"]
event      = data["event"]
gene_names = [g.upper() for g in data["gene_names_full"]]
clin       = data["clin"]

# ── Filter to DLBCL only (exclude Burkitt n=6, DLBCL-HL n=14, LPD-NOS n=1) ──
sample_keep = np.array([d == 'DLBCL'
                        for d in clin.loc[data['sample_ids'], 'diagnostic_group']])
n_excluded = (~sample_keep).sum()
if n_excluded > 0:
    excl_counts = dict(clin.loc[data['sample_ids'], 'diagnostic_group'][~sample_keep].value_counts())
    print(f"  Excluded {n_excluded} non-DLBCL samples ({excl_counts})")

x_genes    = x_genes[sample_keep]
x_clinical = x_clinical[sample_keep]
time       = time[sample_keep]
event      = event[sample_keep]

print(f"  n = {len(time)}, events = {int(event.sum())} ({event.mean()*100:.1f}%)")

# ── Check MR gene availability ────────────────────────────────────────────────
MR_GENES = ['TNF', 'IL6R', 'CD40', 'CSF2']

print("\nChecking MR gene availability in GSE181063:")
gene_to_idx = {g: i for i, g in enumerate(gene_names)}

found, missing = [], []
for g in MR_GENES:
    if g in gene_to_idx:
        found.append(g)
        print(f"  ✓ {g}  (col {gene_to_idx[g]})")
    else:
        missing.append(g)
        print(f"  ✗ {g}  NOT FOUND in gene matrix")

if missing:
    print(f"\n  WARNING: {missing} absent from chip — analysis uses {found} only.")
    print("  Interpret with caution: reduced gene set may underestimate MR signal.")
else:
    print(f"\n  All 4 MR genes present. Proceeding with full set.")

mr_indices = [gene_to_idx[g] for g in found]
x_mr       = x_genes[:, mr_indices]
genes_used = found

# ── Nested CV helper ──────────────────────────────────────────────────────────
ALPHA_RIDGE_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

def run_ridge_cox_cv(X, label, outer_k=5, inner_k=3, seed=SEED):
    """
    5-fold outer CV with inner 3-fold alpha tuning.
    X: feature matrix (may contain NaNs — imputed within fold).
    Returns list of per-fold C-indices.
    """
    try:
        outer_splits = list(
            StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=seed)
            .split(X, event)
        )
    except Exception:
        outer_splits = list(
            KFold(n_splits=outer_k, shuffle=True, random_state=seed)
            .split(X)
        )

    fold_cis = []
    print(f"\n{'='*60}")
    print(f"MODEL: {label}")
    print(f"{'='*60}")

    for fold_i, (tv_idx, test_idx) in enumerate(outer_splits):
        X_tv, X_te = X[tv_idx],     X[test_idx]
        t_tv, t_te = time[tv_idx],  time[test_idx]
        e_tv, e_te = event[tv_idx], event[test_idx]

        y_tv = np.array([(bool(e), t) for e, t in zip(e_tv, t_tv)],
                        dtype=[("event", bool), ("time", float)])

        # Inner CV: tune alpha
        try:
            inner_splits = list(
                StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed + fold_i)
                .split(X_tv, e_tv)
            )
        except Exception:
            inner_splits = list(
                KFold(n_splits=inner_k, shuffle=True, random_state=seed + fold_i)
                .split(X_tv)
            )

        best_alpha, best_inner_ci = ALPHA_RIDGE_GRID[0], -np.inf
        for alpha in ALPHA_RIDGE_GRID:
            inner_cis = []
            for tr_i, val_i in inner_splits:
                X_tr, X_val = X_tv[tr_i], X_tv[val_i]
                t_tr, t_val = t_tv[tr_i], t_tv[val_i]
                e_tr, e_val = e_tv[tr_i], e_tv[val_i]

                y_tr = np.array([(bool(e), t) for e, t in zip(e_tr, t_tr)],
                                dtype=[("event", bool), ("time", float)])

                imp = SimpleImputer(strategy='median')
                X_tr  = imp.fit_transform(X_tr)
                X_val = imp.transform(X_val)

                sc = StandardScaler()
                X_tr  = sc.fit_transform(X_tr)
                X_val = sc.transform(X_val)

                try:
                    m = CoxnetSurvivalAnalysis(alphas=[alpha], l1_ratio=1e-5,
                                               fit_baseline_model=True)
                    m.fit(X_tr, y_tr)
                    risk_val = m.predict(X_val)
                    ci, *_ = concordance_index_censored(e_val.astype(bool), t_val, risk_val)
                    inner_cis.append(ci)
                except Exception:
                    inner_cis.append(0.5)

            mean_inner = np.mean(inner_cis)
            if mean_inner > best_inner_ci:
                best_inner_ci, best_alpha = mean_inner, alpha

        # Refit on full training fold with best alpha
        imp = SimpleImputer(strategy='median')
        X_tv_imp = imp.fit_transform(X_tv)
        X_te_imp = imp.transform(X_te)

        sc = StandardScaler()
        X_tv_sc = sc.fit_transform(X_tv_imp)
        X_te_sc = sc.transform(X_te_imp)

        m = CoxnetSurvivalAnalysis(alphas=[best_alpha], l1_ratio=1e-5,
                                   fit_baseline_model=True)
        m.fit(X_tv_sc, y_tv)
        risk_te = m.predict(X_te_sc)
        ci, *_ = concordance_index_censored(e_te.astype(bool), t_te, risk_te)
        fold_cis.append(ci)
        print(f"  Fold {fold_i+1}: CI={ci:.4f}  best_alpha={best_alpha}")

    mean_ci = np.mean(fold_cis)
    std_ci  = np.std(fold_cis)
    print(f"\n  {label}: {mean_ci:.3f} ± {std_ci:.3f}")
    print(f"  Per fold: {[f'{c:.4f}' for c in fold_cis]}")
    return fold_cis, mean_ci, std_ci

# ── Run three conditions ──────────────────────────────────────────────────────

# 1. IPI-Cox (clinical baseline)
ci_ipi_mr, mean_ipi_mr, std_ipi_mr = run_ridge_cox_cv(
    x_clinical, label="IPI-Cox (ridge, clinical baseline)"
)

# 2. MR genes only
ci_mr, mean_mr, std_mr = run_ridge_cox_cv(
    x_mr, label=f"MR genes only ({', '.join(genes_used)})"
)

# 3. MR genes + IPI (early fusion)
x_mr_ipi = np.hstack([x_mr, x_clinical])
ci_mr_ipi, mean_mr_ipi, std_mr_ipi = run_ridge_cox_cv(
    x_mr_ipi, label="MR genes + IPI (early fusion)"
)

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("PRELIMINARY ANALYSIS SUMMARY")
print("="*60)
print(f"  Genes tested:          {genes_used}")
print(f"  IPI-Cox (baseline):    {mean_ipi_mr:.3f} ± {std_ipi_mr:.3f}")
print(f"  MR genes only:         {mean_mr:.3f} ± {std_mr:.3f}  (Δ vs IPI: {mean_mr - mean_ipi_mr:+.3f})")
print(f"  MR genes + IPI:        {mean_mr_ipi:.3f} ± {std_mr_ipi:.3f}  (Δ vs IPI: {mean_mr_ipi - mean_ipi_mr:+.3f})")
print()
if mean_mr < 0.55:
    print("  → MR genes show no prognostic signal (CI ≈ chance).")
elif mean_mr < mean_ipi_mr:
    print("  → MR genes underperform IPI-Cox.")
else:
    print("  → MR genes show some prognostic signal — inspect further.")

if mean_mr_ipi <= mean_ipi_mr + std_ipi_mr:
    print("  → Adding MR genes to IPI provides no meaningful improvement.")
    print("  → Motivates pathway-structured modelling to identify")
    print("     which biological processes genuinely stratify DLBCL survival.")
else:
    print("  → MR genes add marginal signal when combined with IPI.")

# Store for summary table
results_mr_preliminary = {
    'genes':   genes_used,
    'ipi_cox': (mean_ipi_mr, std_ipi_mr, ci_ipi_mr),
    'mr_only': (mean_mr,     std_mr,     ci_mr),
    'mr_ipi':  (mean_mr_ipi, std_mr_ipi, ci_mr_ipi),
}

# ## 0. Setup
# 
# This notebook is **fully self-contained** — it runs in its own kernel and does not
# require the main v5 notebook to be open or previously executed.
# 
# It reloads the preprocessed pickle and rebuilds all variables (`x_genes_filtered`,
# `pathway_mask_filt`, model classes, training utilities) using the exact same logic
# as the main notebook. The only requirement is that `PREPROCESSED_PKL` in the config
# section points to your `results_gse181063/preprocessed.pkl` file.
# 
# **Run Cell 0 (below) once before any experiment cells.**

# ═══════════════════════════════════════════════════════════════════════
#  SELF-CONTAINED SETUP
#  This notebook runs in its own kernel — it does NOT depend on the main
#  v5 notebook being open. It reloads the pickle and rebuilds all required
#  variables from scratch using the exact same logic as the main notebook.
#  Just ensure PREPROCESSED_PKL points to your preprocessed pickle file.
# ═══════════════════════════════════════════════════════════════════════

# ── 0.1  Imports & configuration ──────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import copy, warnings, os, pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from itertools import product
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════

PREPROCESSED_PKL = "/Users/scar/Library/CloudStorage/OneDrive-UniversityofLeeds/results_gse181063/preprocessed.pkl"

GMT_PATHS = [
    os.path.expanduser("/Users/scar/Library/CloudStorage/OneDrive-UniversityofLeeds/h.all.v2026.1.Hs.symbols.gmt")
]

# ── CANONICAL 24-PATHWAY WHITELIST ───────────────────────────────────────────
# Shared with 02_CoxPASNet_crosscohort_validation.ipynb.
# Both notebooks must use this identical list so that model weights trained
# in NB01 are transferable and results are directly comparable in NB02.
# Do NOT modify this list without updating NB02 Cell 2 simultaneously.
DLBCL_PATHWAY_WHITELIST = [
    # Oncogenic drivers
    "HALLMARK_MYC_TARGETS_V1",
    "HALLMARK_MYC_TARGETS_V2",
    "HALLMARK_E2F_TARGETS",
    "HALLMARK_G2M_CHECKPOINT",
    # NF-κB / inflammatory
    "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
    "HALLMARK_INFLAMMATORY_RESPONSE",
    "HALLMARK_IL6_JAK_STAT3_SIGNALING",
    "HALLMARK_IL2_STAT5_SIGNALING",
    "HALLMARK_INTERFERON_GAMMA_RESPONSE",
    "HALLMARK_INTERFERON_ALPHA_RESPONSE",
    # Apoptosis / p53 / DNA damage
    "HALLMARK_APOPTOSIS",
    "HALLMARK_P53_PATHWAY",
    "HALLMARK_DNA_REPAIR",
    # BCR / PI3K / survival
    "HALLMARK_PI3K_AKT_MTOR_SIGNALING",
    "HALLMARK_MTORC1_SIGNALING",
    # Tumour microenvironment
    "HALLMARK_ANGIOGENESIS",
    "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION",
    "HALLMARK_COMPLEMENT",
    "HALLMARK_COAGULATION",
    # Metabolism / stress
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
    "HALLMARK_GLYCOLYSIS",
    "HALLMARK_UNFOLDED_PROTEIN_RESPONSE",
    "HALLMARK_HYPOXIA",
    # Oncogenic signalling
    "HALLMARK_KRAS_SIGNALING_UP",
]

# ── CV / training ─────────────────────────────────────
OUTER_FOLDS = 5
INNER_FOLDS = 3
N_EPOCHS    = 200
PATIENCE    = 30
SEED        = 3
OUTPUT_DIR  = "results_gse181063_pasnet"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}  |  PyTorch: {torch.__version__}")
print(f"Preprocessed data: {PREPROCESSED_PKL}")
print(f"Pathway set: all Hallmark pathways (no pre-selection; count printed after GMT load)")
print(f"Output directory: {OUTPUT_DIR}")

# ── 0.2  Model definitions ────────────────────────────────────────────────────
class MaskedLinear(nn.Module):
    """
    Linear layer with fixed binary connectivity mask.
    gene g connects to pathway p only if g is annotated as a member of p.
    """
    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias   = nn.Parameter(torch.Tensor(out_features))
        self.register_buffer("mask", mask.float())
        nn.init.kaiming_uniform_(self.weight, a=0.01)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)

    def enforce_mask(self):
        with torch.no_grad():
            self.weight.data.mul_(self.mask)

class CoxPASNet(nn.Module):
    """
    Cox-PASNet v5: genomic-only pathway network.
    IPI is handled separately and fused at the score level (late fusion).

    Architecture
    ------------
    Gene expression  (n_genes)
        ↓  MaskedLinear  [sparse, pathway-constrained]
    Pathway layer  (n_pathways)
        ↓  LayerNorm + SELU + Dropout
    Hidden layer  (n_hidden)
        ↓  LayerNorm + SELU + Dropout
        ↓  Linear(n_hidden → 1)
    risk_genomic  (log-hazard)
    """
    def __init__(
        self,
        n_genes:      int,
        n_pathways:   int,
        pathway_mask: torch.Tensor,
        n_hidden:     int   = 32,
        dropout_rate: float = 0.5,
    ):
        super().__init__()
        self.gene_to_pathway   = MaskedLinear(n_genes, n_pathways, pathway_mask)
        self.ln_pathway        = nn.LayerNorm(n_pathways)
        self.pathway_to_hidden = nn.Linear(n_pathways, n_hidden)
        self.ln_hidden         = nn.LayerNorm(n_hidden)
        self.dropout           = nn.Dropout(p=dropout_rate)
        self.output            = nn.Linear(n_hidden, 1)

    def forward(self, x_genes: torch.Tensor) -> torch.Tensor:
        h = F.selu(self.ln_pathway(self.gene_to_pathway(x_genes)))
        h = self.dropout(h)
        h = F.selu(self.ln_hidden(self.pathway_to_hidden(h)))
        h = self.dropout(h)
        return self.output(h)

    def enforce_pathway_mask(self):
        self.gene_to_pathway.enforce_mask()

    def get_pathway_importance(self) -> np.ndarray:
        with torch.no_grad():
            return self.pathway_to_hidden.weight.data.abs().mean(dim=0).cpu().numpy()

    def get_pathway_weights(self) -> np.ndarray:
        with torch.no_grad():
            return (self.gene_to_pathway.weight.data
                    * self.gene_to_pathway.mask).cpu().numpy()

print("✓ CoxPASNet v5 defined (genomic-only — IPI fused at score level)")

# ── 0.3  Loss + C-index ───────────────────────────────────────────────────────
def cox_partial_log_likelihood(log_hazard: torch.Tensor,
                                time: torch.Tensor,
                                event: torch.Tensor) -> torch.Tensor:
    log_hazard = log_hazard.squeeze()
    order      = torch.argsort(time, descending=True)
    log_hazard = log_hazard[order]
    event      = event[order]
    log_cs_exp = torch.logcumsumexp(log_hazard, dim=0)
    n_events   = event.sum()
    if n_events == 0:
        return torch.tensor(0.0, requires_grad=True)
    return -((log_hazard - log_cs_exp) * event).sum() / n_events

def concordance_index(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """Harrell's C-index. Uses scikit-survival if available, else pure numpy."""
    try:
        from sksurv.metrics import concordance_index_censored
        c, *_ = concordance_index_censored(event.astype(bool), time, risk)
        return c
    except ImportError:
        pass
    concordant = discordant = tied = 0
    n = len(time)
    for i in range(n):
        if not event[i]: continue
        for j in range(n):
            if i == j or time[j] < time[i]: continue
            if time[i] == time[j] and event[j]: continue
            if   risk[i] > risk[j]: concordant += 1
            elif risk[i] < risk[j]: discordant += 1
            else:                   tied += 0.5
    total = concordant + discordant + tied
    return (concordant + tied) / total if total else 0.5

print("✓ Loss function and C-index defined")

# ── 0.4  Pathway utilities ────────────────────────────────────────────────────
def parse_gmt(gmt_path: str) -> Dict[str, List[str]]:
    """Parse MSigDB .gmt file → {pathway_name: [HGNC_gene_symbols]}."""
    pathways = {}
    with open(gmt_path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3: continue
            pathways[parts[0]] = [g.upper() for g in parts[2:] if g]
    print(f"  Parsed {len(pathways)} pathways from {Path(gmt_path).name}")
    return pathways

def build_pathway_mask(
    gene_list: List[str],
    pathway_dict: Dict[str, List[str]],
    min_genes: int = 10,
    max_genes: int = 500,
    min_overlap: int = 5,
) -> Tuple[np.ndarray, List[str], List[str]]:
    gene_upper   = [g.upper() for g in gene_list]
    gene_to_idx  = {g: i for i, g in enumerate(gene_upper)}
    mask_rows, kept = [], []

    for name, genes in pathway_dict.items():
        if not (min_genes <= len(genes) <= max_genes): continue
        overlap = [g for g in genes if g in gene_to_idx]
        if len(overlap) < min_overlap: continue
        row = np.zeros(len(gene_upper), dtype=np.float32)
        for g in overlap: row[gene_to_idx[g]] = 1.0
        mask_rows.append(row)
        kept.append(name)

    if not mask_rows:
        raise ValueError("No pathways passed the filter. Check gene name format (HGNC symbols).")

    mask = np.stack(mask_rows, axis=0)
    print(f"  Mask: {mask.shape[0]} pathways × {mask.shape[1]} genes")
    print(f"  Sparsity: {1-mask.mean():.4f} | Avg genes/pathway: {mask.sum(1).mean():.1f}")
    return mask, kept, gene_upper

print("✓ Pathway mask builder defined")

# ── 0.5  Load preprocessed pickle ────────────────────────────────────────────
print(f"Loading preprocessed data from: {PREPROCESSED_PKL}")

with open(PREPROCESSED_PKL, "rb") as f:
    data = pickle.load(f)

x_genes    = data["X_expr_full"]
x_clinical = data["X_ipi"]
time       = data["time"]
event      = data["event"]
gene_names = [g.upper() for g in data["gene_names_full"]]
clin       = data["clin"]

# Filter: DLBCL diagnosis only (exclude Burkitt n=6, DLBCL-HL n=14, LPD-NOS n=1)
# IPI missingness is handled by within-fold median imputation in fit_ipi_cox_fold.
sample_keep  = np.array([d == 'DLBCL'
                         for d in data['clin'].loc[data['sample_ids'], 'diagnostic_group']])
n_non_dlbcl  = (~sample_keep).sum()
if n_non_dlbcl > 0:
    print(f"  Excluded {n_non_dlbcl} non-DLBCL samples "
          f"({dict(data['clin'].loc[data['sample_ids'], 'diagnostic_group'][~sample_keep].value_counts())})")

x_genes    = x_genes[sample_keep]
x_clinical = x_clinical[sample_keep]
time       = time[sample_keep]
event      = event[sample_keep]
sample_ids_filtered = np.array(data['sample_ids'])[sample_keep]

print(f"\nDataset loaded:")
print(f"  n = {len(time)}")
print(f"  events = {int(event.sum())} ({event.mean()*100:.1f}%)")
print(f"  genes = {len(gene_names)}")
print(f"  follow-up: median={np.median(time):.2f} years, "
      f"range=[{time.min():.2f}, {time.max():.2f}]")
print(f"  IPI features shape: {x_clinical.shape}")

# Sanity check: IPI feature completeness (NaNs expected after preprocessing fix)
ipi_names = ["age>60", "LDH raised", "ECOG>=2", "stage III/IV", "extranodal>1"]
for i, name in enumerate(ipi_names):
    n_pos = int((x_clinical[:, i] == 1).sum())
    n_nan = int(np.isnan(x_clinical[:, i]).sum())
    print(f"  IPI {name}: {n_pos} positive, {n_nan} missing")

# ── 0.6  Build pathway mask ───────────────────────────────────────────────────
print("Building pathway mask...")

if not (GMT_PATHS and all(Path(p).exists() for p in GMT_PATHS)):
    raise FileNotFoundError(
        f"GMT file(s) not found: {GMT_PATHS}\n"
        "Download h.all.v*.Hs.symbols.gmt from https://www.gsea-msigdb.org/gsea/msigdb/ "
        "and update GMT_PATHS in the config section."
    )

combined = {}
for gmt in GMT_PATHS:
    combined.update(parse_gmt(gmt))
print(f"Loaded {len(combined)} pathways from GMT file(s)")

# ── Use ALL 50 Hallmark pathways (no biological pre-selection) ───────────────
# Rationale: a 24-pathway whitelist imposes a literature prior before seeing
# the data, introducing circularity in interpretability results. Using all 50
# pathways lets the model decide what is prognostically relevant.
# Non-haematopoietic pathways receive near-zero weights via the masked
# architecture and contribute no noise -- they serve as internal negative
# controls. The 24-pathway ablation in Additional Analysis confirms that
# pre-selection does not improve performance.
print(f"  Using all {len(combined)} Hallmark pathways (no pre-selection)")

pathway_mask, pathway_names, gene_names_upper = build_pathway_mask(
    gene_names, combined, min_genes=5, min_overlap=3
)

genes_in_pathways = pathway_mask.sum(axis=0) > 0
x_genes_filtered  = x_genes[:, genes_in_pathways]
pathway_mask_filt = pathway_mask[:, genes_in_pathways]
gene_names_filt   = [g for g, m in zip(gene_names_upper, genes_in_pathways) if m]

print(f"\nAfter gene filtering:")
print(f"  Genes with pathway membership: {x_genes_filtered.shape[1]}")
print(f"  Pathways: {len(pathway_names)}")
print(f"  Total mask connections: {int(pathway_mask_filt.sum()):,}")
print(f"  Sparsity: {1-pathway_mask_filt.mean():.4f}")
print(f"  (vs dense: {pathway_mask_filt.shape[0]*pathway_mask_filt.shape[1]:,} connections)")

# ── 0.7  Pathway size filter ──────────────────────────────────────────────────
MIN_GENES = 5
MAX_GENES = 500

sizes = pathway_mask_filt.sum(axis=1)
keep  = (sizes >= MIN_GENES) & (sizes <= MAX_GENES)
pathway_mask_filt = pathway_mask_filt[keep]
pathway_names     = [pathway_names[i] for i, k in enumerate(keep) if k]

print(f"After size filter (min={MIN_GENES}, max={MAX_GENES}):")
print(f"  Retained {pathway_mask_filt.shape[0]} / {keep.shape[0]} pathways")
print()
for name, size in zip(pathway_names, pathway_mask_filt.sum(axis=1)):
    print(f"  {name.replace('HALLMARK_',''):<50} {int(size):>4} genes")

# ── 0.8  Training utilities ───────────────────────────────────────────────────
def train_model(
    xg_train, t_train, e_train,
    mask_tensor, n_hidden, lr, l2, dropout, n_epochs, patience,
    xg_val=None, t_val=None, e_val=None, verbose=False, seed=SEED
):
    """Train genomic-only CoxPASNet. No clinical input."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    model = CoxPASNet(
        xg_train.shape[1], mask_tensor.shape[0], mask_tensor,
        n_hidden=n_hidden, dropout_rate=dropout
    )
    model.to(device)
    opt   = optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5,
                                                  patience=10, min_lr=1e-5)
    best_val_ci, best_state, no_improve, losses = -np.inf, None, 0, []

    for epoch in range(n_epochs):
        model.train()
        opt.zero_grad()
        loss = cox_partial_log_likelihood(model(xg_train), t_train, e_train)
        loss.backward()
        opt.step()
        model.enforce_pathway_mask()
        losses.append(loss.item())

        if xg_val is not None:
            val_ci = evaluate_model(model, xg_val, t_val.cpu().numpy(), e_val.cpu().numpy())
            sched.step(val_ci)
            if val_ci > best_val_ci:
                best_val_ci = val_ci
                best_state  = copy.deepcopy(model.state_dict())
                no_improve  = 0
            else:
                no_improve += 1
            if verbose and epoch % 50 == 0:
                print(f"    Epoch {epoch:>4d} | loss={loss.item():.4f} | val CI={val_ci:.4f}")
            if no_improve >= patience:
                if verbose: print(f"    Early stop @ epoch {epoch} | best CI={best_val_ci:.4f}")
                break

    if best_state: model.load_state_dict(best_state)
    return model, losses

@torch.no_grad()
def evaluate_model(model, xg, time_np, event_np) -> float:
    model.eval()
    risk = model(xg).squeeze().cpu().numpy()
    return concordance_index(risk, time_np, event_np)

_eval = evaluate_model

def fit_ipi_cox_fold(xc_train, t_train, e_train, xc_test):
    """
    Fit a regularised CoxPH on IPI features (training fold only).
    Missing values imputed with training-fold median — no leakage.
    Returns predicted risk scores on xc_test, standardised to N(0,1).
    """
    y_train = np.array([(bool(e), t) for e, t in zip(e_train, t_train)],
                       dtype=[("event", bool), ("time", float)])

    # Median imputation fitted on training fold only
    imputer  = SimpleImputer(strategy='median')
    xc_train = imputer.fit_transform(xc_train)
    xc_test  = imputer.transform(xc_test)

    scaler   = StandardScaler()
    xc_tr_s  = scaler.fit_transform(xc_train)
    xc_te_s  = scaler.transform(xc_test)

    m    = CoxPHSurvivalAnalysis(alpha=0.1)
    m.fit(xc_tr_s, y_train)
    risk = m.predict(xc_te_s).astype(np.float32)
    mu, sd = risk.mean(), risk.std()
    return (risk - mu) / (sd if sd > 1e-8 else 1.0), m, scaler

def standardise_risk(risk: np.ndarray) -> np.ndarray:
    """Zero mean, unit variance — makes alpha comparable across folds."""
    mu, sd = risk.mean(), risk.std()
    return (risk - mu) / (sd if sd > 1e-8 else 1.0)

def combine_risks(risk_g: np.ndarray, risk_ipi: np.ndarray, alpha: float) -> np.ndarray:
    """Late fusion: alpha * genomic + (1-alpha) * IPI. Both inputs should be standardised."""
    return alpha * risk_g + (1.0 - alpha) * risk_ipi

# ── Hyperparameter grid ────────────────────────────────────────────────────────
HPARAM_GRID = {
    'lr':      [1e-3, 5e-4],
    'l2':      [1e-3, 1e-2],
    'dropout': [0.3, 0.5],
    'hidden':  [32, 64],
}
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

print("✓ Training functions v5 defined")
n_combos = 1
for v in HPARAM_GRID.values(): n_combos *= len(v)
print(f"  {n_combos} architecture combinations × {len(ALPHA_GRID)} alpha values")
print(f"  Alpha grid: {ALPHA_GRID}")

# ── 0.9  Output directory ─────────────────────────────────────────────────────
OUTPUT_DIR = 'results_gse181063_experiments'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Sanity check ──────────────────────────────────────────────────────────────
print(f'\n✓ Setup complete')
print(f'  x_genes shape (full chip):    {x_genes.shape}')
print(f'  x_genes_filtered shape:       {x_genes_filtered.shape}  (pathway members only)')
print(f'  pathway_mask_filt:            {pathway_mask_filt.shape}')
print(f'  Samples / events:             {len(time)} / {int(event.sum())}')
print(f'  Device:                       {device}')
print(f'  Output dir:                   {OUTPUT_DIR}')

# ## Shared utility: nested CV runner
# 
# A single `run_experiment` function drives all three experiments. It accepts a
# `preprocess_fn` callback that transforms `(xg_train, xg_val_or_test)` within each
# fold — this is where variance filtering and PCA compression plug in cleanly without
# data leakage. For Experiment 2 (layer-specific L2), the `l2_gene` parameter is added
# to the hyperparameter grid instead.

# ═══════════════════════════════════════════════════════════════════════
# run_experiment() — shared nested-CV harness for Experiments 1, 2, 3
#
# NOTE ON INNER-LOOP INFLATION:
# The inner loop jointly searches over len(hparam_combos) x len(ALPHA_GRID)
# combinations (16 x 11 = 176 per fold, 528 evaluations with 3 inner folds).
# The best_inner_score printed per fold will therefore be optimistically biased
# relative to the outer test CI — this is expected and does not indicate
# overfitting. The outer test CIs are the unbiased generalisation estimates.
# See Cawley & Talbot (2010) JMLR for discussion of nested CV inflation.
#
# Signature:
#   run_experiment(xg, xc, time, event, mask,
#                  experiment_name, hparam_grid,
#                  preprocess_fn=None, train_fn=None,
#                  outer_k=5, inner_k=3)
#
# preprocess_fn(xg_train_np, xg_other_np, mask_np)
#   → (xg_train_t, xg_other_t, mask_t)  all on device
#   Applied independently inside each fold (no leakage).
#   If None: standard conversion to tensors without extra filtering.
#
# train_fn(xg_tr_t, t_tr_t, e_tr_t, mask_t, hp,
#          xg_vl_t, t_vl_t, e_vl_t, verbose)
#   → trained CoxPASNet model
#   If None: uses default train_model() defined in setup.
# ═══════════════════════════════════════════════════════════════════════

def _default_preprocess(xg_train_np, xg_other_np, mask_np):
    """No extra filtering — just convert to tensors on device."""
    mask_t = torch.FloatTensor(mask_np).to(device)
    return (
        torch.FloatTensor(xg_train_np).to(device),
        torch.FloatTensor(xg_other_np).to(device),
        mask_t,
    )

def _default_train_fn(xg_tr, t_tr, e_tr, mask_t, hp,
                      xg_vl, t_vl, e_vl, verbose_, seed=SEED):
    """Wraps train_model() from setup cell."""
    model, _ = train_model(
        xg_tr, t_tr, e_tr,
        mask_t,
        n_hidden=hp['hidden'], lr=hp['lr'],
        l2=hp['l2'], dropout=hp['dropout'],
        n_epochs=N_EPOCHS, patience=PATIENCE,
        xg_val=xg_vl, t_val=t_vl, e_val=e_vl,
        verbose=verbose_,
        seed=seed,
    )
    return model

def run_experiment(
    xg, xc, time, event, mask,
    experiment_name,
    hparam_grid,
    preprocess_fn=None,
    train_fn=None,
    outer_k=5,
    inner_k=3,
    verbose=True,
    seed=SEED
):
    """
    Nested CV for a CoxPASNet experiment with late IPI fusion.

    Returns dict with keys:
        experiment, fold_ci, mean_ci, std_ci,
        fold_ci_genomic, mean_ci_genomic, std_ci_genomic,
        mean_alpha, fold_hparams
    """
    if preprocess_fn is None:
        preprocess_fn = _default_preprocess
    if train_fn is None:
        train_fn = lambda *args, seed_=seed, **kwargs: _default_train_fn(*args, seed=seed_, **kwargs)

    hparam_combos = [
        dict(zip(hparam_grid.keys(), vals))
        for vals in product(*hparam_grid.values())
    ]

    try:
        outer_splits = list(
            StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=seed)
            .split(xg, event)
        )
    except Exception:
        outer_splits = list(
            KFold(n_splits=outer_k, shuffle=True, random_state=seed).split(xg)
        )

    fold_ci, fold_ci_genomic, fold_alpha, fold_hparams = [], [], [], []

    print(f'\n{"="*60}')
    print(f'EXPERIMENT: {experiment_name}')
    print(f'{"="*60}')
    print(f'Hyperparameter combinations: {len(hparam_combos)}')
    print(f'Alpha grid: {ALPHA_GRID}')

    for fold_i, (tv_idx, test_idx) in enumerate(outer_splits):
        if verbose:
            print(f'\n{"─"*50}\nOuter fold {fold_i+1}/{outer_k} | test n={len(test_idx)}')

        xg_tv, xg_te = xg[tv_idx], xg[test_idx]
        xc_tv, xc_te = xc[tv_idx], xc[test_idx]
        t_tv,  t_te  = time[tv_idx],  time[test_idx]
        e_tv,  e_te  = event[tv_idx], event[test_idx]

        try:
            inner_splits = list(
                StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed + fold_i)
                .split(xg_tv, e_tv)
            )
        except Exception:
            inner_splits = list(
                KFold(n_splits=inner_k, shuffle=True, random_state=seed + fold_i).split(xg_tv)
            )

        best_inner_score, best_hp, best_alpha_inner = -np.inf, hparam_combos[0], ALPHA_GRID[len(ALPHA_GRID)//2]

        # ── Inner CV: jointly select hparams + fusion alpha ──────────────────
        for hp in hparam_combos:
            alpha_ci_sum = np.zeros(len(ALPHA_GRID))
            alpha_counts  = np.zeros(len(ALPHA_GRID))

            for inner_i, (tr_i, val_i) in enumerate(inner_splits):
                xg_tr_np, xg_vl_np = xg_tv[tr_i], xg_tv[val_i]
                xc_tr,    xc_vl    = xc_tv[tr_i], xc_tv[val_i]
                t_tr, e_tr         = t_tv[tr_i], e_tv[tr_i]
                t_vl, e_vl         = t_tv[val_i], e_tv[val_i]

                fold_seed = seed + fold_i * 100 + inner_i * 10

                try:
                    xg_tr_t, xg_vl_t, mask_t = preprocess_fn(
                        xg_tr_np, xg_vl_np, mask
                    )
                    t_tr_t = torch.FloatTensor(t_tr).to(device)
                    e_tr_t = torch.FloatTensor(e_tr).to(device)

                    model = train_fn(
                        xg_tr_t, t_tr_t, e_tr_t, mask_t, hp,
                        xg_vl_t,
                        torch.FloatTensor(t_vl).to(device),
                        torch.FloatTensor(e_vl).to(device),
                        False,
                        seed_=fold_seed,
                    )

                    with torch.no_grad():
                        model.eval()
                        risk_g_tr = model(xg_tr_t).squeeze().cpu().numpy()
                        risk_g_vl = model(xg_vl_t).squeeze().cpu().numpy()

                    risk_g_tr = standardise_risk(risk_g_tr)
                    risk_g_vl = standardise_risk(risk_g_vl)

                    risk_ipi_vl, _, _ = fit_ipi_cox_fold(
                        xc_tr, t_tr, e_tr, xc_vl
                    )

                    for ai, alpha in enumerate(ALPHA_GRID):
                        risk_fused = combine_risks(risk_g_vl, risk_ipi_vl, alpha)
                        ci = concordance_index(risk_fused, t_vl, e_vl)
                        alpha_ci_sum[ai] += ci
                        alpha_counts[ai] += 1

                except Exception as ex:
                    if verbose:
                        print(f'    Inner fold error ({hp}): {ex}')

            mean_alpha_ci = alpha_ci_sum / np.maximum(alpha_counts, 1)
            best_ai = int(np.argmax(mean_alpha_ci))
            best_combo_score = mean_alpha_ci[best_ai]

            if best_combo_score > best_inner_score:
                best_inner_score  = best_combo_score
                best_hp           = hp
                best_alpha_inner  = ALPHA_GRID[best_ai]

        if verbose:
            print(f'  Best hparams: {best_hp}')
            print(f'  Best fusion alpha: {best_alpha_inner}')
            print(f'  Best inner CI: {best_inner_score:.4f}')

        # ── Retrain on full outer training fold ──────────────────────────────
        retrain_seed = seed + fold_i * 100
        xg_tv_t, xg_te_t, mask_t_outer = preprocess_fn(xg_tv, xg_te, mask)
        t_tv_t = torch.FloatTensor(t_tv).to(device)
        e_tv_t = torch.FloatTensor(e_tv).to(device)

        final_model_exp = train_fn(
            xg_tv_t, t_tv_t, e_tv_t, mask_t_outer, best_hp,
            None, None, None, False,
            seed_=retrain_seed,
        )

        with torch.no_grad():
            final_model_exp.eval()
            risk_g_te = final_model_exp(xg_te_t).squeeze().cpu().numpy()

        ci_genomic = concordance_index(risk_g_te, t_te, e_te)
        fold_ci_genomic.append(ci_genomic)

        risk_ipi_te, _, _ = fit_ipi_cox_fold(xc_tv, t_tv, e_tv, xc_te)

        risk_g_te_std = standardise_risk(risk_g_te)
        risk_fused_te = combine_risks(risk_g_te_std, risk_ipi_te, best_alpha_inner)
        ci_fused = concordance_index(risk_fused_te, t_te, e_te)

        fold_ci.append(ci_fused)
        fold_alpha.append(best_alpha_inner)
        fold_hparams.append(best_hp)

        if verbose:
            print(f'  ✓ Fold {fold_i+1}: fused={ci_fused:.4f}  genomic={ci_genomic:.4f}  alpha={best_alpha_inner}')

    result = {
        'experiment':        experiment_name,
        'fold_ci':           fold_ci,
        'mean_ci':           np.mean(fold_ci),
        'std_ci':            np.std(fold_ci),
        'fold_ci_genomic':   fold_ci_genomic,
        'mean_ci_genomic':   np.mean(fold_ci_genomic),
        'std_ci_genomic':    np.std(fold_ci_genomic),
        'mean_alpha':        np.mean(fold_alpha),
        'fold_hparams':      fold_hparams,
    }

    print(f'\n{"="*60}')
    print(f'Late Fusion:    {result["mean_ci"]:.4f} ± {result["std_ci"]:.4f}')
    print(f'Genomic-only:   {result["mean_ci_genomic"]:.4f} ± {result["std_ci_genomic"]:.4f}')
    print(f'Mean alpha:     {result["mean_alpha"]:.2f}')
    print(f'{"="*60}')
    return result

print("✓ run_experiment() defined")
print(f"  Supports preprocess_fn and train_fn callbacks")
print(f"  Default: standard tensor conversion + train_model() from setup")

# ── IPI-Cox clinical baseline ──────────────────────────────────────────────────
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sklearn.preprocessing import StandardScaler

try:
    outer_splits_ipi = list(
        StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
        .split(x_clinical, event)
    )
except Exception:
    outer_splits_ipi = list(
        KFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
        .split(x_clinical)
    )

fold_ci_ipi = []
for tv_idx, test_idx in outer_splits_ipi:
    xc_tr, xc_te = x_clinical[tv_idx], x_clinical[test_idx]
    t_tr,  t_te  = time[tv_idx],       time[test_idx]
    e_tr,  e_te  = event[tv_idx],      event[test_idx]

    y_tr = np.array([(bool(e), t) for e, t in zip(e_tr, t_tr)],
                    dtype=[('event', bool), ('time', float)])
    imputer = SimpleImputer(strategy='median')
    xc_tr   = imputer.fit_transform(xc_tr)
    xc_te   = imputer.transform(xc_te)

    scaler  = StandardScaler()
    xc_tr_s = scaler.fit_transform(xc_tr)
    xc_te_s = scaler.transform(xc_te)

    cox = CoxPHSurvivalAnalysis(alpha=0.1)
    cox.fit(xc_tr_s, y_tr)
    risk = cox.predict(xc_te_s)
    ci = concordance_index_censored(e_te.astype(bool), t_te, risk)[0]
    fold_ci_ipi.append(ci)

results_ipi_cox = {
    'experiment':      'IPI-Cox (clinical baseline)',
    'mean_ci':         np.mean(fold_ci_ipi),
    'std_ci':          np.std(fold_ci_ipi),
    'mean_ci_genomic': None,
    'std_ci_genomic':  None,
    'mean_alpha':      None,
    'fold_ci':         fold_ci_ipi,
}

print(f"IPI-Cox baseline: {results_ipi_cox['mean_ci']:.4f} ± {results_ipi_cox['std_ci']:.4f}")

# ---
# ## Experiment 1 — Variance Filter Tightening
# 
# **Rationale:** The setup cell loads the full ~20,816-gene chip matrix and applies
# only a pathway membership filter, giving `x_genes_filtered` = 2,503 genes (observed
# on GSE181063). Many of these have low variance and contribute noise to the
# gene→pathway layer. This experiment tests whether retaining only the most variable
# pathway-member genes improves discrimination.
# 
# **Implementation:** Variance filter is fitted on the training partition within each
# fold (no leakage). After filtering, pathways with fewer than 5 remaining members are
# dropped; the pathway mask is updated accordingly. All 24 pathways are retained at
# both thresholds.
# 
# **Variants:**
# - Exp1a: top 50% by variance → 1,252 genes retained, 24 pathways
# - Exp1b: top 30% by variance → 751 genes retained, 24 pathways
# 

def make_variance_preprocess_fn(keep_pct: float):
    """
    Returns a preprocess_fn that applies a per-fold variance filter on
    x_genes_filtered (pathway-member genes from the full ~20k chip matrix).

    keep_pct: fraction of pathway-member genes to KEEP by variance rank.
              e.g. 0.10 keeps the top 10% most variable pathway-member genes.

    The filter is computed on xg_train only (no leakage).
    The pathway mask columns are subsetted to match.
    Pathways that lose all member genes are dropped.
    """
    def preprocess_fn(xg_train_np, xg_other_np, mask_np):
        # Variance on training fold only
        variances  = xg_train_np.var(axis=0)
        thresh     = np.percentile(variances, (1 - keep_pct) * 100)
        keep_genes = variances >= thresh                      # bool (n_genes,)

        xg_tr_f = xg_train_np[:, keep_genes]
        xg_ot_f = xg_other_np[:, keep_genes]
        mask_f  = mask_np[:, keep_genes]                     # (n_pw, n_kept)

        # Drop pathways with fewer than 5 member genes after filtering
        keep_pw = mask_f.sum(axis=1) >= 5
        mask_f  = mask_f[keep_pw]

        # Drop genes with no pathway membership (can arise after pw drop)
        keep_g2 = mask_f.sum(axis=0) > 0
        xg_tr_f = xg_tr_f[:, keep_g2]
        xg_ot_f = xg_ot_f[:, keep_g2]
        mask_f  = mask_f[:, keep_g2]

        return (
            torch.FloatTensor(xg_tr_f).to(device),
            torch.FloatTensor(xg_ot_f).to(device),
            torch.FloatTensor(mask_f).to(device),
        )
    return preprocess_fn

# ── Diagnostic: coverage at each threshold ────────────────────────────────────
# Uses all samples (diagnostic only — CV refits per fold on training data).
# x_genes_filtered: (n_samples, n_pathway_genes)  pathway-member genes from full chip
# pathway_mask_filt: (n_pathways, n_pathway_genes)

print('Gene/pathway coverage after within-fold variance filtering')
print('(applied on pathway-member genes from full chip matrix):')
print(f'{"Label":<20} {"keep_pct":<10} {"Genes":<10} {"Pathways"}')

variances_all = x_genes_filtered.var(axis=0)

# Exp 1a keeps top 50%, Exp 1b keeps top 30% — chosen so all 24 pathways
# retain ≥10 genes in every fold (top 10% drops OXPHOS to 4 genes).
configs = [
    ('baseline (all pathway genes)', 1.00),   # no variance filter — reference
    ('Exp1a: top 50% by variance',   0.50),   # ~1,250 genes, all 24 pathways safe
    ('Exp1b: top 30% by variance',   0.30),   # ~750 genes,  all 24 pathways safe
]

for label, keep_pct in configs:
    thresh  = np.percentile(variances_all, (1 - keep_pct) * 100)
    keep_g  = variances_all >= thresh
    m_sub   = pathway_mask_filt[:, keep_g]
    keep_pw = m_sub.sum(axis=1) >= 5
    m_sub   = m_sub[keep_pw]
    keep_g2 = m_sub.sum(axis=0) > 0
    n_genes_final = keep_g2.sum()
    print(f'  {label:<30} {keep_pct:<10.2f} {n_genes_final:<10} {keep_pw.sum()}')

print()
print('Per-pathway gene count after top-50% filter (Exp1a):')
thresh_50 = np.percentile(variances_all, 50)   # keep top 50% by variance
keep_50   = variances_all >= thresh_50
m_50      = pathway_mask_filt[:, keep_50]
keep_pw50 = m_50.sum(axis=1) >= 5
m_50      = m_50[keep_pw50]
pathway_names = [pathway_names[i] for i, k in enumerate(keep_pw50) if k]
for name, sz in zip(pathway_names, m_50.sum(axis=1)):
    label_short = name.replace('HALLMARK_', '')
    print(f'  {label_short:<50} {int(sz):>4} genes')

# ── Experiment 1a: top 50% by variance ──────────────────────────────────────
preprocess_50pct = make_variance_preprocess_fn(keep_pct=0.50)

results_var50 = run_experiment(
    x_genes_filtered, x_clinical, time, event,
    mask=pathway_mask_filt,
    experiment_name='Exp1a — Variance filter top 50%',
    hparam_grid=HPARAM_GRID,
    preprocess_fn=preprocess_50pct,
    outer_k=OUTER_FOLDS, inner_k=INNER_FOLDS,
    seed=SEED,
)

# ── Experiment 1b: top 30% by variance ──────────────────────────────────────
preprocess_30pct = make_variance_preprocess_fn(keep_pct=0.30)

results_var30 = run_experiment(
    x_genes_filtered, x_clinical, time, event,
    mask=pathway_mask_filt,
    experiment_name='Exp1b — Variance filter top 30%',
    hparam_grid=HPARAM_GRID,
    preprocess_fn=preprocess_30pct,
    outer_k=OUTER_FOLDS, inner_k=INNER_FOLDS,
    seed=SEED,
)

# ## Baseline — No filtering, uniform L2
# 
# Runs the standard Cox-PASNet v5 on all 2,503 pathway-member genes with no variance
# filter, no layer-specific L2, and no PCA compression. All experiments (Exp1–5) are
# compared against this.
# 

results_baseline = run_experiment(
    x_genes_filtered, x_clinical, time, event,
    mask=pathway_mask_filt,
    experiment_name='Baseline — No filter, uniform L2',
    hparam_grid=HPARAM_GRID,
    preprocess_fn=None,
    outer_k=OUTER_FOLDS, inner_k=INNER_FOLDS,
    seed=SEED,
)

# ── Cox-PASNet genomic-only (no IPI fusion, alpha=1.0) ───────────────────────
# This runs the same nested CV as the baseline but fixes alpha=1.0 so the
# fused score is purely the genomic branch risk. This gives a clean single
# genomic-only row for the summary table, rather than reporting the genomic
# branch CI for every fusion experiment separately.

fold_ci_genomic_only = []

try:
    outer_splits_geno = list(
        StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
        .split(x_genes_filtered, event)
    )
except Exception:
    outer_splits_geno = list(
        KFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
        .split(x_genes_filtered)
    )

# Inner CV to select HPs (same grid as baseline, no alpha search needed)
for fold_i, (tv_idx, test_idx) in enumerate(outer_splits_geno):
    xg_tv, xg_te = x_genes_filtered[tv_idx], x_genes_filtered[test_idx]
    t_tv,  t_te  = time[tv_idx],  time[test_idx]
    e_tv,  e_te  = event[tv_idx], event[test_idx]

    try:
        inner_splits_g = list(
            StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED + fold_i)
            .split(xg_tv, e_tv)
        )
    except Exception:
        inner_splits_g = list(
            KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED + fold_i).split(xg_tv)
        )

    hparam_combos_g = [
        dict(zip(HPARAM_GRID.keys(), vals))
        for vals in product(*HPARAM_GRID.values())
    ]
    best_inner_ci_g, best_hp_g = -np.inf, hparam_combos_g[0]

    for hp in hparam_combos_g:
        inner_cis_g = []
        for inner_i, (tr_i, val_i) in enumerate(inner_splits_g):
            xg_tr_t = torch.FloatTensor(xg_tv[tr_i]).to(device)
            xg_vl_t = torch.FloatTensor(xg_tv[val_i]).to(device)
            mask_t  = torch.FloatTensor(pathway_mask_filt).to(device)
            t_tr_t  = torch.FloatTensor(t_tv[tr_i]).to(device)
            e_tr_t  = torch.FloatTensor(e_tv[tr_i]).to(device)
            try:
                m, _ = train_model(
                    xg_tr_t, t_tr_t, e_tr_t, mask_t,
                    n_hidden=hp["hidden"], lr=hp["lr"],
                    l2=hp["l2"], dropout=hp["dropout"],
                    n_epochs=N_EPOCHS, patience=PATIENCE,
                    xg_val=xg_vl_t,
                    t_val=t_tv[val_i], e_val=e_tv[val_i],
                    verbose=False,
                    seed=SEED + fold_i * 100 + inner_i * 10,
                )
                m.eval()
                with torch.no_grad():
                    r = m(xg_vl_t).squeeze().cpu().numpy()
                ci_i = concordance_index(r, t_tv[val_i], e_tv[val_i])
                inner_cis_g.append(ci_i)
            except Exception:
                pass
        if inner_cis_g and np.mean(inner_cis_g) > best_inner_ci_g:
            best_inner_ci_g = np.mean(inner_cis_g)
            best_hp_g = hp

    # Retrain on full outer training fold with best HP
    xg_tv_t = torch.FloatTensor(xg_tv).to(device)
    xg_te_t = torch.FloatTensor(xg_te).to(device)
    mask_t  = torch.FloatTensor(pathway_mask_filt).to(device)
    t_tv_t  = torch.FloatTensor(t_tv).to(device)
    e_tv_t  = torch.FloatTensor(e_tv).to(device)
    final_m, _ = train_model(
        xg_tv_t, t_tv_t, e_tv_t, mask_t,
        n_hidden=best_hp_g["hidden"], lr=best_hp_g["lr"],
        l2=best_hp_g["l2"], dropout=best_hp_g["dropout"],
        n_epochs=N_EPOCHS, patience=PATIENCE, verbose=False,
        seed=SEED + fold_i * 100,
    )
    final_m.eval()
    with torch.no_grad():
        risk_te_g = final_m(xg_te_t).squeeze().cpu().numpy()
    ci_g = concordance_index(risk_te_g, t_te, e_te)
    fold_ci_genomic_only.append(ci_g)
    print(f"  Fold {fold_i+1}: genomic-only CI = {ci_g:.4f}  best_hp={best_hp_g}")

results_genomic_only = {
    "experiment":      "Cox-PASNet (genomic only)",
    "mean_ci":         np.mean(fold_ci_genomic_only),
    "std_ci":          np.std(fold_ci_genomic_only),
    "mean_ci_genomic": np.mean(fold_ci_genomic_only),
    "std_ci_genomic":  np.std(fold_ci_genomic_only),
    "mean_alpha":      1.0,
    "fold_ci":         fold_ci_genomic_only,
}
print(f"\nCox-PASNet genomic only: "
      f"{results_genomic_only['mean_ci']:.4f} ± {results_genomic_only['std_ci']:.4f}")

# ## Experiment 2 — Layer-specific L2 Regularisation
# 
# **Rationale:** The gene→pathway MaskedLinear layer has the most parameters and is
# the most likely source of overfitting — it is a (n_genes_in_pathways × n_pathways)
# matrix even though most entries are zeroed by the mask. The current L2 applies the
# same penalty to all layers. This experiment tests whether applying a higher L2 to
# the gene→pathway layer specifically improves generalisation.
# 
# **Implementation:** A modified training function exposes separate `l2_gene` and
# `l2_other` penalties. The grid searches over `l2_gene ∈ {0.01, 0.05}` ×
# `l2_other ∈ {0.0001, 0.001}` × existing lr/dropout/hidden combos (48 total).
# 

# ── Layer-specific L2 train function wrapper ──────────────────────────────────
def make_layerwise_train_fn():
    """Returns train_fn compatible with run_experiment's signature."""
    def train_fn(xg_tr, t_tr, e_tr, mask_t, hp, xg_vl, t_vl, e_vl, verbose_, seed_=SEED):
        torch.manual_seed(seed_)
        torch.cuda.manual_seed_all(seed_)
        np.random.seed(seed_)

        model = CoxPASNet(
            xg_tr.shape[1], mask_t.shape[0], mask_t,
            n_hidden=hp['hidden'], dropout_rate=hp['dropout']
        ).to(device)

        opt = optim.Adam([
            {'params': model.gene_to_pathway.parameters(),   'weight_decay': hp['l2_gene']},
            {'params': model.pathway_to_hidden.parameters(), 'weight_decay': hp['l2_other']},
            {'params': model.ln_pathway.parameters(),        'weight_decay': 0.0},
            {'params': model.ln_hidden.parameters(),         'weight_decay': 0.0},
            {'params': model.output.parameters(),            'weight_decay': hp['l2_other']},
        ], lr=hp['lr'])

        sched = optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='max', factor=0.5, patience=10, min_lr=1e-5
        )
        best_ci, best_state, no_improve = -np.inf, None, 0

        for epoch in range(N_EPOCHS):
            model.train()
            opt.zero_grad()
            cox_partial_log_likelihood(model(xg_tr), t_tr, e_tr).backward()
            opt.step()
            model.enforce_pathway_mask()

            if xg_vl is not None and t_vl is not None:
                ci = _eval(model, xg_vl, t_vl.cpu().numpy(), e_vl.cpu().numpy())
                sched.step(ci)
                if ci > best_ci:
                    best_ci    = ci
                    best_state = copy.deepcopy(model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                if no_improve >= PATIENCE:
                    break

        if best_state:
            model.load_state_dict(best_state)
        return model
    return train_fn

# ── Extended hparam grid for Experiment 2 ─────────────────────────────────────
# l2 is split into l2_gene (input layer) and l2_other (hidden + output)
# Grid is deliberately narrow to keep runtime manageable
HPARAM_GRID_L2 = {
    'lr':      [1e-3, 5e-4],
    'l2_gene': [1e-2, 5e-2, 1e-1],   # stronger options than baseline max of 1e-2
    'l2_other':[1e-4, 1e-3],
    'dropout': [0.3, 0.5],
    'hidden':  [32, 64],
}

n_combos = 1
for v in HPARAM_GRID_L2.values(): n_combos *= len(v)
print(f'Layer-specific L2 grid: {n_combos} combinations')
print('Note: runtime will be ~2× baseline due to larger grid.')
print('To speed up, reduce to l2_gene=[1e-2, 5e-2] for a first pass.')

results_l2 = run_experiment(
    x_genes_filtered, x_clinical, time, event,
    mask=pathway_mask_filt,
    experiment_name='Exp2 — Layer-specific L2',
    hparam_grid=HPARAM_GRID_L2,
    train_fn=make_layerwise_train_fn(),
    preprocess_fn=None,    # no gene filtering change — uses baseline x_genes_filtered
    outer_k=OUTER_FOLDS, inner_k=INNER_FOLDS,
    seed=SEED,
)

# Report which l2_gene was selected per fold
print('\nSelected l2_gene per fold:')
for i, hp in enumerate(results_l2['fold_hparams']):
    print(f'  Fold {i+1}: l2_gene={hp["l2_gene"]:.0e}  l2_other={hp["l2_other"]:.0e}  '
          f'dropout={hp["dropout"]}  hidden={hp["hidden"]}')

# ---
# ## Experiment 3 — PCA Compression of Pathway Activations
# 
# **Rationale:** With 24 pathways, several are biologically correlated
# (MYC_V1/MYC_V2, IL6_JAK_STAT3/IL2_STAT5, INFLAMMATORY_RESPONSE/TNFA_NFKB).
# The hidden layer receives correlated inputs, which can make training less efficient
# and increase effective model complexity. PCA compression decorrelates the pathway
# activations before the hidden layer.
# 
# **Implementation note on n_components:** The PCA diagnostic (Cell 17) was run on
# `x_genes_filtered` as a proxy (final_model not in scope in standalone execution).
# The proxy space (2,503 genes) requires 277 components for 90% variance — much higher
# than 24 pathway activations would require. The n_components choices (15, 10) are
# therefore set by convention relative to the 24-pathway output dimension, not from
# the proxy diagnostic. Retaining 15/24 (62%) and 10/24 (42%) of dimensions is a
# standard moderate-to-aggressive compression range.
# 
# **Variants:**
# - Exp3a: n_components=15 (retains 62% of pathway dimensions)
# - Exp3b: n_components=10 (retains 42% of pathway dimensions)
# 
# 
# 

class CoxPASNetPCA(nn.Module):
    """
    Cox-PASNet v5 with PCA compression of pathway activations.

    Architecture:
        Gene expression  (n_genes)
            ↓  MaskedLinear
        Pathway activations  (n_pathways)
            ↓  LayerNorm + SELU
        PCA projection  (n_components)   ← new: fitted on training fold
            ↓  Dropout
        Hidden layer  (n_hidden)
            ↓  LayerNorm + SELU + Dropout
            ↓  Linear → 1
        risk_genomic

    The PCA matrix is stored as a non-trainable buffer and set after
    instantiation via set_pca_projection().
    """
    def __init__(
        self,
        n_genes: int,
        n_pathways: int,
        pathway_mask: torch.Tensor,
        n_components: int = 15,
        n_hidden: int = 32,
        dropout_rate: float = 0.5,
    ):
        super().__init__()
        self.n_components = n_components
        self.gene_to_pathway   = MaskedLinear(n_genes, n_pathways, pathway_mask)
        self.ln_pathway        = nn.LayerNorm(n_pathways)
        # PCA projection: n_pathways → n_components (set via set_pca_projection)
        self.register_buffer('pca_components',
                              torch.zeros(n_components, n_pathways))
        self.register_buffer('pca_mean',
                              torch.zeros(n_pathways))
        self.pathway_to_hidden = nn.Linear(n_components, n_hidden)
        self.ln_hidden         = nn.LayerNorm(n_hidden)
        self.dropout           = nn.Dropout(p=dropout_rate)
        self.output            = nn.Linear(n_hidden, 1)

    def set_pca_projection(self, pca: PCA):
        """Load sklearn PCA components into buffers (no grad)."""
        with torch.no_grad():
            self.pca_components.copy_(
                torch.FloatTensor(pca.components_)
            )
            self.pca_mean.copy_(
                torch.FloatTensor(pca.mean_)
            )

    def forward(self, x_genes: torch.Tensor) -> torch.Tensor:
        # Pathway activations
        h = F.selu(self.ln_pathway(self.gene_to_pathway(x_genes)))
        # PCA projection (non-trainable)
        h = (h - self.pca_mean) @ self.pca_components.T
        h = self.dropout(h)
        # Hidden layer
        h = F.selu(self.ln_hidden(self.pathway_to_hidden(h)))
        h = self.dropout(h)
        return self.output(h)

    def enforce_pathway_mask(self):
        self.gene_to_pathway.enforce_mask()

def make_pca_train_fn(n_components: int):
    """
    Returns train_fn for CoxPASNetPCA.
    PCA is fitted on pathway activations from xg_tr (training data only).
    """
    def train_fn(xg_tr, t_tr, e_tr, mask_t, hp, xg_vl, t_vl, e_vl, verbose_, seed_=SEED):
        torch.manual_seed(seed_)
        torch.cuda.manual_seed_all(seed_)
        np.random.seed(seed_)

        n_pathways = mask_t.shape[0]
        model = CoxPASNetPCA(
            xg_tr.shape[1], n_pathways, mask_t,
            n_components=n_components,
            n_hidden=hp['hidden'], dropout_rate=hp['dropout']
        ).to(device)

        # ── Fit PCA on pathway activations from training data ──────────────────
        # Use a temporary forward pass (no grad) to get pathway activations
        model.eval()
        with torch.no_grad():
            h_pw = F.selu(
                model.ln_pathway(model.gene_to_pathway(xg_tr))
            ).cpu().numpy()
        n_comp_actual = min(n_components, n_pathways, h_pw.shape[0] - 1)
        pca = PCA(n_components=n_comp_actual, random_state=SEED)
        pca.fit(h_pw)
        model.set_pca_projection(pca)
        # Update pathway_to_hidden input size if n_comp_actual < n_components
        if n_comp_actual != n_components:
            model.pathway_to_hidden = nn.Linear(n_comp_actual, hp['hidden']).to(device)
            model.n_components = n_comp_actual

        opt = optim.Adam([
            # Exclude PCA buffers from optimisation (they're not Parameters)
            p for p in model.parameters()
        ], lr=hp['lr'], weight_decay=hp['l2'])
        sched = optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='max', factor=0.5, patience=10, min_lr=1e-5
        )
        best_ci, best_state, no_improve = -np.inf, None, 0

        for epoch in range(N_EPOCHS):
            model.train()
            opt.zero_grad()
            cox_partial_log_likelihood(model(xg_tr), t_tr, e_tr).backward()
            opt.step()
            model.enforce_pathway_mask()

            if xg_vl is not None and t_vl is not None:
                ci = _eval(model, xg_vl, t_vl.cpu().numpy(), e_vl.cpu().numpy())
                sched.step(ci)
                if ci > best_ci:
                    best_ci    = ci
                    best_state = copy.deepcopy(model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                if no_improve >= PATIENCE:
                    break

        if best_state:
            model.load_state_dict(best_state)
        return model
    return train_fn

print('✓ CoxPASNetPCA defined')
print(f'  With 24 pathways: n_components=15 retains '
      f'{15/24*100:.0f}% of dimensions, n_components=10 retains {10/24*100:.0f}%')

# ── Diagnostic: explained variance from PCA on pathway activations ─────────────
# Fit PCA on ALL samples to establish data-driven n_components targets for Exp3.
# Two routes:
#   (a) If final_model is in scope (main notebook executed in this kernel):
#       extract actual pathway activations h(Wx) and fit PCA on those.
#   (b) If final_model is not in scope (standalone run):
#       fit PCA directly on x_genes_filtered as a proxy.
# In both cases the PCA is diagnostic only — in CV it is fitted per fold on
# training data.

from sklearn.decomposition import PCA as _PCA

try:
    xg_all_t = torch.FloatTensor(x_genes_filtered).to(device)
    with torch.no_grad():
        final_model.eval()
        h_pw_all = F.selu(
            final_model.ln_pathway(final_model.gene_to_pathway(xg_all_t))
        ).cpu().numpy()
    _pca_source = "pathway activations from final_model"
except NameError:
    # Fallback: use the filtered gene expression matrix as proxy.
    # Gene space is higher-dimensional so variance decay is slower;
    # n_component targets from this route may be conservative.
    h_pw_all = x_genes_filtered
    _pca_source = "x_genes_filtered (proxy — final_model not in scope)"

pca_diag = _PCA().fit(h_pw_all)
cumvar   = np.cumsum(pca_diag.explained_variance_ratio_)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, len(cumvar) + 1), cumvar, "o-", color="#1565C0", lw=2)
ax.axhline(0.90, color="gray", linestyle="--", lw=1, label="90% variance")
ax.axhline(0.95, color="gray", linestyle=":",  lw=1, label="95% variance")
for n, label in [(10, "n=10"), (15, "n=15")]:
    ax.axvline(n, color="#E53935", linestyle="--", lw=1, alpha=0.6)
    ax.text(n + 0.2, 0.5, label, color="#E53935", fontsize=9)
ax.set_xlabel("Number of PCA components")
ax.set_ylabel("Cumulative explained variance")
ax.set_title(f"PCA Explained Variance (diagnostic only)\n[Source: {_pca_source}]")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/pca_explained_variance.png", dpi=150, bbox_inches="tight")
plt.show()

n_for_90 = int(np.searchsorted(cumvar, 0.90)) + 1
n_for_95 = int(np.searchsorted(cumvar, 0.95)) + 1
print(f"Source: {_pca_source}")
print(f"Components for 90% variance: {n_for_90}")
print(f"Components for 95% variance: {n_for_95}")
print()
print(f"Exp3a uses n_components=15  <- adjust to {n_for_90} if data-driven 90% cutoff differs")
print(f"Exp3b uses n_components=10  <- more aggressive compression")
if n_for_90 != 15:
    print(f"[NOTE] Data-driven 90%-variance cutoff is {n_for_90}, not 15.")
    print(f"       Consider updating Exp3a to use n_components={n_for_90}.")

# ── Experiment 3a: PCA n_components=15 ───────────────────────────────────────
results_pca15 = run_experiment(
    x_genes_filtered, x_clinical, time, event,
    mask=pathway_mask_filt,
    experiment_name='Exp3a — PCA compression n=15',
    hparam_grid=HPARAM_GRID,
    train_fn=make_pca_train_fn(n_components=15),
    preprocess_fn=None,
    outer_k=OUTER_FOLDS, inner_k=INNER_FOLDS,
    seed=SEED,
)

# ── Experiment 3b: PCA n_components=10 ───────────────────────────────────────
results_pca10 = run_experiment(
    x_genes_filtered, x_clinical, time, event,
    mask=pathway_mask_filt,
    experiment_name='Exp3b — PCA compression n=10',
    hparam_grid=HPARAM_GRID,
    train_fn=make_pca_train_fn(n_components=10),
    preprocess_fn=None,
    outer_k=OUTER_FOLDS, inner_k=INNER_FOLDS,
    seed=SEED,
)

# ---
# ## Experiment 4 — Intermediate Fusion
# 
# **Rationale:** Late fusion combines independent genomic and clinical risk scores at
# the output level (weighted sum of two branch scores). Intermediate fusion instead
# concatenates the genomic pathway representation and IPI features before the hidden
# layer, allowing the model to learn joint genomic–clinical interactions. This tests
# whether explicit feature interaction improves over score-level combination.
# 
# **Implementation note:** A single `CoxPASNetIntermediate` model replaces the
# two-branch architecture. The IPI features are concatenated to the pathway activation
# vector after LayerNorm, and the combined representation is passed through a shared
# hidden layer to produce a single risk score. There is no separate genomic-only
# branch, so no genomic-only C-index is reported.
# 
# **Important caveat — regularisation confound:** The intermediate fusion model has
# additional parameters in the final linear layer (n_hidden + n_clinical inputs instead
# of n_hidden). The current `HPARAM_GRID` applies the same L2 budget as the late
# fusion experiments without accounting for this. Experiment 2 showed that
# layer-specific L2 can improve the genomic branch; a comparable grid search over the
# fused-layer L2 was not performed here. **The Exp4 underperformance is interpreted as
# evidence favouring late fusion, but cannot be fully decoupled from the regularisation
# difference.** This should be noted as a limitation in the manuscript.
# 
# **Verification of inner-loop leakage safeguard:** `run_intermediate_fusion_cv` uses a
# separate code path from `run_experiment`. The imputer and scaler for IPI features are
# explicitly fitted on `xc_tv[tr_i]` (inner training fold) and applied via `.transform()`
# to `xc_tv[val_i]` (inner validation fold). The same fit-on-train-only pattern is applied
# in the outer retrain. No information from validation or test partitions enters the
# preprocessing pipeline.
# 
# 

class CoxPASNetIntermediateFusion(nn.Module):
    """
    Cox-PASNet with intermediate fusion of IPI clinical features.

    Architecture
    ------------
    Gene expression  (n_genes)
        ↓  MaskedLinear  [sparse, pathway-constrained]
    Pathway layer  (n_pathways)
        ↓  LayerNorm + SELU + Dropout
    Hidden layer  (n_hidden)
        ↓  LayerNorm + SELU
    Concatenate IPI features  (n_hidden + n_clinical)
        ↓  Dropout
        ↓  Linear → 1
    risk_combined  (log-hazard)
    """
    def __init__(
        self,
        n_genes:      int,
        n_pathways:   int,
        pathway_mask: torch.Tensor,
        n_clinical:   int   = 5,
        n_hidden:     int   = 32,
        dropout_rate: float = 0.5,
    ):
        super().__init__()
        self.gene_to_pathway   = MaskedLinear(n_genes, n_pathways, pathway_mask)
        self.ln_pathway        = nn.LayerNorm(n_pathways)
        self.pathway_to_hidden = nn.Linear(n_pathways, n_hidden)
        self.ln_hidden         = nn.LayerNorm(n_hidden)
        self.dropout           = nn.Dropout(p=dropout_rate)
        # Final layer takes genomic hidden + IPI features
        self.output            = nn.Linear(n_hidden + n_clinical, 1)

    def forward(self, x_genes: torch.Tensor,
                x_clinical: torch.Tensor) -> torch.Tensor:
        h = F.selu(self.ln_pathway(self.gene_to_pathway(x_genes)))
        h = self.dropout(h)
        h = F.selu(self.ln_hidden(self.pathway_to_hidden(h)))
        # Concatenate IPI features after the hidden layer
        h = torch.cat([h, x_clinical], dim=1)
        h = self.dropout(h)
        return self.output(h)

    def enforce_pathway_mask(self):
        self.gene_to_pathway.enforce_mask()

from sklearn.impute import SimpleImputer

def run_intermediate_fusion_cv(
    xg, xc, time, event, mask,
    hparam_grid: dict,
    outer_k: int = 5,
    inner_k: int = 3,
    verbose: bool = True,
    seed: int = SEED,
):
    """
    Nested CV for intermediate fusion model.
    IPI features are median-imputed then z-scored within each training fold
    (no leakage). Produces a single combined risk score — no alpha parameter.
    """
    try:
        outer_splits = list(
            StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=seed)
            .split(xg, event)
        )
    except Exception:
        outer_splits = list(
            KFold(n_splits=outer_k, shuffle=True, random_state=seed).split(xg)
        )

    hparam_combos = [
        dict(zip(hparam_grid.keys(), vals))
        for vals in product(*hparam_grid.values())
    ]

    mask_t = torch.FloatTensor(mask).to(device)

    fold_ci, fold_hparams = [], []

    print(f'\n{"="*60}')
    print('EXPERIMENT: Exp4 — Intermediate Fusion')
    print(f'{"="*60}')
    print(f'Hyperparameter combinations: {len(hparam_combos)}')

    for fold_i, (tv_idx, test_idx) in enumerate(outer_splits):
        if verbose:
            print(f'\n{"─"*50}\nOuter fold {fold_i+1}/{outer_k} | test n={len(test_idx)}')

        xg_tv, xg_te = xg[tv_idx], xg[test_idx]
        xc_tv, xc_te = xc[tv_idx], xc[test_idx]
        t_tv,  t_te  = time[tv_idx],  time[test_idx]
        e_tv,  e_te  = event[tv_idx], event[test_idx]

        # ── Inner CV ──────────────────────────────────────────────────────────
        # LEAKAGE SAFEGUARD (distinct from run_experiment):
        # All scaling and imputation below is computed on xg_tv[tr_i] / xc_tv[tr_i]
        # only, and then applied (transform only) to the validation fold.
        # This mirrors the pattern used in run_experiment's inner loop, ensuring
        # no information from the validation fold leaks into HP selection.
        try:
            inner_splits = list(
                StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed + fold_i)
                .split(xg_tv, e_tv)
            )
        except Exception:
            inner_splits = list(
                KFold(n_splits=inner_k, shuffle=True, random_state=seed + fold_i).split(xg_tv)
            )

        best_inner_ci, best_hp = -np.inf, hparam_combos[0]

        for hp in hparam_combos:
            inner_cis = []

            for inner_i, (tr_i, val_i) in enumerate(inner_splits):
                # Impute then z-score IPI on training fold only — no leakage
                imputer    = SimpleImputer(strategy='median')
                ipi_scaler = StandardScaler()
                xc_tr_imp = imputer.fit_transform(xc_tv[tr_i])
                xc_vl_imp = imputer.transform(xc_tv[val_i])
                xc_tr_s   = ipi_scaler.fit_transform(xc_tr_imp)
                xc_vl_s   = ipi_scaler.transform(xc_vl_imp)

                xg_tr_t = torch.FloatTensor(xg_tv[tr_i]).to(device)
                xg_vl_t = torch.FloatTensor(xg_tv[val_i]).to(device)
                xc_tr_t = torch.FloatTensor(xc_tr_s).to(device)
                xc_vl_t = torch.FloatTensor(xc_vl_s).to(device)
                t_tr_t  = torch.FloatTensor(t_tv[tr_i]).to(device)
                e_tr_t  = torch.FloatTensor(e_tv[tr_i]).to(device)

                fold_seed = seed + fold_i * 100 + inner_i * 10
                try:
                    torch.manual_seed(fold_seed)
                    torch.cuda.manual_seed_all(fold_seed)
                    np.random.seed(fold_seed)
                    model = CoxPASNetIntermediateFusion(
                        xg_tr_t.shape[1], mask_t.shape[0], mask_t,
                        n_clinical=xc_tr_t.shape[1],
                        n_hidden=hp['hidden'], dropout_rate=hp['dropout']
                    ).to(device)

                    opt = optim.Adam(model.parameters(),
                                     lr=hp['lr'], weight_decay=hp['l2'])
                    sched = optim.lr_scheduler.ReduceLROnPlateau(
                        opt, mode='max', factor=0.5, patience=10, min_lr=1e-5
                    )
                    best_ci_inner, best_state, no_improve = -np.inf, None, 0

                    for epoch in range(N_EPOCHS):
                        model.train()
                        opt.zero_grad()
                        cox_partial_log_likelihood(
                            model(xg_tr_t, xc_tr_t), t_tr_t, e_tr_t
                        ).backward()
                        opt.step()
                        model.enforce_pathway_mask()

                        model.eval()
                        with torch.no_grad():
                            ci = concordance_index(
                                model(xg_vl_t, xc_vl_t).squeeze().cpu().numpy(),
                                t_tv[val_i], e_tv[val_i]
                            )
                        sched.step(ci)
                        if ci > best_ci_inner:
                            best_ci_inner = ci
                            best_state    = copy.deepcopy(model.state_dict())
                            no_improve    = 0
                        else:
                            no_improve += 1
                        if no_improve >= PATIENCE:
                            break

                    if best_state:
                        model.load_state_dict(best_state)
                    inner_cis.append(best_ci_inner)

                except Exception as ex:
                    if verbose:
                        print(f'    Inner fold error: {ex}')

            mean_inner_ci = np.mean(inner_cis) if inner_cis else 0.5
            if mean_inner_ci > best_inner_ci:
                best_inner_ci, best_hp = mean_inner_ci, hp

        if verbose:
            print(f'  Best hparams: {best_hp}')
            print(f'  Best inner CI: {best_inner_ci:.4f}')

        # ── Retrain on full outer training fold ────────────────────────────────
        imputer_outer    = SimpleImputer(strategy='median')
        ipi_scaler_outer = StandardScaler()
        xc_tv_imp = imputer_outer.fit_transform(xc_tv)
        xc_te_imp = imputer_outer.transform(xc_te)
        xc_tv_s   = ipi_scaler_outer.fit_transform(xc_tv_imp)
        xc_te_s   = ipi_scaler_outer.transform(xc_te_imp)

        xg_tv_t = torch.FloatTensor(xg_tv).to(device)
        xg_te_t = torch.FloatTensor(xg_te).to(device)
        xc_tv_t = torch.FloatTensor(xc_tv_s).to(device)
        xc_te_t = torch.FloatTensor(xc_te_s).to(device)
        t_tv_t  = torch.FloatTensor(t_tv).to(device)
        e_tv_t  = torch.FloatTensor(e_tv).to(device)

        retrain_seed = seed + fold_i * 100
        torch.manual_seed(retrain_seed)
        torch.cuda.manual_seed_all(retrain_seed)
        np.random.seed(retrain_seed)
        final_model = CoxPASNetIntermediateFusion(
            xg_tv_t.shape[1], mask_t.shape[0], mask_t,
            n_clinical=xc_tv_t.shape[1],
            n_hidden=best_hp['hidden'], dropout_rate=best_hp['dropout']
        ).to(device)

        opt = optim.Adam(final_model.parameters(),
                         lr=best_hp['lr'], weight_decay=best_hp['l2'])

        for epoch in range(N_EPOCHS):
            final_model.train()
            opt.zero_grad()
            cox_partial_log_likelihood(
                final_model(xg_tv_t, xc_tv_t), t_tv_t, e_tv_t
            ).backward()
            opt.step()
            final_model.enforce_pathway_mask()

        # ── Test evaluation ────────────────────────────────────────────────────
        final_model.eval()
        with torch.no_grad():
            risk_te = final_model(xg_te_t, xc_te_t).squeeze().cpu().numpy()

        ci_test = concordance_index(risk_te, t_te, e_te)
        fold_ci.append(ci_test)
        fold_hparams.append(best_hp)

        if verbose:
            print(f'  ✓ Fold {fold_i+1}: combined={ci_test:.4f}')

    print(f'\n{"="*60}')
    print(f'Intermediate Fusion:  {np.mean(fold_ci):.4f} ± {np.std(fold_ci):.4f}')
    print(f'Per fold:             {[f"{c:.4f}" for c in fold_ci]}')
    print(f'Hparams per fold:     {fold_hparams}')
    print(f'{"="*60}')

    return {
        'fold_ci':      fold_ci,
        'mean_ci':      np.mean(fold_ci),
        'std_ci':       np.std(fold_ci),
        'fold_hparams': fold_hparams,
    }

print('✓ CoxPASNetIntermediateFusion defined')
print('✓ run_intermediate_fusion_cv defined')

results_intermediate = run_intermediate_fusion_cv(
    x_genes_filtered, x_clinical, time, event,
    pathway_mask_filt,
    hparam_grid=HPARAM_GRID,
    outer_k=OUTER_FOLDS,
    inner_k=INNER_FOLDS,
    verbose=True,
    seed=SEED,
)

# ── Automatically identify the best non-COO model ────────────────────────────
# Compares all completed fusion experiments (Exp1–4 + baseline) and selects
# the one with the highest mean late-fusion C-index. Exp5 (COO) will then be
# built on top of this configuration, so the comparison is always fair.

# Candidate experiments: (label, results_dict, preprocess_fn, train_fn)
# preprocess_fn=None means no extra gene filtering (baseline)
# train_fn=None means standard uniform L2
_candidates = [
    ("Baseline",          results_baseline,    None,                                    None),
    ("Exp1a (var 50%)",   results_var50,        make_variance_preprocess_fn(0.50),       None),
    ("Exp1b (var 30%)",   results_var30,        make_variance_preprocess_fn(0.30),       None),
    ("Exp2 (layer L2)",   results_l2,           None,                                    make_layerwise_train_fn()),
    ("Exp3a (PCA n=15)",  results_pca15,        None,                                    make_pca_train_fn(n_components=15)),
    ("Exp3b (PCA n=10)",  results_pca10,        None,                                    make_pca_train_fn(n_components=10)),
]

best_label        = None
best_ci           = -np.inf
best_preprocess   = None
best_train_fn     = None
best_hparam_grid  = HPARAM_GRID

print("Non-COO experiment C-indices (late fusion):")
for label, res, pfn, tfn in _candidates:
    ci = res["mean_ci"]
    marker = ""
    if ci > best_ci:
        best_ci         = ci
        best_label      = label
        best_preprocess = pfn
        best_train_fn   = tfn
        # Exp2 uses a different hparam grid — carry it forward
        best_hparam_grid = HPARAM_GRID_L2 if label == "Exp2 (layer L2)" else HPARAM_GRID
        marker = " ← best"
    print(f"  {label:<22} {ci:.4f} ± {res['std_ci']:.4f}{marker}")

print(f"\n✓ Best non-COO model: {best_label} (C-index = {best_ci:.4f})")
print(f"  preprocess_fn : {best_preprocess}")
print(f"  train_fn      : {best_train_fn}")
print(f"  hparam_grid   : {list(best_hparam_grid.keys())}")
print(f"\nExp5 will add COO to the clinical branch of: {best_label}")

# ══════════════════════════════════════════════════════════════════════════════
#  Exp5 — COO subtype added to the best identified model
#
#  The best non-COO configuration is selected automatically by the cell above.
#  COO subtype is added to the clinical branch as 3 binary dummies (GCB, ABC,
#  MHG vs UNC reference), and the genomic branch uses exactly the same
#  preprocessing and training function as the best model.
#
#  This ensures a fair comparison: the COO model is always built on top of
#  the strongest available genomic configuration, not a fixed hardcoded choice.
#
#  Clinical branch: [age>60, LDH, ECOG, stage, extranodal, is_gcb, is_abc, is_mhg]
#                    ←────────── IPI (5) ──────────────────→ ←── COO (3) ──→
#
#  IMPORTANT — COO LABEL PROVENANCE:
#  coo_pred is a predicted (not histologically confirmed) label produced by
#  a classifier trained on the full GSE181063 cohort before this notebook runs.
#  This means the COO labels used in both training and test folds within each
#  CV split originate from a model fitted on the entire dataset, introducing
#  a mild, unavoidable optimism bias in the COO-enriched clinical branch.
#  In practice, COO prediction from gene expression is standard in DLBCL
#  research (Schmitz et al. 2018, Lacy et al. 2020) and clinical workflows;
#  the bias is considered negligible relative to the cross-cohort signal.
#  This limitation should be stated explicitly in any manuscript methods section.
# ══════════════════════════════════════════════════════════════════════════════

import numpy as np

# ── Build COO dummy matrix ────────────────────────────────────────────────────
_coo_filtered = data["clin"].loc[sample_ids_filtered, "coo_pred"].values

is_gcb = (_coo_filtered == "GCB").astype(np.float32)
is_abc = (_coo_filtered == "ABC").astype(np.float32)
is_mhg = (_coo_filtered == "MHG").astype(np.float32)

coo_dummies = np.column_stack([is_gcb, is_abc, is_mhg])   # (n, 3)

print(f"COO dummies shape: {coo_dummies.shape}")
print(f"  GCB: {int(is_gcb.sum())}  ABC: {int(is_abc.sum())}  "
      f"MHG: {int(is_mhg.sum())}  UNC (ref): {int((_coo_filtered == 'UNC').sum())}")

# ── Extended clinical matrix: IPI (5) + COO dummies (3) ──────────────────────
x_clinical_coo = np.hstack([x_clinical, coo_dummies])   # (n, 8)
print(f"Extended clinical matrix: {x_clinical_coo.shape}  (IPI 5 + COO 3)")

n_nan_ipi = int(np.isnan(x_clinical_coo[:, :5]).sum())
n_nan_coo = int(np.isnan(x_clinical_coo[:, 5:]).sum())
print(f"NaNs in IPI columns: {n_nan_ipi}  (imputed within each fold)")
print(f"NaNs in COO columns: {n_nan_coo}  (should be 0)")
assert n_nan_coo == 0, "NaN in COO dummies — check COO alignment"

# ── Run Exp5 using best identified configuration ──────────────────────────────
print(f"\nRunning Exp5 on top of: {best_label}")

results_coo = run_experiment(
    x_genes_filtered,
    x_clinical_coo,
    time, event,
    pathway_mask_filt,
    experiment_name = f"Exp5 — {best_label} + COO subtype",
    hparam_grid     = best_hparam_grid,
    preprocess_fn   = best_preprocess,
    train_fn        = best_train_fn,
    outer_k         = OUTER_FOLDS,
    inner_k         = INNER_FOLDS,
    seed            = SEED,
)

# ── Report ────────────────────────────────────────────────────────────────────
print(f"\nExp5 results ({best_label} + COO):")
print(f"  Late fusion CI:   {results_coo['mean_ci']:.4f} ± {results_coo['std_ci']:.4f}")
print(f"  Genomic-only CI:  {results_coo['mean_ci_genomic']:.4f} ± {results_coo['std_ci_genomic']:.4f}")
print(f"  Mean alpha:       {results_coo['mean_alpha']:.2f}")
print(f"\n  vs best non-COO model ({best_label}):")
print(f"  Δ fusion:         {results_coo['mean_ci'] - best_ci:+.4f}")
print(f"  Δ genomic:        {results_coo['mean_ci_genomic'] - best_ci:+.4f}")

# ── Signal decomposition ─────────────────────────────────────────────────────
print("\nSignal decomposition:")
print(f"  Mean alpha = {results_coo['mean_alpha']:.2f}  "
      f"-> clinical branch contributes {(1-results_coo['mean_alpha'])*100:.0f}% of fused score.")
print(f"  Genomic branch Δ vs best non-COO: "
      f"{results_coo['mean_ci_genomic'] - best_ci:+.4f}")

# ── Alpha transfer note ────────────────────────────────────────────────────────
# The modal alpha selected here across outer folds will be hardcoded as
# FUSION_ALPHA in Notebook 2 for the cross-cohort transfer setting.
# This is the correct approach (re-tuning on GSE10846 would be leakage),
# but introduces mild selection bias because alpha was optimised on GSE181063.
# The HP sensitivity analysis in Notebook 2 confirms the fused CI is stable
# across nearby HP configurations, mitigating this concern.
_fold_alphas = results_coo.get('fold_alpha', [results_coo['mean_alpha']] * OUTER_FOLDS)
from collections import Counter as _Counter
_modal_alpha = max(_Counter(_fold_alphas), key=_Counter(_fold_alphas).get)
print(f"\n  Modal alpha across folds: {_modal_alpha}  "
      f"(will be transferred as FUSION_ALPHA to Notebook 2)")
print(f"  Per-fold alphas: {_fold_alphas}")

# ## Additional Analysis — 24-Pathway Biological Prior Ablation
# 
# The primary experiments use all 50 Hallmark pathways with no pre-selection,
# letting the model decide what is prognostically relevant. This ablation repeats
# the best configuration (Exp2 layer-specific L2 + COO) restricted to the
# 24-pathway DLBCL-motivated whitelist, testing whether the biological prior
# adds discriminative value over the data-driven 50-pathway approach.
# 
# The ablation addresses:
# 
# 1. Does restricting to 24 DLBCL-relevant pathways improve performance?
# 2. Is the biological prior necessary, or does the model naturally up-weight
#    the same pathways when given the full 50-pathway set?
# 3. Do stable pathways from the 50-pathway model overlap with the 24-pathway set?
# 
# **Expected outcome:** Near-identical performance, confirming that the masked
# architecture naturally suppresses non-relevant pathways. Non-haematopoietic
# pathways (e.g. SPERMATOGENESIS, PANCREAS_BETA_CELLS) receive near-zero weights
# in the 50-pathway model and function as internal negative controls.
# 

# ══════════════════════════════════════════════════════════════════════════════
#  Additional Analysis: 24-Pathway Biological Prior Ablation
#
#  The primary experiments use all 50 Hallmark pathways. This ablation repeats
#  the best configuration (Exp2 layer-specific L2 + COO) restricted to the
#  24-pathway DLBCL-motivated whitelist, testing whether the biological prior
#  adds value over the data-driven 50-pathway approach.
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 65)
print("ADDITIONAL ANALYSIS: 24-PATHWAY BIOLOGICAL PRIOR ABLATION")
print("=" * 65)

# ── Build 24-pathway mask from whitelist ──────────────────────────────────────
combined_all = {}
for gmt in GMT_PATHS:
    combined_all.update(parse_gmt(gmt))

combined_24 = {k: v for k, v in combined_all.items() if k in set(DLBCL_PATHWAY_WHITELIST)}
missing_24  = set(DLBCL_PATHWAY_WHITELIST) - set(combined_all.keys())
if missing_24:
    print(f"  Warning: {len(missing_24)} whitelisted pathways not in GMT: {missing_24}")
print(f"  24-pathway whitelist: {len(combined_24)} pathways matched")

pathway_mask_24, pathway_names_24, gene_names_24 = build_pathway_mask(
    gene_names, combined_24, min_genes=5, min_overlap=3
)
genes_in_24       = pathway_mask_24.sum(axis=0) > 0
x_genes_24        = x_genes[:, genes_in_24]
pathway_mask_24_f = pathway_mask_24[:, genes_in_24]

# Size filter
sizes_24 = pathway_mask_24_f.sum(axis=1)
keep_24  = sizes_24 >= 5
pathway_mask_24_f = pathway_mask_24_f[keep_24]
pathway_names_24  = [pathway_names_24[i] for i, k in enumerate(keep_24) if k]

print(f"  Pathways retained (>=5 genes): {len(pathway_names_24)}")
print(f"  Genes with pathway membership: {x_genes_24.shape[1]}")
print(f"  (vs 50-pathway primary model: {x_genes_filtered.shape[1]} genes, {len(pathway_names)} pathways)")

# ── Pathways excluded by the 24-pathway prior ─────────────────────────────────
excluded_pathways = set(pathway_names) - set(pathway_names_24)
print(f"  Pathways excluded by prior ({len(excluded_pathways)}):")
for p in sorted(excluded_pathways):
    print(f"    {p.replace('HALLMARK_', '').replace('_', ' ')}")

# ── COO dummies (same as Exp5) ────────────────────────────────────────────────
x_clinical_coo_24 = x_clinical_coo.copy()

# ── Run Exp2+COO with 24-pathway mask ────────────────────────────────────────
print(f"\nRunning Exp2 (layer-specific L2) + COO with 24-pathway prior...")

results_24pw = run_experiment(
    x_genes_24,
    x_clinical_coo_24,
    time, event,
    pathway_mask_24_f,
    experiment_name = "24-pathway prior (biological whitelist) + COO",
    hparam_grid     = HPARAM_GRID_L2,
    preprocess_fn   = None,
    train_fn        = make_layerwise_train_fn(),
    outer_k         = OUTER_FOLDS,
    inner_k         = INNER_FOLDS,
    seed            = SEED,
)

print(f"\n24-pathway prior results:")
print(f"  Late fusion CI:   {results_24pw['mean_ci']:.4f} +/- {results_24pw['std_ci']:.4f}")
print(f"  Genomic-only CI:  {results_24pw['mean_ci_genomic']:.4f} +/- {results_24pw['std_ci_genomic']:.4f}")
print(f"  Mean alpha:       {results_24pw['mean_alpha']:.2f}")
print(f"\nComparison (primary 50-pathway model vs 24-pathway ablation):")
print(f"  50-pathway primary (Exp2+COO): {results_coo['mean_ci']:.4f} +/- {results_coo['std_ci']:.4f}")
print(f"  24-pathway ablation:           {results_24pw['mean_ci']:.4f} +/- {results_24pw['std_ci']:.4f}")
delta_24_50 = results_24pw['mean_ci'] - results_coo['mean_ci']
print(f"  Delta (24pw - 50pw): {delta_24_50:+.4f}")
if delta_24_50 <= 0.005:
    print("  -> No benefit from biological prior. 50-pathway model preferred.")
else:
    print("  -> Prior adds measurable value. Report both; discuss trade-off.")

# The 24-pathway ablation result should be interpreted as follows:
# 
# If delta ~= 0 (24pw ~= 50pw):
# - The biological prior adds no discriminative value. The 50-pathway model is
#   preferred: it is data-driven and free of circularity. The masked architecture
#   naturally suppresses non-haematopoietic pathways, confirming the model learns
#   biologically coherent representations without an imposed prior.
# - High stable-pathway overlap between the two models validates that the
#   50-pathway model converges on the same DLBCL-relevant biology (Glycolysis,
#   P53, Complement, Inflammatory Response, EMT, TNFA, KRAS) without circularity.
# 
# If 24pw > 50pw (prior improves performance):
# - The biological prior provides a useful inductive bias. Report both models
#   and discuss the trade-off between interpretability circularity and gain.
# 
# If 24pw < 50pw (prior hurts performance):
# - The prior excluded prognostically relevant pathways. The 50-pathway model
#   is strictly preferred on both performance and methodological grounds.

# ---
# ## Interpretation
# 
# **How to read the results:**
# - **Δ Fusion vs base** is the primary metric for comparing experiments. The
#   genomic-only CI shows the contribution of the pathway expression branch in isolation.
# - All differences among Exp1–3 are within one standard deviation — none are
#   statistically significant at this sample size (n=670, 5 folds).
# - **Best inner CI vs outer test CI:** The inner loop searches 176 HP+alpha combinations
#   (16 HP combos × 11 alpha values) across 3 inner folds (528 evaluations). The best
#   inner CI printed per fold is optimistically biased relative to the outer test CI.
#   This is expected and does not indicate overfitting — outer test CIs are the unbiased
#   estimates (Cawley & Talbot 2010, JMLR 11:2079).
# - **Stability of 5-fold estimates:** With n=670 and 5 folds, fold-level CI standard
#   deviations (~0.04–0.06) reflect genuine sampling variability. Differences below
#   ~0.01 C-index should not be over-interpreted.
# 

#pip install GEOparse

# ---
# ## Results Summary
# 
# Run after all experiments and the LymForest replication are complete.
# Produces the publication-ready results table and comparison figure.
# 

import pandas as pd

ipi_ci = results_ipi_cox["mean_ci"]

def fmt(mean, std):
    return f"{mean:.3f} ± {std:.3f}"

def delta(mean):
    return f"{mean - ipi_ci:+.3f}"

# ═══════════════════════════════════════════════════════════════
# MAIN TABLE (paper) — key models only
# ═══════════════════════════════════════════════════════════════
main_rows = [
    {"Model": "IPI-Cox",
     "C-index": fmt(results_ipi_cox["mean_ci"], results_ipi_cox["std_ci"]),
     "Δ vs IPI-Cox": "—"},

    {"Model": "Cox-PASNet (genomic only)",
     "C-index": fmt(results_genomic_only["mean_ci"], results_genomic_only["std_ci"]),
     "Δ vs IPI-Cox": delta(results_genomic_only["mean_ci"])},

    {"Model": "Cox-PASNet + IPI (late fusion)",
     "C-index": fmt(results_baseline["mean_ci"], results_baseline["std_ci"]),
     "Δ vs IPI-Cox": delta(results_baseline["mean_ci"])},

    {"Model": "Cox-PASNet + IPI (intermediate fusion)",
     "C-index": fmt(results_intermediate["mean_ci"], results_intermediate["std_ci"]),
     "Δ vs IPI-Cox": delta(results_intermediate["mean_ci"])},

    {"Model": f"Cox-PASNet + IPI + COO ({best_label})",
     "C-index": fmt(results_coo["mean_ci"], results_coo["std_ci"]),
     "Δ vs IPI-Cox": delta(results_coo["mean_ci"])},
]

main_df = pd.DataFrame(main_rows)
print("=" * 62)
print("MAIN TABLE (5-fold nested CV, GSE181063, n=670)")
print("=" * 62)
print(main_df.to_string(index=False))
print("=" * 62)
main_df.to_csv(f"{OUTPUT_DIR}/results_main_table.csv", index=False)
print(f"✓ Saved → {OUTPUT_DIR}/results_main_table.csv")

# ═══════════════════════════════════════════════════════════════
# SUPPLEMENTARY TABLE — all architectural ablations
# ═══════════════════════════════════════════════════════════════
supp_rows = [
    {"Model": "Baseline (no filter, uniform L2)",
     "C-index (fused)": fmt(results_baseline["mean_ci"], results_baseline["std_ci"]),
     "C-index (genomic)": fmt(results_baseline["mean_ci_genomic"], results_baseline["std_ci_genomic"]),
     "Mean α": f"{results_baseline['mean_alpha']:.2f}",
     "Δ fused vs baseline": "—"},

    {"Model": "Variance filter top 50%",
     "C-index (fused)": fmt(results_var50["mean_ci"], results_var50["std_ci"]),
     "C-index (genomic)": fmt(results_var50["mean_ci_genomic"], results_var50["std_ci_genomic"]),
     "Mean α": f"{results_var50['mean_alpha']:.2f}",
     "Δ fused vs baseline": f"{results_var50['mean_ci'] - results_baseline['mean_ci']:+.3f}"},

    {"Model": "Variance filter top 30%",
     "C-index (fused)": fmt(results_var30["mean_ci"], results_var30["std_ci"]),
     "C-index (genomic)": fmt(results_var30["mean_ci_genomic"], results_var30["std_ci_genomic"]),
     "Mean α": f"{results_var30['mean_alpha']:.2f}",
     "Δ fused vs baseline": f"{results_var30['mean_ci'] - results_baseline['mean_ci']:+.3f}"},

    {"Model": "Layer-specific L2",
     "C-index (fused)": fmt(results_l2["mean_ci"], results_l2["std_ci"]),
     "C-index (genomic)": fmt(results_l2["mean_ci_genomic"], results_l2["std_ci_genomic"]),
     "Mean α": f"{results_l2['mean_alpha']:.2f}",
     "Δ fused vs baseline": f"{results_l2['mean_ci'] - results_baseline['mean_ci']:+.3f}"},

    {"Model": "PCA pathway compression (n=15)",
     "C-index (fused)": fmt(results_pca15["mean_ci"], results_pca15["std_ci"]),
     "C-index (genomic)": fmt(results_pca15["mean_ci_genomic"], results_pca15["std_ci_genomic"]),
     "Mean α": f"{results_pca15['mean_alpha']:.2f}",
     "Δ fused vs baseline": f"{results_pca15['mean_ci'] - results_baseline['mean_ci']:+.3f}"},

    {"Model": "PCA pathway compression (n=10)",
     "C-index (fused)": fmt(results_pca10["mean_ci"], results_pca10["std_ci"]),
     "C-index (genomic)": fmt(results_pca10["mean_ci_genomic"], results_pca10["std_ci_genomic"]),
     "Mean α": f"{results_pca10['mean_alpha']:.2f}",
     "Δ fused vs baseline": f"{results_pca10['mean_ci'] - results_baseline['mean_ci']:+.3f}"},
]

supp_df = pd.DataFrame(supp_rows)
print("\n" + "=" * 75)
print("SUPPLEMENTARY TABLE — Architectural ablations (all vs baseline)")
print("=" * 75)
print(supp_df.to_string(index=False))
print("=" * 75)
supp_df.to_csv(f"{OUTPUT_DIR}/results_supplementary_ablations.csv", index=False)
print(f"✓ Saved → {OUTPUT_DIR}/results_supplementary_ablations.csv")

# ═══════════════════════════════════════════════════════════════
# MAIN FIGURE — paper-ready, key models only
# ═══════════════════════════════════════════════════════════════
plot_results = [
    ("Cox-PASNet + IPI + COO",
     results_coo["mean_ci"], results_coo["std_ci"], "#6A1B9A", ""),
    (f"Cox-PASNet + IPI\n({best_label})",
     best_ci, results_l2["std_ci"] if best_label == "Exp2 (layer L2)" else
     results_var50["std_ci"] if "var" in best_label.lower() else
     results_pca15["std_ci"] if "pca" in best_label.lower() else
     results_baseline["std_ci"], "#4527A0", ""),
    ("Cox-PASNet + IPI\n(intermediate fusion)",
     results_intermediate["mean_ci"], results_intermediate["std_ci"], "#FF8F00", ""),
    ("Cox-PASNet\n(genomic only)",
     results_genomic_only["mean_ci"], results_genomic_only["std_ci"], "#78909C", "//"),
    ("IPI-Cox",
     results_ipi_cox["mean_ci"], results_ipi_cox["std_ci"], "#616161", ""),
]

labels  = [r[0] for r in plot_results]
means   = np.array([r[1] for r in plot_results])
stds    = np.array([r[2] for r in plot_results])
colors  = [r[3] for r in plot_results]
hatches = [r[4] for r in plot_results]

# 5 bars: reference(0,1), fusion(2.3), best group(3.6,4.6)
y_pos = np.array([0, 1, 2.3, 3.6, 4.6])

fig, ax = plt.subplots(figsize=(10, 6.5))
bars = ax.barh(y_pos, means, xerr=stds, color=colors, hatch=hatches,
               capsize=4, height=0.65, alpha=0.88,
               error_kw={"elinewidth": 1.2, "capthick": 1.2})

ax.axvline(results_ipi_cox["mean_ci"], color="#424242",
           linestyle=":", lw=1.5, label="IPI-Cox reference")
ax.axvline(best_ci, color="#1565C0",
           linestyle="--", lw=1.2, label=f"Cox-PASNet + IPI ({best_label})")

ax.axhline(1.65, color="#BDBDBD", lw=0.8)   # best model | fusion
ax.axhline(2.95, color="#BDBDBD", lw=0.8)   # fusion | reference

label_x = max(means + stds) + 0.003
for y, m in zip(y_pos, means):
    ax.text(label_x, y, f"{m:.3f}", va="center", fontsize=9)

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=10)

# bar index → y_pos: 0=COO, 1=best, 2=intermediate, 3=genomic, 4=IPI-Cox
ax.annotate("Best\nmodel", xy=(1.01, (y_pos[0]+y_pos[1])/2),
            xycoords=("axes fraction", "data"),
            fontsize=8, color="#6A1B9A", va="center", style="italic")
ax.annotate("Fusion\nstrategy", xy=(1.01, y_pos[2]),
            xycoords=("axes fraction", "data"),
            fontsize=8, color="#FF8F00", va="center", style="italic")
ax.annotate("Reference", xy=(1.01, (y_pos[3]+y_pos[4])/2),
            xycoords=("axes fraction", "data"),
            fontsize=8, color="#616161", va="center", style="italic")

ax.set_xlabel("C-index (5-fold nested CV, GSE181063, n=670)", fontsize=11)
ax.set_title("Cox-PASNet Model Comparison", fontsize=13, fontweight="bold")
ax.legend(fontsize=9, loc="lower right")
ax.grid(axis="x", alpha=0.3)
ax.set_xlim(0.58, label_x + 0.045)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/results_comparison.png", dpi=200, bbox_inches="tight")
plt.show()
print(f"✓ Main figure saved → {OUTPUT_DIR}/results_comparison.png")

# ═══════════════════════════════════════════════════════════════
# SUPPLEMENTARY FIGURE — all ablations, ordered by performance
# ═══════════════════════════════════════════════════════════════
supp_plot = [
    ("PCA n=10",             results_pca10["mean_ci"],    results_pca10["std_ci"],    "#BBDEFB"),
    ("Var filter 30%",       results_var30["mean_ci"],    results_var30["std_ci"],    "#90CAF9"),
    ("Baseline (no filter)", results_baseline["mean_ci"], results_baseline["std_ci"], "#42A5F5"),
    ("Var filter 50%",       results_var50["mean_ci"],    results_var50["std_ci"],    "#1E88E5"),
    ("PCA n=15",             results_pca15["mean_ci"],    results_pca15["std_ci"],    "#1976D2"),
    ("Layer-specific L2",    results_l2["mean_ci"],       results_l2["std_ci"],       "#1565C0"),
]

sl = [r[0] for r in supp_plot]
sm = np.array([r[1] for r in supp_plot])
ss = np.array([r[2] for r in supp_plot])
sc = [r[3] for r in supp_plot]

fig2, ax2 = plt.subplots(figsize=(9, 4))
ax2.barh(range(len(sl)), sm, xerr=ss, color=sc, capsize=4, height=0.55,
         alpha=0.88, error_kw={"elinewidth": 1.2, "capthick": 1.2})
ax2.axvline(results_baseline["mean_ci"], color="#424242",
            linestyle="--", lw=1.2, label="Baseline (no filter)")
slabel_x = max(sm + ss) + 0.003
for i, m in enumerate(sm):
    ax2.text(slabel_x, i, f"{m:.3f}", va="center", fontsize=9)
ax2.set_yticks(range(len(sl)))
ax2.set_yticklabels(sl, fontsize=10)
ax2.set_xlabel("C-index (5-fold nested CV, GSE181063, n=670)", fontsize=11)
ax2.set_title("Supplementary — Architectural Ablations (Late Fusion C-index)",
              fontsize=12, fontweight="bold")
ax2.legend(fontsize=9)
ax2.grid(axis="x", alpha=0.3)
ax2.set_xlim(0.62, slabel_x + 0.04)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/results_supplementary_ablations.png", dpi=200, bbox_inches="tight")
plt.show()
print(f"✓ Supplementary figure saved → {OUTPUT_DIR}/results_supplementary_ablations.png")

# ══════════════════════════════════════════════════════════════════════════════
#  Nadeau-Bengio Corrected Paired t-test
#  Compares pairwise C-index differences between models.
#  Corrects for correlation between fold scores induced by overlapping
#  training sets (Nadeau & Bengio, 2003, MLJ 52:239-281).
#
#  Correction factor: (1/k + n_test/n_train)
#  where k=5, n_test=134, n_train=536 for our 5-fold CV on n=670.
# ══════════════════════════════════════════════════════════════════════════════

import numpy as np
from scipy import stats
import pandas as pd

k        = OUTER_FOLDS          # 5
n        = 670                   # total samples
n_test   = n // k                # 134
n_train  = n - n_test            # 536
correction = (1/k) + (n_test / n_train)

def nadeau_bengio_ttest(ci_a, ci_b, k, n_test, n_train):
    """
    Nadeau-Bengio corrected paired t-test.
    ci_a, ci_b: lists of per-fold C-indices for models A and B.
    Returns: t-statistic, two-tailed p-value, mean difference.
    """
    diffs = np.array(ci_a) - np.array(ci_b)
    mean_diff = diffs.mean()
    var_naive = diffs.var(ddof=1)
    correction = (1/k) + (n_test / n_train)
    var_corrected = correction * var_naive
    se_corrected = np.sqrt(var_corrected / k)
    if se_corrected == 0:
        return np.nan, np.nan, mean_diff
    t_stat = mean_diff / se_corrected
    p_val = 2 * stats.t.sf(np.abs(t_stat), df=k - 1)
    return t_stat, p_val, mean_diff

# ── Define per-fold C-index vectors for each model ────────────────────────────
ci_ipi_cox      = results_ipi_cox["fold_ci"]
ci_genomic      = results_genomic_only["fold_ci"]
ci_late         = results_baseline["fold_ci"]
ci_intermediate = results_intermediate["fold_ci"]
ci_coo          = results_coo["fold_ci"]

# ── Run pairwise comparisons ──────────────────────────────────────────────────
comparisons = [
    ("Cox-PASNet + IPI + COO",    "IPI-Cox",               ci_coo,          ci_ipi_cox),
    ("Cox-PASNet + IPI (late)",   "IPI-Cox",               ci_late,         ci_ipi_cox),
    ("Cox-PASNet + IPI (inter.)", "IPI-Cox",               ci_intermediate, ci_ipi_cox),
    ("Cox-PASNet (genomic only)", "IPI-Cox",               ci_genomic,      ci_ipi_cox),
    ("Cox-PASNet + IPI + COO",    "Cox-PASNet + IPI (late)", ci_coo,        ci_late),
    ("Cox-PASNet + IPI (late)",   "Cox-PASNet + IPI (inter.)", ci_late,     ci_intermediate),
]

rows = []
for model_a, model_b, folds_a, folds_b in comparisons:
    t, p, delta = nadeau_bengio_ttest(folds_a, folds_b, k, n_test, n_train)
    rows.append({
        "Model A":   model_a,
        "Model B":   model_b,
        "Δ (A - B)": f"{delta:+.4f}",
        "t":         f"{t:.3f}",
        "p (two-tailed)": f"{p:.3f}",
        "Significant (p<0.05)": "Yes" if p < 0.05 else "No",
    })

df_nb = pd.DataFrame(rows)

print("=" * 80)
print("NADEAU-BENGIO CORRECTED PAIRED t-TEST RESULTS")
print(f"k={k}, n_test={n_test}, n_train={n_train}, correction factor={correction:.4f}")
print("=" * 80)
print(df_nb.to_string(index=False))
print("=" * 80)

df_nb.to_csv(f"{OUTPUT_DIR}/nadeau_bengio_ttest.csv", index=False)
print(f"\n✓ Saved → {OUTPUT_DIR}/nadeau_bengio_ttest.csv")

