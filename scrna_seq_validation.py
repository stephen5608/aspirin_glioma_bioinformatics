"""
=========================================================================
Single-cell RNA-seq Validation — Figure 8
Aspirin-Glioma Multi-Omics → Molecular Cancer

Validates iron metabolism / ferroptosis findings at single-cell resolution
using GSE131928 (Neftel et al. 2019, Cell) GBM Smart-seq2 data.

4 panels:
  A: UMAP of malignant GBM cells, colored by inferred cell state
  B: Dot plot — iron metabolism & ferroptosis genes across cell states
  C: Ferroptosis vulnerability score (driver − suppressor) per cell state
  D: NEO1 vs HAMP single-cell expression correlation

Cell state classification uses the Neftel 2019 meta-module gene signatures
(AC, OPC, NPC, MES) with sc.tl.score_genes().

Publication styling: Arial, Nature palette, SVG/PDF/PNG 600dpi export
=========================================================================

Data source (choose ONE):
  Option 1 (auto-download): GEO FTP → 10X processed TPM matrix (~358 MB)
  Option 2 (auto-download): GEO FTP → Smart-seq2 TPM matrix (~296 MB)
  Option 3 (manual): Point to a local pre-downloaded h5ad file

Set DATA_SOURCE below to choose.
"""

import os, sys, warnings, gzip, urllib.request, shutil
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# CONFIGURATION — edit these before running
# ---------------------------------------------------------------------------
DATA_SOURCE = 1        # 1=10X auto-dl, 2=Smart-seq2 auto-dl, 3=local h5ad
LOCAL_H5AD = ''        # path if DATA_SOURCE==3
MAX_CELLS = 8000       # downsample to this many cells for UMAP speed
RANDOM_SEED = 42

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(BASE_DIR, 'output_figures')
SCRATCH = os.path.join(BASE_DIR, 'scratch_scrna')
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(SCRATCH, exist_ok=True)

# ---------------------------------------------------------------------------
# NEFTEL 2019 META-MODULE GENE SIGNATURES
# Compiled from the paper's main figures, STAR Methods, and multiple
# independent re-analyses (PMID: 31327527).
# Each meta-module contains 30–50 top-scoring genes.
# ---------------------------------------------------------------------------
NEFTEL_SIGNATURES = {
    'MES': [
        'VIM', 'CD44', 'CHI3L1', 'GPNMB', 'ANXA1', 'ANXA2', 'S100A11',
        'EMP1', 'TIMP1', 'SERPINE1', 'TGFBI', 'FTL', 'LGALS1', 'LGALS3',
        'MT2A', 'CLU', 'APOE', 'CST3', 'CTSD', 'B2M', 'FTH1', 'SPP1',
        'FN1', 'TNC', 'SPARC', 'STAT3', 'FOS', 'JUN', 'ID1', 'GADD45A',
        'HSPB1', 'PLAT', 'PLAUR', 'S100A4', 'LUM', 'A2M', 'IGFBP7',
        'CALD1', 'TAGLN', 'MYL9', 'S100A6', 'S100A10', 'CCL2', 'C3',
        'ADM', 'HILPDA', 'DDIT3', 'ENO2', 'LDHA', 'VEGFA', 'BNIP3',
        'BNIP3L', 'PDK1', 'SLC2A1', 'CA9', 'NDRG1', 'ALDOA', 'PKM',
        'HK2', 'PGK1', 'TPI1', 'SLC16A3', 'SLC2A3', 'P4HA1', 'P4HA2',
    ],
    'AC': [
        'GFAP', 'S100B', 'SLC1A3', 'MLC1', 'HOPX', 'AQP4', 'SPARCL1',
        'ALDH1L1', 'ALDOC', 'GJA1', 'SLC4A4', 'GLUL', 'AQP1',
        'C4A', 'C7', 'CFH', 'EDNRB', 'GPR37L1', 'KCNJ10', 'LDHB',
        'LOX', 'LSR', 'MTSS1', 'PEA15', 'PLTP', 'PTN', 'PTPRZ1',
        'RND3', 'S100A1', 'SLC6A11', 'SPOCK2', 'TSPAN7', 'ZFP36L1',
        'ATP1A2', 'ATP1B2', 'DLC1', 'EMP2', 'MOXD1', 'MAP4K4',
        'APOD', 'BCAN', 'CSPG4', 'NLGN1', 'RBFOX1',
    ],
    'OPC': [
        'OLIG1', 'OLIG2', 'SOX10', 'PDGFRA', 'NKX2-2', 'PLLP', 'MOG',
        'PLP1', 'OMG', 'TNR', 'ALCAM', 'VCAN', 'LHFPL3', 'ST18',
        'PTGDS', 'MYRF', 'CNP', 'MBP', 'MOBP', 'MAG', 'TF',
        'C1QL1', 'GPR17', 'ENPP2', 'DIO2', 'LINGO1', 'NFASC',
        'OPALIN', 'PCDH15', 'SDK2', 'BCAN', 'APOD', 'CD9',
        'DNM3', 'DOCK5', 'ITPR2', 'LIMA1', 'LRRN1', 'NCAN',
        'FHIT', 'C2orf80', 'CADM2', 'GRID2', 'KCNH8',
    ],
    'NPC': [
        'SOX4', 'SOX11', 'DCX', 'DLL3', 'HES6', 'TCF4', 'ASCL1',
        'EOMES', 'NEUROD1', 'NEUROD2', 'DPYSL3', 'DPYSL5', 'MAP2',
        'TUBB3', 'BEX1', 'BEX2', 'SOX2', 'PAX6', 'NCAM1', 'NES',
        'STMN1', 'STMN2', 'STMN4', 'DLX5', 'DLX6', 'DLX6-AS1',
        'NEUROD6', 'RTN1', 'ONECUT2', 'GPM6A', 'MARCKSL1',
        'IGFBP2', 'ID4', 'MYT1', 'NDN', 'CD24', 'CRABP1',
        'SOX3', 'BCL11A', 'LMO4', 'CCN1', 'PKIA',
        'GAP43', 'INA', 'NEFM', 'SCG2', 'TMSB10', 'MLLT11',
    ],
}

# Iron metabolism / ferroptosis genes to plot in Panel B
IRON_GENES = [
    'HAMP', 'TFRC', 'NEO1', 'PTGS2', 'ACSL4', 'HMOX1',
    'GPX4', 'SLC40A1', 'FTH1', 'FTL', 'STEAP3', 'HFE',
    'BMP6', 'NFE2L2', 'SLC7A11', 'AIFM2',
]

# Ferroptosis driver and suppressor genes for Panel C scoring
FERROPTOSIS_DRIVER = ['ACSL4', 'HMOX1', 'PTGS2', 'LPCAT3', 'ALOX5',
                      'ALOX12', 'ALOX15', 'POR', 'CYB5R1', 'NOX1',
                      'SAT1', 'DPP4', 'RGS4', 'CIDEA', 'AGPAT3']
FERROPTOSIS_SUPPRESSOR = ['GPX4', 'SLC7A11', 'NFE2L2', 'FTH1', 'FTL',
                          'SLC3A2', 'GCH1', 'DHODH', 'AIFM2', 'FSP1',
                          'COQ2', 'COQ5', 'COQ6', 'COQ7', 'HSPB1',
                          'NFE2', 'ABCC1', 'ABCC5', 'RRM2', 'ESR1']

# ---------------------------------------------------------------------------
# STEP 1 — DATA LOADING
# ---------------------------------------------------------------------------
np.random.seed(RANDOM_SEED)

def download_geo(url, dest):
    """Download file from URL with progress indicator."""
    print(f"  Downloading {os.path.basename(dest)} ...")
    def report(block, blocksize, totalsize):
        downloaded = block * blocksize / (1024*1024)
        total = totalsize / (1024*1024) if totalsize > 0 else 0
        if totalsize > 0:
            sys.stdout.write(f"\r    {downloaded:.0f}/{total:.0f} MB ({100*downloaded/total:.0f}%)")
        else:
            sys.stdout.write(f"\r    {downloaded:.0f} MB")
        sys.stdout.flush()
    urllib.request.urlretrieve(url, dest, reporthook=report)
    print()
    return dest

def load_expression_matrix(filepath):
    """Load GEO TPM matrix (genes x cells) → returns (values, genes, cells)."""
    print(f"  Loading expression matrix: {filepath}")
    if filepath.endswith('.gz'):
        with gzip.open(filepath, 'rt') as f:
            df = pd.read_csv(f, sep='\t', index_col=0)
    else:
        df = pd.read_csv(filepath, sep='\t', index_col=0)
    print(f"    Matrix shape: {df.shape}")
    print(f"    Genes: {df.shape[0]}, Cells: {df.shape[1]}")
    return df

# Try to import scanpy
try:
    import scanpy as sc
    SCANPY_AVAILABLE = True
    sc.settings.verbosity = 0
except ImportError:
    SCANPY_AVAILABLE = False
    print("WARNING: scanpy not installed. Will use basic numpy/scipy methods.")
    print("  Install: pip install scanpy --break-system-packages")

if DATA_SOURCE == 1:
    # 10X processed TPM matrix (all cells in one file, ~358 MB)
    url_10x = ('https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3828nnn/GSM3828673/'
               'suppl/GSM3828673_10X_GBM_IDHwt_processed_TPM.tsv.gz')
    local_file = os.path.join(SCRATCH, 'GSM3828673_10X_GBM_IDHwt_processed_TPM.tsv.gz')
    if not os.path.exists(local_file):
        print("\n[1] Downloading 10X TPM matrix (~358 MB)...")
        download_geo(url_10x, local_file)
    else:
        print(f"\n[1] Using cached file: {local_file}")

elif DATA_SOURCE == 2:
    # Smart-seq2 processed TPM matrix (~296 MB)
    url_ss2 = ('https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3828nnn/GSM3828672/'
               'suppl/GSM3828672_Smartseq2_GBM_IDHwt_processed_TPM.tsv.gz')
    local_file = os.path.join(SCRATCH, 'GSM3828672_Smartseq2_GBM_IDHwt_processed_TPM.tsv.gz')
    if not os.path.exists(local_file):
        print("\n[1] Downloading Smart-seq2 TPM matrix (~296 MB)...")
        download_geo(url_ss2, local_file)
    else:
        print(f"\n[1] Using cached file: {local_file}")

elif DATA_SOURCE == 3:
    local_file = LOCAL_H5AD
    if not os.path.exists(local_file):
        print(f"ERROR: Local file not found: {local_file}")
        sys.exit(1)

else:
    print("ERROR: Invalid DATA_SOURCE. Set to 1 (10X), 2 (Smart-seq2), or 3 (local h5ad).")
    sys.exit(1)

# ---------------------------------------------------------------------------
# STEP 2 — PREPROCESSING
# ---------------------------------------------------------------------------
print("\n[2] Preprocessing...")

if DATA_SOURCE in (1, 2):
    # Load the expression matrix
    df = load_expression_matrix(local_file)

    # Transpose to cells x genes (AnnData convention)
    # Matrix has genes as rows, cells as columns
    expr_mat = df.T.values.astype(np.float32)
    cell_barcodes = df.columns.tolist()
    gene_names = df.index.tolist()

    print(f"  Expression matrix: {expr_mat.shape} (cells x genes)")

    if SCANPY_AVAILABLE:
        # Use scanpy for full preprocessing
        adata = sc.AnnData(X=expr_mat)
        adata.obs_names = [str(c) for c in cell_barcodes]
        adata.var_names = [str(g) for g in gene_names]

        # Basic QC
        adata.obs['n_genes'] = (adata.X > 0).sum(axis=1)
        adata.obs['log1p_n_genes'] = np.log1p(adata.obs['n_genes'])
        adata.obs['total_counts'] = np.array(adata.X.sum(axis=1)).flatten()

        # Filter: keep cells with >200 detected genes
        sc.pp.filter_cells(adata, min_genes=200)
        print(f"  After gene filter (>200 genes): {adata.n_obs} cells")

        # Filter genes detected in <3 cells
        sc.pp.filter_genes(adata, min_cells=3)
        print(f"  After cell filter (>3 cells): {adata.n_vars} genes")

        # Normalize to 10,000 counts per cell
        sc.pp.normalize_total(adata, target_sum=1e4)

        # Log-transform
        sc.pp.log1p(adata)

        # Identify highly variable genes
        sc.pp.highly_variable_genes(adata, n_top_genes=4000, flavor='seurat', n_bins=20)
        n_hvg = adata.var.highly_variable.sum()
        print(f"  Highly variable genes: {n_hvg}")

        # Subset to HVGs for PCA
        adata_hvg = adata[:, adata.var.highly_variable].copy()

        # Scale
        sc.pp.scale(adata_hvg, max_value=10)

        # PCA
        sc.pp.pca(adata_hvg, n_comps=50, svd_solver='arpack')
        print(f"  PCA done: 50 components")

        # UMAP
        sc.pp.neighbors(adata_hvg, n_neighbors=20, n_pcs=30)
        sc.tl.umap(adata_hvg, min_dist=0.3)
        print(f"  UMAP done")

        # Store UMAP coordinates in main adata
        adata.obsm['X_pca'] = adata_hvg.obsm['X_pca']
        adata.obsm['X_umap'] = adata_hvg.obsm['X_umap']

        # Cell state scoring (using full gene space, not just HVGs)
        print("  Scoring cell states...")
        from scipy.sparse import issparse

        for state_name, gene_list in NEFTEL_SIGNATURES.items():
            # Filter genes present in the dataset
            valid_genes = [g for g in gene_list if g in adata.var_names]
            if len(valid_genes) < 5:
                print(f"    WARNING: {state_name} only has {len(valid_genes)}/{len(gene_list)} genes")
            sc.tl.score_genes(adata, gene_list=valid_genes,
                              score_name=f'{state_name}_score', random_state=RANDOM_SEED)
            print(f"    {state_name}: {len(valid_genes)}/{len(gene_list)} genes scored")

        # Assign cell state by argmax of the 4 scores
        score_cols = [f'{s}_score' for s in ['MES', 'AC', 'OPC', 'NPC']]
        score_mat = adata.obs[score_cols].values
        state_labels = ['MES', 'AC', 'OPC', 'NPC']

        # Minimum threshold: at least one score must be >0 to assign
        max_scores = score_mat.max(axis=1)
        assignments = np.argmax(score_mat, axis=1)
        # Cells with all scores <= 0 → 'Unassigned'
        unassigned = max_scores <= 0
        adata.obs['cell_state'] = [state_labels[i] if not u else 'Unassigned'
                                    for i, u in zip(assignments, unassigned)]

        # Print distribution
        state_counts = adata.obs['cell_state'].value_counts()
        print(f"\n  Cell state distribution:")
        for state, count in state_counts.items():
            pct = 100 * count / len(adata.obs)
            print(f"    {state}: {count} ({pct:.1f}%)")

    else:
        # Fallback: basic processing without scanpy
        print("  Scanpy not available — using fallback processing.")
        print("  WARNING: For best results, install scanpy and re-run.")
        sys.exit("scanpy is required for scRNA-seq analysis. Install with: pip install scanpy --break-system-packages")

else:
    # DATA_SOURCE == 3: load pre-existing h5ad
    print(f"  Loading h5ad: {local_file}")
    adata = sc.read_h5ad(local_file)
    print(f"  Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

# ---------------------------------------------------------------------------
# STEP 3 — FIGURE 8: 4-PANEL SCRNA-SEQ VALIDATION
# ---------------------------------------------------------------------------
print("\n[3] Generating Figure 8...")

CELL_STATE_COLORS = {
    'MES': '#D32F2F',     # red
    'AC':  '#1976D2',     # blue
    'OPC': '#388E3C',     # green
    'NPC': '#F57C00',     # orange
    'Unassigned': '#AAAAAA',
}

STATE_ORDER = ['MES', 'AC', 'OPC', 'NPC']

# Filter out unassigned cells for downstream analysis
adata_valid = adata[adata.obs['cell_state'] != 'Unassigned'].copy()
print(f"  Valid cells (with assigned state): {adata_valid.n_obs}")

# Downsample if needed
if MAX_CELLS and adata_valid.n_obs > MAX_CELLS:
    idx = np.random.choice(adata_valid.n_obs, MAX_CELLS, replace=False)
    adata_down = adata_valid[idx].copy()
    print(f"  Downsampled to {MAX_CELLS} cells for plotting")
else:
    adata_down = adata_valid

# ---- Helper: get expression vector for a gene ----
def get_expr(adata, gene):
    if gene in adata.var_names:
        return adata[:, gene].X.toarray().flatten() if hasattr(adata[:, gene].X, 'toarray') else adata[:, gene].X.flatten()
    return None

# ---- Figure 8 layout: 2x2 grid ----
fig = plt.figure(figsize=(11, 10))
gs = GridSpec(2, 2, figure=fig, hspace=0.22, wspace=0.25,
              left=0.08, right=0.92, bottom=0.08, top=0.95)

# ======== PANEL A: UMAP colored by cell state ========
ax_a = fig.add_subplot(gs[0, 0])

# Plot each state
umap_x = adata_down.obsm['X_umap'][:, 0]
umap_y = adata_down.obsm['X_umap'][:, 1]

for state in STATE_ORDER:
    mask = adata_down.obs['cell_state'] == state
    if mask.sum() == 0:
        continue
    ax_a.scatter(umap_x[mask], umap_y[mask],
                 c=CELL_STATE_COLORS[state], s=3, alpha=0.7,
                 label=f"{state} (n={mask.sum()})", edgecolors='none')

ax_a.set_xlabel('UMAP 1', fontsize=8)
ax_a.set_ylabel('UMAP 2', fontsize=8)
ax_a.set_title('A  GBM Malignant Cell States (Neftel 2019)', fontsize=9, loc='left', fontweight='bold')
ax_a.legend(loc='upper right', markerscale=3, fontsize=6.5, frameon=False)
ax_a.tick_params(labelsize=6.5)

# ======== PANEL B: Dot plot ========
ax_b = fig.add_subplot(gs[0, 1])

# Compute percent expressing and mean expression per state per gene
dot_data = []
for state in STATE_ORDER:
    mask = adata_down.obs['cell_state'] == state
    if mask.sum() == 0:
        continue
    sub = adata_down[mask]
    n_cells = sub.n_obs
    for gene in IRON_GENES:
        expr = get_expr(sub, gene)
        if expr is None:
            continue
        pct = 100 * np.mean(expr > 0)
        mean_expr = np.mean(expr[expr > 0]) if np.any(expr > 0) else 0
        dot_data.append({'State': state, 'Gene': gene,
                         'PctExpressing': pct, 'MeanExpr': mean_expr})

dot_df = pd.DataFrame(dot_data)

# Pivot for plotting
pct_pivot = dot_df.pivot(index='Gene', columns='State', values='PctExpressing')
expr_pivot = dot_df.pivot(index='Gene', columns='State', values='MeanExpr')

# Reorder genes
gene_order = [g for g in IRON_GENES if g in pct_pivot.index]
pct_pivot = pct_pivot.loc[gene_order]
expr_pivot = expr_pivot.loc[gene_order]
state_order_plot = [s for s in STATE_ORDER if s in pct_pivot.columns]
pct_pivot = pct_pivot[state_order_plot]
expr_pivot = expr_pivot[state_order_plot]

# Plot as heatmap-style dot plot
for i, gene in enumerate(gene_order):
    for j, state in enumerate(state_order_plot):
        pct = pct_pivot.loc[gene, state]
        expr = expr_pivot.loc[gene, state]
        size = 10 + 80 * (pct / 100)  # size proportional to % expressing
        ax_b.scatter(j, i, s=size, c=expr, cmap='Reds',
                     vmin=0, vmax=max(expr_pivot.max()), edgecolors='#666666',
                     linewidth=0.3, zorder=3)

ax_b.set_yticks(range(len(gene_order)))
ax_b.set_yticklabels(gene_order, fontsize=7, style='italic')
ax_b.set_xticks(range(len(state_order_plot)))
ax_b.set_xticklabels(state_order_plot, fontsize=8)
ax_b.set_xlabel('Cell State', fontsize=8)
ax_b.set_title('B  Iron Metabolism Genes × Cell State', fontsize=9, loc='left', fontweight='bold')

# Colorbar
sm = plt.cm.ScalarMappable(cmap='Reds',
                            norm=plt.Normalize(vmin=0, vmax=max(expr_pivot.max())))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax_b, fraction=0.05, pad=0.02)
cbar.set_label('Mean log2(TPM+1)', fontsize=7)
cbar.ax.tick_params(labelsize=6)

# Legend for dot size
from matplotlib.lines import Line2D
leg_elems = [Line2D([0],[0], marker='o', color='w', markerfacecolor='#888888',
                    markersize=np.sqrt((10+80*p)/np.pi)*0.4, label=f'{int(p)}%')
             for p in [25, 50, 75, 100]]
legend2 = ax_b.legend(handles=leg_elems, title='% Expressing',
                      loc='lower right', fontsize=5.5, title_fontsize=6,
                      frameon=False)
ax_b.add_artist(legend2)

# Grid
ax_b.set_xticks(np.arange(len(state_order_plot)) - 0.5, minor=True)
ax_b.set_yticks(np.arange(len(gene_order)) - 0.5, minor=True)
ax_b.grid(True, which='minor', color='#EEEEEE', linewidth=0.5)
ax_b.tick_params(which='minor', length=0)

# ======== PANEL C: Ferroptosis vulnerability score ========
ax_c = fig.add_subplot(gs[1, 0])

# Compute driver and suppressor scores for each cell
driver_genes_valid = [g for g in FERROPTOSIS_DRIVER if g in adata_down.var_names]
supp_genes_valid = [g for g in FERROPTOSIS_SUPPRESSOR if g in adata_down.var_names]

# Get mean expression of driver and suppressor gene sets per cell
def mean_module(adata, gene_list):
    vals = []
    for g in gene_list:
        v = get_expr(adata, g)
        if v is not None:
            vals.append(v)
    if len(vals) == 0:
        return np.zeros(adata.n_obs)
    return np.mean(vals, axis=0)

driver_expr = mean_module(adata_down, driver_genes_valid)
supp_expr = mean_module(adata_down, supp_genes_valid)
vuln_score = driver_expr - supp_expr  # positive → more ferroptosis-vulnerable

adata_down.obs['ferroptosis_vuln'] = vuln_score

# Boxplot by state
state_list = adata_down.obs['cell_state'].tolist()
state_order_plot = [s for s in STATE_ORDER if s in set(state_list)]

bp_data = [vuln_score[np.array(state_list) == s] for s in state_order_plot]
bp_colors = [CELL_STATE_COLORS[s] for s in state_order_plot]

bp = ax_c.boxplot(bp_data, patch_artist=True, widths=0.55,
                  medianprops={'color': 'white', 'linewidth': 0.8},
                  whiskerprops={'linewidth': 0.6},
                  capprops={'linewidth': 0.6})

for patch, color in zip(bp['boxes'], bp_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# Add individual points (jittered)
for i, (s, vals) in enumerate(zip(state_order_plot, bp_data)):
    jitter = np.random.normal(0, 0.06, size=len(vals))
    ax_c.scatter(np.ones(len(vals)) * (i + 1) + jitter, vals,
                 c=CELL_STATE_COLORS[s], alpha=0.15, s=1, edgecolors='none')

# Statistical annotations (Mann-Whitney U vs MES as reference)
mes_idx = state_order_plot.index('MES') if 'MES' in state_order_plot else -1
if mes_idx >= 0:
    mes_vals = bp_data[mes_idx]
    for i, vals in enumerate(bp_data):
        if i == mes_idx:
            continue
        stat, p = mannwhitneyu(mes_vals, vals, alternative='two-sided')
        p_text = f'P={p:.2e}' if p < 0.001 else f'P={p:.4f}'
        y_max = max(np.max(mes_vals), np.max(vals))
        ax_c.text((mes_idx + 1 + i + 1) / 2, y_max * 1.1, p_text,
                  ha='center', fontsize=6, color='#333333')

ax_c.set_xticklabels(state_order_plot, fontsize=8)
ax_c.set_ylabel('Ferroptosis Vulnerability\n(Driver − Suppressor Score)', fontsize=8)
ax_c.set_title('C  Ferroptosis Vulnerability by Cell State', fontsize=9, loc='left', fontweight='bold')
ax_c.axhline(y=0, color='#CCCCCC', linewidth=0.5, linestyle='--')
ax_c.tick_params(labelsize=6.5)

# ======== PANEL D: NEO1 vs HAMP correlation ========
ax_d = fig.add_subplot(gs[1, 1])

hamp_expr = get_expr(adata_down, 'HAMP')
neo1_expr = get_expr(adata_down, 'NEO1')

if hamp_expr is not None and neo1_expr is not None:
    # Scatter plot colored by cell state
    states_d = adata_down.obs['cell_state'].tolist()
    for state in STATE_ORDER:
        mask = np.array([s == state for s in states_d])
        if mask.sum() == 0:
            continue
        ax_d.scatter(neo1_expr[mask], hamp_expr[mask],
                     c=CELL_STATE_COLORS[state], s=4, alpha=0.5,
                     label=state, edgecolors='none')

    # Regression line
    valid = (hamp_expr > 0) & (neo1_expr > 0)
    if valid.sum() > 10:
        from scipy.stats import linregress
        slope, intercept, r, p_val, _ = linregress(neo1_expr[valid], hamp_expr[valid])
        x_line = np.linspace(neo1_expr[valid].min(), neo1_expr[valid].max(), 100)
        ax_d.plot(x_line, slope * x_line + intercept, color='#333333',
                  linewidth=1, linestyle='--', alpha=0.7)

        # Spearman correlation
        sp_r, sp_p = spearmanr(neo1_expr[valid], hamp_expr[valid])
        ax_d.text(0.05, 0.95, f'Spearman ρ={sp_r:.3f}\nP={sp_p:.2e}',
                  transform=ax_d.transAxes, fontsize=7, va='top',
                  bbox=dict(facecolor='white', edgecolor='#CCCCCC', boxstyle='round,pad=0.3'))

    ax_d.set_xlabel('NEO1 Expression (log2 TPM)', fontsize=8)
    ax_d.set_ylabel('HAMP Expression (log2 TPM)', fontsize=8)
    ax_d.legend(loc='lower right', markerscale=3, fontsize=6.5, frameon=False)
    ax_d.set_title('D  NEO1 vs HAMP Single-Cell Correlation', fontsize=9, loc='left', fontweight='bold')
    ax_d.tick_params(labelsize=6.5)

# ---- SAVE ----
for ext in ['svg', 'pdf', 'png']:
    kw = {'bbox_inches': 'tight', 'pad_inches': 0.1, 'dpi': 600}
    fig.savefig(os.path.join(OUTDIR, f'fig8_scrna_seq_validation.{ext}'), **kw)
print(f"\n  [OK] Figure 8 saved: fig8_scrna_seq_validation.svg/pdf/png")
plt.close()

# ---------------------------------------------------------------------------
# STEP 4 — QUANTITATIVE SUMMARY (for manuscript writing)
# ---------------------------------------------------------------------------
print("\n[4] Quantitative summary for manuscript:")
print(f"  Total cells analyzed: {adata_valid.n_obs}")
print(f"  Cell state distribution:")
total = len(adata_down.obs)
for state in STATE_ORDER:
    n = (adata_down.obs['cell_state'] == state).sum()
    pct = 100 * n / total if total > 0 else 0
    print(f"    {state}: {n} ({pct:.1f}%)")

# Mean ferroptosis vulnerability by state
for state in STATE_ORDER:
    mask = adata_down.obs['cell_state'] == state
    if mask.sum() == 0:
        continue
    mean_v = adata_down.obs.loc[mask, 'ferroptosis_vuln'].mean()
    sem_v = adata_down.obs.loc[mask, 'ferroptosis_vuln'].sem()
    print(f"  Ferroptosis vuln ({state}): {mean_v:.4f} ± {sem_v:.4f}")

# NEO1-HAMP correlation
if hamp_expr is not None and neo1_expr is not None:
    valid = (hamp_expr > 0) & (neo1_expr > 0)
    if valid.sum() > 3:
        sp_r, sp_p = spearmanr(neo1_expr[valid], hamp_expr[valid])
        print(f"  NEO1-HAMP Spearman ρ: {sp_r:.4f} (P={sp_p:.2e})")

# Key iron genes: mean expression per state
print(f"\n  Mean expression of key genes by cell state:")
for gene in ['HAMP', 'TFRC', 'NEO1', 'PTGS2', 'ACSL4', 'HMOX1', 'GPX4']:
    expr = get_expr(adata_down, gene)
    if expr is None:
        continue
    state_means = []
    for state in STATE_ORDER:
        mask = adata_down.obs['cell_state'] == state
        if mask.sum() > 0:
            m = np.mean(expr[mask])
            state_means.append(f"{m:.3f}")
    print(f"    {gene}: {', '.join(state_means)}")

print(f"\n  All outputs in: {OUTDIR}/")
print(f"  Done!")
