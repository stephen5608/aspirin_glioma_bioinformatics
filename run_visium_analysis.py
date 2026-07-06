import h5py, numpy as np, pandas as pd, tarfile, os, json, warnings, io, sys
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import matplotlib.pyplot as plt, matplotlib.colors as mcolors, seaborn as sns
from scipy.sparse import csc_matrix
from scipy.stats import spearmanr

OUTDIR = "output_spatial/results"
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({"font.family":"Arial","font.size":8,"figure.dpi":300,"savefig.dpi":600,"axes.linewidth":0.8})

# ===== LOAD DATA =====
print("Loading expression data...")
f = h5py.File("output_spatial/raw_data/visium_gbm.h5", "r")
mtx = f["matrix"]
gnames = [g.decode() for g in mtx["features"]["name"][:]]
data = mtx["data"][:]
indices = mtx["indices"][:]
indptr = mtx["indptr"][:]
barcodes = [b.decode() for b in mtx["barcodes"][:]]
shape = mtx["shape"][:]
n_genes, n_spots = shape[0], shape[1]
print(f"Matrix: {n_genes} genes x {n_spots} spots")

# Build CSC matrix
mat = csc_matrix((data, indices, indptr), shape=shape)

# ===== LOAD SPATIAL COORDINATES =====
print("Loading spatial coordinates...")
tar = tarfile.open("output_spatial/raw_data/spatial.tar.gz", "r:gz")
# Find tissue positions file
for m in tar.getmembers():
    if "tissue_positions" in m.name:
        pos_file = m.name
        break
pos_df = pd.read_csv(tar.extractfile(pos_file), header=None, names=["barcode","in_tissue","row","col","pxl_row_in_fullres","pxl_col_in_fullres","pxl_row_in_hires","pxl_col_in_hires"])
tar.close()
pos_df = pos_df[pos_df["in_tissue"] == 1].copy()
print(f"Tissue spots: {len(pos_df)}")

# Match barcodes
spot_expr = {}
barcode_to_idx = {b:i for i,b in enumerate(barcodes)}
mask = [b in barcode_to_idx for b in pos_df["barcode"]]
pos_df = pos_df[mask].copy()
print(f"Matched spots: {len(pos_df)}")

targets = {"NEO1":25955,"HAMP":31861,"TFRC":7791,"GPX4":30908,"PTGS2":2640,"ACSL4":36042,"HMOX1":34925,"SLC7A11":8940,"FTH1":19845,"FTL":32410,"CD44":19488,"EGFR":13596,"VIM":17718,"BMP6":11301,"HFE":11474,"SLC40A1":5309}

# Extract expression for target genes
coords = pos_df[["pxl_col_in_hires","pxl_row_in_hires"]].values
gene_expr = {}
for gene, idx in targets.items():
    start, end = indptr[idx], indptr[idx+1]
    expr = np.zeros(n_spots)
    expr[indices[start:end]] = data[start:end]
    spot_values = [expr[barcode_to_idx[b]] for b in pos_df["barcode"]]
    gene_expr[gene] = np.array(spot_values)
    nonzero = np.sum(gene_expr[gene] > 0)
    print(f"  {gene}: mean={np.mean(gene_expr[gene]):.2f}, nonzero={nonzero}")

# ===== FIGURE 1: NEO1/HAMP/GPX4 Spatial Expression =====
print("\nGenerating spatial expression figures...")

# Create 2x3 panel of key genes
key_genes = ["NEO1","HAMP","TFRC","GPX4","PTGS2","SLC7A11"]
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
for idx, (gene, ax) in enumerate(zip(key_genes, axes.flat)):
    sc = ax.scatter(coords[:,0], coords[:,1], c=gene_expr[gene], 
                   cmap="RdYlBu_r", s=12, alpha=0.8,
                   vmin=0, vmax=np.percentile(gene_expr[gene][gene_expr[gene]>0], 90) if np.sum(gene_expr[gene]>0) > 10 else np.max(gene_expr[gene]))
    ax.axis("off")
    ax.set_title(f"{gene}", fontsize=9, fontweight="bold")
    cbar = plt.colorbar(sc, ax=ax, shrink=0.6)
    cbar.ax.tick_params(labelsize=6)
plt.suptitle("Visium Spatial Expression: NEO1/HAMP Axis Genes in GBM", fontsize=11, fontweight="bold", y=0.98)
plt.tight_layout()
fig.savefig(os.path.join(OUTDIR, "spatial_expression_core.png"), dpi=600, bbox_inches="tight", facecolor="white")
plt.close()
print("  spatial_expression_core.png")

# ===== FIGURE 2: PCD and MES Score =====
print("Generating PCD/MES scores...")
pcd_genes = {
    "Ferroptosis": ["GPX4","ACSL4","HMOX1","PTGS2","SLC7A11","FTH1","FTL"],
    "MES_Signature": ["CD44","EGFR","VIM"],
    "NEO1_HAMP_Axis": ["NEO1","HAMP","TFRC","BMP6","SLC40A1"],
}
pcd_scores = {}
for name, gene_list in pcd_genes.items():
    valid = [g for g in gene_list if g in gene_expr]
    if valid:
        scores = np.mean([gene_expr[g] for g in valid], axis=0)
        pcd_scores[name] = scores

fig, axes = plt.subplots(1, len(pcd_scores), figsize=(12, 4))
for ax, (name, scores) in zip(axes, pcd_scores.items()):
    sc = ax.scatter(coords[:,0], coords[:,1], c=scores, cmap="viridis", s=15, alpha=0.8,
                   vmin=np.percentile(scores, 5), vmax=np.percentile(scores, 95))
    ax.axis("off")
    ax.set_title(f"{name}", fontsize=9, fontweight="bold")
    plt.colorbar(sc, ax=ax, shrink=0.6)
plt.suptitle("Spatial Pathway Activity Scores", fontsize=11, fontweight="bold", y=0.98)
plt.tight_layout()
fig.savefig(os.path.join(OUTDIR, "spatial_pathway_scores.png"), dpi=600, bbox_inches="tight", facecolor="white")
plt.close()
print("  spatial_pathway_scores.png")

# ===== FIGURE 3: Core-to-Edge Gradient =====
print("Generating spatial gradient...")
center = np.array([np.mean(coords[:,0]), np.mean(coords[:,1])])
dists = np.sqrt(np.sum((coords - center)**2, axis=1))
dists_norm = dists / np.max(dists)

gradient_genes = ["NEO1","GPX4","TFRC","CD44","HAMP","SLC7A11"]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for idx, (gene, ax) in enumerate(zip(gradient_genes, axes.flat)):
    expr = gene_expr[gene]
    ax.scatter(dists_norm, expr, s=3, alpha=0.3, color="#1565C0")
    r, p = spearmanr(dists_norm, expr)
    bins = np.linspace(0, 1, 25)
    bin_c = (bins[:-1] + bins[1:]) / 2
    binned = np.array([np.mean(expr[(dists_norm >= b) & (dists_norm < bins[i+1])]) for i,b in enumerate(bins[:-1])])
    ax.plot(bin_c, binned, color="red", linewidth=2)
    ax.set_xlabel("Distance (core->edge)", fontsize=7)
    ax.set_ylabel(f"{gene} Expression", fontsize=7)
    ax.set_title(f"{gene}: r={r:.2f}, P={p:.1e}", fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=6)
plt.suptitle("Spatial Expression Gradient: Tumor Core to Edge", fontsize=11, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUTDIR, "spatial_gradient.png"), dpi=600, bbox_inches="tight", facecolor="white")
plt.close()
print("  spatial_gradient.png")

# ===== FIGURE 4: Gene Correlation Heatmap =====
print("Generating correlation matrix...")
corr_genes = ["NEO1","HAMP","TFRC","GPX4","PTGS2","ACSL4","HMOX1","SLC7A11","FTL","CD44","EGFR"]
corr_mat = np.zeros((len(corr_genes), len(corr_genes)))
for i, g1 in enumerate(corr_genes):
    for j, g2 in enumerate(corr_genes):
        r, _ = spearmanr(gene_expr[g1], gene_expr[g2])
        corr_mat[i,j] = r

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr_mat, cmap=sns.diverging_palette(250, 10, as_cmap=True), center=0,
           vmin=-0.5, vmax=0.8, annot=True, fmt=".2f", linewidths=0.8,
           xticklabels=corr_genes, yticklabels=corr_genes,
           annot_kws={"fontsize":7}, ax=ax, cbar_kws={"label":"Spearman r"})
ax.set_title("Spatial Gene Correlation Matrix\n(Visium GBM)", fontsize=10, fontweight="bold")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)
fig.savefig(os.path.join(OUTDIR, "spatial_correlation.png"), dpi=600, bbox_inches="tight", facecolor="white")
plt.close()
print("  spatial_correlation.png")

# ===== FIGURE 5: Combined Infographic =====
print("Creating summary figure...")
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.2, wspace=0.15)

# Panel A: NEO1 spatial
ax_a = fig.add_subplot(gs[0, 0])
ax_a.scatter(coords[:,0], coords[:,1], c=gene_expr["NEO1"], cmap="RdYlBu_r", s=10, alpha=0.8)
ax_a.axis("off")
ax_a.set_title("A: NEO1 Spatial Expression", fontsize=8, fontweight="bold")

# Panel B: GPX4 spatial
ax_b = fig.add_subplot(gs[0, 1])
sc = ax_b.scatter(coords[:,0], coords[:,1], c=gene_expr["GPX4"], cmap="RdYlBu_r", s=10, alpha=0.8)
ax_b.axis("off")
ax_b.set_title("B: GPX4 Pan-Tumor Expression", fontsize=8, fontweight="bold")

# Panel C: HAMP spatial
ax_c = fig.add_subplot(gs[0, 2])
ax_c.scatter(coords[:,0], coords[:,1], c=gene_expr["HAMP"], cmap="RdYlBu_r", s=10, alpha=0.8)
ax_c.axis("off")
ax_c.set_title("C: HAMP Expression", fontsize=8, fontweight="bold")
plt.colorbar(sc, ax=ax_c, shrink=0.6)

# Panel D: MES score
ax_d = fig.add_subplot(gs[1, 0])
ax_d.scatter(coords[:,0], coords[:,1], c=pcd_scores["MES_Signature"], cmap="viridis", s=10, alpha=0.8)
ax_d.axis("off")
ax_d.set_title("D: MES Signature Score", fontsize=8, fontweight="bold")

# Panel E: Ferroptosis score
ax_e = fig.add_subplot(gs[1, 1])
ax_e.scatter(coords[:,0], coords[:,1], c=pcd_scores["Ferroptosis"], cmap="inferno", s=10, alpha=0.8)
ax_e.axis("off")
ax_e.set_title("E: Ferroptosis Score", fontsize=8, fontweight="bold")

# Panel F: Gradient summary
ax_f = fig.add_subplot(gs[1, 2])
for gene, color in [("NEO1","#1565C0"),("GPX4","#2E7D32"),("TFRC","#C62828"),("CD44","#6A1B9A")]:
    r, p = spearmanr(dists_norm, gene_expr[gene])
    ax_f.text(0.1, 0.85 - list(["NEO1","GPX4","TFRC","CD44"]).index(gene)*0.12, 
             f"{gene}: r={r:.2f}", fontsize=7, color=color, fontweight="bold", transform=ax_f.transAxes)
ax_f.set_xlim(0, 1)
ax_f.set_ylim(0, 1)
ax_f.axis("off")
ax_f.set_title("F: Spatial Gradient Summary", fontsize=8, fontweight="bold")

plt.suptitle("Visium Spatial Transcriptomics Validation of NEO1/HAMP Axis in GBM", fontsize=11, fontweight="bold", y=0.98)
plt.tight_layout()
fig.savefig(os.path.join(OUTDIR, "spatial_combined.png"), dpi=600, bbox_inches="tight", facecolor="white")
print("  spatial_combined.png")

# Save figure 10 style: copy to output_figures
import shutil
shutil.copy(os.path.join(OUTDIR, "spatial_combined.png"), os.path.join("output_figures", "fig11_spatial_validation.png"))
print("\nCopied to output_figures/fig11_spatial_validation.png")

# Summary stats
print("\n=== Spatial Analysis Summary ===")
for gene in ["NEO1","HAMP","TFRC","GPX4","PTGS2","CD44"]:
    r, p = spearmanr(dists_norm, gene_expr[gene])
    print(f"{gene}: spatial gradient r={r:.3f}, P={p:.2e}")
for name, scores in pcd_scores.items():
    r, p = spearmanr(dists_norm, scores)
    print(f"{name}: gradient r={r:.3f}, P={p:.2e}")

print(f"\nAll spatial figures in {OUTDIR}/")
f.close()
