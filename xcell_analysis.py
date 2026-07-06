# xCell-style immune deconvolution for TCGA and CGGA
import pandas as pd, numpy as np, os, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, mannwhitneyu
warnings.filterwarnings('ignore')

BASE = 'C:/Users/Administrator/Documents/Codex/aspirin_glioma_bioinformatics'
T_OUT = BASE + '/output_xcell_tcga'
C_OUT = BASE + '/output_xcell_cgga'
os.makedirs(T_OUT, exist_ok=True)
os.makedirs(C_OUT, exist_ok=True)

# Immune cell type signatures (xCell-style)
CELL_SIGS = {
    'Macrophage': ['CD68','CD163','CSF1R','AIF1','TYROBP','C1QA','C1QB','CD14','FCGR3A','ITGAM','ITGAX','MSR1','MRC1','CD86','CTSS','FCGR2A','TLR2','CD84'],
    'CD8_Tcell': ['CD8A','CD8B','GZMA','GZMB','GZMK','PRF1','CD3D','CD3E','CD3G','CD247','NKG7','CCL5','CD27','CD28','EOMES'],
    'CD4_Tcell': ['CD4','CD40LG','IL2RA','FOXP3','ICOS','CD28','IL7R','CCR7','STAT3','STAT5B','LTB'],
    'NK_cell': ['KLRD1','NKG7','KLRK1','NCR1','CD247','KLRB1','NCR3','SH2D1A','KLRC1','KLRF1','GNLY'],
    'Neutrophil': ['FCGR3B','CSF3R','S100A8','S100A9','CXCR2','MPO','ELANE','LTF','CEACAM8','MMP8','FPR1'],
    'DC': ['CLEC4C','CLEC10A','CD1C','FCER1A','XCR1','LAMP3','CD80','CD83','CCR7','FLT3','IRF8','BATF3'],
    'Endothelial': ['CDH5','VWF','PECAM1','ENG','CD34','FLT1','KDR','ANGPT2','ERG','ECSCR'],
    'Fibroblast': ['COL1A1','COL3A1','FAP','PDGFRA','PDGFRB','ACTA2','TAGLN','MYH11','LOX','DCN'],
    'B_cell': ['CD19','MS4A1','CD79A','CD79B','BANK1','PAX5','BLK','JCHAIN','MZB1','SDC1','CD22','CD38'],
    'Mast_cell': ['KIT','MS4A2','TPSAB1','TPSB2','CPA3','HDC','CMA1','FCER1A'],
}

IRON = ['HAMP','TFRC','NEO1','PTGS2','HMOX1','GPX4','ACSL4','HFE','BMP6','SLC40A1','FTL','FTH1','STEAP3']

def ssgsea(exp, gene_set):
    valid = [g for g in gene_set if g in exp.index]
    if len(valid) < 3: return None
    ranked = exp.rank(method='average', pct=True, axis=0)
    return ranked.loc[valid].mean()

print('='*60)
print('xCell-style Immune Deconvolution')
print('='*60)

# ======== TCGA ========
print('\n[1] TCGA immune deconvolution...')
D1 = BASE + '/output_line1'
gbm = pd.read_csv(f'{D1}/GBM_HiSeqV2.gz', sep='\t', compression='gzip', index_col=0)
lgg = pd.read_csv(f'{D1}/LGG_HiSeqV2.gz', sep='\t', compression='gzip', index_col=0)
tcga = pd.concat([gbm, lgg], axis=1)
print(f'  TCGA: {tcga.shape[1]} samples')

t_scores = {}
for ct, genes in CELL_SIGS.items():
    s = ssgsea(tcga, genes)
    if s is not None: t_scores[ct] = s

t_df = pd.DataFrame(t_scores)
t_df.to_csv(T_OUT + '/tcga_immune_scores.csv')
print(f'  {t_df.shape[1]} cell types -> {T_OUT}/tcga_immune_scores.csv')

# TCGA correlations
print('\n  TCGA correlation:')
t_corr = []
for gene in IRON:
    if gene not in tcga.index: continue
    ge = tcga.loc[gene]
    for ct in t_df.columns:
        r, p = spearmanr(ge, t_df[ct)
        if p < 0.05:
            t_corr.append({'Gene':gene,'CellType':ct,'rho':f'{r:.3f}','P':f'{p:.2e}'})
            print(f'    {gene} vs {ct}: rho={r:.3f}, P={p:.2e}')

if t_corr: pd.DataFrame(t_corr).to_csv(T_OUT + '/tcga_immune_correlations.csv', index=False)

# TCGA GBM vs LGG immune
print('\n  GBM vs LGG:')
for ct in t_df.columns:
    g = t_df[ct].iloc[:gbm.shape[1]]
    l = t_df[ct].iloc[gbm.shape[1]:]
    s, p = mannwhitneyu(g, l)
    print(f'    {ct}: GBM={g.mean():.4f} LGG={l.mean():.4f} P={p:.2e}')

# ======== CGGA ========
print('\n[2] CGGA immune deconvolution...')
cgga = pd.read_csv(BASE+'/cgga_data/CGGA.mRNAseq_693.RSEM-genes.20190909.txt', sep='\t', index_col=0)
clin = pd.read_csv(BASE+'/cgga_data/CGGA.mRNAseq_693.clinical.20190909.txt', sep='\t')
print(f'  CGGA: {cgga.shape[1]} samples')

c_scores = {}
for ct, genes in CELL_SIGS.items():
    s = ssgsea(cgga, genes)
    if s is not None: c_scores[ct] = s

c_df = pd.DataFrame(c_scores)
c_df.to_csv(C_OUT + '/cgga_immune_scores.csv')
print(f'  {c_df.shape[1]} cell types -> {C_OUT}/cgga_immune_scores.csv')

# CGGA correlations
print('\n  CGGA correlation:')
c_corr = []
for gene in IRON:
    if gene not in cgga.index: continue
    ge = cgga.loc[gene]
    for ct in c_df.columns:
        r, p = spearmanr(ge, c_df[ct)
        if p < 0.05:
            c_corr.append({'Gene':gene,'CellType':ct,'rho':f'{r:.3f}','P':f'{p:.2e}'})
            print(f'    {gene} vs {ct}: rho={r:.3f}, P={p:.2e}')

if c_corr: pd.DataFrame(c_corr).to_csv(C_OUT + '/cgga_immune_correlations.csv', index=False)

# CGGA GBM vs LGG immune
print('\n  GBM vs LGG (CGGA):')
cidx = clin.set_index('CGGA_ID')
g_samps = [s for s in c_df.index if s in cidx.index and cidx.loc[s,'Grade']=='WHO IV']
l_samps = [s for s in c_df.index if s in cidx.index and cidx.loc[s,'Grade'] in ('WHO II','WHO III')]
for ct in c_df.columns:
    g = c_df.loc[g_samps, ct] if len(g_samps)>0 else pd.Series(dtype=float)
    l = c_df.loc[l_samps, ct] if len(l_samps)>0 else pd.Series(dtype=float)
    if len(g)>3 and len(l)>3:
        s, p = mannwhitneyu(g, l)
        print(f'    {ct}: GBM={g.mean():.4f} LGG={l.mean():.4f} P={p:.2e}')

print('\nDone.')
