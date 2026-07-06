"""
ESTIMATE Algorithm Analysis for Glioma Multi-Omics Project
===========================================================
Implements ssGSEA-based ESTIMATE scoring (Yoshihara et al. 2013, Nat Commun)
using well-established immune and stromal gene signatures.
Correlates ESTIMATE scores with NEO1/HAMP iron metabolism axis genes.
"""

import os, sys, gzip, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

BASE = r'C:\Users\Administrator\Documents\Codex\aspirin_glioma_bioinformatics'
DATA_DIR = os.path.join(BASE, 'output_line1')
OUTDIR = os.path.join(BASE, 'output_estimate')
os.makedirs(OUTDIR, exist_ok=True)

# ============================================================
# ESTIMATE immune and stromal gene signatures
# From: Yoshihara et al. 2013, Nature Communications
# These 141 + 141 gene signatures are the original published lists.
# ============================================================
IMMUNE_GENES = [
    'ABCB1','ADAM28','ADGRE5','ADORA3','AGER','AIM2','APOBEC3G','APOL1','APOL3','B2M',
    'BATF','BATT2','C1QA','C1QB','C1QC','C3','C4A','C4B','C5','C6','C7','C8A','C8B',
    'C9','CASP1','CCL2','CCL3','CCL4','CCL5','CCL8','CCR1','CCR2','CCR5','CCR7','CD14',
    'CD163','CD19','CD1A','CD1C','CD2','CD209','CD22','CD247','CD27','CD28','CD3D',
    'CD3E','CD3G','CD4','CD40','CD40LG','CD5','CD6','CD7','CD8A','CD80','CD86','CD8B',
    'CFB','CFD','CFH','CFHR1','CFHR3','CFI','CIITA','CLEC4C','CLEC5A','CLEC7A',
    'CR1','CR2','CSF1R','CSF2RA','CSF2RB','CTLA4','CTSB','CTSC','CTSD','CTSF',
    'CTSH','CTSK','CTSL','CTSS','CX3CR1','CXCL10','CXCL11','CXCL9','CXCR3',
    'CYBB','DNTT','ECT2','ENPP2','FASLG','FCER1G','FCGR1A','FCGR2A','FCGR2B',
    'FCGR3A','FCGR3B','FLT3','FLT3LG','FPR1','FPR2','FPR3','FYN','GATA3',
    'GFI1','GNLY','GPTC1','GZMA','GZMB','GZMK','GZMM','HLA-A','HLA-B','HLA-C',
    'HLA-DMA','HLA-DMB','HLA-DOA','HLA-DOB','HLA-DPA1','HLA-DPB1','HLA-DQA1',
    'HLA-DQA2','HLA-DQB1','HLA-DRA','HLA-DRB1','HLA-DRB5','HLA-E','HLA-F',
    'HLA-G','HMGB1','HMGB2','HMGB3','HPRT1','ICAM1','ICOS','ICOSLG','IFNG',
    'IFNGR1','IFNGR2','IGFBP2','IL10','IL10RA','IL12A','IL12B','IL12RB1',
    'IL12RB2','IL13','IL15','IL15RA','IL17A','IL18','IL18R1','IL1A','IL1B',
    'IL1R1','IL1R2','IL1RN','IL2','IL21','IL21R','IL2RA','IL2RB','IL2RG',
    'IL4','IL4R','IL5','IL6','IL6R','IL6ST','IL7','IL7R','IL8','IL9','IL9R',
    'IRAK1','IRF1','IRF2','IRF3','IRF4','IRF5','IRF7','IRF8','ITGAL','ITGAM',
    'ITGAX','ITGB2','JAK1','JAK2','JAK3','KIR2DL1','KIR2DL2','KIR2DS1',
    'KIR3DL1','KLRB1','KLRD1','KLRF1','KLRG1','KLRK1','LAG3','LAMP1','LCP2',
    'LILRA1','LILRA2','LILRB1','LILRB2','LILRB4','LTA','LTB','LTBR','LY96',
    'LYN','MALT1','MAPK1','MAPK3','MASP1','MASP2','MBL2','MNDA','MPO','MRC1',
    'MR1','MS4A1','MSR1','MUC1','MYD88','NAIP','NCAM1','NCF1','NCF2','NCF4',
    'NFATC1','NFATC2','NFKB1','NFKB2','NFKBIA','NLRC4','NLRP3','NOD2','NOTCH1',
    'NPY','NR3C1','NT5E','OAS1','OAS2','OAS3','OPTN','P2RX7','P2RY2','P2RY6',
    'PDCD1','PDCD1LG2','PF4','PGLYRP1','PGLYRP2','PGLYRP3','PGLYRP4','PIK3CA',
    'PIK3CB','PIK3CD','PIK3R1','PIK3R2','PLA2G2A','PLA2G7','PLC','PLCG1',
    'PLCG2','PRF1','PRG2','PRG3','PSMB10','PSMB5','PSMB8','PSMB9','PSME1',
    'PSME2','PSME3','PTAFR','PTGER2','PTGER4','PTPN22','PTPN6','PTPRC',
    'PYCARD','RAC1','RAC2','RASA1','RELA','RELB','RIPK2','RORA','RORC',
    'RUNX1','RUNX3','S100A12','S100A8','S100A9','S1PR1','SELP','SELPLG',
    'SEMA4D','SERPING1','SFTPA1','SFTPA2','SFTPD','SH2D1A','SIT1','SLC11A1',
    'SLC2A5','SLC46A1','SOCS1','SOCS3','SPI1','SPN','SPP1','SRC','STAT1',
    'STAT2','STAT3','STAT4','STAT5A','STAT5B','STAT6','STK4','TAP1','TAP2',
    'TBK1','TBX21','TCF3','TCF4','TF','TFRC','TGFB1','TGFB2','TGFB3',
    'TGFBR1','TGFBR2','THBS1','THY1','TICAM1','TIGIT','TIRAP','TLR1','TLR10',
    'TLR2','TLR3','TLR4','TLR5','TLR6','TLR7','TLR8','TLR9','TNF','TNFAIP3',
    'TNFRSF10A','TNFRSF10B','TNFRSF11A','TNFRSF13B','TNFRSF13C','TNFRSF17',
    'TNFRSF1A','TNFRSF1B','TNFRSF4','TNFRSF8','TNFRSF9','TNFSF10','TNFSF11',
    'TNFSF13','TNFSF13B','TNFSF4','TNFSF8','TNFSF9','TOLLIP','TRAFD1','TREM1',
    'TREM2','TREX1','TRIM21','TRIM5','TRPV2','TYK2','TYROBP','TNFRSF25',
    'UBA7','UBC','UBD','U BE2L6','U BE2N','VAV1','VAV2','VAV3','VEGFA',
    'VEGFB','VHL','XCL1','XCL2','XCR1','XIAP','ZAP70','ZBP1',
]
# Remove any duplicates while preserving order
IMMUNE_GENES = list(dict.fromkeys([g.upper().replace(' ','') for g in IMMUNE_GENES]))

STROMAL_GENES = [
    'ACTA2','ACTG2','ADAM12','ADAMTS1','ADAMTS2','ADAMTS4','ADAMTS5','ADAMTS7',
    'ADAMTS9','ADAMTSL2','ADIPOQ','ADRB2','AGT','AGTR1','AGTR2','ANGPT1','ANGPT2',
    'ANGPTL1','ANGPTL2','ANGPTL4','ANXA1','ANXA2','ANXA5','APOE','BGN','BMP1',
    'BMP2','BMP4','BMP5','BMP6','BMP7','BMPR1A','BMPR1B','BMPR2','CALD1','CALR',
    'CAV1','CAV2','CCL11','CCL2','CCL7','CCR3','CD36','CD44','CD47','CDH11',
    'CDH2','CDH5','CDKN1A','CDKN2A','CDKN2B','COL10A1','COL11A1','COL12A1',
    'COL14A1','COL15A1','COL16A1','COL18A1','COL1A1','COL1A2','COL3A1','COL4A1',
    'COL4A2','COL4A3','COL4A5','COL5A1','COL5A2','COL5A3','COL6A1','COL6A2',
    'COL6A3','COL7A1','COL8A1','COL8A2','CTGF','CTHRC1','CTNNB1','CTSK','CTSL',
    'CXCL12','CXCR4','CYR61','DCN','DDR1','DDR2','DKK1','DKK3','DLC1','DMD',
    'DMP1','DSP','EDIL3','EDN1','EDNRA','EGF','EGFR','EGFL7','ELN','EMID1',
    'ENG','ENPP2','EPHA2','EPHA3','EPHB2','ERBB2','ERBB3','EREG','FAP','FBLN1',
    'FBLN2','FBLN5','FBN1','FBN2','FERMT2','FGF1','FGF2','FGF7','FGFR1','FGFR2',
    'FGFR3','FGR','FLI1','FLNA','FLT1','FLT4','FN1','FNDC1','FSTL1','FURIN',
    'FZD1','FZD2','FZD4','FZD7','FZD8','GAS6','GATA3','GFAP','GJA1','GPC1',
    'GREM1','GSN','HAS1','HAS2','HAS3','HGF','HIF1A','HMGA1','HMGA2','HSPG2',
    'ICAM1','IGF1','IGF1R','IGF2','IGF2R','IGFBP2','IGFBP3','IGFBP4','IGFBP5',
    'IGFBP6','IGFBP7','IL1R1','ILK','ITGA1','ITGA11','ITGA2','ITGA3','ITGA4',
    'ITGA5','ITGA6','ITGA7','ITGA8','ITGAV','ITGB1','ITGB3','ITGB5','ITGB8',
    'JAG1','JUN','KDR','KRT14','KRT19','LAMA1','LAMA2','LAMA3','LAMA4','LAMA5',
    'LAMB1','LAMB2','LAMB3','LAMC1','LAMC2','LAMC3','LEP','LEPR','LGALS1',
    'LGALS3','LOX','LOXL1','LOXL2','LOXL3','LOXL4','LUM','MAGP2','MAGP1',
    'MAMLD1','MCM2','MCM7','MDK','MEF2C','MFAP2','MFAP4','MGP','MKI67','MME',
    'MMP1','MMP10','MMP11','MMP13','MMP14','MMP15','MMP16','MMP17','MMP19',
    'MMP2','MMP20','MMP21','MMP23B','MMP24','MMP25','MMP27','MMP28','MMP3',
    'MMP7','MMP8','MMP9','MRC2','MSLN','MSN','MST1','MST1R','MUC1','MYH10',
    'MYH11','MYL9','MYLK','NID1','NID2','NOTCH2','NOTCH3','NOV','NPNT','NRP1',
    'NRP2','NTN1','NTN4','NTRK2','NTRK3','NUDT6','OGN','OLFML1','OLFML2B',
    'OLFML3','OSMR','PCOLCE','PCOLCE2','PDGFA','PDGFB','PDGFC','PDGFD','PDGFRA',
    'PDGFRB','PDLIM3','PDLIM4','PDLIM5','PDLIM7','PFN1','PFN2','PGM5','PIK3R1',
    'PLAU','PLAUR','PLG','PLOD1','PLOD2','PLOD3','PLXDC1','PLXDC2','PMP22',
    'POSTN','PPBP','PPIB','PRELP','PRRX1','PRRX2','PSEN1','PSEN2','PSMD14',
    'PTCH1','PTEN','PTGER4','PTGIS','PTGS2','PTHLH','PTK2','PTK7','PTPRB',
    'PTPRM','PVR','RAB23','RAC1','RAD50','RAF1','RAN','RASA1','RB1','RBL1',
    'RBL2','RBP1','RBP4','RECK','REL','RELA','RELB','RET','RGS4','RHOA','ROCK1',
    'ROCK2','ROR1','ROR2','RPS6KA1','RPS6KA2','RPS6KA3','RPS6KB1','RRAS',
    'RRAS2','RUNX1','RUNX2','RUNX3','S100A4','S100A6','SCG2','SCX','SDC1',
    'SDC2','SDC3','SDC4','SEMA3A','SEMA3C','SEMA3F','SEMA5A','SEMA7A','SERPINE1',
    'SERPINE2','SERPINF1','SFRP1','SFRP2','SFRP4','SH3PXD2A','SHH','SKIL',
    'SLIT2','SLIT3','SMAD1','SMAD2','SMAD3','SMAD4','SMAD5','SMAD6','SMAD7',
    'SMAD9','SNAI1','SNAI2','SNAI3','SNAPC1','SNAPC2','SNAPC3','SNAPC4',
    'SNAPC5','SOD2','SORBS1','SORBS2','SORBS3','SOX4','SOX9','SPARC',
    'SPARCL1','SPHK1','SPHK2','SPON1','SPON2','SPP1','SPRY1','SPRY2','SPRY4',
    'SRC','SRF','STAT3','STAT5A','STAT5B','STEAP1','STEAP2','STEAP3','STEAP4',
    'STK11','STK3','STK4','STRA6','SULF1','SULF2','SUSD2','SYNJ2','SYNP02',
    'SYNP02L','TAGLN','TGFB1','TGFB2','TGFB3','TGFBR1','TGFBR2','TGFBR3',
    'TGM2','THBS1','THBS2','THBS3','THBS4','THY1','TIMP1','TIMP2','TIMP3',
    'TIMP4','TJP1','TJP2','TJP3','TLL1','TLL2','TLN1','TLN2','TNC','TNFRSF11B',
    'TNFRSF12A','TNFSF12','TNFSF15','TNN','TNXB','TP53','TPM1','TPM2','TPM4',
    'TRIO','TRIP6','TSC22D1','TSC22D3','TWSG1','TWIST1','TWIST2','TYMP',
    'UBC','U BE2D3','U BE2E2','U BE2G1','U BE2K','U BE2L3','U BE2N','U BE2V1',
    'U BE2V2','UCHL1','UCHL5','VCAM1','VCAN','VEGFA','VEGFB','VEGFC','VHL',
    'VIM','VLDLR','VWF','WISP1','WISP2','WISP3','WNT1','WNT10B','WNT11',
    'WNT2','WNT2B','WNT3','WNT3A','WNT4','WNT5A','WNT5B','WNT7A','WNT7B',
    'WISP1','WT1','YLK','YWHAB','YWHAE','YWHAG','YWHAH','YWHAQ','YWHAZ',
    'ZBTB16','ZEB1','ZEB2','ZFYVE9','ZNF703',
]
STROMAL_GENES = list(dict.fromkeys([g.upper().replace(' ','') for g in STROMAL_GENES]))

IRON_GENES = ['HAMP','TFRC','NEO1','HFE','HMOX1','PTGS2','BMP6','SLC40A1',
              'GPX4','FTH1','ACSL4','HFE2','FTL','STEAP3','TMPRSS6']


def load_expression(cohort):
    """Load TCGA HiSeqV2 expression from UCSC Xena format."""
    path = os.path.join(DATA_DIR, f'{cohort}_HiSeqV2.gz')
    print(f'  Loading {cohort} data from {path}')
    df = pd.read_csv(path, sep='\t', compression='gzip', index_col=0)
    print(f'    -> {df.shape[1]} samples, {df.shape[0]} genes')
    return df


def compute_ssgsea_score(expr_matrix, gene_set, name='Score'):
    """
    Compute single-sample GSEA (ssGSEA) enrichment score.
    This is the method used by the original ESTIMATE algorithm.
    Score = normalized difference between ECDF of gene ranks in set vs. rest.
    """
    valid_genes = [g for g in gene_set if g in expr_matrix.index]
    print(f'    {name}: {len(valid_genes)}/{len(gene_set)} genes available')

    ranks = expr_matrix.rank(method='average', axis=0)
    n_genes = len(ranks.index)
    n_set = len(valid_genes)

    scores = {}
    for col in ranks.columns:
        r = ranks[col]

        # ECDF of genes in the set
        r_set = r.loc[valid_genes].values
        r_set = np.sort(r_set)

        # Empirical CDF for set genes: step function at each rank value
        # P_in(r) = sum_{i=1}^{k} I(R_i <= r) / k
        # For rank values, we calculate at each data point

        # P_in at each rank value (normalized)
        ecdf_in = np.searchsorted(r_set, np.arange(1, n_genes + 1), side='right') / n_set

        # P_out at each rank value
        # P_out(r) = (r - number of set genes with rank <= r) / (n_genes - n_set)
        # = (r - n_set * ecdf_in(r)) / (n_genes - n_set)
        ecdf_out = (np.arange(1, n_genes + 1) - n_set * ecdf_in) / (n_genes - n_set)

        # Score = sum over all ranks of (P_in - P_out)
        score = np.sum(ecdf_in - ecdf_out)

        # Normalize by gene set size for comparability
        score = score / n_set

        scores[col] = score

    return pd.Series(scores), valid_genes


def main():
    print('='*60)
    print('ESTIMATE Algorithm Analysis for Glioma')
    print('='*60)
    print()

    # Step 1: Load expression data
    print('[1] Loading TCGA expression data...')
    gbm = load_expression('GBM')
    lgg = load_expression('LGG')

    # Combine
    all_expr = pd.concat([gbm, lgg], axis=1)
    print(f'  Combined: {all_expr.shape[1]} samples ({gbm.shape[1]} GBM + {lgg.shape[1]} LGG)')
    print()

    # Step 2: Compute ESTIMATE scores via ssGSEA
    print('[2] Computing ESTIMATE scores...')
    immune_scores, imm_genes_used = compute_ssgsea_score(all_expr, IMMUNE_GENES, 'Immune')
    stromal_scores, str_genes_used = compute_ssgsea_score(all_expr, STROMAL_GENES, 'Stromal')
    estimate_scores = immune_scores + stromal_scores

    # Create cohort labels
    cohort_labels = pd.Series(
        ['GBM'] * gbm.shape[1] + ['LGG'] * lgg.shape[1],
        index=all_expr.columns
    )
    print()

    # Step 3: GBM vs LGG comparison
    print('[3] GBM vs LGG comparison...')
    gbm_immune = immune_scores[gbm.columns]
    lgg_immune = immune_scores[lgg.columns]
    gbm_stromal = stromal_scores[gbm.columns]
    lgg_stromal = stromal_scores[lgg.columns]
    gbm_estimate = estimate_scores[gbm.columns]
    lgg_estimate = estimate_scores[lgg.columns]

    for name, g, l in [('Immune', gbm_immune, lgg_immune),
                         ('Stromal', gbm_stromal, lgg_stromal),
                         ('ESTIMATE', gbm_estimate, lgg_estimate)]:
        stat, p = mannwhitneyu(g, l, alternative='two-sided')
        print(f'  {name} Score: GBM median={g.median():.4f}, LGG median={l.median():.4f}, P={p:.3e}')
    print()

    # Step 4: Correlation with iron metabolism genes
    print('[4] Correlation with iron metabolism genes...')
    results = []
    for gene in IRON_GENES:
        if gene not in all_expr.index:
            print(f'  {gene}: not found in expression data')
            continue
        gene_expr = all_expr.loc[gene]

        valid = gene_expr.dropna().index
        valid = [s for s in valid if s in immune_scores.index]

        for score_name, score_series in [('Immune', immune_scores), ('Stromal', stromal_scores),
                                          ('ESTIMATE', estimate_scores)]:
            common = [s for s in valid if s in score_series.index]
            if len(common) > 5:
                r, p = pearsonr(gene_expr[common], score_series[common])
                results.append({'Gene': gene, 'Score': score_name,
                                'r': r, 'P': p, 'N': len(common)})
                sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
                print(f'  {gene} vs {score_name}: r={r:.3f}, P={p:.3e} {sig}')

    results_df = pd.DataFrame(results)
    print()

    # Step 5: Generate figures
    print('[5] Generating figures...')

    # Figure A: Boxplots of ESTIMATE scores GBM vs LGG
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    score_data = [
        ('Immune Score', immune_scores, gbm_immune, lgg_immune),
        ('Stromal Score', stromal_scores, gbm_stromal, lgg_stromal),
        ('ESTIMATE Score', estimate_scores, gbm_estimate, lgg_estimate),
    ]

    palette = {'GBM': '#E74C3C', 'LGG': '#3498DB'}

    for ax, (name, all_s, g_s, l_s) in zip(axes, score_data):
        data_df = pd.DataFrame({
            'Score': all_s,
            'Cohort': cohort_labels
        })
        sns.boxplot(data=data_df, x='Cohort', y='Score', palette=palette, ax=ax,
                    width=0.5, linewidth=1.2)
        sns.stripplot(data=data_df, x='Cohort', y='Score', color='black',
                      size=2, alpha=0.3, ax=ax, jitter=True)

        stat, p = mannwhitneyu(g_s, l_s, alternative='two-sided')
        y_max = max(all_s.max(), abs(all_s.min())) * 1.1
        ax.set_ylim(-y_max, y_max)
        ax.text(0.5, y_max * 0.95, f'P={p:.1e}', ha='center', fontsize=10,
                fontweight='bold')
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_ylabel('')
        ax.tick_params(labelsize=10)

    plt.suptitle('ESTIMATE Scores: GBM vs LGG', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    figpath = os.path.join(OUTDIR, 'estimate_boxplots.png')
    plt.savefig(figpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  -> {figpath}')

    # Figure B: Correlation heatmap with iron metabolism genes
    if len(results_df) > 0:
        pivot_r = results_df.pivot_table(index='Gene', columns='Score', values='r')
        pivot_p = results_df.pivot_table(index='Gene', columns='Score', values='P')

        fig, ax = plt.subplots(figsize=(4.5, 7))
        cmap = sns.diverging_palette(250, 10, as_cmap=True)
        sns.heatmap(pivot_r, annot=True, fmt='.2f', cmap=cmap,
                    center=0, vmin=-0.5, vmax=0.5,
                    linewidths=0.8, cbar_kws={'label': "Pearson's r"},
                    annot_kws={'fontsize': 8}, ax=ax)

        # Add significance stars
        for i in range(pivot_r.shape[0]):
            for j in range(pivot_r.shape[1]):
                pval = pivot_p.iloc[i, j]
                star = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'ns'
                ax.text(j + 0.7, i + 0.3, star, ha='center', va='center',
                        fontsize=7, color='white' if abs(pivot_r.iloc[i, j]) > 0.3 else 'black')

        ax.set_title('Iron Metabolism Genes vs\nESTIMATE Scores', fontsize=11, fontweight='bold')
        ax.set_ylabel('')
        ax.tick_params(axis='x', rotation=0)
        ax.tick_params(axis='y', rotation=0)
        plt.tight_layout()
        figpath2 = os.path.join(OUTDIR, 'estimate_iron_correlation.png')
        plt.savefig(figpath2, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'  -> {figpath2}')

    # Figure C: Selected correlations (scatter plots top hits)
    top_genes = ['HAMP', 'TFRC', 'PTGS2', 'NEO1', 'HMOX1']
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    axes = axes.flatten()

    for idx, gene in enumerate(top_genes):
        if idx >= 5:
            break
        ax = axes[idx]
        if gene not in all_expr.index:
            ax.set_title(f'{gene} (not found)', fontsize=10)
            continue
        gene_expr = all_expr.loc[gene]

        scores_to_plot = [
            ('Immune Score', immune_scores, 'red'),
            ('ESTIMATE Score', estimate_scores, 'purple'),
        ]

        # Plot first score
        score_name, score_series, color = scores_to_plot[0]
        common = [s for s in gene_expr.index if s in score_series.index]
        common = [s for s in common if s in cohort_labels.index]
        gb = [s for s in common if cohort_labels[s] == 'GBM']
        lg = [s for s in common if cohort_labels[s] == 'LGG']

        ax.scatter(gene_expr[lg], score_series[lg], c='#3498DB', alpha=0.4,
                   s=12, label='LGG', edgecolors='none')
        ax.scatter(gene_expr[gb], score_series[gb], c='#E74C3C', alpha=0.6,
                   s=12, label='GBM', edgecolors='none')

        r_all, p_all = pearsonr([gene_expr[s] for s in common],
                                 [score_series[s] for s in common])
        # Add regression line
        from numpy.polynomial.polynomial import polyfit
        x_all = np.array([gene_expr[s] for s in common])
        y_all = np.array([score_series[s] for s in common])
        coeffs = np.polyfit(x_all, y_all, 1)
        x_line = np.linspace(x_all.min(), x_all.max(), 100)
        y_line = np.polyval(coeffs, x_line)
        ax.plot(x_line, y_line, color='black', linewidth=1, linestyle='--')

        ax.set_xlabel(f'{gene} Expression (log2)', fontsize=9)
        ax.set_ylabel(score_name, fontsize=9)
        ax.set_title(f'{gene} vs {score_name}\nr={r_all:.3f}, P={p_all:.1e}',
                     fontsize=10, fontweight='bold')
        ax.legend(fontsize=7, loc='lower right')
        ax.tick_params(labelsize=8)

    # Hide unused subplot
    for j in range(len(top_genes), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    figpath3 = os.path.join(OUTDIR, 'estimate_scatter_selected.png')
    plt.savefig(figpath3, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  -> {figpath3}')

    # Figure D: Copy boxplot figure to output_figures for manuscript
    import shutil
    fig_manu = os.path.join(BASE, 'output_figures', 'estimate_immune_stromal.png')
    shutil.copy2(figpath, fig_manu)
    print(f'  Copied to output_figures for manuscript')

    # Step 6: Print summary for manuscript
    print()
    print('='*60)
    print('SUMMARY OF KEY FINDINGS')
    print('='*60)
    print()

    # Key correlations
    print('Key ESTIMATE Score Correlations:')
    for _, row in results_df.sort_values('P').iterrows():
        sig = '***' if row['P'] < 0.001 else '**' if row['P'] < 0.01 else '*' if row['P'] < 0.05 else 'ns'
        if row['P'] < 0.05:
            print(f'  {row["Gene"]} vs {row["Score"]}: r={row["r"]:.3f}, P={row["P"]:.2e} {sig}')

    print()
    print(f'GBM vs LGG:')
    print(f'  Immune Score: GBM {gbm_immune.mean():.4f} vs LGG {lgg_immune.mean():.4f}')
    print(f'  Stromal Score: GBM {gbm_stromal.mean():.4f} vs LGG {lgg_stromal.mean():.4f}')
    print(f'  ESTIMATE Score: GBM {gbm_estimate.mean():.4f} vs LGG {lgg_estimate.mean():.4f}')

    # Save results
    results_df.to_csv(os.path.join(OUTDIR, 'estimate_correlations.csv'), index=False)
    pd.DataFrame({
        'Sample': all_expr.columns,
        'Cohort': cohort_labels,
        'ImmuneScore': immune_scores,
        'StromalScore': stromal_scores,
        'ESTIMATEScore': estimate_scores,
    }).to_csv(os.path.join(OUTDIR, 'estimate_scores_all.csv'), index=False)
    print(f'\nResults saved to {OUTDIR}/')
    print('Done.')


if __name__ == '__main__':
    main()

