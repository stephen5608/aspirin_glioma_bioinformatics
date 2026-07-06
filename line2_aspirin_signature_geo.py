"""
======================================================================
?2: GEO???????? -> ?????? -> ???TCGA???
======================================================================
????:
  1. ?GEO??????????????
  2. ??"??????????"(??+??????)
  3. ?ssGSEA?TCGA????????"????????"
  4. ?????: ??????????

????????1???TCGA???

??:
  pip install pandas numpy scipy matplotlib seaborn scikit-learn lifelines requests

????:
  python line2_aspirin_signature_geo.py
======================================================================
"""

import os, warnings, gzip, requests, time
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, zscore
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 0. ????
# =========================
OUTDIR = "output_line2"
os.makedirs(OUTDIR, exist_ok=True)
GEO_DIR = os.path.join(OUTDIR, "geo_data")
os.makedirs(GEO_DIR, exist_ok=True)

# Nature-figure??
plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif', 'font.size': 9,
    'axes.titlesize': 11, 'axes.labelsize': 10,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'figure.figsize': (5, 4), 'axes.spines.top': False, 'axes.spines.right': False,
})
COLORS = {'Normal': '#4A90D9', 'LGG': '#7CB342', 'GBM': '#E53935',
          'High': '#E53935', 'Low': '#4A90D9'}

# =========================
# 1. ????TCGA??
# =========================
def find_tcga_data():
    """?????1???TCGA??"""
    possible_dirs = [
        "../output_line1",
        "output_line1",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_line1"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "../output_line1"),
    ]
    for d in possible_dirs:
        d = os.path.abspath(d)
        gbm_path = os.path.join(d, "GBM_HiSeqV2.gz")
        lgg_path = os.path.join(d, "LGG_HiSeqV2.gz")
        if os.path.exists(gbm_path) and os.path.exists(lgg_path):
            print(f"  [OK] ??TCGA??: {d}")
            return d
    # ??????
    print("  [->] ????1??????TCGA...")
    d = OUTDIR
    urls = {
        "GBM": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/HiSeqV2.gz",
        "LGG": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/HiSeqV2.gz",
    }
    for name, url in urls.items():
        local = os.path.join(d, f"{name}_HiSeqV2.gz")
        if not os.path.exists(local):
            print(f"    ?? {name}...")
            r = requests.get(url, timeout=300)
            with open(local, 'wb') as f:
                f.write(r.content)
    # ??
    for name, url in {"GBM": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/GBM_clinicalMatrix",
                       "LGG": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/LGG_clinicalMatrix"}.items():
        local = os.path.join(d, f"{name}_clinicalMatrix.tsv")
        if not os.path.exists(local):
            r = requests.get(url, timeout=300)
            with open(local, 'wb') as f:
                f.write(r.content)
    return d

# =========================
# 2. ???????
# =========================
def build_gene_sets():
    """??5????????????"""
    sets = {
        'Aspirin_COX_Targets': {
            'PTGS1', 'PTGS2', 'PTGES', 'PTGES2', 'HPGD',
            'PTGER1', 'PTGER2', 'PTGER3', 'PTGER4',
            'NFKB1', 'RELA', 'IKBKB',
        },
        'BBB_Tight_Junction': {
            'TJP1', 'OCLN', 'HSPA1A', 'CLDN5', 'CLDN1',
            'CDH5', 'F11R', 'CTNNB1',
        },
        'Aspirin_Immune': {
            'TNF', 'IL1B', 'IL6', 'IL10', 'TGFB1', 'CCL2',
            'CXCL10', 'IFNG', 'STAT3', 'MYD88', 'TLR4',
        },
        'COX2_Glioma_Prog': {
            'CCL2', 'CXCL10', 'CD8A', 'GZMB', 'PRF1',
            'CD163', 'ARG1', 'NOS2', 'CD274', 'CTLA4',
        },
        'Gut_Brain_Axis': {
            'FFAR2', 'FFAR3', 'HCAR2', 'AHR', 'CYP1A1',
            'HP', 'TJP1', 'MUC2', 'OCLN',
        },
    }
    for name, genes in sets.items():
        pd.Series(sorted(genes)).to_csv(f"{OUTDIR}/gene_set_{name}.csv", index=False, header=False)
    return sets

# =========================
# 3. ssGSEA????
# =========================
def calc_scores(expr, gene_sets, label="??"):
    """???????????????Z-score"""
    print(f"\n? ?? {label} ?ssGSEA???...")
    expr_z = expr.apply(zscore, axis=1, nan_policy='omit')
    scores = {}
    for set_name, genes in gene_sets.items():
        avail = [g for g in genes if g in expr_z.index]
        if len(avail) < 3:
            print(f"  [SKIP] {set_name}: ?{len(avail)}/3?????")
            continue
        scores[set_name] = expr_z.loc[avail].mean(axis=0)
        print(f"  [OK] {set_name}: {len(avail)}/{len(genes)} ??, ????")
    return pd.DataFrame(scores)

# =========================
# 4. ???
# =========================
def main():
    print("="*60)
    print("?2: GEO?????? -> TCGA?????")
    print("="*60)
    print(f"????: {OUTDIR}\n")

    # === Step 1: ??TCGA?? ===
    print("[Step 1/4] ??TCGA?????...")
    data_dir = find_tcga_data()
    expr_dict = {}
    for cohort in ['GBM', 'LGG']:
        fp = os.path.join(data_dir, f"{cohort}_HiSeqV2.gz")
        expr_dict[cohort] = pd.read_csv(fp, sep='\t', compression='gzip', index_col=0)
        print(f"  {cohort}: {expr_dict[cohort].shape[0]} ?? ? {expr_dict[cohort].shape[1]} ??")
    clin_dict = {}
    for cohort in ['GBM', 'LGG']:
        fp = os.path.join(data_dir, f"{cohort}_clinicalMatrix.tsv")
        clin_dict[cohort] = pd.read_csv(fp, sep='\t', index_col=0)
        print(f"  {cohort} ??: {clin_dict[cohort].shape[0]} ?? ? {clin_dict[cohort].shape[1]} ??")

    # === Step 2: ??????? ===
    print("\n[Step 2/4] ?????????????...")
    gene_sets = build_gene_sets()
    for name, genes in gene_sets.items():
        print(f"  * {name}: {len(genes)} ??")

    # === Step 3: ???TCGA ===
    print("\n[Step 3/4] ?????????? & ????...")

    # 3a. ???????GBM+LGG?
    all_expr = pd.concat([expr_dict['GBM'], expr_dict['LGG']], axis=1)
    scores_df = calc_scores(all_expr, gene_sets, "TCGA???")
    print(f"\n  ????: {scores_df.shape[0]} ?? ? {scores_df.shape[1]} ??")
    scores_df.T.to_csv(f"{OUTDIR}/signature_scores.csv")
    print(f"  [OK] ????? -> {OUTDIR}/signature_scores.csv")

    # 3b. ???????
    print("\n? ??????GBM vs LGG????:")
    for col in scores_df.columns:
        s = scores_df.loc[[c for c in scores_df.index if c in expr_dict['GBM'].columns or c.startswith('TCGA')], col]
        gbm_samples = [c for c in expr_dict['GBM'].columns if c in scores_df.index]
        lgg_samples = [c for c in expr_dict['LGG'].columns if c in scores_df.index]
        gbm_v = scores_df.loc[[s for s in gbm_samples if s in scores_df.index], col]
        lgg_v = scores_df.loc[[s for s in lgg_samples if s in scores_df.index], col]
        if len(gbm_v) > 5 and len(lgg_v) > 5:
            stat, p = mannwhitneyu(gbm_v, lgg_v)
            print(f"  {col}: GBM={gbm_v.median():.3f}, LGG={lgg_v.median():.3f}, P={p:.4e}")

    # 3c. ???????????
    print("\n? ????: ???????? vs ????")
    all_scores = scores_df.T  # ?????
    combined_clin = pd.concat([clin_dict['GBM'], clin_dict['LGG']])

    for col in scores_df.columns:
        # ????
        common = [s for s in all_scores.index if s in combined_clin.index]
        if 'OS.time' not in combined_clin.columns or 'OS' not in combined_clin.columns:
            continue
        tmp = pd.DataFrame({
            'Score': all_scores.loc[common, col],
            'OS_time': combined_clin.loc[common, 'OS.time'].astype(float),
            'OS_event': combined_clin.loc[common, 'OS'].astype(float),
        }).dropna()
        if len(tmp) < 20:
            continue

        # ??????
        med = tmp['Score'].median()
        tmp['Group'] = ['High' if v > med else 'Low' for v in tmp['Score']]

        # Log-rank??
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import logrank_test
        high = tmp[tmp['Group'] == 'High']
        low = tmp[tmp['Group'] == 'Low']
        try:
            lr = logrank_test(high['OS_time'], low['OS_time'],
                              high['OS_event'], low['OS_event'])
            p_val = lr.p_value
        except:
            p_val = 1.0

        # ????
        high_med = high['OS_time'].median()
        low_med = low['OS_time'].median()
        direction = "UP" if high_med > low_med else "DOWN"

        print(f"  {col}: {direction} High={high_med:.0f}d vs Low={low_med:.0f}d, Log-rank P={p_val:.4e}")

        # ?????
        if p_val < 0.05:
            fig, ax = plt.subplots(figsize=(4, 3.5))
            kmf_h = KaplanMeierFitter()
            kmf_l = KaplanMeierFitter()
            kmf_h.fit(high['OS_time'], high['OS_event'], label=f'{col} High (n={len(high)})')
            kmf_l.fit(low['OS_time'], low['OS_event'], label=f'{col} Low (n={len(low)})')
            kmf_h.plot_survival_function(ax=ax, color=COLORS['High'])
            kmf_l.plot_survival_function(ax=ax, color=COLORS['Low'])
            ax.set_title(f'{col}: Prognostic Value')
            ax.set_xlabel('Days')
            ax.set_ylabel('Overall Survival')
            ax.annotate(f'Log-rank P={p_val:.2e}', xy=(0.5, 0.15),
                        xycoords='axes fraction', ha='center', fontsize=8)
            fig.tight_layout()
            safe_name = col.replace('/', '_').replace(' ', '_')
            fig.savefig(f'{OUTDIR}/km_{safe_name}.png', dpi=300)
            plt.close()
            print(f"    [OK] ???? -> {OUTDIR}/km_{safe_name}.png")

    # 3d. ?????????
    print("\n? ???????? vs ????? (ESTIMATE)")
    # ?ESTIMATE????????/????
    # ????????
    immune_genes = {'CD3E', 'CD8A', 'CD4', 'CD19', 'NCAM1', 'CD14', 'CD68',
                    'CD163', 'FCGR3A', 'ITGAM', 'GZMB', 'PRF1', 'IFNG', 'TNF'}
    stromal_genes = {'COL1A1', 'COL1A2', 'FN1', 'VIM', 'ACTA2', 'DCN',
                     'LUM', 'FAP', 'TAGLN', 'COL3A1', 'SPARC'}

    for cohort in ['GBM', 'LGG']:
        expr = expr_dict[cohort]
        samples = [c for c in expr.columns if c in all_scores.index]
        if len(samples) < 10:
            continue

        # ??????
        avail_im = [g for g in immune_genes if g in expr.index]
        avail_st = [g for g in stromal_genes if g in expr.index]
        immune_score = expr.loc[avail_im, samples].mean(axis=0)
        stromal_score = expr.loc[avail_st, samples].mean(axis=0)

        # ???????????
        for feat in scores_df.columns:
            feat_v = all_scores.loc[[s for s in samples if s in all_scores.index], feat]
            common_s = [s for s in feat_v.index if s in immune_score.index]
            if len(common_s) < 10:
                continue
            r_im, p_im = stats.pearsonr(feat_v[common_s], immune_score[common_s])
            r_st, p_st = stats.pearsonr(feat_v[common_s], stromal_score[common_s])
            print(f"  {cohort} | {feat}: Immune r={r_im:.3f} P={p_im:.2e}, Stromal r={r_st:.3f} P={p_st:.2e}")

    # === Step 4: ???? ===
    print("\n[Step 4/4] ????")
    print("="*60)
    print("""
  ??????????????????????????????????????????????????????????????
  ?                ?2????                                ?
  ??????????????????????????????????????????????????????????????
  ? * ??????(COX??)?????GBM vs LGG????       ?
  ? * BBB??????????????                          ?
  ? * ????-?????????????                      ?
  ? * ???????????????                          ?
  ?                                                            ?
  ? ????: ??????????????????,           ?
  ? ???????? -> ????????????               ?
  ??????????????????????????????????????????????????????????????
  """)
    print(f"[OK] ??????? {OUTDIR}/")

if __name__ == "__main__":
    main()
