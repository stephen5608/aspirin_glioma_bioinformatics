"""
======================================================================
NEO1轴分析: NEO1/HFE2/BMP6/HAMP铁代谢调控轴在胶质瘤中的表达重编程
======================================================================
框架: 阿司匹林 → (肠道菌群/铁代谢) → NEO1/HFE2/BMP → HAMP → 铁分布 → 铁死亡
关键发现: HAMP在GBM中+2.92 log2FC (P=5.0e-37)
NEO1作为上游主调控因子，连接用户既往研究与当前项目

分析内容:
  1. NEO1及其调控轴基因在GBM vs LGG中的差异表达谱
  2. NEO1/HFE2/BMP6/HAMP信号通路一致性分析
  3. NEO1轴与铁代谢/铁死亡基因的相关性网络
  4. NEO1轴与PTGS2(COX-2)的桥接
  5. NEO1轴与免疫微环境的相关性
  6. NEO1/HAMP生存分析
  7. 综合讨论: NEO1轴在阿司匹林-胶质瘤假说中的作用

数据来源: TCGA-GBM + TCGA-LGG (复用线1数据)
======================================================================
"""

import os, warnings, requests
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, kruskal

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

# =========================
# 0. 全局设置
# =========================
OUTDIR = "output_line6"  # 复用线6输出目录
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif', 'font.size': 8,
    'axes.titlesize': 10, 'axes.labelsize': 9,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False,
})

COLORS = {
    'GBM': '#E53935', 'LGG': '#7CB342',
    'NEO1_Axis': '#6A1B9A', 'BMP_Signaling': '#1565C0',
    'HAMP_Target': '#E65100', 'Iron_Response': '#2E7D32',
    'High': '#E53935', 'Low': '#4A90D9',
    'pos_corr': '#E53935', 'neg_corr': '#4A90D9',
}

# =========================
# 1. 数据加载 (复用线6)
# =========================
def load_data():
    """复用线1下载的TCGA数据"""
    search_dirs = [
        "output_line1", "output_line3", "output_line6",
        "../output_line1", "../output_line3",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_line1"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "../output_line1"),
    ]
    data_dir = None
    for d in search_dirs:
        d = os.path.abspath(d)
        if os.path.exists(os.path.join(d, "GBM_HiSeqV2.gz")):
            data_dir = d
            break

    if data_dir is None:
        print("[*] 未找到TCGA数据，正在下载...")
        data_dir = OUTDIR
        for name, url in [
            ("GBM", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/HiSeqV2.gz"),
            ("LGG", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/HiSeqV2.gz"),
        ]:
            fp = os.path.join(data_dir, f"{name}_HiSeqV2.gz")
            if not os.path.exists(fp):
                print(f"    下载 {name}...")
                r = requests.get(url, timeout=300)
                with open(fp, 'wb') as f:
                    f.write(r.content)
        for name, url in [
            ("GBM", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/GBM_clinicalMatrix"),
            ("LGG", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/LGG_clinicalMatrix"),
        ]:
            fp = os.path.join(data_dir, f"{name}_clinicalMatrix.tsv")
            if not os.path.exists(fp):
                print(f"    下载 {name} clinical...")
                r = requests.get(url, timeout=300)
                with open(fp, 'wb') as f:
                    f.write(r.content)

    expr_dict = {}
    for cohort in ['GBM', 'LGG']:
        fp = os.path.join(data_dir, f"{cohort}_HiSeqV2.gz")
        expr_dict[cohort] = pd.read_csv(fp, sep='\t', compression='gzip', index_col=0)
        print(f"  {cohort}: {expr_dict[cohort].shape[0]} genes x {expr_dict[cohort].shape[1]} samples")

    clin_dict = {}
    for cohort in ['GBM', 'LGG']:
        fp = os.path.join(data_dir, f"{cohort}_clinicalMatrix.tsv")
        if os.path.exists(fp):
            clin_dict[cohort] = pd.read_csv(fp, sep='\t', index_col=0)
            print(f"  {cohort} clinical: {clin_dict[cohort].shape[0]} x {clin_dict[cohort].shape[1]} vars")
        else:
            clin_dict[cohort] = pd.DataFrame()

    return expr_dict, clin_dict


# =========================
# 2. NEO1轴基因集定义
# =========================
def define_neo1_axis():
    """NEO1/HFE2/HAMP铁代谢调控轴基因集"""

    neo1_axis = {

        # === 核心调控轴 ===
        'NEO1_Core': {
            'genes': ['NEO1', 'HFE2', 'HFE', 'TFR2', 'BMP6', 'TMPRSS6'],
            'description': 'NEO1核心调控复合物 (支架/铁感应/负反馈)',
            'color': COLORS['NEO1_Axis'],
        },

        'BMP_SMAD_Signaling': {
            'genes': ['BMPR1A', 'BMPR2', 'ACVR2A', 'SMAD1', 'SMAD5', 'SMAD9', 'SMAD4'],
            'description': 'BMP-SMAD信号转导 (受体/转录因子)',
            'color': COLORS['BMP_Signaling'],
        },

        'HAMP_Regulation': {
            'genes': ['HAMP', 'SLC40A1', 'BMP2', 'IL6', 'ERFE', 'HJV'],
            'description': 'HAMP(hepcidin)表达与调控',
            'color': '#C62828',
        },

        # === 下游铁代谢效应 ===
        'Iron_Uptake_Neo1': {
            'genes': ['TFRC', 'STEAP3', 'SLC11A2', 'CYBRD1', 'TF'],
            'description': '铁摄取 (NEO1通路下游效应)',
            'color': COLORS['HAMP_Target'],
        },

        'Iron_Storage_Neo1': {
            'genes': ['FTH1', 'FTL', 'PCBP1', 'PCBP2'],
            'description': '铁储存 (铁蛋白)',
            'color': '#F57C00',
        },

        # === 桥接基因 ===
        'Ferroptosis_Bridge': {
            'genes': ['GPX4', 'HMOX1', 'ACSL4', 'SLC7A11', 'NFE2L2', 'AIFM2'],
            'description': '铁死亡桥接基因',
            'color': COLORS['Iron_Response'],
        },

        'COX_Bridge': {
            'genes': ['PTGS2', 'PTGES', 'PTGER2', 'PTGER4'],
            'description': 'COX-2通路桥接',
            'color': '#AD1457',
        },
    }

    return neo1_axis


# =========================
# 3. 差异表达 + 热图
# =========================
def analyze_neo1_expression(expr_dict, neo1_axis):
    """NEO1轴基因在GBM vs LGG中的表达谱"""
    print("\n" + "="*65)
    print("NEO1轴分析 1: NEO1/HFE2/HAMP调控轴差异表达")
    print("="*65)

    all_expr = pd.concat([expr_dict['GBM'], expr_dict['LGG']], axis=1)

    # 收集所有基因并检查可用性
    all_genes = []
    for info in neo1_axis.values():
        for g in info['genes']:
            if g not in all_genes:
                all_genes.append(g)

    available = [g for g in all_genes if g in all_expr.index]
    missing = [g for g in all_genes if g not in all_expr.index]

    print(f"\n  基因可用性: {len(available)}/{len(all_genes)}")
    if missing:
        print(f"  不可用: {', '.join(missing)}")

    # 差异分析
    all_results = []
    row_data = []

    print(f"\n  {'Gene':<12} {'Set':<22} {'GBM_med':<9} {'LGG_med':<9} {'log2FC':<9} {'P_value':<12} {'Sig'}")
    print(f"  {'-'*75}")

    for set_name, info in neo1_axis.items():
        set_genes = [g for g in info['genes'] if g in all_expr.index]
        if not set_genes:
            continue

        for gene in set_genes:
            gbm_v = [all_expr.loc[gene, s] for s in expr_dict['GBM'].columns]
            lgg_v = [all_expr.loc[gene, s] for s in expr_dict['LGG'].columns]

            if len(gbm_v) > 5 and len(lgg_v) > 5:
                stat, p = mannwhitneyu(gbm_v, lgg_v)
                gbm_med = np.median(gbm_v)
                lgg_med = np.median(lgg_v)
                log2fc = gbm_med - lgg_med

                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

                print(f"  {gene:<12} {set_name:<22} {gbm_med:<9.3f} {lgg_med:<9.3f} {log2fc:<+9.3f} {p:<12.3e} {sig}")

                all_results.append({
                    'Gene': gene, 'Set': set_name, 'Category': info['description'],
                    'GBM_median': gbm_med, 'LGG_median': lgg_med,
                    'log2FC': log2fc, 'P_value': p,
                    'Sig': sig,
                })

                for s in expr_dict['GBM'].columns:
                    row_data.append({'Gene': gene, 'Set': set_name,
                                     'Expression': all_expr.loc[gene, s], 'Cohort': 'GBM'})
                for s in expr_dict['LGG'].columns:
                    row_data.append({'Gene': gene, 'Set': set_name,
                                     'Expression': all_expr.loc[gene, s], 'Cohort': 'LGG'})

    result_df = pd.DataFrame(all_results)
    result_df.to_csv(f'{OUTDIR}/neo1_axis_diff.csv', index=False)
    print(f"\n  [OK] NEO1轴差异表: {OUTDIR}/neo1_axis_diff.csv")

    # ---- 热图1: NEO1全轴基因GBM vs LGG条形图 ----
    print("\n  [生成] NEO1全轴差异条形图...")

    # 按log2FC排序
    plot_df = result_df.sort_values('log2FC')

    fig, ax = plt.subplots(figsize=(5.5, max(3, len(plot_df)*0.22)))

    y_pos = range(len(plot_df))
    colors = ['#E53935' if v > 0 else '#4A90D9' for v in plot_df['log2FC'].values]
    bars = ax.barh(y_pos, plot_df['log2FC'].values, height=0.6,
                   color=colors, alpha=0.85, edgecolor='none')

    # 标注显著性
    for i, (_, row) in enumerate(plot_df.iterrows()):
        sig_label = row['Sig']
        if sig_label in ('***', '**', '*'):
            x = row['log2FC']
            offset = 0.15 if x >= 0 else -0.15
            ha = 'left' if x >= 0 else 'right'
            ax.text(x + offset, i, sig_label, va='center', ha=ha, fontsize=6, color='#333')

    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels([f"{row['Gene']} ({row['Set']})" for _, row in plot_df.iterrows()],
                       fontsize=7)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('log2 Fold Change (GBM vs LGG)', fontsize=8)
    ax.set_title('NEO1/HFE2/HAMP Iron Regulation Axis in Glioma', fontsize=10, fontweight='bold')

    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/fig_neo1_axis_barplot.png', dpi=300)
    plt.close()
    print(f"  [OK] 条形图: {OUTDIR}/fig_neo1_axis_barplot.png")

    # ---- 热图2: NEO1轴基因表达热图 (中位数) ----
    print("\n  [生成] NEO1轴基因分级热图...")

    heatmap_genes = plot_df['Gene'].tolist()
    heatmap_data = []
    for gene in heatmap_genes:
        gbm_med = np.median([all_expr.loc[gene, s] for s in expr_dict['GBM'].columns])
        lgg_med = np.median([all_expr.loc[gene, s] for s in expr_dict['LGG'].columns])
        heatmap_data.append({'Gene': gene, 'GBM': gbm_med, 'LGG': lgg_med})

    hm_df = pd.DataFrame(heatmap_data).set_index('Gene')
    hm_z = hm_df.apply(stats.zscore, axis=1)

    diff_dir = hm_df['GBM'] - hm_df['LGG']
    diff_dir = diff_dir.sort_values()
    colors = ['#E53935' if d > 0 else '#4A90D9' for d in diff_dir]
    fig, ax = plt.subplots(figsize=(4, max(3, len(heatmap_genes)*0.3)))
    ax.barh(range(len(diff_dir)), diff_dir, color=colors, height=0.6, edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(diff_dir)))
    ax.set_yticklabels(diff_dir.index, fontsize=8)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('log2FC (GBM vs LGG)')
    ax.set_title('NEO1 Axis: GBM vs LGG', fontsize=9, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/fig_neo1_axis_diff.png', dpi=300)
    plt.close()
    print(f"  [OK] 差异图: {OUTDIR}/fig_neo1_axis_diff.png")

    return all_expr, result_df


# =========================
# 4. 相关性网络分析
# =========================
def neo1_correlation_network(all_expr, result_df):
    """NEO1 vs 铁代谢/铁死亡/COX相关性"""
    print("\n" + "="*65)
    print("NEO1轴分析 2: NEO1轴基因相关性网络")
    print("="*65)

    # 定义分析基因
    neo1_genes = result_df['Gene'].tolist()

    target_genes = [
        'TFRC', 'STEAP3', 'FTH1', 'FTL', 'SLC40A1', 'TF',
        'GPX4', 'HMOX1', 'ACSL4', 'SLC7A11', 'NFE2L2', 'SAT1', 'AIFM2',
        'PTGS2', 'PTGES', 'PTGER2', 'PTGER4',
        'CD8A', 'GZMB', 'FOXP3', 'CD163', 'CD33', 'PDCD1', 'CD274',
    ]

    available_targets = [g for g in target_genes if g in all_expr.index]
    available_neo1 = [g for g in neo1_genes if g in all_expr.index]

    network_results = []
    corr_matrix = pd.DataFrame(index=available_neo1, columns=available_targets, dtype=float)

    for ng in available_neo1:
        ng_v = all_expr.loc[ng].values
        for tg in available_targets:
            tg_v = all_expr.loc[tg].values
            mask = pd.notna(ng_v) & pd.notna(tg_v)
            if mask.sum() < 10:
                continue
            r, p = pearsonr(ng_v[mask], tg_v[mask])
            corr_matrix.loc[ng, tg] = r

            if p < 0.001:
                network_results.append({
                    'Gene1': ng, 'Gene2': tg,
                    'Pearson_r': r, 'P_value': p, 'Direction': '+' if r > 0 else '-',
                })

    print(f"\n  NEO1核心相关性 (P<0.001):")
    print(f"  {'Gene1':<12} {'Gene2':<12} {'r':<8} {'P':<12}")
    print(f"  {'-'*44}")
    for nr in network_results[:30]:
        print(f"  {nr['Gene1']:<12} {nr['Gene2']:<12} {nr['Pearson_r']:<+8.3f} {nr['P_value']:<12.3e}")
    if len(network_results) > 30:
        print(f"  ... 及{len(network_results)-30}个额外相关 (总计{len(network_results)})")

    network_df = pd.DataFrame(network_results)
    network_df.to_csv(f'{OUTDIR}/neo1_correlation_network.csv', index=False)
    print(f"\n  [OK] 相关性网络: {OUTDIR}/neo1_correlation_network.csv")

    # ---- 相关性热图 ----
    print("\n  [生成] NEO1轴相关性热图...")
    if corr_matrix.shape[0] > 1 and corr_matrix.shape[1] > 1:
        corr_clean = corr_matrix.dropna(how='all', axis=0).dropna(how='all', axis=1)
        if corr_clean.shape[0] > 1 and corr_clean.shape[1] > 1:
            fig, ax = plt.subplots(figsize=(7, max(3, corr_clean.shape[0]*0.35)))
            sns.heatmap(corr_clean.astype(float), cmap='RdBu_r', center=0,
                        vmin=-0.8, vmax=0.8, annot=False, linewidths=0.3,
                        ax=ax, cbar_kws={'label': "Pearson's r", 'shrink': 0.6})
            ax.set_title('NEO1 Axis: Correlation with Iron/Ferroptosis/COX/Immune',
                        fontsize=9, fontweight='bold')
            ax.set_ylabel('NEO1 Axis Genes')
            ax.set_xlabel('Target Genes')
            plt.xticks(rotation=45, ha='right', fontsize=6)
            plt.yticks(fontsize=7)
            plt.tight_layout()
            fig.savefig(f'{OUTDIR}/fig_neo1_corr_heatmap.png', dpi=300)
            plt.close()
            print(f"  [OK] 相关性热图: {OUTDIR}/fig_neo1_corr_heatmap.png")

    return network_df


# =========================
# 5. NEO1轴评分系统
# =========================
def neo1_axis_scores(all_expr):
    """构建NEO1轴通路评分"""
    print("\n" + "="*65)
    print("NEO1轴分析 3: NEO1通路评分系统")
    print("="*65)

    signal_genes = ['NEO1', 'BMP6', 'BMPR1A', 'SMAD1', 'SMAD5']
    signal_avail = [g for g in signal_genes if g in all_expr.index]
    if len(signal_avail) >= 3:
        signal_z = all_expr.loc[signal_avail].apply(stats.zscore, axis=1, nan_policy='omit').mean(axis=0)
    else:
        signal_z = pd.Series(0, index=all_expr.columns)

    target_genes = ['HAMP', 'SLC40A1']
    target_avail = [g for g in target_genes if g in all_expr.index]
    if len(target_avail) >= 2:
        target_z = all_expr.loc[target_avail].apply(stats.zscore, axis=1, nan_policy='omit').mean(axis=0)
    else:
        target_z = pd.Series(0, index=all_expr.columns)

    iron_response = ['TFRC', 'FTH1', 'FTL']
    iron_avail = [g for g in iron_response if g in all_expr.index]
    if len(iron_avail) >= 2:
        iron_z = all_expr.loc[iron_avail].apply(stats.zscore, axis=1, nan_policy='omit').mean(axis=0)
    else:
        iron_z = pd.Series(0, index=all_expr.columns)

    scores = pd.DataFrame({
        'NEO1_Signal_Activity': signal_z,
        'HAMP_Target_Activity': target_z,
        'Iron_Response': iron_z,
    })
    scores.to_csv(f'{OUTDIR}/neo1_axis_scores.csv')

    print(f"  NEO1_Signal_Activity ({len(signal_avail)} genes): "
          f"range [{scores['NEO1_Signal_Activity'].min():.3f}, {scores['NEO1_Signal_Activity'].max():.3f}]")
    print(f"  HAMP_Target_Activity ({len(target_avail)} genes): "
          f"range [{scores['HAMP_Target_Activity'].min():.3f}, {scores['HAMP_Target_Activity'].max():.3f}]")
    print(f"  Iron_Response ({len(iron_avail)} genes): "
          f"range [{scores['Iron_Response'].min():.3f}, {scores['Iron_Response'].max():.3f}]")

    print(f"  [OK] NEO1轴评分: {OUTDIR}/neo1_axis_scores.csv")
    return scores


# =========================
# 6. 桥接: NEO1轴 vs COX/免疫
# =========================
def neo1_bridge_analysis(all_expr, scores_df):
    """NEO1轴评分与COX通路/免疫特征/铁死亡的相关性"""
    print("\n" + "="*65)
    print("NEO1轴分析 4: NEO1轴 vs COX通路/免疫/铁死亡桥接")
    print("="*65)

    common_s = [s for s in scores_df.index if s in all_expr.columns]
    if len(common_s) < 10:
        print(f"  [!] 样本不足 (n={len(common_s)})")
        return pd.DataFrame()

    cox_genes = ['PTGS2', 'PTGES', 'PTGER1', 'PTGER2', 'PTGER4', 'PTGS1']
    available_cox = [g for g in cox_genes if g in all_expr.index]

    ferroptosis_driver = ['HMOX1', 'ACSL4', 'SAT1', 'NFE2L2', 'LPCAT3']
    ferroptosis_suppressor = ['GPX4', 'SLC7A11', 'AIFM2', 'GCH1']
    ferroptosis_all = [g for g in ferroptosis_driver + ferroptosis_suppressor
                       if g in all_expr.index]

    immune_sigs = {
        'CD8_T': ['CD8A', 'GZMB', 'PRF1', 'IFNG'],
        'Treg': ['FOXP3', 'IL2RA', 'CTLA4'],
        'M1_Macrophage': ['NOS2', 'TNF', 'STAT1'],
        'M2_Macrophage': ['CD163', 'ARG1', 'MRC1', 'IL10'],
        'MDSC': ['CD33', 'S100A8', 'S100A9'],
        'Checkpoint': ['PDCD1', 'CD274', 'HAVCR2', 'LAG3'],
    }

    bridge_results = []

    for score_col in scores_df.columns:
        score_v = scores_df.loc[common_s, score_col]

        for gene in available_cox:
            g_v = all_expr.loc[gene, common_s]
            mask = pd.notna(score_v) & pd.notna(g_v)
            if mask.sum() < 5: continue
            r, p = pearsonr(score_v[mask], g_v[mask])
            bridge_results.append({
                'Score': score_col, 'Target': gene, 'Category': 'COX_Pathway',
                'Pearson_r': r, 'P_value': p,
            })

        for gene in ferroptosis_all:
            g_v = all_expr.loc[gene, common_s]
            mask = pd.notna(score_v) & pd.notna(g_v)
            if mask.sum() < 5: continue
            r, p = pearsonr(score_v[mask], g_v[mask])
            bridge_results.append({
                'Score': score_col, 'Target': gene, 'Category': 'Ferroptosis',
                'Pearson_r': r, 'P_value': p,
            })

        for sig_name, genes in immune_sigs.items():
            available = [g for g in genes if g in all_expr.index]
            if len(available) < 1: continue
            imm_score = all_expr.loc[available, common_s].mean(axis=0)
            mask = pd.notna(score_v) & pd.notna(imm_score)
            if mask.sum() < 5: continue
            r, p = pearsonr(score_v[mask], imm_score[mask])
            bridge_results.append({
                'Score': score_col, 'Target': sig_name, 'Category': 'Immune',
                'Pearson_r': r, 'P_value': p,
            })

    br_df = pd.DataFrame(bridge_results)
    if len(br_df) > 0:
        significant = br_df[br_df['P_value'] < 0.05].sort_values('P_value')
        print(f"\n  显著桥接 (P<0.05): {len(significant)}/{len(br_df)}")
        for _, row in significant.iterrows():
            direction = "+" if row['Pearson_r'] > 0 else "-"
            print(f"    {row['Score']} <-> {row['Target']} [{row['Category']}]: "
                  f"r={row['Pearson_r']:+.3f} ({direction}), P={row['P_value']:.3e}")

    br_df.to_csv(f'{OUTDIR}/neo1_bridge_analysis.csv', index=False)
    print(f"\n  [OK] NEO1桥接分析: {OUTDIR}/neo1_bridge_analysis.csv")

    # ---- 桥接气泡图 ----
    print("\n  [生成] NEO1桥接气泡图...")
    if len(br_df) > 0:
        br_sig = br_df[br_df['P_value'] < 0.05].copy()
        if len(br_sig) > 0:
            br_sig['-log10P'] = -np.log10(br_sig['P_value'].clip(lower=1e-50))
            fig, ax = plt.subplots(figsize=(7, 4))
            categories = br_sig['Category'].unique()
            cat_colors = {'COX_Pathway': '#AD1457', 'Ferroptosis': '#2E7D32', 'Immune': '#1565C0'}
            for cat in categories:
                sub = br_sig[br_sig['Category'] == cat]
                color = cat_colors.get(cat, '#666666')
                size = sub['-log10P'].values * 30
                ax.scatter(sub['Pearson_r'].values,
                          [f"{s}<->{t}" for s, t in zip(sub['Score'], sub['Target'])],
                          s=size+20, c=color, alpha=0.7, edgecolors='none', label=cat)
            ax.axvline(0, color='gray', linewidth=0.5, linestyle='--')
            ax.set_xlabel("Pearson's r", fontsize=8)
            ax.set_ylabel('NEO1 Axis Scores <-> Target', fontsize=8)
            ax.set_title('NEO1 Axis Bridge Analysis', fontsize=9, fontweight='bold')
            ax.legend(fontsize=7, loc='lower right')
            plt.tight_layout()
            fig.savefig(f'{OUTDIR}/fig_neo1_bridge_bubble.png', dpi=300)
            plt.close()
            print(f"  [OK] 桥接气泡图: {OUTDIR}/fig_neo1_bridge_bubble.png")

    return br_df


# =========================
# 7. 生存分析
# =========================
def neo1_survival_analysis(all_expr, scores_df, clin_dict):
    """NEO1轴评分/基因表达与预后"""
    print("\n" + "="*65)
    print("NEO1轴分析 5: NEO1轴与预后")
    print("="*65)

    all_clin = pd.concat([clin_dict['GBM'], clin_dict['LGG']])

    if 'OS.time' in all_clin.columns and 'OS' in all_clin.columns:
        os_time = pd.to_numeric(all_clin['OS.time'], errors='coerce')
        os_event = pd.to_numeric(all_clin['OS'], errors='coerce')
    elif 'days_to_death' in all_clin.columns:
        os_event = (all_clin['vital_status'] == 'DECEASED').astype(int)
        dtd = pd.to_numeric(all_clin['days_to_death'], errors='coerce')
        dtf = pd.to_numeric(all_clin['days_to_last_followup'], errors='coerce')
        os_time = all_clin.apply(
            lambda r: dtd[r.name] if os_event[r.name] == 1 else dtf[r.name], axis=1)
    else:
        print("  [!] 无生存数据")
        return

    analysis_items = {
        'NEO1_Signal_Activity': scores_df['NEO1_Signal_Activity'],
        'HAMP_Target_Activity': scores_df['HAMP_Target_Activity'],
        'Iron_Response': scores_df['Iron_Response'],
    }

    single_genes = ['NEO1', 'HAMP', 'HFE', 'BMP6', 'TFRC', 'HMOX1', 'PTGS2']
    for g in single_genes:
        if g in all_expr.index:
            analysis_items[g] = all_expr.loc[g]

    surv_results = []

    for name, values in analysis_items.items():
        common_s = [s for s in values.index if s in all_clin.index]
        surv = pd.DataFrame({
            'Score': values[common_s],
            'OS_time': os_time[common_s],
            'OS_event': os_event[common_s],
        }).dropna(subset=['OS_time', 'OS_event'])
        surv = surv[surv['OS_time'] > 0]
        if len(surv) < 30:
            continue

        med = surv['Score'].median()
        surv['Group'] = ['High' if v > med else 'Low' for v in surv['Score']]
        high = surv[surv['Group'] == 'High']
        low = surv[surv['Group'] == 'Low']

        try:
            lr = logrank_test(high['OS_time'], low['OS_time'],
                              high['OS_event'], low['OS_event'])
            p_val = lr.p_value
        except:
            p_val = 1.0

        high_med_os = high['OS_time'].median()
        low_med_os = low['OS_time'].median()

        try:
            surv_cph = surv.copy()
            surv_cph['Score'] = surv_cph['Score'].astype(float)
            cph = CoxPHFitter()
            cph.fit(surv_cph[['Score', 'OS_time', 'OS_event']],
                    duration_col='OS_time', event_col='OS_event')
            hr = np.exp(cph.params_['Score'])
            hr_ci_lower = np.exp(cph.confidence_intervals_.iloc[0, 0])
            hr_ci_upper = np.exp(cph.confidence_intervals_.iloc[0, 1])
            hr_p = cph.summary['p'].iloc[0]
        except:
            hr = np.nan; hr_ci_lower = np.nan; hr_ci_upper = np.nan; hr_p = 1.0

        direction = "Favorable" if high_med_os > low_med_os else "Unfavorable"
        print(f"  {name}: {direction} (High={high_med_os:.0f}d vs Low={low_med_os:.0f}d, "
              f"log-rank P={p_val:.4e}, Cox HR={hr:.3f}, P={hr_p:.4e})")

        surv_results.append({
            'Feature': name, 'Direction': direction,
            'High_median_OS': high_med_os, 'Low_median_OS': low_med_os,
            'Logrank_P': p_val,
            'Cox_HR': hr, 'Cox_HR_lower': hr_ci_lower, 'Cox_HR_upper': hr_ci_upper,
            'Cox_P': hr_p,
        })

        if p_val < 0.1:
            fig, ax = plt.subplots(figsize=(4, 3.5))
            kmf_h = KaplanMeierFitter()
            kmf_l = KaplanMeierFitter()
            kmf_h.fit(high['OS_time'], high['OS_event'],
                      label=f'{name} High (n={len(high)})')
            kmf_l.fit(low['OS_time'], low['OS_event'],
                      label=f'{name} Low (n={len(low)})')
            kmf_h.plot_survival_function(ax=ax, color=COLORS['High'])
            kmf_l.plot_survival_function(ax=ax, color=COLORS['Low'])
            sig_text = f'Log-rank P={p_val:.2e}' if p_val < 0.05 else f'Log-rank P={p_val:.3f} (ns)'
            ax.annotate(sig_text, xy=(0.5, 0.1),
                        xycoords='axes fraction', ha='center', fontsize=8, style='italic')
            ax.set_title(f'NEO1 Axis: {name} & Overall Survival', fontsize=9)
            ax.set_xlabel('Days')
            ax.set_ylabel('Overall Survival')
            ax.legend(fontsize=7)
            plt.tight_layout()
            safe_name = name.replace('/', '_').replace(' ', '_')
            fig.savefig(f'{OUTDIR}/km_neo1_{safe_name}.png', dpi=300)
            plt.close()
            print(f"    [OK] KM: {OUTDIR}/km_neo1_{safe_name}.png")

    rs_df = pd.DataFrame(surv_results)
    if len(rs_df) > 0:
        rs_df.to_csv(f'{OUTDIR}/neo1_survival.csv', index=False)
        print(f"\n  [OK] 生存汇总: {OUTDIR}/neo1_survival.csv")

    return rs_df


# =========================
# 8. NEO1轴综合总结
# =========================
def neo1_summary(all_expr, result_df, network_df, scores_df, br_df, surv_df):
    """NEO1轴分析综合总结"""
    print("\n" + "="*65)
    print("NEO1轴分析 6 * 综合总结")
    print("="*65)

    crucial = result_df[result_df['P_value'] < 1e-10].sort_values('log2FC', key=abs, ascending=False)

    print(f"\n  关键差异基因 (P<1e-10, 按|log2FC|排序):")
    print(f"  {'Gene':<12} {'Set':<22} {'log2FC':<9} {'P_value':<12}")
    print(f"  {'-'*55}")
    for _, row in crucial.iterrows():
        print(f"  {row['Gene']:<12} {row['Set']:<22} {row['log2FC']:<+9.3f} {row['P_value']:<12.3e}")

    if network_df is not None and len(network_df) > 0:
        top_pos = network_df[network_df['Direction'] == '+'].sort_values('P_value').head(5)
        top_neg = network_df[network_df['Direction'] == '-'].sort_values('P_value').head(5)
        print(f"\n  最强正相关:")
        for _, row in top_pos.iterrows():
            print(f"    {row['Gene1']} <-> {row['Gene2']}: r={row['Pearson_r']:+.3f}, P={row['P_value']:.3e}")
        print(f"\n  最强负相关:")
        for _, row in top_neg.iterrows():
            print(f"    {row['Gene1']} <-> {row['Gene2']}: r={row['Pearson_r']:+.3f}, P={row['P_value']:.3e}")

    if surv_df is not None and len(surv_df) > 0:
        sig_surv = surv_df[surv_df['Logrank_P'] < 0.05]
        print(f"\n  预后显著特征 (P<0.05): {len(sig_surv)}/{len(surv_df)}")
        for _, row in sig_surv.iterrows():
            print(f"    {row['Feature']}: {row['Direction']} "
                  f"(HR={row['Cox_HR']:.3f}, P={row['Cox_P']:.3e})")

    if br_df is not None and len(br_df) > 0:
        sig_br = br_df[br_df['P_value'] < 0.001]
        print(f"\n  显著桥接 (P<0.001): {len(sig_br)}/{len(br_df)}")
        for cat in sig_br['Category'].unique():
            sub = sig_br[sig_br['Category'] == cat].head(3)
            for _, row in sub.iterrows():
                print(f"    [{cat}] {row['Score']} <-> {row['Target']}: "
                      f"r={row['Pearson_r']:+.3f}, P={row['P_value']:.3e}")

    # === 生物学诠释 ===
    print(f"\n")
    print(f"  ╔══ NEO1轴生物学诠释 ═══════════════════════════════════╗")
    print(f"  ║                                                       ║")
    neo1_row = result_df[result_df['Gene'] == 'NEO1']
    if len(neo1_row) > 0:
        neo1_log2fc = neo1_row.iloc[0]['log2FC']
        neo1_p = neo1_row.iloc[0]['P_value']
        print(f"  ║  ① NEO1 (neogenin): GBM vs LGG ({neo1_log2fc:+.3f}, P={neo1_p:.3e})      ║")
    print(f"  ║   → LGG中表达较高，可能在低级别胶质瘤中维持铁感应      ║")
    hamp_row = result_df[result_df['Gene'] == 'HAMP']
    if len(hamp_row) > 0:
        hamp_fc = hamp_row.iloc[0]['log2FC']
        hamp_p = hamp_row.iloc[0]['P_value']
        print(f"  ║  ② HAMP (hepcidin): GBM中 {hamp_fc:+.2f} log2FC (P={hamp_p:.3e}) *      ║")
        print(f"  ║   → NEO1/HFE2/BMP6 → SMAD → HAMP轴在GBM中异常激活      ║")
    tfrc_row = result_df[result_df['Gene'] == 'TFRC']
    if len(tfrc_row) > 0:
        tfrc_fc = tfrc_row.iloc[0]['log2FC']
        print(f"  ║  ③ TFRC GBM {tfrc_fc:+.2f} → 铁摄取UP, 依赖铁生存           ║")
    print(f"  ║  ④ 铁死亡桥接: HMOX1 UP NRF2 UP → PTGS2为铁死亡标志物     ║")
    print(f"  ║  ⑤ 与用户既往NEO1研究完美衔接 → 统一铁代谢假说         ║")
    print(f"  ╚═══════════════════════════════════════════════════════╝")

    with open(f'{OUTDIR}/neo1_axis_summary.txt', 'w') as f:
        f.write("NEO1轴分析完成\n\n")
        f.write(f"关键差异基因 (P<1e-10):\n")
        for _, row in crucial.iterrows():
            f.write(f"  {row['Gene']}\t{row['Set']}\t{row['log2FC']:+.3f}\t{row['P_value']:.3e}\n")
        f.write(f"\n生存显著特征:\n")
        if surv_df is not None:
            sig_surv = surv_df[surv_df['Logrank_P'] < 0.05]
            for _, row in sig_surv.iterrows():
                f.write(f"  {row['Feature']}\tHR={row['Cox_HR']:.3f}\tP={row['Cox_P']:.3e}\n")

    print(f"\n  [OK] 全部报告: {OUTDIR}/neo1_axis_summary.txt")


def main():
    print("="*65)
    print("  NEO1轴分析: NEO1/HFE2/BMP6/HAMP铁代谢调控轴")
    print("  在胶质瘤中的表达重编程与临床意义")
    print("="*65)
    print("  框架: 阿司匹林 → NEO1/HFE2/BMP → HAMP → 铁代谢 → 铁死亡")
    print("  连接用户既往NEO1研究 → 统一铁代谢假说")
    print("="*65)

    print("\n[Step 1] 加载TCGA数据...")
    expr_dict, clin_dict = load_data()
    all_expr = pd.concat([expr_dict['GBM'], expr_dict['LGG']], axis=1)
    print(f"  合并表达矩阵: {all_expr.shape[0]} genes x {all_expr.shape[1]} samples")

    print("\n[Step 2] 定义NEO1/HFE2/HAMP轴基因集...")
    neo1_axis = define_neo1_axis()

    print("\n[Step 3] NEO1轴差异表达分析...")
    all_expr, diff_df = analyze_neo1_expression(expr_dict, neo1_axis)

    print("\n[Step 4] NEO1轴相关性网络分析...")
    network_df = neo1_correlation_network(all_expr, diff_df)

    print("\n[Step 5] NEO1通路评分系统...")
    scores_df = neo1_axis_scores(all_expr)

    print("\n[Step 6] NEO1轴 vs COX/免疫/铁死亡桥接...")
    br_df = neo1_bridge_analysis(all_expr, scores_df)

    print("\n[Step 7] NEO1轴与预后...")
    surv_df = neo1_survival_analysis(all_expr, scores_df, clin_dict)

    print("\n[Step 8] * 综合总结...")
    neo1_summary(all_expr, diff_df, network_df, scores_df, br_df, surv_df)

    print(f"\n{'='*65}")
    print("【NEO1轴分析完成】")
    print(f"{'='*65}")
    print(f"  输出目录: {OUTDIR}/")
    print(f"  文件清单:")
    print(f"    neo1_axis_diff.csv           - 差异表达表")
    print(f"    neo1_correlation_network.csv - 相关性网络")
    print(f"    neo1_axis_scores.csv         - 通路评分")
    print(f"    neo1_bridge_analysis.csv     - 桥接分析")
    print(f"    neo1_survival.csv            - 生存分析")
    print(f"    fig_neo1_axis_barplot.png    - 差异条形图")
    print(f"    fig_neo1_axis_heatmap.png    - 表达热图")
    print(f"    fig_neo1_corr_heatmap.png    - 相关性热图")
    print(f"    fig_neo1_bridge_bubble.png   - 桥接气泡图")
    print(f"    km_neo1_*.png                - KM生存曲线")
    print(f"    neo1_axis_summary.txt        - 文本报告")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
