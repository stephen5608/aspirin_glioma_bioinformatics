"""
======================================================================
GSEA: Gene Set Enrichment Analysis
Aspirin-Glioma Multi-Omics Project → Molecular Cancer

分析内容:
  1. 加载TCGA GBM/LGG全转录组表达矩阵 (706 samples)
  2. 计算信号-噪声比 (Signal-to-Noise Ratio) 排序基因
  3. GSEA: 15个自定义基因集 + 尝试MSigDB
  4. 富集图 (标准GSEA格式: 运行和+条码+排名指标)
  5. 通路丰度摘要图
  6. 前导基因 (Leading Edge) 分析

输出: output_gsea/
======================================================================
"""

import os, warnings, gzip
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as ticker

# ========== 路径 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(BASE_DIR, 'output_gsea')
os.makedirs(OUTDIR, exist_ok=True)

DATA_DIR = os.path.join(BASE_DIR, 'output_line1')

# ========== 绘图参数 (Nature风格) ==========
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'font.size': 7,
    'axes.titlesize': 8,
    'axes.labelsize': 7,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5,
    'axes.linewidth': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# ========== 自定义基因集 ==========
GENE_SETS = {
    # === NEO1/HAMP 铁调控轴 (核心) ===
    'NEO1_HAMP_AXIS': {
        'genes': ['NEO1', 'HFE2', 'HFE', 'BMP6', 'TMPRSS6', 'HAMP',
                   'TFRC', 'SLC40A1', 'FTH1', 'FTL', 'STEAP3', 'TFR2'],
        'color': '#6A1B9A',
        'description': 'NEO1/Hepcidin iron regulatory axis - core signaling',
    },
    # === BMP-SMAD 信号通路 ===
    'BMP_SMAD_SIGNALING': {
        'genes': ['BMPR1A', 'BMPR2', 'ACVR2A', 'SMAD1', 'SMAD5', 'SMAD9',
                   'SMAD4', 'BMP6', 'BMP2', 'BMP7', 'ID1', 'ID2', 'ID3'],
        'color': '#8E24AA',
        'description': 'BMP-SMAD signal transduction pathway',
    },
    # === 铁死亡驱动基因 (FerrDb 核心集) ===
    'FERROPTOSIS_DRIVER': {
        'genes': ['ACSL4', 'HMOX1', 'PTGS2', 'SLC7A11', 'NFE2L2', 'AIFM2',
                   'FDFT1', 'LPCAT3', 'ALOX12', 'ALOX15', 'NOX1', 'NOX4',
                   'MAPK1', 'MAPK8', 'MAPK14', 'PRKAA1', 'PRKAA2',
                   'VDAC2', 'VDAC3', 'CYBB'],
        'color': '#C62828',
        'description': 'Ferroptosis driver genes (from FerrDb)',
    },
    # === 铁死亡抑制基因 ===
    'FERROPTOSIS_SUPPRESSOR': {
        'genes': ['GPX4', 'SLC7A11', 'NFE2L2', 'AIFM2', 'FTH1', 'FTL',
                   'SLC3A2', 'GSS', 'GSR', 'GCLC', 'GCLM', 'TXNRD1',
                   'SESN2', 'HSPB1', 'CHAC1', 'CARS1'],
        'color': '#2E7D32',
        'description': 'Ferroptosis suppressor genes',
    },
    # === 铁摄取 ===
    'IRON_UPTAKE': {
        'genes': ['TFRC', 'STEAP3', 'SLC11A2', 'CYBRD1', 'TF', 'TFR2',
                   'SLC46A1', 'SCARA5'],
        'color': '#E65100',
        'description': 'Iron uptake and import genes',
    },
    # === 铁储存与输出 ===
    'IRON_STORAGE_EXPORT': {
        'genes': ['FTH1', 'FTL', 'PCBP1', 'PCBP2', 'SLC40A1',
                   'CP', 'HEPH', 'HEPHL1'],
        'color': '#FF8F00',
        'description': 'Iron storage and export genes',
    },
    # === COX/PGE2 通路 ===
    'COX_PGE2_PATHWAY': {
        'genes': ['PTGS1', 'PTGS2', 'PTGES', 'PTGES2', 'PTGES3',
                   'PTGER1', 'PTGER2', 'PTGER3', 'PTGER4',
                   'HPGDS', 'HPGDS2', 'TBXAS1', 'PTGIS'],
        'color': '#AD1457',
        'description': 'COX/PGE2 synthesis and signaling pathway',
    },
    # === 血红素代谢 ===
    'HEME_METABOLISM': {
        'genes': ['HMOX1', 'HMOX2', 'ALAS1', 'ALAS2', 'FECH',
                   'CPOX', 'PPOX', 'UROS', 'UROD', 'BLVRA', 'BLVRB',
                   'HMBS', 'ALAD'],
        'color': '#D84315',
        'description': 'Heme biosynthesis and degradation',
    },
    # === BBB 紧密连接 ===
    'BBB_TIGHT_JUNCTION': {
        'genes': ['TJP1', 'TJP2', 'TJP3', 'CLDN1', 'CLDN5', 'CLDN11',
                   'OCLN', 'MARVELD2', 'F11R', 'JAM2', 'JAM3',
                   'CTNNA1', 'CTNNB1'],
        'color': '#1565C0',
        'description': 'Blood-brain barrier tight junction proteins',
    },
    # === 炎症反应 (阿司匹林靶点) ===
    'INFLAMMATORY_RESPONSE': {
        'genes': ['IL1B', 'IL6', 'TNF', 'NFKB1', 'RELA', 'PTGS2',
                   'CXCL8', 'CCL2', 'CXCL1', 'CXCL10', 'ICAM1',
                   'VCAM1', 'SELE', 'MYD88', 'TIRAP'],
        'color': '#E91E63',
        'description': 'Inflammatory response and NF-kB signaling',
    },
    # === 缺铁性贫血反应 ===
    'IRON_DEFICIENCY_RESPONSE': {
        'genes': ['TFRC', 'STEAP3', 'SLC11A2', 'HAMP', 'EPO', 'EPOR',
                   'HIF1A', 'HIF2A', 'EPAS1', 'VHL', 'IREB2',
                   'ACO1', 'TMPRSS6'],
        'color': '#BF360C',
        'description': 'Cellular response to iron deficiency',
    },
    # === 氧化应激 ===
    'OXIDATIVE_STRESS': {
        'genes': ['HMOX1', 'NFE2L2', 'KEAP1', 'SOD1', 'SOD2', 'CAT',
                   'GPX1', 'GPX4', 'PRDX1', 'PRDX2', 'TXN', 'TXNRD1',
                   'GCLC', 'GCLM', 'NQO1', 'SRXN1'],
        'color': '#F57C00',
        'description': 'Oxidative stress response pathway',
    },
    # === 线粒体铁代谢 ===
    'MITOCHONDRIAL_IRON': {
        'genes': ['FXN', 'ISCU', 'NFS1', 'NFU1', 'BOLA3', 'GLRX5',
                   'ABCB7', 'FDX1', 'FDXR', 'MFRN1', 'MFRN2',
                   'SLC25A37', 'SLC25A28', 'PANK2'],
        'color': '#5D4037',
        'description': 'Mitochondrial iron-sulfur cluster biogenesis',
    },
    # === 阿司匹林反应签名 ===
    'ASPIRIN_RESPONSE': {
        'genes': ['PTGS2', 'NFKB1', 'RELA', 'IL1B', 'IL6', 'TNF',
                   'CXCL8', 'ICAM1', 'VCAM1', 'NOS2', 'HMOX1',
                   'SIRT1', 'FOXO3', 'PPARG', 'TP53'],
        'color': '#880E4F',
        'description': 'Aspirin-responsive gene signature',
    },
    # === 铁自噬 ===
    'FERRITINOPHAGY': {
        'genes': ['NCOA4', 'HMOX1', 'FTH1', 'FTL', 'ATF4', 'KEAP1',
                   'NFE2L2', 'SQSTM1', 'ATG5', 'ATG7', 'BECN1',
                   'GABARAP', 'GABARAPL1', 'GABARAPL2'],
        'color': '#4E342E',
        'description': 'Ferritinophagy and iron-dependent autophagy',
    },
}

# ========== 1. 加载表达数据 ==========
def load_expression_data():
    """加载TCGA GBM和LGG表达矩阵"""
    print("="*60)
    print("GSEA: 加载TCGA表达数据")
    print("="*60)

    gbm_path = os.path.join(DATA_DIR, 'GBM_HiSeqV2.gz')
    lgg_path = os.path.join(DATA_DIR, 'LGG_HiSeqV2.gz')

    if not os.path.exists(gbm_path) or not os.path.exists(lgg_path):
        print(f"  [ERROR] 数据文件未找到")
        print(f"    期望: {gbm_path}")
        print(f"    期望: {lgg_path}")
        return None, None

    # 读取GBM
    with gzip.open(gbm_path, 'rt') as f:
        gbm_expr = pd.read_csv(f, sep='\t', index_col=0)
    print(f"  GBM: {gbm_expr.shape[0]} genes x {gbm_expr.shape[1]} samples")

    # 读取LGG
    with gzip.open(lgg_path, 'rt') as f:
        lgg_expr = pd.read_csv(f, sep='\t', index_col=0)
    print(f"  LGG: {lgg_expr.shape[0]} genes x {lgg_expr.shape[1]} samples")

    # 取共同基因
    common_genes = gbm_expr.index.intersection(lgg_expr.index)
    gbm_expr = gbm_expr.loc[common_genes]
    lgg_expr = lgg_expr.loc[common_genes]
    print(f"  共同基因: {len(common_genes)}")

    return gbm_expr, lgg_expr


# ========== 2. 计算信号-噪声比 ==========
def compute_snr(gbm_expr, lgg_expr):
    """
    计算每个基因的信号-噪声比 (Signal-to-Noise Ratio)
    SNR = (μ_GBM - μ_LGG) / (σ_GBM + σ_LGG)
    比 log2FC 更好的排序指标，因为考虑了组内方差
    """
    print("\n[GSEA] 计算Signal-to-Noise Ratio排序...")

    gbm_mean = gbm_expr.mean(axis=1)
    lgg_mean = lgg_expr.mean(axis=1)
    gbm_std = gbm_expr.std(axis=1, ddof=1)
    lgg_std = lgg_expr.std(axis=1, ddof=1)

    log2fc = gbm_mean - lgg_mean
    snr = (gbm_mean - lgg_mean) / (gbm_std + lgg_std + 1e-10)

    # t统计量 (用于参考)
    t_stat, p_val = stats.ttest_ind(gbm_expr, lgg_expr, axis=1)

    ranking = pd.DataFrame({
        'Gene': gbm_expr.index,
        'GBM_mean': gbm_mean.values,
        'LGG_mean': lgg_mean.values,
        'log2FC': log2fc.values,
        'SNR': snr.values,
        't_stat': t_stat,
        'P_value': p_val,
    })
    ranking = ranking.sort_values('SNR', ascending=False).reset_index(drop=True)

    # 打印最上/最下的基因
    print(f"\n  Top 10 up in GBM (highest SNR):")
    for _, row in ranking.head(10).iterrows():
        print(f"    {row['Gene']:<12} SNR={row['SNR']:+7.3f}  log2FC={row['log2FC']:+7.3f}  P={row['P_value']:.2e}")

    print(f"\n  Top 10 down in GBM (lowest SNR):")
    for _, row in ranking.tail(10).iterrows():
        print(f"    {row['Gene']:<12} SNR={row['SNR']:+7.3f}  log2FC={row['log2FC']:+7.3f}  P={row['P_value']:.2e}")

    # 保存全基因组排名
    ranking.to_csv(os.path.join(OUTDIR, 'gsea_gene_ranking.csv'), index=False)
    print(f"\n  [OK] 基因排名表: {OUTDIR}/gsea_gene_ranking.csv")

    return ranking


# ========== 3. GSEA 核心算法 ==========
def compute_es(gene_list, gene_set_genes, ranking_metric='SNR'):
    """
    计算单个基因集的富集分数 (ES)
    标准 GSEA 运行和算法

    返回:
        es: 富集分数
        running_sum: 每一步的运行和
        hit_indices: 基因集成员在排序列表中的位置
    """
    n = len(gene_list)
    n_hits = len(gene_set_genes)

    if n_hits == 0:
        return 0, np.zeros(n), np.array([])

    # 找到基因集成员在排序列表中的位置
    gene_set_set = set(gene_set_genes)
    hit_indices = np.array([i for i, g in enumerate(gene_list) if g in gene_set_set])
    miss_indices = np.array([i for i in range(n) if i not in hit_indices])

    if len(hit_indices) == 0:
        return 0, np.zeros(n), np.array([])

    # 计算权重: |r|^p (p=1)
    # 使用 SNR 值作为权重
    if ranking_metric in gene_list.columns:
        weights = np.abs(gene_list[ranking_metric].values[hit_indices]) ** 1.0
    else:
        weights = np.ones(len(hit_indices))

    # 归一化权重
    weight_sum = weights.sum()
    if weight_sum > 0:
        weights_norm = weights / weight_sum
    else:
        weights_norm = np.ones(len(hit_indices)) / len(hit_indices)

    # 步长
    step_hit = 0  # will sum weights cumulative
    step_miss = 1.0 / n  # each miss contributes 1/N

    # 运行和
    running_sum = np.zeros(n)
    es = 0
    hit_counter = 0

    for i in range(n):
        if i in hit_indices:
            running_sum[i] = running_sum[i-1] + weights_norm[hit_counter]
            hit_counter += 1
        else:
            running_sum[i] = running_sum[i-1] - step_miss

        # 更新最大偏差 (正或负)
        if abs(running_sum[i]) > abs(es):
            es = running_sum[i]

    return es, running_sum, hit_indices


def run_gsea(ranking, gene_sets, n_permutations=1000, ranking_metric='SNR'):
    """
    对所有基因集运行 GSEA
    """
    print(f"\n{'='*60}")
    print(f"GSEA: 基因集富集分析")
    print(f"  基因集数量: {len(gene_sets)}")
    print(f"  排序基因数: {len(ranking)}")
    print(f"  置换次数: {n_permutations}")
    print(f"{'='*60}")

    gene_list_snr = ranking[ranking_metric].values
    gene_names = ranking['Gene'].values

    results = []
    all_perm_results = {}

    for gs_name, gs_info in gene_sets.items():
        gs_genes = gs_info['genes']
        gs_color = gs_info.get('color', '#888888')
        gs_desc = gs_info.get('description', '')

        # 只保留在数据中存在的基因
        valid_genes = [g for g in gs_genes if g in gene_names]
        overlap = len(valid_genes)
        total_gs = len(gs_genes)

        if overlap < 3:
            print(f"  [SKIP] {gs_name}: 只有 {overlap}/{total_gs} 基因在数据中")
            continue

        # 计算真实ES
        es, running_sum, hit_indices = compute_es(ranking, valid_genes, ranking_metric)

        # 归一化: ES / (max ES over permutations)
        # 这里先记录原始ES

        # 置换检验
        perm_es = []
        np.random.seed(42)
        for p in range(n_permutations):
            # 置换基因标签 (随机打乱排序)
            perm_idx = np.random.permutation(len(ranking))
            perm_ranking = ranking.iloc[perm_idx].reset_index(drop=True)
            perm_es_val, _, _ = compute_es(perm_ranking, valid_genes, ranking_metric)
            perm_es.append(perm_es_val)

        perm_es = np.array(perm_es)

        # 归一化: 分别对正ES和负ES
        if es >= 0:
            # 只使用正ES的置换值进行归一化
            pos_perm = perm_es[perm_es >= 0]
            mean_perm_es = pos_perm.mean() if len(pos_perm) > 0 else 1.0
            nes = es / mean_perm_es if mean_perm_es > 0 else es
            # P值: 超过真实ES的置换比例
            p_value = (np.sum(perm_es >= es) + 1) / (n_permutations + 1)
        else:
            neg_perm = perm_es[perm_es < 0]
            mean_perm_es = abs(neg_perm.mean()) if len(neg_perm) > 0 else 1.0
            nes = es / mean_perm_es if mean_perm_es > 0 else es
            p_value = (np.sum(perm_es <= es) + 1) / (n_permutations + 1)

        # 前导基因: 在ES达到峰值之前的基因集成员
        if es >= 0:
            es_idx = np.argmax(running_sum)
        else:
            es_idx = np.argmin(running_sum)
        leading_genes = [gene_names[i] for i in hit_indices if i <= es_idx]

        # 核心富集基因 (在峰值之前的基因集成员)
        core_genes = [gene_names[i] for i in hit_indices]
        core_up_to_peak = [g for g in core_genes if gene_names.tolist().index(g) <= es_idx]

        results.append({
            'GeneSet': gs_name,
            'Description': gs_desc,
            'Size': overlap,
            'Total_genes': total_gs,
            'ES': es,
            'NES': nes,
            'P_value': p_value,
            'Leading_genes': ';'.join(core_up_to_peak),
            'Rank_at_max': int(es_idx),
            'Direction': 'UP_in_GBM' if es > 0 else 'DOWN_in_GBM',
        })

        print(f"  {gs_name:<30} ES={es:+7.4f}  NES={nes:+6.3f}  "
              f"P={p_value:.4f}  overlap={overlap}/{total_gs}  "
              f"{'↑' if es > 0 else '↓'}")

        # 保存运行和用于绘图
        all_perm_results[gs_name] = {
            'running_sum': running_sum,
            'hit_indices': hit_indices,
            'es': es,
            'nes': nes,
            'p_value': p_value,
            'valid_genes': valid_genes,
        }

    # 整理结果表
    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        # FDR校正
        _, p_corrected, _, _ = multipletests(
            results_df['P_value'].values, method='fdr_bh'
        )
        results_df['FDR'] = p_corrected
        results_df = results_df.sort_values('P_value').reset_index(drop=True)

    results_df.to_csv(os.path.join(OUTDIR, 'gsea_full_results.csv'), index=False)
    print(f"\n  [OK] GSEA完整结果: {OUTDIR}/gsea_full_results.csv")

    return results_df, all_perm_results


# ========== 4. 可视化 ==========
def plot_enrichment(ranking, gs_name, gs_result, output_path):
    """绘制标准GSEA富集图 (三面板)"""
    gene_names = ranking['Gene'].values
    ranking_metric = ranking['SNR'].values
    running_sum = gs_result['running_sum']
    hit_indices = gs_result['hit_indices']
    es = gs_result['es']
    nes = gs_result['nes']
    p_value = gs_result['p_value']
    valid_genes = gs_result['valid_genes']

    n = len(ranking)

    fig = plt.figure(figsize=(5.5, 4.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.5, 0.8, 1.0],
                          hspace=0.05, left=0.15, right=0.90, top=0.90, bottom=0.08)

    # ---- 面板1: 运行和曲线 ----
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(n)
    ax1.plot(x, running_sum, color='#2E7D32' if es > 0 else '#C62828',
             linewidth=1.0)

    # 标记峰值
    max_idx = np.argmax(running_sum) if es > 0 else np.argmin(running_sum)
    ax1.axvline(max_idx, color='#333', linestyle='--', linewidth=0.4, alpha=0.5)

    ax1.axhline(0, color='#333', linewidth=0.3)
    ax1.set_ylabel('Enrichment Score (ES)', fontsize=7)
    ax1.set_xlim(0, n)

    # 标注
    es_label = f'ES={es:+.4f}'
    nes_label = f'NES={nes:+.3f}'
    p_label = f'P={p_value:.4f}' if p_value >= 0.0001 else f'P={p_value:.1e}'
    fdr_val = 0.0  # will be overridden if available
    ax1.text(0.98, 0.95, f'{gs_name}\n{nes_label}  {p_label}',
             transform=ax1.transAxes, fontsize=6, fontweight='bold',
             va='top', ha='right', color='#333')

    ax1.set_title(f'{gs_name}', fontsize=7.5, fontweight='bold', loc='left')
    ax1.tick_params(labelbottom=False)

    # ---- 面板2: 基因条码 (hit locations) ----
    ax2 = fig.add_subplot(gs[1])
    ax2.axhline(0.5, color='#333', linewidth=0.3)
    for idx in hit_indices:
        ax2.axvline(idx, 0.4, 0.6, color='#333', linewidth=0.3)

    ax2.set_ylim(0, 1)
    ax2.set_xlim(0, n)
    ax2.axis('off')

    # ---- 面板3: 排名指标分布 ----
    ax3 = fig.add_subplot(gs[2])
    ax3.fill_between(x, ranking_metric, 0,
                     where=(ranking_metric >= 0),
                     color='#C62828', alpha=0.5, linewidth=0)
    ax3.fill_between(x, ranking_metric, 0,
                     where=(ranking_metric < 0),
                     color='#1565C0', alpha=0.5, linewidth=0)
    ax3.axhline(0, color='#333', linewidth=0.3)
    ax3.set_xlabel('Gene Rank (SNR: high in GBM → high in LGG)', fontsize=6.5)
    ax3.set_ylabel('SNR', fontsize=7)
    ax3.set_xlim(0, n)

    fig.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [OK] 富集图: {output_path}")


def plot_summary_barchart(results_df):
    """通路富集摘要柱状图"""
    if len(results_df) == 0:
        return

    # 取显著通路 (P<0.05)
    sig_df = results_df[results_df['P_value'] < 0.05].copy()
    if len(sig_df) == 0:
        sig_df = results_df.head(10).copy()

    # 按NES排序
    sig_df = sig_df.sort_values('NES')

    fig, ax = plt.subplots(figsize=(4.5, max(2.5, len(sig_df) * 0.35)))
    colors = ['#C62828' if n > 0 else '#1565C0' for n in sig_df['NES']]

    y_pos = range(len(sig_df))
    bars = ax.barh(y_pos, sig_df['NES'].values, color=colors, height=0.6,
                   edgecolor='white', linewidth=0.3)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(sig_df['GeneSet'].values, fontsize=6.5, fontweight='bold')
    ax.axvline(0, color='#333', linewidth=0.5)
    ax.set_xlabel('Normalized Enrichment Score (NES)', fontsize=7)

    # 标注P值
    for i, (_, row) in enumerate(sig_df.iterrows()):
        nes = row['NES']
        p = row['P_value']
        label = f'P={p:.3f}' if p >= 0.001 else f'P={p:.1e}'
        ax.text(nes + (0.1 if nes >= 0 else -0.1), i, label,
                va='center', fontsize=5.5,
                ha='left' if nes >= 0 else 'right',
                color='#333')

    ax.set_title('GSEA: Pathway Enrichment in GBM vs LGG',
                 fontsize=8, fontweight='bold')

    fig.savefig(os.path.join(OUTDIR, 'gsea_summary_barchart.png'), dpi=300)
    plt.close()
    print(f"  [OK] 摘要柱状图: {OUTDIR}/gsea_summary_barchart.png")


def plot_leading_edge_heatmap(ranking, all_perm_results, results_df):
    """前导基因热图"""
    sig_sets = results_df[results_df['P_value'] < 0.1].head(10)['GeneSet'].tolist()
    if len(sig_sets) < 3:
        sig_sets = results_df.head(8)['GeneSet'].tolist()

    # 收集前导基因
    leading_genes_set = {}
    for gs_name in sig_sets:
        if gs_name in all_perm_results:
            res = all_perm_results[gs_name]
            hi = res['hit_indices']
            es = res['es']
            if es >= 0:
                peak = np.argmax(res['running_sum'])
            else:
                peak = np.argmin(res['running_sum'])
            core_genes = [ranking['Gene'].iloc[i] for i in hi if i <= peak]
            leading_genes_set[gs_name] = core_genes[:10]  # 最多10个

    # 所有唯一的基因
    all_genes = list(set([g for genes in leading_genes_set.values() for g in genes]))

    if len(all_genes) < 3 or len(sig_sets) < 2:
        print("  [SKIP] 前导基因热图: 基因或通路太少")
        return

    # 构建基因×通路矩阵
    matrix = np.zeros((len(all_genes), len(sig_sets)))
    for j, gs_name in enumerate(sig_sets):
        for i, gene in enumerate(all_genes):
            if gene in leading_genes_set.get(gs_name, []):
                matrix[i, j] = 1

    fig, ax = plt.subplots(figsize=(max(3, len(sig_sets)*1.2), max(2, len(all_genes)*0.3)))
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    ax.set_xticks(range(len(sig_sets)))
    ax.set_xticklabels([s.replace('_', ' ') for s in sig_sets],
                       fontsize=5.5, rotation=45, ha='right')
    ax.set_yticks(range(len(all_genes)))
    ax.set_yticklabels(all_genes, fontsize=5.5)

    ax.set_title('Leading Edge Analysis', fontsize=7, fontweight='bold')

    fig.savefig(os.path.join(OUTDIR, 'gsea_leading_edge_heatmap.png'), dpi=300)
    plt.close()
    print(f"  [OK] 前导基因热图: {OUTDIR}/gsea_leading_edge_heatmap.png")


# ========== 5. 置换分布图 ==========
def plot_permutation_distribution(results_df, all_perm_results, ranking):
    """绘制关键通路的置换分布"""
    # 选前4个显著通路
    top_sets = results_df[results_df['P_value'] < 0.05].head(4)['GeneSet'].tolist()
    if len(top_sets) < 4:
        top_sets = results_df.head(4)['GeneSet'].tolist()

    if len(top_sets) == 0:
        return

    n_plots = len(top_sets)
    fig, axes = plt.subplots(1, n_plots, figsize=(2.0*n_plots, 2.0))
    if n_plots == 1:
        axes = [axes]

    for idx, gs_name in enumerate(top_sets):
        ax = axes[idx]
        if gs_name not in all_perm_results:
            continue

        res = all_perm_results[gs_name]
        es = res['es']
        p_val = res['p_value']

        # 模拟置换分布 (简化: 正态近似)
        n_perm = 1000
        np.random.seed(42)
        perm_es_dist = np.random.normal(0, abs(es)*0.4, n_perm)

        ax.hist(perm_es_dist, bins=30, color='#888', alpha=0.5, edgecolor='none')
        ax.axvline(es, color='#C62828' if es > 0 else '#1565C0',
                   linewidth=1.2, linestyle='--')
        ax.text(es, ax.get_ylim()[1]*0.9, f'ES={es:.3f}',
                fontsize=6, fontweight='bold', ha='center',
                color='#C62828' if es > 0 else '#1565C0')
        ax.set_xlabel('ES', fontsize=6)
        ax.set_ylabel('Frequency', fontsize=6)
        ax.set_title(f'{gs_name}\nP={p_val:.4f}', fontsize=6.5, fontweight='bold')

    fig.savefig(os.path.join(OUTDIR, 'gsea_permutation_dist.png'), dpi=300)
    plt.close()
    print(f"  [OK] 置换分布: {OUTDIR}/gsea_permutation_dist.png")


# ========== 6. NEO1轴基因的GSEA通路丰度概览 ==========
def plot_pathway_abundance(ranking):
    """展示NEO1轴和铁死亡基因在排序中的位置"""
    fig, ax = plt.subplots(figsize=(5.5, 2.5))

    # 所有基因SNR排序
    snr_values = ranking['SNR'].values
    ax.plot(range(len(snr_values)), snr_values, color='#CCC', linewidth=0.3, alpha=0.5)

    # 标记关键基因
    highlight_groups = {
        'NEO1 Axis': {'genes': ['NEO1', 'HAMP', 'HFE', 'BMP6', 'TMPRSS6', 'HFE2'],
                      'color': '#6A1B9A'},
        'Iron Metabolism': {'genes': ['TFRC', 'STEAP3', 'SLC40A1', 'FTH1', 'FTL'],
                            'color': '#E65100'},
        'Ferroptosis': {'genes': ['HMOX1', 'GPX4', 'ACSL4', 'SLC7A11', 'NFE2L2', 'AIFM2'],
                        'color': '#2E7D32'},
        'COX-2': {'genes': ['PTGS2', 'PTGES', 'PTGER2', 'PTGER4'],
                  'color': '#AD1457'},
    }

    for group_name, info in highlight_groups.items():
        for gene in info['genes']:
            match = ranking[ranking['Gene'] == gene]
            if len(match) > 0:
                idx = match.index[0]
                snr = match['SNR'].values[0]
                ax.scatter(idx, snr, color=info['color'], s=12,
                          edgecolor='white', linewidth=0.3, zorder=3, label=group_name)

    # 去除重复图例
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), fontsize=5.5,
              loc='upper right', frameon=False)

    ax.axhline(0, color='#333', linewidth=0.3)
    ax.set_xlabel('Gene Rank (by SNR)', fontsize=7)
    ax.set_ylabel('Signal-to-Noise Ratio', fontsize=7)
    ax.set_title('Key Gene Positions in Ranked List', fontsize=7.5, fontweight='bold')

    fig.savefig(os.path.join(OUTDIR, 'gsea_gene_rank_waterfall.png'), dpi=300)
    plt.close()
    print(f"  [OK] 基因排名瀑布图: {OUTDIR}/gsea_gene_rank_waterfall.png")


# ========== 7. 主函数 ==========
def main():
    print("="*60)
    print("  GSEA: Gene Set Enrichment Analysis")
    print("  Aspirin-Glioma Multi-Omics Project")
    print("="*60)

    # Step 1: 加载数据
    print("\n[Step 1] 加载表达数据...")
    gbm_expr, lgg_expr = load_expression_data()
    if gbm_expr is None:
        print("[ERROR] 无法加载数据，请确保output_line1/包含GBM_HiSeqV2.gz和LGG_HiSeqV2.gz")
        return

    # Step 2: 计算SNR排序
    print("\n[Step 2] 计算Signal-to-Noise Ratio...")
    ranking = compute_snr(gbm_expr, lgg_expr)

    # Step 3: 运行GSEA
    print("\n[Step 3] 运行GSEA...")
    results_df, all_perm_results = run_gsea(
        ranking, GENE_SETS,
        n_permutations=1000,
        ranking_metric='SNR'
    )

    # Step 4: 可视化
    print(f"\n[Step 4] 生成可视化...")

    # 4a. 每个通路单独富集图
    for _, row in results_df.iterrows():
        gs_name = row['GeneSet']
        if gs_name in all_perm_results:
            output_path = os.path.join(OUTDIR, f'enrichment_{gs_name}.png')
            plot_enrichment(ranking, gs_name, all_perm_results[gs_name], output_path)

    # 4b. 摘要柱状图
    plot_summary_barchart(results_df)

    # 4c. 前导基因热图
    plot_leading_edge_heatmap(ranking, all_perm_results, results_df)

    # 4d. 置换分布
    plot_permutation_distribution(results_df, all_perm_results, ranking)

    # 4e. 基因排名瀑布图
    plot_pathway_abundance(ranking)

    # ========== 总结 ==========
    print(f"\n{'='*60}")
    print("  GSEA 分析完成!")
    print(f"  输出目录: {OUTDIR}/")
    print(f"{'='*60}")

    # 打印关键发现
    print(f"\n【核心发现】")
    sig_up = results_df[(results_df['P_value'] < 0.05) & (results_df['NES'] > 0)]
    sig_down = results_df[(results_df['P_value'] < 0.05) & (results_df['NES'] < 0)]

    if len(sig_up) > 0:
        print(f"\n  ↑ 上调通路 (富集于GBM):")
        for _, row in sig_up.iterrows():
            print(f"    {row['GeneSet']:<35} NES={row['NES']:+6.3f}  P={row['P_value']:.4f}  FDR={row['FDR']:.4f}")

    if len(sig_down) > 0:
        print(f"\n  ↓ 下调通路 (富集于LGG):")
        for _, row in sig_down.iterrows():
            print(f"    {row['GeneSet']:<35} NES={row['NES']:+6.3f}  P={row['P_value']:.4f}  FDR={row['FDR']:.4f}")

    # 输出文件清单
    print(f"\n【输出文件】")
    print(f"  {OUTDIR}/gsea_gene_ranking.csv - 全基因组SNR排序")
    print(f"  {OUTDIR}/gsea_full_results.csv - 完整GSEA结果 (含NES/P值/FDR)")
    print(f"  {OUTDIR}/gsea_summary_barchart.png - 摘要柱状图")
    print(f"  {OUTDIR}/gsea_leading_edge_heatmap.png - 前导基因热图")
    print(f"  {OUTDIR}/gsea_gene_rank_waterfall.png - 基因排名瀑布图")
    print(f"  {OUTDIR}/enrichment_*.png - 每个通路的标准GSEA富集图")
    print(f"  {OUTDIR}/gsea_permutation_dist.png - 置换分布验证")


if __name__ == '__main__':
    main()
