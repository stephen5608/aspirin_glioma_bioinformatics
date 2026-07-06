"""
======================================================================
线3: 方案一增强版 — COX-2/PGE2通路全基因组系统分析
======================================================================
在line1基础上扩展分析:
  1. PTGS2/PTGES/PTGER1-4在WHO分级中的表达谱
  2. 分子亚型(Classical/Mesenchymal/Proneural/Neural)分层
  3. IDH1/IDH2突变状态关联
  4. COX通路基因集联合风险评分与生存
  5. 高精度免疫微环境分解（T细胞亚群、巨噬细胞极化、MDSC）
  6. 多基因Cox回归与列线图

数据来源: TCGA-GBM + TCGA-LGG (UCSC Xena)

使用方法:
  python line3_cox_pathway_comprehensive.py

依赖:
  pip install pandas numpy scipy matplotlib seaborn scikit-learn lifelines requests
======================================================================
"""

import os, warnings, requests, gzip, io
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, kruskal, pearsonr
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

# =========================
# 0. 全局设置
# =========================
OUTDIR = "output_line3"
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
    'Grade II': '#4A90D9', 'Grade III': '#FF9800', 'Grade IV': '#E53935',
    'Classical': '#2196F3', 'Mesenchymal': '#FF5722', 'Proneural': '#4CAF50', 'Neural': '#9C27B0',
    'IDH_mut': '#4CAF50', 'IDH_wt': '#E53935',
    'High': '#E53935', 'Low': '#4A90D9',
    'CD8+ T': '#E91E63', 'CD4+ T': '#2196F3', 'Macrophage': '#FF9800',
    'MDSC': '#9C27B0', 'Neutrophil': '#00BCD4',
}

# =========================
# 1. 数据加载（复用线1数据，避免重复下载）
# =========================
def find_and_load_data():
    """查找线1下载的数据"""
    search_dirs = [
        "output_line1",
        "../output_line1",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_line1"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "../output_line1"),
    ]
    data_dir = None
    for d in search_dirs:
        d = os.path.abspath(d)
        gbm_f = os.path.join(d, "GBM_HiSeqV2.gz")
        lgg_f = os.path.join(d, "LGG_HiSeqV2.gz")
        if os.path.exists(gbm_f) and os.path.exists(lgg_f):
            data_dir = d
            break

    if data_dir is None:
        # 尝试直接从当前目录找
        for prefix in ['GBM_HiSeqV2.gz', 'LGG_HiSeqV2.gz']:
            if os.path.exists(prefix):
                data_dir = "."
                break

    if data_dir is None:
        print("[!] 未找到TCGA数据，请先运行line1下载数据")
        print("[*] 尝试在线下载...")
        data_dir = OUTDIR
        # 简单下载函数
        def dl(url, fn):
            fp = os.path.join(data_dir, fn)
            if not os.path.exists(fp):
                print(f"    下载 {fn}...")
                r = requests.get(url, timeout=300)
                with open(fp, 'wb') as f:
                    f.write(r.content)
            return fp
        for name, url in [
            ("GBM", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/HiSeqV2.gz"),
            ("LGG", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/HiSeqV2.gz"),
        ]:
            dl(url, f"{name}_HiSeqV2.gz")
        for name, url in [
            ("GBM", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/GBM_clinicalMatrix"),
            ("LGG", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/LGG_clinicalMatrix"),
        ]:
            dl(url, f"{name}_clinicalMatrix.tsv")

    expr_dict = {}
    for cohort in ['GBM', 'LGG']:
        fp = os.path.join(data_dir, f"{cohort}_HiSeqV2.gz")
        expr_dict[cohort] = pd.read_csv(fp, sep='\t', compression='gzip', index_col=0)
        print(f"  {cohort}: {expr_dict[cohort].shape[0]} genes x {expr_dict[cohort].shape[1]} samples")

    clin_dict = {}
    for cohort in ['GBM', 'LGG']:
        fp = os.path.join(data_dir, f"{cohort}_clinicalMatrix.tsv")
        clin_dict[cohort] = pd.read_csv(fp, sep='\t', index_col=0)
        print(f"  {cohort} clinical: {clin_dict[cohort].shape[0]} x {clin_dict[cohort].shape[1]} vars")

    return expr_dict, clin_dict


# =========================
# 2. COX通路基因表达 vs WHO分级
# =========================
def analyze_cox_by_grade(expr_dict, clin_dict):
    """
    PTGS2/PTGES/PTGER1-4在WHO分级中的表达
    注: GBM = Grade IV, LGG含Grade II + III
    """
    print("\n" + "="*60)
    print("2.1 COX通路基因在不同WHO分级中的表达")
    print("="*60)

    all_expr = pd.concat([expr_dict['GBM'], expr_dict['LGG']], axis=1)
    all_clin = pd.concat([clin_dict['GBM'], clin_dict['LGG']])

    # 尝试提取分级信息
    grade_cols = [c for c in all_clin.columns if 'grade' in c.lower() or 'who' in c.lower()
                  or 'tumor_grade' in c.lower() or 'neoplasm_histologic_grade' in c.lower()]

    print(f"  [临床] 可用分级相关字段: {grade_cols if grade_cols else '无'}")
    print(f"  [临床] 所有字段前10: {list(all_clin.columns)[:10]}")

    # 构建分级映射: GBM=Grade IV, LGG根据临床信息
    # 如果临床表没有具体Grade, 直接使用Cohort (GBM=Grade IV, LGG=Grade II/III混合)
    # 实际上TCGA-LGG临床表可以有 WHO grade
    all_clin['Cohort_Label'] = 'LGG'
    all_clin.loc[all_clin.index.isin(clin_dict['GBM'].index), 'Cohort_Label'] = 'GBM'

    # 尝试提取LGG中的分级信息
    grade_map = {}
    for idx in all_clin.index:
        if idx in clin_dict['GBM'].index:
            grade_map[idx] = 'Grade IV'
        else:
            grade_map[idx] = 'Grade II/III'  # 默认，后面尝试细分

    # 查找WHO grade列
    who_grade_col = None
    for col in all_clin.columns:
        col_lower = col.lower().replace('_', '')
        if 'whograde' in col_lower or 'who grade' in col_lower or 'tumorgrade' in col_lower or 'neoplasmhistologicgrade' in col_lower:
            who_grade_col = col
            break

    if who_grade_col:
        print(f"  找到WHO分级列: {who_grade_col}")
        for idx in all_clin.index:
            val = all_clin.loc[idx, who_grade_col]
            if pd.notna(val):
                val_str = str(val).strip()
                if '2' in val_str:
                    grade_map[idx] = 'Grade II'
                elif '3' in val_str:
                    grade_map[idx] = 'Grade III'
                elif '4' in val_str or 'GBM' in val_str.upper():
                    grade_map[idx] = 'Grade IV'
                elif 'g2' in val_str.lower():
                    grade_map[idx] = 'Grade II'
                elif 'g3' in val_str.lower():
                    grade_map[idx] = 'Grade III'
    else:
        print("  [注意] 未找到WHO分级列，使用Cohort近似 (GBM=Grade IV, LGG=Grade II/III)")

    # 设置grade
    all_clin['Grade'] = all_clin.index.map(grade_map)

    # COX通路基因
    cox_genes = {
        'PTGS1 (COX-1)': 'PTGS1',
        'PTGS2 (COX-2)': 'PTGS2',
        'mPGES-1 (PTGES)': 'PTGES',
        'EP1 (PTGER1)': 'PTGER1',
        'EP2 (PTGER2)': 'PTGER2',
        'EP3 (PTGER3)': 'PTGER3',
        'EP4 (PTGER4)': 'PTGER4',
        '15-PGDH (HPGD)': 'HPGD',
    }

    available = [(label, gene) for label, gene in cox_genes.items() if gene in all_expr.index]

    # 构建长格式DataFrame
    rows = []
    for label, gene in available:
        common_s = [s for s in all_expr.columns if s in all_clin.index]
        for s in common_s:
            rows.append({
                'Sample': s,
                'Gene': label,
                'Expression': all_expr.loc[gene, s],
                'Grade': all_clin.loc[s, 'Grade'],
            })
    plot_df = pd.DataFrame(rows)

    grade_order = ['Grade II', 'Grade III', 'Grade IV']
    plot_df = plot_df[plot_df['Grade'].isin(grade_order)]

    print(f"\n  各分级样本数: {plot_df.groupby('Grade')['Sample'].nunique().to_dict()}")

    # 统计检验: Kruskal-Wallis (多组)
    for label, _ in available:
        sub = plot_df[plot_df['Gene'] == label]
        groups = [sub[sub['Grade'] == g]['Expression'].values for g in grade_order if g in sub['Grade'].values]
        if len(groups) >= 2 and all(len(g) > 3 for g in groups):
            h, p = kruskal(*groups)
            print(f"  {label}: Kruskal-Wallis P={p:.4e}")
            # 逐对Mann-Whitney
            if len(groups) == 3:
                u12, p12 = mannwhitneyu(groups[0], groups[1])
                u13, p13 = mannwhitneyu(groups[0], groups[2])
                u23, p23 = mannwhitneyu(groups[1], groups[2])
                print(f"    II vs III: P={p12:.4e}, II vs IV: P={p13:.4e}, III vs IV: P={p23:.4e}")

    # 分组箱线图
    n_genes = len(available)
    n_cols = min(4, n_genes)
    n_rows = int(np.ceil(n_genes / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5*n_cols, 3*n_rows))
    axes = axes.flatten() if n_genes > 1 else [axes]

    grade_palette = {'Grade II': COLORS['Grade II'], 'Grade III': COLORS['Grade III'], 'Grade IV': COLORS['Grade IV']}

    for i, (label, gene) in enumerate(available):
        ax = axes[i]
        sub = plot_df[plot_df['Gene'] == label]
        sns.boxplot(data=sub, x='Grade', y='Expression', order=grade_order,
                    palette=grade_palette, width=0.5, ax=ax)
        sns.stripplot(data=sub, x='Grade', y='Expression', order=grade_order,
                      color='black', alpha=0.2, size=1.5, ax=ax)
        ax.set_title(label, fontsize=8)
        ax.set_ylabel('log2(RSEM+1)')
        ax.set_xlabel('')

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('COX Pathway Gene Expression by WHO Grade', fontsize=11, y=1.02)
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/fig3A_cox_by_grade.png', dpi=300)
    plt.close()
    print(f"  [OK] 保存: {OUTDIR}/fig3A_cox_by_grade.png")

    return all_expr, all_clin, plot_df


# =========================
# 3. 分子亚型分层分析
# =========================
def analyze_by_subtype(all_expr, all_clin):
    """
    TCGA胶质瘤分子亚型 (Classical, Mesenchymal, Proneural, Neural)
    仅在GBM中有标准的Verhaak分型; LGG具有基于IDH/1p19q的WHO新分型
    """
    print("\n" + "="*60)
    print("2.2 分子亚型与COX通路表达")
    print("="*60)

    # 搜索亚型相关列
    subtype_col = None
    for col in all_clin.columns:
        cl = col.lower().replace('_', '').replace(' ', '')
        if any(x in cl for x in ['subtype', 'molecularsubtype', 'expression_subtype',
                                  'verhaak', 'consensusclass', 'subclass']):
            subtype_col = col
            break

    if subtype_col:
        print(f"  找到亚型列: {subtype_col}")
        subtypes = all_clin[subtype_col].value_counts()
        print(f"  亚型分布:\n{subtypes}")

        # COX-2在亚型中的表达
        ptgs2 = all_expr.loc['PTGS2']
        common_s = [s for s in ptgs2.index if s in all_clin.index]
        sub_df = pd.DataFrame({
            'PTGS2': ptgs2[common_s],
            'Subtype': all_clin.loc[common_s, subtype_col].astype(str),
            'Cohort': all_clin.loc[common_s, 'Cohort_Label'],
        })
        sub_df = sub_df[sub_df['Subtype'].isin(['Classical', 'Mesenchymal', 'Proneural', 'Neural',
                                                 'CLAS', 'MES', 'PN', 'NEURAL'])]
        # 标准化名称
        name_map = {'CLAS': 'Classical', 'MES': 'Mesenchymal', 'PN': 'Proneural', 'NEURAL': 'Neural'}
        sub_df['Subtype'] = sub_df['Subtype'].replace(name_map)

        if len(sub_df) > 10:
            subtype_order = ['Classical', 'Mesenchymal', 'Proneural', 'Neural']
            subtype_order = [s for s in subtype_order if s in sub_df['Subtype'].values]
            subtype_colors = {s: COLORS.get(s, '#888888') for s in subtype_order}

            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            # 左: 亚型箱线图
            ax = axes[0]
            sns.boxplot(data=sub_df, x='Subtype', y='PTGS2', order=subtype_order,
                        palette=subtype_colors, width=0.5, ax=ax)
            sns.stripplot(data=sub_df, x='Subtype', y='PTGS2', order=subtype_order,
                          color='black', alpha=0.2, size=2, ax=ax)
            ax.set_title('PTGS2 by Molecular Subtype')
            ax.set_ylabel('log2(RSEM+1)')

            # Kruskal-Wallis
            groups = [sub_df[sub_df['Subtype'] == s]['PTGS2'].values for s in subtype_order]
            h, p = kruskal(*groups)
            ax.annotate(f'Kruskal-Wallis P={p:.4e}', xy=(0.5, 0.95),
                        xycoords='axes fraction', ha='center', fontsize=7, style='italic')

            # 右: 每种亚型按GBM/LGG分层
            ax = axes[1]
            sub_df['Cohort_S'] = sub_df['Cohort'].map({'GBM': 'GBM', 'LGG': 'LGG'})
            sub_df_cohort = sub_df[sub_df['Cohort_S'] == 'GBM']
            if len(sub_df_cohort) > 10:
                sns.boxplot(data=sub_df_cohort, x='Subtype', y='PTGS2', order=subtype_order,
                            palette=subtype_colors, width=0.5, ax=ax)
                sns.stripplot(data=sub_df_cohort, x='Subtype', y='PTGS2', order=subtype_order,
                              color='black', alpha=0.2, size=2, ax=ax)
                ax.set_title('PTGS2 by Subtype (GBM only)')
                ax.set_ylabel('log2(RSEM+1)')
            ax.tick_params(axis='x', rotation=45)

            plt.tight_layout()
            fig.savefig(f'{OUTDIR}/fig3B_cox_by_subtype.png', dpi=300)
            plt.close()
            print(f"  [OK] 保存: {OUTDIR}/fig3B_cox_by_subtype.png")

        # 统计输出
        print(f"\n  PTGS2在各亚型的中位数:")
        for s in subtype_order:
            vals = sub_df[sub_df['Subtype'] == s]['PTGS2']
            print(f"    {s}: median={vals.median():.3f}, n={len(vals)}")
    else:
        print("  [注意] 未找到分子亚型列，尝试从原始临床表查询...")
        # GBM亚型可能在Xena的特定列
        gbm_clin = clin_dict['GBM']
        print(f"  GBM临床列: {list(gbm_clin.columns)[:30]}")

    return


# =========================
# 4. IDH突变关联
# =========================
def analyze_idh_mutation(all_expr, all_clin):
    """
    IDH1/IDH2突变状态与COX通路
    """
    print("\n" + "="*60)
    print("2.3 IDH突变状态与COX通路")
    print("="*60)

    # 搜索IDH相关列
    idh_cols = [c for c in all_clin.columns if 'idh' in c.lower()]
    print(f"  IDH相关列: {idh_cols}")

    idh_status_col = None
    for col in idh_cols:
        cl = col.lower().replace('_', '').replace(' ', '')
        if any(x in cl for x in ['idh1mutation', 'idhmutation', 'idh_status',
                                  'idh1status', 'idh_codel_subtype']):
            idh_status_col = col
            break

    if idh_status_col is None and idh_cols:
        idh_status_col = idh_cols[0]  # 使用第一个IDH列

    if idh_status_col:
        print(f"  使用列: {idh_status_col}")
        idh_vals = all_clin[idh_status_col].value_counts()
        print(f"  IDH分布:\n{idh_vals}")

        # 标准化IDH状态
        idh_map = {}
        for idx in all_clin.index:
            v = str(all_clin.loc[idx, idh_status_col]).strip().upper()
            if 'MUT' in v or 'MUTATED' in v:
                idh_map[idx] = 'IDH_mut'
            elif 'WT' in v or 'WILD' in v or 'WILDTYPE' in v:
                idh_map[idx] = 'IDH_wt'
            elif 'NAN' in v:
                idh_map[idx] = 'NA'
            else:
                # 尝试直接判断
                if v in ['Yes', 'YES', '1', 'TRUE', 'Y']:
                    idh_map[idx] = 'IDH_mut'
                elif v in ['No', 'NO', '0', 'FALSE', 'N']:
                    idh_map[idx] = 'IDH_wt'
                else:
                    idh_map[idx] = 'NA'

        all_clin['IDH_status'] = all_clin.index.map(idh_map)
        idh_df = all_clin[all_clin['IDH_status'].isin(['IDH_mut', 'IDH_wt'])]
        print(f"  有IDH信息的样本: {len(idh_df)} (mut={sum(idh_df['IDH_status']=='IDH_mut')}, "
              f"wt={sum(idh_df['IDH_status']=='IDH_wt')})")

        # COX基因差异分析
        cox_genes_of_interest = ['PTGS2', 'PTGES', 'PTGER1', 'PTGER2', 'PTGER4', 'PTGS1', 'HPGD']
        available = [g for g in cox_genes_of_interest if g in all_expr.index]
        common_s = [s for s in all_expr.columns if s in idh_df.index]

        print(f"\n  COX基因在IDH-mut vs IDH-wt中的差异:")
        results = []
        for gene in available:
            g_mut = [all_expr.loc[gene, s] for s in common_s if idh_df.loc[s, 'IDH_status'] == 'IDH_mut']
            g_wt = [all_expr.loc[gene, s] for s in common_s if idh_df.loc[s, 'IDH_status'] == 'IDH_wt']
            if len(g_mut) > 5 and len(g_wt) > 5:
                stat, p = mannwhitneyu(g_mut, g_wt)
                mut_med = np.median(g_mut)
                wt_med = np.median(g_wt)
                direction = "UP in mut" if mut_med > wt_med else "DOWN in mut"
                print(f"    {gene}: mut_med={mut_med:.3f}, wt_med={wt_med:.3f}, "
                      f"{direction} (P={p:.4e})")
                results.append({'Gene': gene, 'IDH_mut_median': mut_med,
                                'IDH_wt_median': wt_med, 'P_value': p})

        # 热图：IDH状态 vs COX通路
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        # 左: PTGS2 by IDH
        ax = axes[0]
        plot_d = pd.DataFrame({
            'PTGS2': [all_expr.loc['PTGS2', s] for s in common_s],
            'IDH': [idh_df.loc[s, 'IDH_status'] for s in common_s],
        })
        palette_idh = {'IDH_mut': COLORS['IDH_mut'], 'IDH_wt': COLORS['IDH_wt']}
        sns.boxplot(data=plot_d, x='IDH', y='PTGS2', palette=palette_idh, width=0.5, ax=ax)
        sns.stripplot(data=plot_d, x='IDH', y='PTGS2', color='black', alpha=0.2, size=2, ax=ax)
        ax.set_title('PTGS2 by IDH Mutation Status')

        # 右: 多基因热图
        ax = axes[1]
        plot_genes = ['PTGS2', 'PTGES', 'PTGER2', 'PTGER4', 'HPGD']
        plot_genes = [g for g in plot_genes if g in all_expr.index]
        heat_data = pd.DataFrame({
            g: [all_expr.loc[g, s] for s in common_s] for g in plot_genes
        }, index=common_s)
        heat_data['IDH'] = [idh_df.loc[s, 'IDH_status'] for s in common_s]
        heat_data = heat_data.sort_values('IDH')
        # Z-score for heatmap
        heat_z = heat_data[plot_genes].apply(stats.zscore, nan_policy='omit')
        heat_z.index = heat_data.index
        sns.heatmap(heat_z.T, cmap='RdBu_r', center=0,
                    cbar_kws={'label': 'Z-score'}, ax=ax)
        ax.set_title('COX Genes by IDH Status (Z-score)')
        ax.set_ylabel('')

        plt.tight_layout()
        fig.savefig(f'{OUTDIR}/fig3C_cox_by_idh.png', dpi=300)
        plt.close()
        print(f"  [OK] 保存: {OUTDIR}/fig3C_cox_by_idh.png")

    else:
        print("  [注意] 未找到IDH状态列")
        # 函数入参中没有clin_dict，跳过列名显示

    return


# =========================
# 5. COX多基因联合风险评分
# =========================
def build_cox_risk_score(all_expr, all_clin):
    """
    基于多个COX通路基因构建联合风险评分
    使用PCA或简单均值方法
    """
    print("\n" + "="*60)
    print("2.4 COX通路多基因联合风险评分与生存")
    print("="*60)

    cox_sig_genes = ['PTGS2', 'PTGES', 'PTGER2', 'PTGER4']  # 预后相关基因组合
    available = [g for g in cox_sig_genes if g in all_expr.index]
    print(f"  用于风险评分的基因: {available}")

    common_s = [s for s in all_expr.columns if s in all_clin.index]
    # Z-score均值 (ssGSEA-like)
    risk_df = pd.DataFrame({g: stats.zscore(all_expr.loc[g, common_s], nan_policy='omit')
                            for g in available}, index=common_s)
    risk_df['COX_Risk_Score'] = risk_df.mean(axis=1)

    # 临床数据
    # 提取OS信息
    clin_all = all_clin.loc[common_s]
    if 'OS.time' in clin_all.columns and 'OS' in clin_all.columns:
        os_time = pd.to_numeric(clin_all['OS.time'], errors='coerce')
        os_event = pd.to_numeric(clin_all['OS'], errors='coerce')
    elif 'days_to_death' in clin_all.columns:
        os_event = (clin_all['vital_status'] == 'DECEASED').astype(int)
        dtd = pd.to_numeric(clin_all['days_to_death'], errors='coerce')
        dtf = pd.to_numeric(clin_all['days_to_last_followup'], errors='coerce')
        os_time = clin_all.apply(
            lambda r: dtd[r.name] if os_event[r.name] == 1 else dtf[r.name], axis=1)
    else:
        print("  [!] 无生存数据")
        return

    surv = pd.DataFrame({
        'Risk_Score': risk_df['COX_Risk_Score'],
        'OS_time': os_time,
        'OS_event': os_event,
    }).dropna(subset=['OS_time', 'OS_event'])
    surv = surv[surv['OS_time'] > 0]

    print(f"  最终样本量: {len(surv)}, 事件: {int(surv['OS_event'].sum())}")

    # 中位分组
    med = surv['Risk_Score'].median()
    surv['Group'] = ['High' if v > med else 'Low' for v in surv['Risk_Score']]

    # Kaplan-Meier
    fig, ax = plt.subplots(figsize=(4, 3.5))
    kmf_h = KaplanMeierFitter()
    kmf_l = KaplanMeierFitter()
    high = surv[surv['Group'] == 'High']
    low = surv[surv['Group'] == 'Low']
    kmf_h.fit(high['OS_time'], high['OS_event'],
              label=f'High COX Risk Score (n={len(high)})')
    kmf_l.fit(low['OS_time'], low['OS_event'],
              label=f'Low COX Risk Score (n={len(low)})')
    kmf_h.plot_survival_function(ax=ax, color=COLORS['High'])
    kmf_l.plot_survival_function(ax=ax, color=COLORS['Low'])

    lr_result = logrank_test(high['OS_time'], low['OS_time'],
                             high['OS_event'], low['OS_event'])
    ax.annotate(f'Log-rank P={lr_result.p_value:.4e}',
                xy=(0.5, 0.1), xycoords='axes fraction', ha='center', fontsize=8, style='italic')
    ax.set_title('COX Multi-Gene Risk Score')
    ax.set_xlabel('Days')
    ax.set_ylabel('Overall Survival')
    ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/fig3D_cox_risk_km.png', dpi=300)
    plt.close()
    print(f"  Log-rank P = {lr_result.p_value:.4e}")
    print(f"  [OK] 保存: {OUTDIR}/fig3D_cox_risk_km.png")

    # 多变量Cox
    clin_all['Age'] = pd.to_numeric(clin_all['age_at_initial_pathologic_diagnosis'], errors='coerce')
    clin_all['Gender'] = (clin_all['gender'] == 'MALE').astype(int) if 'gender' in clin_all else 0
    cph_data = surv.join(clin_all[['Age', 'Gender']], how='inner').dropna()
    cph = CoxPHFitter()
    cph_cols = ['Risk_Score', 'Age', 'Gender']
    cph_data_clean = cph_data[cph_cols + ['OS_time', 'OS_event']].dropna()
    if len(cph_data_clean) > 50:
        cph.fit(cph_data_clean, duration_col='OS_time', event_col='OS_event')
        print("\n  Cox回归结果:")
        cph.print_summary()
        # 森林图
        fig, ax = plt.subplots(figsize=(4, 3))
        cph.plot(ax=ax)
        ax.set_title('Multivariable Cox Regression: COX Risk Score')
        plt.tight_layout()
        fig.savefig(f'{OUTDIR}/fig3E_cox_risk_forest.png', dpi=300)
        plt.close()
        print(f"  [OK] 保存: {OUTDIR}/fig3E_cox_risk_forest.png")

    return surv


# =========================
# 6. 扩展免疫微环境分析
# =========================
def extended_immune_analysis(all_expr, surv_df=None):
    """
    COX-2高/低表达组的深度免疫微环境特征
    - T细胞亚群: CD8+ effector, CD4+ helper, Treg
    - 巨噬细胞极化: M1 (NOS2, TNF), M2 (CD163, ARG1, MRC1)
    - MDSC标志物: CD33, CD11b, S100A8/9, ARG1
    - 免疫检查点: PD-1/PD-L1, CTLA-4, TIM-3, LAG-3
    """
    print("\n" + "="*60)
    print("2.5 扩展免疫微环境分析")
    print("="*60)

    # 免疫标志物定义
    immune_sigs = {
        'CD8+ T_cell': ['CD8A', 'CD8B', 'GZMB', 'PRF1', 'IFNG'],
        'CD4+ T_cell': ['CD4', 'CD3D', 'CD3E', 'IL7R'],
        'Treg': ['FOXP3', 'IL2RA', 'CTLA4', 'TNFRSF18'],
        'M1_Macrophage': ['NOS2', 'TNF', 'IL1B', 'CXCL10', 'STAT1'],
        'M2_Macrophage': ['CD163', 'ARG1', 'MRC1', 'IL10', 'TGFB1', 'CCL22'],
        'MDSC': ['CD33', 'S100A8', 'S100A9', 'ARG1', 'CXCR2'],
        'Neutrophil': ['ELANE', 'MPO', 'CXCR1', 'CXCR2', 'CEACAM8'],
        'NK_cell': ['NCAM1', 'NKG7', 'KLRD1', 'KLRK1', 'GNLY'],
        'Dendritic_cell': ['CD1C', 'CLEC9A', 'BATF3', 'ITGAX', 'CD80'],
        'Checkpoint': ['PDCD1', 'CD274', 'CTLA4', 'HAVCR2', 'LAG3', 'TIGIT', 'BTLA', 'VSIR'],
    }

    # 计算每种免疫特征的评分
    print(f"\n  COX-2高/低表达组的免疫特征比较:")
    ptgs2 = all_expr.loc['PTGS2']
    med = ptgs2.median()

    results = []
    plot_data_rows = []
    for sig_name, genes in immune_sigs.items():
        available = [g for g in genes if g in all_expr.index]
        if len(available) < 2:
            continue
        score = all_expr.loc[available].mean()
        common_s = [s for s in score.index if s in ptgs2.index]
        group = ['High' if ptgs2[s] > med else 'Low' for s in common_s]
        high_vals = [score[s] for s in common_s if ptgs2[s] > med]
        low_vals = [score[s] for s in common_s if ptgs2[s] <= med]

        if len(high_vals) > 5 and len(low_vals) > 5:
            stat, p = mannwhitneyu(high_vals, low_vals)
            fc = np.median(high_vals) / np.median(low_vals) if np.median(low_vals) != 0 else 1
            direction = "↑" if fc > 1 else "↓"
            print(f"    {sig_name}: {direction} FC={fc:.2f}, P={p:.4e}")
            results.append({
                'Signature': sig_name, 'FC': fc, 'P_value': p,
                'High_median': np.median(high_vals), 'Low_median': np.median(low_vals)
            })
            for s in common_s:
                plot_data_rows.append({
                    'Signature': sig_name,
                    'Score': score[s],
                    'PTGS2_Group': 'High' if ptgs2[s] > med else 'Low',
                })

    # 热图
    if results:
        plot_df = pd.DataFrame(plot_data_rows)
        fig, ax = plt.subplots(figsize=(8, 5))
        pivot = plot_df.groupby(['Signature', 'PTGS2_Group'])['Score'].mean().unstack()
        pivot = pivot.loc[reversed([r['Signature'] for r in results])]  # 保持顺序
        sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                    cbar_kws={'label': 'Mean Score'}, ax=ax)
        ax.set_title('Immune Signature Scores: PTGS2 High vs Low')
        plt.tight_layout()
        fig.savefig(f'{OUTDIR}/fig3F_immune_heatmap.png', dpi=300)
        plt.close()
        print(f"  [OK] 保存: {OUTDIR}/fig3F_immune_heatmap.png")

        # 结果保存
        pd.DataFrame(results).to_csv(f'{OUTDIR}/immune_signature_comparison.csv', index=False)
        print(f"  [OK] 免疫比较表: {OUTDIR}/immune_signature_comparison.csv")

    return results


# =========================
# 7. 主函数
# =========================
def main():
    print("="*60)
    print("线3: COX-2/PGE2通路全基因组系统分析（方案一增强版）")
    print("="*60)

    # Step 1: 数据加载
    print("\n[Step 1] 加载TCGA数据...")
    expr_dict, clin_dict = find_and_load_data()

    # Step 2: WHO分级分析
    print("\n[Step 2] 分级/亚型/IDH关联分析...")
    all_expr, all_clin, grade_df = analyze_cox_by_grade(expr_dict, clin_dict)
    analyze_by_subtype(all_expr, all_clin)
    analyze_idh_mutation(all_expr, all_clin)

    # Step 3: 多基因风险评分
    print("\n[Step 3] COX多基因联合风险评分...")
    surv_df = build_cox_risk_score(all_expr, all_clin)

    # Step 4: 扩展免疫分析
    print("\n[Step 4] 扩展免疫微环境分析...")
    extended_immune_analysis(all_expr, surv_df)

    print(f"\n{'='*60}")
    print("【线3完成】")
    print(f"  输出目录: {OUTDIR}/")
    print(f"  图表文件:")
    print(f"    fig3A: COX通路基因 vs WHO分级")
    print(f"    fig3B: 分子亚型分层")
    print(f"    fig3C: IDH突变关联")
    print(f"    fig3D: 联合风险评分 KM曲线")
    print(f"    fig3E: Cox回归森林图")
    print(f"    fig3F: 免疫特征热图")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
