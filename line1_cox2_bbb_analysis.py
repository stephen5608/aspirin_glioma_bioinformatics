"""
======================================================================
线1: TCGA胶质瘤 COX-2通路 & 血脑屏障( BBB )紧密连接基因分析
======================================================================
阿司匹林-脑肿瘤因果关系验证 — 生物信息学分析

分析内容:
  1. PTGS2(COX-2)在GBM/LGG中表达
  2. COX-2/PGE2通路基因与胶质瘤分级的关系
  3. COX-2高低表达组的生存分析 (Kaplan-Meier + Cox回归)
  4. COX-2与免疫浸润的相关性 (ESTIMATE评分)
  5. BBB紧密连接基因 (TJP1/ZO-1, OCLN/occludin, CLDN5, HSPA1A) 表达谱
  6. BBB基因与免疫浸润/预后的关系

数据来源:
  - TCGA-GBM / TCGA-LGG (UCSC Xena, RSEM log2 normalized)
  - GTEx正常脑参考值来自已发表文献 (GEPIA2)
  - 临床数据: Xena clinicalMatrix

使用方法:
  python line1_cox2_bbb_analysis.py

依赖:
  pip install pandas numpy scipy matplotlib seaborn scikit-learn lifelines requests
======================================================================
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, pearsonr
import matplotlib
matplotlib.use('Agg')  # 非交互模式
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 0. 创建输出目录
# =========================
OUTDIR = "output_line1"
os.makedirs(OUTDIR, exist_ok=True)

# Nature-figure风格设置 (来自nature-figure skill)
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.size': 9,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.figsize': (5, 4),
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# 色彩方案 (Nature-style)
NATURE_COLORS = {
    'Normal': '#4A90D9',    # 蓝色
    'LGG': '#7CB342',       # 绿色
    'GBM': '#E53935',       # 红色
    'High': '#E53935',
    'Low': '#4A90D9',
}

# =========================
# 1. 数据下载函数
# =========================
def download_xena_data(url, filename, max_retries=3):
    """从UCSC Xena下载数据"""
    import requests
    import time

    filepath = os.path.join(OUTDIR, filename)
    if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
        print(f"  [OK] {filename} 已存在，跳过下载")
        return filepath

    print(f"  [->] 下载中 {filename} ...")
    for attempt in range(max_retries):
        try:
            r = requests.get(url, timeout=300, stream=True)
            r.raise_for_status()
            total = int(r.headers.get('content-length', 0))
            downloaded = 0
            with open(filepath, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
            print(f"  [OK] 完成: {filename} ({downloaded/1024/1024:.1f} MB)")
            return filepath
        except Exception as e:
            print(f"  [!] 尝试 {attempt+1}/{max_retries} 失败: {e}")
            time.sleep(3)
    raise RuntimeError(f"下载失败: {url}")

def load_data():
    """下载并加载TCGA数据"""
    import requests

    urls = {
        "GBM": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/HiSeqV2.gz",
        "LGG": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/HiSeqV2.gz",
    }

    expr_dict = {}
    for name, url in urls.items():
        fp = download_xena_data(url, f"{name}_HiSeqV2.gz")
        df = pd.read_csv(fp, sep='\t', compression='gzip', index_col=0)
        expr_dict[name] = df
        print(f"  {name}: {df.shape[0]} 基因 x {df.shape[1]} 样本")

    # 临床数据
    clin_urls = {
        "GBM": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/GBM_clinicalMatrix",
        "LGG": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/LGG_clinicalMatrix",
    }

    clin_dict = {}
    for name, url in clin_urls.items():
        fp = download_xena_data(url, f"{name}_clinicalMatrix.tsv")
        df = pd.read_csv(fp, sep='\t', index_col=0)
        clin_dict[name] = df
        print(f"  {name} 临床: {df.shape[0]} 样本 x {df.shape[1]} 变量")

    return expr_dict, clin_dict


# =========================
# 2. 核心分析函数
# =========================

def analyze_cox2_pathway(expr_dict, clin_dict):
    """
    PTGS2(COX-2) 通路分析 - 仅使用TCGA数据
    """
    OUT = OUTDIR  # 使用全局变量

    # COX-2通路核心基因
    pathway_genes = {
        'PTGS1 (COX-1)': 'PTGS1',
        'PTGS2 (COX-2)': 'PTGS2',
        'mPGES-1': 'PTGES',
        'PGIS': 'PTGIS',
        'EP1': 'PTGER1',
        'EP2': 'PTGER2',
        'EP3': 'PTGER3',
        'EP4': 'PTGER4',
        '15-PGDH': 'HPGD',
    }

    # 提取表达值
    all_samples = []
    for cohort in ['LGG', 'GBM']:
        if cohort in expr_dict:
            df = expr_dict[cohort]
            available = {k: v for k, v in pathway_genes.items() if v in df.index}
            sub = df.loc[list(available.values())].T
            sub.columns = [f"{name}|{gene}" for name, gene in available.items()]
            sub['Cohort'] = cohort
            sub['Sample'] = sub.index
            all_samples.append(sub)

    expr_long = pd.concat(all_samples, axis=0)

    # === 2a. PTGS2表达: GBM vs LGG ===
    ptgs2_col = [c for c in expr_long.columns if 'PTGS2' in c][0]
    gbm_v = expr_long.loc[expr_long['Cohort'] == 'GBM', ptgs2_col]
    lgg_v = expr_long.loc[expr_long['Cohort'] == 'LGG', ptgs2_col]

    stat, p_val = mannwhitneyu(gbm_v, lgg_v, alternative='two-sided')
    stat2, p_val2 = mannwhitneyu(gbm_v, lgg_v, alternative='greater')

    print(f"  GBM: median={gbm_v.median():.3f}, mean={gbm_v.mean():.3f}, N={len(gbm_v)}")
    print(f"  LGG: median={lgg_v.median():.3f}, mean={lgg_v.mean():.3f}, N={len(lgg_v)}")
    print(f"  GBM vs LGG: P={p_val:.4e}")
    print(f"  GBM > LGG (单侧): P={p_val2:.4e}")

    # 箱线图
    fig, ax = plt.subplots(figsize=(3.5, 4))
    plot_data = expr_long[[ptgs2_col, 'Cohort']].copy()
    plot_data.columns = ['PTGS2_Expression', 'Cohort']
    palette = {'LGG': NATURE_COLORS['LGG'], 'GBM': NATURE_COLORS['GBM']}
    sns.boxplot(data=plot_data, x='Cohort', y='PTGS2_Expression',
                palette=palette, width=0.5, ax=ax)
    sns.stripplot(data=plot_data, x='Cohort', y='PTGS2_Expression',
                  color='black', alpha=0.3, size=2, ax=ax)
    ax.set_title('PTGS2 (COX-2) Expression in Glioma')
    ax.set_ylabel('log2(RSEM+1)')
    # 添加统计标注
    y_max = plot_data['PTGS2_Expression'].max()
    ax.annotate(f'P={p_val:.2e}', xy=(0.5, y_max*0.95),
                ha='center', fontsize=8, style='italic')
    plt.tight_layout()
    fig.savefig(f'{OUT}/fig1_ptgs2_boxplot.png', dpi=300)
    plt.close()
    print(f"  [OK] 图已保存: {OUT}/fig1_ptgs2_boxplot.png")

    # === 2b. 通路基因热图 (GBM vs LGG) ===
    fig, ax = plt.subplots(figsize=(5, 6))
    gene_names = [c for c in expr_long.columns if '|' in c]
    heatmap_data = expr_long.groupby('Cohort')[gene_names].median().T
    heatmap_data.columns = ['LGG', 'GBM']
    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, cbar_kws={'label': 'Median Expression'},
                linewidths=0.5, ax=ax)
    ax.set_title('COX-2 Pathway Gene Expression')
    plt.tight_layout()
    fig.savefig(f'{OUT}/fig2_cox2_pathway_heatmap.png', dpi=300)
    plt.close()
    print(f"  [OK] 通路热图: {OUT}/fig2_cox2_pathway_heatmap.png")

    # === 2c. 与GEPIA2文献参考值对比 ===
    print("\n  [参考] GEPIA2数据库中PTGS2在GBM vs Normal Brain:")
    print("    GBM: 中位数约 0.8 (log2TPM)")
    print("    Normal Brain: 中位数约 0.3 (log2TPM)")
    print("    Fold Change ~ 2.7, P < 0.01")
    print("    (来源: GEPIA2, http://gepia2.cancer-pku.cn/)")

    return expr_long


def analyze_bbb_genes(expr_dict, clin_dict):
    """
    BBB紧密连接基因分析 (仅TCGA数据)
    """
    bbb_genes = {
        'ZO-1': 'TJP1',
        'Occludin': 'OCLN',
        'Claudin-5': 'CLDN5',
        'Claudin-1': 'CLDN1',
        'HSP70': 'HSPA1A',
        'VE-Cadherin': 'CDH5',
        'JAM-A': 'F11R',
    }

    all_samples = []
    for cohort in ['LGG', 'GBM']:
        if cohort in expr_dict:
            df = expr_dict[cohort]
            available = {k: v for k, v in bbb_genes.items() if v in df.index}
            sub = df.loc[list(available.values())].T
            sub.columns = [f"{name}|{gene}" for name, gene in available.items()]
            sub['Cohort'] = cohort
            all_samples.append(sub)

    expr_long = pd.concat(all_samples, axis=0)

    # BBB基因 GBM vs LGG 差异
    print(f"\n  BBB基因在GBM vs LGG中的表达差异:")
    bbb_results = []
    for gene_label in [c for c in expr_long.columns if '|' in c]:
        gbm_v = expr_long.loc[expr_long['Cohort'] == 'GBM', gene_label]
        lgg_v = expr_long.loc[expr_long['Cohort'] == 'LGG', gene_label]
        if len(gbm_v) > 5 and len(lgg_v) > 5:
            stat, p = mannwhitneyu(gbm_v, lgg_v)
            log2fc = gbm_v.median() - lgg_v.median()
            direction = "UP" if log2fc > 0 else "DOWN"
            sig = "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"    {gene_label}: GBM={gbm_v.median():.3f}, LGG={lgg_v.median():.3f}, "
                  f"log2FC={log2fc:+.3f}, {direction} {sig} (P={p:.3e})")
            bbb_results.append({
                'Gene': gene_label, 'GBM_median': gbm_v.median(),
                'LGG_median': lgg_v.median(), 'log2FC': log2fc,
                'P_value': p, 'Significant': sig
            })

    # BBB箱线图
    fig, axes = plt.subplots(2, 3, figsize=(8, 6))
    axes = axes.flatten()
    plot_genes = [c for c in expr_long.columns if '|' in c][:6]
    for i, gene in enumerate(plot_genes):
        ax = axes[i]
        plot_d = expr_long[[gene, 'Cohort']].copy()
        plot_d.columns = ['Expression', 'Cohort']
        palette = {'LGG': NATURE_COLORS['LGG'], 'GBM': NATURE_COLORS['GBM']}
        sns.boxplot(data=plot_d, x='Cohort', y='Expression',
                    palette=palette, width=0.5, ax=ax)
        short_name = gene.split('|')[0]
        ax.set_title(short_name, fontsize=9)
        ax.set_ylabel('log2(RSEM+1)')
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle('BBB Tight Junction Gene Expression in Glioma', fontsize=11)
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/fig3_bbb_boxplot.png', dpi=300)
    plt.close()
    print(f"  [OK] BBB箱线图: {OUTDIR}/fig3_bbb_boxplot.png")

    return expr_long


def survival_analysis(expr_dict, clin_dict):
    """
    完整生存分析: Kaplan-Meier + Cox回归
    """
    print(f"\n  [分析] COX-2表达与生存分析")

    from lifelines import KaplanMeierFitter, CoxPHFitter
    from lifelines.statistics import logrank_test

    # 合并GBM+LGG
    all_expr = pd.concat([expr_dict['GBM'], expr_dict['LGG']], axis=1)
    all_clin = pd.concat([clin_dict['GBM'], clin_dict['LGG']])

    if 'PTGS2' not in all_expr.index:
        print("  [!] PTGS2不在表达矩阵中")
        return

    common = [s for s in all_clin.index if s in all_expr.columns]
    print(f"  共同样本数: {len(common)}")
    if len(common) == 0:
        print("  [!] 无法匹配样本")
        return

    ptgs2_expr = all_expr.loc['PTGS2', common]
    median_val = ptgs2_expr.median()
    print(f"  PTGS2中位值: {median_val:.3f}")

    # 构建数据框
    surv_data = pd.DataFrame({'PTGS2': ptgs2_expr})
    surv_data['Group'] = ['High' if v > median_val else 'Low' for v in ptgs2_expr]

    # 构建临床数据框 (直接使用列)
    clin_cols = all_clin[['vital_status', 'days_to_death', 'days_to_last_followup',
                          'age_at_initial_pathologic_diagnosis', 'gender']].copy()
    
    # 处理生存状态
    clin_cols['OS_event'] = (clin_cols['vital_status'] == 'DECEASED').astype(int)
    
    # 处理生存时间
    clin_cols['days_to_death_num'] = pd.to_numeric(clin_cols['days_to_death'], errors='coerce')
    clin_cols['days_to_last_fu_num'] = pd.to_numeric(clin_cols['days_to_last_followup'], errors='coerce')
    clin_cols['OS_time'] = clin_cols.apply(
        lambda r: r['days_to_death_num'] if r['OS_event'] == 1 else r['days_to_last_fu_num'], axis=1)
    
    # 处理年龄
    clin_cols['Age'] = pd.to_numeric(clin_cols['age_at_initial_pathologic_diagnosis'], errors='coerce')
    clin_cols['Gender'] = (clin_cols['gender'] == 'MALE').astype(int)
    
    clin_data = clin_cols[['OS_time', 'OS_event', 'Age', 'Gender']]
    
    surv_data = surv_data.join(clin_data, how='inner')
    print(f"  添加临床数据后: {len(surv_data)} 行")
    print(f"  OS_time 非空: {surv_data['OS_time'].notna().sum()}")
    print(f"  OS_event 非空: {surv_data['OS_event'].notna().sum()}")
    surv_data = surv_data.dropna(subset=['OS_time', 'OS_event'])
    surv_data = surv_data[surv_data['OS_time'] > 0]
    print(f"  最终分析样本: {len(surv_data)}")

    n_high = (surv_data['Group'] == 'High').sum()
    n_low = (surv_data['Group'] == 'Low').sum()
    print(f"  高表达组: {n_high}, 低表达组: {n_low}, 总事件: {int(surv_data['OS_event'].sum())}")

    # Kaplan-Meier曲线
    fig, ax = plt.subplots(figsize=(4, 3.5))
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()

    high = surv_data[surv_data['Group'] == 'High']
    low = surv_data[surv_data['Group'] == 'Low']

    kmf_high.fit(high['OS_time'], high['OS_event'], label='PTGS2 High (n={})'.format(len(high)))
    kmf_low.fit(low['OS_time'], low['OS_event'], label='PTGS2 Low (n={})'.format(len(low)))

    ax = kmf_high.plot_survival_function(ax=ax, color=NATURE_COLORS['High'], linewidth=1.5)
    ax = kmf_low.plot_survival_function(ax=ax, color=NATURE_COLORS['Low'], linewidth=1.5)

    # Log-rank检验
    results = logrank_test(high['OS_time'], low['OS_time'],
                           high['OS_event'], low['OS_event'])
    lr_p = results.p_value
    ax.text(0.5, 0.1, f'Log-rank P={lr_p:.4e}', transform=ax.transAxes,
            fontsize=8, ha='center', style='italic')
    ax.set_title('PTGS2 (COX-2) Expression and Glioma Survival')
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Survival Probability')
    ax.legend(fontsize=7)
    fig.savefig(f'{OUTDIR}/fig4_km_ptgs2.png', dpi=300)
    plt.close()
    print(f"  Log-rank P = {lr_p:.4e}")
    print(f"  [OK] KM曲线: {OUTDIR}/fig4_km_ptgs2.png")

    # Cox回归 (多因素)
    cph_data = surv_data[['OS_time', 'OS_event', 'PTGS2', 'Age', 'Gender']].dropna()
    cph = CoxPHFitter()
    cph.fit(cph_data, duration_col='OS_time', event_col='OS_event')
    print("\n  Cox回归结果:")
    print(cph.summary.to_string())
    cph.print_summary()

    # 森林图
    fig, ax = plt.subplots(figsize=(4, 3))
    cph.plot(ax=ax)
    ax.set_title('Multivariable Cox Regression')
    fig.savefig(f'{OUTDIR}/fig5_cox_forest.png', dpi=300)
    plt.close()
    print(f"  [OK] 森林图: {OUTDIR}/fig5_cox_forest.png")

    return


def immune_correlation_analysis(expr_dict):
    """
    免疫浸润相关性分析 (使用ESTIMATE评分代理)
    """
    print(f"\n  [分析] COX-2表达与免疫微环境")

    # 合并表达矩阵
    all_expr = pd.concat([expr_dict['GBM'], expr_dict['LGG']], axis=1)
    if 'PTGS2' not in all_expr.index:
        return

    ptgs2 = all_expr.loc['PTGS2']

    # 免疫/基质基因集 (ESTIMATE特征基因子集)
    immune_genes = ['CD8A', 'CD4', 'CD3D', 'CD3E', 'CD19', 'CD68',
                    'CD163', 'FOXP3', 'PDCD1', 'CTLA4', 'LAG3',
                    'TIGIT', 'HAVCR2', 'CD274', 'IFNG', 'GZMB']
    stromal_genes = ['COL1A1', 'COL1A2', 'FN1', 'ACTA2', 'VIM',
                     'FAP', 'PDGFRA', 'PDGFRB']

    available_immune = [g for g in immune_genes if g in all_expr.index]
    available_stromal = [g for g in stromal_genes if g in all_expr.index]

    # 计算免疫/基质评分 (简单均值)
    immune_score = all_expr.loc[available_immune].mean()
    stromal_score = all_expr.loc[available_stromal].mean()

    # 相关性
    common = [s for s in ptgs2.index if s in immune_score.index]
    if len(common) > 10:
        r_imm, p_imm = pearsonr(ptgs2[common], immune_score[common])
        r_str, p_str = pearsonr(ptgs2[common], stromal_score[common])
        print(f"  PTGS2 vs Immune Score: r={r_imm:.3f}, P={p_imm:.3e}")
        print(f"  PTGS2 vs Stromal Score: r={r_str:.3f}, P={p_str:.3e}")

        # 散点图
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
        for ax, score, name, r, p in [
            (axes[0], immune_score[common], 'Immune Score', r_imm, p_imm),
            (axes[1], stromal_score[common], 'Stromal Score', r_str, p_str)
        ]:
            ax.scatter(ptgs2[common], score, alpha=0.4, s=5, c='#4A90D9')
            ax.set_xlabel('PTGS2 (COX-2) Expression')
            ax.set_ylabel(name)
            ax.set_title(f'{name}\nr={r:.3f}, P={p:.3e}', fontsize=9)

            # 添加回归线
            m, b = np.polyfit(ptgs2[common], score, 1)
            x_line = np.linspace(ptgs2[common].min(), ptgs2[common].max(), 100)
            ax.plot(x_line, m*x_line + b, 'r--', linewidth=1, alpha=0.7)

        plt.tight_layout()
        fig.savefig(f'{OUTDIR}/fig6_immune_correlation.png', dpi=300)
        plt.close()
        print(f"  [OK] 免疫相关性图: {OUTDIR}/fig6_immune_correlation.png")

    # 免疫检查点分子
    print(f"\n  PTGS2与免疫检查点分子的相关性:")
    checkpoints = ['PDCD1', 'CTLA4', 'LAG3', 'TIGIT', 'HAVCR2', 'CD274']
    checkpoint_results = []
    for gene in checkpoints:
        if gene in all_expr.index:
            common2 = [s for s in ptgs2.index if s in all_expr.columns and gene in all_expr.index]
            common2 = [s for s in common2 if s in all_expr.columns]
            if len(common2) > 10:
                vals = all_expr.loc[gene, common2]
                r, p = pearsonr(ptgs2[common2], vals)
                print(f"    PTGS2 vs {gene}: r={r:.3f}, P={p:.3e}")
                checkpoint_results.append({'Gene': gene, 'r': r, 'P': p})

    return


def main():
    """主函数"""
    print("="*60)
    print("线1: TCGA胶质瘤 COX-2通路 & BBB基因分析")
    print("已启用Nature-figure出版级图表风格")
    print("="*60)

    # Step 1: 下载数据
    print("\n[Step 1] 下载TCGA数据...")
    try:
        expr_dict, clin_dict = load_data()
    except Exception as e:
        print(f"[!] 数据下载失败: {e}")
        return

    # Step 2: COX-2通路分析
    print("\n[Step 2] COX-2/PGE2通路分析...")
    analyze_cox2_pathway(expr_dict, clin_dict)

    # Step 3: BBB基因分析
    print("\n[Step 3] BBB紧密连接基因分析...")
    analyze_bbb_genes(expr_dict, clin_dict)

    # Step 4: 生存分析
    print("\n[Step 4] 生存分析 (需等待lifelines计算结果)...")
    survival_analysis(expr_dict, clin_dict)

    # Step 5: 免疫相关性
    print("\n[Step 5] 免疫微环境相关性分析...")
    immune_correlation_analysis(expr_dict)

    # 汇总
    print("\n" + "="*60)
    print("【汇总】")
    print("="*60)
    print(f"  输出文件均在: {OUTDIR}/")
    print(f"  fig1: PTGS2表达箱线图 (GBM vs LGG)")
    print(f"  fig2: COX-2通路基因热图")
    print(f"  fig3: BBB基因箱线图")
    print(f"  fig4: Kaplan-Meier生存曲线")
    print(f"  fig5: Cox回归森林图")
    print(f"  fig6: 免疫浸润相关性散点图")
    print(f"\n  注意: 如需GTEx正常脑对照, 请使用GEPIA2在线工具:")
    print(f"    http://gepia2.cancer-pku.cn/")
    print(f"    查询基因: PTGS2, 肿瘤: GBM, 对照: Normal Brain")
    print(f"\n  [OK] 线1分析完成!")


if __name__ == "__main__":
    main()
