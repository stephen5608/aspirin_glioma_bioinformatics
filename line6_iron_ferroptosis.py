"""
======================================================================
线6: 铁代谢 & 铁死亡通路分析 — 阿司匹林的COX非依赖机制
======================================================================
阿司匹林不仅抑制COX，还通过调控铁调素(HAMP)影响系统性铁分布。
而PTGS2(COX-2)本身是铁死亡(ferroptosis)的标志基因——
这提供了一个天然的桥接点。

分析内容:
  1. 铁代谢基因 (铁调素/铁蛋白/转铁蛋白受体/铁转运体) 表达谱
  2. 铁死亡核心基因 (GPX4/SLC7A11/ACSL4/FSP1/GCH1) 表达
  3. 铁死亡标志物 PTGS2 的双重角色 (COX vs 铁死亡)
  4. 铁代谢/铁死亡评分系统与预后
  5. 铁代谢与免疫微环境的相关性
  6. 与现有COX通路/免疫特征的桥接分析

数据来源: TCGA-GBM + TCGA-LGG (复用线1数据)

使用方法:
  python line6_iron_ferroptosis.py

依赖:
  pip install pandas numpy scipy matplotlib seaborn scikit-learn lifelines requests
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
OUTDIR = "output_line6"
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
    'Iron_Import': '#E91E63', 'Iron_Storage': '#FF9800', 'Iron_Export': '#9C27B0',
    'Ferroptosis_Driver': '#E53935', 'Ferroptosis_Suppressor': '#4A90D9',
    'High': '#E53935', 'Low': '#4A90D9',
    'Corr_pos': '#E53935', 'Corr_neg': '#4A90D9',
}


# =========================
# 1. 数据加载
# =========================
def load_data():
    """复用线1下载的TCGA数据"""
    search_dirs = [
        "output_line1", "output_line3", "../output_line1", "../output_line3",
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
                r = requests.get(url, timeout=300)
                with open(fp, 'wb') as f:
                    f.write(r.content)
        for name, url in [
            ("GBM", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.GBM.sampleMap/GBM_clinicalMatrix"),
            ("LGG", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LGG.sampleMap/LGG_clinicalMatrix"),
        ]:
            fp = os.path.join(data_dir, f"{name}_clinicalMatrix.tsv")
            if not os.path.exists(fp):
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
# 2. 基因集定义
# =========================
def define_gene_sets():
    """铁代谢+铁死亡基因集定义"""

    gene_sets = {

        'Iron_Uptake': {
            'genes': ['TFRC', 'STEAP3', 'CYBRD1', 'DMT1(SLC11A2)', 'TF', 'TFR2'],
            'actual': ['TFRC', 'STEAP3', 'CYBRD1', 'SLC11A2', 'TF', 'TFR2'],
            'color': COLORS['Iron_Import'],
            'description': '铁摄取（转铁蛋白受体/STEAP铁还原酶）',
        },

        'Iron_Storage': {
            'genes': ['FTH1', 'FTL', 'FTHL', 'PCBP1', 'PCBP2'],
            'actual': ['FTH1', 'FTL', 'PCBP1', 'PCBP2'],
            'color': COLORS['Iron_Storage'],
            'description': '铁储存（铁蛋白重链/轻链）',
        },

        'Iron_Export_Regulation': {
            'genes': ['SLC40A1', 'HAMP', 'HFE', 'HFE2', 'BMP6', 'BMP2', 'TMPRSS6'],
            'actual': ['SLC40A1', 'HAMP', 'HFE', 'HFE2', 'BMP6', 'BMP2', 'TMPRSS6'],
            'color': COLORS['Iron_Export'],
            'description': '铁外排与调控（ferroportin/hepcidin/BMP轴）',
        },

        'Ferroptosis_Driver': {
            'genes': ['ACSL4', 'LPCAT3', 'ALOX12', 'ALOX15', 'HMOX1',
                      'NFE2L2', 'SAT1', 'CISD1', 'CISD2'],
            'actual': ['ACSL4', 'LPCAT3', 'ALOX12', 'ALOX15', 'HMOX1',
                       'NFE2L2', 'SAT1', 'CISD1', 'CISD2'],
            'color': COLORS['Ferroptosis_Driver'],
            'description': '铁死亡驱动（脂质过氧化/铁依赖）',
        },

        'Ferroptosis_Suppressor': {
            'genes': ['GPX4', 'SLC7A11', 'SLC3A2', 'FSP1(AIFM2)', 'GCH1',
                      'DHODH', 'TXNRD1', 'PRNP', 'SESN2', 'HSPA5'],
            'actual': ['GPX4', 'SLC7A11', 'SLC3A2', 'AIFM2', 'GCH1',
                       'DHODH', 'TXNRD1', 'PRNP', 'SESN2', 'HSPA5'],
            'color': COLORS['Ferroptosis_Suppressor'],
            'description': '铁死亡抑制（GPX4/System Xc-/FSP1/GCH1）',
        },

        'Aspirin_Iron_Bridge': {
            'genes': ['PTGS2',  # ★ 铁死亡标志物 = 阿司匹林靶点 = 完美桥接
                      'HAMP',   # 阿司匹林调控铁调素
                      'FTH1', 'FTL',  # 铁蛋白
                      'TFRC',         # 转铁蛋白受体
                      'GPX4',         # 抗氧化/铁死亡
                      'HMOX1'],       # 血红素氧化酶
            'actual': ['PTGS2', 'HAMP', 'FTH1', 'FTL', 'TFRC', 'GPX4', 'HMOX1'],
            'color': '#666666',
            'description': '阿司匹林-铁轴桥接基因',
        },
    }

    return gene_sets


def check_availability(all_expr, gene_sets):
    """检查基因可用性，兼容系列名和实际基因名"""
    print(f"\n  基因可用性:")
    for set_name, info in gene_sets.items():
        # 优先用actual, 其次用genes
        to_check = info.get('actual', info['genes'])
        available = [g for g in to_check if g in all_expr.index]
        missing = [g for g in to_check if g not in all_expr.index]
        # 尝试从基因名中提取标准名 (去掉括号内标注)
        for g in missing:
            if '(' in g:
                stem = g.split('(')[0].strip()
                if stem in all_expr.index:
                    available.append(stem)
                    missing.remove(g)
        info['available'] = available
        print(f"    {set_name}: {len(available)}/{len(to_check)} "
              f"({', '.join(missing) if missing else '全部'})")
    return gene_sets


# =========================
# 3. 差异表达分析
# =========================
def analyze_diff_expression(expr_dict, gene_sets):
    """铁代谢/铁死亡基因在GBM vs LGG中的差异"""
    print("\n" + "="*60)
    print("6.1 铁代谢 & 铁死亡基因: GBM vs LGG差异表达")
    print("="*60)

    all_expr = pd.concat([expr_dict['GBM'], expr_dict['LGG']], axis=1)

    all_results = []
    row_data = []

    for set_name, info in gene_sets.items():
        available = info.get('available', [])
        if not available:
            continue
        print(f"\n  [{set_name}] {info['description']}:")
        for gene in available:
            gbm_v = [all_expr.loc[gene, s] for s in expr_dict['GBM'].columns]
            lgg_v = [all_expr.loc[gene, s] for s in expr_dict['LGG'].columns]
            if len(gbm_v) > 5 and len(lgg_v) > 5:
                stat, p = mannwhitneyu(gbm_v, lgg_v)
                log2fc = np.median(gbm_v) - np.median(lgg_v)
                direction = "↑" if log2fc > 0 else "↓"
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                print(f"    {gene}: GBM_med={np.median(gbm_v):.3f}, LGG_med={np.median(lgg_v):.3f}, "
                      f"log2FC={log2fc:+.3f} {direction} {sig} (P={p:.3e})")
                all_results.append({
                    'Gene': gene, 'Set': set_name,
                    'GBM_median': np.median(gbm_v), 'LGG_median': np.median(lgg_v),
                    'log2FC': log2fc, 'P_value': p,
                })
                for s in expr_dict['GBM'].columns:
                    row_data.append({'Gene': gene, 'Set': set_name, 'Sample': s,
                                     'Expression': all_expr.loc[gene, s], 'Cohort': 'GBM'})
                for s in expr_dict['LGG'].columns:
                    row_data.append({'Gene': gene, 'Set': set_name, 'Sample': s,
                                     'Expression': all_expr.loc[gene, s], 'Cohort': 'LGG'})

    result_df = pd.DataFrame(all_results)
    result_df.to_csv(f'{OUTDIR}/iron_ferroptosis_diff.csv', index=False)
    print(f"\n  [OK] 差异表: {OUTDIR}/iron_ferroptosis_diff.csv")

    # 热图
    if row_data:
        row_df = pd.DataFrame(row_data)
        for set_name in gene_sets:
            sub = row_df[row_df['Set'] == set_name]
            if len(sub) == 0:
                continue
            pivot = sub.groupby(['Gene', 'Cohort'])['Expression'].median().unstack()
            if pivot.shape[0] < 2:
                continue
            pivot['diff'] = pivot['GBM'] - pivot['LGG']
            fig, ax = plt.subplots(figsize=(2.5, max(2, pivot.shape[0]*0.25)))
            diff = pivot['diff'].values
            colors = ['#E53935' if d > 0 else '#4A90D9' for d in diff]
            ax.barh(range(len(diff)), diff, color=colors, height=0.6)
            ax.set_yticks(range(len(diff)))
            ax.set_yticklabels(pivot.index, fontsize=7)
            ax.axvline(0, color='black', linewidth=0.8)
            ax.set_xlabel('GBM vs LGG (Z-score diff)')
            ax.set_title(set_name, fontsize=9)
            plt.tight_layout()
            safe_name = set_name.replace('/', '_')
            fig.savefig(f'{OUTDIR}/bar_{safe_name}.png', dpi=300)
            plt.close()
            print(f'  [OK] bar plot: {OUTDIR}/bar_{safe_name}.png')

    # === 重点可视化: PTGS2作为铁死亡标志物的双重角色 ===
    print(f"\n  [★ 桥接点] PTGS2(COX-2)作为铁死亡标志物的双重角色:")
    print(f"    ① COX-2通路: 阿司匹林靶点 → PGE2合成 → 炎症/肿瘤")
    print(f"    ② 铁死亡标志物: 脂质过氧化应激 → 铁依赖性细胞死亡")
    print(f"    → PTGS2将阿司匹林-COX轴与铁死亡天然桥接!")

    return all_expr, result_df


# =========================
# 4. 评分系统
# =========================
def calculate_scores(all_expr, gene_sets):
    """计算铁代谢/铁死亡各基因集评分"""
    print("\n" + "="*60)
    print("6.2 铁代谢 & 铁死亡评分系统")
    print("="*60)

    scores = {}
    for set_name, info in gene_sets.items():
        available = info.get('available', [])
        if len(available) < 2:
            continue
        expr_z = all_expr.loc[available].apply(stats.zscore, axis=1, nan_policy='omit')
        scores[set_name] = expr_z.mean(axis=0)
        print(f"  {set_name} ({len(available)} genes): "
              f"range [{scores[set_name].min():.3f}, {scores[set_name].max():.3f}]")

    # 综合评分
    all_iron = []
    for info in [gene_sets.get('Iron_Uptake', {}),
                 gene_sets.get('Iron_Storage', {}),
                 gene_sets.get('Iron_Export_Regulation', {})]:
        all_iron.extend(info.get('available', []))
    all_iron = list(set(all_iron) - {'PTGS2'})
    if len(all_iron) >= 3:
        scores['Iron_Metabolism_Global'] = all_expr.loc[all_iron].apply(
            stats.zscore, axis=1, nan_policy='omit').mean(axis=0)
        print(f"  Iron_Metabolism_Global ({len(all_iron)} genes): 综合铁代谢评分")

    all_ferroptosis = []
    for info in [gene_sets.get('Ferroptosis_Driver', {}),
                 gene_sets.get('Ferroptosis_Suppressor', {})]:
        all_ferroptosis.extend(info.get('available', []))
    all_ferroptosis = list(set(all_ferroptosis))
    if len(all_ferroptosis) >= 3:
        scores['Ferroptosis_Score'] = all_expr.loc[all_ferroptosis].apply(
            stats.zscore, axis=1, nan_policy='omit').mean(axis=0)
        print(f"  Ferroptosis_Score ({len(all_ferroptosis)} genes): 综合铁死亡评分")

    # 铁死亡脆弱性评分 (驱动 - 抑制)
    drivers = gene_sets.get('Ferroptosis_Driver', {}).get('available', [])
    suppressors = gene_sets.get('Ferroptosis_Suppressor', {}).get('available', [])
    if drivers and suppressors:
        driver_z = all_expr.loc[drivers].apply(stats.zscore, axis=1, nan_policy='omit').mean(axis=0)
        sup_z = all_expr.loc[suppressors].apply(stats.zscore, axis=1, nan_policy='omit').mean(axis=0)
        # 正分 = 铁死亡脆弱性高 (驱动>抑制)
        # 负分 = 铁死亡抵抗 (抑制>驱动)
        scores['Ferroptosis_Vulnerability'] = driver_z - sup_z
        print(f"  Ferroptosis_Vulnerability: 铁死亡脆弱性评分 "
              f"(正分=脆弱, 负分=抵抗)")

    scores_df = pd.DataFrame(scores)
    scores_df.to_csv(f'{OUTDIR}/iron_ferroptosis_scores.csv')
    print(f"  [OK] 评分表: {OUTDIR}/iron_ferroptosis_scores.csv")
    return scores_df


# =========================
# 5. 桥接分析: 铁死亡评分 ↔ COX通路/免疫特征
# =========================
def bridge_analysis(all_expr, scores_df):
    """铁代谢/铁死亡评分与COX通路/免疫特征的相关性"""
    print("\n" + "="*60)
    print("6.3 桥接分析: 铁代谢/铁死亡 vs COX通路 & 免疫")
    print("="*60)

    common_s = [s for s in scores_df.index if s in all_expr.columns]

    # === 与COX通路基因的相关性 ===
    cox_genes = ['PTGS1', 'PTGS2', 'PTGES', 'PTGER1', 'PTGER2', 'PTGER4', 'HPGD']
    available_cox = [g for g in cox_genes if g in all_expr.index]

    print(f"\n  铁评分 vs COX通路基因:")
    bridge_results = []
    for score_col in scores_df.columns:
        score_v = scores_df.loc[common_s, score_col]
        for gene in available_cox:
            g_v = all_expr.loc[gene, common_s]
            mask = pd.notna(score_v) & pd.notna(g_v)
            if mask.sum() < 5:
                continue
            r, p = pearsonr(score_v[mask], g_v[mask])
            bridge_results.append({
                'Score': score_col, 'Gene': gene,
                'Pearson_r': r, 'P_value': p,
            })
            if p < 0.001:
                direction = "+" if r > 0 else "-"
                print(f"    {score_col} vs {gene}: r={r:.3f} ({direction}), P={p:.3e}")

    # === 与免疫特征的相关性 (复用线3的免疫标志物) ===
    immune_sigs = {
        'CD8+ T': ['CD8A', 'GZMB', 'PRF1', 'IFNG'],
        'Treg': ['FOXP3', 'IL2RA', 'CTLA4'],
        'M1_Mφ': ['NOS2', 'TNF', 'STAT1'],
        'M2_Mφ': ['CD163', 'ARG1', 'MRC1', 'IL10'],
        'MDSC': ['CD33', 'S100A8', 'S100A9'],
        'Checkpoint': ['PDCD1', 'CD274', 'HAVCR2', 'LAG3'],
    }

    print(f"\n  铁评分 vs 免疫特征:")
    for sig_name, genes in immune_sigs.items():
        available = [g for g in genes if g in all_expr.index]
        if len(available) < 2:
            continue
        imm_score = all_expr.loc[available, common_s].mean(axis=0)
        for score_col in ['Iron_Metabolism_Global', 'Ferroptosis_Score',
                          'Ferroptosis_Vulnerability']:
            if score_col not in scores_df.columns:
                continue
            gs_v = scores_df.loc[common_s, score_col]
            mask = pd.notna(gs_v) & pd.notna(imm_score)
            if mask.sum() < 5:
                continue
            r, p = pearsonr(gs_v[mask], imm_score[mask])
            bridge_results.append({
                'Score': score_col, 'Gene': sig_name,
                'Pearson_r': r, 'P_value': p,
            })
            if p < 0.01:
                direction = "+" if r > 0 else "-"
                print(f"    {score_col} vs {sig_name}: r={r:.3f} ({direction}), P={p:.3e}")

    # 保存
    br_df = pd.DataFrame(bridge_results)
    br_df.to_csv(f'{OUTDIR}/iron_cox_immune_bridge.csv', index=False)
    print(f"\n  [OK] 桥接分析表: {OUTDIR}/iron_cox_immune_bridge.csv")

    print("  [OK] 桥接分析完成, 数据已保存在CSV")
    return br_df


# =========================
# 6. 生存分析
# =========================
def survival_analysis(all_expr, scores_df, clin_dict):
    """铁代谢/铁死亡评分与预后"""
    print("\n" + "="*60)
    print("6.4 铁代谢 & 铁死亡评分与预后")
    print("="*60)

    all_clin = pd.concat([clin_dict['GBM'], clin_dict['LGG']])

    # 提取OS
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

    surv_results = []
    for col in scores_df.columns:
        common_s = [s for s in scores_df.index if s in all_clin.index]
        surv = pd.DataFrame({
            'Score': scores_df.loc[common_s, col],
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
        direction = "Favorable" if high_med_os > low_med_os else "Unfavorable"
        print(f"  {col}: {direction} (High={high_med_os:.0f}d vs Low={low_med_os:.0f}d, "
              f"P={p_val:.4e})")

        surv_results.append({
            'Signature': col, 'Direction': direction,
            'High_median_OS': high_med_os, 'Low_median_OS': low_med_os,
            'Logrank_P': p_val,
        })

        if p_val < 0.05:
            fig, ax = plt.subplots(figsize=(4, 3.5))
            kmf_h = KaplanMeierFitter()
            kmf_l = KaplanMeierFitter()
            kmf_h.fit(high['OS_time'], high['OS_event'],
                      label=f'{col} High (n={len(high)})')
            kmf_l.fit(low['OS_time'], low['OS_event'],
                      label=f'{col} Low (n={len(low)})')
            kmf_h.plot_survival_function(ax=ax, color=COLORS['High'])
            kmf_l.plot_survival_function(ax=ax, color=COLORS['Low'])
            ax.annotate(f'Log-rank P={p_val:.2e}', xy=(0.5, 0.1),
                        xycoords='axes fraction', ha='center', fontsize=8, style='italic')
            ax.set_title(f'{col}: Iron/Ferroptosis & Survival')
            ax.set_xlabel('Days')
            ax.set_ylabel('Overall Survival')
            ax.legend(fontsize=7)
            plt.tight_layout()
            safe_name = col.replace('/', '_').replace(' ', '_')
            fig.savefig(f'{OUTDIR}/km_{safe_name}.png', dpi=300)
            plt.close()
            print(f"    [OK] KM: {OUTDIR}/km_{safe_name}.png")

    rs_df = pd.DataFrame(surv_results)
    if len(rs_df) > 0:
        rs_df.to_csv(f'{OUTDIR}/iron_ferroptosis_survival.csv', index=False)
        print(f"  [OK] 生存汇总: {OUTDIR}/iron_ferroptosis_survival.csv")

    return rs_df


# =========================
# 7. 主函数
# =========================
def main():
    print("="*60)
    print("线6: 铁代谢 & 铁死亡通路分析")
    print("—— 阿司匹林的COX非依赖机制探索")
    print("="*60)

    # Step 1
    print("\n[Step 1] 加载TCGA数据...")
    expr_dict, clin_dict = load_data()
    all_expr = pd.concat([expr_dict['GBM'], expr_dict['LGG']], axis=1)

    # Step 2
    print("\n[Step 2] 定义铁代谢/铁死亡基因集...")
    gene_sets = define_gene_sets()
    gene_sets = check_availability(all_expr, gene_sets)

    # Step 3
    print("\n[Step 3] GBM vs LGG差异表达...")
    _, diff_df = analyze_diff_expression(expr_dict, gene_sets)

    # Step 4
    print("\n[Step 4] 评分系统...")
    scores_df = calculate_scores(all_expr, gene_sets)

    # Step 5
    print("\n[Step 5] 桥接分析...")
    bridge_df = bridge_analysis(all_expr, scores_df)

    # Step 6
    print("\n[Step 6] 生存分析...")
    surv_df = survival_analysis(all_expr, scores_df, clin_dict)

    # === 总结 ===
    print(f"\n{'='*60}")
    print("【线6完成 — 铁代谢 & 铁死亡分析】")
    print(f"{'='*60}")
    print(f"  输出目录: {OUTDIR}/")
    print(f"  核心桥接逻辑:")
    print(f"    PTGS2(COX-2) = 阿司匹林靶点 ∩ 铁死亡标志物")
    print(f"    → 铁代谢/铁死亡评分与COX通路的相关性")
    print(f"    → 各评分与免疫微环境的关联")
    print(f"    → 各评分与预后的关系")
    print(f"\n  下一步: 整合全部6条分析管线结果 -> 论文/标书")

    # 保存内存记录
    with open(f'{OUTDIR}/analysis_summary.txt', 'w') as f:
        f.write("线6: 铁代谢&铁死亡分析完成\n")
        f.write(f"基因集: {list(gene_sets.keys())}\n")
        f.write(f"评分维度: {list(scores_df.columns)}\n")
        f.write(f"桥接分析: {OUTDIR}/iron_cox_immune_bridge.csv\n")
        f.write(f"生存分析: {OUTDIR}/iron_ferroptosis_survival.csv\n")
    print(f"  [OK] 分析摘要: {OUTDIR}/analysis_summary.txt")


if __name__ == "__main__":
    main()
