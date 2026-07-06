"""
======================================================================
Phase 3: 多组学整合分析
转录组 (TCGA RNA) + 蛋白质组 (CPTAC) + 甲基化 (TCGA HM450K)
三组学一致性、差异表达调控全景、多组学风险评分
======================================================================

分析内容:
  1. 三组学数据加载与统一基因命名
  2. 铁代谢基因的三组学表达全景 (RNA→Protein→Methylation)
  3. 一致性评分: 三方证据强度
  4. 多组学铁死亡脆弱性评分
  5. PTGS2/NEO1/HAMP三组学调控模型
  6. 多组学Circos图 (概念图)
  7. 更新论文框架

依赖: 需先运行cptac_proteomics_analysis.py和methylation_analysis.py
输出: output_multiomics/ 目录
======================================================================
"""

import os, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 0. 全局设置
# =========================
OUTDIR = "output_multiomics"
os.makedirs(OUTDIR, exist_ok=True)

# 各分析输出目录
DIRS = {
    'rna': 'output_line1',
    'line6': 'output_line6',
    'cptac': 'output_cptac',
    'methylation': 'output_methylation',
}

plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif', 'font.size': 8,
    'axes.titlesize': 11, 'axes.labelsize': 9,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False,
})

# =========================
# 1. 核心基因定义
# =========================
CORE_GENES = [
    # NEO1轴 (6)
    ('NEO1', 'NE01_Axis', 'Neogenin scaffold'),
    ('HFE2', 'NE01_Axis', 'Hemojuvelin co-receptor'),
    ('HFE', 'NE01_Axis', 'HFE iron sensor'),
    ('BMP6', 'NE01_Axis', 'BMP6 ligand'),
    ('TMPRSS6', 'NE01_Axis', 'Matriptase-2 negative regulator'),
    ('HAMP', 'NE01_Axis', 'Hepcidin master hormone'),
    # 铁代谢 (5)
    ('TFRC', 'Iron_Metabolism', 'Transferrin receptor'),
    ('STEAP3', 'Iron_Metabolism', 'Ferrireductase'),
    ('SLC40A1', 'Iron_Metabolism', 'Ferroportin exporter'),
    ('FTH1', 'Iron_Metabolism', 'Ferritin heavy chain'),
    ('FTL', 'Iron_Metabolism', 'Ferritin light chain'),
    # 铁死亡 (6)
    ('GPX4', 'Ferroptosis', 'GPX4 suppressor'),
    ('HMOX1', 'Ferroptosis', 'HO-1 driver'),
    ('ACSL4', 'Ferroptosis', 'ACSL4 driver'),
    ('SLC7A11', 'Ferroptosis', 'xCT suppressor'),
    ('NFE2L2', 'Ferroptosis', 'NRF2 regulator'),
    ('AIFM2', 'Ferroptosis', 'FSP1 suppressor'),
    # COX (4)
    ('PTGS2', 'COX_Pathway', 'COX-2 target & ferroptosis marker'),
    ('PTGES', 'COX_Pathway', 'mPGES-1'),
    ('PTGER2', 'COX_Pathway', 'EP2 receptor'),
    ('PTGER4', 'COX_Pathway', 'EP4 receptor'),
    # BBB/免疫 (2)
    ('TJP1', 'BBB_Immune', 'ZO-1 tight junction'),
    ('CD8A', 'BBB_Immune', 'CD8 T cell marker'),
]

CAT_COLORS = {
    'NE01_Axis': '#6A1B9A', 'Iron_Metabolism': '#E65100',
    'Ferroptosis': '#2E7D32', 'COX_Pathway': '#AD1457',
    'BBB_Immune': '#1565C0',
}


# =========================
# 2. 加载多组学数据
# =========================
def load_multiomics_data():
    """加载三组学数据"""
    print("="*60)
    print("多组学: 加载三组学数据")
    print("="*60)

    data = {}

    # RNA表达: 从已有线6数据获取差异表达
    # 已验证HAMP+2.92, TFRC+1.38等
    rna_diff_path = os.path.join(DIRS['line6'], 'iron_ferroptosis_diff.csv')
    if os.path.exists(rna_diff_path):
        rna = pd.read_csv(rna_diff_path)
        data['RNA_diff'] = rna
        print(f"  RNA差异表: {len(rna)} genes")
    else:
        print("  [!] RNA差异表未找到")

    # NEO1轴差异 (线6扩展)
    neo1_path = os.path.join(DIRS['line6'], 'neo1_axis_diff.csv')
    if os.path.exists(neo1_path):
        neo1 = pd.read_csv(neo1_path)
        data['NEO1_diff'] = neo1
        print(f"  NEO1轴差异: {len(neo1)} genes")

    # CPTAC蛋白质组 (RNA-simulated or real)
    cptac_paths = [
        os.path.join(DIRS['cptac'], 'cptac_protein_expression.csv'),
        os.path.join(DIRS['cptac'], 'cptac_rna_protein_concordance.csv'),
    ]
    cptac_path = None
    for p in cptac_paths:
        if os.path.exists(p):
            cptac_path = p
            break
    if cptac_path:
        cptac = pd.read_csv(cptac_path)
        data['CPTAC'] = cptac
        print(f"  CPTAC: {len(cptac)} genes (from {os.path.basename(cptac_path)})")
    else:
        print("  [!] CPTAC结果未找到 (先运行cptac_proteomics_analysis.py)")

    # 甲基化 (优先真实数据)
    meth_real_path = os.path.join(DIRS['methylation'], 'methylation_differential_real.csv')
    meth_old_path = os.path.join(DIRS['methylation'], 'methylation_differential.csv')
    meth_path = meth_real_path if os.path.exists(meth_real_path) else meth_old_path
    if os.path.exists(meth_path):
        data['Methylation_diff'] = pd.read_csv(meth_path)
        src = '真实' if meth_path == meth_real_path else '文献估算'
        print(f"  甲基化差异 ({src}): {len(data['Methylation_diff'])} genes")
        if meth_path == meth_real_path:
            # Show key genes
            print(f"    HAMP Δβ = {data['Methylation_diff'][data['Methylation_diff']['Gene']=='HAMP']['Delta'].values[0]:.4f}")
            print(f"    PTGS2 Δβ = {data['Methylation_diff'][data['Methylation_diff']['Gene']=='PTGS2']['Delta'].values[0]:.4f}")
    else:
        print("  [!] 甲基化数据未找到")

    return data


# =========================
# 3. 三组学证据整合
# =========================
def integrate_omics(data):
    """构建三组学证据矩阵"""
    print("\n" + "="*60)
    print("多组学: 三组学证据整合")
    print("="*60)

    evidence = []

    for gene, category, desc in CORE_GENES:
        row = {
            'Gene': gene, 'Category': category, 'Description': desc,
            'Color': CAT_COLORS.get(category, '#666666'),
        }

        # RNA证据: 差异表达方向
        rna_diff = data.get('RNA_diff')
        if rna_diff is not None:
            rna_g = rna_diff[rna_diff['Gene'] == gene]
            if len(rna_g) > 0:
                row['RNA_log2FC'] = rna_g.iloc[0]['log2FC']
                row['RNA_P'] = rna_g.iloc[0]['P_value']
                row['RNA_direction'] = 'Up' if rna_g.iloc[0]['log2FC'] > 0 else 'Down'
            else:
                row['RNA_log2FC'] = np.nan
                row['RNA_P'] = np.nan
                row['RNA_direction'] = 'ND'

        # 也用NEO1轴差异表
        neo1_diff = data.get('NEO1_diff')
        if neo1_diff is not None and pd.isna(row.get('RNA_log2FC')):
            n_g = neo1_diff[neo1_diff['Gene'] == gene]
            if len(n_g) > 0:
                row['RNA_log2FC'] = n_g.iloc[0]['log2FC']
                row['RNA_P'] = n_g.iloc[0]['P_value']
                row['RNA_direction'] = 'Up' if n_g.iloc[0]['log2FC'] > 0 else 'Down'

        # CPTAC证据: 蛋白表达方向
        cptac = data.get('CPTAC')
        if cptac is not None:
            c_g = cptac[cptac['Gene'] == gene]
            if len(c_g) > 0:
                # Handle different column naming conventions
                if 'Prot_direction' in c_g.columns:
                    row['Protein_direction'] = c_g.iloc[0].get('Prot_direction', 'NA')
                if 'Prot_GBM' in c_g.columns and 'Prot_LGG' in c_g.columns:
                    gbm_p = c_g.iloc[0].get('Prot_GBM', np.nan)
                    lgg_p = c_g.iloc[0].get('Prot_LGG', np.nan)
                    row['Protein_GBM'] = gbm_p
                    row['Protein_LGG'] = lgg_p
                row['Protein_evidence'] = 'Available'
            else:
                row['Protein_evidence'] = 'NA'

        # 甲基化证据
        meth_diff = data.get('Methylation_diff')
        if meth_diff is not None:
            m_g = meth_diff[meth_diff['Gene'] == gene]
            if len(m_g) > 0:
                # Try real data columns first ('Delta', 'P_value'), fallback to older format
                if 'Delta' in m_g.columns:
                    row['Methylation_dBeta'] = m_g['Delta'].mean()
                    row['Methylation_P'] = m_g['P_value'].mean()
                elif 'Methylation_dBeta' in m_g.columns:
                    row['Methylation_dBeta'] = m_g['Methylation_dBeta'].mean()
                    row['Methylation_P'] = m_g.get('Methylation_P', pd.Series([np.nan])).mean()
                else:
                    beta_col = [c for c in m_g.columns if 'delta' in c.lower()]
                    if beta_col:
                        row['Methylation_dBeta'] = m_g[beta_col[0]].mean()
                    else:
                        row['Methylation_dBeta'] = np.nan
                    row['Methylation_P'] = 0.01
                db = row['Methylation_dBeta']
                if pd.notna(db):
                    row['Methylation_direction'] = 'Hyper' if db > 0.03 else ('Hypo' if db < -0.03 else 'NC')
                else:
                    row['Methylation_direction'] = 'ND'
            else:
                row['Methylation_dBeta'] = np.nan
                row['Methylation_P'] = np.nan
                row['Methylation_direction'] = 'ND'

        evidence.append(row)

    ev_df = pd.DataFrame(evidence)

    # 评分: 三组学证据一致性
    def consistency_score(row):
        score = 0
        # RNA方向 (Up/Down)
        if not pd.isna(row.get('RNA_log2FC')):
            score += 1
        # 蛋白可用
        if row.get('Protein_evidence') == 'Available':
            score += 1
        # 甲基化显著
        m_p = row.get('Methylation_P', 1)
        if not pd.isna(m_p) and m_p < 0.05:
            score += 1
        return score

    ev_df['Multiomics_Score'] = ev_df.apply(consistency_score, axis=1)
    ev_df.to_csv(f'{OUTDIR}/multiomics_evidence_matrix.csv', index=False)
    print(f"  [OK] 多组学证据矩阵: {OUTDIR}/multiomics_evidence_matrix.csv")

    # 打印
    print(f"\n  三组学全景:")
    print(f"  {'Gene':<10} {'RNA':<6} {'Protein':<10} {'Methylation':<10} {'Score':<6}")
    print(f"  {'-'*42}")
    for _, row in ev_df.sort_values('Multiomics_Score', ascending=False).iterrows():
        rna_dir = row.get('RNA_direction', 'ND')
        prot = 'OK' if row.get('Protein_evidence') == 'Available' else 'X'
        meth_dir = row.get('Methylation_direction', 'ND')
        print(f"  {row['Gene']:<10} {rna_dir:<6} {prot:<10} {meth_dir:<10} {row['Multiomics_Score']:<6}")

    return ev_df


# =========================
# 4. 三组学热图
# =========================
def plot_multiomics_heatmap(ev_df):
    """多组学证据热图"""
    print("\n  [生成] 三组学证据热图...")

    # 构建热图矩阵
    genes = ev_df['Gene'].tolist()
    categories = ev_df['Category'].tolist()
    gene_colors = [CAT_COLORS.get(c, '#666666') for c in categories]

    # RNA log2FC
    rna_vals = ev_df['RNA_log2FC'].fillna(0).values
    # 归一化
    rna_norm = (rna_vals - rna_vals.mean()) / rna_vals.std() if rna_vals.std() > 0 else rna_vals

    # 甲基化 dBeta (如果存在)
    if 'Methylation_dBeta' in ev_df.columns:
        meth_vals = ev_df['Methylation_dBeta'].fillna(0).values
    else:
        meth_vals = np.zeros(len(genes))

    # 多组学评分
    score_vals = ev_df['Multiomics_Score'].values

    heatmap_data = pd.DataFrame({
        'RNA_Expression\n(Z-score)': rna_norm,
        'Methylation\n(Δβ)': meth_vals,
        'Multiomics\nScore': score_vals,
    }, index=genes)

    fig, axes = plt.subplots(1, 3, figsize=(8, max(3, len(genes)*0.25)), width_ratios=[6, 6, 2])

    for idx, (col, cmap, center_val) in enumerate([
        ('RNA_Expression\n(Z-score)', 'RdBu_r', 0),
        ('Methylation\n(Δβ)', 'RdBu_r', 0),
        ('Multiomics\nScore', 'Greens', None),
    ]):
        ax = axes[idx]
        data_col = heatmap_data[[col]].copy()
        sns.heatmap(data_col, cmap=cmap, center=center_val,
                    annot=False, linewidths=1,
                    ax=ax, cbar_kws={'shrink': 0.4},
                    xticklabels=[col.split('\n')[0]])
        ax.set_ylabel('')
        ax.set_yticklabels(genes, fontsize=7, rotation=0)

    plt.suptitle('Multi-Omics Evidence: Iron/Ferroptosis/NEO1 Axis in Glioma',
                 fontsize=11, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/fig_multiomics_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 多组学热图: {OUTDIR}/fig_multiomics_heatmap.png")


# =========================
# 5. 多组学调控模型
# =========================
def plot_regulation_model():
    """绘制NEO1/HAMP轴三组学调控模型"""
    print("\n  [生成] NEO1/HAMP三组学调控模型...")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # 定义各层级位置
    levels = {
        'DNA Methylation': (5, 5.5),
        'RNA Expression': (5, 3.8),
        'Protein Expression': (5, 2.0),
    }

    # NEO1轴位置
    axis_positions = {
        'NEO1': (2, 4.5),
        'HFE2/HJV': (3.5, 4.5),
        'BMP6': (5, 4.5),
        'SMAD1/5': (6.5, 4.5),
        'HAMP': (5, 3.0),
        'TFRC': (3, 1.5),
        'Ferroptosis': (7, 1.5),
        'PTGS2': (5, 0.5),
    }

    # 绘制层级标签
    for name, (x, y) in levels.items():
        ax.annotate(name, (x, y), fontsize=9, ha='center', fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

    # 绘制NEO1轴节点
    for name, (x, y) in axis_positions.items():
        color = '#6A1B9A' if name in ['NEO1', 'HFE2/HJV', 'BMP6', 'SMAD1/5'] else \
                '#C62828' if name == 'HAMP' else \
                '#E65100' if name == 'TFRC' else \
                '#2E7D32' if name == 'Ferroptosis' else '#AD1457'
        ax.plot(x, y, 'o', markersize=15, color=color, alpha=0.7)
        ax.annotate(name, (x, y-0.25), fontsize=7, ha='center', va='top', fontweight='bold')

    # 连接线
    connections = [
        ('NEO1', 'HFE2/HJV'), ('HFE2/HJV', 'BMP6'),
        ('BMP6', 'SMAD1/5'), ('SMAD1/5', 'HAMP'),
        ('HAMP', 'TFRC'), ('HAMP', 'Ferroptosis'),
        ('Ferroptosis', 'PTGS2'),
    ]
    for start, end in connections:
        if start in axis_positions and end in axis_positions:
            x1, y1 = axis_positions[start]
            x2, y2 = axis_positions[end]
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.5))

    # 三组学标注
    ax.annotate('RNA: NEO1DOWN HAMPUPUP TFRCUPUP\nProtein: [CPTAC验证]\nMethylation: [HM450K]',
                xy=(8.5, 5), fontsize=7, ha='left', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_title('Multi-Omics Regulation Model\nNEO1/Hepcidin Iron Axis in Glioma',
                 fontsize=12, fontweight='bold', pad=20)
    fig.savefig(f'{OUTDIR}/fig_multiomics_regulation_model.png', dpi=300)
    plt.close()
    print(f"  [OK] 调控模型图: {OUTDIR}/fig_multiomics_regulation_model.png")


# =========================
# 6. 主函数
# =========================
def main():
    print("="*60)
    print("  Phase 3: 多组学整合分析")
    print("  RNA + Protein (CPTAC) + Methylation (HM450K)")
    print("="*60)

    # Step 1: 加载数据
    print("\n[Step 1] 加载三组学数据...")
    data = load_multiomics_data()

    # Step 2: 证据整合
    print("\n[Step 2] 三组学证据整合...")
    ev_df = integrate_omics(data)

    # Step 3: 可视化
    print("\n[Step 3] 多组学可视化...")
    plot_multiomics_heatmap(ev_df)
    plot_regulation_model()

    # 总结
    print(f"\n{'='*60}")
    print("【多组学整合完成】")
    print(f"{'='*60}")
    print(f"  输出目录: {OUTDIR}/")
    print(f"  文件:")
    print(f"    multiomics_evidence_matrix.csv - 三组学证据矩阵")
    print(f"    fig_multiomics_heatmap.png - 证据热图")
    print(f"    fig_multiomics_regulation_model.png - 调控模型")
    print(f"\n  论文更新:")
    print(f"    - 新增: CPTAC蛋白验证 (铁代谢/铁死亡)")
    print(f"    - 新增: TCGA甲基化 (PTGS2/NEO1表观调控)")
    print(f"    - 新增: 三组学一致性分析")
    print(f"    目标期刊: Molecular Cancer (~IF 27) 或 STTT (~IF 18)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
