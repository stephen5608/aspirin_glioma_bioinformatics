# Aspirin-Glioma Multi-Omics Bioinformatics

Core analysis scripts for "The Aspirin-NEO1/HAMP Iron Regulatory Axis in Glioma: A Multi-Omics Integrative Analysis Linking COX-2 Inhibition to Ferroptosis Vulnerability"

## Pipeline Overview

| Script | Analysis |
|--------|----------|
| line1_cox2_bbb_analysis.py | COX-2/PGE2 pathway + BBB characterization |
| line2_aspirin_signature_geo.py | GEO aspirin-response signatures |
| line3_cox_pathway_comprehensive.py | COX pathway + molecular subtypes |
| line5_mendelian_randomization.py | Mendelian randomization (PTGS2→glioma) |
| line6_iron_ferroptosis.py | Iron metabolism + ferroptosis scoring |
| cgga_validation.py | CGGA external validation |
| cptac_proteomics_analysis.py | CPTAC proteomics validation |
| methylation_analysis.py | HM450K DNA methylation analysis |
| scrna_seq_validation.py | Single-cell RNA-seq (GSE131928) |
| drug_virtual_screening.py | Virtual drug screening (DGIdb + GDSC) |
| ml_integration.py | LASSO Cox + Random Forest |
| gsea_analysis.py | Gene set enrichment analysis |
| xcell_analysis.py | Immune deconvolution (xCell/ssGSEA) |
| estimate_analysis.py | ESTIMATE tumor purity analysis |
| run_visium_analysis.py | Spatial transcriptomics (Visium) |
| multi_omics_integration.py | Multi-omics evidence integration |
| neo1_axis_analysis.py | NEO1/HAMP axis characterization |

## Data Sources
- TCGA (UCSC Xena): transcriptomics, HM450K methylation
- CPTAC: GBM proteomics  
- GEO: GSE131928 (scRNA-seq), GSE198434, GSE71571
- IEU OpenGWAS: glioma GWAS (ieu-a-3040)
- CGGA: mRNAseq_693 validation cohort
