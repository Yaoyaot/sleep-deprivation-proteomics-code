# Sleep Deprivation Multi-tissue Proteomics Analysis

Core analysis and plotting scripts for a multi-tissue proteomics study of sleep deprivation.

The repository contains code for:

- preprocessing proteomics tables and calculating tissue perturbation scores;
- EWM-TOPSIS severity ranking with bootstrap stability analysis;
- GSEA/pathway trajectory analysis;
- representative and supplementary network analysis;
- generation of manuscript figures and tables.

Raw proteomics files, generated figures, manuscript drafts, cache files, and local IDE files are not included in this code release.

## Repository Layout

```text
.
├── src/        # Core analysis, figure, and table scripts
├── data/       # Place raw input .xlsx files here, not tracked by git
├── Tables/     # Generated table outputs, not tracked by git
└── Figures/    # Generated figure outputs, not tracked by git
```

## Expected Input Data

Place tissue-timepoint proteomics files in `data/` using the naming pattern:

```text
<tissue>_<timepoint>.xlsx
```

Examples:

```text
intestine_A.xlsx
Hippocampus_E.xlsx
Cerebral cortex_D.xlsx
```

Each file is expected to contain at least these columns:

- `Accession`
- `Gene Name`
- `q-value`
- `pathway_description`
- experimental sample columns such as `A1`, `A2`, ...
- control sample columns such as `Control1`, `Control2`, ...

The timepoint order used by the scoring pipeline is `A`, `B`, `C`, `D`, `E`.

## Main Workflow

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the core scoring and bootstrap stability analysis:

```bash
python src/data_preprocessing_scoring.py
```

This generates:

- `results_scores_new.csv`
- `final_ranking_bootstrap_new.csv`
- `bootstrap_scores_new.csv`
- `Tables/Table2_bootstrap_new.csv`

Generate final figures and tables as needed:

```bash
python src/fig1b_tissue_dep_overview.py
python src/fig1c_pca_array.py
python src/fig2_combined.py
python src/fig3_temporal_dynamics.py
python src/fig4_pathway_integration.py
python src/fig5_combined_all_tissues.py
python src/fig6_representative_network.py
python src/fig7_resilience_landscape.py
python src/figs1_quality_control.py
python src/figs3_volcano_array.py

python src/table1_protein_dep_summary.py
python src/table3_top_pathways.py
python src/table4_conserved_genes.py
python src/tables1_all_deps.py
python src/tables2_all_pathways.py
```

Some pathway and network scripts require precomputed GSEA cache files or online access to external services such as STRING and mygene.info.

## Script Name Mapping

The original working scripts were renamed for a cleaner public release:

| Public script | Purpose |
| --- | --- |
| `data_preprocessing_scoring.py` | Data loading, perturbation scoring, EWM-TOPSIS ranking, bootstrap stability |
| `fig1b_tissue_dep_overview.py` | Tissue-level DEP overview |
| `fig1c_pca_array.py` | PCA array by tissue |
| `fig2_combined.py` | Global severity and perturbation signature figure |
| `fig3_temporal_dynamics.py` | Temporal dynamics figure |
| `fig4_pathway_integration.py` | Cross-tissue pathway integration figure |
| `fig5_combined_all_tissues.py` | All-tissue pathway/protein response figure |
| `fig6_representative_network.py` | Representative conserved hub gene sharing and PPI network |
| `fig7_resilience_landscape.py` | Resilience landscape and late-stage pathway contrast |
| `figs1_quality_control.py` | Supplementary quality-control figure |
| `figs3_volcano_array.py` | Supplementary all-tissue volcano array |
| `figs4_string_ppi_all_tissues.py` | Supplementary STRING-based PPI network helper |
| `figs4_string_style.py` | STRING image download/assembly helper |

## Notes

- The current primary statistical stability workflow is bootstrap resampling with seed `24`; permutation testing is retained only as a historical/sensitivity function.
- Global scoring and major summary figures are designed to include all available tissues.
- Figure 6 is a representative gene-set network and should not be interpreted as the full global conserved-gene statistic; the full sharing statistics are reported by the table scripts.

