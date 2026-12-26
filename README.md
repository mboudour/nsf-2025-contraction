# Institutional Participation beyond Proportional Thinning in the 2025–2026 Contraction of NSF Funding

Code and derived data for the paper by Moses Boudourides (Northwestern University).

The paper uses every NSF award made in fiscal years 2011–2026, reconstructs multi-institution
collaborative projects as hyperedges on institutions, and asks how the FY2025–FY2026 contraction
of NSF funding reached institutions: through the loss of volume alone, or through exclusion beyond
it, and with what role for recurring collaboration.

## Pipeline

Run the scripts from the repository root, in this order.

| Script | What it does | Main outputs |
|---|---|---|
| `scripts/step1_download_nsf.py` | First, month-by-month harvest (kept as seed; incomplete because the API pages in an unstable order) | `data/raw/api_v2/` |
| `scripts/step1b_complete_harvest.py` | Complete harvest, day by day, each day re-read until it matches the API total | `data/raw/api_v3/` |
| `scripts/step2_clean_parse.py` | One row per award; fiscal year, amounts, directorate, institution keys, program tags removed from titles | `data/processed/awards.parquet` |
| `scripts/step3_reconstruct_projects.py` | Removes transfers (`--transfer strict/prefix/none`); links collaborative awards into projects of at most 365 days | `data/processed/projects.parquet`, `awards_analysis.parquet` |
| `scripts/step4_classify_institutions.py` | Matches institutions to IPEDS 2023; Carnegie tier, MSI, EPSCoR; flags ambiguous matches | `data/processed/institutions_class.csv` |
| `scripts/step5_topics.py` | Keyword flags, NSF terminations list, NMF topics fitted on FY2011–2024 | `data/processed/award_topics.parquet`, `topics.csv` |
| `scripts/step6_analysis.py` | All analyses: participation and concentration (A), volume-conditioned benchmark (B), receiving a new award and embeddedness (C), PPML panel and event study (D), hyperevent model (E), tier mixing (F), re-entry (G) | `data/results/` |
| `scripts/step6b_revision.py` | Second-revision analyses: benchmark variants and stress test (H), re-entry benchmark (I), frozen-network models, contrasts, severity, logit (J), rolling contrasts (K), year-specific slopes (L), PPML contrasts and EPSCoR event study (M), concentration (N), corrected hyperevent model (O), collaborative participation (P), MSI contrasts (Q) | `data/results2/` |
| `scripts/step6c_revision3.py` | Severity with year-specific slopes (S), frozen-design logits (G), route counts (R), frozen models under construction sensitivities (F), hyperevent model with the exact sampled-alternatives correction (O) | `data/results3/` |
| `scripts/step6d_offset_simulation.py` | Simulation check of the hyperevent sampling correction | `data/results3/O_offset_simulation.csv` |
| `scripts/step6e_revision5.py` | Non-disjoint route outcomes and raw gradient (N), hyperevent model pooled across draws with a project bootstrap (B), controls drawn from institutions funded in the event year (P) | `data/results3/` |
| `scripts/step7_sensitivity_table.py` | Key estimates across sensitivity runs (see below) | `data/results/sensitivity_table.csv` |
| `scripts/step8_figures.py` | Figures 1–4 and S1 | `figures/` |
| `scripts/step8c_si_tables.py` | LaTeX tables S1–S17 | `manuscript/si_tables/` |
| `scripts/step8d_si_tables2.py` | LaTeX tables S0 and S18–S31 | `manuscript/si_tables/` |
| `scripts/make_docx.py` | Anonymized Word manuscript and title page for journal submission | `manuscript/*.docx` |

`scripts/nsf_core.py` holds the shared loading and history code. Run `step6_analysis.py`, then `step6b_revision.py`, then `step6c_revision3.py` and `step6e_revision5.py`, before the figure and table scripts.

`data/manifest/day_audit.csv` (written by `step1b_complete_harvest.py`) records, for every day of FY2011–2026, the number of unique awards retrieved, the API's reported total and the number of passes; every day matches its total. Extraction completed on 20 December 2026. The raw records are in the `data` branch; this branch holds code, derived tables, results and the manuscript of the current version.

Sensitivity runs (each writes to `data/sens/<name>/`):

```
python scripts/step3_reconstruct_projects.py --transfer prefix --out data/proc_prefix
python scripts/step3_reconstruct_projects.py --transfer none --out data/proc_none
cp data/processed/institutions_class.csv data/processed/award_topics.parquet data/proc_prefix/
cp data/processed/institutions_class.csv data/processed/award_topics.parquet data/proc_none/
python scripts/step6_analysis.py --quick --proc data/proc_prefix --res data/sens/transfer_prefix
python scripts/step6_analysis.py --quick --proc data/proc_none --res data/sens/transfer_none
python scripts/step6_analysis.py --quick --strict --res data/sens/strict_map
python scripts/step6_analysis.py --quick --no-epscor-prog --res data/sens/no_epscor_prog
python scripts/step6_analysis.py --quick --win 3 --res data/sens/win3
python scripts/step6_analysis.py --quick --win 7 --res data/sens/win7
```

## Requirements

Python 3.12 or later with the packages in `requirements.txt`, and Graphviz (for the quotient graphs).

## Data

All inputs are public: NSF awards (NSF Award Search API), NSF's list of terminated awards
(https://www.nsf.gov/updates-on-priorities) and the IPEDS 2023 directory and fall-enrolment files
(NCES). The harvested award records (`data/raw/api_v3/`) and the reference files
(`data/external/`) are archived in the `data` branch of this repository. This branch includes the
derived institution, project, topic and result tables.

## Manuscript

`manuscript/nsf2025_main.tex` (journal version, with line numbers), `manuscript/nsf2025_SI.tex`
(Supplementary Information) and `manuscript/nsf2025_preprint.tex` (preprint: main text followed by
the SI). Build the SI first.
