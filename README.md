# Collaborative Embeddedness and Institutional Survival under the 2025 NSF Funding Contraction

Code and derived data for the paper by Moses Boudourides (Northwestern University).

The paper uses every NSF award made in fiscal years 2011–2025, reconstructs multi-institution
collaborative projects as hyperedges on institutions, and asks which institutions absorbed the
FY2025 contraction of NSF funding.

## Pipeline

Run the scripts from the repository root, in this order. Each writes a short `stepN_summary.txt`.

| Script | What it does | Main outputs |
|---|---|---|
| `scripts/step1_download_nsf.py` | Harvests all awards FY2011–2025 from the NSF Award Search API, month by month | `data/raw/api/` |
| `scripts/step2_clean_parse.py` | One row per award; fiscal year, amounts, directorate, institution keys | `data/processed/awards.parquet` |
| `scripts/step3_reconstruct_projects.py` | Removes transfers; links collaborative awards into projects (hyperedges) | `data/processed/projects.parquet`, `awards_analysis.parquet` |
| `scripts/step4_classify_institutions.py` | Matches institutions to IPEDS 2023; Carnegie tier, MSI, EPSCoR | `data/processed/institutions_class.csv` |
| `scripts/step5_topics.py` | Priority-sensitive keyword flags, NSF terminations list, NMF topics | `data/processed/award_topics.parquet`, `topics.csv` |
| `scripts/step6_rq1_rq2.py` | Concentration time series; PPML panel models and event study | `data/results/rq1_*`, `rq2_*` |
| `scripts/step7_rq3_rq4.py` | Fixed-population concentration; relational hyperevent model; funding-probability model; tier assortativity with curveball nulls | `data/results/rq1b_*`, `rq3_*`, `rq4_*` |
| `scripts/step8a_robustness.py` | FY2011 baseline, alternative history windows, hyperlink-prediction AUC | `data/results/si_*` |
| `scripts/step8b_figures.py` | Figures 1–4 and S1 | `figures/` |
| `scripts/step8c_si_tables.py` | LaTeX tables of the Supplementary Information | `manuscript/si_tables/` |

`step7_rq3_rq4.py --rq3-only` reruns only the RQ3 models.

## Requirements

Python 3.12 with the packages in `requirements.txt`, and Graphviz (for the quotient graphs).

```
pip install -r requirements.txt
```

## Data

All inputs are public: NSF awards (NSF Award Search API), NSF's list of terminated awards
(https://www.nsf.gov/updates-on-priorities) and the IPEDS 2023 directory and fall-enrolment files
(NCES). The repository includes the derived institution, project, topic and result tables; the raw
award records are re-created by step 1.

## Manuscript

`manuscript/nsf2025_main.tex` (journal version, with line numbers), `manuscript/nsf2025_SI.tex`
(Supplementary Information) and `manuscript/nsf2025_preprint.tex` (preprint: main text followed by
the SI). Build the SI first.
