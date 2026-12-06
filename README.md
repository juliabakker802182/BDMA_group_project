# BDMA group project, Group 18: Part B

**Locked out of homeownership? Predicting mortgage rejection in Maryland (HMDA, 2022–2024)**

BM04BIM Big Data Management and Analytics, Rotterdam School of Management.

## Source

Home Mortgage Disclosure Act (HMDA) data, published by the FFIEC and CFPB and downloaded on 27 November 2026 from the HMDA Data Browser (Dataset Filtering). Filters: state = Maryland, loan purpose = home purchase, construction method = site built. One download per year:

- 2022: https://ffiec.cfpb.gov/data-browser/data/2022?category=states&items=MD&loan_purposes=1&construction_methods=1
- 2023: https://ffiec.cfpb.gov/data-browser/data/2023?category=states&items=MD&loan_purposes=1&construction_methods=1
- 2024: https://ffiec.cfpb.gov/data-browser/data/2024?category=states&items=MD&loan_purposes=1&construction_methods=1

HMDA data can be revised after release, so the exact files used are included here.

## Files

| File | Contents |
|---|---|
| `2022_construction_methods_1_loan_purposes_1_state_MD.csv` | Raw download in zip file 'raw_hmda_files', 2022 (148,271 rows) |
| `2023_construction_methods_1_loan_purposes_1_state_MD.csv` | Raw download in zip file 'raw_hmda_files', 2023 (113,089 rows) |
| `2024_state_MD_loan_purposes_1_construction_methods_1.csv` | Raw download in zip file 'raw_hmda_files', 2024 (116,150 rows) |
| `part_b_analysis.R` | The complete analysis: cleaning, descriptive analysis, models, error analysis |
| `hmda_md_2022_2024_clean.rds` | The cleaned modelling dataset (204,736 applications, 8.72% rejected) |
| `data_dictionary.csv` | Description of every variable in the cleaned dataset |
| `cleaning_log.csv` | Number of applications after each cleaning step |

MD5 checksums of the raw files (check in R with `tools::md5sum(list.files(pattern = "\\.csv$"))`):

| File | MD5 |
|---|---|
| 2022 | 57a0606c093946808cc2a8af68adf812 |
| 2023 | c9327c0259c4198d4cf289d7383e2e75 |
| 2024 | bf1a0bb6b0af87c6c878f8463ce3064d |

## How to run

1. Download this repository and keep all files in one folder.
2. In R, install the packages once: `install.packages(c("tidyverse", "ranger", "xgboost", "patchwork"))`.
3. Set the working directory to the folder and run `part_b_analysis.R` (about 5 minutes).

The script rebuilds `hmda_md_2022_2024_clean.rds`, `cleaning_log.csv` and `data_dictionary.csv` from the raw files, then saves `figure_1_rejection_rates.png`, `figure_2_model_performance.png` and `model_comparison_2024.csv`. Models are trained on 2022, tuned on 2023 and tested on 2024.

Official link to where the CSV files can be downloaded
https://ffiec.cfpb.gov/data-browser/data/2022?category=states&items=MD&loan_purposes=1&construction_methods=1
