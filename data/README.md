# Data

## Sources

- [SEC Form N-PORT](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets) provides 2023–2025 fund filings and investor flows. The project uses the [Hugging Face Parquet mirror](https://huggingface.co/datasets/trader298/sec-nport).
- [SEC Form N-CEN](https://www.sec.gov/data-research/sec-markets-data/form-n-cen-data-sets) provides fund classifications used to identify traditional mutual funds and exclude ETFs.

## Included datasets

- [Modeling dataset](processed/modeling_dataset.parquet) contains the prepared features, outflow targets, and chronological splits.
- [N-CEN fund classifications](processed/ncen_fund_classification.parquet) contains the compact classification data used to rebuild the modeling dataset.

Git ignores raw SEC downloads under `data/raw/` and intermediate datasets such as `data/processed/candidate_mutual_fund_filings.parquet`. See the [root README](../README.md) for setup and reproduction instructions.
