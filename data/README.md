# Data
This folder contains the financial data used for our mutual fund outflow prediction project.

## Data Source
We use SEC Form N-PORT data, which contains financial information reported by U.S. investment funds.

Instead of downloading the original SEC files, we use a [Hugging Face dataset](https://huggingface.co/datasets/trader298/sec-nport) that provides the same underlying data in Parquet format.

We focus on data from **2023–2025**.

## Datasets
We use two main tables:

- **FUND_REPORTED_INFO:** Contains financial information about funds, including assets, investor purchases, and withdrawals.
- **SUBMISSION:** Contains information about when each report was submitted and which period it covers.

We connect these tables using `ACCESSION_NUMBER`, a unique identifier for SEC filings.

## Folder Structure

- **raw/** -- Original downloaded data. We keep these files unchanged.
- **raw/sec_nport_hf/** -- SEC data downloaded from Hugging Face.
- **processed/** -- Data that we clean, combine, and prepare for analysis.
- **dataset_manifest.csv** -- A list describing our data sources.

## What We Will Do With the Data

1. Explore the datasets and understand their columns.
2. Check for missing values, duplicates, and inconsistent records.
3. Combine the relevant tables using SQL or Python.
4. Calculate new features, such as historical withdrawal rates and changes in assets.
5. Use the prepared data to predict unusually large future withdrawals.

## Important Notes
- The Hugging Face dataset is a third-party copy of SEC data, not the official SEC repository.
- We need to check reporting dates and any revised filings to avoid using incorrect or future information in our predictions.
- Large downloaded datasets are stored locally and are not uploaded to GitHub. The project will include code to reproduce the data preparation.
