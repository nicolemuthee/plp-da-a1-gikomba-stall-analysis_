# Week 3 Analytics Assignment

## Engagement 2: Mobile money agent network
- `generate_data.py` creates `agents.csv` and `agent_transactions.csv` (seed 44). Raw CSVs are not committed.
- `cleaning_pipeline.py` provides `clean_agent_data(txns, agents)` returning `(clean_df, log)`, and `audit_agent_data`.
- `agent_cleanup.ipynb` holds the audit, cleaning, outlier review, summaries and Data Quality Report.
- `outputs/agent_transactions_clean.csv` is the cleaned dataset.

## Run
```
pip install -r requirements.txt
python generate_data.py
jupyter nbconvert --to notebook --execute --inplace agent_cleanup.ipynb
```
