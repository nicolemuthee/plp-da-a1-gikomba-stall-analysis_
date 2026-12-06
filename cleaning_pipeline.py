"""Reusable cleaning pipeline for the mobile-money agent network extract."""
import numpy as np
import pandas as pd

VALID_TYPES = {"deposit": "Deposit", "withdrawal": "Withdrawal"}


def audit_agent_data(txns, agents):
    """Return a data-quality audit table (issue, dimension, column, rows_affected)."""
    t = txns.copy()
    raw_amt = t["amount"]
    num_amt = pd.to_numeric(raw_amt, errors="coerce")
    clean_type = t["txn_type"].astype(str).str.strip().str.lower()
    iso = t["txn_date"].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    q1, q3 = num_amt.quantile([.25, .75])
    upper = q3 + 1.5 * (q3 - q1)
    rows = [
        ("Fully duplicated rows", "Uniqueness", "all columns", int(t.duplicated().sum())),
        ("Repeated txn_id (incl. near-duplicates)", "Uniqueness", "txn_id", int(t["txn_id"].duplicated().sum())),
        ("txn_type casing/whitespace variants", "Consistency", "txn_type",
         int((~t["txn_type"].isin(VALID_TYPES.values())).sum())),
        ("Unrecognised txn_type values", "Validity", "txn_type", int((~clean_type.isin(VALID_TYPES)).sum())),
        ("Missing amount (incl. 'N/A' read as NaN)", "Completeness", "amount", int(raw_amt.isna().sum())),
        ("Non-numeric amount strings", "Validity", "amount",
         int((raw_amt.notna() & num_amt.isna()).sum())),
        ("Non-ISO date format (YYYY/MM/DD)", "Consistency", "txn_date", int((~iso).sum())),
        ("Unparseable dates", "Validity", "txn_date",
         int(pd.to_datetime(t["txn_date"].astype(str).str.replace("/", "-"), errors="coerce").isna().sum())),
        ("Amount above IQR upper fence", "Accuracy", "amount", int((num_amt > upper).sum())),
        ("Repeated KES 250,000 (suspected placeholder)", "Accuracy", "amount", int((num_amt == 250000).sum())),
        ("agent_id not in agent register", "Integrity", "agent_id",
         int((~t["agent_id"].isin(agents["agent_id"])).sum())),
    ]
    return pd.DataFrame(rows, columns=["issue", "dimension", "column", "rows_affected"])


def clean_agent_data(txns, agents):
    """Clean the transaction extract and merge it with the agent register.

    Steps: dedupe on txn_id, standardise txn_type, parse amount and txn_date,
    impute missing amounts (median by txn_type, flagged), flag IQR outliers,
    left-join agents (unknown agents kept, county = 'Unknown').

    Parameters
    ----------
    txns : DataFrame with txn_id, agent_id, txn_type, amount, txn_date
    agents : DataFrame with agent_id, county, onboarded

    Returns
    -------
    clean_df : DataFrame
    log : DataFrame (step, rows_before, rows_after, rows_affected, decision)
    """
    log = []

    def add(step, before, after, affected, decision):
        log.append({"step": step, "rows_before": before, "rows_after": after,
                    "rows_affected": affected, "decision": decision})

    df = txns.copy()
    agents = agents.copy()

    # 1. Uniqueness: keep one row per txn_id, preferring a copy with a registered agent
    n0 = len(df)
    df["_known"] = df["agent_id"].isin(agents["agent_id"])
    df = (df.sort_values("_known", ascending=False, kind="stable")
            .drop_duplicates("txn_id", keep="first")
            .sort_values("txn_id").drop(columns="_known").reset_index(drop=True))
    add("remove duplicates", n0, len(df), n0 - len(df),
        "Deduplicated on txn_id; kept the copy with a registered agent_id, else the first.")

    # 2. Consistency: txn_type
    key = df["txn_type"].astype("string").str.strip().str.lower()
    changed = int((df["txn_type"] != key.map(VALID_TYPES)).sum())
    df["txn_type"] = key.map(VALID_TYPES)
    if df["txn_type"].isna().any():
        raise ValueError("Unrecognised txn_type values found")
    add("standardise txn_type", len(df), len(df), changed, "Strip, lowercase, map to Deposit/Withdrawal.")

    # 3. Validity/types: amount (NaN and 'N/A' both end up missing)
    amt = pd.to_numeric(df["amount"], errors="coerce")
    bad = int(amt.isna().sum())
    df["amount"] = amt
    add("convert amount to numeric", len(df), len(df), bad,
        "Coerced invalid/'N/A' strings to NaN; handled in completeness step.")

    # 4. Validity/types: dates (two formats)
    d = pd.to_datetime(df["txn_date"].astype(str).str.strip().str.replace("/", "-", regex=False),
                       format="%Y-%m-%d", errors="coerce")
    slash = int(df["txn_date"].astype(str).str.contains("/").sum())
    if d.isna().any():
        raise ValueError("Unparseable dates remain")
    df["txn_date"] = d
    add("parse txn_date", len(df), len(df), slash, "Replaced '/' with '-', parsed as datetime.")

    # 5. Outliers (IQR on valid amounts) - flag only, never delete
    q1, q3 = df["amount"].quantile([.25, .75])
    upper = q3 + 1.5 * (q3 - q1)
    lower = q1 - 1.5 * (q3 - q1)
    df["is_outlier"] = (df["amount"] > upper) | (df["amount"] < lower)
    df["is_outlier"] = df["is_outlier"].fillna(False)
    add("flag outliers (IQR)", len(df), len(df), int(df["is_outlier"].sum()),
        f"Flagged amount > {upper:,.0f} (Q3+1.5*IQR). Kept, not removed; KES 250,000 values need source verification.")

    # 6. Completeness: impute with median by txn_type (non-outlier rows), flagged
    df["amount_imputed"] = df["amount"].isna()
    med = df.loc[~df["is_outlier"]].groupby("txn_type")["amount"].median()
    df["amount"] = df["amount"].fillna(df["txn_type"].map(med))
    add("impute missing amount", len(df), len(df), int(df["amount_imputed"].sum()),
        "Median by txn_type (robust to outliers); rows kept so transaction counts are complete; flagged in amount_imputed.")

    # 7. Merge: left join, keep unknown agents
    n_before = len(df)
    df = df.merge(agents, on="agent_id", how="left", validate="m:1")
    unknown = int(df["county"].isna().sum())
    df["county"] = df["county"].fillna("Unknown")
    assert len(df) == n_before, "merge changed row count"
    add("merge agent register", n_before, len(df), unknown,
        "Left join; transactions with unregistered agent_id kept with county='Unknown'.")

    df["txn_date"] = pd.to_datetime(df["txn_date"])
    return df, pd.DataFrame(log)
