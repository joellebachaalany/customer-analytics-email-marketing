"""
refresh_dashboard.py
Rebuilds the full analysis and the HTML dashboard from a new customer file.

Folder layout expected (repository root):
    data/customers_email_analytics.csv      <- input base (.csv or .xlsx), change INPUT_NAME below or use --input
    outputs/                                <- data tables are written here (.xlsx)
    src/refresh_dashboard.py                <- this script
    src/dashboard_template.html
    dashboards/customer_dashboard.html      <- generated dashboard

Usage (from any folder):
    python src/refresh_dashboard.py
    python src/refresh_dashboard.py --input "path/to/new_base.xlsx" --snapshot 2025-03-31

Steps (same logic as notebooks 01, 02 and 03):
    1. validate + clean   2. segment (RFM + engagement, K-means)   3. propensity (logistic regression)
    4. export CSVs        5. inject the data into dashboard_template.html -> customer_dashboard.html
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

# ---------------- CONFIG: edit only this block ----------------
INPUT_NAME = "data/customers_email_analytics.csv"  # path relative to the repository root (.csv or .xlsx)
SCRIPT_DIR = Path(__file__).resolve().parent
CASE_DIR = SCRIPT_DIR.parent   # repository root
# --------------------------------------------------------------
RS = 42
REQUIRED = ["customer_id", "registration_date", "age", "gender", "region", "total_orders", "total_spent",
            "avg_order_value", "days_since_last_purchase", "preferred_category", "emails_received",
            "emails_opened", "emails_clicked", "responded_last_campaign", "churn_risk"]
SEGS = ["Champions", "Recent Buyers", "Engaged Responders", "Lapsing Customers", "Low-Value Occasionals", "Never Purchased"]
TIERS = ["High", "Medium", "Low", "Not modelled"]
AGES = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
CHURN = ["Low", "Medium", "High"]


def read_input(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"ERROR: input file not found: {path}")
    raw = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]   # tolerate "Customer ID", "Age " etc.
    return raw


def save_table(table, folder, name):
    try:
        table.to_excel(folder / f"{name}.xlsx", index=False)
    except ImportError:
        table.to_csv(folder / f"{name}.csv", index=False)
        print(f"(openpyxl not installed: saved {name}.csv instead; run: pip install openpyxl)")


def clean(raw, snapshot):
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        sys.exit(f"ERROR: missing columns in input file: {missing}")
    df = raw.copy()
    df["registration_date"] = pd.to_datetime(df["registration_date"])
    log = []
    def note(issue, n): log.append({"issue": issue, "rows_affected": int(n), "pct": round(100 * n / len(df), 2)})

    note("Rows with any missing value", df[REQUIRED].isna().any(axis=1).sum())
    note("Duplicate customer_id", df.customer_id.duplicated().sum())
    df = df.drop_duplicates("customer_id")
    note("opened > received or clicked > opened", ((df.emails_opened > df.emails_received) | (df.emails_clicked > df.emails_opened)).sum())
    # Fix: cap impossible funnel values instead of dropping customers
    df["emails_opened"] = np.minimum(df.emails_opened, df.emails_received)
    df["emails_clicked"] = np.minimum(df.emails_clicked, df.emails_opened)
    df = df[df.emails_received > 0]                       # rates need a denominator

    df["never_purchased"] = (df.total_orders == 0).astype(int)
    note("0 orders but AOV/recency populated", ((df.never_purchased == 1) & (df.days_since_last_purchase.notna() | df.avg_order_value.notna())).sum())
    df.loc[df.never_purchased == 1, ["avg_order_value", "days_since_last_purchase"]] = np.nan
    df["aov"] = (df.total_spent / df.total_orders.where(df.total_orders > 0)).round(2)
    df["tenure_days"] = (snapshot - df.registration_date).dt.days
    note("recency > tenure at snapshot " + str(snapshot.date()), ((df.days_since_last_purchase > df.tenure_days) & (df.never_purchased == 0)).sum())

    df["responded"] = df.responded_last_campaign.astype(str).str.strip().str.lower().isin(["yes", "1", "true", "y"]).astype(int)
    df["open_rate"] = df.emails_opened / df.emails_received
    df["click_rate"] = df.emails_clicked / df.emails_received
    df["click_to_open"] = np.where(df.emails_opened > 0, df.emails_clicked / df.emails_opened.replace(0, np.nan), 0.0)
    df["log_spent"] = np.log1p(df.total_spent)
    df["age_group"] = pd.cut(df.age, bins=[17, 24, 34, 44, 54, 64, 120], labels=AGES)
    return df.reset_index(drop=True), pd.DataFrame(log)


def segment(df):
    b = df[df.never_purchased == 0].copy()
    z = lambda s: (s - s.mean()) / s.std()
    b["log_recency"] = np.log1p(b.days_since_last_purchase)
    b["engagement"] = (z(b.open_rate) + z(b.click_rate)) / 2
    X = StandardScaler().fit_transform(b[["log_recency", "log_spent", "engagement"]])
    b["cluster"] = KMeans(5, n_init=20, random_state=RS).fit_predict(X)
    p = b.groupby("cluster").agg(spent=("total_spent", "median"), rec=("days_since_last_purchase", "median"), eng=("engagement", "mean"))
    names = {p.spent.idxmax(): "Champions"}
    rest = p.drop(index=list(names)); names[rest.eng.idxmax()] = "Engaged Responders"
    rest = p.drop(index=list(names)); names[rest.rec.idxmin()] = "Recent Buyers"
    rest = p.drop(index=list(names)); names[rest.rec.idxmax()] = "Lapsing Customers"
    names[p.drop(index=list(names)).index[0]] = "Low-Value Occasionals"
    if len(set(names.values())) != 5:
        sys.exit("ERROR: could not assign unique segment names; check the data.")
    b["segment"] = b.cluster.map(names)
    nv = df[df.never_purchased == 1].copy(); nv["segment"] = "Never Purchased"
    return pd.concat([b.drop(columns=["cluster", "log_recency", "engagement"]), nv]).sort_index()


def score(df):
    b = df[df.never_purchased == 0].copy()
    b["log_recency"] = np.log1p(b.days_since_last_purchase)
    feats = ["log_recency", "log_spent", "open_rate", "click_to_open", "emails_received"]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(5, shuffle=True, random_state=RS)
    b["propensity"] = cross_val_predict(pipe, b[feats], b.responded, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(b.responded, b.propensity)
    b["propensity_decile"] = pd.qcut(b.propensity.rank(method="first"), 10, labels=False) + 1
    b["propensity_tier"] = pd.cut(b.propensity_decile, bins=[0, 4, 8, 10], labels=["Low", "Medium", "High"]).astype(str)
    nv = df[df.never_purchased == 1].copy()
    nv["propensity"] = nv.responded.mean(); nv["propensity_decile"] = np.nan; nv["propensity_tier"] = "Not modelled"
    out = pd.concat([b.drop(columns="log_recency"), nv]).sort_index()
    return out, auc


def build_html(df, template, out_path):
    regs, cats = sorted(df.region.unique()), sorted(df.preferred_category.unique())
    rows = [[r.customer_id, SEGS.index(r.segment), TIERS.index(r.propensity_tier), round(r.propensity, 4), AGES.index(r.age_group),
             regs.index(r.region), cats.index(r.preferred_category), CHURN.index(r.churn_risk), round(r.total_spent, 2),
             int(r.total_orders), -1 if pd.isna(r.days_since_last_purchase) else int(r.days_since_last_purchase),
             round(r.open_rate, 3), int(r.responded)] for r in df.itertuples()]
    data = dict(segs=SEGS, tiers=TIERS, ages=AGES, regs=regs, cats=cats, churn=CHURN, rows=rows)
    html = Path(template).read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, separators=(",", ":")))
    Path(out_path).write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(CASE_DIR / INPUT_NAME), help="new customer file (.csv or .xlsx)")
    ap.add_argument("--output", default=str(CASE_DIR / "outputs"), help="folder for the data tables (.xlsx)")
    ap.add_argument("--dashboard", default=str(CASE_DIR / "dashboards" / "customer_dashboard.html"), help="path of the HTML to generate")
    ap.add_argument("--snapshot", default=None, help="Data extract date YYYY-MM-DD (default: latest registration date)")
    ap.add_argument("--template", default=str(SCRIPT_DIR / "dashboard_template.html"))
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)

    raw = read_input(a.input)
    snap = pd.Timestamp(a.snapshot) if a.snapshot else pd.to_datetime(raw["registration_date"]).max()
    df, qlog = clean(raw, snap)
    df = segment(df)
    df, auc = score(df)

    df["churn_risk"] = df.churn_risk.astype(str)
    df["age_group"] = df.age_group.astype(str)
    prof = df.groupby("segment").agg(customers=("customer_id", "count"), total_revenue=("total_spent", "sum"),
                                     response_rate=("responded", "mean"), avg_propensity=("propensity", "mean")).round(3)
    prof = prof.loc[SEGS].reset_index()
    save_table(df, out, "customers_scored")
    save_table(prof, out, "segment_profile")
    save_table(qlog, out, "data_quality_log")
    build_html(df, a.template, a.dashboard)

    print(f"Input file         : {a.input}")
    print(f"Snapshot date used : {snap.date()}   |   customers: {len(df):,}   |   out-of-fold AUC: {auc:.3f}")
    print(qlog.to_string(index=False)); print(); print(prof.to_string(index=False))
    print(f"\nDashboard : {Path(a.dashboard).resolve()}")
    print(f"Data tables: {out.resolve()}")

if __name__ == "__main__":
    main()
