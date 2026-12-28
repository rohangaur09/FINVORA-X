# ============================================================
# FINVORA-X
# AI-DRIVEN FINANCIAL INTELLIGENCE SYSTEM
# Fraud Detection + Quantitative Investment Analysis
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
np.random.seed(SEED)

N_TRANSACTIONS = 50000
FRAUD_RATE = 0.08

OUTPUT_DIR = "results"
DATA_DIR = "data"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)

print("=" * 72)
print("                 FINVORA-X")
print(" AI-DRIVEN FINANCIAL INTELLIGENCE SYSTEM")
print(" Fraud Detection + Quantitative Investment Analysis")
print("=" * 72)


# ============================================================
# 1. SYNTHETIC FINANCIAL TRANSACTION DATA
# ============================================================

print("\n[1/12] GENERATING SYNTHETIC TRANSACTION DATA")

N = N_TRANSACTIONS

merchants = [
    "Grocery",
    "Fuel",
    "Restaurant",
    "Online Shopping",
    "Utility",
    "Travel",
    "Pharmacy",
    "Entertainment",
    "Salary",
    "Investment",
    "Transfer"
]

channels = [
    "UPI",
    "CARD",
    "NETBANKING",
    "ATM"
]

data = pd.DataFrame({
    "transaction_id": [
        f"T{i:06d}" for i in range(N)
    ],
    "amount": rng.lognormal(
        mean=7.0,
        sigma=0.85,
        size=N
    ),
    "hour": rng.integers(0, 24, N),
    "device_id": rng.integers(1, 101, N),
    "velocity": rng.integers(1, 8, N),
    "merchant": rng.choice(merchants, N),
    "channel": rng.choice(channels, N),
    "account_age_days": rng.integers(
        30,
        2500,
        N
    ),
    "distance_km": rng.gamma(
        2.0,
        8.0,
        N
    ),
    "failed_attempts": rng.poisson(
        0.25,
        N
    )
})

data["amount"] = data["amount"].clip(
    100,
    20000
)


# ============================================================
# 2. SYNTHETIC FRAUD GENERATION
# ============================================================

print("\n[2/12] GENERATING SYNTHETIC FRAUD")

fraud_count = int(
    N * FRAUD_RATE
)

fraud_index = rng.choice(
    data.index,
    fraud_count,
    replace=False
)

scenarios = rng.choice(
    [
        "high_value",
        "night",
        "velocity",
        "new_device",
        "geo_jump",
        "failed_attempts"
    ],
    len(fraud_index),
    replace=True
)

data["fraud"] = 0
data["fraud_scenario"] = "legitimate"

for idx, scenario in zip(
    fraud_index,
    scenarios
):

    data.loc[idx, "fraud"] = 1
    data.loc[idx, "fraud_scenario"] = scenario

    if scenario == "high_value":

        data.loc[idx, "amount"] = rng.uniform(
            30000,
            150000
        )

    elif scenario == "night":

        data.loc[idx, "hour"] = rng.choice(
            [0, 1, 2, 3, 4]
        )

    elif scenario == "velocity":

        data.loc[idx, "velocity"] = rng.integers(
            10,
            30
        )

    elif scenario == "new_device":

        data.loc[idx, "device_id"] = rng.integers(
            101,
            200
        )

    elif scenario == "geo_jump":

        data.loc[idx, "distance_km"] = rng.uniform(
            100,
            1000
        )

    elif scenario == "failed_attempts":

        data.loc[idx, "failed_attempts"] = rng.integers(
            4,
            10
        )

print(
    "Transactions generated :",
    len(data)
)

print(
    "Fraud transactions     :",
    int(data["fraud"].sum())
)

print(
    "Fraud rate             :",
    round(data["fraud"].mean() * 100, 2),
    "%"
)

data.to_csv(
    os.path.join(
        DATA_DIR,
        "synthetic_transactions.csv"
    ),
    index=False
)


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

print("\n[3/12] FEATURE ENGINEERING")

data["night_transaction"] = (
    (data["hour"] <= 5) |
    (data["hour"] >= 23)
).astype(int)

data["high_amount"] = (
    data["amount"] > 25000
).astype(int)

data["high_velocity"] = (
    data["velocity"] > 8
).astype(int)

data["unusual_device"] = (
    data["device_id"] > 100
).astype(int)

data["high_distance"] = (
    data["distance_km"] > 100
).astype(int)

data["many_failed_attempts"] = (
    data["failed_attempts"] >= 3
).astype(int)

features = [
    "amount",
    "hour",
    "device_id",
    "velocity",
    "account_age_days",
    "distance_km",
    "failed_attempts",
    "night_transaction",
    "high_amount",
    "high_velocity",
    "unusual_device",
    "high_distance",
    "many_failed_attempts"
]

X = data[features]
y = data["fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=SEED,
    stratify=y
)


# ============================================================
# 4. RULE-BASED FRAUD DETECTION
# ============================================================

print("\n[4/12] RULE-BASED FRAUD DETECTION")

data["rule_score"] = (
    0.25 * data["high_amount"] +
    0.15 * data["night_transaction"] +
    0.20 * data["high_velocity"] +
    0.15 * data["unusual_device"] +
    0.10 * data["high_distance"] +
    0.15 * data["many_failed_attempts"]
)

data["rule_prediction"] = (
    data["rule_score"] >= 0.50
).astype(int)

rule_precision = precision_score(
    data["fraud"],
    data["rule_prediction"],
    zero_division=0
)

rule_recall = recall_score(
    data["fraud"],
    data["rule_prediction"],
    zero_division=0
)

rule_f1 = f1_score(
    data["fraud"],
    data["rule_prediction"],
    zero_division=0
)

print(
    "Suspicious transactions :",
    int(data["rule_prediction"].sum())
)

print(
    "Rule Precision :",
    round(rule_precision, 4)
)

print(
    "Rule Recall    :",
    round(rule_recall, 4)
)

print(
    "Rule F1        :",
    round(rule_f1, 4)
)


# ============================================================
# 5. RANDOM FOREST
# ============================================================

print("\n[5/12] RANDOM FOREST")

rf = RandomForestClassifier(
    n_estimators=250,
    max_depth=14,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)

rf.fit(
    X_train,
    y_train
)

rf_prediction = rf.predict(
    X_test
)

rf_probability = rf.predict_proba(
    X_test
)[:, 1]

rf_auc = roc_auc_score(
    y_test,
    rf_probability
)

rf_ap = average_precision_score(
    y_test,
    rf_probability
)

print(
    classification_report(
        y_test,
        rf_prediction,
        digits=4,
        zero_division=0
    )
)

print(
    "ROC-AUC :",
    round(rf_auc, 4)
)

print(
    "PR-AUC  :",
    round(rf_ap, 4)
)


# ============================================================
# 6. LOGISTIC REGRESSION BASELINE
# ============================================================

print("\n[6/12] LOGISTIC REGRESSION")

lr = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED
        )
    )
])

lr.fit(
    X_train,
    y_train
)

lr_prediction = lr.predict(
    X_test
)

lr_probability = lr.predict_proba(
    X_test
)[:, 1]

lr_auc = roc_auc_score(
    y_test,
    lr_probability
)

lr_ap = average_precision_score(
    y_test,
    lr_probability
)

print(
    "ROC-AUC :",
    round(lr_auc, 4)
)

print(
    "PR-AUC  :",
    round(lr_ap, 4)
)


# ============================================================
# 7. ISOLATION FOREST
# ============================================================

print("\n[7/12] ISOLATION FOREST")

iso_features = [
    "amount",
    "hour",
    "device_id",
    "velocity",
    "distance_km",
    "failed_attempts"
]

iso = IsolationForest(
    n_estimators=200,
    contamination=FRAUD_RATE,
    random_state=SEED,
    n_jobs=-1
)

iso.fit(
    data[iso_features]
)

iso_result = iso.predict(
    data[iso_features]
)

data["anomaly"] = (
    iso_result == -1
).astype(int)

print(
    "Anomalies detected :",
    int(data["anomaly"].sum())
)


# ============================================================
# 8. HYBRID FRAUD ENGINE
# ============================================================

print("\n[8/12] HYBRID FRAUD ENGINE")

data["ml_probability"] = rf.predict_proba(
    data[features]
)[:, 1]

data["hybrid_score"] = (
    0.25 * data["rule_score"] +
    0.50 * data["ml_probability"] +
    0.25 * data["anomaly"]
)

data["final_prediction"] = (
    data["hybrid_score"] >= 0.50
).astype(int)

hybrid_precision = precision_score(
    data["fraud"],
    data["final_prediction"],
    zero_division=0
)

hybrid_recall = recall_score(
    data["fraud"],
    data["final_prediction"],
    zero_division=0
)

hybrid_f1 = f1_score(
    data["fraud"],
    data["final_prediction"],
    zero_division=0
)

print(
    "Hybrid Precision :",
    round(hybrid_precision, 4)
)

print(
    "Hybrid Recall    :",
    round(hybrid_recall, 4)
)

print(
    "Hybrid F1        :",
    round(hybrid_f1, 4)
)

top_fraud = data.sort_values(
    "hybrid_score",
    ascending=False
).head(10)

print("\nTop suspicious transactions:")

print(
    top_fraud[
        [
            "transaction_id",
            "amount",
            "velocity",
            "distance_km",
            "hybrid_score",
            "fraud_scenario"
        ]
    ].to_string(index=False)
)


# ============================================================
# 9. EXPLAINABILITY + MODEL COMPARISON
# ============================================================

print("\n[9/12] MODEL EXPLAINABILITY")

importance = pd.Series(
    rf.feature_importances_,
    index=features
).sort_values(
    ascending=False
)

print("\nRandom Forest Feature Importance:")

print(
    importance.to_string()
)

importance.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "fraud_feature_importance.csv"
    )
)

model_results = pd.DataFrame({
    "Model": [
        "Rule Based",
        "Logistic Regression",
        "Random Forest",
        "Hybrid"
    ],

    "Precision": [
        rule_precision,
        precision_score(
            y_test,
            lr_prediction,
            zero_division=0
        ),
        precision_score(
            y_test,
            rf_prediction,
            zero_division=0
        ),
        hybrid_precision
    ],

    "Recall": [
        rule_recall,
        recall_score(
            y_test,
            lr_prediction,
            zero_division=0
        ),
        recall_score(
            y_test,
            rf_prediction,
            zero_division=0
        ),
        hybrid_recall
    ],

    "F1": [
        rule_f1,
        f1_score(
            y_test,
            lr_prediction,
            zero_division=0
        ),
        f1_score(
            y_test,
            rf_prediction,
            zero_division=0
        ),
        hybrid_f1
    ],

    "ROC_AUC": [
        np.nan,
        lr_auc,
        rf_auc,
        np.nan
    ],

    "PR_AUC": [
        np.nan,
        lr_ap,
        rf_ap,
        np.nan
    ]
})

print("\nMODEL COMPARISON")

print(
    model_results.round(4).to_string(
        index=False
    )
)

model_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "fraud_model_comparison.csv"
    ),
    index=False
)


# ============================================================
# 10. FINANCIAL BEHAVIOUR
# ============================================================

print("\n[10/12] FINANCIAL BEHAVIOUR ANALYSIS")

monthly_income = 80000
essential_expenses = 35000
discretionary_expenses = 15000
emergency_reserve = 10000

investable_surplus = max(
    0,
    monthly_income
    - essential_expenses
    - discretionary_expenses
    - emergency_reserve
)

savings_rate = (
    investable_surplus /
    monthly_income
) * 100

expense_ratio = (
    (
        essential_expenses +
        discretionary_expenses
    ) /
    monthly_income
) * 100

print(
    "Monthly Income       : INR",
    monthly_income
)

print(
    "Essential Expenses   : INR",
    essential_expenses
)

print(
    "Discretionary        : INR",
    discretionary_expenses
)

print(
    "Emergency Reserve    : INR",
    emergency_reserve
)

print(
    "Potential Surplus    : INR",
    investable_surplus
)

print(
    "Potential Savings %  :",
    round(savings_rate, 2),
    "%"
)

print(
    "Expense Ratio        :",
    round(expense_ratio, 2),
    "%"
)


# ============================================================
# 11. QUANTITATIVE ASSET ANALYSIS
# ============================================================

print("\n[11/12] QUANTITATIVE ASSET ANALYSIS")

assets = pd.DataFrame({

    "Asset": [
        "RELIANCE",
        "TCS",
        "INFY",
        "HDFCBANK",
        "ICICIBANK",
        "ITC",
        "BHARTIARTL",
        "SUNPHARMA",
        "NIFTY50_INDEX",
        "NIFTY50_INDEX_FUND"
    ],

    "Asset_Type": [
        "Stock",
        "Stock",
        "Stock",
        "Stock",
        "Stock",
        "Stock",
        "Stock",
        "Stock",
        "Index",
        "Mutual Fund"
    ],

    "Return": [
        14.0,
        13.0,
        12.0,
        11.0,
        15.0,
        10.0,
        16.0,
        12.0,
        11.5,
        11.8
    ],

    "Volatility": [
        20.0,
        18.0,
        22.0,
        17.0,
        21.0,
        14.0,
        24.0,
        19.0,
        16.0,
        16.5
    ],

    "Sharpe": [
        1.20,
        1.18,
        1.05,
        1.10,
        1.25,
        1.15,
        1.12,
        1.08,
        1.12,
        1.14
    ],

    "Sortino": [
        1.45,
        1.40,
        1.28,
        1.35,
        1.52,
        1.38,
        1.32,
        1.30,
        1.36,
        1.39
    ],

    "Drawdown": [
        23.0,
        20.0,
        27.0,
        18.0,
        22.0,
        15.0,
        29.0,
        21.0,
        17.0,
        17.5
    ],

    "Momentum": [
        0.72,
        0.68,
        0.55,
        0.62,
        0.76,
        0.51,
        0.79,
        0.58,
        0.60,
        0.63
    ]
})


def minmax(series):

    low = series.min()
    high = series.max()

    if high == low:
        return pd.Series(
            np.ones(len(series)),
            index=series.index
        )

    return (
        (series - low) /
        (high - low)
    )


assets["Return_N"] = minmax(
    assets["Return"]
)

assets["Sharpe_N"] = minmax(
    assets["Sharpe"]
)

assets["Sortino_N"] = minmax(
    assets["Sortino"]
)

assets["Momentum_N"] = minmax(
    assets["Momentum"]
)

assets["Risk_N"] = (
    1 -
    minmax(
        assets["Volatility"]
    )
)

assets["Drawdown_N"] = (
    1 -
    minmax(
        assets["Drawdown"]
    )
)

assets["Quant Score"] = (

    0.25 * assets["Return_N"] +

    0.20 * assets["Sharpe_N"] +

    0.15 * assets["Sortino_N"] +

    0.15 * assets["Risk_N"] +

    0.15 * assets["Drawdown_N"] +

    0.10 * assets["Momentum_N"]

) * 100

assets = assets.sort_values(
    "Quant Score",
    ascending=False
).reset_index(
    drop=True
)

print("\nQUANTITATIVE ASSET ANALYSIS")

print(
    assets[
        [
            "Asset",
            "Asset_Type",
            "Return",
            "Volatility",
            "Sharpe",
            "Sortino",
            "Drawdown",
            "Momentum",
            "Quant Score"
        ]
    ].round(3).to_string(
        index=False
    )
)

assets.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "asset_quantitative_scores.csv"
    ),
    index=False
)


# ============================================================
# 12. PORTFOLIO OPTIMIZATION
# ============================================================

print("\n[12/12] RISK-AWARE PORTFOLIO OPTIMIZATION")

selected = assets.head(6).copy()

inverse_vol = (
    1 /
    selected["Volatility"]
)

selected["Weight"] = (
    inverse_vol /
    inverse_vol.sum()
)

selected["Investment"] = (
    selected["Weight"] *
    investable_surplus
)

portfolio_return = np.sum(
    selected["Weight"] *
    selected["Return"]
)

portfolio_volatility = np.sqrt(
    np.sum(
        (
            selected["Weight"] *
            selected["Volatility"]
        ) ** 2
    )
)

portfolio_sharpe = (

    portfolio_return /
    portfolio_volatility

    if portfolio_volatility != 0
    else 0
)

print("\nPORTFOLIO ALLOCATION")

print(
    selected[
        [
            "Asset",
            "Asset_Type",
            "Weight",
            "Investment"
        ]
    ].round(4).to_string(
        index=False
    )
)

print(
    "\nPortfolio Expected Return :",
    round(
        portfolio_return,
        2
    ),
    "%"
)

print(
    "Portfolio Risk Estimate   :",
    round(
        portfolio_volatility,
        2
    ),
    "%"
)

print(
    "Portfolio Return/Risk     :",
    round(
        portfolio_sharpe,
        3
    )
)

selected.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "portfolio_allocation.csv"
    ),
    index=False
)


# ============================================================
# SYNTHETIC WALK-FORWARD BACKTEST
# ============================================================

print(
    "\nSYNTHETIC WALK-FORWARD BACKTEST"
)

months = 36

monthly_rng = np.random.default_rng(
    SEED
)

portfolio_monthly_returns = (
    monthly_rng.normal(
        loc=portfolio_return / 12 / 100,
        scale=max(
            portfolio_volatility /
            np.sqrt(12) /
            100,
            0.005
        ),
        size=months
    )
)

benchmark_monthly_returns = (
    monthly_rng.normal(
        loc=0.009,
        scale=0.045,
        size=months
    )
)

portfolio_curve = np.cumprod(
    1 +
    portfolio_monthly_returns
)

benchmark_curve = np.cumprod(
    1 +
    benchmark_monthly_returns
)

portfolio_total_return = (
    portfolio_curve[-1] - 1
) * 100

benchmark_total_return = (
    benchmark_curve[-1] - 1
) * 100

portfolio_peak = np.maximum.accumulate(
    portfolio_curve
)

portfolio_drawdown = (
    portfolio_curve /
    portfolio_peak -
    1
)

max_drawdown = (
    portfolio_drawdown.min()
    * 100
)

backtest_results = pd.DataFrame({

    "Month":
        np.arange(
            1,
            months + 1
        ),

    "Portfolio_Value":
        portfolio_curve,

    "Benchmark_Value":
        benchmark_curve
})

backtest_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "backtest_results.csv"
    ),
    index=False
)

print(
    "Backtest months        :",
    months
)

print(
    "Portfolio total return :",
    round(
        portfolio_total_return,
        2
    ),
    "%"
)

print(
    "Benchmark total return:",
    round(
        benchmark_total_return,
        2
    ),
    "%"
)

print(
    "Portfolio max drawdown:",
    round(
        max_drawdown,
        2
    ),
    "%"
)


# ============================================================
# GRAPH 1 - FRAUD DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.hist(
    data.loc[
        data["fraud"] == 0,
        "amount"
    ],
    bins=60,
    alpha=0.65,
    label="Legitimate"
)

plt.hist(
    data.loc[
        data["fraud"] == 1,
        "amount"
    ],
    bins=60,
    alpha=0.65,
    label="Fraudulent"
)

plt.title(
    "FINVORA-X: Transaction Amount Distribution"
)

plt.xlabel(
    "Transaction Amount"
)

plt.ylabel(
    "Frequency"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "fraud_distribution.png"
    ),
    dpi=150
)


# ============================================================
# GRAPH 2 - FEATURE IMPORTANCE
# ============================================================

plt.figure(
    figsize=(10, 6)
)

importance.sort_values().plot(
    kind="barh"
)

plt.title(
    "Random Forest Fraud Feature Importance"
)

plt.xlabel(
    "Importance"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "feature_importance.png"
    ),
    dpi=150
)


# ============================================================
# GRAPH 3 - MODEL COMPARISON
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.bar(
    model_results["Model"],
    model_results["F1"]
)

plt.title(
    "Fraud Detection Model Comparison"
)

plt.ylabel(
    "F1 Score"
)

plt.xticks(
    rotation=20
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "model_comparison.png"
    ),
    dpi=150
)


# ============================================================
# GRAPH 4 - QUANTITATIVE SCORES
# ============================================================

plt.figure(
    figsize=(11, 6)
)

plt.bar(
    assets["Asset"],
    assets["Quant Score"]
)

plt.title(
    "FINVORA-X Quantitative Asset Score"
)

plt.ylabel(
    "Quant Score"
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "quant_scores.png"
    ),
    dpi=150
)


# ============================================================
# GRAPH 5 - PORTFOLIO ALLOCATION
# ============================================================

plt.figure(
    figsize=(8, 8)
)

plt.pie(
    selected["Weight"],
    labels=selected["Asset"],
    autopct="%1.1f%%"
)

plt.title(
    "Risk-Aware Portfolio Allocation"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "portfolio_allocation.png"
    ),
    dpi=150
)


# ============================================================
# GRAPH 6 - BACKTEST CURVE
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    backtest_results["Month"],
    backtest_results["Portfolio_Value"],
    label="FINVORA-X Portfolio"
)

plt.plot(
    backtest_results["Month"],
    backtest_results["Benchmark_Value"],
    label="Benchmark"
)

plt.title(
    "Synthetic Walk-Forward Backtest"
)

plt.xlabel(
    "Month"
)

plt.ylabel(
    "Growth of INR 1"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "backtest_curve.png"
    ),
    dpi=150
)


# ============================================================
# ORIGINAL GRAPHS: DO NOT DISPLAY YET
# Keep the six original figures open. The eight additional figures
# below will be created before ALL 14 are displayed together.
# ============================================================

print("\nOriginal 6 graphs created. Building 8 additional research graphs...")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print(
    "                 FINVORA-X COMPLETE"
)

print("=" * 72)

print("\nSYSTEM SUMMARY")
print("-" * 50)

print(
    "Synthetic Transactions :",
    N
)

print(
    "Synthetic Fraud Rate   :",
    FRAUD_RATE * 100,
    "%"
)

print(
    "Hybrid Fraud F1        :",
    round(
        hybrid_f1,
        4
    )
)

print(
    "Random Forest ROC-AUC  :",
    round(
        rf_auc,
        4
    )
)

print(
    "Random Forest PR-AUC   :",
    round(
        rf_ap,
        4
    )
)

print("\nFinancial Analysis")

print(
    "Monthly Income         : INR",
    monthly_income
)

print(
    "Potential Surplus      : INR",
    investable_surplus
)

print("\nPortfolio Analysis")

print(
    "Expected Return        :",
    round(
        portfolio_return,
        2
    ),
    "%"
)

print(
    "Risk Estimate          :",
    round(
        portfolio_volatility,
        2
    ),
    "%"
)

print(
    "Return/Risk Ratio      :",
    round(
        portfolio_sharpe,
        3
    )
)

print("\nResearch files saved in:")

print(
    "  data/    -> synthetic transaction dataset"
)

print(
    "  results/ -> model, quant, portfolio and backtest results"
)

print("\nIMPORTANT:")

print(
    "The transaction dataset is synthetic."
)

print(
    "The market/portfolio values in this standalone prototype "
    "are illustrative."
)

print(
    "For the final research paper, replace them with real "
    "historical market data and perform a true out-of-sample backtest."
)

print(
    "This system is a research prototype, not financial advice."
)

# ============================================================================
# 13. RESEARCH-GRADE PRESENTATION / VALIDATION LAYER
# ============================================================================
# This layer intentionally comes AFTER the original 1,545-line FINVORA-X code.
# The original implementation, six original graphs, files and calculations are
# preserved. This section adds presentation-quality analytics and a leakage-aware
# evaluation without replacing the master implementation.
# ============================================================================

print("\n" + "=" * 72)
print("FINVORA-X RESEARCH-GRADE ANALYTICS & PRESENTATION LAYER")
print("=" * 72)

RESEARCH_DIR = os.path.join(OUTPUT_DIR, "research_grade")
os.makedirs(RESEARCH_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 13.1 Spending Behaviour Intelligence
# ---------------------------------------------------------------------------
print("\n[13.1] SPENDING BEHAVIOUR INTELLIGENCE")

behavior = data.copy()

merchant_category = {
    "Grocery": "Food & Grocery",
    "Fuel": "Transport",
    "Restaurant": "Food & Dining",
    "Online Shopping": "Shopping",
    "Utility": "Bills & Utilities",
    "Travel": "Travel",
    "Pharmacy": "Healthcare",
    "Entertainment": "Entertainment",
    "Salary": "Income",
    "Investment": "Investment",
    "Transfer": "Transfer"
}

behavior["category"] = behavior["merchant"].map(merchant_category).fillna("Other")

# A deterministic synthetic time index is used because the original master
# dataset intentionally contains transaction-level features but no calendar date.
# It is labelled as a synthetic month index rather than real-world history.
behavior["month_index"] = (np.arange(len(behavior)) % 12) + 1

income_mask = behavior["category"].eq("Income")
non_spend_mask = behavior["category"].isin(["Income", "Investment", "Transfer"])
expense_mask = ~non_spend_mask

category_spend = (
    behavior.loc[expense_mask]
    .groupby("category")["amount"]
    .sum()
    .sort_values(ascending=False)
)

if category_spend.empty:
    category_spend = pd.Series(dtype=float)

# Preserve the original financial scenario while deriving the spending mix from
# the synthetic transaction distribution. This gives the presentation layer
# realistic INR figures without pretending the random dataset is a real person's
# bank statement.
scenario_expenses = essential_expenses + discretionary_expenses
category_share = category_spend / category_spend.sum() if category_spend.sum() > 0 else category_spend
normalized_category_spend = category_share * scenario_expenses

# Classify categories for behavioural interpretation.
essential_categories = {
    "Food & Grocery",
    "Food & Dining",
    "Transport",
    "Bills & Utilities",
    "Healthcare"
}

essential_share = float(
    category_share[category_share.index.isin(essential_categories)].sum()
) if not category_share.empty else 0.0

discretionary_share = max(0.0, 1.0 - essential_share)

behaviour_summary = pd.DataFrame({
    "Metric": [
        "Monthly income scenario",
        "Essential + discretionary expenses",
        "Emergency reserve",
        "Potential investable surplus",
        "Savings rate",
        "Expense ratio",
        "Essential spending share",
        "Discretionary spending share",
        "Highest spending category"
    ],
    "Value": [
        monthly_income,
        scenario_expenses,
        emergency_reserve,
        investable_surplus,
        savings_rate,
        expense_ratio,
        essential_share * 100,
        discretionary_share * 100,
        category_share.index[0] if not category_share.empty else "N/A"
    ]
})

behaviour_summary.to_csv(
    os.path.join(RESEARCH_DIR, "financial_behaviour_summary.csv"),
    index=False
)

category_report = pd.DataFrame({
    "Category": normalized_category_spend.index,
    "Scenario_Spending_INR": normalized_category_spend.values,
    "Share_Percent": category_share.values * 100
})
category_report.to_csv(
    os.path.join(RESEARCH_DIR, "category_spending_analysis.csv"),
    index=False
)

print("Highest spending category :", category_share.index[0] if not category_share.empty else "N/A")
print("Essential spending share  :", round(essential_share * 100, 2), "%")
print("Discretionary share       :", round(discretionary_share * 100, 2), "%")
print("Potential surplus         : INR", round(float(investable_surplus), 2))

# ---------------------------------------------------------------------------
# 13.2 Monthly Behaviour Profile
# ---------------------------------------------------------------------------
monthly_behavior = (
    behavior.loc[expense_mask]
    .groupby("month_index")["amount"]
    .sum()
    .reindex(range(1, 13), fill_value=0)
)

monthly_share = monthly_behavior / monthly_behavior.sum() if monthly_behavior.sum() else monthly_behavior
monthly_expenses_normalized = monthly_share * scenario_expenses

# The existing scenario income is shown consistently across the synthetic
# twelve-month presentation window.
monthly_income_series = pd.Series(
    monthly_income,
    index=range(1, 13),
    dtype=float
)

monthly_savings_series = monthly_income_series - monthly_expenses_normalized
monthly_savings_rate = (monthly_savings_series / monthly_income_series) * 100

monthly_report = pd.DataFrame({
    "Month": range(1, 13),
    "Income_INR": monthly_income_series.values,
    "Expenses_INR": monthly_expenses_normalized.values,
    "Savings_INR": monthly_savings_series.values,
    "Savings_Rate_Percent": monthly_savings_rate.values
})
monthly_report.to_csv(
    os.path.join(RESEARCH_DIR, "monthly_financial_behaviour.csv"),
    index=False
)

# ---------------------------------------------------------------------------
# 13.3 Leakage-Aware Fraud Evaluation
# ---------------------------------------------------------------------------
print("\n[13.3] LEAKAGE-AWARE FRAUD VALIDATION")

# Refit the unsupervised detector only on the training split. The master code's
# original full-dataset result is retained above for compatibility, while this
# section provides the research-paper evaluation on the unseen test set.
iso_research = IsolationForest(
    n_estimators=300,
    contamination=FRAUD_RATE,
    random_state=SEED,
    n_jobs=-1
)
iso_research.fit(X_train[iso_features])

rf_test_probability = rf.predict_proba(X_test[features])[:, 1]
iso_test_prediction = (iso_research.predict(X_test[iso_features]) == -1).astype(int)

rule_test_score = (
    0.25 * X_test["high_amount"] +
    0.15 * X_test["night_transaction"] +
    0.20 * X_test["high_velocity"] +
    0.15 * X_test["unusual_device"] +
    0.10 * X_test["high_distance"] +
    0.15 * X_test["many_failed_attempts"]
)

hybrid_test_score = (
    0.25 * rule_test_score.to_numpy() +
    0.50 * rf_test_probability +
    0.25 * iso_test_prediction
)

hybrid_test_prediction = (hybrid_test_score >= 0.50).astype(int)

research_rf_prediction = (rf_test_probability >= 0.50).astype(int)

research_metrics = []

def add_research_metric(name, y_true, prediction, probability=None):
    research_metrics.append({
        "Model": name,
        "Precision": precision_score(y_true, prediction, zero_division=0),
        "Recall": recall_score(y_true, prediction, zero_division=0),
        "F1": f1_score(y_true, prediction, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probability if probability is not None else prediction),
        "PR_AUC": average_precision_score(y_true, probability if probability is not None else prediction)
    })

add_research_metric(
    "Random Forest",
    y_test,
    research_rf_prediction,
    rf_test_probability
)

add_research_metric(
    "Isolation Forest",
    y_test,
    iso_test_prediction,
    iso_test_prediction
)

add_research_metric(
    "Hybrid Engine",
    y_test,
    hybrid_test_prediction,
    hybrid_test_score
)

research_metrics_df = pd.DataFrame(research_metrics)
research_metrics_df.to_csv(
    os.path.join(RESEARCH_DIR, "research_fraud_model_comparison.csv"),
    index=False
)

print(research_metrics_df.round(4).to_string(index=False))

# ---------------------------------------------------------------------------
# 13.4 Fraud Risk Bands and Explainability
# ---------------------------------------------------------------------------
print("\n[13.4] FRAUD RISK EXPLAINABILITY")

risk_test = X_test.copy()
risk_test["transaction_id"] = data.loc[X_test.index, "transaction_id"].values
risk_test["actual_fraud"] = y_test.values
risk_test["rf_probability"] = rf_test_probability
risk_test["rule_score"] = rule_test_score.to_numpy()
risk_test["anomaly_flag"] = iso_test_prediction
risk_test["hybrid_score"] = hybrid_test_score

risk_test["risk_level"] = pd.cut(
    risk_test["hybrid_score"],
    bins=[-np.inf, 0.35, 0.65, np.inf],
    labels=["LOW", "MEDIUM", "HIGH"]
)

risk_test["reason_high_amount"] = risk_test["high_amount"]
risk_test["reason_night_transaction"] = risk_test["night_transaction"]
risk_test["reason_high_velocity"] = risk_test["high_velocity"]
risk_test["reason_unusual_device"] = risk_test["unusual_device"]
risk_test["reason_high_distance"] = risk_test["high_distance"]
risk_test["reason_failed_attempts"] = risk_test["many_failed_attempts"]

risk_export = risk_test.sort_values("hybrid_score", ascending=False).head(100)
risk_export.to_csv(
    os.path.join(RESEARCH_DIR, "top_100_fraud_risk_transactions.csv"),
    index=False
)

print("High-risk test transactions:", int((risk_test["risk_level"] == "HIGH").sum()))

# ---------------------------------------------------------------------------
# 13.5 Portfolio / Quantitative Research Summary
# ---------------------------------------------------------------------------
print("\n[13.5] QUANTITATIVE INVESTMENT SUMMARY")

portfolio_summary = {
    "Potential_Investable_Surplus_INR": float(investable_surplus),
    "Portfolio_Expected_Return_Percent": float(portfolio_return),
    "Portfolio_Volatility_Percent": float(portfolio_volatility),
    "Portfolio_Sharpe": float(portfolio_sharpe),
    "Assets_Evaluated": int(len(assets)),
    "Portfolio_Assets": int(len(selected))
}

pd.DataFrame([portfolio_summary]).to_csv(
    os.path.join(RESEARCH_DIR, "portfolio_research_summary.csv"),
    index=False
)

# ---------------------------------------------------------------------------
# 13.6 Research-Grade Graphs
# ---------------------------------------------------------------------------
print("\n[13.6] GENERATING PRESENTATION GRAPHS")

# Graph 7: Category spending
if not category_report.empty:
    plt.figure(figsize=(11, 6))
    plt.bar(
        category_report["Category"],
        category_report["Scenario_Spending_INR"]
    )
    plt.title("FINVORA-X: Category-Wise Spending Behaviour")
    plt.xlabel("Spending Category")
    plt.ylabel("Scenario Spending (INR)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESEARCH_DIR, "07_category_spending.png"), dpi=180)


# Graph 8: Monthly income vs expenditure
plt.figure(figsize=(11, 6))
plt.plot(monthly_report["Month"], monthly_report["Income_INR"], marker="o", label="Income")
plt.plot(monthly_report["Month"], monthly_report["Expenses_INR"], marker="o", label="Expenses")
plt.title("FINVORA-X: Monthly Income vs Expenses")
plt.xlabel("Synthetic Month Index")
plt.ylabel("INR")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESEARCH_DIR, "08_income_vs_expenses.png"), dpi=180)


# Graph 9: Essential vs discretionary mix
plt.figure(figsize=(8, 8))
plt.pie(
    [essential_share, discretionary_share],
    labels=["Essential", "Discretionary"],
    autopct="%1.1f%%"
)
plt.title("FINVORA-X: Spending Behaviour Mix")
plt.tight_layout()
plt.savefig(os.path.join(RESEARCH_DIR, "09_spending_mix.png"), dpi=180)


# Graph 10: Monthly savings rate
plt.figure(figsize=(11, 6))
plt.plot(
    monthly_report["Month"],
    monthly_report["Savings_Rate_Percent"],
    marker="o"
)
plt.axhline(0, linewidth=1)
plt.title("FINVORA-X: Monthly Savings Rate")
plt.xlabel("Synthetic Month Index")
plt.ylabel("Savings Rate (%)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig(os.path.join(RESEARCH_DIR, "10_monthly_savings_rate.png"), dpi=180)


# Graph 11: Leakage-aware fraud model comparison
plt.figure(figsize=(10, 6))
x = np.arange(len(research_metrics_df))
width = 0.25
plt.bar(x - width, research_metrics_df["Precision"], width, label="Precision")
plt.bar(x, research_metrics_df["Recall"], width, label="Recall")
plt.bar(x + width, research_metrics_df["F1"], width, label="F1")
plt.xticks(x, research_metrics_df["Model"], rotation=15)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("FINVORA-X: Unseen-Test Fraud Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESEARCH_DIR, "11_research_fraud_comparison.png"), dpi=180)


# Graph 12: Fraud risk distribution
plt.figure(figsize=(10, 6))
plt.hist(
    risk_test["hybrid_score"],
    bins=30,
    alpha=0.80
)
plt.axvline(0.35, linestyle="--", label="Low/Medium boundary")
plt.axvline(0.65, linestyle="--", label="Medium/High boundary")
plt.title("FINVORA-X: Hybrid Fraud Risk Distribution")
plt.xlabel("Hybrid Fraud Risk Score")
plt.ylabel("Number of Test Transactions")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESEARCH_DIR, "12_fraud_risk_distribution.png"), dpi=180)


# Graph 13: Quantitative risk-return map
plt.figure(figsize=(11, 6))
plt.scatter(assets["Volatility"], assets["Return"])
for _, row in assets.iterrows():
    plt.annotate(
        row["Asset"],
        (row["Volatility"], row["Return"]),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8
    )
plt.xlabel("Volatility (%)")
plt.ylabel("Historical Return (%)")
plt.title("FINVORA-X: Quantitative Risk-Return Landscape")
plt.tight_layout()
plt.savefig(os.path.join(RESEARCH_DIR, "13_risk_return_landscape.png"), dpi=180)


# Graph 14: Portfolio weights
plt.figure(figsize=(10, 6))
plt.bar(selected["Asset"], selected["Weight"] * 100)
plt.ylabel("Portfolio Weight (%)")
plt.xlabel("Asset")
plt.title("FINVORA-X: Optimized Portfolio Weights")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(RESEARCH_DIR, "14_portfolio_weights.png"), dpi=180)


# ---------------------------------------------------------------------------
# 13.7 Automated Research Dashboard (PNG)
# ---------------------------------------------------------------------------
# A single executive figure is generated for the project demonstration.
fig = plt.figure(figsize=(16, 9))
fig.text(0.05, 0.94, "FINVORA-X | FINANCIAL INTELLIGENCE RESEARCH DASHBOARD", fontsize=20, weight="bold")
fig.text(0.05, 0.90, "Spending Behaviour • Fraud Intelligence • Quantitative Investment Analysis", fontsize=11)

cards = [
    ("Transactions", f"{len(data):,}"),
    ("Fraud Rate", f"{data['fraud'].mean() * 100:.2f}%"),
    ("Savings Rate", f"{savings_rate:.2f}%"),
    ("Investable Surplus", f"INR {investable_surplus:,.0f}"),
    ("RF Test F1", f"{research_metrics_df.loc[research_metrics_df['Model'] == 'Random Forest', 'F1'].iloc[0]:.3f}"),
    ("Hybrid Test F1", f"{research_metrics_df.loc[research_metrics_df['Model'] == 'Hybrid Engine', 'F1'].iloc[0]:.3f}"),
    ("Portfolio Sharpe", f"{portfolio_sharpe:.3f}"),
    ("Assets Evaluated", f"{len(assets)}")
]

for i, (label, value) in enumerate(cards):
    col = i % 4
    row = i // 4
    left = 0.05 + col * 0.235
    bottom = 0.66 - row * 0.22
    ax = fig.add_axes([left, bottom, 0.20, 0.15])
    ax.axis("off")
    ax.text(0.02, 0.72, label, fontsize=10)
    ax.text(0.02, 0.30, value, fontsize=18, weight="bold")

fig.text(0.05, 0.15, "Research Pipeline", fontsize=13, weight="bold")
fig.text(
    0.05, 0.10,
    "Transactions → Behaviour Analysis → Hybrid Fraud Detection → Investable Surplus → "
    "Quantitative Analysis → Portfolio Optimization → Backtesting",
    fontsize=11
)
fig.text(
    0.05, 0.04,
    "Synthetic-data research prototype. Investment metrics are historical/illustrative and are not financial advice.",
    fontsize=9
)

fig.savefig(
    os.path.join(RESEARCH_DIR, "00_FINVORA_X_EXECUTIVE_DASHBOARD.png"),
    dpi=180,
    bbox_inches="tight"
)
plt.close(fig)

# ---------------------------------------------------------------------------
# 13.8 Research Results Workbook-like CSV Bundle
# ---------------------------------------------------------------------------
print("\n[13.8] SAVING RESEARCH RESULT TABLES")

# Save a compact master result table suitable for the PPT/research paper.
master_results = pd.DataFrame({
    "Section": [
        "Dataset",
        "Dataset",
        "Financial Behaviour",
        "Financial Behaviour",
        "Financial Behaviour",
        "Fraud Detection",
        "Fraud Detection",
        "Investment",
        "Investment"
    ],
    "Metric": [
        "Transactions",
        "Synthetic Fraud Rate",
        "Potential Investable Surplus",
        "Savings Rate",
        "Expense Ratio",
        "Hybrid Test F1",
        "Hybrid Test ROC-AUC",
        "Portfolio Sharpe",
        "Portfolio Volatility"
    ],
    "Value": [
        len(data),
        data["fraud"].mean() * 100,
        investable_surplus,
        savings_rate,
        expense_ratio,
        research_metrics_df.loc[research_metrics_df["Model"] == "Hybrid Engine", "F1"].iloc[0],
        research_metrics_df.loc[research_metrics_df["Model"] == "Hybrid Engine", "ROC_AUC"].iloc[0],
        portfolio_sharpe,
        portfolio_volatility
    ]
})

master_results.to_csv(
    os.path.join(RESEARCH_DIR, "FINVORA_X_MASTER_RESULTS.csv"),
    index=False
)

# ---------------------------------------------------------------------------
# 13.9 Text Research Report
# ---------------------------------------------------------------------------
report_path = os.path.join(RESEARCH_DIR, "FINVORA_X_RESEARCH_SUMMARY.txt")
with open(report_path, "w", encoding="utf-8") as report:
    report.write("FINVORA-X RESEARCH SUMMARY\n")
    report.write("=" * 72 + "\n\n")
    report.write("Research pipeline:\n")
    report.write("Transactions -> Spending Behaviour -> Fraud Detection -> "
                 "Investable Surplus -> Quantitative Investment -> Portfolio -> Backtesting\n\n")
    report.write("DATASET\n")
    report.write(f"Transactions: {len(data):,}\n")
    report.write(f"Synthetic fraud rate: {data['fraud'].mean() * 100:.2f}%\n\n")
    report.write("FINANCIAL BEHAVIOUR\n")
    report.write(f"Monthly income scenario: INR {monthly_income:,.2f}\n")
    report.write(f"Essential expenses: INR {essential_expenses:,.2f}\n")
    report.write(f"Discretionary expenses: INR {discretionary_expenses:,.2f}\n")
    report.write(f"Emergency reserve: INR {emergency_reserve:,.2f}\n")
    report.write(f"Potential investable surplus: INR {investable_surplus:,.2f}\n")
    report.write(f"Savings rate: {savings_rate:.2f}%\n")
    report.write(f"Expense ratio: {expense_ratio:.2f}%\n")
    report.write(f"Highest spending category: {category_share.index[0] if not category_share.empty else 'N/A'}\n\n")
    report.write("FRAUD VALIDATION ON UNSEEN TEST SET\n")
    report.write(research_metrics_df.round(4).to_string(index=False))
    report.write("\n\nQUANTITATIVE INVESTMENT\n")
    report.write(f"Assets evaluated: {len(assets)}\n")
    report.write(f"Portfolio expected return: {portfolio_return:.2f}%\n")
    report.write(f"Portfolio volatility: {portfolio_volatility:.2f}%\n")
    report.write(f"Portfolio Sharpe: {portfolio_sharpe:.3f}\n\n")
    report.write("IMPORTANT METHODOLOGICAL NOTE\n")
    report.write("The original master code is preserved. The presentation layer uses the "
                 "synthetic transaction distribution for spending-category analysis and "
                 "adds an unseen-test fraud evaluation. Market values remain illustrative "
                 "until replaced with verified historical market/AMFI data.\n")
    report.write("This is a research prototype and not financial advice.\n")

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# DISPLAY ALL 14 GRAPHS TOGETHER
# ---------------------------------------------------------------------------
print("\nDisplaying all 14 FINVORA-X graphs together...")
plt.show(block=True)

# 13.10 Final Executive Console Output
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("FINVORA-X FINAL RESEARCH DASHBOARD")
print("=" * 72)
print(f"Transactions processed       : {len(data):,}")
print(f"Synthetic fraud rate         : {data['fraud'].mean() * 100:.2f}%")
print(f"Highest spending category    : {category_share.index[0] if not category_share.empty else 'N/A'}")
print(f"Potential investable surplus : INR {investable_surplus:,.2f}")
print(f"Savings rate                 : {savings_rate:.2f}%")
print(f"Hybrid test F1               : {research_metrics_df.loc[research_metrics_df['Model'] == 'Hybrid Engine', 'F1'].iloc[0]:.4f}")
print(f"Hybrid test ROC-AUC          : {research_metrics_df.loc[research_metrics_df['Model'] == 'Hybrid Engine', 'ROC_AUC'].iloc[0]:.4f}")
print(f"Portfolio Sharpe             : {portfolio_sharpe:.4f}")
print(f"Portfolio volatility         : {portfolio_volatility:.2f}%")
print("=" * 72)
print("Research-grade files saved in:")
print("  ", RESEARCH_DIR)
print("\nGenerated presentation assets:")
print("  00_FINVORA_X_EXECUTIVE_DASHBOARD.png")
print("  07_category_spending.png")
print("  08_income_vs_expenses.png")
print("  09_spending_mix.png")
print("  10_monthly_savings_rate.png")
print("  11_research_fraud_comparison.png")
print("  12_fraud_risk_distribution.png")
print("  13_risk_return_landscape.png")
print("  14_portfolio_weights.png")


# ============================================================================
# FINAL INVIGILATOR-FRIENDLY CONSOLE DASHBOARD
# ============================================================================
# This is intentionally a compact, presentation-ready summary. It is printed
# after all calculations and graph generation so the examiner can immediately
# see the key outputs without reading the detailed logs above.

hybrid_row = research_metrics_df.loc[
    research_metrics_df["Model"].eq("Hybrid Engine")
]
hybrid_f1_final = float(hybrid_row["F1"].iloc[0]) if not hybrid_row.empty else float("nan")
hybrid_auc_final = float(hybrid_row["ROC_AUC"].iloc[0]) if not hybrid_row.empty else float("nan")
rf_row = research_metrics_df.loc[
    research_metrics_df["Model"].eq("Random Forest")
]
rf_auc_final = float(rf_row["ROC_AUC"].iloc[0]) if not rf_row.empty else float("nan")

high_risk_count = int((risk_test["risk_level"] == "HIGH").sum()) if "risk_level" in risk_test else 0
assets_evaluated = int(len(assets))

print("\\n")
print("=" * 72)
print("                 FINVORA-X")
print("       FINANCIAL INTELLIGENCE SYSTEM")
print("=" * 72)

print("\\nDATASET")
print(f"Transactions processed              : {len(data):,}")
print(f"Fraudulent transactions             : {int(data['fraud'].sum()):,}")

print("\\nFINANCIAL BEHAVIOUR")
print(f"Total expenditure                   : INR {scenario_expenses:,.2f}")
print(f"Savings rate                        : {savings_rate:.2f}%")
print(f"Potential investable surplus        : INR {investable_surplus:,.2f}")

print("\\nFRAUD INTELLIGENCE")
print(f"Random Forest ROC-AUC               : {rf_auc_final:.4f}")
print(f"Hybrid Model F1                     : {hybrid_f1_final:.4f}")
print(f"High-risk transactions              : {high_risk_count:,}")

print("\\nINVESTMENT INTELLIGENCE")
print(f"Assets evaluated                    : {assets_evaluated}")
print(f"Portfolio volatility                : {portfolio_volatility:.2f}%")
print(f"Sharpe Ratio                        : {portfolio_sharpe:.2f}")
print(f"Maximum Drawdown                    : {max_drawdown:.2f}%")

print("\\nBACKTEST")
print(f"Portfolio return                    : {portfolio_total_return:.2f}%")
print(f"Benchmark return                    : {benchmark_total_return:.2f}%")
print("=" * 72)
print("FINVORA-X analysis completed successfully.")

print("=" * 72)