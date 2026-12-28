#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FINVORA-X v2  |  AI-Driven Financial Intelligence System
Fraud Detection + Quantitative Investment Analysis

What changed versus the original script
---------------------------------------
* A BRAND-NEW 50,000-transaction synthetic dataset is generated on every run.
  The seed is drawn from OS entropy, printed, and saved in run_metadata.json,
  so any run can still be reproduced with:  python FINVORA_X_v2.py --seed 123
* Every model is evaluated on the SAME unseen 25 % test split (the original
  scored the hybrid engine on the full dataset, i.e. partly on training rows).
* Fraud generation is vectorised and has realistic overlap (hard negatives,
  weak / multi-signal fraud), so scores are no longer a trivial 1.000.
* Portfolio risk uses the covariance matrix (the original assumed zero
  correlation), trading costs are charged on full traded notional, and the
  incomplete current month is dropped from market data.
* All figures share one professional style, are saved as PNG (200 dpi) AND
  one combined PDF, and each run goes to its own results/run_<timestamp>/ folder.
* XGBoost / SHAP / yfinance are optional: the script degrades gracefully.
* Hybrid engine = LEARNED stacking of all detectors (weights fitted on a validation
  split); the original fixed-weight blend is kept in the table for comparison.
* Thresholds are tuned on validation data only; 95% bootstrap confidence intervals
  are reported for the hybrid F1 and ROC-AUC.
* Business view: fraud losses saved vs review cost (set FINVORA_REVIEW_COST).
* Terminal output is a guided report: boxed tables, bars, plain-English notes,
  an executive summary and health checks. The same text is saved to run_log.txt.
  Use --plain for ASCII-only output; set FORCE_COLOR=1 to colour IDE consoles.

Usage
-----
    python FINVORA_X_v2.py                 # new data, all figures, show windows
    python FINVORA_X_v2.py --no-show       # save only (servers / batch runs)
    python FINVORA_X_v2.py --skip-market   # fraud + behaviour only (offline)
    python FINVORA_X_v2.py --seed 7        # reproduce a specific run
    python FINVORA_X_v2.py --plain         # ASCII-only terminal (old consoles)

Research prototype - not financial advice.
"""
from __future__ import annotations

import argparse
import builtins
import contextlib
import json
import os
import platform
import re
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
try:  # avoid UnicodeEncodeError on Windows consoles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============================================================================
# CONFIGURATION
# ============================================================================
N_TRANSACTIONS = 50_000
FRAUD_RATE = 0.08
TEST_SIZE = 0.25
VAL_SIZE = 0.20                 # share of the training part held out to tune thresholds
BOOTSTRAPS = 300                # resamples for the 95% confidence intervals

HARD_NEGATIVE_RATE = 0.012      # legitimate rows that look "suspicious"
SECOND_SIGNAL_PROB = 0.30       # fraud rows carrying a second scenario

RISK_FREE_RATE = 0.06           # annual assumption (disclose in report)
FEE_ONE_WAY = 0.001             # 10 bps commission/fees per unit of traded notional
SLIPPAGE_ONE_WAY = 0.0005       # 5 bps modelled slippage
LOOKBACK_MONTHS = 12
TEST_MONTHS = 36
MIN_TEST_MONTHS = 12
HISTORY_YEARS = 12
TOP_N = 6
MAX_FUNDS = 2                   # near-identical index funds are not real diversification

STOCKS = {"RELIANCE": "RELIANCE.NS", "TCS": "TCS.NS", "INFY": "INFY.NS",
          "HDFCBANK": "HDFCBANK.NS", "ICICIBANK": "ICICIBANK.NS", "ITC": "ITC.NS",
          "BHARTIARTL": "BHARTIARTL.NS", "SUNPHARMA": "SUNPHARMA.NS"}
BENCHMARK = "^NSEI"
MF_TERMS = ["UTI Nifty 50 Index Fund Direct Growth",
            "HDFC Nifty 50 Index Fund Direct Growth",
            "ICICI Prudential Nifty 50 Index Fund Direct Growth",
            "SBI Nifty Index Fund Direct Growth",
            "Nippon India Index Fund Nifty 50 Plan Growth"]

MERCHANTS = ["Grocery", "Fuel", "Restaurant", "Online Shopping", "Utility", "Travel",
             "Pharmacy", "Entertainment", "Salary", "Investment", "Transfer"]
CHANNELS = ["UPI", "CARD", "NETBANKING", "ATM"]
NON_SPEND = {"Salary", "Investment", "Transfer"}
MERCHANT_INFO = {  # merchant -> (category, group)
    "Grocery": ("Groceries", "Essential"), "Fuel": ("Fuel & Transport", "Essential"),
    "Utility": ("Bills & Utilities", "Essential"), "Pharmacy": ("Healthcare", "Essential"),
    "Restaurant": ("Dining", "Discretionary"), "Online Shopping": ("Shopping", "Discretionary"),
    "Travel": ("Travel", "Discretionary"), "Entertainment": ("Entertainment", "Discretionary")}

HOUR_WEIGHTS = np.array([.3, .2, .15, .15, .2, .4, .8, 1.2, 1.5, 1.6, 1.6, 1.6, 1.7, 1.6,
                         1.5, 1.5, 1.6, 1.7, 1.8, 1.7, 1.4, 1.0, .7, .45])
SCENARIOS = ["high_value", "night", "velocity", "new_device", "geo_jump", "failed_attempts"]
SCENARIO_SAMPLERS = {  # column, sampler - ranges deliberately overlap legitimate behaviour
    "high_value": ("amount", lambda r, k: r.uniform(12_000, 150_000, k)),
    "night": ("hour", lambda r, k: r.choice([23, 0, 1, 2, 3, 4, 5], k)),
    "velocity": ("velocity", lambda r, k: r.integers(5, 30, k)),
    "new_device": ("device_id", lambda r, k: r.integers(101, 200, k)),
    "geo_jump": ("distance_km", lambda r, k: r.uniform(60, 1000, k)),
    "failed_attempts": ("failed_attempts", lambda r, k: r.integers(2, 10, k)),
}

FEATURES = ["amount", "hour", "device_id", "velocity", "account_age_days", "distance_km",
            "failed_attempts", "night_transaction", "high_amount", "high_velocity",
            "unusual_device", "high_distance", "many_failed_attempts"]
ISO_FEATURES = ["amount", "hour", "device_id", "velocity", "distance_km", "failed_attempts"]
RULE_WEIGHTS = {"high_amount": .25, "night_transaction": .15, "high_velocity": .20,
                "unusual_device": .15, "high_distance": .10, "many_failed_attempts": .15}
REASON_TEXT = {"high_amount": "high amount", "night_transaction": "night-time",
               "high_velocity": "high velocity", "unusual_device": "unknown device",
               "high_distance": "geo jump", "many_failed_attempts": "failed attempts"}
HYBRID_W = (0.25, 0.50, 0.25)   # rule, ML probability, anomaly flag
HYBRID_THRESHOLD = 0.50
RISK_BANDS = (0.35, 0.65)

# ============================================================================
# STYLE (one look for every figure)
# ============================================================================
C = {"blue": "#1F4E79", "red": "#D1495B", "green": "#2A9D8F", "amber": "#EDAE49",
     "purple": "#6C5B7B", "teal": "#00798C", "grey": "#8A8F98", "ink": "#1B1F27",
     "light": "#EEF1F5", "line": "#DDE2E8"}
MODEL_COLORS = {"Rule-based": "#8A8F98", "Logistic Regression": "#EDAE49",
                "Random Forest": "#2A9D8F", "XGBoost": "#6C5B7B",
                "Isolation Forest": "#00798C", "Autoencoder": "#B08968",
                "Hybrid (fixed weights)": "#F4A261", "Hybrid Engine": "#D1495B"}


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#B8BEC8", "axes.linewidth": 0.9,
        "axes.grid": True, "grid.color": "#E6E9EE", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.labelcolor": "#3A3F4A", "axes.labelsize": 10.5,
        "xtick.color": "#4B5160", "ytick.color": "#4B5160", "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5, "legend.frameon": False, "legend.fontsize": 9.5,
        "lines.linewidth": 2.0, "figure.max_open_warning": 0,
        "axes.prop_cycle": cycler(color=[C["blue"], C["red"], C["green"], C["amber"],
                                         C["purple"], C["teal"], "#B08968", C["grey"]]),
    })


def inr(x, pos=None):
    """Indian-style compact rupee formatter: 1.2L, 3.4Cr ..."""
    a, s = abs(x), "-" if x < 0 else ""
    if a >= 1e7:
        return f"{s}\u20b9{a / 1e7:.1f}Cr"
    if a >= 1e5:
        return f"{s}\u20b9{a / 1e5:.1f}L"
    if a >= 1e3:
        return f"{s}\u20b9{a / 1e3:.0f}K"
    return f"{s}\u20b9{a:.0f}"


def head(ax, title, subtitle=None):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=C["ink"],
                 pad=26 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=9.2,
                color="#5B6270", va="bottom")


class Reporter:
    """Saves each figure as PNG + page in one PDF; keeps windows open if requested."""

    def __init__(self, run_dir, show, seed):
        self.dir = os.path.join(run_dir, "figures")
        os.makedirs(self.dir, exist_ok=True)
        self.pdf = PdfPages(os.path.join(run_dir, "FINVORA_X_all_figures.pdf"))
        self.show, self.count, self.files = show, 0, []
        self.footer = (f"FINVORA-X  |  synthetic transactions (seed {seed})  |  market data: "
                       "Yahoo Finance / MFAPI (third-party)  |  research prototype, not financial advice")

    def fig(self, w=11, h=6, **kw):
        return plt.subplots(figsize=(w, h), **kw)

    def save(self, fig, slug, tight=True):
        self.count += 1
        if tight:
            try:
                fig.tight_layout(rect=(0, 0.03, 1, 1))
            except Exception:
                pass
        fig.text(0.995, 0.004, self.footer, ha="right", va="bottom", fontsize=6.8, color=C["grey"])
        path = os.path.join(self.dir, f"{self.count:02d}_{slug}.png")
        fig.savefig(path)
        self.pdf.savefig(fig)
        self.files.append(path)
        if not self.show:
            plt.close(fig)

    def close(self):
        self.pdf.close()


# ============================================================================
# TERMINAL UI  (dependency-free: colours, boxed tables, bars, timers, run log)
# ============================================================================
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
LOG = []
USE_COLOR = False
CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "blue": "34",
         "magenta": "35", "cyan": "36", "gray": "90"}
SYM_UNI = {"ok": "\u2714", "warn": "\u25b2", "bad": "\u2718", "arrow": "\u25b8",
           "full": "\u2588", "empty": "\u2591", "dot": "\u2022", "flow": "  \u203a  "}
SYM_ASC = {"ok": "OK", "warn": "!", "bad": "X", "arrow": ">", "full": "#", "empty": "-",
           "dot": "*", "flow": " -> "}
BOX_UNI = dict(tl="\u250c", tr="\u2510", bl="\u2514", br="\u2518", h="\u2500", v="\u2502",
               tj="\u252c", bj="\u2534", lj="\u251c", rj="\u2524", x="\u253c", hh="\u2501")
BOX_ASC = dict(tl="+", tr="+", bl="+", br="+", h="-", v="|", tj="+", bj="+", lj="+", rj="+",
               x="+", hh="=")
SYM, BX, WIDTH = SYM_UNI, BOX_UNI, 100


def set_terminal(plain=False):
    global USE_COLOR, SYM, BX, WIDTH
    wants = sys.stdout.isatty() or bool(os.getenv("FORCE_COLOR"))
    USE_COLOR = (not plain) and wants and not os.getenv("NO_COLOR")
    SYM, BX = (SYM_ASC, BOX_ASC) if plain else (SYM_UNI, BOX_UNI)
    WIDTH = max(80, min(shutil.get_terminal_size((100, 24)).columns - 2, 112))
    if os.name == "nt":
        os.system("")  # enables ANSI colours on Windows 10+ consoles


def paint(text, *styles):
    if not USE_COLOR or not styles:
        return str(text)
    return "".join(f"\x1b[{CODES[s]}m" for s in styles) + str(text) + "\x1b[0m"


def vlen(s):
    return len(ANSI_RE.sub("", str(s)))


def say(*args, sep=" ", end="\n"):
    text = sep.join(str(a) for a in args)
    builtins.print(text, end=end, flush=True)
    LOG.append(ANSI_RE.sub("", text) + end)


def rule(char=None, style="gray"):
    say(paint((char or BX["h"]) * WIDTH, style))


def kv(label, value, width=30):
    say(f"  {paint(label.ljust(width), 'gray')} {value}")


def note(text):
    say("  " + paint(text, "dim"))


def grade(v):
    return "green" if v >= 0.8 else ("yellow" if v >= 0.6 else "red")


def bar(value, vmax=1.0, width=14, style=None):
    ok = vmax > 0 and np.isfinite(value)
    n = int(round(max(0.0, min(1.0, value / vmax)) * width)) if ok else 0
    s = SYM["full"] * n + SYM["empty"] * (width - n)
    return paint(s, style) if style else s


def money(x):
    return f"INR {x:,.0f}"


def signed(v, fmt="{:+.1%}"):
    if v is None or not np.isfinite(v):
        return paint("n/a", "gray")
    return paint(fmt.format(v), "green" if v > 0 else ("red" if v < 0 else "gray"))


def banner(seed, run_dir, n):
    rule(BX["hh"], "cyan")
    say("  " + paint("FINVORA-X v2", "bold", "cyan") + paint("   AI-Driven Financial Intelligence System", "bold"))
    say(paint("  Fraud detection  +  spending behaviour  +  quantitative investment analysis", "dim"))
    rule(BX["hh"], "cyan")
    kv("Run started", datetime.now().strftime("%d %b %Y, %H:%M:%S"))
    kv("Dataset", f"{n:,} NEW synthetic transactions  (seed {seed})")
    kv("Output folder", run_dir)
    flow = ["Data", "Fraud models", "Business impact", "Spending", "Market + portfolio", "Figures", "Summary"]
    say()
    say("  " + paint("Pipeline", "gray") + "  " + paint(SYM["flow"].join(flow), "bold"))


def section(i, n, title, subtitle=None):
    say()
    say(paint(f" STEP {i}/{n} ", "bold", "cyan") + paint(f"{SYM['arrow']} {title}", "bold"))
    rule()
    if subtitle:
        note(subtitle)


@contextlib.contextmanager
def timed(text):
    t = time.time()
    say(f"  {paint('...', 'cyan')} {text}")
    yield
    say(f"  {paint(SYM['ok'], 'green')} done {paint(f'({time.time() - t:.1f}s)', 'dim')}")


def table(headers, rows, align=None, title=None, indent=2):
    cols = len(headers)
    align = align or ["l"] + ["r"] * (cols - 1)
    rows = [[str(c) for c in r] for r in rows]
    widths = [max([vlen(headers[i])] + [vlen(r[i]) for r in rows]) for i in range(cols)]

    def cell(s, w, a):
        gap = w - vlen(s)
        if a == "r":
            return " " * gap + s
        if a == "c":
            return " " * (gap // 2) + s + " " * (gap - gap // 2)
        return s + " " * gap

    def edge(l, j, r):
        return " " * indent + paint(l + j.join(BX["h"] * (w + 2) for w in widths) + r, "gray")

    v = paint(BX["v"], "gray")
    if title:
        say(" " * indent + paint(title, "bold"))
    say(edge(BX["tl"], BX["tj"], BX["tr"]))
    say(" " * indent + v + v.join(" " + cell(paint(h, "bold"), widths[i], "c") + " "
                                  for i, h in enumerate(headers)) + v)
    say(edge(BX["lj"], BX["x"], BX["rj"]))
    for r in rows:
        say(" " * indent + v + v.join(" " + cell(r[i], widths[i], align[i]) + " " for i in range(cols)) + v)
    say(edge(BX["bl"], BX["bj"], BX["br"]))


# ============================================================================
# 1. SYNTHETIC DATA  (new every run)
# ============================================================================
def generate_transactions(n, fraud_rate, rng):
    df = pd.DataFrame({
        "transaction_id": [f"T{i:06d}" for i in range(n)],
        "amount": np.clip(rng.lognormal(7.0, 0.85, n), 100, 20_000),
        "hour": rng.choice(24, n, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum()),
        "device_id": rng.integers(1, 101, n),
        "velocity": np.clip(1 + rng.poisson(1.6, n), 1, 12),
        "merchant": rng.choice(MERCHANTS, n),
        "channel": rng.choice(CHANNELS, n),
        "account_age_days": rng.integers(30, 2500, n),
        "distance_km": rng.gamma(2.0, 8.0, n),
        "failed_attempts": rng.poisson(0.25, n),
    })

    def inject(col, rate, sampler):  # legitimate-but-unusual behaviour ("hard negatives")
        idx = rng.choice(n, int(n * rate), replace=False)
        df.loc[idx, col] = sampler(len(idx))

    inject("amount", HARD_NEGATIVE_RATE * .7, lambda k: rng.uniform(25_000, 90_000, k))
    inject("device_id", HARD_NEGATIVE_RATE * 1.2, lambda k: rng.integers(101, 200, k))
    inject("distance_km", HARD_NEGATIVE_RATE * .8, lambda k: rng.uniform(100, 600, k))
    inject("hour", HARD_NEGATIVE_RATE * 2.0, lambda k: rng.choice([0, 1, 2, 3, 4], k))
    inject("failed_attempts", HARD_NEGATIVE_RATE * .5, lambda k: rng.integers(3, 6, k))

    fraud_idx = rng.choice(n, int(round(n * fraud_rate)), replace=False)
    primary = rng.choice(SCENARIOS, len(fraud_idx))
    df["fraud"] = 0
    df["fraud_scenario"] = "legitimate"
    df.loc[fraud_idx, "fraud"] = 1
    df.loc[fraud_idx, "fraud_scenario"] = primary

    def apply(idx, scenario):
        if len(idx):
            col, sampler = SCENARIO_SAMPLERS[scenario]
            df.loc[idx, col] = sampler(rng, len(idx))

    for s in SCENARIOS:
        apply(fraud_idx[primary == s], s)
    has_second = rng.random(len(fraud_idx)) < SECOND_SIGNAL_PROB
    second = rng.choice(SCENARIOS, len(fraud_idx))
    for s in SCENARIOS:
        apply(fraud_idx[has_second & (second == s) & (second != primary)], s)
    return df


def engineer_features(df):
    df["night_transaction"] = ((df["hour"] <= 5) | (df["hour"] >= 23)).astype(int)
    df["high_amount"] = (df["amount"] > 25_000).astype(int)
    df["high_velocity"] = (df["velocity"] > 8).astype(int)
    df["unusual_device"] = (df["device_id"] > 100).astype(int)
    df["high_distance"] = (df["distance_km"] > 100).astype(int)
    df["many_failed_attempts"] = (df["failed_attempts"] >= 3).astype(int)
    return df


def rule_score(df):
    return sum(w * df[c] for c, w in RULE_WEIGHTS.items()).astype(float)


# ============================================================================
# 2. FRAUD MODELS  (fit on train, tune thresholds on validation, report on test)
# ============================================================================
def best_f1_threshold(y, s):
    """Decision threshold that maximises F1 on the validation split."""
    p, r, t = precision_recall_curve(y, s)
    if len(t) == 0:
        return 0.5
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


def train_models(X_tr, y_tr, seed, fraud_rate):
    m = SimpleNamespace(xgb=None)
    m.lr = Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                  random_state=seed))]).fit(X_tr, y_tr)
    m.rf = RandomForestClassifier(n_estimators=250, max_depth=14, min_samples_leaf=2,
                                  class_weight="balanced", random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
    try:
        from xgboost import XGBClassifier
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)) ** 0.5
        m.xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.85,
                              colsample_bytree=0.85, reg_lambda=1.0, eval_metric="logloss",
                              random_state=seed, n_jobs=-1, scale_pos_weight=spw).fit(X_tr, y_tr)
    except ImportError:
        pass
    m.iso = IsolationForest(n_estimators=300, contamination=fraud_rate, random_state=seed,
                            n_jobs=-1).fit(X_tr[ISO_FEATURES])
    # Autoencoder-style detector: learns to reconstruct LEGITIMATE training rows only.
    legit = X_tr[y_tr == 0].astype(float)
    m.ae_scaler = StandardScaler().fit(legit)
    A = m.ae_scaler.transform(legit)
    m.ae = MLPRegressor(hidden_layer_sizes=(32, 12, 32), alpha=1e-3, learning_rate_init=1e-3,
                        max_iter=250, early_stopping=True, validation_fraction=0.1,
                        n_iter_no_change=15, random_state=seed).fit(A, A)
    m.ae_thr = float(np.quantile(np.mean((A - m.ae.predict(A)) ** 2, axis=1), 0.95))
    return m


def score_models(m, X):
    """Continuous score of every detector for the rows of X (higher = more suspicious)."""
    rule = rule_score(X).to_numpy()
    rf_p = m.rf.predict_proba(X)[:, 1]
    iso_flag = (m.iso.predict(X[ISO_FEATURES]) == -1).astype(int)
    A = m.ae_scaler.transform(X.astype(float))
    comp = {"Rule-based": rule,
            "Logistic Regression": m.lr.predict_proba(X)[:, 1],
            "Random Forest": rf_p,
            "Isolation Forest": -m.iso.score_samples(X[ISO_FEATURES]),
            "Autoencoder": np.mean((A - m.ae.predict(A)) ** 2, axis=1),
            "Hybrid (fixed weights)": HYBRID_W[0] * rule + HYBRID_W[1] * rf_p + HYBRID_W[2] * iso_flag}
    if m.xgb is not None:
        comp["XGBoost"] = m.xgb.predict_proba(X)[:, 1]
    return comp, iso_flag


def stack_matrix(comp, iso_flag):
    names = ["Rule score", "Logistic Regression", "Random Forest"]
    cols = [comp["Rule-based"], comp["Logistic Regression"], comp["Random Forest"]]
    if "XGBoost" in comp:
        names.append("XGBoost")
        cols.append(comp["XGBoost"])
    names += ["Isolation Forest flag", "Autoencoder error (log)"]
    cols += [iso_flag.astype(float), np.log1p(comp["Autoencoder"])]
    return np.column_stack(cols), names


def decide(m, comp_val, iso_val, y_val, comp_te, iso_te):
    """Turn scores into alerts. Thresholds and the stacking weights are learned on
    validation data only - the test split is never touched."""
    scores, thr = {}, {}
    for name, s in comp_te.items():
        if name == "Isolation Forest":
            pred, thr[name] = iso_te, "native"
        elif name == "Autoencoder":
            pred, thr[name] = (s >= m.ae_thr).astype(int), "p95 legit"
        else:
            thr[name] = best_f1_threshold(y_val, comp_val[name])
            pred = (s >= thr[name]).astype(int)
        scores[name] = (s, pred)
    # Hybrid engine = logistic-regression stack over all detector outputs (learned weights).
    Zv, names = stack_matrix(comp_val, iso_val)
    Zt, _ = stack_matrix(comp_te, iso_te)
    m.stack = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])
    oof = cross_val_predict(m.stack, Zv, y_val, cv=5, method="predict_proba")[:, 1]
    m.stack.fit(Zv, y_val)
    m.stack_names = names
    thr["Hybrid Engine"] = best_f1_threshold(y_val, oof)
    hs = m.stack.predict_proba(Zt)[:, 1]
    scores["Hybrid Engine"] = (hs, (hs >= thr["Hybrid Engine"]).astype(int))
    order = [k for k in MODEL_COLORS if k in scores]
    return {k: scores[k] for k in order}, {k: thr[k] for k in order}


def metrics_table(y, scores, thr):
    rows = []
    for name, (s, pred) in scores.items():
        rows.append({"Model": name, "Threshold": thr[name],
                     "Precision": precision_score(y, pred, zero_division=0),
                     "Recall": recall_score(y, pred, zero_division=0),
                     "F1": f1_score(y, pred, zero_division=0),
                     "ROC_AUC": roc_auc_score(y, s),
                     "PR_AUC": average_precision_score(y, s)})
    return pd.DataFrame(rows)


def bootstrap_ci(y, score, pred, n_boot, rng):
    """95% bootstrap confidence intervals for F1 and ROC-AUC on the test set."""
    n, f1s, aucs = len(y), [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        f1s.append(f1_score(y[i], pred[i], zero_division=0))
        aucs.append(roc_auc_score(y[i], score[i]))
    return np.percentile(f1s, [2.5, 97.5]), np.percentile(aucs, [2.5, 97.5])


def business_impact(amount, y, scores, review_cost):
    """Money view: missed fraud loses its full amount, every alert costs a review."""
    fraud_total = float(amount[y == 1].sum())
    rows = [{"Strategy": "No detection", "Alerts": 0, "Fraud_Loss": fraud_total, "Review_Cost": 0.0}]
    for name in ("Hybrid Engine", "Random Forest", "XGBoost"):
        if name in scores:
            pred = scores[name][1]
            rows.append({"Strategy": name, "Alerts": int(pred.sum()),
                         "Fraud_Loss": float(amount[(y == 1) & (pred == 0)].sum()),
                         "Review_Cost": float(pred.sum() * review_cost)})
    rows.append({"Strategy": "Review everything", "Alerts": len(y), "Fraud_Loss": 0.0,
                 "Review_Cost": float(len(y) * review_cost)})
    df = pd.DataFrame(rows)
    df["Total_Cost"] = df["Fraud_Loss"] + df["Review_Cost"]
    df["Saving"] = fraud_total - df["Total_Cost"]
    return df


def latest_snapshot(md, names):
    """Latest AVAILABLE daily close / NAV (display only - not a live quote)."""
    rows = []
    for a in names:
        s = md.series[a].dropna()
        last_dt, last = s.index.max(), float(s.iloc[-1])

        def chg(days):
            ref = s[:last_dt - pd.Timedelta(days=days)]
            return last / float(ref.iloc[-1]) - 1 if len(ref) else np.nan

        rows.append({"Asset": a, "Last_Date": last_dt.date().isoformat(),
                     "Age_Days": int((pd.Timestamp(date.today()) - last_dt.normalize()).days),
                     "Last_Close_or_NAV": last, "Chg_1M": chg(30), "Chg_3M": chg(91), "Chg_12M": chg(365)})
    return pd.DataFrame(rows)


def plot_business_impact(rep, bi, review_cost):
    fig, ax = rep.fig(11.5, 6.4)
    x = np.arange(len(bi))
    ax.bar(x, bi["Fraud_Loss"], .55, color=C["red"], label="Fraud losses (missed fraud)")
    ax.bar(x, bi["Review_Cost"], .55, bottom=bi["Fraud_Loss"], color=C["amber"],
           label=f"Review cost (\u20b9{review_cost:,.0f} per alert)")
    for i, r in enumerate(bi.itertuples()):
        ax.text(i, r.Total_Cost * 1.015, f"{inr(r.Total_Cost)}\nsaved {inr(r.Saving)}", ha="center",
                va="bottom", fontsize=9, color=C["ink"])
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" ", "\n", 1) for s in bi["Strategy"]])
    ax.yaxis.set_major_formatter(FuncFormatter(inr))
    ax.set_ylim(0, bi["Total_Cost"].max() * 1.2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    head(ax, "What fraud detection is worth (synthetic test set)",
         "Total cost = value of fraud that slips through + cost of reviewing alerts; lower is better")
    rep.save(fig, "business_impact")


# ============================================================================
# 3. FINANCIAL BEHAVIOUR (scenario-based; transactions give the category mix)
# ============================================================================
def analyse_behaviour(data, income, essential, discretionary, reserve):
    spend = data.loc[(data["fraud"] == 0) & (~data["merchant"].isin(NON_SPEND))]
    by_merchant = spend.groupby("merchant")["amount"].sum()
    rows = []
    for group, total in (("Essential", essential), ("Discretionary", discretionary)):
        members = [m for m, (_, g) in MERCHANT_INFO.items() if g == group and m in by_merchant]
        base = by_merchant[members]
        for m in members:
            rows.append({"Category": MERCHANT_INFO[m][0], "Group": group,
                         "Scenario_Spending_INR": total * base[m] / base.sum()})
    cat = pd.DataFrame(rows).sort_values("Scenario_Spending_INR", ascending=False).reset_index(drop=True)
    cat["Share_of_Expenses_Percent"] = 100 * cat["Scenario_Spending_INR"] / cat["Scenario_Spending_INR"].sum()
    remainder = income - essential - discretionary - reserve
    surplus = max(0.0, remainder)
    return SimpleNamespace(
        categories=cat, remainder=remainder, surplus=surplus,
        savings_rate=100 * surplus / income if income > 0 else 0.0,
        expense_ratio=100 * (essential + discretionary) / income if income > 0 else 0.0,
        income=income, essential=essential, discretionary=discretionary, reserve=reserve)


# ============================================================================
# 4. REAL MARKET DATA (Yahoo Finance + MFAPI, AMFI latest-NAV cross-check)
# ============================================================================
def _clean_index(idx):
    idx = pd.DatetimeIndex(pd.to_datetime(idx, errors="coerce"))
    return idx.tz_localize(None) if idx.tz is not None else idx


def _fresh(path, refresh):
    return (not refresh) and os.path.isfile(path) and \
        date.fromtimestamp(os.path.getmtime(path)) == date.today()


def _read_cached(path, label):
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].astype(float)
    s.index = _clean_index(s.index)
    s.name = label
    return s


def _equity_close(symbol, label, folder, start, refresh):
    path = os.path.join(folder, f"{label}_daily.csv")
    if _fresh(path, refresh):
        return _read_cached(path, label)
    import yfinance as yf
    err = None
    for attempt in range(3):
        try:
            h = yf.Ticker(symbol).history(start=start, end=(date.today() + timedelta(days=1)).isoformat(),
                                          interval="1d", auto_adjust=True)
            if h is None or h.empty or "Close" not in h:
                raise ValueError("no daily Close returned")
            s = h["Close"].dropna().astype(float)
            s.index = _clean_index(s.index)
            s = s[~s.index.isna()]
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) < 260:
                raise ValueError(f"only {len(s)} observations")
            s.name = label
            s.to_csv(path, header=True)
            return s
        except Exception as exc:
            err = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"{label} ({symbol}): {err}")


def _choose_scheme(matches, term):
    import re
    tokens = [t.lower() for t in term.split() if len(t) > 2]
    best, best_score = None, -1
    for item in matches or []:
        name = str(item.get("schemeName", ""))
        low = name.lower()
        if "growth" not in low or not re.search(r"nifty\s*50(?!\d)", low):
            continue
        if any(bad in low for bad in ("idcw", "dividend", "payout", "bonus", "next 50", "equal weight")):
            continue
        score = sum(t in low for t in tokens) + (3 if "direct" in term.lower() and "direct" in low else 0)
        if score > best_score:
            best, best_score = item, score
    return best


def _mutual_fund_nav(term, folder, start, refresh):
    import requests
    r = requests.get("https://api.mfapi.in/mf/search", params={"q": term}, timeout=25)
    r.raise_for_status()
    scheme = _choose_scheme(r.json() if isinstance(r.json(), list) else [], term)
    if scheme is None:
        raise RuntimeError(f"no Nifty 50 Growth scheme found for '{term}'")
    code, name = str(scheme["schemeCode"]), str(scheme.get("schemeName", ""))
    house = name.split()[0].upper()
    label = f"{house}_N50_FUND"
    path = os.path.join(folder, f"mf_{code}_nav.csv")
    if _fresh(path, refresh):
        s = _read_cached(path, label)
    else:
        r = requests.get(f"https://api.mfapi.in/mf/{code}", timeout=40)
        r.raise_for_status()
        nav = pd.DataFrame(r.json().get("data", []))
        if nav.empty or not {"date", "nav"} <= set(nav.columns):
            raise RuntimeError(f"no NAV history for {name}")
        nav["date"] = pd.to_datetime(nav["date"], format="%d-%m-%Y", errors="coerce")
        nav["nav"] = pd.to_numeric(nav["nav"], errors="coerce")
        nav = nav.dropna().query("nav > 0").sort_values("date").drop_duplicates("date", keep="last")
        s = nav.set_index("date")["nav"].astype(float)
        s = s[s.index >= pd.Timestamp(start)]
        if len(s) < 260:
            raise RuntimeError(f"only {len(s)} NAV rows for {name}")
        s.name = label
        s.to_csv(path, header=True)
    return s, {"code": code, "name": name, "label": label}


def _amfi_crosscheck(mf_meta, mf_series):
    rows = []
    try:
        import requests
        txt = requests.get("https://www.amfiindia.com/spages/NAVAll.txt", timeout=35,
                           headers={"User-Agent": "Mozilla/5.0"}).text
        t = pd.read_csv(StringIO(txt), sep=";", header=None, skiprows=1, dtype=str,
                        engine="python", on_bad_lines="skip")
        t = t.iloc[:, :6]
        t.columns = ["code", "isin1", "isin2", "name", "nav", "date"]
        t["code"] = t["code"].astype(str).str.strip()
        t["nav"] = pd.to_numeric(t["nav"], errors="coerce")
        t["date"] = pd.to_datetime(t["date"], format="%d-%b-%Y", errors="coerce")
        for meta in mf_meta:
            s = mf_series[meta["label"]].dropna()
            hit = t[(t["code"] == meta["code"])].dropna(subset=["nav", "date"])
            last = s.index.max().normalize()
            same = hit[hit["date"] == last]
            if hit.empty:
                rows.append({"Asset": meta["label"], "AMFI_Status": "NOT FOUND"})
            elif same.empty:
                rows.append({"Asset": meta["label"], "AMFI_Status": "NO SAME-DATE OBSERVATION"})
            else:
                d = abs(float(same["nav"].iloc[-1]) - float(s.iloc[-1]))
                rows.append({"Asset": meta["label"], "Date": last.date().isoformat(),
                             "MFAPI_NAV": float(s.iloc[-1]), "AMFI_NAV": float(same["nav"].iloc[-1]),
                             "Abs_Diff": d, "AMFI_Status": "MATCH" if d <= 0.02 else "MISMATCH"})
    except Exception as exc:
        rows.append({"AMFI_Status": "CHECK UNAVAILABLE", "Error": str(exc)[:200]})
    return rows


def download_market(folder, refresh=False):
    try:
        import yfinance  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Missing yfinance. Run: python -m pip install yfinance") from exc
    os.makedirs(folder, exist_ok=True)
    start = (date.today() - timedelta(days=365 * HISTORY_YEARS + 5)).isoformat()
    series, types, sources, failed, mf_meta = {}, {}, [], [], []

    with ThreadPoolExecutor(max_workers=4) as ex:
        eq = {a: ex.submit(_equity_close, t, a, folder, start, refresh) for a, t in STOCKS.items()}
        bm = ex.submit(_equity_close, BENCHMARK, "NIFTY50_BENCHMARK", folder, start, refresh)
        mf = [(term, ex.submit(_mutual_fund_nav, term, folder, start, refresh)) for term in MF_TERMS]
        for a, fut in eq.items():
            try:
                series[a] = fut.result()
                types[a] = "Stock"
                sources.append({"Asset": a, "Type": "Stock", "Symbol": STOCKS[a], "Provider": "Yahoo Finance"})
            except Exception as exc:
                failed.append(str(exc))
        seen = set()
        for term, fut in mf:
            try:
                s, meta = fut.result()
                if meta["code"] in seen:
                    continue
                seen.add(meta["code"])
                if meta["label"] in series:
                    meta["label"] += f"_{meta['code']}"
                    s.name = meta["label"]
                series[meta["label"]] = s
                types[meta["label"]] = "Mutual Fund"
                mf_meta.append(meta)
                sources.append({"Asset": meta["label"], "Type": "Mutual Fund", "Symbol": meta["code"],
                                "Scheme": meta["name"], "Provider": "MFAPI (third-party)"})
            except Exception as exc:
                failed.append(f"{term}: {exc}")
        benchmark = bm.result()
    sources.append({"Asset": "NIFTY50_BENCHMARK", "Type": "Benchmark", "Symbol": BENCHMARK,
                    "Provider": "Yahoo Finance (price index, excludes dividends)"})
    amfi = _amfi_crosscheck(mf_meta, series) if mf_meta else []
    pd.DataFrame(amfi).to_csv(os.path.join(folder, "amfi_latest_nav_crosscheck.csv"), index=False)
    pd.DataFrame(sources).to_csv(os.path.join(folder, "market_data_sources.csv"), index=False)
    return SimpleNamespace(series=series, types=types, benchmark=benchmark, sources=sources,
                           failed=failed, amfi=amfi, start=start)


# ============================================================================
# 5. QUANT SCORING, PORTFOLIO, WALK-FORWARD BACKTEST
# ============================================================================
def build_panel(md):
    prices = pd.DataFrame(md.series)
    try:
        monthly, bench = prices.resample("ME").last(), md.benchmark.resample("ME").last()
    except ValueError:  # older pandas
        monthly, bench = prices.resample("M").last(), md.benchmark.resample("M").last()
    cutoff = pd.Timestamp(date.today())      # drop the still-incomplete current month
    monthly, bench = monthly[monthly.index <= cutoff], bench[bench.index <= cutoff]
    monthly = monthly.dropna(how="all").ffill(limit=1)
    rets = monthly.pct_change(fill_method=None)
    brets = bench.dropna().pct_change(fill_method=None).rename("Benchmark_Return")
    need, keep = LOOKBACK_MONTHS + MIN_TEST_MONTHS, list(rets.columns)
    while True:
        if len(keep) < 6:
            raise RuntimeError("Fewer than 6 assets with enough overlapping history; "
                               "no synthetic prices are substituted.")
        panel = rets[keep].join(brets, how="inner").dropna()
        if len(panel) >= need:
            return panel, keep, monthly.reindex(panel.index)[keep]
        keep.remove(min(keep, key=lambda a: rets[a].dropna().shape[0]))


def metric_pack(r):
    r = pd.Series(r).dropna().astype(float)
    if len(r) < 3:
        return None
    ann_ret = (1 + r).prod() ** (12 / len(r)) - 1
    sd = r.std(ddof=1)
    rf_m = (1 + RISK_FREE_RATE) ** (1 / 12) - 1
    ex = r - rf_m
    dd_dev = np.sqrt(np.mean(np.minimum(ex.to_numpy(), 0) ** 2)) * np.sqrt(12)
    wealth = (1 + r).cumprod()
    return {"Return": ann_ret * 100, "Volatility": sd * np.sqrt(12) * 100,
            "Sharpe": float(ex.mean() / sd * np.sqrt(12)) if sd > 0 else 0.0,
            "Sortino": float(ex.mean() * 12 / dd_dev) if dd_dev > 0 else 0.0,
            "Drawdown": abs(float((wealth / wealth.cummax() - 1).min())) * 100,
            "Momentum": float((1 + r.tail(12)).prod() - 1)}


def _minmax(s):
    lo, hi = s.min(), s.max()
    return pd.Series(1.0, index=s.index) if hi == lo else (s - lo) / (hi - lo)


def score_assets(window, cols, types):
    rows = []
    for a in cols:
        pk = metric_pack(window[a])
        if pk and np.isfinite(list(pk.values())).all():
            rows.append({"Asset": a, "Asset_Type": types.get(a, "Stock"), **pk})
    f = pd.DataFrame(rows)
    f["Quant Score"] = 100 * (0.25 * _minmax(f["Return"]) + 0.20 * _minmax(f["Sharpe"])
                              + 0.15 * _minmax(f["Sortino"]) + 0.15 * (1 - _minmax(f["Volatility"]))
                              + 0.15 * (1 - _minmax(f["Drawdown"])) + 0.10 * _minmax(f["Momentum"]))
    return f.sort_values("Quant Score", ascending=False).reset_index(drop=True)


def pick_assets(ranked):
    picks, funds = [], 0
    for r in ranked.itertuples():
        if r.Asset_Type == "Mutual Fund":
            if funds >= MAX_FUNDS:
                continue
            funds += 1
        picks.append(r.Asset)
        if len(picks) == TOP_N:
            break
    return ranked[ranked["Asset"].isin(picks)].copy()


def inverse_vol_weights(sel):
    inv = 1.0 / sel["Volatility"].clip(lower=0.01)
    return pd.Series((inv / inv.sum()).to_numpy(), index=sel["Asset"].to_numpy())


def walk_forward(panel, cols, types):
    n_test = min(TEST_MONTHS, len(panel) - LOOKBACK_MONTHS)
    prev, pv, bv, rows = pd.Series(dtype=float), 1.0, 1.0, []
    for pos in range(len(panel) - n_test, len(panel)):
        ranked = score_assets(panel.iloc[pos - LOOKBACK_MONTHS:pos], cols, types)
        w = inverse_vol_weights(pick_assets(ranked))
        names = w.index.union(prev.index)
        traded = float((w.reindex(names, fill_value=0) - prev.reindex(names, fill_value=0)).abs().sum())
        nxt = panel.iloc[pos]
        gross = float((w * nxt[w.index]).sum())
        fee, slip = traded * FEE_ONE_WAY, traded * SLIPPAGE_ONE_WAY
        net = gross - fee - slip
        pv *= 1 + net
        bv *= 1 + float(nxt["Benchmark_Return"])
        rows.append({"Month": panel.index[pos], "Portfolio_Return": net, "Gross_Portfolio_Return": gross,
                     "Benchmark_Return": float(nxt["Benchmark_Return"]), "Traded_Notional": traded,
                     "Transaction_Cost": fee, "Slippage_Cost": slip, "Portfolio_Value": pv,
                     "Benchmark_Value": bv})
        prev = w
    return pd.DataFrame(rows)


def perf_summary(r):
    r = pd.Series(r).dropna()
    wealth = (1 + r).cumprod()
    years = len(r) / 12
    sd = r.std(ddof=1)
    rf_m = (1 + RISK_FREE_RATE) ** (1 / 12) - 1
    return {"Months": len(r), "Total_Return_Percent": (wealth.iloc[-1] - 1) * 100,
            "CAGR_Percent": (wealth.iloc[-1] ** (1 / years) - 1) * 100 if years > 0 else np.nan,
            "Annualized_Volatility_Percent": sd * np.sqrt(12) * 100,
            "Sharpe": (r.mean() - rf_m) / sd * np.sqrt(12) if sd > 0 else np.nan,
            "Max_Drawdown_Percent": (wealth / wealth.cummax() - 1).min() * 100}


def run_investment(md, surplus):
    panel, cols, prices = build_panel(md)
    window = panel.iloc[-LOOKBACK_MONTHS:]           # latest 12 completed months
    assets = score_assets(window, cols, md.types)
    selected = pick_assets(assets)
    selected["Weight"] = inverse_vol_weights(selected).reindex(selected["Asset"]).to_numpy()
    selected["Investment"] = selected["Weight"] * surplus
    w = selected["Weight"].to_numpy()
    cov = window[selected["Asset"].tolist()].cov().to_numpy() * 12
    p_ret = float(w @ selected["Return"].to_numpy())
    p_vol = float(np.sqrt(w @ cov @ w) * 100)          # covariance-aware risk
    bt = walk_forward(panel, cols, md.types)
    oos = pd.DataFrame([{"Series": "FINVORA-X (net of costs)", **perf_summary(bt["Portfolio_Return"])},
                        {"Series": "FINVORA-X (gross)", **perf_summary(bt["Gross_Portfolio_Return"])},
                        {"Series": "NIFTY 50 (price index)", **perf_summary(bt["Benchmark_Return"])}])
    return SimpleNamespace(panel=panel, cols=cols, prices=prices, assets=assets, selected=selected,
                           port_return=p_ret, port_vol=p_vol,
                           port_sharpe=(p_ret - RISK_FREE_RATE * 100) / p_vol if p_vol > 0 else 0.0,
                           bt=bt, oos=oos, md=md,
                           max_dd=float(oos.loc[0, "Max_Drawdown_Percent"]))


# ============================================================================
# 6. FIGURES
# ============================================================================
def plot_amount_distribution(rep, data):
    fig, ax = rep.fig(11, 6)
    bins = np.logspace(2, np.log10(data["amount"].max() * 1.01), 70)
    for label, flag, col in (("Legitimate", 0, C["blue"]), ("Fraudulent", 1, C["red"])):
        v = data.loc[data["fraud"] == flag, "amount"].to_numpy()
        ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), color=col, alpha=.55,
                histtype="stepfilled", edgecolor=col, linewidth=1.2, label=f"{label} (n={len(v):,})")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(inr))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.axvline(25_000, ls="--", lw=1, color=C["grey"])
    ax.text(25_000 * 1.06, ax.get_ylim()[1] * .92, "high-amount rule\n(\u20b925K)", fontsize=8.5, color=C["grey"], va="top")
    ax.set(xlabel="Transaction amount (log scale)", ylabel="Share of class per bin (%)")
    head(ax, "Transaction amounts: legitimate vs fraudulent",
         "Fraud overlaps normal spending - amount alone cannot separate the classes")
    ax.legend()
    rep.save(fig, "amount_distribution")


def plot_scenario_recall(rep, df):
    fig, ax = rep.fig(11.5, 6)
    x, w = np.arange(len(df)), .38
    b1 = ax.bar(x - w / 2, df["Random Forest"], w, color=MODEL_COLORS["Random Forest"], label="Random Forest")
    b2 = ax.bar(x + w / 2, df["Hybrid Engine"], w, color=MODEL_COLORS["Hybrid Engine"], label="Hybrid engine")
    for b in (b1, b2):
        ax.bar_label(b, fmt="%.2f", fontsize=8.5, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s.replace('_', ' ').title()}\n(n={n})" for s, n in zip(df["Scenario"], df["n"])])
    ax.set(ylim=(0, 1.12), ylabel="Recall (fraud caught)")
    ax.grid(axis="x", visible=False)
    head(ax, "Detection recall by fraud scenario (unseen test set)",
         "Shows which attack patterns each detector finds - and which it misses")
    ax.legend(loc="lower right")
    rep.save(fig, "scenario_recall")


def plot_model_comparison(rep, mt):
    fig, ax = rep.fig(13, 6.2)
    metrics, n = ["Precision", "Recall", "F1", "PR_AUC"], len(mt)
    x, w = np.arange(n), .2
    cols = [C["blue"], C["green"], C["red"], C["amber"]]
    for i, m in enumerate(metrics):
        bars = ax.bar(x + (i - 1.5) * w, mt[m], w, color=cols[i], label=m.replace("_", "-"))
        ax.bar_label(bars, fmt="%.2f", fontsize=7.2, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(mt["Model"], rotation=12)
    ax.set(ylim=(0, 1.12), ylabel="Score")
    ax.grid(axis="x", visible=False)
    head(ax, "Fraud-model comparison on the same unseen test set",
         f"{TEST_SIZE:.0%} stratified hold-out; thresholds tuned on a separate validation split")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.0))
    rep.save(fig, "model_comparison")


def plot_roc(rep, y, scores, order):
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw={"width_ratios": [1, 1]})
    for name in order:
        s = scores[name][0]
        fpr, tpr, _ = roc_curve(y, s)
        lw = 2.6 if name == "Hybrid Engine" else 1.6
        ax.plot(fpr, tpr, lw=lw, color=MODEL_COLORS[name], label=f"{name}  (AUC {roc_auc_score(y, s):.3f})")
        zoom.plot(fpr, tpr, lw=lw, color=MODEL_COLORS[name])
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=C["grey"], label="Chance")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right", fontsize=8.8)
    zoom.set(xlim=(0, .10), ylim=(.5, 1.005), xlabel="False positive rate (0-10%)", ylabel="True positive rate")
    head(ax, "ROC curves", "Ranking quality of every detector")
    head(zoom, "Zoom: low false-alarm region", "What matters operationally - few false alerts per genuine catch")
    rep.save(fig, "roc_curves")


def plot_pr(rep, y, scores, order):
    fig, ax = rep.fig(8.8, 7.2)
    for name in order:
        s = scores[name][0]
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, lw=2.6 if name == "Hybrid Engine" else 1.6, color=MODEL_COLORS[name],
                label=f"{name}  (AP {average_precision_score(y, s):.3f})")
    ax.axhline(y.mean(), ls="--", lw=1, color=C["grey"], label=f"No-skill ({y.mean():.1%})")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    head(ax, "Precision-recall curves", "More informative than ROC when fraud is rare")
    ax.legend(loc="lower left", fontsize=8.8)
    rep.save(fig, "precision_recall")


def plot_confusion(rep, y, pred, thr):
    fig, ax = rep.fig(6.8, 6)
    cm = confusion_matrix(y, pred)
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm[i].sum():.1%} of row)", ha="center", va="center",
                    fontsize=11, fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else C["ink"])
    ax.set_xticks([0, 1], ["Predicted legit", "Predicted fraud"])
    ax.set_yticks([0, 1], ["Actual legit", "Actual fraud"])
    for s in ax.spines.values():
        s.set_visible(False)
    head(ax, "Hybrid engine confusion matrix", f"Unseen test set, tuned threshold {thr:.2f}")
    rep.save(fig, "hybrid_confusion_matrix")


def plot_score_distribution(rep, y, h, thr):
    fig, ax = rep.fig(11, 6)
    bins = np.linspace(0, 1, 51)
    ax.hist(h[y == 0], bins=bins, color=C["blue"], alpha=.65, label="Legitimate")
    ax.hist(h[y == 1], bins=bins, color=C["red"], alpha=.65, label="Fraudulent")
    ax.set_yscale("log")
    lo, hi = RISK_BANDS
    for a, b, col, name in ((0, lo, C["green"], "LOW"), (lo, hi, C["amber"], "MEDIUM"), (hi, 1, C["red"], "HIGH")):
        ax.axvspan(a, b, color=col, alpha=.07, lw=0)
        ax.text((a + b) / 2, .97, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, fontweight="bold", color=col)
    ax.axvline(thr, color=C["ink"], ls="--", lw=1.2)
    ax.set(xlim=(0, 1), xlabel="Hybrid fraud-risk score", ylabel="Test transactions (log scale)")
    head(ax, "Hybrid risk-score distribution with risk bands",
         f"Dashed line = decision threshold {thr:.2f} (tuned on validation)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, .9))
    rep.save(fig, "risk_score_distribution")


def plot_gains(rep, y, scores):
    fig, ax = rep.fig(9.5, 6.8)
    n = len(y)
    x = np.arange(1, n + 1) / n
    for name in ("Hybrid Engine", "Random Forest", "XGBoost", "Isolation Forest"):
        if name not in scores:
            continue
        order = np.argsort(-scores[name][0], kind="mergesort")
        g = np.cumsum(y[order]) / y.sum()
        ax.plot(x, g, lw=2.6 if name == "Hybrid Engine" else 1.6, color=MODEL_COLORS[name], label=name)
        if name == "Hybrid Engine":
            k = int(.10 * n)
            ax.scatter([.10], [g[k]], color=C["red"], zorder=5)
            ax.annotate(f"top 10% reviewed \u2192 {g[k]:.0%} of fraud caught", (.10, g[k]),
                        xytext=(.17, g[k] - .13), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=C["grey"]))
    ax.plot([0, 1], [0, 1], ls="--", color=C["grey"], lw=1, label="Random review")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(xlim=(0, .5), ylim=(0, 1.02), xlabel="Share of transactions manually reviewed (highest risk first)",
           ylabel="Share of all fraud captured")
    head(ax, "Cumulative gains - analyst workload vs fraud captured",
         "The business view: how much fraud is caught for a given review budget")
    ax.legend(loc="lower right")
    rep.save(fig, "cumulative_gains")


def plot_feature_importance(rep, imp):
    fig, ax = rep.fig(10, 6.5)
    imp = imp.sort_values()
    bars = ax.barh(imp.index, imp.values, color=plt.cm.Blues(np.linspace(.35, .92, len(imp))))
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in imp.values], fontsize=8.5, padding=3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean decrease in impurity")
    head(ax, "Random Forest feature importance", "Which signals drive the main fraud classifier")
    rep.save(fig, "rf_feature_importance")


def plot_shap(rep, xgb, X_test, seed):
    try:
        import shap
        sample = X_test.sample(n=min(600, len(X_test)), random_state=seed)
        sv = shap.TreeExplainer(xgb).shap_values(sample)
        sv = sv[-1] if isinstance(sv, list) else np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, -1]
        plt.figure(figsize=(11, 7))
        shap.summary_plot(sv, sample, show=False, max_display=13)
        plt.title("SHAP explainability - XGBoost fraud model", loc="left", fontsize=14, fontweight="bold")
        fig = plt.gcf()
        pd.DataFrame({"Feature": sample.columns, "Mean_Abs_SHAP": np.abs(sv).mean(0)}) \
            .sort_values("Mean_Abs_SHAP", ascending=False).to_csv(
            os.path.join(os.path.dirname(rep.dir), "tables", "shap_importance.csv"), index=False)
        rep.save(fig, "shap_summary", tight=False)
    except ImportError:
        say("  (shap not installed - SHAP figure skipped. pip install shap)")
    except Exception as exc:
        say(f"  (SHAP figure skipped: {exc})")
        plt.close("all") if not rep.show else None


def plot_autoencoder(rep, y, err, thr):
    fig, ax = rep.fig(10.5, 5.8)
    bins = np.logspace(np.log10(max(err.min(), 1e-4)), np.log10(err.max()), 60)
    for flag, col, lab in ((0, C["blue"], "Legitimate"), (1, C["red"], "Fraudulent")):
        v = err[y == flag]
        ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), color=col, alpha=.6, label=lab)
    ax.axvline(thr, color=C["ink"], ls="--", lw=1.3)
    ax.text(thr * 1.08, ax.get_ylim()[1] * .92, "alert threshold\n(95th pct of legit training error)",
            fontsize=8.5, va="top")
    ax.set_xscale("log")
    ax.set(xlabel="Reconstruction error (log scale)", ylabel="Share of class per bin (%)")
    head(ax, "Autoencoder anomaly detector", "Trained on legitimate transactions only; fraud reconstructs poorly")
    ax.legend(loc="upper left")
    rep.save(fig, "autoencoder_error")


def plot_waterfall(rep, b):
    fig, ax = rep.fig(10.5, 6)
    labels = ["Monthly\nincome", "Essential\nexpenses", "Discretionary\nexpenses", "Emergency\nreserve",
              "Investable\nsurplus" if b.remainder >= 0 else "Shortfall"]
    bottoms = [0, b.income - b.essential, b.income - b.essential - b.discretionary, b.remainder, 0]
    heights = [b.income, b.essential, b.discretionary, b.reserve, b.remainder]
    cols = [C["green"], C["red"], C["amber"], C["purple"], C["blue"] if b.remainder >= 0 else C["red"]]
    ax.bar(labels, heights, bottom=bottoms, color=cols, width=.58)
    for i, (bt, h) in enumerate(zip(bottoms, heights)):
        ax.text(i, bt + max(h, 0) + b.income * .015, f"\u20b9{h:,.0f}", ha="center", fontsize=10, fontweight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(inr))
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=C["ink"], lw=.8)
    head(ax, "Monthly cash-flow waterfall (scenario)",
         f"Savings rate {b.savings_rate:.1f}%  |  expense ratio {b.expense_ratio:.1f}%  |  editable via FINVORA_* environment variables")
    rep.save(fig, "cashflow_waterfall")


def plot_categories(rep, b):
    fig, ax = rep.fig(10.5, 6)
    cat = b.categories.sort_values("Scenario_Spending_INR")
    colors = [C["blue"] if g == "Essential" else C["amber"] for g in cat["Group"]]
    bars = ax.barh(cat["Category"], cat["Scenario_Spending_INR"], color=colors)
    ax.bar_label(bars, labels=[f"\u20b9{v:,.0f}  ({s:.0f}%)" for v, s in
                               zip(cat["Scenario_Spending_INR"], cat["Share_of_Expenses_Percent"])],
                 fontsize=9, padding=4)
    ax.xaxis.set_major_formatter(FuncFormatter(inr))
    ax.set_xlim(0, cat["Scenario_Spending_INR"].max() * 1.28)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=C["blue"], label="Essential"), Patch(color=C["amber"], label="Discretionary")],
              loc="lower right")
    head(ax, "Monthly spending by category (scenario)",
         "Category mix comes from the synthetic transactions, scaled to the scenario expense totals")
    rep.save(fig, "category_spending")


def plot_income_allocation(rep, b):
    fig, ax = rep.fig(7.8, 7.2)
    parts = [("Essential", b.essential, C["blue"]), ("Discretionary", b.discretionary, C["amber"]),
             ("Emergency reserve", b.reserve, C["purple"]), ("Investable surplus", b.surplus, C["green"])]
    parts = [p for p in parts if p[1] > 0]
    ax.pie([p[1] for p in parts], colors=[p[2] for p in parts], startangle=90, counterclock=False,
           autopct=lambda v: f"{v:.1f}%", pctdistance=.78, textprops={"fontsize": 10, "color": "white", "fontweight": "bold"},
           wedgeprops=dict(width=.42, edgecolor="white", linewidth=2))
    ax.text(0, .06, f"{b.savings_rate:.1f}%", ha="center", fontsize=26, fontweight="bold", color=C["ink"])
    ax.text(0, -.14, "savings rate", ha="center", fontsize=10.5, color=C["grey"])
    ax.legend(handles=[Patch(color=p[2], label=p[0]) for p in parts], loc="lower center",
              bbox_to_anchor=(.5, -.08), ncol=2)
    head(ax, "Where monthly income goes")
    ax.grid(False)
    rep.save(fig, "income_allocation")


def plot_quant_scores(rep, inv):
    fig, ax = rep.fig(12, 6.2)
    a, sel = inv.assets, set(inv.selected["Asset"])
    cols = [C["blue"] if t == "Stock" else C["amber"] for t in a["Asset_Type"]]
    bars = ax.bar(a["Asset"], a["Quant Score"], color=cols)
    for bar, name in zip(bars, a["Asset"]):
        if name not in sel:
            bar.set_alpha(.35)
    ax.bar_label(bars, fmt="%.0f", fontsize=9, padding=2)
    ax.set_xticks(range(len(a)))
    ax.set_xticklabels(a["Asset"], rotation=35, ha="right")
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="Quant score (0-100)", ylim=(0, 112))
    ax.legend(handles=[Patch(color=C["blue"], label="Stock"), Patch(color=C["amber"], label="Index fund"),
                       Patch(color=C["grey"], alpha=.35, label="Not selected (faded)")], ncol=3, loc="upper right")
    head(ax, "Quantitative asset ranking", "Trailing 12 completed months; composite of return, Sharpe, Sortino, volatility, drawdown, momentum")
    rep.save(fig, "quant_scores")


def plot_risk_return(rep, inv):
    fig, ax = rep.fig(11, 6.6)
    a = inv.assets
    for typ, col in (("Stock", C["blue"]), ("Mutual Fund", C["amber"])):
        s = a[a["Asset_Type"] == typ]
        ax.scatter(s["Volatility"], s["Return"], s=70 + 3 * s["Quant Score"], color=col, alpha=.85,
                   edgecolor="white", linewidth=1.2, label="Stock" if typ == "Stock" else "Index fund", zorder=3)
    s = inv.selected
    ax.scatter(s["Volatility"], s["Return"], s=70 + 3 * s["Quant Score"] + 90, facecolors="none",
               edgecolors=C["ink"], linewidths=1.6, label="In portfolio", zorder=4)
    for r in a.itertuples():
        ax.annotate(r.Asset, (r.Volatility, r.Return), xytext=(7, 6), textcoords="offset points", fontsize=8.3)
    ax.axhline(RISK_FREE_RATE * 100, ls="--", lw=1, color=C["grey"])
    ax.text(ax.get_xlim()[1], RISK_FREE_RATE * 100, " risk-free assumption", va="bottom", ha="right", fontsize=8.5, color=C["grey"])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set(xlabel="Annualised volatility", ylabel="Annualised return (trailing 12 months)")
    head(ax, "Risk-return landscape", "Bubble size = quant score; ringed = selected for the portfolio")
    ax.legend(loc="upper left")
    rep.save(fig, "risk_return_landscape")


def plot_weights(rep, inv):
    fig, ax = rep.fig(10.5, 5.8)
    s = inv.selected.sort_values("Weight")
    cols = [C["blue"] if t == "Stock" else C["amber"] for t in s["Asset_Type"]]
    bars = ax.barh(s["Asset"], s["Weight"] * 100, color=cols)
    ax.bar_label(bars, labels=[f"{w:.1%}   \u20b9{i:,.0f}" for w, i in zip(s["Weight"], s["Investment"])],
                 fontsize=9.5, padding=4)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlim(0, s["Weight"].max() * 100 * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Portfolio weight")
    head(ax, "Risk-aware portfolio allocation",
         f"Inverse-volatility weights | expected return {inv.port_return:.1f}% | covariance-aware risk {inv.port_vol:.1f}%")
    rep.save(fig, "portfolio_weights")


def plot_growth(rep, inv):
    fig, ax = rep.fig(13, 7)
    growth = (1 + inv.panel[inv.cols]).cumprod() * 100
    for i, c in enumerate(growth.columns):
        ax.plot(growth.index, growth[c], lw=1.5, color=plt.cm.tab20(i % 20), label=c)
    bench = (1 + inv.panel["Benchmark_Return"]).cumprod() * 100
    ax.plot(bench.index, bench, color=C["ink"], lw=2.8, ls="--", label="NIFTY 50")
    ax.axhline(100, color=C["grey"], lw=.8)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=[1, 2, 3, 5]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Value of INR 100 invested at start (log scale, before fees/taxes)")
    head(ax, "Historical growth of INR 100", "Month-end total-return series from provider data")
    ax.legend(ncol=3, fontsize=8.5, loc="upper left")
    fig.autofmt_xdate()
    rep.save(fig, "historical_growth")


def plot_return_heatmap(rep, inv):
    r = inv.panel[inv.cols].tail(24).T * 100
    fig, ax = rep.fig(max(12, r.shape[1] * .55), max(5, r.shape[0] * .46))
    lim = max(1.0, float(np.nanpercentile(np.abs(r.to_numpy()), 95)))
    im = ax.imshow(r.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-lim, vmax=lim)
    ax.grid(False)
    ax.set_yticks(range(len(r.index)), r.index, fontsize=9)
    ax.set_xticks(range(len(r.columns)), [pd.Timestamp(d).strftime("%b %y") for d in r.columns], rotation=60, ha="right", fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, label="Monthly return (%)", fraction=.025, pad=.02)
    head(ax, "Monthly returns heatmap - last 24 months", "Green = gain, red = loss")
    rep.save(fig, "monthly_return_heatmap")


def plot_correlation(rep, inv):
    corr = inv.panel[inv.cols].corr()
    n = len(corr)
    fig, ax = rep.fig(max(8.5, n * .78), max(7.2, n * .7))
    masked = np.ma.array(corr.to_numpy(), mask=np.triu(np.ones((n, n), dtype=bool), k=1))
    im = ax.imshow(masked, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.grid(False)
    for i in range(n):
        for j in range(i + 1):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.8,
                    color="white" if abs(corr.iloc[i, j]) > .6 else C["ink"])
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(n), corr.columns, fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, label="Pearson correlation", fraction=.04, pad=.02)
    head(ax, "Return correlations", "Near-identical funds are why the portfolio caps index funds at two")
    rep.save(fig, "correlation_matrix")


def plot_rolling_vol(rep, inv):
    fig, ax = rep.fig(13, 6.6)
    rv = inv.panel[inv.cols].rolling(12).std() * np.sqrt(12) * 100
    for i, c in enumerate(rv.columns):
        ax.plot(rv.index, rv[c], lw=1.5, color=plt.cm.tab20(i % 20), label=c)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Annualised volatility")
    head(ax, "Rolling 12-month volatility", "Regime changes (e.g. 2020) are visible across every asset")
    ax.legend(ncol=3, fontsize=8.5, loc="upper right")
    fig.autofmt_xdate()
    rep.save(fig, "rolling_volatility")


def plot_backtest(rep, inv):
    bt, oos = inv.bt, inv.oos
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12.5, 8.4), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    gross = (1 + bt["Gross_Portfolio_Return"]).cumprod()
    a1.plot(bt["Month"], gross, color=C["blue"], ls="--", lw=1.3, alpha=.7, label="FINVORA-X gross")
    a1.plot(bt["Month"], bt["Portfolio_Value"], color=C["blue"], lw=2.6, label="FINVORA-X net of fees + slippage")
    a1.plot(bt["Month"], bt["Benchmark_Value"], color=C["amber"], lw=2.4, label="NIFTY 50 (price index)")
    a1.axhline(1, color=C["grey"], lw=.8)
    a1.fill_between(bt["Month"], bt["Benchmark_Value"], bt["Portfolio_Value"],
                    where=bt["Portfolio_Value"] >= bt["Benchmark_Value"], color=C["green"], alpha=.13, interpolate=True)
    a1.fill_between(bt["Month"], bt["Benchmark_Value"], bt["Portfolio_Value"],
                    where=bt["Portfolio_Value"] < bt["Benchmark_Value"], color=C["red"], alpha=.13, interpolate=True)
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}x"))
    a1.set_ylabel("Growth of INR 1")
    n, b = oos.iloc[0], oos.iloc[2]
    txt = (f"{'':<16}{'FINVORA-X':>10}{'NIFTY 50':>10}\n{'Total return':<16}{n.Total_Return_Percent:>9.1f}%{b.Total_Return_Percent:>9.1f}%\n"
           f"{'CAGR':<16}{n.CAGR_Percent:>9.1f}%{b.CAGR_Percent:>9.1f}%\n{'Volatility':<16}{n.Annualized_Volatility_Percent:>9.1f}%{b.Annualized_Volatility_Percent:>9.1f}%\n"
           f"{'Sharpe':<16}{n.Sharpe:>10.2f}{b.Sharpe:>10.2f}\n{'Max drawdown':<16}{n.Max_Drawdown_Percent:>9.1f}%{b.Max_Drawdown_Percent:>9.1f}%")
    a1.text(.012, .97, txt, transform=a1.transAxes, va="top", family="monospace", fontsize=9,
            bbox=dict(boxstyle="round,pad=.5", fc="white", ec=C["line"]))
    a1.legend(loc="lower right")
    head(a1, f"Walk-forward out-of-sample backtest ({len(bt)} months)",
         f"Monthly re-ranking on trailing {LOOKBACK_MONTHS}m | costs {FEE_ONE_WAY * 1e4:.0f} bps fees + {SLIPPAGE_ONE_WAY * 1e4:.0f} bps slippage on traded notional")
    for series, col, lab in ((bt["Portfolio_Value"], C["blue"], "FINVORA-X"), (bt["Benchmark_Value"], C["amber"], "NIFTY 50")):
        dd = series / series.cummax() - 1
        a2.fill_between(bt["Month"], dd, 0, color=col, alpha=.35, label=lab)
        a2.plot(bt["Month"], dd, color=col, lw=1.2)
    a2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    a2.set_ylabel("Drawdown")
    a2.legend(loc="lower left", ncol=2)
    fig.autofmt_xdate()
    rep.save(fig, "backtest_vs_nifty")


def plot_dashboard(rep, res):
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 4, height_ratios=[.7, .7, 2.6], hspace=.32, wspace=.28,
                          left=.04, right=.98, top=.85, bottom=.08)
    fig.text(.04, .94, "FINVORA-X  |  Financial Intelligence Dashboard", fontsize=21, fontweight="bold", color=C["ink"])
    fig.text(.04, .90, "Spending behaviour  \u2022  Fraud intelligence  \u2022  Quantitative investment analysis",
             fontsize=11.5, color=C["grey"])
    h = res.metrics.set_index("Model").loc["Hybrid Engine"]
    inv, b = res.inv, res.behaviour
    kpis = [("Transactions", f"{res.n:,}", f"seed {res.seed}"),
            ("Fraud rate", f"{res.fraud_rate:.1%}", "synthetic ground truth"),
            ("Hybrid F1 (test)", f"{h.F1:.3f}", f"P {h.Precision:.2f} | R {h.Recall:.2f}"),
            ("Hybrid ROC-AUC", f"{h.ROC_AUC:.3f}", f"PR-AUC {h.PR_AUC:.3f}"),
            ("Savings rate", f"{b.savings_rate:.1f}%", "scenario inputs"),
            ("Investable surplus", f"\u20b9{b.surplus:,.0f}", "per month"),
            ("Portfolio Sharpe", f"{inv.port_sharpe:.2f}" if inv else "n/a", "trailing 12m" if inv else "market data skipped"),
            ("Backtest net return", f"{inv.oos.loc[0, 'Total_Return_Percent']:.1f}%" if inv else "n/a",
             f"NIFTY {inv.oos.loc[2, 'Total_Return_Percent']:.1f}%" if inv else "")]
    for i, (lab, val, sub) in enumerate(kpis):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.1", transform=ax.transAxes,
                                    fc="#F4F6F9", ec=C["line"], lw=1))
        ax.text(.06, .72, lab, transform=ax.transAxes, fontsize=10.5, color=C["grey"])
        ax.text(.06, .30, val, transform=ax.transAxes, fontsize=21, fontweight="bold", color=C["ink"])
        ax.text(.06, .08, sub, transform=ax.transAxes, fontsize=8.5, color=C["grey"])
    y = res.y_test
    ax = fig.add_subplot(gs[2, 0])
    for name in ("Logistic Regression", "Random Forest", "Hybrid Engine"):
        fpr, tpr, _ = roc_curve(y, res.scores[name][0])
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], lw=2.3 if name == "Hybrid Engine" else 1.4, label=name)
    ax.plot([0, 1], [0, 1], ls="--", color=C["grey"], lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title("Fraud ROC", loc="left", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    if inv:
        ax = fig.add_subplot(gs[2, 1:3])
        ax.plot(inv.bt["Month"], inv.bt["Portfolio_Value"], color=C["blue"], lw=2.4, label="FINVORA-X (net)")
        ax.plot(inv.bt["Month"], inv.bt["Benchmark_Value"], color=C["amber"], lw=2.2, label="NIFTY 50")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}x"))
        ax.set_title("Out-of-sample backtest", loc="left", fontsize=11.5, fontweight="bold")
        ax.legend(fontsize=8.5, loc="upper left")
        ax.tick_params(axis="x", rotation=25)
        ax = fig.add_subplot(gs[2, 3])
        s = inv.selected.sort_values("Weight")
        ax.barh(s["Asset"], s["Weight"] * 100, color=C["teal"])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_title("Portfolio weights", loc="left", fontsize=11.5, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", visible=False)
    else:
        ax = fig.add_subplot(gs[2, 1:3])
        order = np.argsort(-res.scores["Hybrid Engine"][0])
        g = np.cumsum(y[order]) / y.sum()
        ax.plot(np.arange(1, len(y) + 1) / len(y), g, color=C["red"], lw=2.4)
        ax.plot([0, 1], [0, 1], ls="--", color=C["grey"])
        ax.set_xlim(0, .5)
        ax.set_title("Cumulative gains (hybrid)", loc="left", fontsize=11.5, fontweight="bold")
    rep.save(fig, "executive_dashboard", tight=False)


# ============================================================================
# MAIN
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="FINVORA-X v2")
    p.add_argument("--n", type=int, default=N_TRANSACTIONS, help="synthetic transactions (default 50,000)")
    p.add_argument("--fraud-rate", type=float, default=FRAUD_RATE)
    p.add_argument("--seed", type=int, default=None, help="omit for brand-new data every run")
    p.add_argument("--output", default="results")
    p.add_argument("--no-show", action="store_true", help="save figures but do not open windows")
    p.add_argument("--skip-market", action="store_true", help="skip downloads (offline / fraud only)")
    p.add_argument("--refresh-market", action="store_true", help="ignore today's cached market files")
    p.add_argument("--plain", action="store_true", help="ASCII-only, no colours (old consoles / logs)")
    args, _ = p.parse_known_args()
    return args


def main():
    t0 = time.time()
    args = parse_args()
    set_terminal(plain=args.plain)
    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
    rng = np.random.default_rng(seed)
    run_dir = os.path.join(args.output, f"run_{datetime.now():%Y%m%d_%H%M%S}")
    tables = os.path.join(run_dir, "tables")
    os.makedirs(tables, exist_ok=True)
    apply_style()
    rep = Reporter(run_dir, show=not args.no_show, seed=seed)
    TOTAL = 7
    env = lambda k, d: float(os.getenv(k, d))
    banner(seed, run_dir, args.n)

    # ------------------------------------------------------------------ 1 data
    section(1, TOTAL, "Synthetic transaction data",
            "A brand-new dataset is generated on every run. Fraud labels are the known ground truth.")
    with timed("Generating transactions and engineering 13 features"):
        data = engineer_features(generate_transactions(args.n, args.fraud_rate, rng))
        data.to_csv(os.path.join(run_dir, "synthetic_transactions.csv"), index=False)
    n_fraud = int(data["fraud"].sum())
    kv("Transactions", f"{len(data):,}")
    kv("Fraudulent", f"{n_fraud:,}  ({data['fraud'].mean():.2%})")
    kv("Average amount", f"legitimate {money(data.loc[data.fraud == 0, 'amount'].mean())}   |   "
                         f"fraud {money(data.loc[data.fraud == 1, 'amount'].mean())}")
    counts = data.loc[data.fraud == 1, "fraud_scenario"].value_counts()
    say()
    table(["Fraud scenario", "Count", "Share of fraud"],
          [[s.replace("_", " ").title(), f"{counts.get(s, 0):,}",
            bar(counts.get(s, 0) / counts.sum(), .3, 18, "blue") + f" {counts.get(s, 0) / counts.sum():.0%}"]
           for s in SCENARIOS], align=["l", "r", "l"])
    X, y = data[FEATURES], data["fraud"]
    X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(X_trv, y_trv, test_size=VAL_SIZE, random_state=seed, stratify=y_trv)
    yt, yv = y_te.to_numpy(), y_val.to_numpy()
    say()
    kv("Data split", f"train {len(X_tr):,}  |  validation {len(X_val):,}  |  test {len(X_te):,}")
    note("Models learn on train, thresholds are tuned on validation, results are reported on test only.")

    # ----------------------------------------------------------- 2 fraud models
    section(2, TOTAL, "Fraud detection: individual detectors + learned hybrid engine",
            "Seven detectors are blended by a learned stacking model (the hybrid engine); the original fixed-weight blend is kept for comparison.")
    with timed("Training all detectors"):
        m = train_models(X_tr, y_tr, seed, args.fraud_rate)
    if m.xgb is None:
        say(f"  {paint(SYM['warn'], 'yellow')} XGBoost not installed - skipped (pip install xgboost)")
    comp_val, iso_val = score_models(m, X_val)
    comp_te, iso_te = score_models(m, X_te)
    scores, thr = decide(m, comp_val, iso_val, yv, comp_te, iso_te)
    metrics = metrics_table(yt, scores, thr)
    metrics.to_csv(os.path.join(tables, "fraud_model_comparison.csv"), index=False)
    best_f1 = metrics["F1"].max()
    rows = []
    for r in metrics.itertuples():
        t = f"{r.Threshold:.2f}" if isinstance(r.Threshold, float) else str(r.Threshold)
        rows.append([paint(r.Model, "bold", "green") if r.F1 == best_f1 else r.Model, t,
                     f"{r.Precision:.3f}", f"{r.Recall:.3f}",
                     bar(r.F1, 1, 12, grade(r.F1)) + " " + paint(f"{r.F1:.3f}", grade(r.F1)),
                     f"{r.ROC_AUC:.3f}", f"{r.PR_AUC:.3f}"])
    say()
    table(["Detector", "Threshold", "Precision", "Recall", "F1 score", "ROC-AUC", "PR-AUC"], rows,
          align=["l", "r", "r", "r", "l", "r", "r"], title="Results on the unseen test set (higher is better, best F1 in green)")
    note("Precision = of the alerts raised, how many were real fraud.   Recall = of all real fraud, how much was caught.")
    note("F1 = balance of both.   AUC = how well the score ranks fraud above legitimate (1.0 perfect, 0.5 = coin flip).")

    coefs = m.stack.named_steps["model"].coef_[0]
    pd.DataFrame({"Input": m.stack_names, "Learned_weight": coefs}).to_csv(
        os.path.join(tables, "hybrid_learned_weights.csv"), index=False)
    say()
    table(["Hybrid engine input", "Learned weight"],
          [[n_, bar(abs(c_), np.abs(coefs).max(), 18, "green" if c_ > 0 else "red") + f" {c_:+.2f}"]
           for n_, c_ in sorted(zip(m.stack_names, coefs), key=lambda t: -abs(t[1]))], align=["l", "l"],
          title="How the hybrid engine blends the detectors (learned on validation data)")

    h, hy_pred = scores["Hybrid Engine"]
    hy = metrics.set_index("Model").loc["Hybrid Engine"]
    with timed("Bootstrapping 95% confidence intervals (300 resamples)"):
        f1_ci, auc_ci = bootstrap_ci(yt, h, hy_pred, BOOTSTRAPS, rng)
    say()
    kv("Hybrid F1  (95% CI)", f"{hy.F1:.3f}   [{f1_ci[0]:.3f} - {f1_ci[1]:.3f}]")
    kv("Hybrid ROC-AUC (95% CI)", f"{hy.ROC_AUC:.3f}   [{auc_ci[0]:.3f} - {auc_ci[1]:.3f}]")
    top10 = np.cumsum(yt[np.argsort(-h, kind="mergesort")])[int(.10 * len(yt)) - 1] / yt.sum()
    kv("Review only the top 10% risky", f"catches {top10:.0%} of all fraud")

    importance = pd.Series(m.rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    importance.to_csv(os.path.join(tables, "rf_feature_importance.csv"), header=["importance"])
    say()
    table(["Top signals (Random Forest)", "Importance"],
          [[f, bar(v, importance.iloc[0], 20, "blue") + f" {v:.3f}"] for f, v in importance.head(5).items()],
          align=["l", "l"])

    scen = data.loc[X_te.index, "fraud_scenario"].to_numpy()
    scen_df = pd.DataFrame([{"Scenario": s, "n": int((scen == s).sum()),
                             "Random Forest": float(scores["Random Forest"][1][scen == s].mean()),
                             "Hybrid Engine": float(hy_pred[scen == s].mean())} for s in SCENARIOS])
    scen_df.to_csv(os.path.join(tables, "recall_by_scenario.csv"), index=False)
    say()
    table(["Fraud scenario", "Test cases", "Random Forest recall", "Hybrid recall"],
          [[r.Scenario.replace("_", " ").title(), r.n,
            bar(r._3, 1, 12, grade(r._3)) + f" {r._3:.0%}", bar(r._4, 1, 12, grade(r._4)) + f" {r._4:.0%}"]
           for r in scen_df.itertuples()], align=["l", "r", "l", "l"],
          title="Which attack patterns are caught?")
    weak = scen_df.loc[scen_df["Hybrid Engine"].idxmin()]
    note(f"Hardest to catch: {weak.Scenario.replace('_', ' ')} ({weak['Hybrid Engine']:.0%} recall).")

    risk = X_te.copy()
    risk.insert(0, "transaction_id", data.loc[X_te.index, "transaction_id"].to_numpy())
    risk["actual_fraud"], risk["fraud_scenario"] = yt, scen
    risk["rule_score"], risk["rf_probability"] = comp_te["Rule-based"], comp_te["Random Forest"]
    risk["anomaly_flag"], risk["hybrid_score"] = iso_te, h
    risk["risk_level"] = pd.cut(h, [-np.inf, RISK_BANDS[0], RISK_BANDS[1], np.inf], labels=["LOW", "MEDIUM", "HIGH"])
    reasons = pd.Series("", index=risk.index)
    for col, text in REASON_TEXT.items():
        reasons += np.where(risk[col] == 1, text + "; ", "")
    risk["reasons"] = reasons
    risk.sort_values("hybrid_score", ascending=False).head(100).to_csv(
        os.path.join(tables, "top_100_fraud_risk_transactions.csv"), index=False)
    rows = []
    for lvl, colr in (("LOW", "green"), ("MEDIUM", "yellow"), ("HIGH", "red")):
        mask = (risk["risk_level"] == lvl).to_numpy()
        nl, fl = int(mask.sum()), int(yt[mask].sum())
        rows.append([paint(lvl, "bold", colr), f"{nl:,}", f"{fl:,}", f"{fl / nl:.1%}" if nl else "-"])
    say()
    table(["Risk band", "Transactions", "Actual fraud", "Fraud rate in band"], rows,
          title="Risk bands: the fraud rate should rise sharply from LOW to HIGH")

    # --------------------------------------------------------- 3 business impact
    section(3, TOTAL, "What detection is worth in money",
            "Assumption: a missed fraud loses its full amount; every alert costs a manual review.")
    review_cost = env("FINVORA_REVIEW_COST", 250)
    amount = data.loc[X_te.index, "amount"].to_numpy()
    bi = business_impact(amount, yt, scores, review_cost)
    bi.to_csv(os.path.join(tables, "business_impact.csv"), index=False)
    best_saving = bi["Saving"].max()
    rows = [[paint(r.Strategy, "bold", "green") if r.Saving == best_saving else r.Strategy, f"{r.Alerts:,}",
             f"{r.Fraud_Loss:,.0f}", f"{r.Review_Cost:,.0f}", f"{r.Total_Cost:,.0f}", signed(r.Saving, "{:+,.0f}")]
            for r in bi.itertuples()]
    say()
    table(["Strategy", "Alerts", "Fraud missed (INR)", "Review cost (INR)", "Total cost (INR)", "Saved vs none"],
          rows, title=f"Test-set economics  (review cost INR {review_cost:,.0f} per alert; change with FINVORA_REVIEW_COST)")
    note("The ranking depends on the review-cost assumption: if reviews were almost free, reviewing everything would win.")
    hrow = bi[bi["Strategy"] == "Hybrid Engine"].iloc[0]
    kv("Hybrid engine saves", f"{money(hrow.Saving)} on {len(yt):,} test transactions "
                              f"({hrow.Saving / bi.iloc[0].Fraud_Loss:.0%} of all fraud losses)")

    # ------------------------------------------------------------ 4 behaviour
    section(4, TOTAL, "Spending behaviour and investable surplus",
            "Scenario inputs (edit via FINVORA_* environment variables); category mix comes from the transactions.")
    beh = analyse_behaviour(data, env("FINVORA_MONTHLY_INCOME", 80000), env("FINVORA_ESSENTIAL_EXPENSES", 35000),
                            env("FINVORA_DISCRETIONARY_EXPENSES", 15000), env("FINVORA_EMERGENCY_RESERVE", 10000))
    beh.categories.to_csv(os.path.join(tables, "category_spending.csv"), index=False)
    inc = beh.income or 1.0
    items = [("Monthly income", beh.income, "green"), ("Essential expenses", beh.essential, "blue"),
             ("Discretionary expenses", beh.discretionary, "yellow"), ("Emergency reserve", beh.reserve, "magenta"),
             ("Investable surplus" if beh.remainder >= 0 else "SHORTFALL", beh.remainder,
              "cyan" if beh.remainder >= 0 else "red")]
    say()
    table(["Monthly budget", "INR", "% of income", ""],
          [[a, f"{v:,.0f}", f"{v / inc:.0%}", bar(max(v, 0), inc, 24, c)] for a, v, c in items],
          align=["l", "r", "r", "l"])
    kv("Savings rate", f"{beh.savings_rate:.1f}%")
    kv("Expense ratio", f"{beh.expense_ratio:.1f}%")
    say()
    cat = beh.categories
    table(["Category", "Type", "INR / month", "Share of expenses"],
          [[r.Category, r.Group, f"{r.Scenario_Spending_INR:,.0f}",
            bar(r.Share_of_Expenses_Percent, cat["Share_of_Expenses_Percent"].max(), 18,
                "blue" if r.Group == "Essential" else "yellow") + f" {r.Share_of_Expenses_Percent:.0f}%"]
           for r in cat.itertuples()], align=["l", "l", "r", "l"])

    # --------------------------------------------------- 5 market + portfolio
    section(5, TOTAL, "Real market data, portfolio and walk-forward backtest",
            "Historical daily closes (Yahoo Finance) and fund NAVs (MFAPI). Not live ticks; not an official NSE feed.")
    inv, snap, ages, amfi_txt = None, None, [], "n/a"
    if args.skip_market:
        say(f"  {paint(SYM['warn'], 'yellow')} --skip-market: investment module skipped")
    else:
        with timed("Downloading equity + mutual-fund history (cached for the rest of today)"):
            md = download_market(os.path.join("data", "market_data"), refresh=args.refresh_market)
        rows = []
        for src in md.sources:
            a = src["Asset"]
            s = md.benchmark if a == "NIFTY50_BENCHMARK" else md.series.get(a)
            if s is None:
                continue
            s = s.dropna()
            age = int((pd.Timestamp(date.today()) - s.index.max().normalize()).days)
            ages.append(age)
            rows.append([a, src["Type"], src["Provider"].split(" (")[0], s.index.max().date().isoformat(),
                         paint(f"{age}d", "green" if age <= 5 else "yellow"), f"{len(s):,}"])
        say()
        table(["Asset", "Type", "Provider", "Latest data", "Age", "Rows"], rows, align=["l", "l", "l", "r", "r", "r"],
              title="Data downloaded")
        for msg in md.failed:
            say(f"  {paint(SYM['warn'], 'yellow')} skipped: {msg}")
        if md.amfi:
            vc = pd.Series([r.get("AMFI_Status", "?") for r in md.amfi]).value_counts()
            amfi_txt = ", ".join(f"{k} x{v}" for k, v in vc.items())
            kv("AMFI latest-NAV cross-check", amfi_txt)
        with timed("Scoring assets, building portfolio, running walk-forward backtest"):
            inv = run_investment(md, beh.surplus)
        inv.assets.to_csv(os.path.join(tables, "asset_quantitative_scores.csv"), index=False)
        inv.selected.to_csv(os.path.join(tables, "portfolio_allocation.csv"), index=False)
        inv.bt.to_csv(os.path.join(tables, "backtest_results.csv"), index=False)
        inv.oos.to_csv(os.path.join(tables, "out_of_sample_summary.csv"), index=False)
        inv.panel.to_csv(os.path.join(tables, "monthly_return_panel.csv"), index_label="Month")
        picked = set(inv.selected["Asset"])
        say()
        table(["Asset", "Type", "Return", "Volatility", "Sharpe", "Sortino", "Max DD", "Quant score", "Pick"],
              [[r.Asset, r.Asset_Type, f"{r.Return:.1f}%", f"{r.Volatility:.1f}%", f"{r.Sharpe:.2f}",
                f"{r.Sortino:.2f}", f"{r.Drawdown:.1f}%",
                bar(r._9, 100, 12, "blue") + f" {r._9:.0f}",
                paint(SYM["ok"], "green") if r.Asset in picked else paint("-", "gray")]
               for r in inv.assets.itertuples()],
              align=["l", "l", "r", "r", "r", "r", "r", "l", "c"],
              title=f"Asset ranking (trailing {LOOKBACK_MONTHS} completed months)")
        sel = inv.selected
        say()
        table(["Portfolio asset", "Weight", "INR / month"],
              [[r.Asset, bar(r.Weight, sel["Weight"].max(), 18, "cyan") + f" {r.Weight:.1%}",
                f"{r.Investment:,.0f}"] for r in sel.sort_values("Weight", ascending=False).itertuples()], align=["l", "l", "r"],
              title=f"Inverse-volatility allocation of the INR {beh.surplus:,.0f} monthly surplus")
        eff_n = 1 / float(np.sum(sel["Weight"] ** 2))
        kv("Trailing return / risk / Sharpe", f"{inv.port_return:.1f}%  /  {inv.port_vol:.1f}%  /  {inv.port_sharpe:.2f}")
        kv("Effective number of assets", f"{eff_n:.1f} of {len(sel)}  (higher = better diversified)")
        say()
        table(["Backtest series", "Months", "Total return", "CAGR", "Volatility", "Sharpe", "Max drawdown"],
              [[r.Series, r.Months, f"{r.Total_Return_Percent:+.1f}%", f"{r.CAGR_Percent:+.1f}%",
                f"{r.Annualized_Volatility_Percent:.1f}%", f"{r.Sharpe:.2f}", f"{r.Max_Drawdown_Percent:.1f}%"]
               for r in inv.oos.itertuples()],
              title=f"Out-of-sample walk-forward backtest ({LOOKBACK_MONTHS}m lookback, monthly rebalance)")
        diff = inv.oos.loc[0, "Total_Return_Percent"] - inv.oos.loc[2, "Total_Return_Percent"]
        verdict = paint(f"{abs(diff):.1f} points {'AHEAD of' if diff >= 0 else 'BEHIND'} NIFTY 50", "green" if diff >= 0 else "red", "bold")
        kv("Verdict (net of costs)", verdict)
        note("NIFTY 50 is a price index (no dividends) while stock series are dividend-adjusted, a mild advantage for the portfolio.")
        snap = latest_snapshot(md, inv.selected["Asset"])
        snap.to_csv(os.path.join(tables, "latest_market_snapshot.csv"), index=False)
        say()
        table(["Selected asset", "Latest data", "Close / NAV", "1 month", "3 months", "12 months"],
              [[r.Asset, r.Last_Date, f"{r.Last_Close_or_NAV:,.2f}", signed(r.Chg_1M), signed(r.Chg_3M), signed(r.Chg_12M)]
               for r in snap.itertuples()], title="Latest available prices (display only, not live quotes)")

    # --------------------------------------------------------------- 6 figures
    section(6, TOTAL, "Rendering publication-quality figures")
    with timed("Drawing charts, saving PNG (200 dpi) + one combined PDF"):
        plot_amount_distribution(rep, data)
        plot_scenario_recall(rep, scen_df)
        plot_model_comparison(rep, metrics)
        plot_roc(rep, yt, scores, list(scores))
        plot_pr(rep, yt, scores, list(scores))
        plot_confusion(rep, yt, hy_pred, thr["Hybrid Engine"])
        plot_score_distribution(rep, yt, h, thr["Hybrid Engine"])
        plot_gains(rep, yt, scores)
        plot_business_impact(rep, bi, review_cost)
        plot_feature_importance(rep, importance)
        if m.xgb is not None:
            plot_shap(rep, m.xgb, X_te, seed)
        plot_autoencoder(rep, yt, comp_te["Autoencoder"], m.ae_thr)
        plot_waterfall(rep, beh)
        plot_categories(rep, beh)
        plot_income_allocation(rep, beh)
        if inv:
            plot_quant_scores(rep, inv)
            plot_risk_return(rep, inv)
            plot_weights(rep, inv)
            plot_growth(rep, inv)
            plot_return_heatmap(rep, inv)
            plot_correlation(rep, inv)
            plot_rolling_vol(rep, inv)
            plot_backtest(rep, inv)
        res = SimpleNamespace(metrics=metrics, inv=inv, behaviour=beh, n=len(data), seed=seed,
                              fraud_rate=float(data.fraud.mean()), scores=scores, y_test=yt)
        plot_dashboard(rep, res)
        rep.close()
    kv("Figures saved", f"{len(rep.files)} PNG + FINVORA_X_all_figures.pdf")

    # ------------------------------------------------------------- 7 summary
    section(7, TOTAL, "Executive summary")
    prec_txt = f"{hy.Precision:.0%}"
    findings = [
        f"The hybrid engine flags {int(hy_pred.sum()):,} of {len(yt):,} test transactions. "
        f"{prec_txt} of those alerts are real fraud and it catches {hy.Recall:.0%} of all fraud.",
        f"Reviewing just the top 10% riskiest transactions already catches {top10:.0%} of fraud.",
        f"Estimated saving vs no detection: {money(hrow.Saving)} on the test set (synthetic amounts).",
        f"Monthly surplus of {money(beh.surplus)} ({beh.savings_rate:.0f}% savings rate) is the amount allocated to the portfolio."]
    if inv:
        findings.append(f"Out-of-sample, the strategy returned {inv.oos.loc[0, 'Total_Return_Percent']:+.1f}% net vs "
                        f"{inv.oos.loc[2, 'Total_Return_Percent']:+.1f}% for NIFTY 50 over {len(inv.bt)} months.")
    say()
    for t in findings:
        say(f"  {paint(SYM['dot'], 'cyan')} {t}")

    checks = [("ok", f"Fresh dataset generated (seed {seed}); reproduce with --seed {seed}"),
              ("ok", "Thresholds tuned on a validation split; all numbers above are on untouched test data")]
    if abs(data["fraud"].mean() - args.fraud_rate) < 0.005:
        checks.append(("ok", f"Fraud rate {data['fraud'].mean():.2%} matches the {args.fraud_rate:.0%} target"))
    other = metrics[~metrics["Model"].str.startswith("Hybrid")].sort_values("F1").iloc[-1]
    if hy.F1 >= other.F1:
        checks.append(("ok", f"Hybrid F1 {hy.F1:.3f} is at least as good as the best single model ({other.Model}, {other.F1:.3f})"))
    else:
        checks.append(("warn", f"Hybrid F1 {hy.F1:.3f} is below {other.Model} ({other.F1:.3f}); the stack adds little on this dataset"))
    fx = metrics.set_index("Model").loc["Hybrid (fixed weights)"]
    checks.append(("ok" if hy.F1 >= fx.F1 else "warn", f"Learned hybrid F1 {hy.F1:.3f} vs original fixed-weight blend {fx.F1:.3f}"))
    checks.append(("ok" if weak["Hybrid Engine"] >= 0.6 else "warn",
                   f"Weakest scenario: {weak.Scenario.replace('_', ' ')} at {weak['Hybrid Engine']:.0%} recall"))
    if inv:
        checks.append(("ok" if max(ages) <= 5 else "warn",
                       f"Market data age: newest {min(ages)}d, oldest {max(ages)}d (daily closes, not live)"))
        if amfi_txt != "n/a":
            checks.append(("ok" if "MISMATCH" not in amfi_txt else "warn", f"AMFI NAV cross-check: {amfi_txt}"))
        checks.append(("ok" if len(inv.bt) >= TEST_MONTHS else "warn",
                       f"Backtest length {len(inv.bt)} months (target {TEST_MONTHS})"))
        drag = inv.oos.loc[1, "Total_Return_Percent"] - inv.oos.loc[0, "Total_Return_Percent"]
        checks.append(("ok", f"Trading costs reduced the backtest return by {drag:.1f} points"))
        checks.append(("ok" if diff >= 0 else "warn",
                       f"Portfolio {'beat' if diff >= 0 else 'did not beat'} NIFTY 50 net of costs ({diff:+.1f} points); "
                       "a short or noisy test window proves little"))
    say()
    say("  " + paint("Health checks", "bold"))
    for kind, text in checks:
        say(f"   {paint(SYM[kind], 'green' if kind == 'ok' else 'yellow')} {text}")

    n_tables = len(os.listdir(tables))
    say()
    say("  " + paint("Where everything is saved", "bold"))
    say(f"   {run_dir}/")
    for name, desc in (("run_log.txt", "this terminal output"), ("FINVORA_X_all_figures.pdf", "all charts in one PDF"),
                       ("figures/", f"{len(rep.files)} PNG charts"), ("tables/", f"{n_tables} CSV result tables"),
                       ("synthetic_transactions.csv", "the dataset of this run"), ("run_metadata.json", "seed, settings, metrics")):
        say(f"   {paint(SYM['dot'], 'gray')} {name.ljust(28)} {paint(desc, 'dim')}")

    meta = {"seed": seed, "n_transactions": int(len(data)), "fraud_rate": float(data.fraud.mean()),
            "run_started": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
            "runtime_seconds": round(time.time() - t0, 1), "python": platform.python_version(),
            "figures": len(rep.files), "split": {"train": len(X_tr), "validation": len(X_val), "test": len(X_te)},
            "hybrid_threshold_tuned_on_validation": float(thr["Hybrid Engine"]),
            "hybrid_test": {k: float(hy[k]) for k in ("Precision", "Recall", "F1", "ROC_AUC", "PR_AUC")},
            "hybrid_f1_ci95": [float(f1_ci[0]), float(f1_ci[1])], "review_cost_inr": review_cost,
            "market_data": None if inv is None else {
                "providers": "Yahoo Finance (equities, ^NSEI) and MFAPI (fund NAV); AMFI latest-NAV cross-check",
                "assets_used": inv.cols, "monthly_observations": int(len(inv.panel)),
                "oos_months": int(len(inv.bt)), "risk_free_rate": RISK_FREE_RATE,
                "fee_bps_per_side": FEE_ONE_WAY * 1e4, "slippage_bps_per_side": SLIPPAGE_ONE_WAY * 1e4,
                "failed_assets": inv.md.failed},
            "disclaimer": "Transactions are synthetic. Market data is third-party historical data; verify before "
                          "publication. Research prototype, not financial advice."}
    with open(os.path.join(run_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    say()
    rule(BX["hh"], "cyan")
    say("  " + paint("FINVORA-X COMPLETE", "bold", "green") + paint(f"   runtime {time.time() - t0:.0f}s", "dim"))
    say(paint("  Transactions are synthetic; market data is third-party history. Research prototype, not financial advice.", "dim"))
    rule(BX["hh"], "cyan")
    with open(os.path.join(run_dir, "run_log.txt"), "w", encoding="utf-8") as f:
        f.writelines(LOG)
    if rep.show:
        plt.show()


if __name__ == "__main__":
    main()