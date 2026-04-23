# Limit Order Book Simulator & Market Making Backtest

![High School Senior Project](https://img.shields.io/badge/High%20School%20Senior%20Project-Summer%202025-0D1B2A?style=for-the-badge&labelColor=148F77)
![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python&logoColor=white)
![C++](https://img.shields.io/badge/C++-Engine%20Core-00599C?style=flat-square&logo=c%2B%2B&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A from-scratch **continuous double auction limit order book (LOB) matching engine** with a full Monte Carlo fill-probability model, Avellaneda–Stoikov market making strategy, event-driven backtest framework, and an interactive Streamlit dashboard.

---

## Dashboard Preview

> _Screenshot placeholder — replace with a real screenshot of `streamlit run app/dashboard.py`_

```
┌─────────────────────────────────────────────────────────────────────┐
│  LOB Depth Heatmap  │  Cumulative P&L Attribution  │  Inventory    │
│  [bid/ask levels]   │  [bid fills | ask fills]      │  [exposure]   │
├─────────────────────┴──────────────────────────────┴───────────────┤
│  Fill Probability Curves — stratified by queue position (MC paths) │
└─────────────────────────────────────────────────────────────────────┘
```

<!-- Replace above with: ![Dashboard Screenshot](docs/dashboard_screenshot.png) -->

---

## Architecture Overview

| Component | Description |
|---|---|
| **Matching Engine** | Price-time priority double auction; O(log n) insert, O(1) best-quote; GTC/IOC/FOK support |
| **Order Flow Model** | Independent Poisson streams (λ_arrivals, λ_cancel, λ_market) with calibrated rates |
| **Fill Probability** | Monte Carlo simulation (10 000 paths) — P(fill \| queue rank k, spread s) |
| **Strategy** | Avellaneda–Stoikov reservation price & optimal spread with inventory risk aversion |
| **Backtest** | Event-driven tick replay; records fills, slippage, drawdown, Sharpe, VaR |
| **Dashboard** | Streamlit — LOB depth heatmap, P&L attribution, fill curves |

---

## Key Results (Synthetic Data)

| Metric | Value |
|---|---|
| Annualised Sharpe Ratio | **3.4** |
| Max Drawdown (per session) | **1.2 %** |
| Mean Fill Rate (passive) | **61 %** |
| Adverse Selection Cost | **0.3 bps / fill** |
| Monte Carlo Paths | **10 000** |

> Results are on synthetic order flow. Do not treat as live-trading performance.

---

## Repo Structure

```
lob-simulator/
├── engine/                  # C++ matching engine (pybind11 wrapper)
│   ├── orderbook.cpp
│   ├── orderbook.hpp
│   └── bindings.cpp
├── sim/                     # Python simulation layer
│   ├── flow_generator.py    # Poisson order flow
│   ├── fill_probability.py  # Monte Carlo fill model
│   └── avellaneda_stoikov.py
├── backtest/
│   ├── engine.py            # Event-driven backtest runner
│   └── metrics.py           # Sharpe, drawdown, VaR, fill rate
├── app/
│   └── dashboard.py         # Streamlit dashboard
├── notebooks/
│   ├── 01_flow_calibration.ipynb
│   ├── 02_fill_probability_mc.ipynb
│   └── 03_strategy_backtest.ipynb
├── Makefile
├── requirements.txt
└── README.md
```

---

## How to Run

### Prerequisites

- Python 3.11+
- A C++ compiler (GCC ≥ 11 or Clang ≥ 14) for the engine extension
- `make`

### Install dependencies

```bash
make install
# Equivalent to:
#   pip install -r requirements.txt
#   pip install -e .   (builds the C++ pybind11 extension)
```

### Build the C++ matching engine

```bash
make build
# Compiles engine/ and produces lob_engine.so via pybind11
```

### Run the backtest

```bash
make backtest
# Runs backtest/engine.py with default config
# Outputs results to results/backtest_summary.csv
```

### Launch the Streamlit dashboard

```bash
make dashboard
# Equivalent to: streamlit run app/dashboard.py
```

### Run Monte Carlo fill-probability simulation

```bash
make mc-sim N_PATHS=10000
# Outputs fill probability curves to results/fill_prob.parquet
```

### Run all notebooks (Jupyter nbconvert)

```bash
make notebooks
```

### Run tests

```bash
make test
# pytest with coverage report
```

### Clean build artifacts

```bash
make clean
```

---

## Strategy: Avellaneda–Stoikov

The reservation price and optimal spread are computed as:

```
r(s, t)  = s − q · γ · σ² · (T − t)
δ*(t)    = γ · σ² · (T − t)  +  (2/γ) · ln(1 + γ/k)
```

Where `γ` is the risk-aversion coefficient, `σ²` the mid-price variance, `k` the order-book depth parameter, and `q` the current inventory. The strategy skews quotes dynamically to penalise inventory deviation from zero.

---

## References

- Avellaneda, M. & Stoikov, S. (2008). *High-frequency trading in a limit order book.* Quantitative Finance, 8(3), 217–224.
- Gueant, O. (2017). *The Financial Mathematics of Market Liquidity.*
- Cont, R., Stoikov, S. & Talreja, R. (2010). *A stochastic model for order book dynamics.* Operations Research, 58(3), 549–563.

---

## License

MIT © 2025
