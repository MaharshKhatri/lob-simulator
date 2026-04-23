"""
src/simulation/runner.py

Orchestrates a full backtest of the Avellaneda-Stoikov market maker against
synthetic noise-trader order flow on a simulated limit order book.

Expected config.yaml layout (all keys under a top-level `simulation` block):
  simulation:
    seed: 42
    dt: 1.0               # seconds per step
    n_steps: 3600         # total simulation steps (e.g. 1 hour)
    mid_price_init: 100.0
    mid_price_vol: 0.02   # GBM vol per step

    # Poisson arrival rates (events per step)
    lambda_market_buy: 0.4
    lambda_market_sell: 0.4
    lambda_limit_buy: 0.6
    lambda_limit_sell: 0.6

    # Noise-trader limit order parameters
    noise_limit_size_mean: 5
    noise_limit_depth_mean: 0.05   # mean offset from mid as fraction

    # Market order size
    market_order_size_mean: 3

    # Avellaneda-Stoikov parameters
    as:
      gamma: 0.1       # risk-aversion
      sigma: 0.02      # volatility estimate
      kappa: 1.5       # order-book fill-rate constant
      T: 3600.0        # session length in seconds
      max_inventory: 50

  paths:
    trades_csv: data/backtests/trades.csv
    summary_json: data/backtests/summary.json
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LimitOrderBook
# ---------------------------------------------------------------------------

@dataclass
class Order:
    order_id: int
    side: str          # "buy" | "sell"
    price: float
    quantity: float
    owner: str         # "mm" | "noise"
    timestamp: float


class LimitOrderBook:
    """Price-time-priority limit order book with basic matching logic."""

    def __init__(self) -> None:
        self._bids: list[Order] = []   # sorted desc by price
        self._asks: list[Order] = []   # sorted asc  by price
        self._next_id = 1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_limit_order(
        self,
        side: str,
        price: float,
        quantity: float,
        owner: str,
        timestamp: float,
    ) -> int:
        oid = self._next_id
        self._next_id += 1
        order = Order(oid, side, price, quantity, owner, timestamp)
        if side == "buy":
            self._bids.append(order)
            self._bids.sort(key=lambda o: (-o.price, o.timestamp))
        else:
            self._asks.append(order)
            self._asks.sort(key=lambda o: (o.price, o.timestamp))
        return oid

    def cancel_order(self, order_id: int) -> bool:
        for lst in (self._bids, self._asks):
            for i, o in enumerate(lst):
                if o.order_id == order_id:
                    lst.pop(i)
                    return True
        return False

    def execute_market_order(
        self, side: str, quantity: float, timestamp: float
    ) -> list[dict[str, Any]]:
        """
        Walk the opposite side of the book and fill *quantity* units.
        Returns list of fill dicts.
        """
        fills: list[dict[str, Any]] = []
        remaining = quantity
        resting = self._asks if side == "buy" else self._bids

        while remaining > 0 and resting:
            best = resting[0]
            fill_qty = min(remaining, best.quantity)
            fills.append(
                {
                    "price": best.price,
                    "quantity": fill_qty,
                    "resting_owner": best.owner,
                    "resting_side": best.side,
                    "aggressor_side": side,
                    "timestamp": timestamp,
                }
            )
            best.quantity -= fill_qty
            remaining -= fill_qty
            if best.quantity <= 1e-9:
                resting.pop(0)

        return fills

    # ------------------------------------------------------------------
    # Convenience queries
    # ------------------------------------------------------------------

    @property
    def best_bid(self) -> float | None:
        return self._bids[0].price if self._bids else None

    @property
    def best_ask(self) -> float | None:
        return self._asks[0].price if self._asks else None

    @property
    def mid_price(self) -> float | None:
        bb, ba = self.best_bid, self.best_ask
        if bb is not None and ba is not None:
            return (bb + ba) / 2.0
        return None

    def mm_order_ids(self) -> list[int]:
        return [o.order_id for lst in (self._bids, self._asks) for o in lst if o.owner == "mm"]


# ---------------------------------------------------------------------------
# Avellaneda-Stoikov Market Maker
# ---------------------------------------------------------------------------

class AvellanedaStoikovMarketMaker:
    """
    Implements the Avellaneda-Stoikov (2008) optimal quoting strategy.

    Reservation price:  r(s, t) = s - q * gamma * sigma^2 * (T - t)
    Optimal spread:     delta   = gamma * sigma^2 * (T - t)
                                + (2/gamma) * ln(1 + gamma/kappa)

    The MM posts a single bid at r - delta/2 and a single ask at r + delta/2,
    cancelling previous quotes before re-quoting.
    """

    def __init__(
        self,
        gamma: float,
        sigma: float,
        kappa: float,
        T: float,
        max_inventory: float,
        quote_size: float = 1.0,
    ) -> None:
        self.gamma = gamma
        self.sigma = sigma
        self.kappa = kappa
        self.T = T
        self.max_inventory = max_inventory
        self.quote_size = quote_size

        self.inventory: float = 0.0
        self.cash: float = 0.0
        self._bid_id: int | None = None
        self._ask_id: int | None = None

    # ------------------------------------------------------------------

    def reservation_price(self, mid: float, t: float) -> float:
        tau = max(self.T - t, 0.0)
        return mid - self.inventory * self.gamma * self.sigma**2 * tau

    def optimal_spread(self, t: float) -> float:
        tau = max(self.T - t, 0.0)
        inventory_term = self.gamma * self.sigma**2 * tau
        selection_term = (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        return inventory_term + selection_term

    def compute_quotes(self, mid: float, t: float) -> tuple[float, float]:
        r = self.reservation_price(mid, t)
        half_spread = self.optimal_spread(t) / 2.0
        bid = r - half_spread
        ask = r + half_spread
        return round(bid, 4), round(ask, 4)

    # ------------------------------------------------------------------

    def requote(self, lob: LimitOrderBook, mid: float, t: float) -> None:
        """Cancel existing MM quotes and post fresh ones."""
        if self._bid_id is not None:
            lob.cancel_order(self._bid_id)
        if self._ask_id is not None:
            lob.cancel_order(self._ask_id)

        # Inventory limits: suppress the quote that would worsen exposure
        bid_price, ask_price = self.compute_quotes(mid, t)

        if self.inventory < self.max_inventory:
            self._bid_id = lob.add_limit_order("buy", bid_price, self.quote_size, "mm", t)
        else:
            self._bid_id = None

        if self.inventory > -self.max_inventory:
            self._ask_id = lob.add_limit_order("sell", ask_price, self.quote_size, "mm", t)
        else:
            self._ask_id = None

    def on_fill(self, side: str, price: float, quantity: float) -> None:
        """Update cash and inventory after a fill against the MM's quote."""
        if side == "buy":
            # MM's ask was hit → sold inventory
            self.inventory -= quantity
            self.cash += price * quantity
        else:
            # MM's bid was hit → bought inventory
            self.inventory += quantity
            self.cash -= price * quantity

    def mark_to_market(self, mid: float) -> float:
        """Total P&L: realised cash + unrealised inventory value."""
        return self.cash + self.inventory * mid


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict[str, Any]:
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def _cfg(cfg: dict, *keys: str, default: Any = None) -> Any:
    """Drill into nested dict with dot-path keys."""
    node: Any = cfg
    for k in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(k, default)
    return node


# ---------------------------------------------------------------------------
# Trade logger
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    step: int
    timestamp: float
    price: float
    quantity: float
    aggressor_side: str   # "buy" | "sell"  (direction of the market order)
    resting_owner: str    # "mm" | "noise"
    pnl_snapshot: float   # MM mark-to-market at this instant


# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    trades: list[TradeRecord],
    pnl_series: list[float],
    final_inventory: float,
    mid_final: float,
    dt: float,
) -> dict[str, float]:
    if not pnl_series:
        return {}

    pnl_arr = np.array(pnl_series, dtype=float)
    returns = np.diff(pnl_arr)

    sharpe = 0.0
    if len(returns) > 1 and returns.std() > 1e-12:
        steps_per_year = (365 * 24 * 3600) / dt
        sharpe = float((returns.mean() / returns.std()) * math.sqrt(steps_per_year))

    total_pnl = float(pnl_arr[-1] - pnl_arr[0])
    max_dd = float(np.min(pnl_arr - np.maximum.accumulate(pnl_arr)))
    inventory_risk = abs(float(final_inventory)) * mid_final
    n_trades = len(trades)
    volume = float(sum(t.quantity for t in trades))
    mm_trades = [t for t in trades if t.resting_owner == "mm"]

    return {
        "total_pnl": total_pnl,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "final_inventory": float(final_inventory),
        "inventory_risk_usd": inventory_risk,
        "n_trades": n_trades,
        "mm_fills": len(mm_trades),
        "total_volume": volume,
    }


# ---------------------------------------------------------------------------
# Main backtest runner
# ---------------------------------------------------------------------------

def run_backtest(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    sim = cfg.get("simulation", cfg)   # allow flat or nested config
    paths_cfg = cfg.get("paths", {})

    # ---- RNG ---------------------------------------------------------------
    seed = int(_cfg(sim, "seed") or 42)
    rng = np.random.default_rng(seed)
    random.seed(seed)

    # ---- Simulation params -------------------------------------------------
    dt: float = float(_cfg(sim, "dt") or 1.0)
    n_steps: int = int(_cfg(sim, "n_steps") or 3600)
    mid0: float = float(_cfg(sim, "mid_price_init") or 100.0)
    gbm_vol: float = float(_cfg(sim, "mid_price_vol") or 0.02)

    lam_mb: float = float(_cfg(sim, "lambda_market_buy") or 0.4)
    lam_ms: float = float(_cfg(sim, "lambda_market_sell") or 0.4)
    lam_lb: float = float(_cfg(sim, "lambda_limit_buy") or 0.6)
    lam_ls: float = float(_cfg(sim, "lambda_limit_sell") or 0.6)

    noise_lim_size_mean: float = float(_cfg(sim, "noise_limit_size_mean") or 5.0)
    noise_lim_depth_mean: float = float(_cfg(sim, "noise_limit_depth_mean") or 0.05)
    mkt_size_mean: float = float(_cfg(sim, "market_order_size_mean") or 3.0)

    # ---- Avellaneda-Stoikov params -----------------------------------------
    as_cfg = _cfg(sim, "as") or {}
    gamma: float = float(as_cfg.get("gamma", 0.1))
    sigma: float = float(as_cfg.get("sigma", 0.02))
    kappa: float = float(as_cfg.get("kappa", 1.5))
    T_session: float = float(as_cfg.get("T", float(n_steps) * dt))
    max_inv: float = float(as_cfg.get("max_inventory", 50))
    quote_size: float = float(as_cfg.get("quote_size", 1.0))

    # ---- Output paths ------------------------------------------------------
    trades_path = Path(paths_cfg.get("trades_csv", "data/backtests/trades.csv"))
    summary_path = Path(paths_cfg.get("summary_json", "data/backtests/summary.json"))
    trades_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Initialise components ---------------------------------------------
    lob = LimitOrderBook()
    mm = AvellanedaStoikovMarketMaker(
        gamma=gamma,
        sigma=sigma,
        kappa=kappa,
        T=T_session,
        max_inventory=max_inv,
        quote_size=quote_size,
    )

    # ---- State --------------------------------------------------------------
    mid_price = mid0
    trades: list[TradeRecord] = []
    pnl_series: list[float] = [0.0]
    step_counter = 0

    log.info(
        "Starting backtest: %d steps × %.1f s/step  (seed=%d)",
        n_steps, dt, seed,
    )
    t_wall_start = time.perf_counter()

    # ---- Step through time -------------------------------------------------
    for step in range(n_steps):
        t = step * dt  # simulated time in seconds

        # 1. Evolve mid-price with GBM (log-normal increments)
        mid_price *= math.exp(
            gbm_vol * float(rng.standard_normal()) - 0.5 * gbm_vol**2
        )

        # 2. MM requotes based on current mid
        mm.requote(lob, mid_price, t)

        # 3. Noise-trader limit orders (replenish book)
        n_lb = int(rng.poisson(lam_lb))
        for _ in range(n_lb):
            depth = abs(float(rng.exponential(noise_lim_depth_mean * mid_price)))
            px = round(mid_price - depth, 4)
            qty = max(1, int(rng.exponential(noise_lim_size_mean)))
            lob.add_limit_order("buy", px, qty, "noise", t)

        n_ls = int(rng.poisson(lam_ls))
        for _ in range(n_ls):
            depth = abs(float(rng.exponential(noise_lim_depth_mean * mid_price)))
            px = round(mid_price + depth, 4)
            qty = max(1, int(rng.exponential(noise_lim_size_mean)))
            lob.add_limit_order("sell", px, qty, "noise", t)

        # 4. Noise-trader market orders
        fills_this_step: list[dict[str, Any]] = []

        n_mb = int(rng.poisson(lam_mb))
        for _ in range(n_mb):
            qty = max(1, int(rng.exponential(mkt_size_mean)))
            fills = lob.execute_market_order("buy", qty, t)
            fills_this_step.extend(fills)

        n_ms = int(rng.poisson(lam_ms))
        for _ in range(n_ms):
            qty = max(1, int(rng.exponential(mkt_size_mean)))
            fills = lob.execute_market_order("sell", qty, t)
            fills_this_step.extend(fills)

        # 5. Process fills: update MM state for any fills against its quotes
        for fill in fills_this_step:
            if fill["resting_owner"] == "mm":
                # The resting side is the MM's quote side
                mm.on_fill(fill["resting_side"], fill["price"], fill["quantity"])

            pnl_snap = mm.mark_to_market(mid_price)
            rec = TradeRecord(
                step=step,
                timestamp=t,
                price=fill["price"],
                quantity=fill["quantity"],
                aggressor_side=fill["aggressor_side"],
                resting_owner=fill["resting_owner"],
                pnl_snapshot=round(pnl_snap, 6),
            )
            trades.append(rec)

        pnl_series.append(mm.mark_to_market(mid_price))
        step_counter += 1

        if step_counter % max(1, n_steps // 10) == 0:
            log.info(
                "  step %6d / %d  |  mid=%.4f  inv=%+.1f  P&L=%.2f",
                step, n_steps, mid_price, mm.inventory, pnl_series[-1],
            )

    t_elapsed = time.perf_counter() - t_wall_start
    log.info("Simulation complete in %.2f s (%d trades generated)", t_elapsed, len(trades))

    # ---- Persist trade log -------------------------------------------------
    with open(trades_path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "step", "timestamp", "price", "quantity",
                "aggressor_side", "resting_owner", "pnl_snapshot",
            ],
        )
        writer.writeheader()
        for rec in trades:
            writer.writerow(
                {
                    "step": rec.step,
                    "timestamp": round(rec.timestamp, 3),
                    "price": rec.price,
                    "quantity": rec.quantity,
                    "aggressor_side": rec.aggressor_side,
                    "resting_owner": rec.resting_owner,
                    "pnl_snapshot": rec.pnl_snapshot,
                }
            )
    log.info("Trade log written → %s  (%d rows)", trades_path, len(trades))

    # ---- Compute & persist summary metrics ---------------------------------
    metrics = compute_metrics(
        trades=trades,
        pnl_series=pnl_series,
        final_inventory=mm.inventory,
        mid_final=mid_price,
        dt=dt,
    )
    metrics["elapsed_wall_seconds"] = round(t_elapsed, 3)
    metrics["n_steps"] = n_steps
    metrics["seed"] = seed

    with open(summary_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    log.info("Summary metrics written → %s", summary_path)
    log.info(
        "  P&L=%.4f  Sharpe=%.3f  InventoryRisk=%.2f  MM fills=%d",
        metrics.get("total_pnl", 0),
        metrics.get("sharpe_ratio", 0),
        metrics.get("inventory_risk_usd", 0),
        metrics.get("mm_fills", 0),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Avellaneda-Stoikov backtest")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config YAML (default: config.yaml)",
    )
    args = parser.parse_args()
    run_backtest(config_path=args.config)
